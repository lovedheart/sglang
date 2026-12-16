# SPDX-License-Identifier: Apache-2.0
"""Correctness tests for the SM12x MXFP6 W6A8 grouped MoE kernels.

Guards three things the live path depends on:
1. tl.dot_scaled applies LHS UE8M0 scale bytes with the per-1x32 k-major
   layout the kernel assumes (only ever exercised with identity bytes
   before the MX8 act arm; a wrong mapping is silent).
2. act_quant_mxfp8 matches the torch reference recipe bit-for-bit
   (e4m3 payload + ceil-log2 UE8M0 scale, including exact power-of-two
   amax boundaries).
3. run_moe_mxfp6 prefill on both act arms matches a dequantized fp32
   reference within fp8/fp6 rounding.
"""

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.sm12x_mxfp6_moe import (
    _fp6_magnitudes,
    act_quant_fp8,
    act_quant_mxfp8,
    quantize_mxfp6,
    run_moe_mxfp6,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b", runner_config="1-gpu-small")

cc = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
if cc not in ((12, 0), (12, 1)):
    pytest.skip("sm12x MXFP6 MoE kernels require SM120/SM121", allow_module_level=True)

DEV = "cuda"


@triton.jit
def _dot_scaled_probe(
    A, ASC, B, WSC, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr
):
    a = tl.load(A + tl.arange(0, M)[:, None] * K + tl.arange(0, K)[None, :])
    a_s = tl.load(
        ASC + tl.arange(0, M)[:, None] * (K // 32) + tl.arange(0, K // 32)[None, :]
    )
    b = tl.load(B + tl.arange(0, N)[:, None] * K + tl.arange(0, K)[None, :])
    w_s = tl.load(
        WSC + tl.arange(0, N)[:, None] * (K // 32) + tl.arange(0, K // 32)[None, :]
    )
    y = tl.dot_scaled(a, a_s, "e4m3", b.T, w_s, "e4m3")
    tl.store(Y + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], y)


def _expand_ue8m32(vals_f32, scales_u8):
    # (rows, k) payloads and (rows, k//32) UE8M0 bytes -> fp32 values.
    s = torch.exp2(scales_u8.float() - 127.0).repeat_interleave(32, dim=1)
    return vals_f32 * s


def test_dot_scaled_lhs_scale_layout():
    """Random UE8M0 lhs bytes must dequantize per (row, 32-k block).

    Derived property: the mma block-scale operand layout. A transposed or
    k-shifted mapping passes with identity bytes yet corrupts real scales.
    """
    torch.manual_seed(0)
    M, N, K = 32, 32, 256
    a = (
        torch.randn(M, K, device=DEV)
        * torch.logspace(-2, 2, K, device=DEV).repeat(1, 1)
    ).to(torch.float8_e4m3fn)
    b = torch.randn(N, K, device=DEV).to(torch.float8_e4m3fn)
    a_s = torch.randint(115, 140, (M, K // 32), dtype=torch.uint8, device=DEV)
    w_s = torch.randint(120, 135, (N, K // 32), dtype=torch.uint8, device=DEV)
    y = torch.empty((M, N), dtype=torch.float32, device=DEV)
    _dot_scaled_probe[(1,)](a, a_s, b, w_s, y, M=M, N=N, K=K)
    ref = (
        _expand_ue8m32(a.float(), a_s).double()
        @ _expand_ue8m32(b.float(), w_s).double().t()
    )
    rel = (y.double() - ref).norm() / ref.norm()
    assert rel < 1e-4, f"lhs scale layout broken: rel={rel:.3e}"


def _torch_act_mxfp8(x):
    r, k = x.shape
    xb = x.float().reshape(r, k // 32, 32)
    amax = xb.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    e = torch.ceil(torch.log2(amax / 448.0)).clamp(-127.0, 127.0)
    q = (xb / torch.exp2(e)).to(torch.float8_e4m3fn)
    return q.reshape(r, k), (e.squeeze(-1) + 127.0).to(torch.uint8)


def test_act_quant_mxfp8_bitexact():
    """Kernel must match the torch MX recipe byte-for-byte, incl. exact
    power-of-two amax boundaries and all-zero blocks."""
    torch.manual_seed(1)
    x = torch.randn(64, 256, device=DEV, dtype=torch.float32)
    # exact-boundary rows: amax == 448 * 2^k, after global row scaling:
    x[0] *= 448.0 / x[0].abs().max()
    x[1] *= 224.0 / x[1].abs().max()
    x[2] = 0.0
    x[3, :128] = torch.randn(128, device=DEV) * 1e-6  # tiny-block scale
    q, s = act_quant_mxfp8(x)
    q_ref, s_ref = _torch_act_mxfp8(x)
    assert torch.equal(s, s_ref), "UE8M0 exponent bytes differ"
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8)), (
        "payload bytes differ"
    )
    # Round-trip bound: |x - q*2^e| <= half step within each block.
    deq = _expand_ue8m32(q.float(), s)
    err = (x - deq).abs().max()
    assert err < 0.1 * x.abs().max()


E, T, TOPK, H, I = 8, 8, 2, 512, 128


def test_quantize_mxfp6_rows_are_independent():
    """Scales are per (row, 32-column) block and planes are per row, so quantizing
    two matrices apart and stacking their rows equals quantizing the concatenation.
    The MXFP6 arm's per-expert BF16 path relies on this to build w13 from the
    gate_proj and up_proj halves, which a stacked source hands over pre-joined."""
    gen = torch.Generator().manual_seed(3)
    gate = torch.randn(128, 256, generator=gen)
    up = torch.randn(128, 256, generator=gen)
    joined_planes, joined_sf = quantize_mxfp6(torch.cat([gate, up], 0))
    (gate_planes, gate_sf), (up_planes, up_sf) = (
        quantize_mxfp6(gate),
        quantize_mxfp6(up),
    )
    for joined, lo, hi in zip(joined_planes, gate_planes, up_planes):
        assert torch.equal(joined, torch.cat([lo, hi], 0))
    assert torch.equal(joined_sf, torch.cat([gate_sf, up_sf], 0))


def _make_weights(seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    w13_src = torch.randn(E * 2 * I, H, generator=g, device=DEV)
    w2_src = torch.randn(E * H, I, generator=g, device=DEV)
    return quantize_mxfp6(w13_src), quantize_mxfp6(w2_src)


def _deq_mxfp6(planes, sf):
    p0, p1, p2 = (p.to(torch.int16) for p in planes)
    c0 = p0 & 63
    c1 = (p0 >> 6) | ((p1 & 15) << 2)
    c2 = (p1 >> 4) | ((p2 & 3) << 4)
    c3 = p2 >> 2
    codes = torch.stack([c0, c1, c2, c3], dim=-1).reshape(p0.shape[0], -1)
    mags = _fp6_magnitudes().to(DEV)
    vals = mags[(codes & 31).long()] * torch.where((codes >> 5) == 1, -1.0, 1.0)
    scales = torch.exp2(sf.float() - 127.0).repeat_interleave(32, dim=1)
    return vals * scales


@pytest.mark.parametrize("mxfp8_act", [False, True])
def test_run_moe_mxfp6_prefill_vs_reference(mxfp8_act):
    """Grouped W6A8 prefill path against a dequantized fp32 reference
    reproducing the same activation-quantization recipe."""
    torch.manual_seed(2)
    (w13p, w13s), (w2p, w2s) = _make_weights(seed=7)
    x = torch.randn(T, H, dtype=torch.bfloat16, device=DEV)
    ids = torch.randint(
        0,
        E,
        (T, TOPK),
        dtype=torch.int32,
        device=DEV,
        generator=torch.Generator(device=DEV).manual_seed(3),
    )
    wts = torch.rand(T, TOPK, dtype=torch.float32, device=DEV)

    out = run_moe_mxfp6(
        x,
        ids,
        wts,
        (w13p, w13s),
        (w2p, w2s),
        inter=I,
        prefill=True,
        mxfp8_act=mxfp8_act,
    )

    w13 = _deq_mxfp6(w13p, w13s).double()
    w2 = _deq_mxfp6(w2p, w2s).double()
    xf = x.float()
    if mxfp8_act:
        q, s = _torch_act_mxfp8(xf)
        a = _expand_ue8m32(q.float(), s).double()
    else:
        q, s = act_quant_fp8(xf)
        a = q.double() * s.double().repeat_interleave(128, dim=1)
    acc = torch.zeros(T, H, dtype=torch.float64, device=DEV)
    for t in range(T):
        for j in range(TOPK):
            e = int(ids[t, j])
            y13 = (a[t] @ w13[e * 2 * I : (e + 1) * 2 * I].t()).to(torch.bfloat16)
            inter = (
                (torch.nn.functional.silu(y13[:I].float()) * y13[I:].float())
                .to(torch.bfloat16)
                .float()
            )
            if mxfp8_act:
                aq, as_ = _torch_act_mxfp8(inter.view(1, -1))
                inter = _expand_ue8m32(aq.float(), as_).double()[0]
            else:
                aq, as_ = act_quant_fp8(inter.view(1, -1))
                inter = (
                    aq.double()[0] * as_.double().repeat_interleave(128, dim=1)[0, :I]
                )
            acc[t] += inter @ w2[e * H : (e + 1) * H].t() * float(wts[t, j])
    rel = (out.double() - acc).norm() / acc.norm()
    assert rel < 5e-3, f"mxfp8_act={mxfp8_act}: rel={rel:.3e}"


class TestPrewarm:
    """``prewarm_sm12x_mxfp6`` (called from the nvfp4 method right after a
    layer's MXFP6 payload attaches) must launch each reachable Triton CFG once,
    be idempotent per (payload, flags), stay silent off CUDA, and never raise:
    the first real forward stays the authoritative error path."""

    def _layer(self, device="cuda", topk=TOPK):
        from types import SimpleNamespace

        from sglang.srt.layers.moe.moe_runner.sm12x_nvfp4_bf16 import (
            _MXFP6_PREWARMED,
        )

        g = torch.Generator(device=DEV).manual_seed(13)
        src13 = torch.randn(
            E * 2 * I, H, generator=g, device=DEV
        )  # real payload bytes even for the meta case
        src2 = torch.randn(E * H, I, generator=g, device=DEV)
        layer = SimpleNamespace()
        layer.mxfp6_w13 = quantize_mxfp6(src13)
        layer.mxfp6_w2 = quantize_mxfp6(src2)
        layer._sm12x_mxfp6_shapes = ((E, 2 * I, H // 2), (E, H, I // 2))
        layer.moe_runner_config = SimpleNamespace(
            top_k=topk, is_gated=True, num_fused_shared_experts=0
        )
        if device != "cuda":
            layer.mxfp6_w13 = (
                [p.to(device) for p in layer.mxfp6_w13[0]],
                layer.mxfp6_w13[1].to(device),
            )
            layer.mxfp6_w2 = (
                [p.to(device) for p in layer.mxfp6_w2[0]],
                layer.mxfp6_w2[1].to(device),
            )
        key = (
            layer.mxfp6_w2[1].device.index,
            tuple(layer.mxfp6_w13[1].shape),
            tuple(layer.mxfp6_w2[1].shape),
            topk,
            0,
            True,
        )
        _MXFP6_PREWARMED.discard(key)
        return layer, key

    def test_prewarm_covers_reachable_cfgs_once(self, monkeypatch):
        import sglang.kernels.ops.moe.sm12x_mxfp6_moe as kmod
        import sglang.srt.layers.moe.moe_runner.sm12x_nvfp4_bf16 as runner_mod
        from sglang.srt.environ import envs

        layer, key = self._layer()
        seen = []
        real = kmod.run_moe_mxfp6

        def counting(x, ids, wts, w13, w2, **kw):
            seen.append((x.shape[0], kw["prefill"]))
            return real(x, ids, wts, w13, w2, **kw)

        monkeypatch.setattr(kmod, "run_moe_mxfp6", counting)
        with (
            envs.SGLANG_SM12X_MXFP6_W6A8_PREFILL_MIN_TOKENS.override(0),
            envs.SGLANG_SM12X_MXFP6_USE_MXFP8_ACT.override(True),
        ):
            runner_mod.prewarm_sm12x_mxfp6(layer)
            # min<=1: t=1 already runs the prefill decode CFG, so only the
            # decode and the wide-BK prefill launches; t=33 must not be a
            # decode-size repeat.
            assert seen == [(1, True), (33, True)], seen
            assert key in runner_mod._MXFP6_PREWARMED
            runner_mod.prewarm_sm12x_mxfp6(layer)
            assert len(seen) == 2, "a warmed geometry+flag pair must not launch again"
        runner_mod._MXFP6_PREWARMED.discard(key)

    def test_prewarm_is_a_noop_off_cuda(self, monkeypatch):
        import sglang.kernels.ops.moe.sm12x_mxfp6_moe as kmod
        import sglang.srt.layers.moe.moe_runner.sm12x_nvfp4_bf16 as runner_mod

        def boom(*a, **k):
            raise AssertionError("meta-device prewarm must not launch")

        monkeypatch.setattr(kmod, "run_moe_mxfp6", boom)
        layer, key = self._layer(device="meta")
        runner_mod.prewarm_sm12x_mxfp6(layer)
        assert key not in runner_mod._MXFP6_PREWARMED

    def test_prewarm_swallows_a_kernel_failure(self, monkeypatch):
        import sglang.kernels.ops.moe.sm12x_mxfp6_moe as kmod
        import sglang.srt.layers.moe.moe_runner.sm12x_nvfp4_bf16 as runner_mod

        def boom(*a, **k):
            raise RuntimeError("simulated compile/launch failure")

        monkeypatch.setattr(kmod, "run_moe_mxfp6", boom)
        layer, key = self._layer()
        runner_mod.prewarm_sm12x_mxfp6(layer)  # must not raise
        assert key not in runner_mod._MXFP6_PREWARMED
