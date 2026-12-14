# SPDX-License-Identifier: Apache-2.0
"""Correctness tests for the SM12x NVFP4 W4A8 fused MoE kernel.

Contracts, strongest first:
1. The two weight-decode implementations -- the default half-domain fused
   asm (PRMT magnitude table -> cvt.rn.f16x2.e4m3x2 -> mul.rn.f16x2 ->
   cvt.rn.satfinite.e4m3x2.f16x2; exact in f16 since a <=3-bit magnitude
   significand times an e4m3 scale needs <=7 bits, so the final satfinite
   cvt is the single RTNE rounding) and the fp8->f32 multiply chain --
   agree bit for bit over the ENTIRE elementwise input domain (packed
   byte x raw scale byte, enumerated in both index directions so every
   in-word lane pairing sees varied inputs).
2. run_moe_w4a8 is bit-identical across: H2 decode on/off, FP8 cache on/
   off, swizzled vs linear scale payload, and repeats (fixed-k order,
   sid-keyed single-writer finalize -- no atomics in the numerics).
3. Accuracy floor vs a dequantized fp32 reference (loose threshold: this
   kernel FP8-quantizes activations; weights match the reference exactly).
"""

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe import sm12x_nvfp4_w4a8_moe as K
from sglang.kernels.ops.moe.sm12x_nvfp4_w4a8_moe import _decode_prmt, _decode_prmt_h2
from sglang.srt.layers.quantization.utils import swizzle_blockscale
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")

cc = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
if cc not in ((12, 0), (12, 1)):
    pytest.skip("sm12x_nvfp4_w4a8 kernels require SM120/SM121", allow_module_level=True)

DEV = torch.device("cuda", torch.cuda.current_device())
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=DEV)


@triton.jit
def _ref_decode(packed, sfbyte, out_lo, out_hi, NP: tl.constexpr):
    i = tl.arange(0, NP)
    p = tl.load(packed + i)[:, None]
    sf = tl.load(sfbyte + i)[:, None]
    flag = ((sf.to(tl.int32) >> 7) & 1).to(tl.uint8)
    sfv = (sf & 0x7F).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    lo, hi = _decode_prmt(p, flag)
    lo = (lo.to(tl.float32) * sfv).to(tl.float8e4nv)
    hi = (hi.to(tl.float32) * sfv).to(tl.float8e4nv)
    tl.store(out_lo + i, tl.reshape(lo, (NP,)).to(tl.uint8, bitcast=True))
    tl.store(out_hi + i, tl.reshape(hi, (NP,)).to(tl.uint8, bitcast=True))


@triton.jit
def _h2_decode(packed, sfbyte, out_lo, out_hi, NP: tl.constexpr):
    i = tl.arange(0, NP)
    p = tl.load(packed + i)[:, None]
    sf = tl.load(sfbyte + i)[:, None]
    lo, hi = _decode_prmt_h2(p, sf)
    tl.store(out_lo + i, tl.reshape(lo, (NP,)).to(tl.uint8, bitcast=True))
    tl.store(out_hi + i, tl.reshape(hi, (NP,)).to(tl.uint8, bitcast=True))


def _bit_exact(packed, sf):
    rl, rh = torch.empty_like(packed), torch.empty_like(packed)
    hl, hh = torch.empty_like(packed), torch.empty_like(packed)
    n = packed.numel()
    nw = 32 if n >= 8192 else 4
    _ref_decode[(1,)](packed, sf, rl, rh, NP=n, num_warps=nw)
    _h2_decode[(1,)](packed, sf, hl, hh, NP=n, num_warps=nw)
    torch.cuda.synchronize()
    return torch.equal(rl, hl) and torch.equal(rh, hh)


def test_decode_h2_matches_f32_random_lanes():
    """Random per-element inputs: every pack=4 asm word holds four
    independent (packed, sf) pairs, so all in-word lane pairings are
    exercised. Covers both flag values (NVFP4 e2m1 and mixfp4 e0m3) and
    the int8 dtype that production launches pass for scale bytes."""
    torch.manual_seed(0)
    for n in (4096, 65536):
        p = torch.randint(0, 256, (n,), dtype=torch.uint8, device=DEV)
        s = torch.randint(0, 128, (n,), dtype=torch.uint8, device=DEV)
        s[::3] |= 0x80  # mixfp4 rows: bit7 selects the e0m3 table
        assert _bit_exact(p, s), f"mismatch at n={n}"
        assert _bit_exact(p.view(torch.int8), s.view(torch.int8)), (
            "int8 (production sf dtype) mismatch"
        )


def test_decode_h2_matches_f32_exhaustive():
    """All 256x256 (packed, sf) pairs, enumerated in both index directions.
    Every instruction in both asm blocks is byte-lane independent (PRMT
    selects per byte, the f16x2 cvt/mul act on independent 16-bit halves),
    so lane pairing cannot drift between elements of a word -- the two
    directions just keep the (packed-major, sf-major) indexing both covered
    cheaply."""
    dom = torch.arange(256 * 256, dtype=torch.int32, device=DEV)
    packed = (dom >> 8).to(torch.uint8)
    sf = (dom & 0xFF).to(torch.uint8)
    assert _bit_exact(packed, sf)
    assert _bit_exact(sf, packed)


def _dequant_e(w_u8, sf, gs):
    """fp32 dequant of packed NVFP4; assumes POSITIVE scale bytes (< 0x80),
    which _make_layer guarantees -- the mixfp4 bit7 selector is not modeled
    here (it is covered by the asm-level domain tests instead)."""
    lo, hi = (w_u8 & 0x0F).long(), (w_u8 >> 4).long()
    mag = torch.stack([E2M1[lo & 7], E2M1[hi & 7]], dim=-1).flatten(-2)
    sgn = torch.stack(
        [1.0 - 2.0 * ((lo >> 3) & 1).float(), 1.0 - 2.0 * ((hi >> 3) & 1).float()],
        dim=-1,
    ).flatten(-2)
    v = (mag * sgn).float()
    sf_f = sf.float().repeat_interleave(16, dim=-1)[..., : v.shape[-1]]
    return v * sf_f * gs


def _make_layer(E, H, I, seed):
    torch.manual_seed(seed)
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=DEV)
    s13 = (torch.rand(E, 2 * I, H // 16, device=DEV) * 0.2).to(torch.float8_e4m3fn)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=DEV)
    s2 = (torch.rand(E, H, I // 16, device=DEV) * 0.2).to(torch.float8_e4m3fn)
    # W4A8 self-scales its activations (per-row fp8 quant), so unlike W4A4
    # the intermediates cannot overflow for arbitrary global scales.
    gs13 = (10 ** torch.empty(E, device=DEV).uniform_(-0.6, 0.6)).float()
    gs2 = (10 ** torch.empty(E, device=DEV).uniform_(-0.6, 0.6)).float()
    return w13, s13, gs13, w2, s2, gs2


@pytest.mark.parametrize("T", [7, 300])
def test_w4a8_paths_bit_exact_and_accurate(T):
    E, H, I, TOPK = 8, 512, 128, 4
    w13, s13, gs13, w2, s2, gs2 = _make_layer(E, H, I, seed=T)
    w13_sf, w2_sf = swizzle_blockscale(s13), swizzle_blockscale(s2)
    torch.manual_seed(1234 + T)
    x = torch.randn(T, H, dtype=torch.bfloat16, device=DEV)
    ids = torch.randint(0, E, (T, TOPK), dtype=torch.int32, device=DEV)
    wts = torch.softmax(torch.rand(T, TOPK, device=DEV), dim=-1).float()

    def run(h2, cache=None, sw=True):
        old = K._USE_DECODE_H2
        K._USE_DECODE_H2 = h2
        try:
            return K.run_moe_w4a8(
                x,
                ids,
                wts,
                w13,
                w13_sf if sw else s13,
                gs13,
                w2,
                w2_sf if sw else s2,
                gs2,
                fp8_cache=cache,
                sf_swizzled=sw,
            )
        finally:
            K._USE_DECODE_H2 = old

    base = run(False)
    assert torch.equal(base, run(False)), "repeat determinism broken"
    assert torch.equal(base, run(False, sw=False)), "swizzled != linear payload"
    # Gate the cross-path asserts on the features actually being compiled:
    # the small-tpe case runs the non-fused _w4a8_gemm (no H2 parameter) and
    # fails the cache gate, so an H2/cache assert there would compare one
    # binary against itself and could never go red. At T=300 (tpe=150) both
    # the fused kernels and the gate are live.
    _, _, _, fused = K._select(T, TOPK, E)
    if fused:
        assert torch.equal(base, run(True)), "H2 decode differs from f32 decode"
    if T * TOPK >= K._FPCACHE_MIN_TPE * E:
        cache = K.build_fp8_cache(w13, w13_sf, w2, w2_sf, sf_swizzled=True)
        assert torch.equal(base, run(True, cache=cache)), "fp8 cache != uncached"

    w13f = _dequant_e(w13, s13, gs13.view(E, 1, 1))
    w2f = _dequant_e(w2, s2, gs2.view(E, 1, 1))
    ref = torch.zeros(T, H, dtype=torch.float32, device=DEV)
    for t in range(T):
        for j in range(TOPK):
            e = int(ids[t, j])  # in [0, E) here; -1 padding is exercised by
            # the T=64..4096 prod-shape cases (ids outside top 6 of 512 become -1)
            g = x[t].float() @ w13f[e, :I].t()
            u = x[t].float() @ w13f[e, I:].t()
            act = (g * torch.sigmoid(g)) * u
            ref[t] += (act @ w2f[e].t()) * float(wts[t, j])
    rel = ((base.float() - ref).norm() / ref.norm()).item()
    assert rel < 0.2, f"accuracy floor exceeded: {rel}"
