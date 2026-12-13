# SPDX-License-Identifier: Apache-2.0
"""Correctness tests for the SM12x NVFP4 W4A4 fused MoE kernel (the large-
batch sibling of the W4A16 backend, gated by
SGLANG_SM12X_W4A4_PREFILL_MIN_TOKENS).

Primary contract: repeated identical inputs produce bit-identical outputs.
The GEMM2 epilogue stores one FP32 partial row per routed slot and a fixed
k-order combine reduces them; before that, contributions were merged with
bf16 ``red.global`` atomics and the sum depended on CTA arrival order.
Secondarily: accuracy against a dequantized reference on a small layer
(loose threshold: activations are NVFP4-quantized here, unlike W4A16) and
out-of-range expert ids contributing nothing."""

import pytest
import torch

from sglang.kernels.ops.moe.sm12x_nvfp4_w4a4_moe import (
    allocate_workspace,
    run_moe_w4a4,
)
from sglang.srt.layers.quantization.utils import swizzle_blockscale
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=180, stage="base-b", runner_config="1-gpu-small")

cc = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
if cc not in ((12, 0), (12, 1)):
    pytest.skip("sm12x_nvfp4_w4a4 kernels require SM120/SM121", allow_module_level=True)

DEV = torch.device("cuda", torch.cuda.current_device())
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=DEV)


def _dequant(w_u8, sf, gs):
    lo, hi = w_u8 & 0x0F, w_u8 >> 4
    vals = []
    for nib in (lo, hi):
        mag = E2M1[(nib & 0x07).long()]
        vals.append(mag * (1.0 - 2.0 * ((nib >> 3) & 1).float()))
    v = torch.stack(vals, dim=-1).flatten(-2).float()
    sf_f = sf.float().repeat_interleave(16, dim=-1)[:, :, : v.shape[-1]]
    return v * sf_f * gs.view(-1, 1, 1)


def _make_layer(E, H, I, seed):
    """Random packed NVFP4 weights with mild, PER-TENSOR-ROLE-DISTINCT global
    scales: w13 and w2 get different draws so a swapped-argument bug (passing
    w2's scale to GEMM1 or vice versa) changes the result visibly."""
    torch.manual_seed(seed)
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=DEV)
    w13_sf = (torch.rand(E, 2 * I, H // 16, device=DEV) * 0.05).to(torch.float8_e4m3fn)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=DEV)
    w2_sf = (torch.rand(E, H, I // 16, device=DEV) * 0.05).to(torch.float8_e4m3fn)
    gs13 = (10 ** torch.empty(E, device=DEV).uniform_(-0.6, 0.6)).float()
    gs2 = (10 ** torch.empty(E, device=DEV).uniform_(-0.6, 0.6)).float()
    return w13, w13_sf, w2, w2_sf, gs13, gs2


def _reference(w13, w13_sf, w2, w2_sf, gs13, gs2, x, ids, wts):
    E = w13.shape[0]
    I = w13.shape[1] // 2
    g13 = _dequant(w13[:, :I], w13_sf[:, :I], gs13)
    u13 = _dequant(w13[:, I:], w13_sf[:, I:], gs13)
    w2d = _dequant(w2, w2_sf, gs2)
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=DEV)
    for t in range(x.shape[0]):
        for j in range(ids.shape[1]):
            e = ids[t, j].item()
            if not 0 <= e < E:
                continue
            g = x[t].float() @ g13[e].t()
            u = x[t].float() @ u13[e].t()
            out[t] += wts[t, j] * ((torch.nn.functional.silu(g) * u) @ w2d[e].t())
    return out.to(torch.bfloat16)


def _inputs(E, H, TOPK, T, seed, dead_slots=False):
    torch.manual_seed(seed)
    x = torch.randn(T, H, dtype=torch.bfloat16, device=DEV)
    ids = torch.randint(0, E, (T, TOPK), dtype=torch.int32, device=DEV)
    if dead_slots:
        ids[0, 0] = E  # out-of-range id (bucket padding)
        ids[0, 1] = -1  # non-local expert id, as topk.py emits it
        if T > 2:
            ids[2, :TOPK] = E + 1  # every slot dead -> row must be exact zero
    wts = torch.rand(T, TOPK, dtype=torch.float32, device=DEV)
    return x, ids, wts


def _run(w13, w13_sf_sw, w2, w2_sf_sw, gs13, gs2, x, ids, wts, ws=None):
    """One W4A4 forward. The output starts poisoned: k_combine must overwrite
    every element, so a leftover NaN marks an unwritten row immediately.
    a13 != a2 so a swapped activation-scale bug would change the result."""
    T, H = x.shape
    I = w2.shape[2] * 2
    a13 = torch.full((1,), 16.0, dtype=torch.float32, device=DEV)
    a2 = torch.full((1,), 8.0, dtype=torch.float32, device=DEV)
    if ws is None:
        ws = allocate_workspace(T, H, I, w13.shape[0], ids.shape[1], True, DEV)
    out = torch.full((T, H), float("nan"), dtype=torch.bfloat16, device=DEV)
    run_moe_w4a4(
        x, ids, wts, w13, w13_sf_sw, gs13, w2, w2_sf_sw, gs2, a13, a2, out, workspace=ws
    )
    return out


def test_sm12x_w4a4_matches_dequant_reference():
    E, H, I, TOPK, T = 8, 256, 128, 2, 4
    w13, w13_sf, w2, w2_sf, gs13, gs2 = _make_layer(E, H, I, seed=0)
    x, ids, wts = _inputs(E, H, TOPK, T, seed=1, dead_slots=True)
    ws = allocate_workspace(T, H, I, E, TOPK, True, DEV)
    got = _run(
        w13,
        swizzle_blockscale(w13_sf),
        w2,
        swizzle_blockscale(w2_sf),
        gs13,
        gs2,
        x,
        ids,
        wts,
        ws=ws,
    )
    assert torch.equal(got[2], torch.zeros_like(got[2])), "all-dead token not zero"
    # The combine must sum exactly the partial rows that the inverse slot map
    # assigns to each token (one row per live slot, dead slots skipped). This
    # pins the slot map and partial-row coverage; a k-order permutation in
    # k_combine is only observable here if it flips the bf16 rounding, so
    # order-faithfulness itself is covered by the repeat-bit-exactness test.
    # ws[11]=si (inverse slot map), ws[12]=ps (FP32 partial rows).
    si, ps = ws[11], ws[12]
    rows = ps.view(T * TOPK, H).float()
    expect = torch.zeros(T, H, dtype=torch.float32, device=DEV)
    for t in range(T):
        for k in range(TOPK):
            slot = si[t * TOPK + k].item()
            if slot >= 0:
                expect[t] += rows[slot]
    assert torch.equal(got, expect.to(torch.bfloat16)), (
        "combine != fixed-order sum of partial rows"
    )
    ref = _reference(w13, w13_sf, w2, w2_sf, gs13, gs2, x, ids, wts)
    mask = torch.ones(T, dtype=torch.bool, device=DEV)
    mask[2] = False
    rel = (
        (got[mask].float() - ref[mask].float()).norm() / ref[mask].float().norm()
    ).item()
    # Loose by design: W4A4 quantizes activations AND the intermediate to
    # E2M1 blocks (measured 0.15-0.25 across seeds at this shape), so the
    # bound only catches wiring/geometry mistakes, not quantization accuracy.
    assert rel < 0.32, f"rel_err {rel:.2e} too high"


def test_sm12x_w4a4_repeat_bit_exactness():
    """Regression guard for the bf16 atomic combine (arrival-order sum):
    repeated identical calls must be bit-identical. Production geometry
    (Qwen3.8-Flash-Next: E=512, H=2560, I=640, top-10) at decode, mid and
    prefill token counts."""
    E, H, I, TOPK = 512, 2560, 640, 10
    w13, w13_sf, w2, w2_sf, gs13, gs2 = _make_layer(E, H, I, seed=4)
    w13_sf, w2_sf = swizzle_blockscale(w13_sf), swizzle_blockscale(w2_sf)
    for T in (1, 64, 512):
        x, ids, wts = _inputs(E, H, TOPK, T, seed=4 + T, dead_slots=True)
        ws = allocate_workspace(T, H, I, E, TOPK, True, DEV)
        with torch.no_grad():
            first = _run(w13, w13_sf, w2, w2_sf, gs13, gs2, x, ids, wts, ws=ws).clone()
            distinct = 0
            worst = 0.0
            for _ in range(30):
                out = _run(w13, w13_sf, w2, w2_sf, gs13, gs2, x, ids, wts, ws=ws)
                if not torch.equal(out, first):
                    distinct += 1
                    worst = max(worst, (out.float() - first.float()).abs().max().item())
            assert distinct == 0, (
                f"W4A4 output not bit-reproducible at T={T}: "
                f"{distinct}/30 runs differ, max|diff|={worst:.3e}"
            )
        del x, ids, wts


def test_sm12x_w4a4_cuda_graph_replay():
    E, H, I, TOPK, T = 8, 256, 128, 2, 8
    w13, w13_sf, w2, w2_sf, gs13, gs2 = _make_layer(E, H, I, seed=2)
    x, ids, wts = _inputs(E, H, TOPK, T, seed=3)
    ws = allocate_workspace(T, H, I, E, TOPK, True, torch.device(DEV))
    w13s, w2s = swizzle_blockscale(w13_sf), swizzle_blockscale(w2_sf)
    out = torch.empty(T, H, dtype=torch.bfloat16, device=DEV)
    a13 = torch.full((1,), 16.0, dtype=torch.float32, device=DEV)
    a2 = torch.full((1,), 8.0, dtype=torch.float32, device=DEV)
    with torch.no_grad():
        # compile before capture (run_moe_w4a4 refuses to compile while capturing)
        run_moe_w4a4(
            x, ids, wts, w13, w13s, gs13, w2, w2s, gs2, a13, a2, out, workspace=ws
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        out_g = torch.empty_like(out)
        with torch.cuda.graph(g):
            run_moe_w4a4(
                x, ids, wts, w13, w13s, gs13, w2, w2s, gs2, a13, a2, out_g, workspace=ws
            )
        x.copy_(torch.randn_like(x))  # replay must track mutated buffers
        ids.copy_(torch.randint_like(ids, 0, E))
        g.replay()
        torch.cuda.synchronize()
        eager = torch.full_like(out, float("nan"))
        run_moe_w4a4(
            x, ids, wts, w13, w13s, gs13, w2, w2s, gs2, a13, a2, eager, workspace=ws
        )
    assert torch.equal(out_g, eager), "CUDA-graph replay differs from eager"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
