#!/usr/bin/env python3
"""Numerics check: fused chunk_gated_delta_rule_fwd_h_o vs the reference
fwd_intra + fwd_h + chunk_fwd_o pipeline (Qwen GDN shapes), including varlen,
partial chunks, in-place pool update, and the fp32 chunk-boundary track
snapshot. Tolerance band: bf16-output-level relative L2 (< 2e-2).
"""

import sys

import torch

REPO = sys.argv[1] if len(sys.argv) > 1 else "/home/lovedheart/wt-gdn-fused-ho"
sys.path.insert(0, f"{REPO}/python")

from sglang.kernels.ops.attention.fla.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
)
from sglang.kernels.ops.attention.fla.chunk_fused_h_o import (
    chunk_gated_delta_rule_fwd_h_o,
)
from sglang.kernels.ops.attention.fla.chunk_fwd import (
    chunk_gated_delta_rule_fwd_intra,
)
from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_o
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd

dev = "cuda"
H, DK, DV, BT = 32, 128, 128, 64
SCALE = DK**-0.5


def rel_l2(a, b):
    return (
        torch.linalg.norm(a.float() - b.float()) / (torch.linalg.norm(b.float()) + 1e-9)
    ).item()


def run_case(name, seq_lens):
    torch.manual_seed(42)
    T = sum(seq_lens)
    q = torch.randn(1, T, H, DK, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, T, H, DK, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, T, H, DV, device=dev, dtype=torch.bfloat16)
    raw_g = -torch.rand(1, T, H, device=dev, dtype=torch.float32) * 0.05
    beta = torch.rand(1, T, H, device=dev, dtype=torch.bfloat16).sigmoid()
    cu = torch.tensor(
        [0] + list(torch.tensor(seq_lens).cumsum(0)), device=dev, dtype=torch.long
    )
    N = len(seq_lens)
    qn, kn = l2norm_fwd(q.clone()), l2norm_fwd(k.clone())
    g = chunk_local_cumsum(raw_g, chunk_size=BT, cu_seqlens=cu)

    state0 = torch.randn(N, H, DV, DK, device=dev, dtype=torch.float32) * 0.05
    state_ref, state_fused = state0.clone(), state0.clone()
    idx = torch.arange(N, device=dev, dtype=torch.int32)
    nchunks = [(l + BT - 1) // BT for l in seq_lens]
    tc = torch.tensor(
        [max(0, min(1, n - 1)) for n in nchunks], device=dev, dtype=torch.long
    )
    track_ref = torch.zeros(N, H, DV, DK, device=dev, dtype=torch.float32)
    track_fused = torch.zeros_like(track_ref)

    w, u, A = chunk_gated_delta_rule_fwd_intra(k=kn, v=v, g=g, beta=beta, cu_seqlens=cu)

    h_r, vnew_r = chunk_gated_delta_rule_fwd_h(
        k=kn,
        w=w,
        u=u,
        g=g,
        initial_state=state_ref,
        initial_state_indices=idx,
        cu_seqlens=cu,
        track_state=track_ref,
        track_chunk_idx=tc,
    )
    o_ref = chunk_fwd_o(q=qn, k=kn, v=vnew_r, h=h_r, g=g, scale=SCALE, cu_seqlens=cu)

    o_fused = chunk_gated_delta_rule_fwd_h_o(
        q=qn,
        k=kn,
        w=w,
        u=u,
        g=g,
        scale=SCALE,
        initial_state=state_fused,
        initial_state_indices=idx,
        cu_seqlens=cu,
        track_state=track_fused,
        track_chunk_idx=tc,
    )

    e_o = rel_l2(o_fused, o_ref)
    e_h = rel_l2(state_fused, state_ref)
    e_t = rel_l2(track_fused, track_ref)
    ok = e_o < 2e-2 and e_h < 2e-2 and e_t < 2e-2
    print(
        f"{name:26s} relL2  o={e_o:.2e}  finalstate={e_h:.2e}  track={e_t:.2e}  "
        f"{'OK' if ok else 'FAIL'}",
        flush=True,
    )
    return ok


allok = True
for sl in ([4096], [64], [61], [129], [1024, 777, 256, 65]):
    allok &= run_case(f"seqs={sl}", sl)
print("ALL OK" if allok else "SOME FAILED")
sys.exit(0 if allok else 1)
