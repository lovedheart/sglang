"""Bit-exactness of the fused h+o scan (SGLANG_GDN_FUSED_HO=1) against the
two-kernel reference (chunk_gated_delta_rule_fwd_h + chunk_fwd_o).

The fused path keeps the FP32 state in registers and consumes v_new
in-register, so it must return the same o, the same in-place pool update, and
the same fp32 track snapshot as the reference on the production path (bf16
pool updated in place). torch.equal, not a tolerance: the reference
recurrence is also FP32-in-registers, so any divergence is a real
regression, not noise.
"""

import os
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from sglang.kernels.ops.attention.fla.chunk_fused_h_o import (
    chunk_gated_delta_rule_fwd_h_o,
)
from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_o
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-large")

BT = 64


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestGDNFusedHO(CustomTestCase):
    def _inputs(self, seq_lens, H, DK, DV):
        torch.manual_seed(42)
        dev = "cuda"
        T = sum(seq_lens)
        q = torch.randn(1, T, H, DK, device=dev, dtype=torch.bfloat16)
        k = torch.randn(1, T, H, DK, device=dev, dtype=torch.bfloat16)
        v = torch.randn(1, T, H, DV, device=dev, dtype=torch.bfloat16)
        g = -torch.rand(1, T, H, device=dev, dtype=torch.float32) * 0.05
        beta = torch.rand(1, T, H, device=dev, dtype=torch.bfloat16).sigmoid()
        cu = torch.tensor(
            [0] + list(torch.tensor(seq_lens).cumsum(0)), device=dev, dtype=torch.long
        )
        return q, k, v, g, beta, cu

    def _prep(self, k, v, g, beta, cu):
        g = chunk_local_cumsum(g, chunk_size=BT, cu_seqlens=cu)
        w, u, _ = chunk_gated_delta_rule_fwd_intra(
            k=k, v=v, g=g, beta=beta, cu_seqlens=cu
        )
        return g, w, u

    def _assert_bit_exact(self, seq_lens, H, DK, DV, track_at=None, inplace=True):
        q, k, v, g, beta, cu = self._inputs(seq_lens, H, DK, DV)
        # Production normalizes q/k before the chunk pipeline (l2norm owns that
        # rounding step on the real path); without it solve_tril diverges to NaN.
        q, k = l2norm_fwd(q.clone()), l2norm_fwd(k.clone())
        g, w, u = self._prep(k, v, g, beta, cu)
        N = len(seq_lens)
        # bf16 pool updated in place — the production dtype.
        state0 = (torch.randn(N, H, DV, DK, device="cuda") * 0.05).to(torch.bfloat16)
        idx = torch.arange(N, device="cuda", dtype=torch.int32)
        tc = (
            None
            if track_at is None
            else torch.tensor(
                [max(0, min(track_at, (l + BT - 1) // BT - 1)) for l in seq_lens],
                device="cuda",
                dtype=torch.long,
            )
        )

        state_ref = state0.clone()
        track_ref = (
            None
            if track_at is None
            else torch.zeros(N, H, DV, DK, device="cuda", dtype=torch.float32)
        )
        h, v_new = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=state_ref,
            initial_state_indices=idx,
            cu_seqlens=cu,
            inplace_update=inplace,
            track_state=track_ref,
            track_chunk_idx=tc,
        )
        o_ref = chunk_fwd_o(q=q, k=k, v=v_new, h=h, g=g, scale=DK**-0.5, cu_seqlens=cu)

        state_fused = state0.clone()
        track_fused = (
            None
            if track_at is None
            else torch.zeros(N, H, DV, DK, device="cuda", dtype=torch.float32)
        )
        o_fused = chunk_gated_delta_rule_fwd_h_o(
            q=q,
            k=k,
            w=w,
            u=u,
            g=g,
            scale=DK**-0.5,
            initial_state=state_fused,
            initial_state_indices=idx,
            cu_seqlens=cu,
            inplace_update=inplace,
            track_state=track_fused,
            track_chunk_idx=tc,
            bv=64,
            num_warps=4,
            num_stages=2,
        )

        self.assertTrue(torch.equal(o_ref, o_fused), f"o diverged for seqs={seq_lens}")
        self.assertTrue(
            torch.equal(state_ref, state_fused),
            f"pool state diverged for seqs={seq_lens}",
        )
        if track_ref is not None:
            self.assertTrue(
                torch.equal(track_ref, track_fused),
                f"track snapshot diverged for seqs={seq_lens}",
            )

    @torch.inference_mode()
    def test_bit_exact_qwen_shapes(self):
        for sl in ([4096], [64], [61], [129], [1024, 777, 256, 65]):
            with self.subTest(seqs=sl):
                self._assert_bit_exact(sl, H=32, DK=128, DV=128)

    @torch.inference_mode()
    def test_bit_exact_track_snapshot(self):
        self._assert_bit_exact([1024, 512], H=16, DK=128, DV=128, track_at=1)

    @torch.inference_mode()
    def test_bit_exact_k64_and_noinplace(self):
        self._assert_bit_exact([256], H=16, DK=64, DV=64)
        self._assert_bit_exact([300], H=16, DK=128, DV=128, inplace=False)

    def _dispatch_run(self, seq_lens, *, fused, mapped=False, q_requires_grad=False):
        """One chunk_gated_delta_rule() call with the env gate toggled, returning
        the (output, pool, track, h) that gdn_backend actually consumes. Inputs are
        re-seeded, so the two runs see identical data."""
        q, k, v, g, beta, cu = self._inputs(seq_lens, H=16, DK=128, DV=128)
        if q_requires_grad:
            q = q.detach().requires_grad_(True)
        N = len(seq_lens)
        state = (torch.randn(N, 16, 128, 128, device="cuda") * 0.05).to(torch.bfloat16)
        idx = torch.arange(N, device="cuda", dtype=torch.int32)
        tc = torch.full((N,), 1, device="cuda", dtype=torch.long)
        track = torch.zeros(N, 16, 128, 128, device="cuda", dtype=torch.float32)
        out = output_indices = None
        if mapped:
            # MIS-style mapped output: every token lands on a scattered row of a
            # larger, zeroed bucket (the path the fused kernel writes through
            # output_indices instead of its own [B, T, H, V] slab).
            out = torch.zeros(
                1, 2 * sum(seq_lens), 16, 128, device="cuda", dtype=torch.bfloat16
            )
            output_indices = torch.randperm(out.shape[1], device="cuda")[
                : sum(seq_lens)
            ].to(torch.int32)
        with patch.dict(os.environ, {"SGLANG_GDN_FUSED_HO": "1" if fused else "0"}):
            o, _, h = chunk_gated_delta_rule(
                q,
                k,
                v,
                g,
                beta,
                scale=128**-0.5,
                initial_state=state,
                initial_state_indices=idx,
                cu_seqlens=cu,
                use_qk_l2norm_in_kernel=True,
                track_state=track,
                track_chunk_idx=tc,
                out=out,
                output_indices=output_indices,
            )
        return (out if mapped else o), state, track, h

    @torch.inference_mode()
    def test_dispatch_gate_matches_reference(self):
        """chunk.py's gate (env flag, CUDA device, no grad-needing input) must route
        to the fused scan without changing anything the caller consumes, and the
        fused branch must hand back h=None: the fp32 track snapshot is what replaces
        the per-chunk buffer the unfused path materializes."""
        for mapped in (False, True):
            with self.subTest(mapped=mapped):
                ref = self._dispatch_run([777, 300], fused=False, mapped=mapped)
                fused = self._dispatch_run([777, 300], fused=True, mapped=mapped)
                self.assertIsNotNone(ref[3], "unfused path must return per-chunk h")
                self.assertIsNone(fused[3], "fused path must not materialize h")
                self.assertTrue(torch.equal(ref[0], fused[0]), "o diverged")
                self.assertTrue(torch.equal(ref[1], fused[1]), "pool state diverged")
                self.assertTrue(torch.equal(ref[2], fused[2]), "track diverged")
                self.assertTrue(fused[2].abs().sum() > 0, "track snapshot left empty")

    def test_grad_needing_input_routes_unfused(self):
        """A grad-needing input must stay on the two-kernel path whose h/v_new
        buffers a backward pass consumes. is_grad_enabled() is vacuous inside
        autograd.Function.forward and l2norm/cumsum rebind q/k/g to grad-free
        intermediates, so forward() has to read ctx.needs_input_grad on the
        original arguments — and with use_qk_l2norm_in_kernel=True (the production
        prefill setting) that is the only signal left."""
        ref = self._dispatch_run([777, 300], fused=False)
        with torch.enable_grad():
            grad = self._dispatch_run([777, 300], fused=True, q_requires_grad=True)
        self.assertIsNotNone(grad[3], "grad-needing q must not take the fused path")
        self.assertTrue(torch.equal(ref[3][0], grad[3][0]), "reference h diverged")


if __name__ == "__main__":
    unittest.main(verbosity=2)
