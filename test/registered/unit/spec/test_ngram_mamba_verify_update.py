import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestDelayedMambaCommitBatchPairing(CustomTestCase):
    def test_flashinfer_gdn_positional_scratch_moves_to_request_rows(self):
        from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
            copy_verify_intermediate_rows,
        )

        destination = torch.zeros((8, 2, 3), dtype=torch.float32)
        positional = torch.arange(18, dtype=torch.float32).reshape(3, 2, 3)
        rows = torch.tensor([5, 2, 7], dtype=torch.int32)

        copy_verify_intermediate_rows(destination, positional, rows)

        torch.testing.assert_close(destination[rows.long()], positional)

    def test_ple_commit_reads_stable_request_rows(self):
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )

        dst = torch.zeros((1, 8, 2), dtype=torch.float32)
        src = torch.zeros((1, 16, 4, 2), dtype=torch.float32)
        src[0, 11, 2] = torch.tensor([3.0, 7.0])

        HybridLinearAttnBackend._scatter_speculative_state_with_mask(
            dst,
            src,
            torch.tensor([5], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
            torch.tensor([11], dtype=torch.int64),
        )

        torch.testing.assert_close(dst[0, 5], torch.tensor([3.0, 7.0]))

    def test_pp_verify_scratch_uses_stable_request_rows_for_all_backends(self):
        from sglang.srt.layers.attention.linear.utils import (
            select_verify_intermediate_state_indices,
        )

        default = torch.arange(8, dtype=torch.int32)
        req_rows = torch.tensor([17, 23, 31], dtype=torch.int64)
        cache_indices = torch.tensor([4, -1, 9], dtype=torch.int32)

        with patch(
            "sglang.srt.layers.attention.linear.utils.pp_spec_stable_rows_enabled",
            return_value=True,
        ):
            result = select_verify_intermediate_state_indices(
                default, req_rows, cache_indices >= 0, pool_size=64
            )

        # The padded entry goes to row 0, which no request holds.
        torch.testing.assert_close(result, torch.tensor([17, 0, 31], dtype=torch.int32))


class TestMtpVerifyHookSignature(CustomTestCase):
    """Every ``update_mamba_state_after_mtp_verify`` override must accept the full
    keyword call the spec workers make, or it raises TypeError at verify time on
    whatever hardware it serves.

    Parses sources rather than importing: the accelerator backends defining
    overrides are exactly the ones whose deps are absent on most hosts, so an
    import-based check would skip the cases that matter.
    """

    CALL_KWARGS = {
        "last_correct_step_indices",
        "mamba_track_indices",
        "mamba_steps_to_track",
        "model",
        "req_pool_indices",
        "state_slots",
    }
    HOOK = "update_mamba_state_after_mtp_verify"

    def test_all_overrides_accept_the_call_kwargs(self):
        import ast
        import pathlib

        srt = pathlib.Path(next(iter(sglang.srt.__path__)))
        found = []
        for path in srt.rglob("*.py"):
            source = path.read_text()
            # A definition of the hook names it; parse only the files that do.
            if self.HOOK not in source:
                continue
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if node.name != self.HOOK:
                    continue
                args = node.args
                if args.kwarg is not None:
                    continue  # **kwargs passthrough accepts everything
                names = {a.arg for a in args.args} | {a.arg for a in args.kwonlyargs}
                found.append((path.relative_to(srt), node.lineno, names))

        self.assertTrue(found, f"no {self.HOOK} definitions found under sglang.srt")
        for rel, lineno, names in found:
            missing = self.CALL_KWARGS - names
            self.assertFalse(
                missing,
                f"{rel}:{lineno} {self.HOOK} is missing {sorted(missing)}; "
                "the spec workers call this hook by keyword.",
            )


def _ring_cache(ring_len):
    # [layers, slots, heads, ring, dim] D/K cache stand-in for the dispatch gate
    return SimpleNamespace(
        dtype=torch.bfloat16,
        is_cuda=True,
        device=SimpleNamespace(index=0),
        shape=(36, 8, 48, ring_len, 128),
    )


class TestGdnTiledCommitDispatch(CustomTestCase):
    def test_tiled_commit_needs_enough_programs_per_sm(self):
        from sglang.kernels.ops.attention.linear import (
            gdn_replayssm_spec_decode as replay,
        )

        # Qwen3.8 at TP1 and TP4: 36 GDN layers, 16 / 4 key and 48 / 12 value heads.
        ring = _ring_cache(16)
        # 4 V tiles x B x 36 * HV / 4 programs against 16 per SM, 4 with track rows
        cases = (
            (16, 48, False, ((1, False), (2, True), (64, True))),
            (16, 48, True, ((1, True), (64, True))),
            (4, 12, False, ((4, False), (8, True))),
            (4, 12, True, ((1, False), (2, True))),
        )
        with (
            patch.object(torch.version, "hip", None),
            patch.dict(os.environ, {"TRITON_DEFAULT_FP_FUSION": "1"}),
            patch.object(replay, "_bitwise_checked_arch", return_value=True),
            patch.object(replay, "_sm_count", return_value=212),
        ):
            for H, HV, track, batches in cases:
                state = SimpleNamespace(
                    dtype=torch.bfloat16, shape=(36, 8, HV, 128, 128)
                )
                for batch, tiled in batches:
                    self.assertEqual(
                        replay._use_tiled_commit(
                            state, ring, ring, H, HV, 128, 128, batch, track
                        ),
                        tiled,
                        (H, HV, track, batch),
                    )

    def test_tiled_commit_only_where_checked_bit_for_bit(self):
        from sglang.kernels.ops.attention.linear import (
            gdn_replayssm_spec_decode as replay,
        )

        state = SimpleNamespace(dtype=torch.bfloat16, shape=(36, 8, 48, 128, 128))
        # (SM 10.x, ring length, TRITON_DEFAULT_FP_FUSION) -> tiled
        cases = (
            (True, 16, "1", True),
            (False, 16, "1", False),
            (True, 32, "1", False),
            (True, 64, "1", False),
            (True, 16, "0", False),
        )
        with (
            patch.object(torch.version, "hip", None),
            patch.object(replay, "_sm_count", return_value=212),
        ):
            for checked, ring_len, fusion, tiled in cases:
                ring = _ring_cache(ring_len)
                with (
                    patch.object(replay, "_bitwise_checked_arch", return_value=checked),
                    patch.dict(os.environ, {"TRITON_DEFAULT_FP_FUSION": fusion}),
                ):
                    self.assertEqual(
                        replay._use_tiled_commit(
                            state, ring, ring, 16, 48, 128, 128, 64, False
                        ),
                        tiled,
                        (checked, ring_len, fusion),
                    )
class TestReplaySSMFoldPleCommit(CustomTestCase):
    """The ReplaySSM fold-every-commit path replaces the recurrent commit, so it
    must scatter the PLE side states (ngram context + short-conv state) itself --
    their per-step ``intermediate`` scratch is written during verify regardless of
    the flag, and without the scatter the sidecar freezes for the whole run.
    """

    SIZE, SPEC, D, CTX = 6, 4, 8, 4

    def _make_fold_worker(self, dst_indices, conv_state, context):
        target_worker = MagicMock()
        target_worker.model_runner.model = MagicMock()
        req_pool = target_worker.model_runner.req_to_token_pool
        # Upstream moved the mamba pool lookup onto the KV layer router.
        mamba_pool = (
            target_worker.model_runner.token_to_kv_pool.layer_router.part_view.return_value
        )
        mamba_pool.replayssm_spec_fold = True
        mamba_pool.replayssm_is_kda = False
        mamba_pool.replayssm_cache_base = None
        req_pool.get_mamba_indices.return_value = dst_indices
        req_pool.translate_mamba_indices.side_effect = lambda x: x
        req_pool.short_conv_pool.conv_state = None
        req_pool.short_conv_pool.intermediate_conv_state = None
        if conv_state is not None:
            req_pool.short_conv_pool.conv_state = conv_state.unsqueeze(0).unsqueeze(0)
        req_pool.ngram_pool.context = context
        # Encode batch row and tree step into the value so both are observable.
        enc = (
            torch.arange(self.SPEC + 1, dtype=torch.int64).view(-1, 1) * 1000
            + torch.arange(self.D, dtype=torch.int64).view(1, -1) * 10
        )
        req_pool.ngram_pool.intermediate_context = (
            enc.view(self.SPEC + 1, self.D, 1)
            .expand(self.SPEC + 1, self.D, self.CTX)
            .contiguous()
        )
        return target_worker

    def _run(self, target_worker, batch, accept_lens, accept_index):
        with (
            patch(
                "sglang.srt.speculative.spec_utils.mambaish_config",
                return_value={"some": "config"},
            ),
            patch(
                "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_fold."
                "commit_gdn_replayssm_fold_after_verify"
            ) as fold,
        ):
            from sglang.srt.speculative.spec_utils import (
                commit_mamba_states_after_verify,
            )

            commit_mamba_states_after_verify(
                target_worker, batch, accept_lens, accept_index, draft_token_num=self.D
            )
        fold.assert_called_once()
        return fold

    def _batch(self, seq_lens, track_indices=None):
        batch = MagicMock()
        batch.forward_mode.is_idle.return_value = False
        batch.mamba_track_indices = track_indices
        batch.seq_lens = seq_lens
        batch.tree_cache.page_size = 256
        return batch

    def test_fold_scatters_ngram_context_per_batch_row(self):
        # req_pool rows 0..2 map to mamba slots 3, 1, 5; row 2 is padding (-1).
        dst = torch.tensor([3, 1, -1], dtype=torch.int64)
        context = torch.full((self.SIZE + 1, self.CTX), -7, dtype=torch.int64)
        target_worker = self._make_fold_worker(dst, None, context)
        batch = self._batch(torch.tensor([10, 20, 30], dtype=torch.int32))
        batch.req_pool_indices = torch.tensor([0, 1, 2], dtype=torch.int64)
        accept_lens = torch.tensor([3, 1, 1], dtype=torch.int32)
        # 8-wide rows (draft_token_num == self.D); linear chain.
        accept_index = torch.tensor(
            [
                [0, 1, 2, -1, -1, -1, -1, -1],
                [8, -1, -1, -1, -1, -1, -1, -1],
                [16, -1, -1, -1, -1, -1, -1, -1],
            ],
            dtype=torch.int32,
        )

        self._run(target_worker, batch, accept_lens, accept_index)

        # Row 0 accepted 3 of 4 drafts -> step 2 of batch row 0; row 1 -> step 0.
        self.assertEqual(context[3, 0].item(), 0 * 1000 + 2 * 10)
        self.assertEqual(context[1, 0].item(), 1 * 1000 + 0 * 10)
        # The padding row must leave its slot untouched.
        self.assertTrue(torch.equal(context[5], torch.full((self.CTX,), -7)))

    def test_fold_scatters_track_slot_on_interval_crossing(self):
        # Two reqs in slots 3, 1; only the first crosses the 256-token track
        # interval (step 2), the track slot is 4.
        dst = torch.tensor([3, 1], dtype=torch.int64)
        context = torch.full((self.SIZE + 1, self.CTX), -7, dtype=torch.int64)
        target_worker = self._make_fold_worker(dst, None, context)
        batch = self._batch(
            torch.tensor([253, 128], dtype=torch.int32),
            track_indices=torch.tensor([4, -1], dtype=torch.int64),
        )
        batch.req_pool_indices = torch.tensor([0, 1], dtype=torch.int64)
        accept_lens = torch.tensor([4, 3], dtype=torch.int32)
        accept_index = torch.tensor(
            [
                [0, 1, 2, 3, -1, -1, -1, -1],
                [8, 9, 10, -1, -1, -1, -1, -1],
            ],
            dtype=torch.int32,
        )

        with patch(
            "sglang.srt.speculative.spec_utils.mamba_track_grid", return_value=256
        ):
            self._run(target_worker, batch, accept_lens, accept_index)

        # Working slots got the last accepted step; the crossing req also
        # snapshot its interval-boundary step into the track slot.
        self.assertEqual(context[3, 0].item(), 0 * 1000 + 3 * 10)
        self.assertEqual(context[1, 0].item(), 1 * 1000 + 2 * 10)
        self.assertEqual(context[4, 0].item(), 0 * 1000 + 2 * 10)


if __name__ == "__main__":
    unittest.main()
