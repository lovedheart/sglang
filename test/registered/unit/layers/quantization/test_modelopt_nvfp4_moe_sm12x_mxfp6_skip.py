"""CPU unit tests for the sm12x MXFP6 arm's NVFP4 payload skip.

Layers listed in SGLANG_SM12X_MXFP6_LAYERS (env arm) or baked as MXFP6
sidecars in the served checkpoint (baked arm) replace the packed NVFP4
experts at post-load time. ``create_weights`` must therefore never allocate
or fill their NVFP4 payload: the weight loader drops checkpoint writes, the
payload params are allocated zero-sized, and ``_sm12x_mxfp6_shapes`` keeps
the logical shapes as the witness that post-load MXFP6 quantization sizes
itself against. Before this skip, the env arm allocated and loaded the full
payload on every listed layer and freed it in post-load -- peak-VRAM waste,
and the requant path would mis-size if it still read the zero-sized params.

The negative cases keep the skip honest: layers that take neither MXFP6
arm, and MXFP6-tagged layers on a runner other than sm12x_nvfp4_bf16, must
keep the packed NVFP4 payload; an MXFP6-baked checkpoint served on such a
runner must fail fast instead of running the layer off uninitialized data.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

# isort: off
from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptNvFp4FusedMoEMethod,
    _mxfp6_env_tag,
)

# isort: on
from sglang.kernels.ops.moe import sm12x_mxfp6_moe
from sglang.srt.environ import envs
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.offloader import NoopOffloader
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.runtime_context import get_flags
from sglang.test.test_utils import CustomTestCase

# E, hidden, intermediate-per-partition; gated. Sizes stay tiny but keep the
# real packing factors (fp4 2-per-byte, fp8 scale per 16 values).
NUM_EXPERTS = 2
HIDDEN = 64
INTERMEDIATE = 32
GROUP_SIZE = 16
W13_SHAPE = (NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2)
W2_SHAPE = (NUM_EXPERTS, HIDDEN, INTERMEDIATE // 2)
ENV_LAYER_ID = 3


def _make_method(runner_backend=MoeRunnerBackend.SM12X_NVFP4_BF16, **tags):
    """Method built while ``runner_backend`` is the flag, as at load."""
    config = SimpleNamespace(
        use_per_token_activation=False,
        is_w4a16=True,
        is_checkpoint_nvfp4_serialized=True,
        group_size=GROUP_SIZE,
        get_name=lambda: "modelopt_fp4",
    )
    with (
        # A Blackwell platform on any host, as the CPU CI sees it.
        mock.patch.object(modelopt_quant, "is_cuda", return_value=False),
        mock.patch.object(
            modelopt_quant,
            "get_platform",
            return_value=SimpleNamespace(is_blackwell=True),
        ),
        get_flags().moe.override(
            runner_backend=runner_backend, a2a_backend=MoeA2ABackend.NONE
        ),
    ):
        method = ModelOptNvFp4FusedMoEMethod(config)
    for name, value in tags.items():
        setattr(method, name, value)
    return method


def _create_layer(method, *, offloader=None):
    layer = FusedMoE.__new__(FusedMoE)
    torch.nn.Module.__init__(layer)
    layer.quant_method = method
    layer.moe_runner_config = MoeRunnerConfig(is_gated=True)
    layer.num_local_experts = NUM_EXPERTS
    layer.num_experts = NUM_EXPERTS
    with mock.patch.object(
        modelopt_quant,
        "get_offloader",
        return_value=NoopOffloader() if offloader is None else offloader,
    ):
        method.create_weights(
            layer,
            num_experts=NUM_EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE,
            params_dtype=torch.bfloat16,
        )
    return layer


def _assert_payload_skipped(test, layer):
    test.assertEqual(layer._sm12x_mxfp6_shapes, (W13_SHAPE, W2_SHAPE))
    for name in (
        "w13_weight",
        "w2_weight",
        "w13_weight_scale",
        "w2_weight_scale",
    ):
        test.assertEqual(getattr(layer, name).numel(), 0, name)
    test.assertIsNone(layer.w13_blockscale_swizzled)
    test.assertIsNone(layer.w2_blockscale_swizzled)
    # A checkpoint-sized write is swallowed, leaving the payload empty.
    loader = layer.w13_weight.weight_loader
    test.assertIsNotNone(loader)
    test.assertIsNone(
        loader(layer.w13_weight, torch.zeros(W13_SHAPE, dtype=torch.uint8))
    )
    test.assertEqual(layer.w13_weight.numel(), 0)


class _FakeSrcFile:
    """safe_open stand-in serving fake BF16 experts: (2I, H) for
    gate_up_proj, (H, I) for down_proj."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_slice(self, key):
        shape = (
            (2 * INTERMEDIATE, HIDDEN)
            if "gate_up_proj" in key
            else (HIDDEN, INTERMEDIATE)
        )

        class _Slice:
            def __getitem__(_self, e):
                return torch.zeros(shape, dtype=torch.bfloat16)

        return _Slice()


class _MarkedSrcFile(_FakeSrcFile):
    """_FakeSrcFile that stamps a slice 1.0 when its key comes from a draft
    subtree, so a test can see which key the attach actually read."""

    def get_slice(self, key):
        shape = (
            (2 * INTERMEDIATE, HIDDEN)
            if "gate_up_proj" in key
            else (HIDDEN, INTERMEDIATE)
        )
        marker = 1.0 if "mtp." in key else 0.0

        class _Slice:
            def __getitem__(_self, e):
                return torch.full(shape, marker, dtype=torch.bfloat16)

        return _Slice()


class TestSm12xMxfp6PayloadSkip(CustomTestCase):
    def _tagged_layer(self, **tags):
        method = _make_method(**tags)
        return _create_layer(method)

    def test_env_tagged_layer_never_loads_nvfp4_payload(self):
        """An SGLANG_SM12X_MXFP6_LAYERS-tagged layer keeps no NVFP4 payload.

        Red before the fix: create_weights allocated (and the checkpoint
        loader filled) the full packed payload, which post-load requantizing
        then discarded.
        """
        _assert_payload_skipped(
            self, self._tagged_layer(mxfp6_env_layer_id=ENV_LAYER_ID)
        )

    def test_baked_tagged_layer_never_loads_nvfp4_payload(self):
        """The checkpoint-baked MXFP6 arm skips the payload the same way."""
        _assert_payload_skipped(self, self._tagged_layer(mxfp6_baked_layer_id=1))

    def test_mxfp6_scale2_placeholders_stay_float32_under_bf16_default(self):
        """At load, create_weights runs under set_default_torch_dtype of the
        checkpoint dtype; the zeros standing in for the never-read global
        scales must still honor the float32 contract of loaded scales."""
        with set_default_torch_dtype(torch.bfloat16):
            layer = self._tagged_layer(mxfp6_env_layer_id=ENV_LAYER_ID)
        self.assertEqual(layer.w13_weight_scale_2.dtype, torch.float32)
        self.assertEqual(layer.w2_weight_scale_2.dtype, torch.float32)

    def test_mxfp6_layer_on_megamoe_a2a_raises(self):
        """MegaMoE weight prep reads the packed payload's shape; the MXFP6
        arm allocates it zero-sized, so the combo must fail fast."""
        method = _make_method(mxfp6_env_layer_id=ENV_LAYER_ID)
        with mock.patch.object(
            modelopt_quant,
            "get_moe_a2a_backend",
            return_value=MoeA2ABackend.MEGAMOE,
        ):
            with self.assertRaisesRegex(ValueError, "megamoe"):
                _create_layer(method)

    def test_env_tagged_layer_skips_swizzle_placeholders_with_a_real_offloader(
        self,
    ):
        """Zero-sized scales must not be swizzled just because an offloader
        would register swizzled placeholders by name."""
        layer = _create_layer(
            _make_method(mxfp6_env_layer_id=ENV_LAYER_ID), offloader=mock.Mock()
        )
        self.assertIsNone(layer.w13_blockscale_swizzled)
        self.assertIsNone(layer.w2_blockscale_swizzled)

    def test_untagged_layer_keeps_nvfp4_payload(self):
        """The skip must not fire for layers that take neither MXFP6 arm."""
        layer = self._tagged_layer()
        self.assertEqual(tuple(layer.w13_weight.shape), W13_SHAPE)
        self.assertEqual(tuple(layer.w2_weight.shape), W2_SHAPE)
        self.assertFalse(hasattr(layer, "_sm12x_mxfp6_shapes"))

    def test_env_tag_on_other_backend_keeps_nvfp4_payload(self):
        """A stale SGLANG_SM12X_MXFP6_LAYERS must not strip the payload from
        a layer whose runner still reads it."""
        method = _make_method(
            runner_backend=MoeRunnerBackend.MARLIN, mxfp6_env_layer_id=ENV_LAYER_ID
        )
        self.assertFalse(method._takes_sm12x_mxfp6())
        layer = _create_layer(method)
        self.assertGreater(layer.w13_weight.numel(), 0)
        self.assertFalse(hasattr(layer, "_sm12x_mxfp6_shapes"))

    def test_baked_tag_on_other_backend_raises(self):
        """A baked-MXFP6 checkpoint on a non-sm12x runner is a misconfig:
        fail fast instead of serving the layer off uninitialized scales."""
        method = _make_method(
            runner_backend=MoeRunnerBackend.MARLIN, mxfp6_baked_layer_id=1
        )
        with self.assertRaises(ValueError):
            _create_layer(method)

    def test_env_tag_parses_layer_list_and_skips_draft(self):
        """The wiring that sets mxfp6_env_layer_id lists target layers only:
        a draft (mtp.*) renumbers from 0 and must never take the arm."""
        with envs.SGLANG_SM12X_MXFP6_LAYERS.override("0,5"):
            hit = _make_method()
            _mxfp6_env_tag(hit, "model.layers.5.mlp.experts")
            self.assertEqual(hit.mxfp6_env_layer_id, 5)

            draft = _make_method()
            _mxfp6_env_tag(draft, "mtp.layers.0.mlp.experts")
            self.assertIsNone(draft.mxfp6_env_layer_id)

    def test_env_attach_sizes_requantizing_from_the_shape_witness(self):
        """Post-load requantizing reads the BF16 source with the witness
        shapes, not the zero-sized payload params.

        Red if the env arm reverts to ``layer.w13_weight.shape``: it would
        then quantize 0 experts at (0, 0).
        """
        method = _make_method(mxfp6_env_layer_id=ENV_LAYER_ID)
        layer = _create_layer(method)
        with tempfile.TemporaryDirectory() as src:
            with open(f"{src}/model.safetensors.index.json", "w") as fh:
                json.dump(
                    {
                        "weight_map": {
                            f"model.layers.{ENV_LAYER_ID}.mlp.experts.{suffix}": "s.safetensors"
                            for suffix in ("gate_up_proj", "down_proj")
                        }
                    },
                    fh,
                )
            calls = []

            def fake_quantize(w):
                calls.append(tuple(w.shape))
                rows, cols = w.shape
                return [torch.zeros(rows, cols)], torch.zeros(rows, cols // 32)

            with (
                envs.SGLANG_SM12X_BF16_SRC.override(src),
                mock.patch("safetensors.safe_open", return_value=_FakeSrcFile()),
                mock.patch.object(
                    sm12x_mxfp6_moe, "quantize_mxfp6", side_effect=fake_quantize
                ),
            ):
                self.assertTrue(method._maybe_attach_sm12x_mxfp6(layer))
        # E experts per projection, quantized at the witness (rows, cols).
        self.assertEqual(
            calls,
            [(2 * INTERMEDIATE, HIDDEN)] * NUM_EXPERTS
            + [(HIDDEN, INTERMEDIATE)] * NUM_EXPERTS,
        )

    def _env_attach(self, src, index, src_file):
        """Run the env arm's post-load requant against a fake BF16 source;
        returns the first element of every expert tensor it quantized."""
        method = _make_method(mxfp6_env_layer_id=ENV_LAYER_ID)
        layer = _create_layer(method)
        seen = []

        def fake_quantize(w):
            seen.append(float(w[0, 0]))
            rows, cols = w.shape
            return [torch.zeros(rows, cols)], torch.zeros(rows, cols // 32)

        with open(f"{src}/model.safetensors.index.json", "w") as fh:
            json.dump({"weight_map": index}, fh)
        with (
            envs.SGLANG_SM12X_BF16_SRC.override(src),
            mock.patch("safetensors.safe_open", return_value=src_file),
            mock.patch.object(
                sm12x_mxfp6_moe, "quantize_mxfp6", side_effect=fake_quantize
            ),
        ):
            self.assertTrue(method._maybe_attach_sm12x_mxfp6(layer))
        return seen

    def test_env_attach_never_reads_draft_layer_keys(self):
        """mtp.layers.<same id> holds a different tensor, so the target
        model's key must win even when the draft one comes first."""
        index = {}
        for suffix in ("gate_up_proj", "down_proj"):
            index[f"mtp.layers.{ENV_LAYER_ID}.mlp.experts.{suffix}"] = "s.safetensors"
            index[f"model.layers.{ENV_LAYER_ID}.mlp.experts.{suffix}"] = "s.safetensors"
        with tempfile.TemporaryDirectory() as src:
            seen = self._env_attach(src, index, _MarkedSrcFile())
        self.assertEqual(len(seen), 2 * NUM_EXPERTS)
        self.assertEqual(set(seen), {0.0}, "the attach read a draft subtree tensor")

    def test_env_attach_reports_a_missing_source_key(self):
        """Only the draft's tensors exist: name the missing key instead of
        letting next() raise StopIteration."""
        index = {
            f"mtp.layers.{ENV_LAYER_ID}.mlp.experts.{suffix}": "s.safetensors"
            for suffix in ("gate_up_proj", "down_proj")
        }
        with tempfile.TemporaryDirectory() as src:
            with self.assertRaises(RuntimeError) as ctx:
                self._env_attach(src, index, _FakeSrcFile())
        self.assertIn(f"layers.{ENV_LAYER_ID}", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=3)
