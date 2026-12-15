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
    # FusedMoE sets the parallel widths at construction; the requantizing arms
    # read them to refuse a sharded layout.
    layer.moe_ep_size = 1
    layer.moe_tp_size = 1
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
            def get_shape(_self):
                return list(shape)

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
            def get_shape(_self):
                return list(shape)

            def __getitem__(_self, e):
                return torch.full(shape, marker, dtype=torch.bfloat16)

        return _Slice()


class _LayoutSrcFile:
    """safe_open stand-in for a BF16 source whose expert tensors the test owns,
    keyed by the index tail after ``mlp.experts.``. Serves both the stacked
    (get_slice + expert index) and the per-expert (get_tensor) read styles."""

    def __init__(self, tensors):
        self.tensors = tensors
        self.read: list[str] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_tensor(self, key):
        self.read.append(key)
        # Works for both expert-name spellings a source may use.
        return self.tensors[key.split(".experts.")[1]]

    def get_slice(self, key):
        return _AsSlice(self.get_tensor(key))


class _AsSlice:
    """A tensor wearing the PySafeSlice interface the arm actually uses:
    ``get_shape()`` and integer indexing, and deliberately no ``.shape``."""

    def __init__(self, tensor):
        self._tensor = tensor

    def get_shape(self):
        return list(self._tensor.shape)

    def __getitem__(self, e):
        return self._tensor[e]


def _identity_quantize(w):
    """quantize_mxfp6 stand-in that keeps the rows, so a test can read the
    expert and gate/up order back out of the assembled payload."""
    return [w.to(torch.float32)], w.abs().amax(dim=1, keepdim=True).repeat(
        1, w.shape[1] // 32
    )


class TestSm12xMxfp6PayloadSkip(CustomTestCase):
    def _tagged_layer(self, **tags):
        method = _make_method(**tags)
        return _create_layer(method)

    def test_env_attach_reports_a_stacked_source_with_too_few_experts(self):
        """A stacked source shorter than the layer must be named, not raised as a
        bare IndexError from the slice."""
        too_few = {
            "gate_up_proj": torch.zeros(
                NUM_EXPERTS - 1, 2 * INTERMEDIATE, HIDDEN, dtype=torch.bfloat16
            ),
            "down_proj": torch.zeros(
                NUM_EXPERTS - 1, HIDDEN, INTERMEDIATE, dtype=torch.bfloat16
            ),
        }
        with self.assertRaises(RuntimeError) as ctx:
            self._attach_from(
                too_few,
                [
                    f"model.layers.{ENV_LAYER_ID}.mlp.experts.{suffix}"
                    for suffix in ("gate_up_proj", "down_proj")
                ],
            )
        self.assertIn(f"stores {NUM_EXPERTS - 1} experts", str(ctx.exception))

    def test_env_attach_reads_through_the_shared_source(self):
        """The MXFP6 arm requantizes through the same `ExpertSource` the W5A8 arm
        uses; a second copy of the layout probe is what let the two arms disagree
        about which BF16 sources were readable."""
        from sglang.srt.layers.quantization import mxfp5_w5a8

        seen = []
        real = mxfp5_w5a8.ExpertSource.matrix

        def spy(self, expert, name, rows, cols):
            seen.append(name)
            return real(self, expert, name, rows, cols)

        per_expert = {
            f"{e}.{name}.weight": torch.zeros(
                (INTERMEDIATE, HIDDEN)
                if name in ("gate_proj", "up_proj")
                else (HIDDEN, INTERMEDIATE),
                dtype=torch.bfloat16,
            )
            for e in range(NUM_EXPERTS)
            for name in ("gate_proj", "up_proj", "down_proj")
        }
        with mock.patch.object(mxfp5_w5a8.ExpertSource, "matrix", spy):
            self._attach_from(
                per_expert,
                [
                    f"model.layers.{ENV_LAYER_ID}.mlp.experts.{e}.{name}.weight"
                    for e in range(NUM_EXPERTS)
                    for name in ("gate_proj", "up_proj", "down_proj")
                ],
            )
        self.assertEqual(set(seen), {"gate_proj", "up_proj", "down_proj"})
        self.assertEqual(len(seen), 3 * NUM_EXPERTS)

    def test_env_attach_closes_its_shards_when_a_check_fails(self):
        """A failed fill must still close the source: the arm owns the handle in an
        ExitStack, and a leaked shard file would outlive the error."""

        class _ClosingSrc(_LayoutSrcFile):
            def __init__(self, tensors):
                super().__init__(tensors)
                self.closed = False

            def __exit__(self, *exc):
                self.closed = True
                return False

        def too_few_rows(w):  # fails the rows check on both weights
            rows, cols = w.shape
            return [torch.zeros(rows // 4, cols)], torch.zeros(rows // 4, cols // 32)

        per_expert = {
            "0.gate_proj.weight": torch.zeros(
                INTERMEDIATE, HIDDEN, dtype=torch.bfloat16
            ),
            "0.up_proj.weight": torch.zeros(INTERMEDIATE, HIDDEN, dtype=torch.bfloat16),
            "0.down_proj.weight": torch.zeros(
                HIDDEN, INTERMEDIATE, dtype=torch.bfloat16
            ),
        }
        src = _ClosingSrc(per_expert)
        with mock.patch.object(
            sm12x_mxfp6_moe, "quantize_mxfp6", side_effect=too_few_rows
        ):
            with self.assertRaises(RuntimeError):
                self._attach_from(
                    per_expert,
                    [
                        f"model.layers.{ENV_LAYER_ID}.mlp.experts.{e}.{suffix}.weight"
                        for e in range(1)
                        for suffix in ("gate_proj", "up_proj", "down_proj")
                    ],
                    src_file=src,
                    num_experts=1,
                )
        self.assertTrue(src.closed, "the arm left its safetensors handle open")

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

    def _attach_from(self, tensors, index, src_file=None, **layer_attrs):
        """Run the env arm against a source whose expert tensors are ``tensors``,
        on a layer whose ``layer_attrs`` override the fixture's. ``src_file``
        replaces the source stand-in when a test needs its own."""
        method = _make_method(mxfp6_env_layer_id=ENV_LAYER_ID)
        layer = _create_layer(method)
        for name, value in layer_attrs.items():
            if name == "is_gated":
                layer.moe_runner_config.is_gated = value
            else:
                setattr(layer, name, value)
        own_src = _LayoutSrcFile(tensors)
        src_file = src_file or own_src
        with tempfile.TemporaryDirectory() as src:
            with open(f"{src}/model.safetensors.index.json", "w") as fh:
                json.dump({"weight_map": {k: "s.safetensors" for k in index}}, fh)
            with (
                envs.SGLANG_SM12X_BF16_SRC.override(src),
                mock.patch("safetensors.safe_open", return_value=src_file),
                mock.patch.object(
                    sm12x_mxfp6_moe, "quantize_mxfp6", side_effect=_identity_quantize
                ),
            ):
                self.assertTrue(method._maybe_attach_sm12x_mxfp6(layer))
        return layer, src_file

    def test_env_attach_reads_a_per_expert_bf16_source(self):
        """A per-expert export (each expert owning gate_proj/up_proj/down_proj) is
        the layout HF MoE checkpoints ship; the arm must requantize from it, in
        the [gate rows; up rows] order the w13 kernel expects.

        Red before the fix: the arm asked for a stacked gate_up_proj tensor, found
        none, and raised for every layer of such a checkpoint.
        """
        tensors, index = {}, {}
        base = f"model.layers.{ENV_LAYER_ID}.mlp.experts."
        for e in range(NUM_EXPERTS):
            for name, shape, value in (
                ("gate_proj", (INTERMEDIATE, HIDDEN), 1.0),
                ("up_proj", (INTERMEDIATE, HIDDEN), 2.0),
                ("down_proj", (HIDDEN, INTERMEDIATE), 3.0),
            ):
                key = f"{base}{e}.{name}.weight"
                index[key] = "s.safetensors"
                tensors[f"{e}.{name}.weight"] = torch.full(
                    shape, value + e / 10, dtype=torch.bfloat16
                )
        layer, src_file = self._attach_from(tensors, index)
        self.assertEqual(len(src_file.read), 3 * NUM_EXPERTS)
        w13 = layer.mxfp6_w13[0][0]
        for e in range(NUM_EXPERTS):
            rows = e * 2 * INTERMEDIATE
            for half, value in enumerate((1.0, 2.0)):
                self.assertEqual(
                    w13[
                        rows + half * INTERMEDIATE : rows + (half + 1) * INTERMEDIATE
                    ].tolist(),
                    torch.full(
                        (INTERMEDIATE, HIDDEN),
                        value + e / 10,
                        dtype=torch.bfloat16,
                    ).tolist(),
                    f"the {'gate' if half == 0 else 'up'} rows are not w13 half "
                    f"{half} of this expert",
                )

    def test_stacked_and_per_expert_sources_give_the_same_payload(self):
        """The two BF16 layouts hold the same weights, so they must requantize to
        byte-identical planes: the only difference is whether gate and up arrive
        pre-concatenated or get stacked here."""
        base = f"model.layers.{ENV_LAYER_ID}.mlp.experts."
        gate = torch.stack(
            [
                torch.full((INTERMEDIATE, HIDDEN), 1.0 + e / 10, dtype=torch.bfloat16)
                for e in range(NUM_EXPERTS)
            ]
        )
        up = torch.stack(
            [
                torch.full((INTERMEDIATE, HIDDEN), 2.0 + e / 10, dtype=torch.bfloat16)
                for e in range(NUM_EXPERTS)
            ]
        )
        down = torch.stack(
            [
                torch.full((HIDDEN, INTERMEDIATE), 3.0 + e / 10, dtype=torch.bfloat16)
                for e in range(NUM_EXPERTS)
            ]
        )
        stacked_tensors = {
            "gate_up_proj": torch.cat([gate, up], 1).view(
                NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN
            ),
            "down_proj": down,
        }
        stacked_layer, _ = self._attach_from(
            stacked_tensors,
            {f"{base}{k}": "s.safetensors" for k in stacked_tensors},
        )
        per_expert_tensors = {
            f"{e}.{name}.weight": w[e]
            for e in range(NUM_EXPERTS)
            for name, w in (
                ("gate_proj", gate),
                ("up_proj", up),
                ("down_proj", down),
            )
        }
        per_expert_layer, _ = self._attach_from(
            per_expert_tensors,
            {f"{base}{k}": "s.safetensors" for k in per_expert_tensors},
        )
        for a, b, what in (
            (stacked_layer.mxfp6_w13, per_expert_layer.mxfp6_w13, "w13"),
            (stacked_layer.mxfp6_w2, per_expert_layer.mxfp6_w2, "w2"),
        ):
            self.assertTrue(
                torch.equal(a[0][0], b[0][0]), f"{what} planes differ by source layout"
            )
            self.assertTrue(
                torch.equal(a[1], b[1]), f"{what} scales differ by source layout"
            )

    def test_env_arm_rejects_a_sharded_layer(self):
        """The env arm reads the source by *local* expert id, so under ep/tp every
        rank but one requantizes the wrong experts while every shape check still
        passes. Refuse that, as the W5A8 arm does."""
        base = f"model.layers.{ENV_LAYER_ID}.mlp.experts."
        tensors = {
            "gate_up_proj": torch.zeros(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN),
            "down_proj": torch.zeros(NUM_EXPERTS, HIDDEN, INTERMEDIATE),
        }
        with tempfile.TemporaryDirectory() as src:
            with self.assertRaises(NotImplementedError) as ctx:
                self._attach_from(
                    tensors,
                    {f"{base}{k}": "s.safetensors" for k in tensors},
                    moe_ep_size=2,
                )
        self.assertIn("ep=2", str(ctx.exception))

    def test_env_arm_reads_a_bare_name_bf16_source(self):
        """The served module path and the BF16 source are written by different
        tools, so a bare `layers.<id>.experts.` source must read even though the
        stacked spelling is the common one.

        Red before the fix: only `layers.<id>.mlp.experts.` was probed, so a
        bare-name source was named as a layer and then failed to load."""
        base = f"model.layers.{ENV_LAYER_ID}.experts."
        tensors, index = {}, {}
        for e in range(NUM_EXPERTS):
            for name, shape, value in (
                ("gate_proj", (INTERMEDIATE, HIDDEN), 1.0),
                ("up_proj", (INTERMEDIATE, HIDDEN), 2.0),
                ("down_proj", (HIDDEN, INTERMEDIATE), 3.0),
            ):
                tensors[f"{e}.{name}.weight"] = torch.full(
                    shape, value + e / 10, dtype=torch.bfloat16
                )
                index[f"{base}{e}.{name}.weight"] = "s.safetensors"
        layer, src_file = self._attach_from(tensors, index)
        self.assertEqual(len(src_file.read), 3 * NUM_EXPERTS)
        self.assertEqual(layer.mxfp6_w13[0][0].shape[0], NUM_EXPERTS * 2 * INTERMEDIATE)

    def test_env_arm_rejects_an_already_quantized_source(self):
        """float8_e4m3fn.is_floating_point() is True, so only a dtype whitelist
        keeps a mis-pointed FP8 checkpoint from being requantized on top of its own
        quantization error."""
        base = f"model.layers.{ENV_LAYER_ID}.mlp.experts."
        tensors = {
            "gate_up_proj": torch.zeros(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN).to(
                torch.float8_e4m3fn
            ),
            "down_proj": torch.zeros(NUM_EXPERTS, HIDDEN, INTERMEDIATE).to(
                torch.float8_e4m3fn
            ),
        }
        with tempfile.TemporaryDirectory() as src:
            with self.assertRaises(RuntimeError) as ctx:
                self._attach_from(
                    tensors, {f"{base}{k}": "s.safetensors" for k in tensors}
                )
        self.assertIn("float8", str(ctx.exception))

    def test_env_arm_rejects_a_non_gated_layer_with_a_per_expert_source(self):
        """Splitting w13 into gate_proj / up_proj means nothing for a non-gated
        MLP, so say that instead of reading it as two halves."""
        base = f"model.layers.{ENV_LAYER_ID}.mlp.experts."
        tensors = {
            f"{e}.{name}.weight": torch.zeros(
                INTERMEDIATE if name != "down_proj" else HIDDEN,
                HIDDEN if name != "down_proj" else INTERMEDIATE,
                dtype=torch.bfloat16,
            )
            for e in range(NUM_EXPERTS)
            for name in ("gate_proj", "up_proj", "down_proj")
        }
        with tempfile.TemporaryDirectory() as src:
            with self.assertRaises(RuntimeError) as ctx:
                self._attach_from(
                    tensors,
                    {f"{base}{k}": "s.safetensors" for k in tensors},
                    is_gated=False,
                )
        self.assertIn("not gated", str(ctx.exception))

    def test_env_attach_names_the_layout_it_expected(self):
        """Expert tensors exist but in neither readable projection layout, so the
        error must name both spellings it looked for, not just one."""
        base = f"model.layers.{ENV_LAYER_ID}.mlp.experts."
        with tempfile.TemporaryDirectory() as src:
            with self.assertRaises(RuntimeError) as ctx:
                self._attach_from(
                    {"0.down_proj.weight": torch.zeros(HIDDEN, INTERMEDIATE)},
                    {f"{base}0.down_proj.weight": "s.safetensors"},
                )
        msg = str(ctx.exception)
        self.assertIn("gate_up_proj", msg)
        self.assertIn("gate_proj", msg)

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
