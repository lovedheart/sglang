"""CPU tests for the mxfp5_w5a8 (W5A8_E2M2_UE8M0) method: checkpoint parsing
and the BF16-on-the-fly requantization arm.

The W5A8 checkpoint is detected from ``hf_quant_config.json`` (or a
``config.json`` quantization_config naming the method), its packing rules are
arithmetic, and requantization reads safetensors on CPU, so every path here
runs without a GPU.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe.sm12x_w5a8_moe import (
    _W5_MIDPOINTS,
    quantize_w5a8,
)
from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization import (
    BASE_QUANTIZATION_METHODS,
    get_quantization_config,
)
from sglang.srt.layers.quantization.mxfp5_w5a8 import (
    SM12X_DISCARDED_WEIGHT_NAMES,
    Mxfp5W5A8Config,
    Mxfp5W5A8MoEMethod,
    _discard_weight,
    _packed_cols,
    _w5a8_requant_layer_id,
)
from sglang.test.test_utils import CustomTestCase

# hf_quant_config.json emitted by build_w5_ckpt.py for Ling-3.0-tiny-W5A8.
HF_QUANT_CONFIG = {
    "quantization": {
        "quant_algo": "W5A8_E2M2_UE8M0",
        "block": [32, 32],
        "grid": "E2M2",
        "packed": "5bit-row",
    },
    "producer": {"name": "build_w5_ckpt.py"},
}

# Tile maxima exactly on, and just either side of, the 0.75 significand that
# picks the exponent branch: frexp(6.0) = (0.75, 3), frexp(1.5) = (0.75, 2).
_MANT_TIE_WEIGHT = torch.zeros(64, 64, dtype=torch.float32)
_MANT_TIE_WEIGHT[3, 5] = -6.0
_MANT_TIE_WEIGHT[3, 37] = 5.9
_MANT_TIE_WEIGHT[35, 3] = 1.5
_MANT_TIE_WEIGHT[35, 39] = 0.75

# 6 * 2 ** 10 plus one float32 ulp: frexp gives mant 0.75 + 1 ulp, which is *not*
# the tie case, so the scale must step up to 2 ** 11.
_ONE_ULP_OVER_WEIGHT = torch.zeros(32, 32, dtype=torch.float32)
_ONE_ULP_OVER_WEIGHT[7, 11] = 6144.00048828125
_ONE_ULP_OVER_WEIGHT[7, 12] = -6144.00048828125 / 3
_ONE_ULP_OVER_WEIGHT[3, 3] = 1.0


class TestMxfp5W5A8Config(CustomTestCase):
    def test_registered(self):
        self.assertIs(BASE_QUANTIZATION_METHODS["mxfp5_w5a8"], Mxfp5W5A8Config)
        self.assertIs(get_quantization_config("mxfp5_w5a8"), Mxfp5W5A8Config)
        self.assertEqual(Mxfp5W5A8Config.get_name(), "mxfp5_w5a8")
        self.assertEqual(
            Mxfp5W5A8Config.get_config_filenames(), ["hf_quant_config.json"]
        )

    def test_from_hf_quant_config_json(self):
        config = Mxfp5W5A8Config.from_config(HF_QUANT_CONFIG)
        self.assertEqual(config.get_name(), "mxfp5_w5a8")
        # The fused kernel has no slot for a shared expert; it must run outside.
        self.assertFalse(config.can_fuse_shared_expert())

    def test_from_flat_quantization_config(self):
        # config.json quantization_config spelling: names the method only; the
        # packing is fixed by the class, so no quant_algo key is required.
        config = Mxfp5W5A8Config.from_config({"quant_method": "mxfp5_w5a8"})
        self.assertEqual(config.get_name(), "mxfp5_w5a8")

    def test_rejects_foreign_algo_and_grid(self):
        with self.assertRaises(ValueError):
            Mxfp5W5A8Config.from_config({"quantization": {"quant_algo": "NVFP4"}})
        with self.assertRaises(ValueError):
            Mxfp5W5A8Config.from_config(
                {"quantization": {"quant_algo": "W5A8_E2M2_UE8M0", "block": [1, 32]}}
            )

    def test_detection_overrides_checkpoint_format(self):
        self.assertEqual(
            Mxfp5W5A8Config.override_quantization_method(HF_QUANT_CONFIG, None),
            "mxfp5_w5a8",
        )
        self.assertIsNone(
            Mxfp5W5A8Config.override_quantization_method(
                {"quantization": {"quant_algo": "FP8"}}, None
            )
        )

    def test_packed_row_contract(self):
        # Ling-3.0-tiny shapes: H=1536 -> 960 B rows, I=512 -> 320 B rows.
        self.assertEqual(_packed_cols(1536, "hidden"), 960)
        self.assertEqual(_packed_cols(512, "intermediate"), 320)
        # K not a multiple of 128 breaks the 32x32 scale grid...
        with self.assertRaises(NotImplementedError):
            _packed_cols(1500, "hidden")
        # ...and K=80 packs to 50 B, below the kernel's 16-byte row stride.
        with self.assertRaises(NotImplementedError):
            _packed_cols(80, "hidden")


class TestMxfp5HostRoute(CustomTestCase):
    """The W5A8 arm on a model that was not configured for it: a layer named by
    SGLANG_SM12X_MXFP5_LAYERS gets this method and everything else keeps the
    checkpoint's, so one sm12x_nvfp4_bf16 server can mix W5A8, NVFP4 and MXFP6
    layers. get_quant_method runs per layer, which is why the model's global
    --moe-runner-backend is only the *host* backend here."""

    SRC = "/ckpt/bf16"

    class _HostMethod:
        """Stand-in for the NVFP4 method the checkpoint chose for the layer,
        with the two MXFP6 markers a plain NVFP4 layer carries."""

        mxfp6_baked_layer_id = None
        mxfp6_env_layer_id = None

        def __init__(self):
            self._moe_runner_backend = MoeRunnerBackend.SM12X_NVFP4_BF16

    def _route(self, prefix, *, mxfp5, mxfp6=""):
        from sglang.srt.layers.quantization import modelopt_quant as mq
        from sglang.srt.layers.quantization import mxfp5_w5a8 as m5

        method = self._HostMethod()
        sm120 = SimpleNamespace(is_sm120=True)
        with (
            patch.object(envs.SGLANG_SM12X_MXFP5_LAYERS, "get", return_value=mxfp5),
            patch.object(envs.SGLANG_SM12X_MXFP6_LAYERS, "get", return_value=mxfp6),
            patch.object(envs.SGLANG_SM12X_BF16_SRC, "get", return_value=self.SRC),
            patch.object(m5, "get_platform", return_value=sm120),
        ):
            return method, mq._tag_sm12x_moe_method(method, prefix)

    def test_listed_layer_takes_the_w5a8_method(self):
        _, got = self._route(
            "model.layers.5.mlp.experts", mxfp5="5,6,7", mxfp6="8,9,10"
        )
        self.assertIsInstance(got, Mxfp5W5A8MoEMethod)
        self.assertEqual(got.prefix, "model.layers.5.mlp.experts")
        # The layer keeps its own runner backend though the model is
        # sm12x_nvfp4_bf16; that is what lets the two arms coexist.
        self.assertIs(got._moe_runner_backend, MoeRunnerBackend.SM12X_MXFP5)

    def test_unlisted_layer_keeps_the_checkpoint_method(self):
        want, got = self._route("model.layers.9.mlp.experts", mxfp5="5,6,7")
        self.assertIs(got, want)
        self.assertIsNone(got.mxfp6_env_layer_id)

    def test_unlisted_layer_still_takes_the_mxfp6_tag(self):
        # The funnel has to keep tagging MXFP6; a layer the MXFP6 list names
        # must come back tagged even though the W5A8 list is also in play.
        want, got = self._route("model.layers.9.mlp.experts", mxfp5="5,6,7", mxfp6="9")
        self.assertIs(got, want)
        self.assertEqual(got.mxfp6_env_layer_id, 9)

    def test_baked_mxfp6_layer_conflicts_with_a_w5a8_list(self):
        from sglang.srt.layers.quantization import modelopt_quant as mq
        from sglang.srt.layers.quantization import mxfp5_w5a8 as m5

        method = self._HostMethod()
        method.mxfp6_baked_layer_id = 6
        with (
            patch.object(envs.SGLANG_SM12X_MXFP5_LAYERS, "get", return_value="6"),
            patch.object(envs.SGLANG_SM12X_MXFP6_LAYERS, "get", return_value=""),
            patch.object(envs.SGLANG_SM12X_BF16_SRC, "get", return_value=self.SRC),
            patch.object(
                m5, "get_platform", return_value=SimpleNamespace(is_sm120=True)
            ),
        ):
            with self.assertRaises(ValueError) as ctx:
                mq._tag_sm12x_moe_method(method, "model.layers.6.mlp.experts")
        self.assertIn("checkpoint's MXFP6 declaration", str(ctx.exception))

    def test_host_on_another_backend_names_the_env_var(self):
        from sglang.srt.layers.quantization import modelopt_quant as mq
        from sglang.srt.layers.quantization import mxfp5_w5a8 as m5

        method = self._HostMethod()
        method._moe_runner_backend = MoeRunnerBackend.FLASHINFER_CUTLASS
        with (
            patch.object(envs.SGLANG_SM12X_MXFP5_LAYERS, "get", return_value="5"),
            patch.object(envs.SGLANG_SM12X_MXFP6_LAYERS, "get", return_value=""),
            patch.object(envs.SGLANG_SM12X_BF16_SRC, "get", return_value=self.SRC),
            patch.object(
                m5, "get_platform", return_value=SimpleNamespace(is_sm120=True)
            ),
        ):
            with self.assertRaises(NotImplementedError) as ctx:
                mq._tag_sm12x_moe_method(method, "model.layers.5.mlp.experts")
        msg = str(ctx.exception)
        self.assertIn("SGLANG_SM12X_MXFP5_LAYERS", msg)
        self.assertIn("sm12x_nvfp4_bf16", msg)

    def test_layer_lists_accept_spaces_and_reject_ambiguous_tokens(self):
        from sglang.srt.layers.quantization.mxfp5_w5a8 import parse_layer_ids

        self.assertEqual(parse_layer_ids("5, 6,,7", "X"), {5, 6, 7})
        self.assertEqual(parse_layer_ids("", "X"), set())
        # int() alone would read these as a layer that names nothing (-1) or as
        # a different layer than written (1_0 is 10), which is the whole point
        # of parsing the list instead of calling int() on each field.
        for bad in ("5,six", "-1", "+3", "1_0", "0x5", "٣"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    parse_layer_ids(bad, "SGLANG_SM12X_MXFP5_LAYERS")
                self.assertIn("SGLANG_SM12X_MXFP5_LAYERS", str(ctx.exception))

    def test_draft_layers_are_not_routed(self):
        want, got = self._route("mtp.layers.5.mlp.experts", mxfp5="5")
        self.assertIs(got, want)

    def test_layer_claimed_by_both_arms_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self._route("model.layers.6.mlp.experts", mxfp5="5,6", mxfp6="6,7")
        msg = str(ctx.exception)
        self.assertIn("SGLANG_SM12X_MXFP5_LAYERS", msg)
        self.assertIn("SGLANG_SM12X_MXFP6_LAYERS", msg)

    def test_empty_w5a8_list_selects_no_layer(self):
        # The empty value means "off" (every layer keeps the checkpoint
        # layout), so it must arm nothing even while MXFP6 names layers --
        # the old contract (empty = every MoE layer) collided with every
        # MXFP6 list and forced both envs to be set.
        want, got = self._route("model.layers.5.mlp.experts", mxfp5="", mxfp6="6,7")
        self.assertIs(got, want)
        self.assertNotIsInstance(got, Mxfp5W5A8MoEMethod)
        _, m6_layer = self._route("model.layers.6.mlp.experts", mxfp5="", mxfp6="6,7")
        self.assertIs(m6_layer, m6_layer)  # MXFP6 side unaffected by the W5A8 list
        self.assertEqual(m6_layer.mxfp6_env_layer_id, 6)

    def test_empty_w5a8_list_never_conflicts_with_a_baked_mxfp6_layer(self):
        from sglang.srt.layers.quantization import modelopt_quant as mq
        from sglang.srt.layers.quantization import mxfp5_w5a8 as m5

        method = self._HostMethod()
        method.mxfp6_baked_layer_id = 6
        with (
            patch.object(envs.SGLANG_SM12X_MXFP5_LAYERS, "get", return_value=""),
            patch.object(envs.SGLANG_SM12X_MXFP6_LAYERS, "get", return_value=""),
            patch.object(envs.SGLANG_SM12X_BF16_SRC, "get", return_value=self.SRC),
            patch.object(
                m5, "get_platform", return_value=SimpleNamespace(is_sm120=True)
            ),
        ):
            self.assertIs(
                mq._tag_sm12x_moe_method(method, "model.layers.6.mlp.experts"), method
            )

    def test_no_bf16_source_leaves_the_layer_to_the_host(self):
        from sglang.srt.layers.quantization import modelopt_quant as mq
        from sglang.srt.layers.quantization import mxfp5_w5a8 as m5

        method = self._HostMethod()
        with (
            patch.object(envs.SGLANG_SM12X_MXFP5_LAYERS, "get", return_value="5"),
            patch.object(envs.SGLANG_SM12X_MXFP6_LAYERS, "get", return_value=""),
            patch.object(envs.SGLANG_SM12X_BF16_SRC, "get", return_value=None),
            patch.object(
                m5, "get_platform", return_value=SimpleNamespace(is_sm120=True)
            ),
        ):
            self.assertIs(
                mq._tag_sm12x_moe_method(method, "model.layers.5.mlp.experts"), method
            )


class TestMxfp5W5A8Requant(CustomTestCase):
    """The on-the-fly BF16 -> W5A8 arm (SGLANG_SM12X_BF16_SRC)."""

    HIDDEN = 512
    INTERMEDIATE = 128
    EXPERTS = 2

    def test_quantize_recipe_is_pinned(self):
        # Golden bytes from Ling-3.0-tiny -> Ling-3.0-tiny-W5A8 (layer 1,
        # expert 0, gate_proj row 0): the first 16 real weights of a block
        # whose amax is the real 0.10791015625. These pin the producer's scale
        # rule (2 ** ceil(log2(amax / 6))), its E2M2 rounding, the -0 -> +0
        # folding (weight -0.00031280517578125 codes to 0, not 16) and the
        # 8-codes-per-5-bytes LSB-first row packing, without needing the ckpt.
        row0 = [
            -0.034912109375,
            0.0224609375,
            0.0087890625,
            0.050048828125,
            0.039794921875,
            -0.003570556640625,
            0.03759765625,
            0.044921875,
            0.0208740234375,
            -0.0908203125,
            0.00933837890625,
            -0.00031280517578125,
            0.0162353515625,
            0.038818359375,
            -0.023193359375,
            0.00726318359375,
        ]
        weight = torch.zeros(32, 32, dtype=torch.bfloat16)
        weight[0, :16] = torch.tensor(row0, dtype=torch.bfloat16)
        weight[1, 0] = 0.10791015625
        packed, scale = quantize_w5a8(weight)
        self.assertEqual(int(scale[0, 0]), 122)  # scale 2 ** -5
        self.assertEqual(
            packed[0, :10].tolist(), [116, 4, 83, 64, 49, 67, 7, 32, 202, 12]
        )

    def setUp(self):
        self.src = None

    def _write_bf16_ckpt(self, dirpath, spelling="mlp"):
        """A per-expert BF16 checkpoint: experts.{e}.{gate,up,down}_proj.weight.
        ``spelling="bare"`` drops the ``.mlp``, as a bare-name export writes."""
        import json
        import os

        from safetensors.torch import save_file

        g = torch.Generator().manual_seed(7)
        tensors = {
            "model.layers.0.mlp.experts.0.gate_proj.weight": torch.randn(
                self.INTERMEDIATE, self.HIDDEN, generator=g, dtype=torch.float32
            ).to(torch.bfloat16),
            "model.layers.0.mlp.experts.0.up_proj.weight": torch.randn(
                self.INTERMEDIATE, self.HIDDEN, generator=g, dtype=torch.float32
            ).to(torch.bfloat16),
            # down_proj maps hidden <- intermediate, so its K is the small dim.
            "model.layers.0.mlp.experts.0.down_proj.weight": torch.randn(
                self.HIDDEN, self.INTERMEDIATE, generator=g, dtype=torch.float32
            ).to(torch.bfloat16),
        }
        tensors["model.layers.0.mlp.experts.1.gate_proj.weight"] = -tensors[
            "model.layers.0.mlp.experts.0.up_proj.weight"
        ]
        tensors["model.layers.0.mlp.experts.1.up_proj.weight"] = (
            tensors["model.layers.0.mlp.experts.0.down_proj.weight"]
            .reshape(self.INTERMEDIATE, self.HIDDEN)
            .clone()
        )
        tensors["model.layers.0.mlp.experts.1.down_proj.weight"] = torch.zeros(
            self.HIDDEN, self.INTERMEDIATE, dtype=torch.bfloat16
        )
        if spelling == "bare":
            tensors = {
                k.replace(".mlp.experts.", ".experts."): v for k, v in tensors.items()
            }
        if spelling == "stacked":
            # ModelOpt's own layout: one tensor holding every expert per projection.
            p = "model.layers.0.mlp.experts."
            gate = tensors[p + "0.gate_proj.weight"]
            up = tensors[p + "0.up_proj.weight"]
            gate2 = tensors[p + "1.gate_proj.weight"]
            up2 = tensors[p + "1.up_proj.weight"]
            down = tensors[p + "0.down_proj.weight"]
            down2 = tensors[p + "1.down_proj.weight"]
            tensors = {
                p + "gate_up_proj": torch.stack(
                    [torch.cat([gate, up], 0), torch.cat([gate2, up2], 0)]
                ),
                p + "down_proj": torch.stack([down, down2]),
            }
        save_file(tensors, os.path.join(dirpath, "model.safetensors"))
        with open(os.path.join(dirpath, "model.safetensors.index.json"), "w") as fh:
            json.dump(
                {
                    "metadata": {"total_size": 0},
                    "weight_map": {k: "model.safetensors" for k in tensors},
                },
                fh,
            )
        return tensors

    def _method(self, prefix="model.layers.0.mlp.experts"):
        # __init__ demands an SM120 device and the sm12x_mxfp5 runner; the
        # requant path needs neither, so build the instance without it.
        method = Mxfp5W5A8MoEMethod.__new__(Mxfp5W5A8MoEMethod)
        method.prefix = prefix
        return method

    class _Layer(torch.nn.Module):
        # Only what the W5A8 weight path reads from a FusedMoE module.

        def __init__(self, experts):
            super().__init__()
            self.num_local_experts = experts
            self.moe_ep_size = 1
            self.moe_tp_size = 1
            self.moe_runner_config = SimpleNamespace(is_gated=True)

    def _layer(self):
        return self._Layer(self.EXPERTS)

    def test_armed_layer_marks_the_checkpoint_names_it_discards(self):
        """DefaultModelLoader skips the safetensors read of a module's
        ``_sm12x_discarded_weight_names``; the mark must appear exactly when
        the requant arm is active, or the read is skipped for a layer whose
        checkpoint payload is actually needed."""
        armed, armed_layer = self._method(), self._layer()
        self.src = "unused-source"  # the gate only needs the source to be named
        self._create(armed, armed_layer)
        self.assertEqual(
            armed_layer._sm12x_discarded_weight_names,
            SM12X_DISCARDED_WEIGHT_NAMES,
        )

        unarmed, unarmed_layer = self._method(), self._layer()
        with (
            envs.SGLANG_SM12X_MXFP5_LAYERS.override(None),
            envs.SGLANG_SM12X_BF16_SRC.override(None),
        ):
            unarmed.create_weights(
                layer=unarmed_layer,
                num_experts=self.EXPERTS,
                hidden_size=self.HIDDEN,
                intermediate_size_per_partition=self.INTERMEDIATE,
                params_dtype=torch.bfloat16,
                weight_loader=self.forbidden_loader,
                moe_intermediate_size=self.INTERMEDIATE,
            )
        self.assertFalse(hasattr(unarmed_layer, "_sm12x_discarded_weight_names"))

    def test_ties_take_the_smaller_magnitude(self):
        # A tie sits between two grid values; the producer keeps the smaller
        # one. right=True in the bucketize would change 3.4% of the bytes of a
        # real expert, so the direction is part of the contract.
        tied = [0.125, 0.375, 0.625, 1.125, 2.25, 4.5, 5.5]
        weight = torch.zeros(32, 32, dtype=torch.bfloat16)
        weight[0, : len(tied)] = torch.tensor(tied, dtype=torch.bfloat16)
        weight[0, 8 : 8 + len(tied)] = -torch.tensor(tied, dtype=torch.bfloat16)
        weight[1, 0] = 6.0  # amax 6 -> scale 2**0, so the values are pre-scaled
        packed, scale = quantize_w5a8(weight)
        self.assertEqual(int(scale[0, 0]), 127)
        codes = []
        for word in range(2):
            bits = sum(int(packed[0, 5 * word + j]) << (8 * j) for j in range(5))
            codes += [(bits >> (5 * i)) & 31 for i in range(8)]
        # Grid 0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 7:
        # each tie below sits between two of those and takes the lower index.
        self.assertEqual(codes[:7], [0, 1, 2, 4, 8, 12, 13])
        # Sign is bit 4, except that a magnitude of 0 folds -0 into +0 (the
        # producer emits no code 16), which is why -0.125 reads back as 0.
        self.assertEqual(codes[8:15], [0, 17, 18, 20, 24, 28, 29])

    def test_a_non_finite_tile_keeps_the_producers_scale(self):
        # A tile whose amax is not finite is the one case the exponent comparison
        # cannot name: torch.frexp(inf) and frexp(nan) both come back with an
        # unspecified exponent (inf, 0) / (nan, 0) on CPU and CUDA, so an
        # unguarded comparison would fall through to e2 - 2 == -2 and rescale the
        # tile by 2 ** -2. The producer's ceil(log2(amax / 6)) clamped an inf tile
        # to 2 ** 127 and left a NaN tile at scale byte 0, which is what makes a
        # corrupt checkpoint fail the kernel's scale check instead of silently
        # serving weights 2 ** 129 out of range.
        def code_at(packed, row, col):
            word, i = col // 8, col % 8
            bits = sum(int(packed[row, 5 * word + j]) << (8 * j) for j in range(5))
            return (bits >> (5 * i)) & 31

        weight = torch.zeros(32, 64, dtype=torch.float32)
        weight[3, 5] = float("inf")
        weight[7, 9] = 1.25  # same tile, finite
        packed, scale = quantize_w5a8(weight)
        self.assertEqual(int(scale[0, 0]), 254, "inf tile must keep the 2 ** 127 scale")
        self.assertEqual(
            code_at(packed, 7, 9), 0, "a finite element of an inf tile packs to zero"
        )
        self.assertNotEqual(int(scale[0, 1]), 254, "the poison must stay tile-local")

        weight = torch.zeros(32, 64, dtype=torch.float32)
        weight[3, 5] = float("nan")
        _, scale = quantize_w5a8(weight)
        self.assertEqual(int(scale[0, 0]), 0, "a NaN tile must yield a rejected scale")

    def test_quantize_w5a8_payload_is_pinned_by_a_digest(self):
        """The W5A8 recipe's only contract is that it reproduces the bytes
        ``build_w5_ckpt.py`` wrote, so pin the payload itself rather than only the
        tie behaviour: the digest is sha256 over the packed rows followed by the
        scale bytes of each case.

        The digests were recorded from the float64 grid math that mirrors the
        producer, which is also what the cross-backend test replays through
        ``float32`` and CUDA. Together those two anchor the recipe: this test
        catches any change to the values, the midpoints, or the exponent rule;
        the cross-backend test catches a GPU path that stops agreeing with it.

        One part of the table no case can reach is the top of the grid: the scale
        rule keeps ``amax / scale`` in ``(3, 6]``, so a weight never scales above
        6 and neither the 6.5 midpoint nor the 7.0 code is ever selected (only the
        decode path can emit them). Mutating either cannot change a digest."""
        import hashlib

        g = torch.Generator().manual_seed(1234)
        tied = torch.zeros(32, 96, dtype=torch.float32)
        tied[0, :12] = torch.tensor(_W5_MIDPOINTS[:12]) * 2
        tied[1] = torch.linspace(-7, 7, 96)
        cases = {
            "bf16": (
                torch.randn(64, 96, generator=g, dtype=torch.float32).to(
                    torch.bfloat16
                ),
                "c77012cad1b1261551a099c2c28c3ebaa3afb0f93c6b9bc5f78ab0635846ada1",
            ),
            "fp32": (
                torch.randn(64, 96, generator=g, dtype=torch.float32),
                "88744df1a31a586694da001503205dcf891580f49ef29f9303dcf9658ac3f6fd",
            ),
            "tiny": (
                (torch.randn(32, 64, generator=g, dtype=torch.float32) * 1e-30).to(
                    torch.bfloat16
                ),
                "95099f8f7650a1d33d3c6a472789bbc6fd15b1c56df85392edbd44afcbe34ffd",
            ),
            "zero": (
                torch.zeros(32, 64, dtype=torch.bfloat16),
                "6e17c2d416a7058cdb536103336d2cbc83942e245b5dbe703bb2a7523e16e717",
            ),
            "ties": (
                tied.to(torch.bfloat16),
                "e7348598b3bc5ce85ff0e0a6d5b7fe594a736c7e8153193ce55f285180fe9636",
            ),
            "mant-ties": (
                _MANT_TIE_WEIGHT,
                "5dcdfe221b76f04383436b6fa1c067d7c002f9fe1f4066dcaf22744226d5de8d",
            ),
            # amax one ulp above 6 * 2**10: the comparison picks scale 2**11, while
            # ceil(log2(amax / 6)) evaluated in float32 rounds the quotient down to
            # the power of two and would pick 2**10. This is the case that makes the
            # exponent comparison, rather than a log, load-bearing.
            "mant-one-ulp-over": (
                _ONE_ULP_OVER_WEIGHT,
                "b12c0fe79aa61d7f0b0563aa306e7307e33075742b3b9793e0bc43eb9c80547e",
            ),
        }
        for name, (weight, want) in cases.items():
            packed, scale = quantize_w5a8(weight)
            digest = hashlib.sha256()
            for payload in (packed, scale):
                digest.update(payload.cpu().numpy().tobytes())
            self.assertEqual(digest.hexdigest(), want, f"{name} payload changed")

    def test_gate_needs_a_non_empty_src(self):
        # An empty src must not arm the path: os.path.join("", ...) would read
        # the weights out of the process's working directory.
        from sglang.srt.environ import envs

        with (
            envs.SGLANG_SM12X_BF16_SRC.override(""),
            envs.SGLANG_SM12X_MXFP5_LAYERS.override("0"),
        ):
            self.assertEqual(_w5a8_requant_layer_id("model.layers.0.mlp.experts"), -1)

    def test_requant_reads_the_target_layer_not_the_draft(self):
        # mtp.layers.0.<...> carries the same layer id, so a bare suffix match
        # would quantize the draft's weights into target layer 0.
        import json

        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            self.src = tmp
            tensors = self._write_bf16_ckpt(tmp)
            g = torch.Generator().manual_seed(99)
            draft = {
                k.replace("model.layers.0.", "mtp.layers.0."): torch.randn(
                    v.shape, generator=g, dtype=torch.float32
                ).to(torch.bfloat16)
                for k, v in tensors.items()
            }
            save_file(draft, os.path.join(tmp, "draft.safetensors"))
            index = os.path.join(tmp, "model.safetensors.index.json")
            with open(index) as fh:
                weight_map = json.load(fh)["weight_map"]
            # Insert the draft entries first: a bare suffix match then finds
            # them before the target layer's own key.
            weight_map = {**{k: "draft.safetensors" for k in draft}, **weight_map}
            with open(index, "w") as fh:
                json.dump({"metadata": {}, "weight_map": weight_map}, fh)

            method, layer = self._method(), self._layer()
            self._create(method, layer)
            with (
                envs.SGLANG_SM12X_BF16_SRC.override(tmp),
                envs.SGLANG_SM12X_MXFP5_LAYERS.override("0"),
            ):
                method.process_weights_after_loading(layer)
            packed, _ = quantize_w5a8(
                tensors["model.layers.0.mlp.experts.0.gate_proj.weight"]
            )
            self.assertTrue(
                torch.equal(layer.w13_weight.data[0, : self.INTERMEDIATE], packed),
                "the fill used the draft subtree's tensor, not the target layer's",
            )

    def test_gate_warns_only_for_a_layer_it_selected(self):
        # A missing BF16 source is a misconfiguration only for a layer the id
        # list actually names, and the layer then keeps the checkpoint's own
        # method instead of being left zero-filled by the W5A8 arm.
        from sglang.srt.layers.quantization import mxfp5_w5a8

        once = mxfp5_w5a8.logger.warning_once
        reset = getattr(once, "cache_clear", None)
        self.assertIsNotNone(
            reset, "warning_once is deduplicated; the test needs to reset it"
        )
        with (
            envs.SGLANG_SM12X_MXFP5_LAYERS.override("137"),
            envs.SGLANG_SM12X_BF16_SRC.override(None),
        ):
            # warning_once is an lru_cache over (logger, message): an earlier
            # test in this process can already have cached the message, which
            # would make assertNoLogs pass for the wrong reason.
            reset()
            with self.assertNoLogs(mxfp5_w5a8.logger.name, level="WARNING"):
                self.assertEqual(
                    _w5a8_requant_layer_id("model.layers.0.mlp.experts"), -1
                )
            reset()
            with self.assertLogs(mxfp5_w5a8.logger.name, level="WARNING") as logs:
                self.assertEqual(
                    _w5a8_requant_layer_id("model.layers.137.mlp.experts"), -1
                )
            self.assertIn("137", logs.output[0])
            self.assertIn("SGLANG_SM12X_BF16_SRC", logs.output[0])
            self.assertIn("requantized", logs.output[0])

    def test_the_requant_arms_agree_on_layer_identity(self):
        # MXFP6 and W5A8 keep local copies of the same two patterns, so a fix
        # applied to one arm alone would make them disagree on which module
        # prefix names a target MoE layer and which subtree is a draft.
        from sglang.srt.layers.quantization import modelopt_quant, mxfp5_w5a8

        self.assertEqual(
            mxfp5_w5a8._W5A8_MOE_LAYER_RE.pattern,
            modelopt_quant._MXFP6_MOE_LAYER_RE.pattern,
        )
        self.assertEqual(
            mxfp5_w5a8._DRAFT_MOE_PREFIX_RE.pattern,
            modelopt_quant._DRAFT_MOE_PREFIX_RE.pattern,
        )

    def test_both_arms_read_a_bare_expert_module_path(self):
        # A bare-name export builds its experts at model.layers.<id>.experts, so a
        # gate that only understood .mlp.experts answers "not a MoE layer" for
        # every layer of such a checkpoint and both env lists go inert.
        from sglang.srt.layers.quantization import modelopt_quant

        with (
            envs.SGLANG_SM12X_MXFP5_LAYERS.override("5"),
            envs.SGLANG_SM12X_BF16_SRC.override("/unused"),
        ):
            self.assertEqual(_w5a8_requant_layer_id("model.layers.5.experts"), 5)
        with envs.SGLANG_SM12X_MXFP6_LAYERS.override("8"):
            method = SimpleNamespace(mxfp6_env_layer_id=None)
            modelopt_quant._mxfp6_env_tag(method, "model.layers.8.experts")
            self.assertEqual(method.mxfp6_env_layer_id, 8)

    def test_the_draft_subtree_stays_off_both_arms_with_either_spelling(self):
        from sglang.srt.layers.quantization import modelopt_quant

        with (
            envs.SGLANG_SM12X_MXFP5_LAYERS.override("0"),
            envs.SGLANG_SM12X_BF16_SRC.override("/unused"),
        ):
            self.assertEqual(_w5a8_requant_layer_id("mtp.layers.0.experts"), -1)
        # An empty MXFP6 list names no layer at all, which would let the draft
        # guard pass vacuously; "0" names the id the draft reuses, so the guard is
        # only proven by refusing mtp.layers.0 while accepting model.layers.0.
        with envs.SGLANG_SM12X_MXFP6_LAYERS.override("0"):
            for draft, prefix in (
                (True, "mtp.layers.0.experts"),
                (True, "mtp.layers.0.mlp.experts"),
                (False, "model.layers.0.experts"),
                (False, "model.layers.0.mlp.experts"),
            ):
                method = SimpleNamespace(mxfp6_env_layer_id=None)
                modelopt_quant._mxfp6_env_tag(method, prefix)
                if draft:
                    self.assertIsNone(
                        method.mxfp6_env_layer_id, f"{prefix} is the draft model"
                    )
                else:
                    self.assertEqual(method.mxfp6_env_layer_id, 0, prefix)

    def test_requant_closes_its_shards_when_a_check_fails(self):
        # safetensors' safe_open has no close(), only __exit__, so an ExitStack
        # owns the shard handles; a failed fill must not leave them open.
        import json
        import os

        import safetensors

        opened = []

        class Watched:
            def __init__(self, inner):
                self.inner, self.closed = inner, False

            def __enter__(self):
                self.inner.__enter__()
                return self

            def __exit__(self, *exc):
                self.closed = True
                return self.inner.__exit__(*exc)

            def get_tensor(self, key):
                return self.inner.get_tensor(key)

        # The requant path imports safe_open from safetensors at call time.
        real = safetensors.safe_open
        safetensors.safe_open = lambda *a, **kw: (
            opened.append(Watched(real(*a, **kw))) or opened[-1]
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                self.src = tmp
                self._write_bf16_ckpt(tmp)
                index = os.path.join(tmp, "model.safetensors.index.json")
                with open(index) as fh:
                    weight_map = json.load(fh)["weight_map"]
                del weight_map["model.layers.0.mlp.experts.1.up_proj.weight"]
                with open(index, "w") as fh:
                    json.dump({"metadata": {}, "weight_map": weight_map}, fh)

                method, layer = self._method(), self._layer()
                self._create(method, layer)
                with (
                    envs.SGLANG_SM12X_BF16_SRC.override(tmp),
                    envs.SGLANG_SM12X_MXFP5_LAYERS.override("0"),
                ):
                    with self.assertRaises(RuntimeError):
                        method.process_weights_after_loading(layer)
        finally:
            safetensors.safe_open = real
        self.assertTrue(opened, "the fill never opened a shard handle")
        self.assertTrue(all(h.closed for h in opened), "a shard handle leaked")

    def test_gate_needs_src_and_lists_layers(self):
        with envs.SGLANG_SM12X_BF16_SRC.override("/ckpt"):
            with envs.SGLANG_SM12X_MXFP5_LAYERS.override(None):
                self.assertEqual(
                    _w5a8_requant_layer_id("model.layers.1.mlp.experts"), -1
                )
            # An unset or empty list selects no layer (the checkpoint layout
            # stays); a non-empty one names ids. An empty value must never
            # arm every layer -- that was the old contract and the source of
            # the "must set both lists" bug.
            with envs.SGLANG_SM12X_MXFP5_LAYERS.override(""):
                self.assertEqual(
                    _w5a8_requant_layer_id("model.layers.1.mlp.experts"), -1
                )
            with envs.SGLANG_SM12X_MXFP5_LAYERS.override("1"):
                self.assertEqual(
                    _w5a8_requant_layer_id("model.layers.1.mlp.experts"), 1
                )
                # A draft (MTP/NEXTN) subtree renumbers from 0: never requantized.
                self.assertEqual(_w5a8_requant_layer_id("mtp.layers.1.mlp.experts"), -1)
                # Only the routed experts are quantized, never the shared expert.
                self.assertEqual(
                    _w5a8_requant_layer_id("model.layers.1.mlp.shared_expert"), -1
                )
            with envs.SGLANG_SM12X_MXFP5_LAYERS.override("1, 4"):
                self.assertEqual(
                    _w5a8_requant_layer_id("model.layers.1.mlp.experts"), 1
                )
                self.assertEqual(
                    _w5a8_requant_layer_id("model.layers.2.mlp.experts"), -1
                )
        with envs.SGLANG_SM12X_BF16_SRC.override(None):
            with envs.SGLANG_SM12X_MXFP5_LAYERS.override("1"):
                self.assertEqual(
                    _w5a8_requant_layer_id("model.layers.1.mlp.experts"), -1
                )

    def test_src_alias_still_gates(self):
        # The old MXFP6-specific name of the knob keeps working, with a warning.
        with patch.dict("os.environ", {"SGLANG_SM12X_MXFP6_BF16_SRC": "/ckpt"}):
            # The alias fires only while the canonical key is absent; patch.dict
            # puts a popped key back on exit.
            os.environ.pop("SGLANG_SM12X_BF16_SRC", None)
            with envs.SGLANG_SM12X_MXFP5_LAYERS.override("3"):
                with self.assertWarns(FutureWarning):
                    self.assertEqual(
                        _w5a8_requant_layer_id("model.layers.3.mlp.experts"), 3
                    )

    def _create(self, method, layer):
        # The gate is evaluated in create_weights, exactly as at load time.
        with (
            envs.SGLANG_SM12X_BF16_SRC.override(self.src),
            envs.SGLANG_SM12X_MXFP5_LAYERS.override("0"),
        ):
            method.create_weights(
                layer=layer,
                num_experts=self.EXPERTS,
                hidden_size=self.HIDDEN,
                intermediate_size_per_partition=self.INTERMEDIATE,
                params_dtype=torch.bfloat16,
                weight_loader=self.forbidden_loader,
                moe_intermediate_size=self.INTERMEDIATE,
            )

    def forbidden_loader(self, *args, **kwargs):
        raise AssertionError("the requant path must not read the checkpoint")

    def test_requant_reads_a_bare_name_bf16_source(self):
        """The source is written by another tool than the served checkpoint, so the
        bare `layers.<id>.experts.` spelling must requantize to the same bytes.

        Red before the fix: only the `.mlp.experts.` base was probed, so a
        bare-name source was reported as declaring no expert tensors."""
        filled = {}
        for spelling in ("mlp", "bare"):
            with tempfile.TemporaryDirectory() as tmp:
                self.src = tmp
                self._write_bf16_ckpt(tmp, spelling)
                method, layer = self._method(), self._layer()
                self._create(method, layer)
                with (
                    envs.SGLANG_SM12X_BF16_SRC.override(tmp),
                    envs.SGLANG_SM12X_MXFP5_LAYERS.override("0"),
                ):
                    method.process_weights_after_loading(layer)
                filled[spelling] = [
                    getattr(layer, name).data.clone()
                    for name in (
                        "w13_weight",
                        "w13_weight_scale_e8",
                        "w2_weight",
                        "w2_weight_scale_e8",
                    )
                ]
        for a, b, name in zip(
            filled["mlp"], filled["bare"], ("w13", "w13_scale", "w2", "w2_scale")
        ):
            self.assertTrue(torch.equal(a, b), f"{name} differs by source spelling")

    def test_requant_reads_a_stacked_bf16_source(self):
        """ModelOpt exports stack every expert into one tensor per projection, so
        the arm must split the stacked ``gate_up_proj`` at the intermediate
        boundary -- exactly where the 32-row scale blocks already end -- and reach
        the same bytes as the per-expert layout.

        Red before stacked support: the arm refused the stacked layout outright."""
        filled = {}
        for spelling in ("mlp", "stacked"):
            with tempfile.TemporaryDirectory() as tmp:
                self.src = tmp
                self._write_bf16_ckpt(tmp, spelling)
                method, layer = self._method(), self._layer()
                self._create(method, layer)
                with (
                    envs.SGLANG_SM12X_BF16_SRC.override(tmp),
                    envs.SGLANG_SM12X_MXFP5_LAYERS.override("0"),
                ):
                    method.process_weights_after_loading(layer)
                filled[spelling] = [
                    getattr(layer, name).data.clone()
                    for name in (
                        "w13_weight",
                        "w13_weight_scale_e8",
                        "w2_weight",
                        "w2_weight_scale_e8",
                    )
                ]
        for a, b, name in zip(
            filled["mlp"], filled["stacked"], ("w13", "w13_scale", "w2", "w2_scale")
        ):
            self.assertTrue(torch.equal(a, b), f"{name} differs by source layout")

    def test_the_layer_keeps_a_home_for_checkpoint_global_scales(self):
        """A W5A8 layer served over an NVFP4 checkpoint still meets the payload's
        per-tensor globals. qwen4_exp's loader hard-fails on a checkpoint tensor
        with no parameter, so the arm must register them -- and ignore the value,
        which is why a checkpoint with no globals at all stays fine.

        Red before the fix: neither `w13_weight_scale_2` nor `w2_weight_scale_2`
        was created, and the server died at the first W5A8 layer."""
        for spec in ("", "0", "7"):  # every layer, this layer, some other layer
            with envs.SGLANG_SM12X_MXFP5_LAYERS.override(spec):
                method, layer = self._method(), self._layer()
                self._create(method, layer)
                params = dict(layer.named_parameters())
            w13 = params["w13_weight_scale_2"]
            w2 = params["w2_weight_scale_2"]
            self.assertEqual(tuple(w13.shape), (self.EXPERTS, 2))
            self.assertEqual(tuple(w2.shape), (self.EXPERTS,))
            w13.weight_loader(w13, torch.full((1,), 4.0), "w13_weight_scale_2", "w1", 0)
            w2.weight_loader(w2, torch.full((1,), 4.0), "w2_weight_scale_2", "", 0)
            self.assertEqual(w13.sum().item(), 0.0, "a global scale was kept")
            self.assertEqual(w2.sum().item(), 0.0, "a global scale was kept")

    def test_requant_reads_through_the_shared_source(self):
        """Both BF16 requant arms must read experts through `ExpertSource`, not a
        private copy of the layout probe -- the copies are what let one arm read a
        stacked source while the other refused it."""
        from unittest import mock

        from sglang.srt.layers.quantization import mxfp5_w5a8

        seen = []
        real = mxfp5_w5a8.ExpertSource.matrix

        def spy(self, expert, name, rows, cols):
            seen.append(name)
            return real(self, expert, name, rows, cols)

        with tempfile.TemporaryDirectory() as tmp:
            self.src = tmp
            self._write_bf16_ckpt(tmp)
            method, layer = self._method(), self._layer()
            self._create(method, layer)
            with (
                envs.SGLANG_SM12X_BF16_SRC.override(tmp),
                envs.SGLANG_SM12X_MXFP5_LAYERS.override("0"),
                mock.patch.object(mxfp5_w5a8.ExpertSource, "matrix", spy),
            ):
                method.process_weights_after_loading(layer)
        self.assertEqual(
            seen,
            [
                name
                for _ in range(self.EXPERTS)
                for name in ("gate_proj", "up_proj", "down_proj")
            ],
            "the W5A8 arm did not read every expert through the shared source",
        )

    def test_requant_reports_a_stacked_source_with_too_few_experts(self):
        """A stacked source shorter than the layer must be named, not raised as a
        bare IndexError out of the slice."""
        import json
        import os

        from safetensors.torch import save_file

        p = "model.layers.0.mlp.experts."
        with tempfile.TemporaryDirectory() as tmp:
            self.src = tmp
            save_file(
                {
                    p + "gate_up_proj": torch.zeros(
                        1, 2 * self.INTERMEDIATE, self.HIDDEN, dtype=torch.bfloat16
                    ),
                    p + "down_proj": torch.zeros(
                        1, self.HIDDEN, self.INTERMEDIATE, dtype=torch.bfloat16
                    ),
                },
                os.path.join(tmp, "model.safetensors"),
            )
            with open(os.path.join(tmp, "model.safetensors.index.json"), "w") as fh:
                json.dump(
                    {
                        "metadata": {"total_size": 0},
                        "weight_map": {
                            p + "gate_up_proj": "model.safetensors",
                            p + "down_proj": "model.safetensors",
                        },
                    },
                    fh,
                )
            method, layer = self._method(), self._layer()
            self._create(method, layer)
            with (
                envs.SGLANG_SM12X_BF16_SRC.override(tmp),
                envs.SGLANG_SM12X_MXFP5_LAYERS.override("0"),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    method.process_weights_after_loading(layer)
        self.assertIn("stores 1 experts", str(ctx.exception))

    def test_requant_refuses_an_already_quantized_source(self):
        """is_floating_point() is True for float8_e4m3fn, so requantizing from an
        FP8 checkpoint would stack its error on top; the dtype whitelist stops it."""
        import os as _os

        import safetensors.torch

        with tempfile.TemporaryDirectory() as tmp:
            self.src = tmp
            tensors = self._write_bf16_ckpt(tmp)
            for k, v in list(tensors.items()):
                tensors[k] = v.to(torch.float8_e4m3fn)
            _os.remove(_os.path.join(tmp, "model.safetensors"))
            safetensors.torch.save_file(
                tensors, _os.path.join(tmp, "model.safetensors")
            )
            method, layer = self._method(), self._layer()
            self._create(method, layer)
            with (
                envs.SGLANG_SM12X_BF16_SRC.override(tmp),
                envs.SGLANG_SM12X_MXFP5_LAYERS.override("0"),
                self.assertRaises(RuntimeError) as ctx,
            ):
                method.process_weights_after_loading(layer)
        self.assertIn("float8", str(ctx.exception))

    def test_requant_fills_the_packed_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.src = tmp
            tensors = self._write_bf16_ckpt(tmp)
            method = self._method()
            layer = self._layer()
            self._create(method, layer)
            with (
                envs.SGLANG_SM12X_BF16_SRC.override(tmp),
                envs.SGLANG_SM12X_MXFP5_LAYERS.override("0"),
            ):
                # The loader has to be the discarding one: with a BF16 source it
                # would otherwise be handed gate_proj tensors that cannot fit a
                # uint8 payload, and with a W5A8 source its bytes would be
                # overwritten after it had already been read.
                for name in (
                    "w13_weight",
                    "w13_weight_scale_e8",
                    "w2_weight",
                    "w2_weight_scale_e8",
                ):
                    self.assertIs(
                        getattr(layer, name).weight_loader,
                        _discard_weight,
                        f"{name} is still loaded from the served checkpoint",
                    )
                method.process_weights_after_loading(layer)

            # Each projection quantizes on its own; w13 is [gate rows; up rows].
            for e, (gate, up) in enumerate(
                (
                    (
                        tensors["model.layers.0.mlp.experts.0.gate_proj.weight"],
                        tensors["model.layers.0.mlp.experts.0.up_proj.weight"],
                    ),
                    (
                        tensors["model.layers.0.mlp.experts.1.gate_proj.weight"],
                        tensors["model.layers.0.mlp.experts.1.up_proj.weight"],
                    ),
                )
            ):
                for half, src in ((0, gate), (1, up)):
                    packed, scale = quantize_w5a8(src)
                    rows = slice(
                        half * self.INTERMEDIATE, (half + 1) * self.INTERMEDIATE
                    )
                    # The scale grid is block-indexed, not row-indexed.
                    scale_rows = slice(rows.start // 32, rows.stop // 32)
                    self.assertTrue(
                        torch.equal(layer.w13_weight.data[e, rows], packed),
                        f"w13 expert {e} half {half} != quantize_w5a8",
                    )
                    self.assertTrue(
                        torch.equal(
                            layer.w13_weight_scale_e8.data[e, scale_rows], scale
                        )
                    )
                packed, scale = quantize_w5a8(
                    tensors[f"model.layers.0.mlp.experts.{e}.down_proj.weight"]
                )
                self.assertTrue(torch.equal(layer.w2_weight.data[e], packed))
                self.assertTrue(torch.equal(layer.w2_weight_scale_e8.data[e], scale))
            # A W5A8 row is exactly 5K/8 bytes: _packed_cols rejects a K whose
            # row would need padding, so the fill must land on the full width.
            self.assertEqual(
                layer.w13_weight.shape[2], _packed_cols(self.HIDDEN, "hidden")
            )

    def test_requant_reports_a_missing_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_bf16_ckpt(tmp)
            self.src = tmp
            method = self._method()
            layer = self._layer()
            self._create(method, layer)
            with (
                envs.SGLANG_SM12X_BF16_SRC.override(tmp + "/nope"),
                envs.SGLANG_SM12X_MXFP5_LAYERS.override("0"),
            ):
                with self.assertRaisesRegex(RuntimeError, "index.json"):
                    method.process_weights_after_loading(layer)
            # Expert 1 has no up_proj once we drop its key from the index.
            import json
            import os

            index_path = os.path.join(tmp, "model.safetensors.index.json")
            with open(index_path) as fh:
                index = json.load(fh)
            del index["weight_map"]["model.layers.0.mlp.experts.1.up_proj.weight"]
            with open(index_path, "w") as fh:
                json.dump(index, fh)
            with (
                envs.SGLANG_SM12X_BF16_SRC.override(tmp),
                envs.SGLANG_SM12X_MXFP5_LAYERS.override("0"),
            ):
                with self.assertRaisesRegex(RuntimeError, "experts.1.up_proj"):
                    method.process_weights_after_loading(layer)


if __name__ == "__main__":
    unittest.main()
