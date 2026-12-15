"""Pins the checkpoint-space expansion of the SM12x arms' read-skip names.

The Qwen4-Exp checkpoint stores experts per expert and per projection under a
``model.language_model.`` prefix, while parameters live under ``model.``;
``Qwen4ExpForConditionalGeneration.sm12x_discarded_checkpoint_names`` is the
bridge DefaultModelLoader uses to skip the armed layers' payload. A wrong
prefix or an off-by-one over expert slots either silently reads 60+ GiB it
meant to skip or starves the shared expert it must not skip (the slot
``num_experts`` fused-shared spelling), so both edges are asserted.
"""

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration


class TestSm12xExpertSkipNames(CustomTestCase):
    def test_expands_checkpoint_space_names(self):
        names = Qwen4ExpForConditionalGeneration._sm12x_expert_skip_names(
            "model.layers.7.mlp.experts", 4
        )
        self.assertEqual(len(names), 4 * 3 * 4)
        base = "model.language_model.layers.7.mlp.experts"
        self.assertIn(f"{base}.0.gate_proj.weight", names)
        self.assertIn(f"{base}.3.down_proj.weight_scale_2", names)
        self.assertIn(f"{base}.2.up_proj.input_scale", names)
        # The fused shared expert lives in slot num_experts and is consumed.
        self.assertNotIn(f"{base}.4.down_proj.weight", names)

    def test_layer_id_is_read_from_the_module_name(self):
        self.assertEqual(
            Qwen4ExpForConditionalGeneration._sm12x_expert_skip_names(
                "mtp.model.layers.0.mlp.experts", 1
            ),
            {
                f"mtp.model.layers.0.mlp.experts.0.{proj}.{suffix}"
                for proj in ("gate_proj", "up_proj", "down_proj")
                for suffix in (
                    "weight",
                    "weight_scale",
                    "weight_scale_2",
                    "input_scale",
                )
            },
        )

    def test_model_hook_feeds_the_loader_collector(self):
        import sglang.srt.model_loader.loader as loader_mod

        class _Model(torch.nn.Module):
            def sm12x_discarded_checkpoint_names(self):
                return {"model.language_model.layers.1.mlp.experts.0.gate_proj.weight"}

        self.assertEqual(
            loader_mod._sm12x_discarded_weight_names(_Model()),
            {"model.language_model.layers.1.mlp.experts.0.gate_proj.weight"},
        )


if __name__ == "__main__":
    import unittest

    unittest.main()
