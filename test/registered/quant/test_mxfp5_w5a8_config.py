"""CPU config-parsing tests for the mxfp5_w5a8 (W5A8_E2M2_UE8M0) method.

The W5A8 checkpoint is detected from ``hf_quant_config.json`` (or a
``config.json`` quantization_config naming the method) and its packing rules
are arithmetic, so every path exercised here runs on CPU.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest

from sglang.srt.layers.quantization import (
    BASE_QUANTIZATION_METHODS,
    get_quantization_config,
)
from sglang.srt.layers.quantization.mxfp5_w5a8 import (
    Mxfp5W5A8Config,
    _packed_cols,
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


if __name__ == "__main__":
    unittest.main()
