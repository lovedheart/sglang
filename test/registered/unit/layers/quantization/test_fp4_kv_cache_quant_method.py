"""Unit tests for KV cache quantization strategies - no server, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=22, suite="base-a-test-cpu")

import argparse
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.test_utils import CustomTestCase


class TestKVCacheQuantRegistry(CustomTestCase):
    """Test the registry and factory function."""

    def test_resolve_retired_fp4_alias_is_no_quant(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            resolve_kv_cache_quant,
        )

        # The legacy "fp4_e2m1" alias was retired upstream (deprecated-alias
        # removal); it no longer names a recipe and resolves to an
        # unquantized cache.
        self.assertIsNone(resolve_kv_cache_quant("fp4_e2m1"))

    def test_cli_rejects_retired_fp4_alias(self):
        from sglang.srt.server_args import ServerArgs

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        action = next(
            a for a in parser._actions if "--kv-cache-dtype" in a.option_strings
        )
        self.assertNotIn("fp4_e2m1", action.choices)

    @unittest.skipUnless(
        hasattr(torch, "float4_e2m1fn_x2"), "FP4 storage dtype required"
    )
    def test_draft_kv_pinned_to_bf16_under_fp4_target(self):
        from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype

        for target_dtype_str in ("nvfp4", "fp4_mx_block16"):
            resolved, dtype = configure_kv_cache_dtype(
                server_args_kv_cache_dtype=target_dtype_str,
                quant_config=None,
                model_dtype=torch.bfloat16,
                is_draft_worker=True,
                is_dflash=False,
                speculative_draft_attention_backend="triton",
            )
            self.assertEqual(dtype, torch.bfloat16)
            # "auto" tags the unquantized pool for backend descale gating.
            self.assertEqual(resolved, "auto")
            # The target itself keeps FP4.
            _, dtype_t = configure_kv_cache_dtype(
                server_args_kv_cache_dtype=target_dtype_str,
                quant_config=None,
                model_dtype=torch.bfloat16,
                is_draft_worker=False,
                is_dflash=False,
                speculative_draft_attention_backend="triton",
            )
            self.assertEqual(dtype_t, torch.float4_e2m1fn_x2)
        # An explicit draft dtype still overrides the pin.
        resolved, dtype = configure_kv_cache_dtype(
            server_args_kv_cache_dtype="nvfp4",
            quant_config=None,
            model_dtype=torch.bfloat16,
            is_draft_worker=True,
            is_dflash=False,
            speculative_draft_attention_backend="triton",
            speculative_draft_kv_cache_dtype="fp8_e4m3",
        )
        self.assertEqual(dtype, torch.float8_e4m3fn)
        self.assertEqual(resolved, "fp8_e4m3")

    def test_cli_accepts_nvfp4_draft_kv_dtype(self):
        from sglang.srt.server_args import ServerArgs

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        action = next(
            a
            for a in parser._actions
            if "--speculative-draft-kv-cache-dtype" in a.option_strings
        )
        self.assertIn("nvfp4", action.choices)

    def test_nvfp4_attention_access_matrix(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            resolve_kv_cache_attention_access,
        )

        # The nvfp4 draft-KV boot check keys off this matrix. A rule may only
        # move here once that backend's FP4 read path is actually wired.
        readable = {
            "prefill": {"flashinfer", "trtllm_mha", "qsa"},
            "decode": {"trtllm_mha", "qsa"},
        }
        for phase, backends in readable.items():
            for backend in backends:
                self.assertIsNotNone(
                    resolve_kv_cache_attention_access("nvfp4", phase, backend),
                    f"{backend} should read nvfp4 {phase} KV",
                )
        for phase, backend in (
            ("prefill", "triton"),
            ("prefill", "fa3"),
            ("decode", "flashinfer"),
            ("decode", "triton"),
            ("decode", "fa3"),
        ):
            self.assertIsNone(
                resolve_kv_cache_attention_access("nvfp4", phase, backend),
                f"{backend} must not claim an nvfp4 {phase} read path",
            )

    def test_factory_unknown_raises(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            get_kv_cache_quant_method,
        )

        with self.assertRaises(ValueError):
            get_kv_cache_quant_method("unknown_method")


class TestCPUFP8KVCacheMethod(CustomTestCase):
    def test_static_scale_quantize_and_store(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            CPUFP8KVCacheMethod,
        )

        method = CPUFP8KVCacheMethod()
        buffers = method.create_buffers(4, 2, 8, 1, "cpu")
        loc = torch.tensor([1, 3])
        cache_k = torch.randn(2, 2, 8, dtype=torch.bfloat16)
        cache_v = torch.randn(2, 2, 8, dtype=torch.bfloat16)

        method.quantize_and_store(
            buffers["k_buffer"][0],
            buffers["v_buffer"][0],
            buffers["k_scale_buffer"],
            buffers["v_scale_buffer"],
            loc,
            cache_k,
            cache_v,
            k_scale=0.5,
            v_scale=0.25,
            native_k_scale_buffer=None,
            native_v_scale_buffer=None,
        )

        torch.testing.assert_close(
            buffers["k_buffer"][0][loc].float(),
            (cache_k / 0.5).to(torch.float8_e4m3fn).float(),
        )
        torch.testing.assert_close(
            buffers["v_buffer"][0][loc].float(),
            (cache_v / 0.25).to(torch.float8_e4m3fn).float(),
        )
        self.assertIsNone(buffers["k_scale_buffer"])
        self.assertIsNone(buffers["v_scale_buffer"])
        self.assertEqual(method.compute_cell_size(2, 8, 1, 4), 128)

    def test_defaults_to_unit_scales(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            CPUFP8KVCacheMethod,
        )

        method = CPUFP8KVCacheMethod()
        buffers = method.create_buffers(1, 1, 8, 1, "cpu")
        cache = torch.ones(1, 1, 8, dtype=torch.bfloat16)
        method.quantize_and_store(
            buffers["k_buffer"][0],
            buffers["v_buffer"][0],
            buffers["k_scale_buffer"],
            buffers["v_scale_buffer"],
            torch.tensor([0]),
            cache,
            cache,
        )

        expected = cache.to(torch.float8_e4m3fn)
        torch.testing.assert_close(buffers["k_buffer"][0][0], expected[0])
        torch.testing.assert_close(buffers["v_buffer"][0][0], expected[0])


class TestNVFP4KVCacheMethod(CustomTestCase):
    """Test NVFP4KVCacheMethod buffer creation and properties."""

    def test_properties(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        m = NVFP4KVCacheMethod(num_layers=4, device="cpu", native_scale_layout=True)
        self.assertEqual(m.name, "nvfp4")
        self.assertEqual(m.SCALE_BLOCK_SIZE, 16)
        self.assertTrue(m.needs_dequant_workspace())
        self.assertTrue(m.needs_native_fp4_scales())
        self.assertTrue(m.needs_global_scale())

        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            KVCacheAttentionAccessKind,
        )

        self.assertEqual(
            m.resolve_attention_access("prefill", "trtllm_mha").kind,
            KVCacheAttentionAccessKind.NATIVE_FP4,
        )
        self.assertEqual(
            m.resolve_attention_access("prefill", "flashinfer").kind,
            KVCacheAttentionAccessKind.DEQUANT_WORKSPACE,
        )

    def test_create_buffers_shapes(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        m = NVFP4KVCacheMethod(num_layers=4, device="cpu", native_scale_layout=True)
        size, heads, dim, layers = 64, 8, 128, 4
        bufs = m.create_buffers(size, heads, dim, layers, "cpu")

        self.assertEqual(len(bufs["k_buffer"]), layers)
        self.assertEqual(len(bufs["v_buffer"]), layers)
        self.assertEqual(len(bufs["k_scale_buffer"]), layers)
        self.assertEqual(len(bufs["v_scale_buffer"]), layers)
        self.assertEqual(len(bufs["native_k_scale_buffer"]), layers)
        self.assertEqual(len(bufs["native_v_scale_buffer"]), layers)

        # FP4 packed: (size, heads, dim//2)
        self.assertEqual(bufs["k_buffer"][0].shape, (size, heads, dim // 2))
        # Block scales: (size, heads, dim//16)
        self.assertEqual(bufs["k_scale_buffer"][0].shape, (size, heads, dim // 16))
        self.assertEqual(
            bufs["native_k_scale_buffer"][0].shape,
            (size // 16, heads, 16, dim // 16),
        )
        # Dequant workspace: (size, heads, dim), FP8
        self.assertEqual(bufs["dq_k_buffer"].shape, (size, heads, dim))
        self.assertEqual(bufs["dq_k_buffer"].dtype, torch.float8_e4m3fn)
        self.assertEqual(bufs["store_dtype"], torch.uint8)

    def test_compute_cell_size(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        m = NVFP4KVCacheMethod(num_layers=4, device="cpu", native_scale_layout=True)
        cell = m.compute_cell_size(head_num=8, head_dim=128, num_layers=4, kv_size=1)
        # FP4: 4096, linear scales: 512, native scales: 512, shared DQ: 2048.
        self.assertEqual(cell, 4096 + 512 + 512 + 2048)

    def test_active_prefill_recipe_controls_auxiliary_memory(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        size, heads, dim, layers = 64, 8, 128, 4

        native = NVFP4KVCacheMethod(
            num_layers=layers,
            device="cpu",
            page_size=16,
            native_scale_layout=True,
        )
        native.configure_attention_backends("trtllm_mha", "trtllm_mha")
        native_bufs = native.create_buffers(size, heads, dim, layers, "cpu")
        self.assertIsNone(native_bufs["k_scale_buffer"])
        self.assertIsNone(native_bufs["v_scale_buffer"])
        self.assertIsNone(native_bufs["dq_k_buffer"])
        self.assertIsNotNone(native_bufs["native_k_scale_buffer"])
        self.assertEqual(native.compute_cell_size(heads, dim, layers, 1), 4096 + 512)

        mixed = NVFP4KVCacheMethod(
            num_layers=layers,
            device="cpu",
            page_size=16,
            native_scale_layout=True,
        )
        mixed.configure_attention_backends("flashinfer", "trtllm_mha")
        mixed_bufs = mixed.create_buffers(size, heads, dim, layers, "cpu")
        self.assertIsNotNone(mixed_bufs["k_scale_buffer"])
        self.assertIsNotNone(mixed_bufs["dq_k_buffer"])
        self.assertIsNotNone(mixed_bufs["native_k_scale_buffer"])
        self.assertEqual(
            mixed.compute_cell_size(heads, dim, layers, 1),
            4096 + 512 + 512 + 2048,
        )

    def test_qsa_only_pool_still_gets_linear_scales(self):
        # Rung-0 finding: a pool read only by QSA gather-dequant (an nvfp4
        # draft pool) must still allocate the token-linear scale buffers;
        # without them the FP4 store path has nowhere to put block scales.
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        size, heads, dim, layers = 64, 8, 128, 4
        method = NVFP4KVCacheMethod(
            num_layers=layers, device="cpu", page_size=16, native_scale_layout=True
        )
        method.configure_attention_backends("qsa", "qsa")
        bufs = method.create_buffers(size, heads, dim, layers, "cpu")
        self.assertIsNotNone(bufs["k_scale_buffer"])
        self.assertIsNotNone(bufs["v_scale_buffer"])
        self.assertIsNone(bufs["native_k_scale_buffer"])
        self.assertIsNone(bufs["dq_k_buffer"])

    def test_server_args_backend_selection_uses_resolution_projection(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            KVCacheAttentionAccessKind,
            NVFP4KVCacheMethod,
        )

        # Model/backend hooks declare overrides without mutating the raw
        # ServerArgs fields. Pool sizing and allocation must observe the same
        # resolved pair, and must not depend on a private ServerArgs method.
        server_args = SimpleNamespace(
            attention_backend="triton",
            prefill_attention_backend=None,
            decode_attention_backend=None,
            _resolved_overrides=[
                (
                    "test_model_override",
                    {
                        "prefill_attention_backend": "flashinfer",
                        "decode_attention_backend": "trtllm_mha",
                    },
                )
            ],
        )
        method = NVFP4KVCacheMethod(
            num_layers=1,
            device="cpu",
            page_size=16,
            native_scale_layout=True,
        )

        method.configure_attention_backends_from_server_args(server_args)

        accesses = method.active_attention_accesses()
        self.assertEqual(
            [access.kind for access in accesses],
            [
                KVCacheAttentionAccessKind.DEQUANT_WORKSPACE,
                KVCacheAttentionAccessKind.NATIVE_FP4,
            ],
        )

    def test_draft_runner_negotiates_the_draft_backends(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            KVCacheAttentionAccessKind,
            NVFP4KVCacheMethod,
        )
        from sglang.srt.mem_cache import kv_cache_configurator as kcc

        # A named draft backend serves both draft phases, so the draft pool
        # must size its aux buffers for the draft backend (native FP4), not
        # for the target's pair (which here could not even read FP4 decode).
        cfg = SimpleNamespace(
            kv_cache_dtype=torch.float4_e2m1fn_x2,
            kv_cache_dtype_str="nvfp4",
            is_draft_worker=True,
            device="cpu",
            page_size=16,
            model=None,
            model_config=SimpleNamespace(hf_config=SimpleNamespace()),
            server_args=SimpleNamespace(),
        )

        def _make_method(name, **kwargs):
            return NVFP4KVCacheMethod(native_scale_layout=True, **kwargs)

        with (
            patch.object(NVFP4KVCacheMethod, "load_scales_from_model"),
            patch.object(kcc, "get_kv_cache_quant_method", side_effect=_make_method),
            patch.object(
                kcc,
                "get_spec",
                return_value=SimpleNamespace(
                    speculative_draft_attention_backend="trtllm_mha"
                ),
            ),
            patch.object(
                kcc, "attention_backends", return_value=("flashinfer", "flashinfer")
            ),
        ):
            method = kcc.KVCacheConfigurator._build_fp4_quant_method(cfg, num_layers=1)

        self.assertEqual(
            [access.kind for access in method.active_attention_accesses()],
            [
                KVCacheAttentionAccessKind.NATIVE_FP4,
                KVCacheAttentionAccessKind.NATIVE_FP4,
            ],
        )

    @unittest.skipUnless(
        hasattr(torch, "float4_e2m1fn_x2"), "FP4 storage dtype required"
    )
    def test_qsa_draft_runner_negotiates_gather_dequant(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            KVCacheAttentionAccessKind,
            NVFP4KVCacheMethod,
        )
        from sglang.srt.mem_cache import kv_cache_configurator as kcc

        # A QSA draft (Qwen3.8-Flash-Next NEXTN) always reads its own pool
        # through the QSA gather-dequant path, whatever backends the target
        # resolved to; the pool's scale layout must follow that, not them.
        qsa_hf = SimpleNamespace(
            indexer_n_heads=16,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_budget=2048,
            indexer_compress_ratio=4,
        )
        cfg = SimpleNamespace(
            kv_cache_dtype=torch.float4_e2m1fn_x2,
            kv_cache_dtype_str="nvfp4",
            is_draft_worker=True,
            device="cpu",
            page_size=16,
            model=None,
            model_config=SimpleNamespace(hf_config=qsa_hf),
            server_args=SimpleNamespace(),
        )

        def _make_method(name, **kwargs):
            return NVFP4KVCacheMethod(native_scale_layout=False, **kwargs)

        with (
            patch.object(NVFP4KVCacheMethod, "load_scales_from_model"),
            patch.object(kcc, "get_kv_cache_quant_method", side_effect=_make_method),
            patch.object(
                kcc, "attention_backends", return_value=("triton", "trtllm_mha")
            ),
        ):
            method = kcc.KVCacheConfigurator._build_fp4_quant_method(cfg, num_layers=1)

        self.assertEqual(
            [access.kind for access in method.active_attention_accesses()],
            [
                KVCacheAttentionAccessKind.GATHER_DEQUANT,
                KVCacheAttentionAccessKind.GATHER_DEQUANT,
            ],
        )

    def test_xqa_recipe_retains_linear_scales(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        size, heads, dim, layers = 64, 8, 128, 4
        xqa = NVFP4KVCacheMethod(
            num_layers=layers,
            device="cpu",
            page_size=16,
            native_scale_layout=False,
        )
        xqa.configure_attention_backends("flashinfer", "trtllm_mha")
        bufs = xqa.create_buffers(size, heads, dim, layers, "cpu")

        self.assertIsNotNone(bufs["k_scale_buffer"])
        self.assertIsNotNone(bufs["dq_k_buffer"])
        self.assertIsNone(bufs["native_k_scale_buffer"])
        self.assertFalse(xqa.needs_native_fp4_scales())
        self.assertEqual(
            xqa.compute_cell_size(heads, dim, layers, 1),
            4096 + 512 + 2048,
        )

    def test_native_v_scale_swizzle_reference(self):
        from sglang.test.kernels.nvfp4_kv_reference import (
            nvfp4_v_scale_swizzle_indices,
        )

        token = torch.arange(16)[:, None]
        scale = torch.arange(8)[None, :]
        swizzled_token, swizzled_scale = nvfp4_v_scale_swizzle_indices(
            token, scale, scale_dim=8
        )

        # Every logical (token, scale) pair maps bijectively inside each
        # four-token group and agrees with FlashInfer/TRT-LLM's published map.
        flat = (swizzled_token * 8 + swizzled_scale).flatten()
        self.assertEqual(torch.unique(flat).numel(), 16 * 8)
        self.assertEqual(
            (swizzled_token[3, 7].item(), swizzled_scale[3, 7].item()), (3, 7)
        )
        self.assertEqual(
            (swizzled_token[1, 4].item(), swizzled_scale[1, 4].item()), (2, 1)
        )

    def test_sm100_scale_loading_preserves_uncalibrated_fallback(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        attention = SimpleNamespace(
            layer_id=0,
            k_scale=torch.tensor(1.0),
            v_scale=torch.tensor(1.0),
        )
        model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=attention))]
        )
        method = NVFP4KVCacheMethod(num_layers=1, device="cpu")

        with patch(
            "sglang.srt.layers.quantization.fp4_kv_cache_quant_method.get_platform",
            return_value=SimpleNamespace(is_sm100=True),
        ):
            method.load_scales_from_model(model)

        self.assertEqual(method.get_bmm_scales(0), (1.0, 1.0))

    def test_sm100_scale_loading_converts_calibrated_checkpoint_scales(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        attention = SimpleNamespace(
            layer_id=0,
            k_scale=torch.tensor(0.002),
            v_scale=torch.tensor(0.003),
        )
        model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=attention))]
        )
        method = NVFP4KVCacheMethod(num_layers=1, device="cpu")

        with patch(
            "sglang.srt.layers.quantization.fp4_kv_cache_quant_method.get_platform",
            return_value=SimpleNamespace(is_sm100=True),
        ):
            method.load_scales_from_model(model)

        k_scale, v_scale = method.get_bmm_scales(0)
        self.assertAlmostEqual(k_scale, 0.012)
        self.assertAlmostEqual(v_scale, 0.018)


class TestFP4E4M3Block16KVCacheMethod(CustomTestCase):
    def test_properties_and_buffers(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            FP4E4M3Block16KVCacheMethod,
            get_kv_cache_quant_method,
            resolve_kv_cache_quant,
        )

        self.assertEqual(resolve_kv_cache_quant("fp4_e4m3_block16"), "fp4_e4m3_block16")
        m = get_kv_cache_quant_method("fp4_e4m3_block16")
        self.assertIsInstance(m, FP4E4M3Block16KVCacheMethod)
        self.assertFalse(m.needs_dequant_workspace())
        self.assertTrue(m.needs_plain_kv_dequant_read())
        self.assertEqual(m.plain_attention_kv_dtype(), torch.bfloat16)
        self.assertFalse(m.needs_native_fp4_scales())
        self.assertFalse(m.needs_global_scale())

        size, heads, dim, layers = 64, 2, 256, 3
        bufs = m.create_buffers(size, heads, dim, layers, "cpu")
        self.assertEqual(len(bufs["k_buffer"]), layers)
        self.assertEqual(bufs["k_buffer"][0].shape, (size, heads, dim // 2))
        self.assertEqual(bufs["v_scale_buffer"][0].shape, (size, heads, dim // 16))
        self.assertEqual(bufs["k_buffer"][0].dtype, torch.uint8)
        self.assertIsNone(bufs["dq_k_buffer"])
        self.assertEqual(
            m.compute_cell_size(heads, dim, layers, 1),
            heads * (dim // 2 + dim // 16) * layers * 2,
        )

    def test_dequantize_nibble_order_and_scale(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            FP4E4M3Block16KVCacheMethod,
        )

        codes = torch.full((1, 1, 8), 0x71, dtype=torch.uint8)
        codes[0, 0, 1] = 0xA3
        scales = torch.full((1, 1, 1), 2.0).to(torch.float8_e4m3fn).view(torch.uint8)
        out = FP4E4M3Block16KVCacheMethod().dequantize_kv_tensor(
            codes, scales, 0, torch.float32
        )
        expected = torch.tensor([1.0, 12.0, 3.0, -2.0] + [1.0, 12.0] * 6)
        self.assertTrue(torch.equal(out.flatten(), expected))


class TestFP4MXBlock16KVQuantizeUtil(CustomTestCase):
    """Test the existing block-16 FP4 FP4MXBlock16KVQuantizeUtil roundtrip."""

    def test_roundtrip_cpu(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            FP4MXBlock16KVQuantizeUtil,
        )

        x = torch.randn(4, 8, 128, dtype=torch.bfloat16)
        packed, scales = FP4MXBlock16KVQuantizeUtil.batched_quantize(x)
        reconstructed = FP4MXBlock16KVQuantizeUtil.batched_dequantize(packed, scales)

        self.assertEqual(reconstructed.shape, x.shape)
        rel_error = (
            x.float() - reconstructed.float()
        ).abs().mean() / x.float().abs().mean()
        self.assertLess(rel_error, 0.5)


class TestNVFP4KVQuantizeUtilSM90Dequantize(CustomTestCase):
    """The SM90 dequantize fallback is pure PyTorch, so it runs on CPU."""

    _SM90 = SimpleNamespace(is_sm90=True, is_sm100=False, is_sm120=False)

    def test_dequantize_matches_reference_for_every_shape(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            E2M1_VALUES,
            NVFP4KVQuantizeUtil,
        )
        from sglang.test.quant_ref_utils import nvfp4_kv_quantize

        global_scale = torch.tensor([0.5])
        # [tokens, heads, head_dim], as the KV cache stores it
        for b, m, n in [(1, 1, 32), (1, 4, 32), (3, 1, 64), (5, 8, 128)]:
            x = torch.randn(b * m, n, dtype=torch.bfloat16)
            packed, scales = nvfp4_kv_quantize(x, global_scale)

            codes = torch.stack([packed & 0x0F, packed >> 4], dim=-1).view(b * m, n)
            block_scales = scales.view(torch.float8_e4m3fn).float()
            expected = (
                torch.tensor(E2M1_VALUES)[codes.long()].view(b * m, n // 16, 16)
                * block_scales.unsqueeze(-1)
                * global_scale
            ).view(b, m, n)

            with patch(
                "sglang.srt.layers.quantization.kvfp4_tensor.get_platform",
                return_value=self._SM90,
            ):
                out = NVFP4KVQuantizeUtil.dequantize(
                    packed.view(b, m, n // 2),
                    scales.view(torch.float8_e4m3fn).view(b, m, n // 16),
                    global_scale,
                    dtype=torch.float32,
                )

            self.assertEqual(out.shape, (b, m, n))
            torch.testing.assert_close(out, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
