"""Tests for CSF-compressed NVFP4 block scales (sm12x W4A16 MoE path).

Covers the three contracts the feature rests on:
  1. ``encode_swizzled_sf`` round-trips losslessly (expand == original
     swizzled bytes) -- for pure nibble payloads and for payloads with
     exception overrides (rows whose codes exceed the 16-value window) --
     and rejects payloads whose compression ratio is below the
     profitability threshold (keeps raw scales).
  2. ``expand_csf_scales`` writes only routed experts and is exact for them.
  3. ``run_moe_w4a16`` with CSF-expanded scales is bit-identical to the raw
     scales (the kernel is unchanged; the scratch restores exact bytes).

Randomized scale payloads use row-local code bands, mirroring real
checkpoints (block scales of one output channel cluster in a few e4m3
codes); uniform-random code draws defeat CSF by construction, matching the
measured modelopt-export ratio of 0.75 before value-LUT remapping.

Run: python3 test/registered/kernels/ops/moe/test_sm12x_csf_scales.py
"""

import unittest

import torch

from sglang.srt.layers.quantization.utils import swizzle_blockscale
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")

_NEEDS_CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 12


def _swizzled_sf(e, n, k, device, seed):
    """Synthetic swizzled e4m3 scales with per-row code locality."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    palette = torch.linspace(0.03, 0.45, 26, device=device).to(torch.float8_e4m3fn)
    band = torch.randint(0, 14, (e, n, 1), device=device, generator=g)
    jit = torch.randint(0, 4, (e, n, k), device=device, generator=g)
    lin = palette[(band + jit).clamp_(0, 25).long()]
    return swizzle_blockscale(lin).contiguous()


def _swizzled_sf_with_exceptions(e, n, k, device, seed, every=8):
    """Locality payload in which every ``every``-th logical row has one high
    palette code (>= 18) in every second 4-value block-scale group.  Each
    touched group spans more than the 16-value g4 window, so the encoder is
    forced to emit exceptions (one per overflowing group, bounded per row by
    the encode-time ``MAX_ROW_EXC`` cap) and the override kernels + uint32
    exception unpack get executed.  Sparse rows keep the ratio profitable.
    """
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    palette = torch.linspace(0.03, 0.45, 26, device=device).to(torch.float8_e4m3fn)
    band = torch.randint(0, 14, (e, n, 1), device=device, generator=g)
    jit = torch.randint(0, 4, (e, n, k), device=device, generator=g)
    idx = (band + jit).clamp_(0, 25).clone()
    rows = torch.arange(0, n, every, device=device)
    cols = torch.arange(0, k, 2, device=device)
    blk = idx.index_select(1, rows).index_select(2, cols)
    blk = torch.randint(18, 26, blk.shape, device=device, generator=g).to(idx.dtype)
    row_view = idx[:, rows, :]
    row_view[:, :, cols] = blk
    idx[:, rows, :] = row_view
    return swizzle_blockscale(palette[idx.long()]).contiguous()


@unittest.skipUnless(_NEEDS_CUDA, "CSF expand kernels require SM120+")
class TestSm12xCsfScales(CustomTestCase):
    E, H, I, TOPK = 16, 2560, 768, 8

    def setUp(self):
        from sglang.srt.layers.moe import csf_nvfp4

        csf_nvfp4._SCRATCH.clear()  # keep per-test geometry independent

    def _bundles(self, seed=3):
        from sglang.srt.layers.moe.csf_nvfp4 import encode_swizzled_sf

        dev = "cuda"
        torch.manual_seed(seed)
        e, H, I = self.E, self.H, self.I
        n13 = 2 * I
        sf13 = _swizzled_sf(e, n13, H // 16, dev, seed)
        sf2 = _swizzled_sf(e, H, I // 16, dev, seed + 1)
        return (
            encode_swizzled_sf(sf13.view(torch.uint8)),
            sf13,
            encode_swizzled_sf(sf2.view(torch.uint8)),
            sf2,
        )

    def test_encode_roundtrip_and_ratio(self):
        from sglang.srt.layers.moe.csf_nvfp4 import (
            expand_csf_scales,
            sf_scratch,
        )

        b13, sf13, _, _ = self._bundles()
        self.assertIsNotNone(b13, "realistic-scale payload must compress")
        self.assertGreaterEqual(b13.ratio, 1.05)
        original = sf13.view(torch.uint8)
        out = sf_scratch(tuple(original.shape), torch.device("cuda"))
        out.fill_(0)
        ids = torch.arange(self.E, dtype=torch.int32, device="cuda").view(
            2, self.E // 2
        )
        expand_csf_scales(b13, ids, out)
        self.assertTrue(torch.equal(out, original))

    def test_expand_exception_payload(self):
        """Rows exceeding the 16-value window must round-trip via overrides."""
        from sglang.srt.layers.moe.csf_nvfp4 import (
            encode_swizzled_sf,
            expand_csf_scales,
            sf_scratch,
        )

        e = self.E
        # Both serving geometries: w13 [2I, H/16] and w2 [H, I/16].
        for label, n, k in (
            ("w13", 2 * self.I, self.H // 16),
            ("w2", self.H, self.I // 16),
        ):
            with self.subTest(geometry=label):
                sf = _swizzled_sf_with_exceptions(e, n, k, "cuda", 11)
                b = encode_swizzled_sf(sf.view(torch.uint8))
                self.assertIsNotNone(b, "sparse-wide payload must still compress")
                self.assertGreater(b.ratio, 1.05)
                self.assertGreater(
                    b.exceptions.numel(), 0, "payload must force the exception path"
                )
                original = sf.view(torch.uint8)
                out = sf_scratch(tuple(original.shape), torch.device("cuda"))
                # numel == e exercises the routed-slot-direct kernels;
                # doubled ids exceed the crossover and exercise the masked
                # _expand_kernel / _expand_exceptions_kernel pair.
                for ids_label, ids in (
                    (
                        "direct",
                        torch.arange(e, dtype=torch.int32, device="cuda").view(
                            2, e // 2
                        ),
                    ),
                    (
                        "masked",
                        torch.arange(e, dtype=torch.int32, device="cuda")
                        .repeat(2)
                        .view(2, e),
                    ),
                ):
                    with self.subTest(grid=ids_label):
                        out.fill_(0)
                        expand_csf_scales(b, ids, out)
                        self.assertTrue(
                            torch.equal(out, original),
                            f"exception overrides lost or misplaced bytes ({label}, {ids_label})",
                        )

    def test_shared_route_mask_matches_per_call(self):
        """One mask built for shared ids must expand both projections exactly."""
        from sglang.srt.layers.moe.csf_nvfp4 import (
            build_route_mask,
            expand_csf_scales,
            sf_scratch,
        )

        b13, sf13, b2, sf2 = self._bundles()
        self.assertTrue(b13 and b2)
        torch.manual_seed(5)
        ids = torch.randint(0, self.E, (6, self.TOPK), dtype=torch.int32, device="cuda")
        ids.view(-1)[0] = -1  # shared mask must ignore pads identically
        mask = build_route_mask(ids, self.E)
        # Content check against a host-computed one-hot: the singleton mask
        # buffer would be rebuilt identically by a per-call build, so only
        # this pins what build_route_mask must produce.
        want = torch.zeros(self.E, dtype=torch.int8, device="cuda")
        want[ids[ids >= 0].unique()] = 1
        self.assertTrue(torch.equal(mask, want), "route mask content wrong")
        for b, sf in ((b13, sf13), (b2, sf2)):
            original = sf.view(torch.uint8)
            # One arena per shape (the production contract): expand,
            # snapshot, re-fill, expand with the shared mask, compare.
            arena = sf_scratch(tuple(original.shape), torch.device("cuda"))
            arena.fill_(0xAA)
            expand_csf_scales(b, ids, arena)  # per-call mask
            ref = arena.clone()
            arena.fill_(0xAA)
            expand_csf_scales(b, ids, arena, mask)  # runner path
            self.assertTrue(
                torch.equal(ref, arena),
                "shared-mask expansion differs from per-call",
            )
            self.assertTrue(
                torch.equal(
                    arena[ids[ids >= 0].unique()], original[ids[ids >= 0].unique()]
                ),
                "shared-mask path corrupted an active expert",
            )

    def test_expand_only_routed_experts(self):
        from sglang.srt.layers.moe.csf_nvfp4 import expand_csf_scales, sf_scratch

        b13, sf13, _, _ = self._bundles()
        original = sf13.view(torch.uint8)
        out = sf_scratch(tuple(original.shape), torch.device("cuda"))
        torch.manual_seed(0)
        # (2, TOPK) has numel == E -> routed-slot-direct kernels; (4, TOPK)
        # exceeds E -> the masked kernels.  Both must ignore pad ids (<0 and
        # >=e) and leave inactive experts' arena slots untouched.
        for rows, grid in ((2, "direct"), (4, "masked")):
            with self.subTest(grid=grid):
                out.fill_(0xAA)
                ids = torch.randint(
                    0, self.E, (rows, self.TOPK), dtype=torch.int32, device="cuda"
                )
                ids.view(-1)[0] = -1  # LLaDA pad id must be ignored
                ids.view(-1)[1] = self.E + 5  # out-of-range pad too
                expand_csf_scales(b13, ids, out)
                active = ids[(ids >= 0) & (ids < self.E)].unique()
                inactive = torch.tensor(
                    [e for e in range(self.E) if e not in active.tolist()],
                    device="cuda",
                )
                for e in active.tolist():
                    self.assertTrue(
                        torch.equal(out[e], original[e]), f"expert {e} mismatched"
                    )
                self.assertTrue(bool((out[inactive] == 0xAA).all()))

    def test_w4a8_pad_rows_stale_arena_safe(self):
        """W4A8 (canonical swizzled scales, bucket-padded ids) must not let
        stale arena bytes reach real rows.

        The arena holds only this batch's routed experts; inactive rows
        carry whatever a previous layer's expansion left -- here NaN e4m3
        (0x7F).  The fused W4A8 arm pads ids to the bucket with ``e``,
        clamps to ``e - 1`` (an expert kept inactive here), and slices
        ``out[:t]``; this pins that the padding + stale rows neither NaN
        nor shift the real-token outputs (byte-equal to the same padded
        run over exact scales).
        """
        from sglang.kernels.ops.moe.sm12x_nvfp4_w4a8_moe import run_moe_w4a8
        from sglang.srt.layers.moe.csf_nvfp4 import (
            build_route_mask,
            expand_csf_scales,
            sf_scratch,
        )

        b13, sf13, b2, sf2 = self._bundles()
        self.assertTrue(b13 and b2)
        e, H, I, TOPK = self.E, self.H, self.I, self.TOPK
        dev = "cuda"
        g = torch.Generator(device=dev)
        g.manual_seed(21)
        w13 = torch.randint(0, 256, (e, 2 * I, H // 2), dtype=torch.uint8, device=dev)
        w2 = torch.randint(0, 256, (e, H, I // 2), dtype=torch.uint8, device=dev)
        gs = torch.rand(e, 2, device=dev, generator=g)
        gs13 = gs[:, 0].float().contiguous()
        gs2 = gs[:, 1].float().contiguous()
        sc13 = sf_scratch(tuple(sf13.view(torch.uint8).shape), torch.device(dev))
        sc2 = sf_scratch(tuple(sf2.view(torch.uint8).shape), torch.device(dev))
        T, bucket = 4, 8  # padded run: the fused arm pads to the bucket
        # Route only experts 0..e-5: e-1 (the pad clamp target) and three
        # others stay stale.
        ids = torch.randint(
            0, e - 4, (T, TOPK), dtype=torch.int32, device=dev, generator=g
        )
        wts = torch.rand(T, TOPK, dtype=torch.float32, device=dev, generator=g)
        x = torch.randn(T, H, dtype=torch.bfloat16, device=dev, generator=g)
        ids_pad = torch.full((bucket, TOPK), e, dtype=torch.int32, device=dev)
        ids_pad[:T] = ids
        ids_pad = ids_pad.clamp(min=-1, max=e - 1)
        wts_pad = torch.zeros(bucket, TOPK, dtype=torch.float32, device=dev)
        wts_pad[:T] = wts
        x_pad = torch.zeros(bucket, H, dtype=torch.bfloat16, device=dev)
        x_pad[:T] = x
        mask = build_route_mask(ids, e)
        # Stale state: NaN scale bytes everywhere, then the batch's routed
        # experts expand their exact bytes -- inactive rows (incl. the
        # pad-clamped e-1) stay NaN.
        sc13.fill_(0x7F)
        sc2.fill_(0x7F)
        expand_csf_scales(b13, ids, sc13, mask)
        expand_csf_scales(b2, ids, sc2, mask)
        out_stale = run_moe_w4a8(
            x_pad,
            ids_pad,
            wts_pad,
            w13,
            sc13.view(torch.float8_e4m3fn),
            gs13,
            w2,
            sc2.view(torch.float8_e4m3fn),
            gs2,
            sf_swizzled=True,
        )
        torch.cuda.synchronize()
        self.assertTrue(
            bool(out_stale[:T].isfinite().all()),
            "stale/NaN arena rows or pad-clamped rows leaked NaN into W4A8 real rows",
        )
        # Same padded run over fully exact scales: real rows must be byte-
        # equal (identical tiles feed them), pinning inertness, not luck.
        sc13.copy_(sf13.view(torch.uint8))
        sc2.copy_(sf2.view(torch.uint8))
        out_exact = run_moe_w4a8(
            x_pad,
            ids_pad,
            wts_pad,
            w13,
            sc13.view(torch.float8_e4m3fn),
            gs13,
            w2,
            sc2.view(torch.float8_e4m3fn),
            gs2,
            sf_swizzled=True,
        )
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(out_stale[:T], out_exact[:T]),
            "stale arena rows changed W4A8 real-token outputs",
        )

    def test_w4a4_csf_arm_bit_exact(self):
        """W4A4 prefill arm: CSF arena scales + load-time bound == raw.

        The arm's activation bound (_cs_tensor) would dequantize the whole
        scale payload through the pointer-keyed cache -- impossible on a
        routed-only arena -- so CSF layers carry a load-time scalar
        (_compute_cs over the raw payload).  Experts never present in
        ``ids`` keep NaN e4m3 (0x7F) arena bytes; real rows must be
        bit-identical to the raw run (the kernel is bit-deterministic,
        pinned by the same-input repeat).
        """
        from sglang.kernels.ops.moe.sm12x_nvfp4_w4a4v3_moe import (
            _compute_cs,
            run_moe_w4a4,
        )
        from sglang.srt.layers.moe.csf_nvfp4 import (
            build_route_mask,
            expand_csf_scales,
            sf_scratch,
        )

        b13, sf13, b2, sf2 = self._bundles()
        self.assertTrue(b13 and b2)
        dev = "cuda"
        e, H, I, TOPK = self.E, self.H, self.I, self.TOPK
        g = torch.Generator(device=dev)
        g.manual_seed(11)
        w13 = torch.randint(0, 256, (e, 2 * I, H // 2), dtype=torch.uint8, device=dev)
        w2 = torch.randint(0, 256, (e, H, I // 2), dtype=torch.uint8, device=dev)
        gs13 = torch.rand(e, device=dev, generator=g).float()
        gs2 = torch.rand(e, device=dev, generator=g).float()
        a13 = torch.full((), 1.0, device=dev)
        a2 = torch.full((), 1.0, device=dev)
        T = 16
        hs = torch.randn(T, H, dtype=torch.bfloat16, device=dev, generator=g)
        # Experts e-4..e-1 are never routed: their arena slots stay stale.
        ids = torch.randint(
            0, e - 4, (T, TOPK), dtype=torch.int32, device=dev, generator=g
        )
        wts = torch.rand(T, TOPK, dtype=torch.float32, device=dev, generator=g)
        o_raw = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
        o_rep = torch.empty_like(o_raw)
        run_moe_w4a4(hs, ids, wts, w13, sf13, gs13, w2, sf2, gs2, a13, a2, o_raw)
        run_moe_w4a4(hs, ids, wts, w13, sf13, gs13, w2, sf2, gs2, a13, a2, o_rep)
        self.assertTrue(torch.equal(o_raw, o_rep), "W4A4 arm not bit-deterministic")
        # The load-time hook computation, over the same raw payload the
        # pointer-keyed launch-time path would see.
        cs = _compute_cs(I, w2, sf2, gs2)
        sc13 = sf_scratch(tuple(sf13.view(torch.uint8).shape), torch.device(dev))
        sc2 = sf_scratch(tuple(sf2.view(torch.uint8).shape), torch.device(dev))
        sc13.fill_(0x7F)  # stale/NaN scale bytes...
        sc2.fill_(0x7F)
        mask = build_route_mask(ids, e)
        expand_csf_scales(b13, ids, sc13, mask)  # ...except routed experts
        expand_csf_scales(b2, ids, sc2, mask)
        o_csf = torch.empty_like(o_raw)
        run_moe_w4a4(
            hs,
            ids,
            wts,
            w13,
            sc13.view(torch.float8_e4m3fn),
            gs13,
            w2,
            sc2.view(torch.float8_e4m3fn),
            gs2,
            a13,
            a2,
            o_csf,
            cs=cs,
        )
        torch.cuda.synchronize()
        self.assertTrue(bool(o_csf.isfinite().all()))
        self.assertTrue(torch.equal(o_raw, o_csf), "CSF W4A4 arm diverged from raw")

    def test_rejects_uncompressible_payload(self):
        from sglang.srt.layers.moe.csf_nvfp4 import encode_swizzled_sf

        # Uniform draws over a full 26-value palette per row defeat the
        # windowed delta format (measured ratio < 1): must return None.
        g = torch.Generator(device="cuda")
        g.manual_seed(7)
        palette = torch.linspace(0.03, 0.45, 26, device="cuda").to(torch.float8_e4m3fn)
        idx = torch.randint(0, 26, (4, 256, 64), device="cuda", generator=g)
        sf = palette[idx.long()].contiguous().view(torch.uint8)
        self.assertIsNone(encode_swizzled_sf(sf))

    def test_kernel_outputs_bit_exact_raw_vs_csf(self):
        from sglang.kernels.ops.moe.sm12x_nvfp4_w4a16_moe import (
            allocate_workspace,
            run_moe_w4a16,
        )
        from sglang.srt.layers.moe.csf_nvfp4 import expand_csf_scales, sf_scratch

        b13, sf13, b2, sf2 = self._bundles()
        self.assertTrue(b13 and b2)
        dev = "cuda"
        e, H, I, TOPK = self.E, self.H, self.I, self.TOPK
        torch.manual_seed(3)
        n13 = 2 * I
        w13 = torch.randint(0, 256, (e, n13, H // 2), dtype=torch.uint8, device=dev)
        w2 = torch.randint(0, 256, (e, H, I // 2), dtype=torch.uint8, device=dev)
        gs = torch.rand(e, 2, device=dev)
        gs13 = gs[:, 0].float().contiguous()
        gs2 = gs[:, 1].float().contiguous()
        sc13 = sf_scratch(tuple(sf13.view(torch.uint8).shape), torch.device(dev))
        sc2 = sf_scratch(tuple(sf2.view(torch.uint8).shape), torch.device(dev))
        for T in (1, 16):
            g = torch.Generator(device=dev)
            g.manual_seed(100 + T)
            hs = torch.randn(T, H, dtype=torch.bfloat16, device=dev, generator=g)
            ids = torch.randint(
                0, e, (T, TOPK), dtype=torch.int32, device=dev, generator=g
            )
            wts = torch.rand(T, TOPK, dtype=torch.float32, device=dev, generator=g)
            ws = allocate_workspace(
                num_tokens=T,
                hidden_size=H,
                intermediate_size=I,
                num_experts=e,
                top_k=TOPK,
                is_gated=True,
                device=dev,
            )
            o_raw = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
            o_csf = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
            o_gemm = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
            run_moe_w4a16(
                hs, ids, wts, w13, sf13, gs13, w2, sf2, gs2, o_raw, workspace=ws
            )
            expand_csf_scales(b13, ids, sc13)
            expand_csf_scales(b2, ids, sc2)
            run_moe_w4a16(
                hs,
                ids,
                wts,
                w13,
                sc13.view(torch.float8_e4m3fn),
                gs13,
                w2,
                sc2.view(torch.float8_e4m3fn),
                gs2,
                o_csf,
                workspace=ws,
            )
            # In-GEMM arm: the scratch holds poison, so equality also proves
            # the kernel decoded from the CSF planes and never touched the
            # arena.
            sc13.fill_(0x7F)
            sc2.fill_(0x7F)
            run_moe_w4a16(
                hs,
                ids,
                wts,
                w13,
                sc13.view(torch.float8_e4m3fn),
                gs13,
                w2,
                sc2.view(torch.float8_e4m3fn),
                gs2,
                o_gemm,
                workspace=ws,
                csf13=b13,
                csf2=b2,
            )
            torch.cuda.synchronize()
            self.assertTrue(bool(o_csf.isfinite().all()))
            self.assertTrue(bool(o_gemm.isfinite().all()))
            self.assertTrue(torch.equal(o_raw, o_csf), f"CSF path diverged at T={T}")
            self.assertTrue(
                torch.equal(o_raw, o_gemm), f"in-GEMM CSF decode diverged at T={T}"
            )

    def test_cross_layer_exception_bucket_reuse(self):
        from sglang.kernels.ops.moe.sm12x_nvfp4_w4a16_moe import (
            allocate_workspace,
            run_moe_w4a16,
        )

        # The in-GEMM kernel is compiled once per (T, geometry, csf) and
        # reused across MoE layers, but tvm-ffi binds gEX.shape[0] statically
        # while each layer's exception count differs.  Two layers with the
        # same geometry and *different* exception buckets must both decode
        # bit-exact through the shared kernel -- a per-layer frozen length
        # would raise "Mismatched gEX13.shape[0]" on the second call.  This
        # mirrors the live 48-layer crash, which a single-bundle test cannot
        # see.
        dev = "cuda"
        e, H, I, TOPK = self.E, self.H, self.I, self.TOPK
        n13 = 2 * I
        torch.manual_seed(3)
        w13 = torch.randint(0, 256, (e, n13, H // 2), dtype=torch.uint8, device=dev)
        w2 = torch.randint(0, 256, (e, H, I // 2), dtype=torch.uint8, device=dev)
        gs = torch.rand(e, 2, device=dev)
        gs13 = gs[:, 0].float().contiguous()
        gs2 = gs[:, 1].float().contiguous()

        from sglang.srt.layers.moe.csf_nvfp4 import encode_swizzled_sf

        b13a = encode_swizzled_sf(
            _swizzled_sf(e, n13, H // 16, dev, 3).view(torch.uint8)
        )  # no exceptions -> bucket 1
        b13b = encode_swizzled_sf(
            _swizzled_sf_with_exceptions(e, n13, H // 16, dev, 3, every=4).view(
                torch.uint8
            )
        )  # dense exceptions -> large bucket
        self.assertIsNotNone(b13a)
        self.assertIsNotNone(b13b)
        self.assertNotEqual(
            b13a.exceptions.numel(),
            b13b.exceptions.numel(),
            "payloads must land in different exception buckets",
        )
        b2a = encode_swizzled_sf(_swizzled_sf(e, H, I // 16, dev, 4).view(torch.uint8))
        b2b = encode_swizzled_sf(
            _swizzled_sf_with_exceptions(e, H, I // 16, dev, 4, every=4).view(
                torch.uint8
            )
        )

        g = torch.Generator(device=dev)
        g.manual_seed(500)
        T = 1
        hs = torch.randn(T, H, dtype=torch.bfloat16, device=dev, generator=g)
        ids = torch.randint(0, e, (T, TOPK), dtype=torch.int32, device=dev, generator=g)
        wts = torch.rand(T, TOPK, dtype=torch.float32, device=dev, generator=g)
        ws = allocate_workspace(T, H, I, e, TOPK, True, dev)
        o_raw = torch.empty(T, H, dtype=torch.bfloat16, device=dev)

        # "Layer A": the sparse payload compiles the shared kernel first.
        sf13a = _swizzled_sf(e, n13, H // 16, dev, 3)
        sf2a = _swizzled_sf(e, H, I // 16, dev, 4)
        run_moe_w4a16(
            hs, ids, wts, w13, sf13a, gs13, w2, sf2a, gs2, o_raw, workspace=ws
        )
        poison13 = torch.full((e, n13, H // 16), 0x7F, dtype=torch.uint8, device=dev)
        poison2 = torch.full((e, H, I // 16), 0x7F, dtype=torch.uint8, device=dev)
        o_a = torch.empty_like(o_raw)
        run_moe_w4a16(
            hs,
            ids,
            wts,
            w13,
            poison13.view(torch.float8_e4m3fn),
            gs13,
            w2,
            poison2.view(torch.float8_e4m3fn),
            gs2,
            o_a,
            workspace=ws,
            csf13=b13a,
            csf2=b2a,
        )
        # "Layer B": the dense payload reuses the compiled kernel with a
        # different gEX length; pre-fix this raises on the shape check.
        o_b = torch.empty_like(o_raw)
        sf13b = _swizzled_sf_with_exceptions(e, n13, H // 16, dev, 3, every=4)
        sf2b = _swizzled_sf_with_exceptions(e, H, I // 16, dev, 4, every=4)
        run_moe_w4a16(
            hs, ids, wts, w13, sf13b, gs13, w2, sf2b, gs2, o_b, workspace=ws
        )  # raw oracle for the dense layer
        o_bg = torch.empty_like(o_raw)
        run_moe_w4a16(
            hs,
            ids,
            wts,
            w13,
            poison13.view(torch.float8_e4m3fn),
            gs13,
            w2,
            poison2.view(torch.float8_e4m3fn),
            gs2,
            o_bg,
            workspace=ws,
            csf13=b13b,
            csf2=b2b,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(o_raw, o_a), "sparse layer diverged")
        self.assertTrue(torch.equal(o_b, o_bg), "dense layer diverged after reuse")


if __name__ == "__main__":
    unittest.main()
