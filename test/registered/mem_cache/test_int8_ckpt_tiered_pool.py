"""Tests for the tiered int8 checkpoint pool (GPU tier + pinned-RAM tier).

Covers MambaSlotAllocator's two-tier id space (device ids [1, size], RAM ids
(size, size+host_slots], device-first alloc, tier-aware free) and
MambaCheckpointPool's RAM tier: spill-to-RAM stores through the private GPU
staging row, RAM->GPU promotions with event-completion draining, and the
estimate that sizes the RAM tier. CPU legs only here (the pool's host
allocator falls back to pageable memory without CUDA); the CUDA legs live in
test_int8_ckpt_tiered_pool_cuda.py, registered on a GPU runner.

    python -m pytest test/registered/mem_cache/test_int8_ckpt_tiered_pool.py -v
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.mem_cache.mamba_checkpoint_pool import MambaCheckpointPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

H, V, K = 8, 16, 16
L = 2
CONV_SHAPE = (4, K)


def _pool_kwargs(**over):
    kw = dict(
        num_layers=L,
        num_slots=8,
        num_heads=H,
        head_v_dim=V,
        head_k_dim=K,
        conv_shapes=[CONV_SHAPE],
        conv_dtype=torch.bfloat16,
        temporal_dtype=torch.bfloat16,
    )
    kw.update(over)
    return kw


def _active_pool(n=10):
    temporal = torch.zeros(L, n, H, V, K, dtype=torch.bfloat16)
    conv = [torch.zeros(L, n, *CONV_SHAPE, dtype=torch.bfloat16)]
    return SimpleNamespace(mamba_cache=SimpleNamespace(temporal=temporal, conv=conv))


class TestMambaSlotAllocatorTiers(unittest.TestCase):
    def test_default_is_untouched_single_tier(self):
        # The active mamba pool keeps using host_slots=0: identity translate,
        # ids in [1, size], no host free list ever holds anything.
        alloc = MambaSlotAllocator(4, "cpu")
        self.assertEqual(alloc.available_size(), 4)
        ids = alloc.alloc(4)
        self.assertEqual(sorted(ids.tolist()), [1, 2, 3, 4])
        self.assertIsNone(alloc.alloc(1))
        self.assertTrue(torch.equal(alloc.translate(ids), ids))
        alloc.free(ids)
        self.assertEqual(alloc.available_size(), 4)
        self.assertEqual(alloc.free_host_slots.numel(), 0)

    def test_alloc_is_device_first(self):
        alloc = MambaSlotAllocator(3, "cpu", host_slots=2)
        self.assertEqual(alloc.available_size(), 5)
        ids = alloc.alloc(5)
        self.assertEqual(ids.tolist(), [1, 2, 3, 4, 5])
        self.assertIsNone(alloc.alloc(1))
        self.assertEqual(
            [alloc.tier_of(i) for i in (3, 4)], [("device", 3), ("host", 1)]
        )

    def test_free_routes_ids_to_their_tier(self):
        # If a freed RAM id ever landed on the device free list, a later alloc
        # would hand out an id past the GPU rows -> out-of-range row writes.
        alloc = MambaSlotAllocator(3, "cpu", host_slots=2)
        alloc.alloc(5)
        alloc.free(torch.tensor([3, 5], dtype=torch.int64))
        self.assertEqual(alloc.free_slots.tolist(), [3])
        self.assertEqual(alloc.free_host_slots.tolist(), [5])
        again = alloc.alloc(2)
        self.assertEqual(again.tolist(), [3, 5])

    def test_clear_refills_both_tiers(self):
        alloc = MambaSlotAllocator(3, "cpu", host_slots=2)
        alloc.alloc(5)
        alloc.clear()
        self.assertEqual(alloc.available_size(), 5)
        self.assertEqual(sorted(alloc.free_slots.tolist()), [1, 2, 3])
        self.assertEqual(sorted(alloc.free_host_slots.tolist()), [4, 5])


class TestTieredCheckpointPool(unittest.TestCase):
    def setUp(self):
        # Deterministic host tier on CUDA dev boxes too: no pinned registration.
        patcher = mock.patch.object(
            MambaCheckpointPool,
            "_alloc_host",
            lambda self, shape, dtype: torch.empty(shape, dtype=dtype, device="cpu"),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _pool(self, **over):
        return MambaCheckpointPool(device="cpu", **_pool_kwargs(**over))

    def test_sizing_staging_row_and_estimate(self):
        pool = self._pool(host_slots=4)
        self.assertEqual(pool.available_size(), 12)
        self.assertEqual(pool.device_available_size(), 8)
        self.assertEqual(pool.host_available_size(), 4)
        # The staging ring starts at this row and runs _STAGING_RING_DEPTH
        # rows past the device tier, addressed by neither tier's free list.
        self.assertEqual(pool.staging_row, 9)
        self.assertEqual(pool.temporal.qdata.shape[1], 9 + 4)  # + ring rows
        est = MambaCheckpointPool.estimate_mem_usage_bytes(
            **_pool_kwargs(), staging_row=True
        )
        # est carries the pack-buffer row the CUDA tier adds; a CPU pool
        # (no copy stream) never allocates it.
        self.assertGreater(est["pack"], 0)
        self.assertEqual(est["total"] - est["pack"], pool.mem_usage_bytes())
        # RAM-tier sizing in maybe_init divides this into a byte budget.
        self.assertEqual(est["per_row"], pool.ckpt_slot_bytes())

    def test_store_to_ram_keeps_gpu_rows_untouched(self):
        pool = self._pool(host_slots=4)
        active = _active_pool()
        active.mamba_cache.temporal[:, 2] = torch.randn(
            L, H, V, K, dtype=torch.bfloat16
        )
        ids = pool.alloc(9)
        self.assertEqual(ids[-1].item(), 9)  # 8 device ids, then the RAM spill
        self.assertTrue(pool.is_host_slot(9))
        pool.store_from_active(active, torch.tensor([2]), ids[8:9])
        self.assertGreater(pool.host_temporal.qdata[:, pool.host_row(9)].abs().sum(), 0)
        # No device-tier row was consumed: the spill only touched host row 1
        # (via the staging row, verified by the promote roundtrip below).
        self.assertEqual(pool.device_available_size(), 0)
        self.assertEqual(pool.host_available_size(), 3)

    def test_device_tier_store_makes_no_host_reads(self):
        # The decode-path fast case: a tiered pool store that provably lands
        # on the GPU tier must not call Tensor.item() at all (any read waits
        # on queued kernels and drains the pipeline per store).
        pool = self._pool(host_slots=4)
        active = _active_pool()
        active.mamba_cache.temporal[:, 1] = torch.randn(
            L, H, V, K, dtype=torch.bfloat16
        )
        slot = pool.alloc(1)
        spy = mock.patch.object(
            torch.Tensor,
            "item",
            side_effect=AssertionError("device-tier store synced to host"),
        )
        with spy:
            pool.store_from_active(active, torch.tensor([1]), slot, assume_device=True)
        self.assertGreater(pool.temporal.qdata[:, 1].abs().sum(), 0)

    def test_promote_roundtrip_and_drain(self):
        pool = self._pool(host_slots=4)
        active = _active_pool()
        src = torch.randn(L, H, V, K, dtype=torch.bfloat16) * 6e-2
        active.mamba_cache.temporal[:, 2] = src
        ids = pool.alloc(9)
        host_id = ids[8:9]
        pool.store_from_active(active, torch.tensor([2]), host_id)

        self.assertIsNone(pool.alloc_device_slot())  # GPU tier full
        pool.free(torch.tensor([3], dtype=torch.int64))
        gpu_slot = pool.alloc_device_slot()
        self.assertEqual(gpu_slot.item(), 3)
        pool.promote(9, 3)
        self.assertEqual(pool.num_pending_promotions(), 1)
        # The promoted slot is pool-owned while a consumer may read it: it is
        # NOT on the free list even though its transfer is complete on CPU.
        self.assertNotIn(3, pool.allocator.free_slots.tolist())
        with self.assertRaises(AssertionError):
            pool.promote(3, 9)  # wrong tiers
        with self.assertRaises(ValueError):
            pool.load_to_active(active, host_id, torch.tensor([4]))

        out = _active_pool()
        pool.load_to_active(out, gpu_slot, torch.tensor([5]))
        rel = ((out.mamba_cache.temporal[:, 5] - src).norm() / src.norm()).item()
        self.assertLess(rel, 1e-2)

        # Consumption (load_to_active) returns the promoted slot.
        self.assertEqual(pool.num_pending_promotions(), 0)
        self.assertIn(3, pool.allocator.free_slots.tolist())

    def test_zero_alloc_returns_empty(self):
        alloc = MambaSlotAllocator(2, "cpu", host_slots=1)
        self.assertEqual(alloc.alloc(0).numel(), 0)

    def test_abandoned_promotion_releases_the_slot(self):
        pool = self._pool(host_slots=4)
        gpu_slot = pool.alloc_device_slot()
        pool.promote(9, int(gpu_slot.item()))
        pool.release_promotion(int(gpu_slot.item()))
        self.assertEqual(pool.num_pending_promotions(), 0)
        self.assertIn(int(gpu_slot.item()), pool.allocator.free_slots.tolist())
        # No-op for ids the pool never promoted.
        pool.release_promotion(12345)

    def test_staging_ring_round_robins(self):
        # Consecutive RAM spills must QUANTIZE INTO DIFFERENT ring rows (that
        # is what lets a queued D2H overlap the next spill), and the cursor
        # must wrap past the ring depth. Pin the row the quantize ACTUALLY
        # targets, not a re-derivation of the cursor.
        pool = self._pool(host_slots=8)
        active = _active_pool()
        active.mamba_cache.temporal[:, 1] = torch.randn(
            L, H, V, K, dtype=torch.bfloat16
        )
        rows_seen = []
        real_quant = pool._quantize_to_rows

        def spy(mamba, src, dst):
            rows_seen.extend(dst.tolist())
            return real_quant(mamba, src, dst)

        pool._quantize_to_rows = spy
        for ckpt in range(9, 14):  # 5 spills into a depth-4 ring
            pool.store_from_active(active, torch.tensor([1]), torch.tensor([ckpt]))
        self.assertEqual(rows_seen, [9, 10, 11, 12, 9])  # row 9 reused last
        self.assertEqual(pool._staging_next, 1)
        # clear() must reset the cursor AND the events (sentinels stand in
        # for CUDA events; a CPU pool never records real ones).
        pool._staging_busy_events = ["ev"] * pool.num_staging
        pool.clear()
        self.assertEqual(pool._staging_next, 0)
        self.assertEqual(pool._staging_busy_events, [None] * pool.num_staging)

    def test_two_ram_stores_do_not_clobber_the_staging_row(self):
        pool = self._pool(host_slots=4)
        active = _active_pool()
        a = torch.randn(L, H, V, K, dtype=torch.bfloat16) * 6e-2
        b = torch.randn(L, H, V, K, dtype=torch.bfloat16) * 6e-2
        for ref, ckpt in ((a, 9), (b, 10)):
            active.mamba_cache.temporal[:, 1] = ref
            pool.store_from_active(active, torch.tensor([1]), torch.tensor([ckpt]))
        # Each RAM row holds the quantized state stored into it, not the last
        # staging-row write.
        for slot_id, ref in ((9, a), (10, b)):
            deq = (
                pool.host_temporal.load(
                    torch.tensor([pool.host_row(slot_id)]), torch.bfloat16
                )
                .squeeze(1)
                .float()
            )
            self.assertLess(
                (deq - ref.float()).norm().item() / ref.float().norm().item(), 1e-2
            )

    def test_clear_releases_both_tiers(self):
        pool = self._pool(host_slots=4)
        active = _active_pool()
        ids = pool.alloc(10)
        pool.store_from_active(active, torch.tensor([0]), ids[9:])
        pool.free(ids[:2])
        pool.clear()
        self.assertEqual(pool.available_size(), 12)
        self.assertEqual(pool.num_pending_promotions(), 0)

    def test_no_host_tier_never_spills(self):
        # Default host_slots=0 keeps the pool GPU-only: ids stop at num_slots.
        pool = self._pool()
        self.assertFalse(pool.is_host_slot(8))
        ids = pool.alloc(8)
        self.assertEqual(int(ids.max()), 8)
        self.assertIsNone(pool.alloc(1))

    def test_release_promotion_is_noop_for_foreign_ids(self):
        # release_promotion is safe to call with an id the pool does not own;
        # it must not disturb genuinely pending promotions (the per-request
        # ownership flag leans on this).
        pool = self._pool(host_slots=4)
        gpu_slot = int(pool.alloc_device_slot()[0])
        pool.promote(pool.num_slots + 1, gpu_slot)
        pool.release_promotion(12345)
        self.assertEqual(pool.num_pending_promotions(), 1)
        pool.release_promotion(gpu_slot)
        self.assertEqual(pool.num_pending_promotions(), 0)


class TestStaleCowSourceOwnership(unittest.TestCase):
    """Round-6 B1: a stale TREE-OWNED CoW source must never release a
    promoted slot a DIFFERENT request staged into the same recycled slot id.
    Only the req whose flag says "I got this slot from promote()" may
    release it (components/mamba.py _stage_cow_source)."""

    def _component(self, pool):
        from types import MethodType
        from types import SimpleNamespace as NS

        from sglang.srt.mem_cache.unified_cache.components.mamba import (
            MambaComponent,
        )

        comp = MambaComponent.__new__(MambaComponent)
        storage = NS(checkpoint_pool=lambda _sub: pool)
        comp._state = MethodType(lambda self: (storage, None), comp)
        return comp

    def _req(self, src_index=None, promoted=False):
        from types import SimpleNamespace

        kv = SimpleNamespace(
            mamba_cow_src_index=(
                None if src_index is None else torch.tensor([src_index])
            ),
            mamba_cow_src_promoted=promoted,
        )
        return SimpleNamespace(kv=kv)

    def test_stale_tree_owned_source_does_not_free_foreign_promotion(self):
        pool = MambaCheckpointPool(device="cpu", **_pool_kwargs(host_slots=4))
        gpu_id = int(pool.alloc_device_slot()[0])
        pool.promote(pool.num_slots + 1, gpu_id)
        comp = self._component(pool)

        # Req A holds a stale tree-owned source colliding with B's freshly
        # promoted slot id (LIFO alloc reuses freed ids exactly).
        req_a = self._req(src_index=gpu_id, promoted=False)
        comp._stage_cow_source(req_a, None, False)
        self.assertEqual(
            pool.num_pending_promotions(),
            1,
            "stale tree-owned source released another request's promotion",
        )
        # Req B, the actual owner, releases it and only it.
        req_b = self._req(src_index=gpu_id, promoted=True)
        comp._stage_cow_source(req_b, None, False)
        self.assertEqual(pool.num_pending_promotions(), 0)
        self.assertFalse(req_b.kv.mamba_cow_src_promoted)

    def test_stage_sets_and_clears_ownership_flag(self):
        pool = MambaCheckpointPool(device="cpu", **_pool_kwargs(host_slots=4))
        comp = self._component(pool)
        req = self._req()
        comp._stage_cow_source(req, pool.alloc_device_slot(), True)
        self.assertTrue(req.kv.mamba_cow_src_promoted)
        comp._stage_cow_source(req, pool.alloc_device_slot(), False)
        self.assertFalse(req.kv.mamba_cow_src_promoted)
        req.kv.mamba_cow_src_promoted = True
        comp._stage_cow_source(req, None, False)
        self.assertFalse(req.kv.mamba_cow_src_promoted)


class TestCommitInt8TierRouting(unittest.TestCase):
    """_commit_int8_checkpoint decides the tier from the host-side free count
    and only reads the slot id when that count is 0/unknown. A wrong decision
    is silent corruption, so pin the three routings (components/mamba.py)."""

    def setUp(self):
        # Deterministic host tier on CUDA dev boxes too: a leaked
        # cudaHostRegister range poisons later host pools (same convention
        # as the sibling classes).
        patcher = mock.patch.object(
            MambaCheckpointPool,
            "_alloc_host",
            lambda self, shape, dtype: torch.empty(shape, dtype=dtype, device="cpu"),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _component(self, pool, store_spy, take=None):
        from types import MethodType
        from types import SimpleNamespace as NS

        from sglang.srt.mem_cache.unified_cache.components.mamba import (
            MambaComponent,
        )

        comp = MambaComponent.__new__(MambaComponent)
        comp._ram_ckpts_issued = 0
        comp.cache = SimpleNamespace(
            enable_mamba_extra_buffer=False,
            evict=lambda params: None,
            evict_host=lambda num, component: None,
        )
        take = take if take is not None else pool.alloc
        storage = NS(
            checkpoint_pool=lambda _sub: pool,
            take_checkpoint_slot=lambda _sub: take(1),
            store_checkpoint=lambda sub, active, slot, ckpt_id=None, assume_device=False: (
                store_spy.append({"ckpt_id": ckpt_id, "assume_device": assume_device})
            ),
        )
        comp._state = MethodType(lambda self: (storage, None), comp)
        return comp

    def _pool(self):
        return MambaCheckpointPool(device="cpu", **_pool_kwargs(host_slots=4))

    @staticmethod
    def _req():
        # The upstream-signature commit path only reads the request's active
        # slot (extra_buffer is off, so no replacement is allocated).
        return SimpleNamespace(
            kv=SimpleNamespace(mamba_pool_idx=torch.tensor([0])),
            last_node=None,
        )

    def test_free_device_row_routes_device_without_id_read(self):
        pool = self._pool()
        spy = []
        comp = self._component(pool, spy)
        ip = SimpleNamespace(mamba_value=None, mamba_host_value=None)
        with mock.patch.object(
            torch.Tensor, "item", side_effect=AssertionError("synced to host")
        ):
            comp._commit_int8_checkpoint(self._req(), ip, 1)
        self.assertIsNone(spy[0]["ckpt_id"])
        self.assertTrue(spy[0]["assume_device"])
        self.assertIsNotNone(ip.mamba_value)
        self.assertIsNone(ip.mamba_host_value)
        self.assertEqual(comp._ram_ckpts_issued, 0)

    def test_saturated_device_tier_spills_to_ram_with_id(self):
        pool = self._pool()
        pool.alloc(pool.num_slots)  # saturate the GPU tier
        spy = []
        comp = self._component(pool, spy)
        ip = SimpleNamespace(mamba_value=None, mamba_host_value=None)
        comp._commit_int8_checkpoint(self._req(), ip, 1)
        self.assertTrue(pool.is_host_slot(spy[0]["ckpt_id"]))
        self.assertFalse(spy[0]["assume_device"])
        self.assertIsNone(ip.mamba_value)
        self.assertIsNotNone(ip.mamba_host_value)
        self.assertEqual(comp._ram_ckpts_issued, 1)

    def test_evicted_device_id_after_full_sample_stays_on_device(self):
        # Sample says the device tier is full, but the allocator hands back a
        # device id (eviction raced the alloc): the read id must route to the
        # device binding, still with assume_device for the store.
        pool = self._pool()
        device_slot = pool.alloc_device_slot()
        pool.alloc(pool.num_slots - 1)
        spy = []
        comp = self._component(pool, spy, take=lambda _n: device_slot)
        comp._alloc_int8_ckpt_slot = lambda: device_slot
        ip = SimpleNamespace(mamba_value=None, mamba_host_value=None)
        comp._commit_int8_checkpoint(self._req(), ip, 1)
        self.assertEqual(spy[0]["ckpt_id"], int(device_slot[0]))
        self.assertTrue(spy[0]["assume_device"])
        self.assertIs(ip.mamba_value, device_slot)
        self.assertIsNone(ip.mamba_host_value)


if __name__ == "__main__":
    unittest.main()
