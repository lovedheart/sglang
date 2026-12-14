from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.utils.device import is_sm120_supported

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# W5A8 block-scaled MoE GEMM: MXFP5-style E2M2 weight codes 5-bit packed
# (8 codes per 5 bytes) with ue8m0 scales per 32x32 block, e4m3 activations
# with fp32 scales per 1x128 group, bf16 out. The cubin is the offline
# QMMA artifact (source + build note in
# ``sglang.kernels.jit.csrc.moe.sm12x_w5a8_moe.cuh``); it embeds the byte
# image and launches through the driver API, same mechanism as
# ``ops.gemm.sm120_fp6_e2m3``'s W6A8 arm.
#
# Measured (gemm_dev/w5/RESULTS.md P2a-P2d, RTX PRO 6000 / 5060 Ti):
#   rel-L2 1.63-1.68e-3 vs fp64 oracle on identical quantized operands
#     (bf16-output floor) across KS 1-6 and M 1-64, dense and grouped.
#   decode M1: gemm1 N1280 K2560 4.26 us, gemm2 N2560 K640 3.51 us.
#   grouped KS rule: KS=1 whenever tiles*N/32 >> SM count (CTA parallelism
#     comes from the expert x tile grid; split-K only pays in the dense
#     single-expert small-M case). T60/E16 grouped 1.655e-3.
#
# Contract: N % 32 == 0, K % 128 == 0 and 5K/8 % 16 == 0 (TMA-legal 16B-
# padded rows; K=640/1536/2560 all pass). Activation quantization to e4m3
# codes + per-128 fp32 scales is a separate step -- reuse
# ``ops.quantization.per_token_group_quant(group_size=128)``.

# Grid tiles for the dense split-K heuristic: one wave ~ SM count (measured
# decode tuning used 148 = PRO 6000 SMs; resolved per device at call time).
_KS_CANDS = (1, 2, 3, 4, 5, 6, 8, 10, 12)
_TILE_M = 16
_TILE_N = 32
_TILE_BYTES = _TILE_M * _TILE_N  # fp32 partials per (tile, ks) in WSP

_DUMMY: dict = {}  # device index -> 4-byte scratch for KS=1 launches


@cache_once
def _w5a8_module() -> Module | None:
    """JIT host wrapper around the embedded W5A8 cubin (None if unavailable)."""
    try:
        return load_jit(
            "sm12x_w5a8_moe",
            cuda_files=["moe/sm12x_w5a8_moe.cuh"],
            cuda_wrappers=[
                ("ready", "sm12x_w5a8_moe_ready"),
                ("dense", "Sm12xW5A8Gemm::run"),
                ("grouped", "Sm12xW5A8GemmGrouped::run"),
            ],
            extra_cuda_cflags=["-O3"],
        )
    except Exception:  # noqa: BLE001 - build failure: caller falls back
        return None


def is_sm12x_w5a8_available() -> bool:
    """Whether the W5A8 cubin driver-API path is usable on this device."""
    if not is_sm120_supported():
        return False
    mod = _w5a8_module()
    return mod is not None and bool(mod.ready())


def _module() -> Module:
    mod = _w5a8_module()
    if mod is None or not mod.ready():
        raise RuntimeError("sm12x_w5a8_moe cubin unavailable on this device")
    return mod


def _dummy(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Untouched WSP/CNT stand-ins: the KS==1 kernel path never reads them."""
    key = device.index
    ws = _DUMMY.get(key)
    if ws is None:
        ws = (
            torch.zeros(1, dtype=torch.float32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )
        _DUMMY[key] = ws
    return ws


def allocate_workspace(
    tiles_cap: int, n_tiles: int, ks: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split-K partials + arrival counters for tiles_cap*n_tiles tiles.

    CNT is self-resetting in-kernel, so zeroing at allocation is enough and
    the pair is CUDA-graph reusable across replays.
    """
    wsp = torch.zeros(
        tiles_cap * n_tiles * ks * _TILE_BYTES, dtype=torch.float32, device=device
    )
    cnt = torch.zeros(tiles_cap * n_tiles, dtype=torch.int32, device=device)
    return wsp, cnt


@cache_once
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def pick_dense_ks(tiles: int, k_blocks: int, device: torch.device) -> int:
    """Split-K depth that fills one wave: smallest KS with tiles*KS ~ SMs.

    Measured (P2a): KS 2-5 buys 10-17% at M1 long-K; M>=16 tiles already
    fill the GPU and split-K only adds WSP traffic.
    """
    sms = _sm_count(device.index or 0)
    if tiles >= sms:
        return 1
    cands = [d for d in _KS_CANDS if k_blocks % d == 0 and tiles * d <= 4096]
    for d in cands:
        if tiles * d >= sms:
            return d
    return cands[0] if cands else 1


@debug_kernel_api
def w5a8_gemm(
    A_u8: torch.Tensor,
    Bp: torch.Tensor,
    C: torch.Tensor,
    a_s: torch.Tensor,
    w_e8: torch.Tensor,
    WSP: torch.Tensor | None = None,
    CNT: torch.Tensor | None = None,
    KS: int | None = None,
) -> torch.Tensor:
    """C[M,N] bf16 = A[M,K] e4m3 @ dequant(Bp)[N,K]^T, single weight matrix.

    A_u8: uint8/float8_e4m3fn [M,K] codes; Bp: uint8 [N, 5K/8] rows
    (16B-padded); a_s: fp32 [M,K/128]; w_e8: uint8 [N/32,K/32] ue8m0.
    WSP/CNT/KS optional: omitted -> :func:`pick_dense_ks` picks KS and a
    zeroed workspace is allocated (pass a cached pair for CUDA-graph use).
    Returns C.
    """
    m, k = A_u8.shape
    n = w_e8.shape[0] * _TILE_N
    tiles = ((m + _TILE_M - 1) // _TILE_M) * (n // _TILE_N)
    if KS is None:
        KS = pick_dense_ks(tiles, k // 128, A_u8.device)
    if KS == 1:
        if WSP is None or CNT is None:
            WSP, CNT = _dummy(A_u8.device)
    elif WSP is None or CNT is None:
        WSP, CNT = allocate_workspace(tiles, 1, KS, A_u8.device)
    _module().dense(A_u8, Bp, C, a_s, w_e8, WSP, CNT, KS)
    return C


@debug_kernel_api
def w5a8_moe_grouped(
    A_u8: torch.Tensor,
    Bp: torch.Tensor,
    C: torch.Tensor,
    a_s: torch.Tensor,
    w_e8: torch.Tensor,
    MAP: torch.Tensor,
    N: int,
    K: int,
    WSP: torch.Tensor | None = None,
    CNT: torch.Tensor | None = None,
    KS: int = 1,
) -> torch.Tensor:
    """One launch over the expert-sorted row stream (MoE decode contract).

    A_u8/C/a_s rows are the expert-major, BM-16-padded sorted stream (see
    :func:`w5a8_group_prep`); Bp is the concatenated per-expert [E,N,5K/8]
    slab, w_e8 [E,N/32,K/32]. MAP int32/uint32 [tiles_cap] words,
    ``expert << 16 | row0`` (row0 16-aligned into the sorted buffers),
    0xFFFFFFFF = spare tile (graph bucket) -> CTA exits. Grid is
    (len(MAP), N/32, KS). KS=1 is the measured rule for grouped launches
    (P2d: KS4 cost +37% on T600/E64); KS>1 needs a tiles_cap*(N/32)-sized
    WSP/CNT (caller-owned for graph capture).
    """
    if KS == 1:
        if WSP is None or CNT is None:
            WSP, CNT = _dummy(A_u8.device)
    elif WSP is None or CNT is None:
        WSP, CNT = allocate_workspace(MAP.shape[0], N // _TILE_N, KS, A_u8.device)
    if Bp.ndim != 2:  # [E, N, 5K/8] slab -> flat [E*N, 5K/8] view
        Bp = Bp.reshape(-1, 5 * K // 8)
    _module().grouped(A_u8, Bp, C, a_s, w_e8, MAP, WSP, CNT, N, K, KS)
    return C


class W5A8GroupPlan(msgspec.Struct):
    """Routing -> expert-sorted launch plan (all buffers graph-capturable)."""

    sorted_rows_perm: torch.Tensor  # int32 [tiles_cap*BM]: sorted row -> token row
    slot_row: torch.Tensor  # int32 [n]: flat slot -> its row in the sorted stream
    valid_rows: torch.Tensor  # bool [tiles_cap*BM]: real vs bucket-padding row
    sorted_weights: torch.Tensor  # fp32 [tiles_cap*BM]: router weight, pad -> 0
    counts: torch.Tensor  # int64 [E]: assignments per expert
    tiles: torch.Tensor  # int64 [E]: ceil(counts/BM) tiles per expert
    map: torch.Tensor  # int32 [tiles_cap]: expert<<16|row0, -1 = spare CTA
    tiles_cap: int
    row_count: int  # tiles_cap * BM (sorted-stream rows)


def w5a8_group_prep(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    E: int,
    BM: int = _TILE_M,
    tiles_cap: int = 0,
) -> W5A8GroupPlan:
    """Build the sorted-stream routing buffers from (topk_ids, topk_weights).

    GPU torch ops only, no host sync: all buffers are sized from the fixed
    ``tiles_cap`` graph bucket and padding slots stay inert (MAP word
    0xFFFFFFFF -> CTA exits, sorted weights 0). The caller must pass a
    ``tiles_cap`` that bounds ceil(counts/BM).sum() for every routed batch
    the capture replays on; slots past the real tile count become spares.
    Act quantization to e4m3 codes + per-128 fp32 scales happens before this
    (the fused runner does it in ``moe_runner.sm12x_mxfp5``); the returned
    perm/valid mask then scatter those rows and the router weights into the
    sorted stream.
    """
    device = topk_ids.device
    ids = topk_ids.reshape(-1)
    topk = topk_ids.shape[-1]
    n = topk_ids.numel()
    if tiles_cap <= 0:
        # sum_e ceil(c_e/BM) <= ceil(n/BM) + min(E, n) bounds every routed
        # batch; max(1, .) keeps an empty batch off the driver's zero-grid
        # launch error (an all-spare map is a legal no-op, a 0-length one is not).
        tiles_cap = max((n + BM - 1) // BM + min(E, n), 1)
    tpad = tiles_cap * BM

    # bincount() round-trips through the host, which breaks graph capture;
    # scatter_add of ones is device-only and integer sums are order-independent.
    counts = torch.zeros(E, dtype=torch.int64, device=device)
    counts.scatter_add_(
        0, ids.to(torch.int64), torch.ones(n, dtype=torch.int64, device=device)
    )
    tiles = (counts + BM - 1) // BM
    tiles_end = torch.cumsum(tiles, 0)
    tiles_base = tiles_end - tiles  # expert's first tile index
    row0_base = tiles_base * BM  # expert's first sorted row (16-aligned)
    counts_base = torch.cumsum(counts, 0) - counts  # expert's dense row base

    order = torch.argsort(ids, stable=True)  # expert-major, stable per expert
    e_of_slot = (
        torch.arange(n, device=device, dtype=torch.int64) - counts_base[ids[order]]
    )  # rank inside the expert
    dest = row0_base[ids[order]] + e_of_slot  # padded sorted row per assignment

    perm = torch.zeros(tpad, dtype=torch.int32, device=device)
    perm[dest] = (order // topk).to(torch.int32)
    valid = torch.zeros(tpad, dtype=torch.bool, device=device)
    valid[dest] = True
    weights = torch.zeros(tpad, dtype=torch.float32, device=device)
    weights[dest] = topk_weights.reshape(-1)[order]
    # order[i] is the slot sitting at sorted row dest[i], so this scatter
    # inverts the permutation; dest is unique, so no two writes collide.
    slot_row = torch.zeros(n, dtype=torch.int32, device=device)
    slot_row[order] = dest.to(torch.int32)

    # Per tile slot: expert via searchsorted on the cumsum, row0 = expert base
    # + intra-expert tile * BM; slots past the real tile count are sentinels.
    slot = torch.arange(tiles_cap, device=device, dtype=torch.int64)
    e_of_tile = torch.clamp(torch.searchsorted(tiles_end, slot, right=True), max=E - 1)
    real = (
        slot < tiles_end[E - 1] if E > 0 else torch.zeros_like(slot, dtype=torch.bool)
    )
    tile_in_expert = slot - tiles_base[e_of_tile]
    word = (e_of_tile << 16) | (row0_base[e_of_tile] + tile_in_expert * BM)
    plan_map = torch.where(real, word, torch.full_like(word, -1)).to(torch.int32)

    return W5A8GroupPlan(
        sorted_rows_perm=perm,
        slot_row=slot_row,
        valid_rows=valid,
        sorted_weights=weights,
        counts=counts,
        tiles=tiles,
        map=plan_map,
        tiles_cap=tiles_cap,
        row_count=tpad,
    )
