from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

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


# E2M2 (exponent bias 1): the 16 positive values a payload code names, in code
# order. The producer's scale keeps amax/scale in (3, 6], so the top code (7) is
# unreachable -- real checkpoints store zero of them.
_W5_E2M2 = (
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
    5.0,
    6.0,
    7.0,
)
_W5_SCALE_MAX = 6.0
_W5_MIDPOINTS = tuple((a + b) / 2 for a, b in zip(_W5_E2M2, _W5_E2M2[1:]))


def quantize_w5a8(
    weight: torch.Tensor, block: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize one ``[N, K]`` weight the way the W5A8 checkpoints are built.

    Returns ``(packed, scale_e8)``: ``packed`` is uint8 ``[N, 5K/8]`` holding the
    row-packed 5-bit codes (sign in bit 4, E2M2 magnitude in bits 3:0, eight
    codes per five bytes, LSB first); ``scale_e8`` is uint8
    ``[N/block, K/block]`` holding the power-of-two exponent plus 127 per
    ``block x block`` tile. Whether ``5K/8`` is a legal row stride for the
    kernels is the loader's question, not this function's.

    Bit-identical to the ``build_w5_ckpt.py`` producer:
    ``scale = 2 ** ceil(log2(amax / 6))`` per tile, round-to-nearest with ties
    **toward zero** (at an exact midpoint the smaller magnitude wins, which is
    what ``torch.bucketize(..., right=False)`` does -- ties are 1.9% of a real
    expert's elements and ``right=True`` would change 3.4% of the packed
    bytes), and -0 folded into +0 (the producer emits no code 16).

    Nothing here needs ``float64``, and that is what lets the loader quantize on
    the GPU. The exponent is derived below by comparison instead of by ``log2``,
    so no step rounds; every other step is exact in ``float32`` -- the tie tests
    are exact rational comparisons against the E2M2 midpoints (all dyadic), and
    dividing a weight by the power-of-two scale only shifts the exponent. A
    ``float64`` weight still runs in ``float64`` so the offline producer keeps the
    arithmetic it was written in, and ``test_quantize_w5a8_payload_is_pinned_by_a_digest``
    plus the cross-backend test pin that the two give the same bytes.

    One input class does separate the two paths, and it is not a source dtype: an
    amax one ulp above ``6 * 2 ** k`` (``6144.000000000002`` in ``float64``,
    ``6144.00048828125`` in ``float32``). There ``ceil(log2(amax / 6))`` rounds the
    quotient back onto the power of two and returns ``k``, while the true ceiling,
    which the comparison returns, is ``k + 1``. ``bfloat16``, ``float16`` and
    ``float32`` mantissas are either exactly ``0.75`` (the tie, where both paths
    agree) or at least ``2 ** -23`` off the boundary, so no checkpoint that
    ``build_w5_ckpt.py`` could read reaches it.

    Raises ``ValueError`` if ``N`` or ``K`` is not a multiple of ``block``: a
    partial tile has no scale the kernel could read.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got shape {tuple(weight.shape)}")
    n, k = weight.shape
    if n % block or k % block:
        raise ValueError(
            f"W5A8 tiles are {block}x{block}: a {n}x{k} weight has partial tiles"
        )
    # float32 represents every value of the dtypes a source can hold (bfloat16,
    # float16, float32) without rounding, and is what the sm120 tensor cores are
    # fast at; a float64 caller keeps float64.
    bulk = torch.float64 if weight.dtype == torch.float64 else torch.float32
    w = weight.to(bulk)
    mids = torch.tensor(_W5_MIDPOINTS, dtype=bulk, device=weight.device)
    nb, kb = n // block, k // block
    tiles = (
        w.reshape(nb, block, kb, block)
        .permute(0, 2, 1, 3)
        .reshape(nb, kb, block * block)
    )
    # The producer divides by 6, not by the grid max 7: amax/scale lands in
    # (3, 6]. An all-zero tile would take log2(0); the kernel rejects a zero
    # scale byte, so the exponent floor is the tie-breaker there.
    amax = tiles.abs().amax(-1).clamp(min=torch.finfo(torch.float32).tiny)
    # ceil(log2(amax / 6)) without a transcendental, so nothing rounds. Write
    # amax = mant * 2 ** e2 with mant in [0.5, 1) (torch.frexp). Then
    # ceil(log2(amax / 6)) == e2 - 3 exactly when amax <= 6 * 2 ** (e2 - 3)
    # == (6 / 8) * 2 ** e2, i.e. when mant <= 6 / 8, and e2 - 2 otherwise. Both
    # sides of that comparison are exact in float32 -- mant comes straight out of
    # the weight -- and the mant == 0.75 tie is amax == 3 * 2 ** (e2 - 2), whose
    # quotient by 6 is the exact power of two 2 ** (e2 - 3), so it takes the
    # lower branch, which is what a ceiling of an exact integer returns.
    # An inf tile needs no special case: frexp(inf) returns an inf exponent,
    # which the clamp below turns into 127, the same value ceil(log2(inf/6))
    # would have clamped to.
    mant, e2 = torch.frexp(amax)
    exp = torch.where(mant <= _W5_SCALE_MAX / 8, e2 - 3.0, e2 - 2.0)
    # The comparison cannot name the exponent of a non-finite tile, because frexp
    # leaves e2 unspecified there (torch returns (inf, 0) / (nan, 0) on both
    # backends) and its mant comparison is false for inf, so both would fall to
    # e2 - 2 = -2. ceil(log2(inf / 6)) clamped to 127, so say so; a NaN tile keeps
    # a NaN exponent, which casts to scale byte 0 and is rejected, rather than
    # silently rescaling a corrupt tile by 2 ** -2.
    exp = torch.where(amax.isinf(), torch.full_like(exp, 127.0), exp)
    exp = torch.where(amax.isnan(), torch.full_like(exp, float("nan")), exp).clamp(
        min=-126.0, max=127.0
    )
    scale = torch.pow(2.0, exp)
    scaled = (tiles / scale[:, :, None]).clamp(-_W5_E2M2[-1], _W5_E2M2[-1])
    idx = torch.bucketize(scaled.abs().contiguous(), mids, right=False)
    code = (idx + 16 * (scaled < 0)).to(torch.uint8)
    code = torch.where(idx == 0, torch.zeros_like(idx), code).to(torch.uint8)
    code = code.reshape(nb, kb, block, block).permute(0, 2, 1, 3).reshape(n, k)

    # Eight codes per five bytes, LSB first: code i of the group sits at bit 5i
    # of a 40-bit little-endian word.
    dev = weight.device
    shifts = torch.arange(0, 40, 5, dtype=torch.int64, device=dev)
    words = (code.to(torch.int64).view(n, k // 8, 8) << shifts).sum(-1)
    bytes_out = (
        words[:, :, None]
        >> (8 * torch.arange(5, dtype=torch.int64, device=dev))[None, None, :]
    ) & 0xFF
    return (
        bytes_out.to(torch.uint8).reshape(n, 5 * k // 8),
        (exp + 127).to(torch.uint8),
    )


def _require_flat(**tensors: torch.Tensor) -> None:
    """Fail fast, in Python, on a strided tensor the cubin is about to index.

    This is NOT the layer that catches the mistake: `TensorMatcher::m_verify_impl`
    (jit/include/sgl_kernel/tensor.h, `RuntimeCheck(view.is_contiguous(), ...)`)
    already rejects a non-contiguous argument whenever the binding declares no
    `.with_strides()`, which is the case for every tensor here. Measured: calling
    `_module().dense` / `.grouped` directly with strided operands raises
    `InternalError: ... Tensor is not contiguous as expected`.

    What this check adds, none of it numerical:
      * it fires before the split-K pick, the workspace allocation and the
        `Bp` reshape, and names the offending argument in a ValueError the
        caller can read, instead of a C++ InternalError from inside the matcher;
      * on the grouped path, `Bp` arrives as [E, N, 5K/8] and is reshaped to
        [E*N, 5K/8] BEFORE the binding ever sees it. `reshape` returns a view
        when the layout allows one and copies when it does not; in the copy case
        the binding is handed a clean contiguous tensor and can no longer
        object -- measured: slicing the expert axis reshapes to a contiguous
        [E*N, 5K/8] on fresh storage, while a last-dim slice stays a strided
        view the binding still rejects. Only the copy case escapes it, and
        checking before the reshape covers both.
    It raises rather than calling .contiguous() so a caller mistake stays a
    traceback instead of turning into a memory blow-up.
    """
    for name, t in tensors.items():
        if not t.is_contiguous():
            raise ValueError(
                f"{name} must be contiguous: the cubin indexes it flat, so a "
                f"strided view of {tuple(t.shape)} would read the wrong elements "
                "(the binding rejects non-contiguous tensors too, but later and "
                "without naming the argument)"
            )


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
    Contiguity: the five tensors the cubin indexes are checked here
    (:func:`_require_flat`); WSP/CNT are checked by the binding when KS>1.
    Returns C.
    """
    _require_flat(A_u8=A_u8, Bp=Bp, C=C, a_s=a_s, w_e8=w_e8)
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
    WSP/CNT (caller-owned for graph capture). Contiguity: the six tensors the
    cubin indexes are checked here (:func:`_require_flat`); WSP/CNT are checked
    by the binding when KS>1.
    """
    _require_flat(A_u8=A_u8, Bp=Bp, C=C, a_s=a_s, w_e8=w_e8, MAP=MAP)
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


# ===== fused routing -> plan build (one launch) =====
#
# The torch pipeline below spends ~20 tiny kernels over <= 6400 elements: on
# RTX PRO 6000 that is 62.7 us of a 128 us MoE layer at T=1, i.e. more than both
# GEMMs together (27.5 us), and it barely grows with batch (97.5 us at T=256)
# because it is launch-latency bound. One CTA can own the whole build -- the
# expert histogram, the tile prefix sums, the per-tile expert lookup and the
# slot placement all fit in registers for E <= 1024 -- so the launch count drops
# to 1. Same shape as sm12x_mxfp6_moe._moe_align_kernel, whose comment records
# the identical finding for the W6A8 arm.
#
# One CTA is also what bounds it: the fused build costs ~5 ns per slot on top of
# a ~10.5 us launch floor, while the torch pipeline pays ~60 us of launch
# overhead and stays roughly flat at 60-117 us across the whole range (measured
# on the RTX 5060 Ti, Flash-Next shape E=512/top-10/BM=16, graph-timed):
#   slots        10     2560    10240    20480    40960   163840
#   fused us     10.8     21.7     59.9    112.8    217.0    850.1
#   torch us     60.1     88.4    109.0    111.4    107.3    138.7
# So the win is ~85% at decode, ~45% at 10k slots, and gone near 20k; the clamp
# below keeps the fused path on the winning side of that crossover.


@triton.jit
def _w5a8_prep_kernel(
    IDS,  # [n] int32 expert id per slot
    WT,  # [n] fp32 router weight per slot
    HIST,  # [EB] int32 expert histogram, zeroed by the caller
    FILL,  # [EB] int32 per-expert fill counters, zeroed by the caller
    SCR,  # [2*EB] int32 scratch: first tile | inclusive tile end
    MAP,  # [tiles_cap] int32 out, pre-filled -1 (spare tiles keep it)
    SLOT_ROW,  # [n] int32 out: flat slot -> its row in the sorted stream
    PERM,  # [rows] int32 out: sorted row -> token row (padding keeps 0)
    VALID,  # [rows] int8 out: real (1) vs padding (0) row
    SW,  # [rows] fp32 out: router weight in sorted order (padding keeps 0)
    COUNTS,  # [E] int64 out
    TILES,  # [E] int64 out
    n,
    E,
    tiles_cap,
    rows,
    topk,
    BM: tl.constexpr,
    EB: tl.constexpr,
    LOG_E: tl.constexpr,
    CHUNK: tl.constexpr,
):
    offs = tl.arange(0, CHUNK)
    eb = tl.arange(0, EB)
    for i0 in range(0, n, CHUNK):
        m = i0 + offs < n
        tl.atomic_add(HIST + tl.load(IDS + i0 + offs, mask=m, other=0), 1, mask=m)
    tl.debug_barrier()
    cnt = tl.load(HIST + eb, mask=eb < E, other=0)
    tl.store(COUNTS + eb, cnt.to(tl.int64), mask=eb < E)
    tiles = tl.where(eb < E, (cnt + BM - 1) // BM, 0)
    tl.store(TILES + eb, tiles.to(tl.int64), mask=eb < E)
    tend = tl.cumsum(tiles)  # inclusive over lanes 0..EB-1; lanes >= E are 0
    tl.store(SCR + eb, tend - tiles, mask=eb < E)  # expert's first tile
    tl.store(SCR + E + eb, tend, mask=eb < E)
    real_tiles = tl.max(tend)
    tl.debug_barrier()
    # map[b] = expert << 16 | b * BM, expert = first e with tile_end[e] > b.
    for b0 in range(0, tiles_cap, CHUNK):
        bs = b0 + offs
        lo = tl.zeros((CHUNK,), dtype=tl.int32)
        hi = tl.full((CHUNK,), E, dtype=tl.int32)
        for _ in tl.static_range(LOG_E):
            # clamp: lo == hi == E (b past the last real tile) would read
            # SCR[E+E], one element past the scratch; such tiles keep -1.
            mid = tl.minimum((lo + hi) // 2, E - 1)
            right = tl.load(SCR + E + mid) <= bs
            lo = tl.where(right, mid + 1, lo)
            hi = tl.where(right, hi, mid)
        e = tl.minimum(lo, E - 1)
        tl.store(
            MAP + bs,
            (e << 16) | (bs * BM),
            mask=(bs < tiles_cap) & (bs < real_tiles),
        )
    for i0 in range(0, n, CHUNK):
        m = i0 + offs < n
        idx = tl.load(IDS + i0 + offs, mask=m, other=0)
        # The fill counter hands out intra-expert ranks in whatever order the
        # atomics arrive, which is not slot order. That is invisible downstream:
        # every sorted row is computed from its own slot's A row, so permuting
        # slots inside an expert leaves each GEMM output row bit-identical.
        r = tl.atomic_add(FILL + idx, 1, mask=m)
        row = tl.load(SCR + idx, mask=m, other=0) * BM + r
        # Unlike the TMA path, where a row past the bucket only disables a load,
        # these are stores: a caller whose tiles_cap under-bounds the batch would
        # write out of bounds. Drop such slots instead (their tokens are lost,
        # which is a wrong answer, not memory corruption).
        ok = m & (row < rows)
        tl.store(SLOT_ROW + i0 + offs, row, mask=m)
        tl.store(PERM + row, (i0 + offs) // topk, mask=ok)
        tl.store(VALID + row, tl.full((CHUNK,), 1, tl.int8), mask=ok)
        tl.store(SW + row, tl.load(WT + i0 + offs, mask=m, other=0.0), mask=ok)


# Above this slot count the single CTA's serial histogram + placement sweep costs
# more than the torch pipeline's ~20 launches; see the crossover table above.
_FUSED_PREP_MAX_SLOTS = 16384


def _w5a8_group_prep_fused(
    ids: torch.Tensor,
    weights: torch.Tensor,
    E: int,
    BM: int,
    tiles_cap: int,
    n: int,
    topk: int,
) -> W5A8GroupPlan:
    """Single-launch build of the plan; see :func:`w5a8_group_prep`."""
    device = ids.device
    rows = tiles_cap * BM
    eb = triton.next_power_of_2(max(E, 2))
    # one zeroed scratch for both counters (a single memset launch); the
    # sentinel and padding fills ride torch.full / torch.zeros
    z = torch.zeros(2 * eb, dtype=torch.int32, device=device)
    scr = torch.empty(2 * eb, dtype=torch.int32, device=device)
    map_ = torch.full((tiles_cap,), -1, dtype=torch.int32, device=device)
    slot_row = torch.empty(n, dtype=torch.int32, device=device)
    perm = torch.zeros(rows, dtype=torch.int32, device=device)
    valid = torch.zeros(rows, dtype=torch.int8, device=device)
    sw = torch.zeros(rows, dtype=torch.float32, device=device)
    counts = torch.empty(E, dtype=torch.int64, device=device)
    tiles = torch.empty(E, dtype=torch.int64, device=device)
    _w5a8_prep_kernel[(1,)](
        ids,
        weights,
        z,
        z[eb:],
        scr,
        map_,
        slot_row,
        perm,
        valid,
        sw,
        counts,
        tiles,
        n,
        E,
        tiles_cap,
        rows,
        topk,
        BM=BM,
        EB=eb,
        LOG_E=eb.bit_length(),
        CHUNK=2048,
        num_warps=8,
    )
    return W5A8GroupPlan(
        sorted_rows_perm=perm,
        slot_row=slot_row,
        valid_rows=valid.view(torch.bool),
        sorted_weights=sw,
        counts=counts,
        tiles=tiles,
        map=map_,
        tiles_cap=tiles_cap,
        row_count=rows,
    )


def w5a8_group_prep(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    E: int,
    BM: int = _TILE_M,
    tiles_cap: int = 0,
    fused: bool | None = None,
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

    ``fused`` picks the builder: ``None`` (default) takes the single-launch
    Triton kernel up to ``_FUSED_PREP_MAX_SLOTS`` slots and the torch pipeline
    above it, where the single CTA's serial sweep stops beating ~20 launches.
    The fused kernel assigns intra-expert ranks in atomic-arrival order rather
    than slot order, so ``sorted_rows_perm`` / ``slot_row`` may differ between
    two runs of the same batch; the tensors that feed the GEMMs stay consistent
    with each other, and each sorted row is computed from its own slot's data,
    so the layer output is unaffected bit for bit.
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

    if fused is None:
        fused = n <= _FUSED_PREP_MAX_SLOTS
    if fused:
        # The Triton kernel reads int32 ids and fp32 weights, which is what the
        # router produces; anything else is cast rather than special-cased.
        return _w5a8_group_prep_fused(
            ids if ids.dtype == torch.int32 else ids.to(torch.int32),
            topk_weights
            if topk_weights.dtype == torch.float32
            else topk_weights.float(),
            E,
            BM,
            tiles_cap,
            n,
            topk,
        )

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


# ---------------------------------------------------------------------------
# Activation quantization, fused with the surrounding per-row bookkeeping.
#
# Both kernels below reproduce the plain-torch quantizer bit for bit: e4m3 with
# an fp32 scale per 1x128 group, ``s = (amax / 448)`` clamped to 1e-12 (the
# clamp is on the SCALE, not on amax -- clamping amax first gives a different
# scale, 1e-12/448, for a near-zero group). Max is order-independent; DIVISION
# IS NOT, and matching it is per-form: correctly rounded (div_rn) for a tensor
# divisor, torch's reciprocal multiply for a scalar or constant one (see the
# per-kernel notes -- each kernel spells out which form it uses and why). A wrong
# form moves 26-55% of the fp32 quotients by 1 ulp, which flips an e4m3 code only
# about once per million (measured: 4 of 8.4e6) -- but a scale is shared by every
# output row of its group, so a scale that is 1 ulp off still changes all of
# them. Hence the parity tests compare codes AND scales bit for bit, not to a
# tolerance. Fusing is purely about launch count: the decode layer spends more
# on its ~10 tiny torch ops than on both GEMMs.
# ---------------------------------------------------------------------------

# tl.constexpr so the @triton.jit kernels below can read them.
_E4M3_MAX = tl.constexpr(448.0)
_MIN_ACT_SCALE = tl.constexpr(1e-12)


@triton.jit
def _act_quant_scatter_kernel(
    HID,  # [t, h] bf16 activations, one row per token
    SLOT_ROW,  # [n] int32: flat slot -> its row in the sorted stream
    QROWS,  # rows in Q / S: the capacity the plan builder was given
    Q,  # [rows, h] uint8 out: e4m3 codes at the sorted row
    S,  # [rows, h // 128] fp32 out: scale of that row's group
    h: tl.constexpr,
    topk: tl.constexpr,
    n,
    BS: tl.constexpr,
):
    sb = tl.program_id(0) * BS
    gb = tl.program_id(1)
    slots = sb + tl.arange(0, BS)
    m = slots < n
    row = tl.load(SLOT_ROW + slots, mask=m, other=0)
    # Bounds are two-sided because slot_row is a caller-visible map: a row past
    # the capacity (a tiles_cap that under-bounds the batch -- the builder drops
    # those slots from PERM/VALID/SW but leaves their slot_row as written) would
    # store past the allocation, and a negative one would store before it, where
    # torch's a_buf[slot_row] used to raise IndexError. Skipping is right for
    # THESE buffers (an unaddressable row has no store target); it is not a safe
    # answer for the layer, which loses those slots' contributions -- see
    # _w5a8_prep_kernel, which calls dropped tokens "a wrong answer".
    m = m & (row >= 0) & (row < QROWS)
    tok = slots // topk  # flat slot (token, k) -> token row
    cols = gb * 128 + tl.arange(0, 128)
    x = tl.load(
        HID + tok[:, None].to(tl.int64) * h + cols[None, :],
        mask=m[:, None],
        other=0.0,
    ).to(tl.float32)
    # Plain "/" here, and div_rn below, are not interchangeable: the invariant is
    # that torch multiplies by a reciprocal when dividing a tensor by a *scalar*
    # (a / 448.0 is bit-identical to a * (1/448), and differs from the
    # correctly-rounded quotient on ~53% of values) but rounds to nearest when
    # dividing by a *tensor*. Triton's "/" by a constexpr matches torch's scalar
    # form (0 differ over 4.2e6 values); tl.math.div_rn instead emits the
    # correctly-rounded div.rn.f32 and so disagrees with torch on 53% of groups.
    # Note 1/448 is itself inexact in fp32 (448 = 2^6 * 7 needs a dyadic
    # denominator; rel err 4.5e-8) -- matching torch means copying its
    # approximation, not computing the exact one. Verified Triton 3.9 / sm_120.
    amax = tl.max(tl.abs(x), 1)
    s = tl.maximum(amax / _E4M3_MAX, _MIN_ACT_SCALE)
    # The buffer is uint8, so the e4m3 code needs the fp8 cast first and a
    # bitcast after; casting fp32 straight to uint8 would truncate the value.
    # div_rn for the tensor divisor: Triton's "/" on two fp32 tensors is
    # div.full (~1 ulp), which lands on the wrong side of an e4m3 rounding
    # boundary for a few codes per million.
    q = tl.math.div_rn(x, s[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    tl.store(Q + row[:, None].to(tl.int64) * h + cols[None, :], q, mask=m[:, None])
    tl.store(S + row.to(tl.int64) * (h // 128) + gb, s, mask=m)


@debug_kernel_api
def act_quant_scatter(
    hidden_states: torch.Tensor,
    slot_row: torch.Tensor,
    rows: int,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each token row to e4m3 and write it straight into the sorted
    stream, replacing the amax/448 quantizer plus the two ``[slot_row]`` gathers.

    ``slot_row`` is the plan's flat-slot -> sorted-row map (one entry per
    (token, k) slot, in slot order), ``rows`` the plan's padded row count.
    Rows no slot claims stay zero -- they must be, because a row inside a
    *claimed* tile still feeds the GEMM and feeds the activation requant.
    """
    h = hidden_states.shape[1]
    if h % 128:
        raise ValueError(f"activation quant groups by 128, got hidden size {h}")
    if slot_row.ndim != 1:
        raise ValueError(f"slot_row must be a 1-D map, got {tuple(slot_row.shape)}")
    n = slot_row.numel()  # the kernel walks it flat, so shape[0] alone would lie
    if n != hidden_states.shape[0] * topk:
        raise ValueError(
            f"slot_row has {n} entries, expected {hidden_states.shape[0] * topk}"
        )
    hidden_states = hidden_states.contiguous()  # the kernel indexes it row-major
    slot_row = slot_row.contiguous()
    slot_row = slot_row if slot_row.dtype == torch.int32 else slot_row.to(torch.int32)
    q = torch.zeros(rows, h, dtype=torch.uint8, device=hidden_states.device)
    s = torch.zeros(rows, h // 128, dtype=torch.float32, device=hidden_states.device)
    bs = min(triton.next_power_of_2(max(n, 1)), 32)
    _act_quant_scatter_kernel[(triton.cdiv(n, bs), h // 128)](
        hidden_states, slot_row, rows, q, s, h=h, topk=topk, n=n, BS=bs
    )
    return q, s


@triton.jit
def _silu_mul_quant_kernel(
    C1,  # [rows, 2*i] bf16 gemm1 out: gate | up
    W,  # [rows] fp32 router weight riding on this row (0 on padding rows)
    VALID,  # [rows] int1: real vs bucket-padding row (dummy if HAS_VALID is off)
    Q,  # [rows, i] uint8 out: e4m3 codes of the activated intermediate
    S,  # [rows, i // 128] fp32 out: scale, already multiplied by W
    n_rows,
    i: tl.constexpr,
    BR: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    rb = tl.program_id(0) * BR
    gb = tl.program_id(1)
    rows = rb + tl.arange(0, BR)
    m = rows < n_rows
    cols = gb * 128 + tl.arange(0, 128)
    base = rows[:, None].to(tl.int64) * (2 * i)
    gate = tl.load(C1 + base + cols[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    up = tl.load(C1 + base + i + cols[None, :], mask=m[:, None], other=0.0).to(
        tl.float32
    )
    # Bit-identical to F.silu(c1[:, :i].float()) * c1[:, i:].float(), which
    # pins three things: libdevice.exp (tl.exp lowers to ex2.approx and drifts
    # with |x| -- 5 ulp at |x|<=5, 14 at 17, 64 at 88, vs 0 for libdevice),
    # div_rn for the silu quotient (torch's silu is the
    # correctly-rounded x / (1 + exp(-x)); x * (1 / d) is not), and plain "/"
    # for the constant 448 divisor, where tl.math.div_rn instead correctly rounds
    # and so diverges from torch's reciprocal multiply on 53% of groups.
    y = tl.math.div_rn(gate, 1.0 + libdevice.exp(-gate)) * up
    if HAS_VALID:
        # c1 is uninitialized and gemm1 leaves a row unwritten whenever its tile
        # is a spare one, so an unused row can hold any bf16 pattern. Activating
        # it is not harmless. Measured: a NaN y makes tl.max(tl.abs(y)) NaN,
        # tl.maximum(NaN, floor) then lands the group scale on the floor, and
        # every code byte of the row becomes 0x7F -- e4m3's NaN encoding; a NaN
        # mixed into otherwise finite lanes is the one case tl.max ignores. A
        # +inf y instead gives an inf scale, which is inf * W == inf * 0 == NaN
        # once the router weight rides it. Zeroing y is what a zeroed c1 produced
        # (y = 0 -> scale = the 1e-12 floor -> stored scale 0 and codes 0), so
        # the intermediates stay a function of real data instead of stale bytes.
        v = tl.load(VALID + rows, mask=m, other=0)
        y = tl.where(v[:, None] != 0, y, 0.0)
    s = tl.maximum(tl.max(tl.abs(y), 1) / _E4M3_MAX, _MIN_ACT_SCALE)
    w = tl.load(W + rows, mask=m, other=0.0)
    q = tl.math.div_rn(y, s[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    tl.store(Q + rows[:, None].to(tl.int64) * i + cols[None, :], q, mask=m[:, None])
    tl.store(S + rows.to(tl.int64) * (i // 128) + gb, s * w, mask=m)


@debug_kernel_api
def silu_mul_quant(
    c1: torch.Tensor,
    weights: torch.Tensor,
    i: int,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SwiGLU + e4m3 quant + router weight, one launch over the sorted stream.

    ``c1`` is gemm1's output, gate and up halves side by side (``i`` columns
    each); ``weights`` is the plan's per-sorted-row router weight. The weight
    rides the activation scale (the GEMM is linear in it), so the combine stays
    a plain sum. A padding row's weight is 0, which zeroes its contribution --
    but only while its scale really is 0, which is what ``valid`` guarantees: an
    inf row would store inf * 0 == NaN instead.

    ``valid`` (the plan's ``valid_rows``) lets ``c1`` be uninitialized: rows the
    plan does not use are forced to y = 0 instead of activating whatever bytes
    are there, which is bit-identical to the zeroed-buffer version and keeps a
    NaN pattern from reaching gemm2's codes.
    """
    rows, n13 = c1.shape
    if i % 128 or n13 != 2 * i:
        raise ValueError(
            f"expected [rows, 2*{i}] with {i} % 128 == 0, got {tuple(c1.shape)}"
        )
    if weights.ndim != 1 or weights.numel() != rows:
        raise ValueError(
            f"weights must be a 1-D [{rows}] per-sorted-row map, got "
            f"{tuple(weights.shape)}: a longer map silently mis-scales rows"
        )
    if valid is not None and (valid.ndim != 1 or valid.numel() != rows):
        raise ValueError(
            f"valid must be a 1-D [{rows}] row mask, got {tuple(valid.shape)}"
        )
    # Flat addressing, so the layouts must be the dense ones the kernel assumes;
    # the scale multiply happens in fp32, so a non-fp32 map would change it.
    c1 = c1.contiguous()
    weights = weights.float().contiguous()
    # The kernel indexes VALID by row, so a strided view would be read as its
    # storage prefix: measured, an all-True [rows] view with stride 2 zeroed
    # every odd row instead of none.
    if valid is not None:
        valid = valid.contiguous()
    q = torch.empty(rows, i, dtype=torch.uint8, device=c1.device)
    s = torch.empty(rows, i // 128, dtype=torch.float32, device=c1.device)
    br = 8
    _silu_mul_quant_kernel[(triton.cdiv(rows, br), i // 128)](
        c1,
        weights,
        weights if valid is None else valid,
        q,
        s,
        rows,
        i=i,
        BR=br,
        HAS_VALID=valid is not None,
    )
    return q, s


@triton.jit
def _combine_kernel(
    C2,  # [rows, h] bf16 gemm2 out: one row per sorted-stream row
    SLOT_ROW,  # [t*topk] int32: flat slot -> its row in the sorted stream
    OUT,  # [t, h] bf16
    rows,
    h,
    topk,
    BS: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1)
    cols = cb * BS + tl.arange(0, BS)
    cm = cols < h
    # One thread per output element, walking k in order with fp32 accumulation,
    # and atomic-free: the reduction is therefore a fixed function of the slot
    # rows, so a repeated batch repeats bit for bit. Note that this order is the
    # kernel's own, not torch's -- measured, torch's fp32 sum over the middle
    # axis of [t, topk, h] is neither this nor any single fixed order, so it can
    # differ from this by ~1 ulp where a top-k sum cancels.
    acc = tl.zeros([BS], dtype=tl.float32)
    base = tok * topk
    for k in range(topk):
        row = tl.load(SLOT_ROW + base + k).to(tl.int64)
        # Two-sided bound, same reason as the act kernel: slot_row is a
        # caller-visible map, and torch's gather would read a negative one from
        # the end of the buffer. An out-of-range row contributes 0.0.
        v = tl.load(C2 + row * h + cols, mask=cm & (row >= 0) & (row < rows), other=0.0)
        acc += v.to(tl.float32)
    tl.store(OUT + tok * h + cols, acc.to(tl.bfloat16), mask=cm)


@debug_kernel_api
def w5a8_combine(c2: torch.Tensor, slot_row: torch.Tensor, topk: int) -> torch.Tensor:
    """Sum each token's top-k gemm2 rows in slot order into a [t, h] bf16 out.

    Replaces ``c2[slot_row].view(t, topk, h).sum(1, dtype=torch.float32)
    .to(torch.bfloat16)``, which materialises the whole gather first -- [t*topk,
    h] bf16, 52 MB at T=1024 with top-10 and h=2560 -- and reads it back exactly
    once. The accumulation order and width are what a fixed-order reference
    produces, so the result repeats bit for bit; against torch it is equal on
    same-scale operands and within ~1 ulp on a few cancelling ones.
    """
    if c2.ndim != 2 or c2.dtype != torch.bfloat16:
        raise ValueError(
            f"expected a 2-D bf16 gemm2 out, got {tuple(c2.shape)} {c2.dtype}"
        )
    if topk <= 0 or slot_row.ndim != 1 or slot_row.numel() % topk:
        raise ValueError(
            f"slot_row must be a 1-D map whose length is a multiple of "
            f"topk={topk}, got {tuple(slot_row.shape)}"
        )
    rows, h = c2.shape
    n = slot_row.numel()
    t = n // topk
    c2 = c2.contiguous()  # the kernel addresses it flat as [rows, h]
    # A strided map would be indexed as if it were packed, silently reading the
    # wrong rows, so normalise it like act_quant_scatter does.
    slot_row = slot_row.contiguous()
    out = torch.empty(t, h, dtype=torch.bfloat16, device=c2.device)
    bs = min(triton.next_power_of_2(h), 512)
    _combine_kernel[(t, triton.cdiv(h, bs))](c2, slot_row, out, rows, h, topk, BS=bs)
    return out
