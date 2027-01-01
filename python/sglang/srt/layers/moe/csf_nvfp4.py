"""CSF-compressed NVFP4 block scales for the sm12x W4A16 MoE path.

CSF (compressed scale factors) stores a swizzled e4m3 block-scale matrix as
per-group bases + 4-bit windowed deltas + an exception list.  Raw modelopt
exports do not fit flashinfer's ``encode_csf_scales`` window (per-16-ROW:
real checkpoints draw ~50 distinct codes, leaving 28-41 exceptions per
16-row slab); this module instead uses one best-fit 16-value window per
16-ROW x 4-COLUMN group -- the contiguous swizzle ``uint32`` a consumer
fetches anyway -- which on the mtpV4 export measured 0.08-0.18% exception
bytes at ~1.25x storage reduction.  Like flashinfer, values are first
remapped through a value LUT (distinct codes -> consecutive integers) so a
16-wide window covers them.

Format contract (CUDA tensors, immutable after ``encode_swizzled_sf``):

* ``base``   uint8 ``[E, rows, CP // 4]`` -- window floor per group.
* ``delta``  uint8 ``[E, rows, CP // 2]`` -- byte j packs columns 2j, 2j+1:
  low nibble = column 2j, high nibble = column 2j+1 (offset from the group
  base); exception bytes keep their (garbage) nibble and get overridden.
* ``row_exc`` int32 ``[E, rows]`` -- global inclusive-cumsum CSR offsets over
  the per-row exception counts: expert ``e`` row ``r`` owns the exception
  range ``(row_exc.flat[e * rows + r - 1], row_exc.flat[e * rows + r]]``
  (the row's entry is the END offset, the previous entry the START; the
  final entry is the live count), at most ``MAX_ROW_EXC`` entries sorted by
  column (encode rejects rows above the cap so the in-kernel scan is
  exhaustive by construction).
* ``exceptions`` uint32 ``[cap >= 1]`` -- ``(remapped_code << 24) |
  flat_position``, ``flat_position = row * CP + col`` (capacity ``cap`` is
  the smallest power of two strictly above ``n_exc``, so the sm12x GEMMs --
  whose tvm-ffi signature binds the array length statically -- share one
  compiled kernel across layers; every entry at or past ``n_exc`` is inert
  padding no decoder reaches, and ``cap >= n_exc + 1`` keeps the tensor
  non-empty).  A code ``>= 128`` sets int32 bit 31, so the
  int32 view goes negative -- extraction masks after shifting
  (``(x >> 24) & 0xFF`` recovers the code, ``x & 0xFFFFFF`` the position);
  the original byte is ``lut_inv[remapped_code]``.
* ``lut_inv`` uint8 ``[256]`` -- inverse of the value LUT.

Decoding byte ``(r, c)``: ``lut_inv[(base[r, c // 4] + nibble) & 0xFF]``
with ``nibble = (delta[r, c // 2] >> (4 * (c & 1))) & 0xF``, overridden by
the row's exception whose position matches ``(r, c)``.

Consumers, all bit-exact against the raw payload:

* the sm12x W4A16 GEMM kernels decode scale pairs in-register from the
  planes (``decode_args()``), no arena and no per-call launches (covered
  by the kernel-output bit-exactness test, not by the encode oracle);
* ``expand_csf_scales`` decodes routed experts into a persistent swizzled
  arena -- used by the W4A4/W4A8 prefill arms and the persistent-kernel
  escape hatch, which read scales tile-wise from the raw layout.  The
  encode-time round-trip oracle below verifies the masked-grid decoder
  byte-exactly before the bundle is ever returned; the routed-slot
  kernels share its logic and are covered by the expand tests.

Encoding syncs to the host and must not run under CUDA-graph capture;
everything downstream is capture-safe.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Swizzled SF rows come in 128-row blocks; one 16-row slab is one expand
# kernel tile.  Columns are grouped 4-wide (base) and 2-wide (delta nibble
# pair); both divide the swizzled column count by construction.
_SLAB_ROWS = 16

# Ratio below which CSF storage is not worth any decoding path.
_MIN_RATIO = 1.05

# In-kernel bounded exception scan capacity per row.  g4 best-fit left <= 8
# exceptions in the worst real-model row; encode rejects higher rows so the
# kernel scan of MAX_ROW_EXC entries is always exhaustive.
MAX_ROW_EXC = 16

_WINDOW = 15  # inclusive: base .. base + 15

# triton-visible aliases (kernels may only reference module globals that
# are tl.constexpr instances).
_SLAB = tl.constexpr(_SLAB_ROWS)
_MAXEXC = tl.constexpr(MAX_ROW_EXC)


@dataclass(frozen=True)
class CsfScaleBundle:
    """Compressed form of one projection's swizzled scale payload (g4)."""

    base: torch.Tensor  # uint8 [E, rows, CP // 4]
    delta: torch.Tensor  # uint8 [E, rows, CP // 2]
    row_exc: torch.Tensor  # int32 [E, rows] global inclusive CSR end-offsets
    exceptions: torch.Tensor  # uint32 [cap] bucket; only [:n_exc] is live
    lut_inv: torch.Tensor  # uint8 [256]
    rows: int
    cols: int
    ratio: float
    n_exc: int  # LIVE exception count; exceptions.numel() is the larger
    # bucket (the sm12x compile key keys on numel, storage on n_exc).
    # Encode-time per-row exception cap the kernel scans must match; the
    # sm12x kernels assert their CSF_MAX_ROW_EXC against it (the kernel
    # module cannot import srt to read MAX_ROW_EXC directly).
    max_row_exc: int = MAX_ROW_EXC

    @property
    def compressed_bytes(self) -> int:
        return (
            self.base.numel()
            + self.delta.numel()
            + self.row_exc.numel() * 4
            + self.n_exc * 4
        )

    @property
    def raw_bytes(self) -> int:
        return self.base.shape[0] * self.rows * self.cols

    def decode_args(self) -> tuple[torch.Tensor, ...]:
        """Flat tensor pack for the sm12x GEMM kernels (see module header)."""
        return (
            self.base.view(-1),
            self.delta.view(-1),
            self.row_exc.view(-1),
            self.exceptions.view(torch.int32),
            self.lut_inv,
        )


def encode_swizzled_sf(sf: torch.Tensor) -> CsfScaleBundle | None:
    """Compress a swizzled per-expert scale payload ``[E, rows, cols]``.

    Returns ``None`` when geometry or the codec rejects the tensor, when a
    row needs more than ``MAX_ROW_EXC`` exceptions, when the round-trip is
    not byte-exact, or when the ratio does not clear ``_MIN_RATIO`` (the
    caller keeps the raw payload in all cases).
    """
    if sf.dtype not in (torch.float8_e4m3fn, torch.uint8):
        return None
    if sf.dim() != 3 or not sf.is_contiguous():
        return None
    e, rows, cols = sf.shape
    if rows % _SLAB_ROWS or cols % 4 or rows * cols > 1 << 24:
        return None
    g4 = cols // 4

    raw = sf.view(torch.uint8)
    device = raw.device
    # Value LUT: distinct codes -> consecutive bytes (order-preserving, so a
    # 16-wide window covers most 4-value groups after remapping).
    vals = torch.unique(raw)
    if vals.numel() > 240:
        return None
    lut_idx = torch.zeros(256, dtype=torch.long, device=device)
    lut_idx[vals.to(torch.int64)] = torch.arange(vals.numel(), device=device)
    remapped = lut_idx[raw.view(-1).long()].to(torch.int16).reshape(e, rows, g4, 4)

    # Best-fit base per group: window floor at one of the (sorted) member
    # codes with maximal coverage; ties prefer the lowest start (argmax
    # returns the first maximum).
    sv = torch.sort(remapped, dim=-1).values
    cov = (
        (remapped.unsqueeze(-1) >= sv.unsqueeze(-2))
        & (remapped.unsqueeze(-1) <= sv.unsqueeze(-2) + _WINDOW)
    ).sum(-2)  # [members, candidates] grid summed over members -> [e, rows, g4, 4]
    base = sv.gather(-1, cov.argmax(-1, keepdim=True)).squeeze(-1)  # int16
    exc_mask = (remapped < base.unsqueeze(-1)) | (
        remapped > (base + _WINDOW).unsqueeze(-1)
    )  # [e, rows, g4, 4]
    per_row = exc_mask.sum((-1, -2))  # [e, rows]
    if int(per_row.amax()) > MAX_ROW_EXC:
        logger.debug(
            "CSF: %d exceptions in one row exceeds cap %d; keeping raw",
            int(per_row.amax()),
            MAX_ROW_EXC,
        )
        return None

    flat_mask = exc_mask.reshape(e, rows * cols)
    remap_flat = remapped.reshape(e, rows * cols)
    nib = (remap_flat - base.repeat_interleave(4, dim=-1).reshape(e, rows * cols)) & 0xF
    delta = (
        ((nib[:, ::2] | (nib[:, 1::2] << 4)) & 0xFF)
        .to(torch.uint8)
        .reshape(e, rows, cols // 2)
    )

    # CSR exceptions, GLOBAL inclusive-cumsum offsets over the flattened
    # [e, rows] row counts: expert ``e`` row ``r`` owns exception range
    # (row_exc.flat[e * rows + r - 1], row_exc.flat[e * rows + r]] -- the
    # row's entry is its END offset and the previous entry (any expert, any
    # earlier row) is its START, so expert seams work without a separate
    # base and the last entry of the whole tensor is the live count.  The
    # slab kernels scan rows within one expert; row_exc stays [e, rows] so
    # no read crosses into another tensor.  Every decoder stops at its row's
    # END offset, so nothing reads at or past index ``n_exc``.  nonzero() on
    # a row-major mask is position-ascending.
    nz = flat_mask.nonzero()  # [N, 2]: (expert, flat)
    n_exc = nz.shape[0]
    # ``remapped_code << 24 | flat_position`` (code in the top byte, position
    # in the low 24 bits, packed via int64: torch lacks uint32 bitwise ops on
    # CUDA).  The int32 view goes negative once the code hits bit 31, so
    # extraction masks after shifting ((x >> 24) & 0xFF kills the sign
    # extension; positions < 2**24 never touch the sign bit).
    #
    # Capacity is the smallest power of two strictly above n_exc (a bucket,
    # not an exact fit) so the sm12x GEMMs share one compiled kernel across
    # every layer of a projection geometry: tvm-ffi binds gEX.shape[0]
    # statically while n_exc is per-layer, so raw per-layer lengths made the
    # second layer's call abort the tvm-ffi shape check.  Every decoder
    # stops at its row's END offset, so entries at or past n_exc are never
    # dereferenced and the slack is inert storage costing < 2x on a
    # per-layer array of a few hundred KB -- far below the raw SF bytes CSF
    # frees.
    cap = 1 << n_exc.bit_length()
    exceptions = torch.zeros(cap, dtype=torch.uint32, device=device)
    if n_exc:
        packed = torch.bitwise_or(
            torch.bitwise_left_shift(
                remap_flat[nz[:, 0], nz[:, 1]].to(torch.int64).cpu(), 24
            ),
            nz[:, 1].to(torch.int64).cpu(),
        )
        exceptions[:n_exc] = torch.from_numpy(
            packed.numpy().astype("uint32", casting="unsafe")
        ).to(device)
    row_exc = (
        per_row.reshape(-1)
        .to(torch.int32)
        .cumsum(0, dtype=torch.int32)
        .reshape(e, rows)
    )  # global inclusive offsets; flat[-1] == n_exc

    inv = torch.zeros(256, dtype=torch.uint8, device=device)
    inv[: vals.numel()] = vals.to(torch.uint8)

    bundle = CsfScaleBundle(
        base=base.to(torch.uint8).contiguous(),
        delta=delta.contiguous(),
        row_exc=row_exc.contiguous(),
        exceptions=exceptions.contiguous(),
        lut_inv=inv,
        rows=rows,
        cols=cols,
        ratio=raw.numel()
        / max(
            1,
            base.numel() + delta.numel() + row_exc.numel() * 4 + n_exc * 4,
        ),
        n_exc=n_exc,
    )
    if bundle.ratio < _MIN_RATIO:
        logger.debug(
            "CSF: ratio %.3f below %.2f for %d x %dx%d; keeping raw scales",
            bundle.ratio,
            _MIN_RATIO,
            e,
            rows,
            cols,
        )
        return None

    # Lossless oracle before anything consumes the bundle.
    out = torch.empty_like(raw)
    _expand_all(bundle, out)
    if not torch.equal(out, raw):
        logger.warning("CSF: round-trip mismatch; keeping raw scales")
        return None
    return bundle


# --------------------------------------------------------------- expansion


@triton.jit
def _expand_slabs_kernel(
    base_ptr,
    delta_ptr,
    lut_ptr,
    ids_ptr,
    out_ptr,
    rows,
    cols,
    e,
    by_ids: tl.constexpr,  # 1: one CTA per (routed slot, slab), no mask
    BLOCK_C: tl.constexpr,
):
    """Decode one (expert, 16-row slab) of g4 planes into the arena.

    With ``by_ids`` the expert comes from ``ids_ptr[pid]`` (routed-slot
    grid: no route mask, no inactive CTAs; pad ids < 0 or >= e exit; slots
    repeating an expert rewrite byte-identical values, so the concurrent
    same-value byte stores are benign).  Otherwise the (expert, slab) grid
    consults the route mask.  Exception overrides run in a second launch:
    within a CTA a vector store from one lane and a scalar store from
    another have no ordering, and exceptions target positions the nibble
    pass already wrote.
    """
    pid_e = tl.load(ids_ptr + tl.program_id(0)) if by_ids else tl.program_id(0)
    pid_s = tl.program_id(1)
    if not by_ids:
        if tl.load(ids_ptr + pid_e) == 0:
            return
    elif (pid_e < 0) | (pid_e >= e):
        return

    rows0 = pid_s * _SLAB
    r = rows0 + tl.arange(0, _SLAB)[:, None]
    er = pid_e * rows + r
    col = tl.arange(0, BLOCK_C)[None, :]
    cmask = col < cols

    b = tl.load(base_ptr + er * (cols // 4) + col // 4, mask=cmask, other=0)
    d = tl.load(delta_ptr + er * (cols // 2) + col // 2, mask=cmask, other=0)
    nib = tl.where(col % 2 == 0, d & 0xF, d >> 4)
    vals = tl.load(lut_ptr + ((b + nib) & 0xFF), mask=cmask, other=0)
    out_e = pid_e.to(tl.int64) * (rows * cols)
    tl.store(out_ptr + out_e + r * cols + col, vals, mask=cmask)


@triton.jit
def _expand_exceptions_kernel(
    exc_ptr,
    rexc_ptr,
    lut_ptr,
    mask_ptr,
    out_ptr,
    rows,
    cols,
):
    """Apply each active expert's exception overrides (row CSR).

    Separate launch so the kernel boundary orders these stores after the
    nibble pass; ``_MAXEXC`` bounds the per-row scan (encode caps rows
    at that many exceptions, so scanning it exhaustively is exact).
    """
    pid_e = tl.program_id(0)
    pid_s = tl.program_id(1)
    if tl.load(mask_ptr + pid_e) == 0:  # inactive expert: keep scratch untouched
        return
    out_e = pid_e.to(tl.int64) * (rows * cols)
    for rr in tl.static_range(_SLAB):
        r = pid_s * _SLAB + rr
        end = tl.load(rexc_ptr + pid_e * rows + r)
        # a row's exceptions end at its own offset and start at the previous
        # row's flat entry (crossing the expert seam).  tl.where selects
        # between already-evaluated operands -- the load itself is not
        # predicated -- so clamp the ADDRESS, not just the result, to keep
        # expert 0 row 0 from reading four bytes before row_exc.
        flat = pid_e * rows + r
        start = tl.where(flat > 0, tl.load(rexc_ptr + tl.maximum(flat - 1, 0)), 0)
        for u in tl.static_range(_MAXEXC):
            if u < end - start:
                ex = tl.load(exc_ptr + start + u)
                pos = (ex & 0xFFFFFF).to(tl.int32)  # pos-low / code-high packing
                byte = tl.load(lut_ptr + (ex >> 24).to(tl.int32))
                tl.store(out_ptr + out_e + pos, byte)


@triton.jit
def _expand_exceptions_by_ids_kernel(
    exc_ptr,
    rexc_ptr,
    lut_ptr,
    ids_ptr,
    out_ptr,
    rows,
    cols,
    e,
):
    """Exception overrides for one routed slot's rows (see the masked twin
    for why this is a separate launch).  Repeated expert slots re-apply the
    same bytes; pads exit after one load."""
    pid_e = tl.load(ids_ptr + tl.program_id(0))
    pid_s = tl.program_id(1)
    if (pid_e < 0) | (pid_e >= e):
        return
    out_e = pid_e.to(tl.int64) * (rows * cols)
    for rr in tl.static_range(_SLAB):
        r = pid_s * _SLAB + rr
        end = tl.load(rexc_ptr + pid_e * rows + r)
        # a row's exceptions end at its own offset and start at the previous
        # row's flat entry (crossing the expert seam).  tl.where selects
        # between already-evaluated operands -- the load itself is not
        # predicated -- so clamp the ADDRESS, not just the result, to keep
        # expert 0 row 0 from reading four bytes before row_exc.
        flat = pid_e * rows + r
        start = tl.where(flat > 0, tl.load(rexc_ptr + tl.maximum(flat - 1, 0)), 0)
        for u in tl.static_range(_MAXEXC):
            if u < end - start:
                ex = tl.load(exc_ptr + start + u)
                pos = (ex & 0xFFFFFF).to(tl.int32)  # pos-low / code-high packing
                byte = tl.load(lut_ptr + (ex >> 24).to(tl.int32))
                tl.store(out_ptr + out_e + pos, byte)


_ONE_MASK: dict[tuple, torch.Tensor] = {}  # (device, e) -> all-ones mask


def _all_ones_mask(e: int, device) -> torch.Tensor:
    key = (device, e)
    m = _ONE_MASK.get(key)
    if m is None:
        m = torch.ones(e, dtype=torch.int8, device=device)
        _ONE_MASK[key] = m
    return m


def _expand_all(bundle: CsfScaleBundle, out: torch.Tensor) -> None:
    """Decode every expert of ``bundle`` into ``out`` (raw layout)."""
    e, rows, cols = out.shape
    mask = _all_ones_mask(e, out.device)
    _expand_slabs_kernel[(e, rows // _SLAB_ROWS, 1)](
        bundle.base.view(-1),
        bundle.delta.view(-1),
        bundle.lut_inv,
        mask,
        out,
        rows,
        cols,
        e,
        by_ids=False,
        BLOCK_C=triton.next_power_of_2(cols),
        num_warps=4,
    )
    if bundle.n_exc:
        _expand_exceptions_kernel[(e, rows // _SLAB_ROWS, 1)](
            bundle.exceptions,
            bundle.row_exc,
            bundle.lut_inv,
            mask,
            out,
            rows,
            cols,
            num_warps=1,
        )


_SCRATCH: dict[tuple, torch.Tensor] = {}  # (device, e, rows, cols) -> arena
_MASKS: dict[tuple, torch.Tensor] = {}  # (device, e) -> int8 route mask


def sf_scratch(shape: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    """Persistent swizzled-scale scratch, allocated once per geometry.

    Allocation-once keeps CUDA-graph capture addresses stable across
    replays; MoE layers execute sequentially, so every layer shares the
    same arena.
    """
    key = (device, *shape)
    buf = _SCRATCH.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CSF scratch must be allocated before graph capture")
        buf = torch.empty(shape, dtype=torch.uint8, device=device)
        _SCRATCH[key] = buf
        logger.info("CSF: allocated swizzled-scale scratch %.1f MB", buf.numel() / 1e6)
    return buf


@triton.jit
def _route_mask_kernel(ids_ptr, mask_ptr, n_ids, e, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_ids
    ids = tl.load(ids_ptr + offs, mask=m, other=-1)
    ok = m & (ids >= 0) & (ids < e)
    tl.store(mask_ptr + tl.where(ok, ids, 0), 1, mask=ok)


def build_route_mask(topk_ids: torch.Tensor, e: int) -> torch.Tensor:
    """Byte mask of which experts appear in ``topk_ids`` (persistent buffer).

    Split out so one fused MoE launch builds it once for its w13 and w2
    expansions.  Capture-safe: allocate-once, device-only read of ids, no
    host sync.
    """
    device = topk_ids.device
    mask = _MASKS.get((device, e))
    if mask is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CSF route mask must be allocated before capture")
        mask = torch.empty(e, dtype=torch.int8, device=device)
        _MASKS[(device, e)] = mask
    mask.zero_()
    ids = topk_ids.view(-1)
    _route_mask_kernel[(triton.cdiv(ids.numel(), 1024),)](
        ids, mask, ids.numel(), e, BLOCK=1024
    )
    return mask


def _use_direct_ids(topk_ids: torch.Tensor, e: int) -> bool:
    """Routed-slot expansion beats the masked per-expert grid at or below
    ``topk_ids.numel() == e``: the masked grid always launches E x rows/16
    mostly-early-exit CTAs, the direct grid launches ids.numel() x rows/16
    working ones (pads exit) and skips the route-mask launch; above the tie
    the masked grid is no larger and de-duplicates repeated experts."""
    return topk_ids.numel() <= e


def expand_csf_scales(
    bundle: CsfScaleBundle,
    topk_ids: torch.Tensor,
    out: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> None:
    """Decode the experts of ``bundle`` that appear in ``topk_ids`` into ``out``.

    ``mask`` (see ``build_route_mask``) may be shared across bundles of the
    same expert count routed by the same ids; one is built on demand, and
    no mask is built when the routed-slot-direct grid is taken (decode).
    Capture-safe: no host syncs and no allocation; ``topk_ids`` is read on
    device, so routing may change between CUDA-graph replays.
    """
    e, rows, cols = out.shape
    ids = topk_ids.view(-1)
    direct = mask is None and _use_direct_ids(ids, e)
    if mask is None and not direct:
        mask = build_route_mask(topk_ids, e)
    elif mask is not None and mask.shape[0] != e:
        raise ValueError(f"route mask covers {mask.shape[0]} experts, out has {e}")
    grid_ids = ids if direct else mask
    _expand_slabs_kernel[(ids.numel() if direct else e, rows // _SLAB_ROWS, 1)](
        bundle.base.view(-1),
        bundle.delta.view(-1),
        bundle.lut_inv,
        grid_ids,
        out,
        rows,
        cols,
        e,
        by_ids=direct,
        BLOCK_C=triton.next_power_of_2(cols),
        num_warps=4,
    )
    if bundle.n_exc:
        if direct:
            _expand_exceptions_by_ids_kernel[(ids.numel(), rows // _SLAB_ROWS, 1)](
                bundle.exceptions,
                bundle.row_exc,
                bundle.lut_inv,
                ids,
                out,
                rows,
                cols,
                e,
                num_warps=1,
            )
        else:
            _expand_exceptions_kernel[(e, rows // _SLAB_ROWS, 1)](
                bundle.exceptions,
                bundle.row_exc,
                bundle.lut_inv,
                mask,
                out,
                rows,
                cols,
                num_warps=1,
            )
