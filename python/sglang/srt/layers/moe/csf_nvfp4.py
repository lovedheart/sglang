"""CSF-compressed NVFP4 block scales for the sm12x W4A16 MoE path.

CSF (compressed scale factors, flashinfer ``quantization/csf.py``) stores an
e4m3 block-scale matrix as, per 16-row slab: 16 base bytes + 4-bit delta
codes (two per byte, low nibble first) for each row, plus an exception list
of ``(flat_position, byte)`` pairs for values outside the row's 16-value
window.  The format is lossless, but on raw modelopt-exported scales the
delta codes spread over the whole e4m3 code space, so plain CSF *inflates*
this model family (measured mean ratio 0.75 on the LLaDA3.0-Air preview
checkpoint).  Like the b12x planner (``flashinfer.experimental.b12x.moe.
fused_moe.planning``, ``repack_nvfp4_csf_batch(value_lut=...)``) we first
remap each payload's distinct scale bytes to consecutive integers: real
checkpoints use ~26 distinct codes per tensor, so the per-row window then
covers almost everything and the measured ratio becomes 1.87.

The runner-side contract:

* Encoding happens once at weight load (``encode_swizzled_sf`` below; it
  syncs to the host, so it must not run under CUDA-graph capture).
* The forward path expands only the experts present in ``topk_ids`` into a
  persistent, allocation-once swizzled scratch arena (same graph-address
  discipline as the sm12x workspace arenas).  Bytes written are exactly the
  original swizzled scales -- the decode applies the value-LUT inverse --
  so downstream kernels are bit-identical to the raw-storage path.
* Arena slots of inactive experts keep stale bytes; those rows carry zero
  routed tokens, so no kernel tile ever reads them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# CSF planes are per 16-row slab; swizzled SF rows are multiples of 128, so
# this always divides.  Kept as a constant to mirror flashinfer's contract.
_SLAB_ROWS = 16

# Ratio below which CSF storage is not worth a forward-time expand.
_MIN_RATIO = 1.05


@dataclass(frozen=True)
class CsfScaleBundle:
    """Compressed form of one projection's swizzled scale payload.

    All tensors are CUDA and immutable after ``encode_swizzled_sf`` returns.
    Layouts follow flashinfer ``CsfScales``: ``fixed`` is
    ``[E, rows // 16, 16 * (1 + cols // 2)]`` uint8 (16 base bytes per slab,
    then each row's cols/2 bytes of packed nibbles), ``exceptions`` is uint32
    with ``position = row * cols + col`` in the low 24 bits and the byte in
    the high 8, ``exc_offsets`` is int32 ``[E * rows // 16 + 1]`` giving each
    slab's exception range, and ``lut_inv`` is the uint8 ``[256]`` inverse of
    the value-LUT applied before encoding.
    """

    fixed: torch.Tensor
    exceptions: torch.Tensor
    exc_offsets: torch.Tensor
    lut_inv: torch.Tensor
    rows: int
    cols: int
    ratio: float

    @property
    def compressed_bytes(self) -> int:
        return self.fixed.numel() + self.exceptions.numel() * 4

    @property
    def raw_bytes(self) -> int:
        return self.fixed.shape[0] * self.rows * self.cols


def encode_swizzled_sf(sf: torch.Tensor) -> CsfScaleBundle | None:
    """Encode a swizzled per-expert scale payload ``[E, rows, cols]`` (1-byte dtype).

    Returns ``None`` when geometry or the codec rejects the tensor, or when
    the compression ratio does not clear ``_MIN_RATIO`` (caller keeps raw).
    """
    if sf.dtype not in (torch.float8_e4m3fn, torch.uint8):
        return None
    if sf.dim() != 3 or not sf.is_contiguous():
        return None
    e, rows, cols = sf.shape
    if rows % _SLAB_ROWS or cols % 2 or rows * cols > 1 << 24:
        return None
    try:
        from flashinfer.quantization import encode_csf_scales
    except ImportError:
        logger.debug("CSF: flashinfer quantization module unavailable")
        return None

    raw = sf.view(torch.uint8)
    device = raw.device
    # Value-LUT: distinct codes -> consecutive bytes (order-preserving, so
    # row bases + 4-bit deltas cover nearly everything after remapping).
    vals = torch.unique(raw)
    lut = torch.zeros(256, dtype=torch.uint8, device=device)
    lut[vals.to(torch.int64)] = torch.arange(
        vals.numel(), dtype=torch.uint8, device=device
    )
    remapped = lut[raw.long()].contiguous()
    csf = encode_csf_scales(remapped)
    exceptions = csf.exceptions
    inv = torch.zeros(256, dtype=torch.uint8, device=device)
    inv[: vals.numel()] = vals.to(torch.uint8)
    bundle = CsfScaleBundle(
        fixed=csf.fixed,
        exceptions=exceptions,
        exc_offsets=csf.exc_offsets,
        lut_inv=inv,
        rows=rows,
        cols=cols,
        ratio=raw.numel() / max(1, csf.fixed.numel() + exceptions.numel() * 4),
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
    return bundle


# --------------------------------------------------------------- expansion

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


# Grid-size crossover for the expansion.  The masked per-(expert, slab) grid
# always launches exactly E x rows/16 CTAs; the routed-slot-direct grid
# launches ids.numel() x rows/16 (slots whose id is a pad exit early, like
# the masked grid's inactive-expert CTAs do).  At or below ids.numel() == E
# the direct grid is no larger -- and at the tie it also skips the
# build_route_mask launch -- while below it the masked grid's CTA-dispatch
# tax (~1 us per inactive-expert slab CTA, measured 139 us per layer-step at
# E=512) otherwise dominates the MoE kernel it feeds (16-58 us).  Above the
# tie the masked grid launches fewer CTAs and wins by de-duplicating
# repeated experts, so it stays.
def _use_direct_ids(topk_ids: torch.Tensor, e: int) -> bool:
    return topk_ids.numel() <= e


@triton.jit
def _expand_kernel(
    fixed_ptr,
    lut_ptr,
    mask_ptr,
    out_ptr,
    rows,
    cols,
    stride_fixed_e,
    stride_fixed_s,
    BLOCK_C: tl.constexpr,
):
    """Decode one (expert, 16-row slab) of CSF into the swizzled scratch.

    One program per slab; slabs of inactive experts exit without writing.
    Exception overrides run in a second launch (_expand_exceptions_kernel):
    within a CTA there is no ordering between a vector store from one lane
    and a scalar store from another to the same address, and CSF exceptions
    target exactly the positions the nibble pass already wrote.
    """
    pid_e = tl.program_id(0)
    pid_s = tl.program_id(1)
    if tl.load(mask_ptr + pid_e) == 0:
        return

    slab_base = fixed_ptr + pid_e * stride_fixed_e + pid_s * stride_fixed_s
    out_e = out_ptr + pid_e.to(tl.int64) * (rows * cols)

    row = tl.arange(0, 16)
    bases = tl.load(slab_base + row)

    col = tl.arange(0, BLOCK_C)
    cmask = col < cols
    code_base = slab_base + 16 + row[:, None] * (cols // 2)
    code_bytes = tl.load(code_base + col[None, :] // 2, mask=cmask[None, :], other=0)
    nib = tl.where(col[None, :] % 2 == 0, code_bytes & 0xF, code_bytes >> 4)
    vals = (bases[:, None] + nib) & 0xFF
    vals = tl.load(lut_ptr + vals, mask=cmask[None, :], other=0)  # inverse LUT
    out_rows = pid_s * 16 + row
    tl.store(out_e + out_rows[:, None] * cols + col[None, :], vals, mask=cmask[None, :])


@triton.jit
def _expand_exceptions_kernel(
    exc_ptr,
    off_ptr,
    lut_ptr,
    mask_ptr,
    out_ptr,
    rows,
    cols,
):
    """Apply a slab's exception overrides (positions flat within the matrix).

    Separate launch so the kernel boundary orders these stores after the
    nibble pass.  The (expert, slab) grid repeats the route-mask guard:
    inactive experts must keep their untouched scratch slots.
    """
    pid_e = tl.program_id(0)
    pid_s = tl.program_id(1)
    if tl.load(mask_ptr + pid_e) == 0:  # inactive expert: keep scratch untouched
        return
    start = tl.load(off_ptr + pid_e * (rows // 16) + pid_s)
    end = tl.load(off_ptr + pid_e * (rows // 16) + pid_s + 1)
    if start == end:
        return
    out_e = out_ptr + pid_e.to(tl.int64) * (rows * cols)
    idx = start
    while idx < end:
        ex = tl.load(exc_ptr + idx)
        pos = ex & 0xFFFFFF
        byte = tl.load(lut_ptr + (ex >> 24))
        tl.store(out_e + pos, byte)
        idx += 1


@triton.jit
def _expand_by_ids_kernel(
    fixed_ptr,
    lut_ptr,
    ids_ptr,
    out_ptr,
    e,
    rows,
    cols,
    stride_fixed_e,
    stride_fixed_s,
    BLOCK_C: tl.constexpr,
):
    """Decode one (routed slot, 16-row slab) of CSF into the swizzled scratch.

    One program per routed slot x slab instead of expert x slab: at decode
    sizes (fewer routed slots than experts) this drops the launch from
    E x rows/16 mostly-early-exit CTAs to ids.numel() x rows/16 working
    ones.  Out-of-range slot ids (pad/dummy, <0 or >=e) exit like the masked
    kernel does; slots repeating an expert rewrite byte-identical values,
    so the concurrent same-value byte stores are benign.  Exception
    overrides run in a second launch for the same ordering reason as
    ``_expand_exceptions_kernel``.
    """
    pid = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_e = tl.load(ids_ptr + pid)
    if (pid_e < 0) | (pid_e >= e):
        return

    slab_base = fixed_ptr + pid_e.to(tl.int64) * stride_fixed_e + pid_s * stride_fixed_s
    out_e = out_ptr + pid_e.to(tl.int64) * (rows * cols)

    row = tl.arange(0, 16)
    bases = tl.load(slab_base + row)

    col = tl.arange(0, BLOCK_C)
    cmask = col < cols
    code_base = slab_base + 16 + row[:, None] * (cols // 2)
    code_bytes = tl.load(code_base + col[None, :] // 2, mask=cmask[None, :], other=0)
    nib = tl.where(col[None, :] % 2 == 0, code_bytes & 0xF, code_bytes >> 4)
    vals = (bases[:, None] + nib) & 0xFF
    vals = tl.load(lut_ptr + vals, mask=cmask[None, :], other=0)  # inverse LUT
    out_rows = pid_s * 16 + row
    tl.store(out_e + out_rows[:, None] * cols + col[None, :], vals, mask=cmask[None, :])


@triton.jit
def _expand_exceptions_by_ids_kernel(
    exc_ptr,
    off_ptr,
    lut_ptr,
    ids_ptr,
    out_ptr,
    e,
    rows,
    cols,
):
    """Exception overrides for one routed slot's slab (see the masked variant
    for why this is a separate launch).  Repeated expert slots re-apply the
    same bytes; pads exit after one load."""
    pid = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_e = tl.load(ids_ptr + pid)
    if (pid_e < 0) | (pid_e >= e):
        return
    slab = pid_e.to(tl.int64) * (rows // 16) + pid_s
    start = tl.load(off_ptr + slab)
    end = tl.load(off_ptr + slab + 1)
    if start == end:
        return
    out_e = out_ptr + pid_e.to(tl.int64) * (rows * cols)
    idx = start
    while idx < end:
        ex = tl.load(exc_ptr + idx)
        pos = ex & 0xFFFFFF
        byte = tl.load(lut_ptr + (ex >> 24))
        tl.store(out_e + pos, byte)
        idx += 1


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


def expand_csf_scales(
    bundle: CsfScaleBundle,
    topk_ids: torch.Tensor,
    out: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> None:
    """Decode the experts of ``bundle`` that appear in ``topk_ids`` into ``out``.

    ``mask`` (see ``build_route_mask``) may be shared across bundles of the
    same expert count routed by the same ids; one is built on demand.
    When routed slots are no more numerous than experts (decode), the masked
    per-expert grid is pure launch tax, so the launch is taken directly from
    ``topk_ids`` instead and no mask is built.
    Capture-safe: no host syncs and no allocation; ``topk_ids`` is read on
    device, so routing may change between CUDA-graph replays.
    """
    e, rows, cols = out.shape
    ids = topk_ids.view(-1)
    if mask is None and _use_direct_ids(ids, e):
        ids_grid = ids.numel()
        _expand_by_ids_kernel[(ids_grid, rows // _SLAB_ROWS, 1)](
            bundle.fixed,
            bundle.lut_inv,
            ids,
            out,
            e,
            rows,
            cols,
            bundle.fixed.stride(0),
            bundle.fixed.stride(1),
            BLOCK_C=triton.next_power_of_2(cols),
            num_warps=4,
        )
        if bundle.exceptions.numel():
            _expand_exceptions_by_ids_kernel[(ids_grid, rows // _SLAB_ROWS, 1)](
                bundle.exceptions,
                bundle.exc_offsets,
                bundle.lut_inv,
                ids,
                out,
                e,
                rows,
                cols,
                num_warps=1,
            )
        return
    if mask is None:
        mask = build_route_mask(topk_ids, e)
    elif mask.shape[0] != e:
        raise ValueError(f"route mask covers {mask.shape[0]} experts, out has {e}")
    _expand_kernel[(e, rows // _SLAB_ROWS, 1)](
        bundle.fixed,
        bundle.lut_inv,
        mask,
        out,
        rows,
        cols,
        bundle.fixed.stride(0),
        bundle.fixed.stride(1),
        BLOCK_C=triton.next_power_of_2(cols),
        num_warps=4,
    )
    if bundle.exceptions.numel():
        _expand_exceptions_kernel[(e, rows // _SLAB_ROWS, 1)](
            bundle.exceptions,
            bundle.exc_offsets,
            bundle.lut_inv,
            mask,
            out,
            rows,
            cols,
            num_warps=1,
        )
