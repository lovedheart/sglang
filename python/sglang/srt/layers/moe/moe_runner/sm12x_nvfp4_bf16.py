"""SM12x (Blackwell GeForce / RTX PRO) NVFP4 W4A16 fused MoE runner.

Wraps the vendored CuTe DSL kernel from flashinfer PR #5735
(``sglang.kernels.ops.moe.sm12x_nvfp4_w4a16_moe``): BF16 activations are fed
straight into fused NVFP4-weight-only grouped GEMMs (no activation
quantization), which is the numerics a W4A16 checkpoint is calibrated for.

Token counts are rounded up to a bounded bucket ladder (bounded
kernel-compile set); token counts above
``SGLANG_SM12X_W4A16_MOE_MAX_TOKENS`` run unpadded at their exact size.

With ``SGLANG_SM12X_W4A4_PREFILL_MIN_TOKENS`` set, batches at or above that
token count instead run the vendored v3.2 W4A4 sibling kernel
(sm12x_nvfp4_w4a4v3_moe) on the same weights (NVFP4-quantized activations,
faster for prefill, deterministic integer-grid combine).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.moe.sm12x_nvfp4_w4a16_moe import (
    allocate_workspace,
    run_moe_w4a16,
)
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    register_fused_func,
)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )

logger = logging.getLogger(__name__)


@dataclass
class Sm12xNvfp4W4A16MoeQuantInfo(MoeQuantInfo):
    """Weight payload for the SM12x W4A16 fused MoE kernel.

    w13 rows are [gate; up] (gate first), FP4-packed along K. ``*_gs`` are the
    per-expert FP4 block-scale global factors (FP32 [num_experts]): raw weight
    ``weight_scale_2`` values, *not* folded with an activation scale
    (activations stay BF16, so any static input scale would cancel). When the
    checkpoint gives gate and up separate global scales, their ratio rides on
    ``w2_gs`` instead -- see ``_sm12x_global_scales``.
    """

    w13: torch.Tensor  # uint8 [E, 2I, H/2], [gate; up] rows
    w13_sf: torch.Tensor  # e4m3/uint8 [E, pad128(2I), pad4(H/16)], 128x4 swizzled
    w13_gs: torch.Tensor  # fp32 [E]
    w2: torch.Tensor  # uint8 [E, H, I/2]
    w2_sf: torch.Tensor  # e4m3/uint8 [E, pad128(H), pad4(I/16)]
    w2_gs: torch.Tensor  # fp32 [E]
    # Optional W4A4 prefill arm (vendored sm12x_nvfp4_w4a4v3_moe, sibling of
    # the vendored W4A16 kernel reading the same canonical weights). When set,
    # batches with at least SGLANG_SM12X_W4A4_PREFILL_MIN_TOKENS tokens
    # quantize activations to NVFP4 using these quantization multipliers
    # (1 / input_scale); see _prepare_sm12x_w4a16_weights for their derivation.
    a13_gs: torch.Tensor | None = None
    a2_gs: torch.Tensor | None = None
    # MXFP6 arm (sm12x_mxfp6_moe Triton grouped kernels) replaces the NVFP4
    # payload wholesale on layers quantized to e2m3 + UE8M0 1x32 scales.
    # Each is ((3 byte-plane views [E*N, K//4] uint8, scales [E*N, K//32]
    # uint8)) for w13 [E,2I,H] and w2 [E,H,I].
    mxfp6_w13: tuple | None = None
    mxfp6_w2: tuple | None = None
    # Optional CSF-compressed block scales (sglang.srt.layers.moe.csf_nvfp4).
    # When set, w13_sf / w2_sf are the persistent expansion scratch (same
    # swizzled layout, byte-identical after expansion) and the routed
    # experts are re-expanded into it at the start of every fused call.
    csf13: object | None = None
    csf2: object | None = None
    # W4A4 activation-quant bound precomputed at load from the full raw
    # scales (only set for CSF layers; see _maybe_attach_sm12x_csf), so the
    # W4A4 arm never needs a whole-payload read of the routed-only arena.
    w4a4_cs: torch.Tensor | None = None


# Scratch buffers are keyed by (bucket tokens, hidden, inter, N13, experts,
# top_k, device): every layer shares the same geometry, so one entry per
# bucket serves the whole model. The kernel restores its counters to zero on
# exit and fully overwrites its FP32 partial rows, so a workspace is reusable
# across launches (and safe under CUDA-graph replay); it must not be shared by
# two *concurrent* launches, which per-layer sequential execution guarantees.
# One scratch set per (bucket, shape, arm). Below the ladder cap the bucket
# set is fixed; above it the exact token count keys the cache, so an exotic
# sequence of oversized prefill lengths can grow it (each entry is a few MB
# of FP32 partials). Eviction is deliberately not implemented: serving
# token counts repeat heavily, so real workloads stay bounded.
_WORKSPACE_CACHE: dict[tuple, list[torch.Tensor]] = {}
# One flat scratch arena for all W4A4 buckets (workspace bytes scale linearly
# with the token count, so buckets carved out of one max-size buffer replace
# the per-bucket ladder; views are 256B-aligned so TMA descriptors stay legal,
# and the arena is allocated once and never resized, so captured graphs keep
# valid addresses).
_ARENA_ALIGN = 256
_ARENA_SLACK = 1 << 20
_W4A4_ARENAS: dict[torch.device, list] = {}  # device -> [uint8 buffer, next offset]


def _ws_bytes(shapes) -> int:
    return sum(
        (math.prod(s) * d.itemsize + _ARENA_ALIGN - 1) // _ARENA_ALIGN * _ARENA_ALIGN
        for s, d in shapes
    )


def _w4a4_upper_tokens(bucket: int) -> int | None:
    """Upper bound on token counts the W4A4 arm can request (prefill batches
    dominate; above the bucket-ladder cap sizes round up to powers of two)."""
    try:
        from sglang.srt.runtime_context import get_server_args

        t = int(get_server_args().max_prefill_tokens or 0)
    except (ImportError, RuntimeError, TypeError, ValueError):
        return None
    t = max(t, int(envs.SGLANG_SM12X_W4A16_MOE_MAX_TOKENS.get()))
    return max(t, 1 << (bucket - 1).bit_length())


def _w4a4_kernels():
    """The production W4A4 module: the v3.2 integer-grid atomic-combine
    kernel (sm12x_nvfp4_w4a4v3_moe).  The vendored v2 original
    (sm12x_nvfp4_w4a4_moe) stays in-tree as the reference the v3.2 tests
    compare against, but no serving path uses it."""
    from sglang.kernels.ops.moe import sm12x_nvfp4_w4a4v3_moe as kmod

    return kmod


def _w4a4_workspace(
    bucket: int,
    h: int,
    i: int,
    n13: int,
    e: int,
    topk: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """Per-bucket W4A4 workspace views carved from the shared arena."""
    kmod = _w4a4_kernels()
    allocate_workspace = kmod.allocate_workspace

    shapes = None
    try:
        _, shapes, _ = kmod._entry(bucket, h, i, n13, e, topk, torch.device(device))
    except (ImportError, AttributeError, TypeError, RuntimeError) as exc:
        logger.debug("W4A4 arena disabled (%s); per-bucket workspace", exc)
    if shapes is not None:
        need = _ws_bytes(shapes)
        arena = _W4A4_ARENAS.get(device)
        if arena is None:
            upper = _w4a4_upper_tokens(bucket)
            if upper is not None and upper >= bucket:
                cap = _ws_bytes(
                    kmod._entry(upper, h, i, n13, e, topk, torch.device(device))[1]
                )
                if cap >= need:
                    arena = [
                        torch.empty(
                            cap + _ARENA_SLACK, dtype=torch.uint8, device=device
                        ),
                        0,
                    ]
                    _W4A4_ARENAS[device] = arena
        if arena is not None and arena[0].numel() - arena[1] >= need:
            off = arena[1]
            ws = []
            for shape, dtype in shapes:
                n = math.prod(shape)
                nbytes = (
                    (n * dtype.itemsize + _ARENA_ALIGN - 1)
                    // _ARENA_ALIGN
                    * _ARENA_ALIGN
                )
                view = arena[0][off : off + n * dtype.itemsize].view(dtype)
                ws.append(view.view(tuple(shape)))
                off += nbytes
            arena[1] = off
            return ws
    return allocate_workspace(
        num_tokens=bucket,
        hidden_size=h,
        intermediate_size=i,
        num_experts=e,
        top_k=topk,
        is_gated=n13 == 2 * i,
        device=device,
    )


_W4A16_ARENAS: dict[tuple, torch.Tensor] = {}  # geometry+device -> one uint8 arena


def _w4a16_upper_tokens(bucket: int, h: int, i: int, n13: int) -> int | None:
    """Upper bound on token buckets the W4A16 arm can be asked for.

    Full coverage of the batcher's own bucket space (ladder cap and every
    rounding outcome below ``max_prefill_tokens``); a hybrid threshold lets
    the arena cover only one bucket past it only if the arm taking larger
    batches can actually dispatch on this geometry -- W4A4 needs the
    gated SwiGLU layout (CSF layers carry a load-time bound, so they can
    still take it); W4A8 needs the fused tile divisibility (I % 128,
    H % 256) besides.  Otherwise W4A16 keeps seeing the larger batches and
    must cover them.
    """
    upper = _w4a4_upper_tokens(bucket)
    if upper is None:
        return None
    is_gated = n13 == 2 * i
    thresholds = []
    t4 = envs.SGLANG_SM12X_W4A4_PREFILL_MIN_TOKENS.get()
    if t4 > 0 and is_gated:
        thresholds.append(t4)
    t8 = envs.SGLANG_SM12X_W4A8_PREFILL_MIN_TOKENS.get()
    if t8 > 0 and is_gated and i % 128 == 0 and h % 256 == 0:
        thresholds.append(t8)
    if thresholds:
        largest = _map_to_bucket(max(min(thresholds) - 1, 1), upper)
        upper = min(upper, max(bucket, largest))
    return upper


def _w4a16_workspace(
    bucket: int,
    h: int,
    i: int,
    n13: int,
    e: int,
    topk: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """One shared scratch region per geometry, sized for the largest bucket.

    The FP32 partial + int32 counter + BF16 staging scratch is linear in the
    token count, and graph capture walks the whole bucket ladder once, so a
    per-bucket ``allocate_workspace`` pins one scratch set per captured size
    (~220 KB per captured token on the 4..4096 ladder, 6L/16E geometry).
    Every bucket instead views a prefix of one max-bucket buffer: per-layer
    sequential execution means no two launches share it concurrently, the
    kernels' self-clean-on-exit contract keeps counters zeroed between
    launches, and FP32 partials are fully overwritten before being read, so
    sharing is exactly as safe as per-bucket reuse. Address stability comes
    from allocating once and never resizing, like the W4A4 arena.
    """
    from sglang.kernels.ops.moe import sm12x_nvfp4_w4a16_moe as kmod

    dtypes = (torch.float32, torch.int32, torch.bfloat16)

    def _sizes(tokens: int):
        entry = kmod._entry(tokens, h, i, n13, e, topk, torch.device(device))
        return entry[0], entry[2]

    def _bytes(sizes):
        return sum(
            (n * d.itemsize + _ARENA_ALIGN - 1) // _ARENA_ALIGN * _ARENA_ALIGN
            for n, d in zip(sizes, dtypes)
        )

    try:
        persistent, sizes = _sizes(bucket)
        need = _bytes(sizes)
    except (ImportError, AttributeError, TypeError, RuntimeError, ValueError) as exc:
        logger.debug("sm12x W4A16 workspace sizing failed, falling back: %s", exc)
        persistent, sizes, need = False, None, 0
    key = (h, i, n13, e, topk, device)
    # The persistent arm's counters are atomic dispensers that must start
    # zeroed; every bucket's arena view begins at offset 0 and the FP32
    # span grows with T, so a larger bucket's partials would land in a
    # smaller bucket's counter region.  Keep dedicated buffers there.
    if sizes is not None and not persistent:
        arena = _W4A16_ARENAS.get(key)
        if arena is None:
            upper = _w4a16_upper_tokens(bucket, h, i, n13)
            if upper is not None and upper >= bucket:
                try:
                    up_persistent, up_sizes = _sizes(upper)
                    cap = need if up_persistent else _bytes(up_sizes)
                except (
                    ImportError,
                    AttributeError,
                    TypeError,
                    RuntimeError,
                    ValueError,
                ) as exc:
                    logger.debug("sm12x W4A16 arena upper sizing failed: %s", exc)
                    cap = need
                if cap >= need:
                    # Zeros once: matches allocate_workspace's per-buffer
                    # torch.zeros; kernels restore counters to zero on exit.
                    arena = torch.zeros(
                        cap + _ARENA_SLACK, dtype=torch.uint8, device=device
                    )
                    _W4A16_ARENAS[key] = arena
        if arena is not None and arena.numel() >= need:
            ws = []
            off = 0
            for n, dtype in zip(sizes, dtypes):
                nbytes = (
                    (n * dtype.itemsize + _ARENA_ALIGN - 1)
                    // _ARENA_ALIGN
                    * _ARENA_ALIGN
                )
                ws.append(arena[off : off + n * dtype.itemsize].view(dtype))
                off += nbytes
            return ws
    return allocate_workspace(
        num_tokens=bucket,
        hidden_size=h,
        intermediate_size=i,
        num_experts=e,
        top_k=topk,
        is_gated=n13 == 2 * i,
        device=device,
    )


def _workspace(
    bucket: int,
    h: int,
    i: int,
    n13: int,
    e: int,
    topk: int,
    device: torch.device,
    w4a4: bool = False,
    w4a8: bool = False,
) -> list[torch.Tensor] | dict[str, torch.Tensor]:
    key = (bucket, h, i, n13, e, topk, device, w4a4, w4a8)
    ws = _WORKSPACE_CACHE.get(key)
    if ws is None:
        if w4a8:
            from sglang.kernels.ops.moe.sm12x_nvfp4_w4a8_moe import (
                allocate_workspace as allocate_workspace_w4a8,
            )

            ws = allocate_workspace_w4a8(bucket, h, i, e, topk, device)
        elif w4a4:
            ws = _w4a4_workspace(bucket, h, i, n13, e, topk, device)
        else:
            ws = _w4a16_workspace(bucket, h, i, n13, e, topk, device)
        _WORKSPACE_CACHE[key] = ws
    return ws


def _hybrid_buckets(max_num_tokens: int) -> tuple[int, ...]:
    """Bucket ladder mirroring flashinfer's hybrid policy: multiples of 4 up
    to 128, of 8 to 256, steps of 256 to 2048, steps of 512 to 4096, powers
    of 2 beyond. The fine low end keeps decode token counts (batch x draft
    tokens, e.g. 6 x 4 = 24) from padding up a whole octave."""
    buckets = []
    buckets += range(4, min(max_num_tokens, 128) + 1, 4)
    buckets += range(136, min(max_num_tokens, 256) + 1, 8)
    m = 1
    while m <= min(max_num_tokens, 256):
        buckets.append(m)
        m *= 2
    for start, end, step in ((256, 2048, 256), (2048, 4096, 512)):
        m = start + step
        while m <= min(max_num_tokens, end):
            buckets.append(m)
            m += step
    m = 8192
    while m <= max_num_tokens:
        buckets.append(m)
        m *= 2
    if not buckets or buckets[-1] != max_num_tokens:
        buckets.append(max_num_tokens)
    return tuple(sorted(set(buckets)))


def _map_to_bucket(num_tokens: int, max_num_tokens: int) -> int:
    for b in _hybrid_buckets(max_num_tokens):
        if num_tokens <= b:
            return b
    # Above the ladder cap the kernel compiles per *exact* token count, and
    # each new count costs a ~13 s cute.compile (prefill batches never repeat
    # a count, so an unpadded exact-size launch stalls every batch). Round up
    # to the next power of two instead: the compile set stays bounded (one
    # compile per octave) at the cost of <=2x padding on oversized batches.
    if num_tokens > 2 * 16384:
        # Power-of-two rounding would more than double the (already huge)
        # fp32 workspace; align to 8192 so padding stays bounded.
        return -(-num_tokens // 8192) * 8192
    return 1 << (num_tokens - 1).bit_length()


def _run_sm12x_mxfp6(hidden, topk_ids, topk_weights, quant_info):
    """MXFP6 arm: Triton grouped kernels, exact token count (no bucketing).

    Shared experts must already run outside the kernel (asserted upstream)."""
    from sglang.kernels.ops.moe.sm12x_mxfp6_moe import run_moe_mxfp6

    w2_sf = quant_info.mxfp6_w2[1]
    inter = w2_sf.shape[1] * 32
    min_prefill = envs.SGLANG_SM12X_MXFP6_W6A8_PREFILL_MIN_TOKENS.get()
    # W6A8 (FP8 activations, block-scaled MMA) beats W6A16 at *every* size on
    # real L46 weights (44 us vs 128 us per layer at M=1, 153 us vs 350 us at
    # M=4); the old "W6A16 wins below ~256 tokens" note came from a harness
    # with undersized weight planes.  W6A16 now only serves as an explicit
    # accuracy fallback: set the threshold above the decode batch size.
    prefill = min_prefill <= 0 or hidden.shape[0] >= min_prefill
    out = run_moe_mxfp6(
        hidden,
        topk_ids.to(torch.int32),
        topk_weights,
        quant_info.mxfp6_w13,
        quant_info.mxfp6_w2,
        inter=inter,
        prefill=prefill,
        mxfp8_act=envs.SGLANG_SM12X_MXFP6_USE_MXFP8_ACT.get(),
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    return StandardCombineInput(hidden_states=out)


def _pad_rows(x: torch.Tensor, rows: int, dtype: torch.dtype, pad_value: float):
    """Cast to ``dtype`` and pad to ``rows`` total rows along dim 0."""
    if x.shape[0] == rows:
        return x if x.dtype == dtype else x.to(dtype)
    out = torch.full((rows, *x.shape[1:]), pad_value, dtype=dtype, device=x.device)
    out[: x.shape[0]] = x.to(dtype)
    return out


_W4A8_FPCACHE: dict[tuple, tuple] = {}


def fp8_cache_stacks(mode: str):
    """Parse SGLANG_SM12X_W4A8_FPCACHE_MODE (shared by both sm12x runner
    arms): returns the stacks to pre-decode, or None for cache-off.
    Unknown values RAISE -- a typo must not silently pick the most
    VRAM-expensive option (3*E*I*H bytes per MoE layer)."""
    m = mode.strip().lower()
    if m in ("", "0", "off", "none"):
        return None
    if m == "w13":
        return ("w13",)
    if m == "both":
        return ("w13", "w2")
    raise ValueError(
        f"SGLANG_SM12X_W4A8_FPCACHE_MODE: unrecognized value {mode!r} "
        '(expected "off", "w13" or "both")'
    )


def _w4a8_fp8_cache(quant_info, npair: int, e: int):
    """FP8 weight cache for the W4A8 arm (sm12x_nvfp4_w4a8_moe.build_fp8_cache):
    bit-identical pre-decoded weights that remove the in-loop FP4 decode.
    Only pays off once tokens-per-expert clears the kernel-side gate
    (kernel constant _FPCACHE_MIN_TPE, default 64); below it the doubled
    streamed bytes cost more than the decode they remove, so don't build.
    Building allocates, so a miss during graph capture returns None."""
    from sglang.kernels.ops.moe.sm12x_nvfp4_w4a8_moe import (
        _FPCACHE_MIN_TPE,
        build_fp8_cache,
    )

    if quant_info.csf13 is not None:
        # CSF layers carry the shared expansion scratch as their *_sf: a
        # per-pointer cache key would alias across layers. Skip the cache.
        return None

    stacks = fp8_cache_stacks(envs.SGLANG_SM12X_W4A8_FPCACHE_MODE.get())
    if stacks is None:
        return None
    if npair < _FPCACHE_MIN_TPE * e:
        return None
    key = (quant_info.w13.data_ptr(), quant_info.w2.data_ptr(), stacks)
    hit = _W4A8_FPCACHE.get(key)
    if hit is None and torch.cuda.is_current_stream_capturing():
        return None
    if hit is None:
        cache = build_fp8_cache(
            quant_info.w13,
            quant_info.w13_sf,
            quant_info.w2,
            quant_info.w2_sf,
            sf_swizzled=True,
            stacks=stacks,
        )
        # (src_w13, src_w2, fp8_w13, fp8_w2): the source refs pin the storage
        # the data_ptr key refers to, so a key hit always means "same tensors".
        hit = (quant_info.w13, quant_info.w2, cache)
        _W4A8_FPCACHE[key] = hit
        logger.info(
            "sm12x_nvfp4_bf16 W4A8 arm: built FP8 weight cache (%.2f GB)",
            sum(t.numel() for t in cache if t is not None) / 1e9,
        )
    return hit[2]


@register_fused_func("none", "sm12x_nvfp4_bf16")
def fused_experts_none_to_sm12x_nvfp4_bf16(
    dispatch_output: StandardDispatchOutput,
    quant_info: Sm12xNvfp4W4A16MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    assert isinstance(quant_info, Sm12xNvfp4W4A16MoeQuantInfo), (
        f"Unexpected quant_info type for sm12x_nvfp4_bf16: {type(quant_info)}"
    )
    cfg = runner_config
    if cfg.num_fused_shared_experts:
        raise NotImplementedError(
            "sm12x_nvfp4_bf16 expects shared experts to run outside the kernel."
        )
    if cfg.apply_router_weight_on_input:
        raise NotImplementedError(
            "apply_router_weight_on_input is not supported by sm12x_nvfp4_bf16."
        )

    hidden = dispatch_output.hidden_states
    if dispatch_output.hidden_states_scale is not None:
        raise NotImplementedError(
            "sm12x_nvfp4_bf16 expects unquantized BF16 activations."
        )
    if hidden.dtype != torch.bfloat16:
        raise NotImplementedError(
            f"sm12x_nvfp4_bf16 requires BF16 activations, got {hidden.dtype}."
        )

    topk_output = dispatch_output.topk_output
    topk_weights = topk_output.topk_weights
    topk_ids = topk_output.topk_ids

    t, h = hidden.shape
    if quant_info.mxfp6_w13 is not None:
        return _run_sm12x_mxfp6(hidden, topk_ids, topk_weights, quant_info)
    e, n13, _ = quant_info.w13.shape
    i = quant_info.w2.shape[2] * 2
    topk = topk_ids.shape[1]
    max_tokens = max(1, envs.SGLANG_SM12X_W4A16_MOE_MAX_TOKENS.get())

    w4a4_min = envs.SGLANG_SM12X_W4A4_PREFILL_MIN_TOKENS.get()
    # Large batches (typically prefill chunks) go through the W4A4 sibling
    # kernel, ~1.4x faster than W4A16 here, at the cost of quantizing
    # activations to NVFP4.  CSF layers may take this arm only with the
    # load-time bound (quant_info.w4a4_cs): _cs_tensor would key its cache
    # on the scale data-pointer and dequantize every expert once, but
    # under CSF the scales are the shared arena holding only this batch's
    # routed experts.  GEMM scale reads themselves are tile-wise.
    use_w4a4 = (
        w4a4_min > 0
        and quant_info.a13_gs is not None
        and (quant_info.csf13 is None or quant_info.w4a4_cs is not None)
        and t >= w4a4_min
    )
    # W4A8 sibling arm (sm12x_nvfp4_w4a8_moe Triton kernel on the canonical
    # swizzled payload): FP8-e4m3 activations, ~3x faster than W4A16 at
    # prefill sizes with ~3x lower error than W4A4, so it takes precedence
    # when both arms are enabled. Needs the tile divisibility of the fused
    # kernels (I % 128, H % 256); shapes outside that keep W4A4/W4A16.
    w4a8_min = envs.SGLANG_SM12X_W4A8_PREFILL_MIN_TOKENS.get()
    use_w4a8 = (
        w4a8_min > 0
        and t >= w4a8_min
        and i % 128 == 0
        and h % 256 == 0
        and n13 == 2 * i  # SwiGLU gate|up layout
    )
    # Only the W4A16 arm can read CSF scales in-register (its GEMMs decode the
    # base/delta/exception planes per scale pair), which removes the whole
    # expansion preamble; every other arm needs the arena materialized.  The
    # persistent escape hatch (k_fused, BM == 1 only) reads the arena too, so
    # when enabled it keeps the preamble rather than losing the hatch.
    csf_in_gemm = (
        quant_info.csf13 is not None
        and not use_w4a4
        and not use_w4a8
        and not envs.SGLANG_SM12X_W4A16_PERSISTENT.get()
    )
    if quant_info.csf13 is not None and not csf_in_gemm:
        # CSF weight storage: restore this layer's routed-expert scales into
        # the shared swizzled scratch before any arm reads w13_sf / w2_sf.
        # Capture-safe (device-only reads), so decode graphs replay it.
        # The route mask depends only on topk_ids + expert count, identical
        # for both projections -- build once per launch, not per bundle, and
        # only when the masked per-expert grid beats expanding per routed
        # slot (decode batches take the routed-slot path inside
        # expand_csf_scales instead; see csf_nvfp4._use_direct_ids).
        from sglang.srt.layers.moe.csf_nvfp4 import (
            _use_direct_ids,
            build_route_mask,
            expand_csf_scales,
        )

        n_experts = quant_info.w13_sf.shape[0]
        mask = (
            None
            if _use_direct_ids(topk_ids.view(-1), n_experts)
            else build_route_mask(topk_ids, n_experts)
        )
        expand_csf_scales(quant_info.csf13, topk_ids, quant_info.w13_sf, mask)
        expand_csf_scales(quant_info.csf2, topk_ids, quant_info.w2_sf, mask)
    if use_w4a8:
        from sglang.kernels.ops.moe.sm12x_nvfp4_w4a8_moe import run_moe_w4a8

        bucket = t if t > max_tokens else _map_to_bucket(t, max_tokens)
        if bucket != t:
            ids = _pad_rows(topk_ids, bucket, torch.int32, float(e))
            weights = _pad_rows(topk_weights, bucket, torch.float32, 0.0)
            x = _pad_rows(hidden, bucket, torch.bfloat16, 0.0)
        else:
            ids = topk_ids.to(torch.int32)
            weights = topk_weights.to(torch.float32)
            x = hidden
        # Keep the align histogram in range: padded/offload ids (>= E) carry
        # zero router weight, so clamping them to e-1 changes no output value
        # (the sid-keyed partials they write are exact zeros).
        ids = ids.clamp(min=-1, max=e - 1)
        ws = _workspace(bucket, h, i, n13, e, topk, hidden.device, w4a8=True)
        out = run_moe_w4a8(
            x,
            ids,
            weights,
            quant_info.w13,
            quant_info.w13_sf,
            quant_info.w13_gs,
            quant_info.w2,
            quant_info.w2_sf,
            quant_info.w2_gs,
            workspace=ws,
            fp8_cache=_w4a8_fp8_cache(quant_info, bucket * topk, e),
            sf_swizzled=True,
        )
        return StandardCombineInput(hidden_states=out[:t])

    if t > max_tokens:
        # Above the ladder cap (e.g. an oversized prefill chunk): run at the
        # exact token count rather than padding further.
        bucket = t
    else:
        bucket = _map_to_bucket(t, max_tokens)
    if bucket != t:
        ids = _pad_rows(topk_ids, bucket, torch.int32, float(e))
        weights = _pad_rows(topk_weights, bucket, torch.float32, 0.0)
        x = _pad_rows(hidden, bucket, torch.bfloat16, 0.0)
    else:
        ids = topk_ids.to(torch.int32)
        weights = topk_weights.to(torch.float32)
        x = hidden

    # Every row up to ``bucket`` is written: slots with an out-of-range expert
    # id contribute exact zero, so padding rows come out zero.
    out = torch.empty((bucket, h), dtype=torch.bfloat16, device=hidden.device)
    if use_w4a4:
        kmod = _w4a4_kernels()
        run_moe_w4a4 = kmod.run_moe_w4a4

        workspace = _workspace(bucket, h, i, n13, e, topk, hidden.device, w4a4=True)
        run_moe_w4a4(
            x,
            ids,
            weights,
            quant_info.w13,
            quant_info.w13_sf,
            quant_info.w13_gs,
            quant_info.w2,
            quant_info.w2_sf,
            quant_info.w2_gs,
            quant_info.a13_gs,
            quant_info.a2_gs,
            out,
            workspace=workspace,
            cs=quant_info.w4a4_cs,
        )
    else:
        workspace = _workspace(bucket, h, i, n13, e, topk, hidden.device)
        run_moe_w4a16(
            x,
            ids,
            weights,
            quant_info.w13,
            quant_info.w13_sf,
            quant_info.w13_gs,
            quant_info.w2,
            quant_info.w2_sf,
            quant_info.w2_gs,
            out,
            workspace=workspace,
            csf13=quant_info.csf13 if csf_in_gemm else None,
            csf2=quant_info.csf2 if csf_in_gemm else None,
        )
    return StandardCombineInput(hidden_states=out[:t])
