"""SM12x (Blackwell GeForce / RTX PRO) NVFP4 W4A16 fused MoE runner.

Wraps the vendored CuTe DSL kernel from flashinfer PR #5735
(``sglang.kernels.ops.moe.sm12x_nvfp4_w4a16_moe``): BF16 activations are fed
straight into fused NVFP4-weight-only grouped GEMMs (no activation
quantization), which is the numerics a W4A16 checkpoint is calibrated for.

Token counts are rounded up to a bounded bucket ladder (bounded
kernel-compile set); token counts above
``SGLANG_SM12X_W4A16_MOE_MAX_TOKENS`` run unpadded at their exact size.

With ``SGLANG_SM12X_W4A4_PREFILL_MIN_TOKENS`` set, batches at or above that
token count instead run flashinfer's ``moe_nvfp4_w4a4`` sibling kernel on the
same weights (NVFP4-quantized activations, faster for prefill).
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
    # Optional W4A4 prefill arm (vendored sm12x_nvfp4_w4a4_moe, sibling of the
    # vendored W4A16 kernel reading the same canonical weights). When set,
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
        from sglang.srt.server_args import get_server_args

        t = int(get_server_args().max_prefill_tokens or 0)
    except (ImportError, RuntimeError, TypeError, ValueError):
        return None
    t = max(t, int(envs.SGLANG_SM12X_W4A16_MOE_MAX_TOKENS.get()))
    return max(t, 1 << (bucket - 1).bit_length())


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
    from sglang.kernels.ops.moe.sm12x_nvfp4_w4a4_moe import (
        allocate_workspace,
    )

    shapes = None
    try:
        from sglang.kernels.ops.moe.sm12x_nvfp4_w4a4_moe import (
            _entry,
        )

        _, shapes, _ = _entry(bucket, h, i, n13, e, topk, torch.device(device))
    except (ImportError, AttributeError, TypeError, RuntimeError) as exc:
        logger.debug("W4A4 arena disabled (%s); per-bucket workspace", exc)
    if shapes is not None:
        need = _ws_bytes(shapes)
        arena = _W4A4_ARENAS.get(device)
        if arena is None:
            upper = _w4a4_upper_tokens(bucket)
            if upper is not None and upper >= bucket:
                cap = _ws_bytes(
                    _entry(upper, h, i, n13, e, topk, torch.device(device))[1]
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
            ws = allocate_workspace(
                num_tokens=bucket,
                hidden_size=h,
                intermediate_size=i,
                num_experts=e,
                top_k=topk,
                is_gated=n13 == 2 * i,
                device=device,
            )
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


# MXFP6 payload geometries already prewarmed: (device index, w13 scale shape,
# w2 scale shape, top_k, min-prefill threshold, mxfp8-act flag). The flag pair
# is part of the key because it selects a different Triton CFG.
_MXFP6_PREWARMED: set[tuple] = set()


def prewarm_sm12x_mxfp6(layer: torch.nn.Module) -> None:
    """Pay the MXFP6 arm's Triton JIT costs at weight-attach time.

    ``run_moe_mxfp6`` picks one CFG per (prefill, mxfp8_act, t<=32) branch and
    Triton compiles each CFG independently, so an unwarmed branch lands its
    compile on the first request that reaches it. This launches each branch
    the env flags make reachable -- once on a zero-filled [t, H] activation
    (the weights are the real attached payload; junk activations can only
    produce junk output, which is discarded). Like the W5A8 prewarm it never
    raises: the first real forward is still the authoritative error path.
    """
    w13 = getattr(layer, "mxfp6_w13", None)
    w2 = getattr(layer, "mxfp6_w2", None)
    if w13 is None or w2 is None:
        return
    dev = w2[1].device
    if dev.type != "cuda":
        return
    topk = layer.moe_runner_config.top_k
    if topk < 1:
        return
    min_prefill = envs.SGLANG_SM12X_MXFP6_W6A8_PREFILL_MIN_TOKENS.get()
    mxfp8_act = envs.SGLANG_SM12X_MXFP6_USE_MXFP8_ACT.get()
    key = (
        dev.index,
        tuple(w13[1].shape),
        tuple(w2[1].shape),
        topk,
        min_prefill,
        mxfp8_act,
    )
    if key in _MXFP6_PREWARMED:
        return
    from sglang.kernels.ops.moe.sm12x_mxfp6_moe import run_moe_mxfp6

    _, h, i2 = layer._sm12x_mxfp6_shapes[1]
    try:
        # Each (t, prefill) below is a pair the runner itself would choose:
        #   t=1:   decode bucket -- W6A16 if a threshold suppresses prefill
        #          at decode sizes, else the W6A8/MX8 decode CFG.
        #   t=32:  the prefill decode CFG, reachable only when 1 < min <= 32
        #          (below that, t=1 already ran this branch).
        #   t=33:  the wide-BK prefill CFG; the t<=32 test is all that
        #          distinguishes it, so 33 compiles what any larger prefill
        #          would, without allocating a min_prefill-sized activation.
        launches = [(1, min_prefill <= 1)]
        if 1 < min_prefill <= 32:
            launches.append((32, True))
        launches.append((33, True))
        for t, prefill in launches:
            run_moe_mxfp6(
                torch.zeros(t, h, dtype=torch.bfloat16, device=dev),
                torch.zeros(t, topk, dtype=torch.int32, device=dev),
                torch.ones(t, topk, dtype=torch.float32, device=dev),
                w13,
                w2,
                inter=i2 * 2,
                prefill=prefill,
                mxfp8_act=mxfp8_act,
            )
        torch.cuda.synchronize(dev)
    except Exception:  # noqa: BLE001 - warm-up only; forward re-raises for real
        logger.warning(
            "sm12x_mxfp6 prewarm failed (forward will retry the path)", exc_info=True
        )
        return
    _MXFP6_PREWARMED.add(key)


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
    # activations to NVFP4.
    use_w4a4 = w4a4_min > 0 and quant_info.a13_gs is not None and t >= w4a4_min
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
        from sglang.kernels.ops.moe.sm12x_nvfp4_w4a4_moe import (
            run_moe_w4a4,
        )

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
        )
    return StandardCombineInput(hidden_states=out[:t])
