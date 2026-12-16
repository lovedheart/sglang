"""SM12x W5A8 (MXFP5 = E2M2 5-bit + ue8m0 weight, e4m3 activation) fused MoE runner.

Drives the QMMA cubin pair built offline from ``~/gemm_dev/w5/w5a8.cu`` (entries
``w5a8_gemm`` dense / ``w5a8_gemm_grouped`` grouped; loaded by
``sglang.kernels.ops.moe.sm12x_w5a8_moe``). Contract: the router output is
sorted expert-major into a padded row stream (16 rows per tile), both GEMMs
consume the same sorted stream and tile map, the router weight rides in gemm2's
activation scale (its output is linear in that scale), and combine gathers the
per-slot results back and sums the top-k in slot order (no atomics, so repeats
of one batch are bit-identical).

Measured on RTX PRO 6000 (w5/RESULTS.md P2a/P2d, CUDA-graph timing): decode
gemm1 M1 N1280 K2560 4.26 us, gemm2 M1 N2560 K640 3.51 us; grouped T60
(bs60 x topk10 uniform routing) gemm1 849 us / gemm2 326 us with KS=1. The
split-K rule differs per path: grouped fill is per-expert-tile and already
saturated, so KS=1 (KS4 costs 11-27% there); dense uses split-K for small M.

Activation quantization is plain e4m3 per-1x128 amax/448 (no global scale, no
calibration constants in the checkpoint); weight ue8m0 scales are consumed
exactly as 2^(e8-127) in the kernel's fp32 flush.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    register_fused_func,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )


@dataclass
class Sm12xW5A8MoeQuantInfo(MoeQuantInfo):
    """Weight payload for the W5A8 fused MoE kernels.

    ``w13`` rows are [gate; up] (gate first); E2M2 codes packed 8 codes / 5
    bytes along K (row bytes 5K/8, a multiple of 16B for supported shapes:
    K%128==0 and 5K/8%16==0). ``*_e8`` are the uint8 ue8m0 (bias-127) block
    scales on a 32x32 grid, encoded with ceil(amax/6) so no code ever clips.
    """

    w13: torch.Tensor  # uint8 [E, 2I, 5H/8]
    w13_e8: torch.Tensor  # uint8 [E, 2I/32, H/32]
    w2: torch.Tensor  # uint8 [E, H, 5I/8]
    w2_e8: torch.Tensor  # uint8 [E, H/32, I/32]


# Payload geometries already prewarmed, per CUDA device: (device index, w13
# shape, w2 shape, top_k). Heterogeneous MoE models arm layers of different
# shapes; each pays its own (small) first-launch cost once.
_PREWARMED: set[tuple] = set()


def prewarm_sm12x_w5a8(layer: torch.nn.Module) -> None:
    """Pay the W5A8 first-launch costs at arm time, not on the first request.

    The first fused call in a process builds the JIT host wrapper around the
    embedded cubin (``load_jit``, nvcc-cached on disk), runs
    ``cuModuleLoadData``, and Triton-compiles the four activation kernels;
    together that is multi-second on a cold cache and it lands inside the
    first prefill. This runs one 1-token forward over the layer's freshly
    created (unfilled) payload -- zeros with ue8m0 scale 1.0 -- so the
    compilations and the module load happen during weight setup and the
    garbage never escapes (the loader/requant overwrites the payload before
    any real forward reads it).

    Never raises: a cubin that cannot load here will raise with the
    authoritative message from :func:`_module` on the first real forward.
    """
    w13 = layer.w13_weight
    if w13.device.type != "cuda":
        return  # meta-device construction or CPU test: nothing to JIT
    topk = layer.moe_runner_config.top_k
    if topk < 1:
        return
    key = (w13.device.index, tuple(w13.shape), tuple(layer.w2_weight.shape), topk)
    if key in _PREWARMED:
        return
    from sglang.kernels.ops.moe.sm12x_w5a8_moe import is_sm12x_w5a8_available

    if not is_sm12x_w5a8_available():
        return  # first real forward reports the actual reason
    try:
        h = layer.w2_weight.shape[1]
        cfg = layer.moe_runner_config
        quant_info = Sm12xW5A8MoeQuantInfo(
            w13=w13,
            w13_e8=layer.w13_weight_scale_e8,
            w2=layer.w2_weight,
            w2_e8=layer.w2_weight_scale_e8,
        )
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatchOutput,
        )
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        dispatch = StandardDispatchOutput(
            hidden_states=torch.zeros(1, h, dtype=torch.bfloat16, device=w13.device),
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=torch.ones(
                    1, topk, dtype=torch.float32, device=w13.device
                ),
                topk_ids=torch.zeros(1, topk, dtype=torch.int32, device=w13.device),
                router_logits=None,
            ),
        )
        fused_experts_none_to_sm12x_w5a8(dispatch, quant_info, cfg)
        torch.cuda.synchronize(w13.device)
    except Exception:  # noqa: BLE001 - warm-up only; forward re-raises for real
        logger.warning(
            "sm12x_mxfp5 prewarm failed (forward will retry the path)", exc_info=True
        )
        return
    _PREWARMED.add(key)


@register_fused_func("none", "sm12x_mxfp5")
def fused_experts_none_to_sm12x_w5a8(
    dispatch_output: StandardDispatchOutput,
    quant_info: Sm12xW5A8MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    from sglang.kernels.ops.moe.sm12x_w5a8_moe import (
        act_quant_scatter,
        silu_mul_quant,
        w5a8_combine,
        w5a8_group_prep,
        w5a8_moe_grouped,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    cfg = runner_config
    if cfg.num_fused_shared_experts:
        raise NotImplementedError(
            "sm12x_mxfp5 expects shared experts to run outside the kernel."
        )
    if cfg.apply_router_weight_on_input or cfg.no_combine:
        raise NotImplementedError(
            "sm12x_mxfp5 supports plain silu-gated SwiGLU with combine only."
        )
    for flag, name in (
        (cfg.gemm1_alpha, "gemm1_alpha"),
        (cfg.gemm1_beta, "gemm1_beta"),
        (cfg.gemm1_clamp_limit, "gemm1_clamp_limit"),
        (cfg.swiglu_limit, "swiglu_limit"),
    ):
        if flag is not None:
            raise NotImplementedError(f"sm12x_mxfp5 does not support {name}.")

    hidden = dispatch_output.hidden_states
    if hidden.dtype != torch.bfloat16:
        raise NotImplementedError(
            f"sm12x_mxfp5 requires BF16 activations, got {hidden.dtype}."
        )
    topk_output = dispatch_output.topk_output
    topk_ids, topk_weights = topk_output.topk_ids, topk_output.topk_weights
    if cfg.routed_scaling_factor is not None:
        topk_weights = topk_weights * cfg.routed_scaling_factor

    e, n13, _ = quant_info.w13.shape
    i = n13 // 2
    t, h = hidden.shape
    topk = topk_ids.shape[1]
    dev = hidden.device

    plan = w5a8_group_prep(topk_ids, topk_weights, e)
    tpad = plan.row_count
    if tpad >= 1 << 16:
        raise NotImplementedError(
            f"padded row count {tpad} exceeds the 16-bit row0 field of the "
            f"tile map; chunk the batch (topk {topk} x {t} tokens)."
        )
    # slot -> sorted row, in flat (token, k) order; the combine reuses it.
    # GEMM1 on the expert-sorted stream: quantize each token row and write it
    # straight into its sorted row, so the GEMM reads contiguous bucket-padded A
    # (one physical row per (token,k) slot) with no separate gather. c1 is
    # uninitialized: rows of a spare tile keep the allocator's bytes, and rows
    # inside a tile are written but only become meaningful once silu_mul_quant's
    # valid mask zeroes them (measured: gemm1 zeroes the intra-tile padding rows
    # itself, so the mask is what makes the activation payload depend on real
    # data alone, not on what a CUDA-graph pool happened to hold). Zeroing c1
    # instead costs a [tpad, 2I] bf16 fill per layer: the two fills together are
    # 70.9 us at T=1024 on a PRO 6000 (135 MiB, uniform routing; the ReMe decode
    # table has the per-size curve), against 0.27 us for the same empty pairs.
    a_buf, as_buf = act_quant_scatter(hidden, plan.slot_row, tpad, topk)

    c1 = torch.empty(tpad, n13, dtype=torch.bfloat16, device=dev)
    # KS=1: the kernel never touches WSP/CNT then (ops contract).
    w5a8_moe_grouped(
        a_buf,
        quant_info.w13,
        c1,
        as_buf,
        quant_info.w13_e8,
        plan.map,
        n13,
        h,
        None,
        None,
        1,
    )

    # SwiGLU, the e4m3 requant and the router weight in one launch over the
    # sorted stream. The weight rides gemm2's activation scale rather than the
    # combine: the GEMM output is linear in a_s, so weighting here costs one
    # multiply per (row, group) instead of an elementwise multiply over an
    # [n, H] fp32 temporary. Padding rows carry weight 0, so they stay inert.
    a2_u8, a2_s = silu_mul_quant(c1, plan.sorted_weights, i, valid=plan.valid_rows)
    # Same argument one stage down: the combine reads only rows a slot claims,
    # so gemm2's padding rows and spare-tile rows are never looked at.
    c2 = torch.empty(tpad, h, dtype=torch.bfloat16, device=dev)
    w5a8_moe_grouped(
        a2_u8,
        quant_info.w2,
        c2,
        a2_s,
        quant_info.w2_e8,
        plan.map,
        h,
        i,
        None,
        None,
        1,
    )

    # Sum each slot's row in fixed slot order: accumulating into the token rows
    # with index_add_ instead would make the result depend on atomic arrival
    # order, so identical inputs would not repeat bit-for-bit. The order is this
    # kernel's own (one thread walking k); torch's sum(1, dtype=float32) uses no
    # such fixed order, so the two agree on same-scale operands and differ by
    # ~1 ulp on a few cancelling ones -- see TestCombine.
    out = w5a8_combine(c2, plan.slot_row, topk)
    return StandardCombineInput(hidden_states=out)
