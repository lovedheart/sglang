"""SM12x NVFP4 W4A8 (FP8-activation) fused MoE runner.

Structural twin of ``sm12x_nvfp4_bf16`` (same weight payload, same bucket
ladder and padded-launch / cached-workspace pattern), but the activation
path is per-token dynamic FP8 (E4M3) instead of BF16: weights stay FP4-packed
and are decoded to FP8 inside the grouped GEMMs. Accuracy sits between the
W4A16 arm (exact math) and the W4A4 arm (~0.16 activation error) at FP8 GEMM
throughput.

Backed by the Triton port in
``sglang.kernels.ops.moe.sm12x_nvfp4_w4a8_moe``, whose sid-indexed partial +
fixed-order combine finalize is numerically deterministic and CUDA-graph
replay safe (bit-exact across repeats); the tile/fused config adapts to the
token count per call.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.base import MoeQuantInfo, register_fused_func
from sglang.srt.layers.moe.moe_runner.sm12x_nvfp4_bf16 import (
    _map_to_bucket,
    _pad_rows,
)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

logger = logging.getLogger(__name__)

# bucket -> {key: workspace dict}, mirroring sm12x_nvfp4_bf16._WORKSPACE_CACHE.
_WORKSPACE_CACHE: dict[tuple, dict] = {}

# Opt-in pre-decoded FP8 weight cache (2x FP4 weight bytes, bit-identical
# math; ~1.2-1.4x faster GEMMs because the FP4 decode leaves the k-loop).
# Mode = SGLANG_SM12X_W4A8_FPCACHE_MODE ("both" default; "w13" caches
# gate|up only; "off" keeps the in-loop decode) -- shared with the bf16
# runner. run_moe_w4a8 additionally gates the cache by tokens-per-expert
# (kernel constant _FPCACHE_MIN_TPE=64), so small-batch calls stay on the
# fused decode path; large-batch calls (T>=4096 at E=512/topk=10) measure
# ~1.3-1.7x faster GEMMs.
_FPCACHE_MODE = envs.SGLANG_SM12X_W4A8_FPCACHE_MODE.get().strip().lower()
_FPCACHE_OFF = _FPCACHE_MODE == "off"
_FPCACHE_STACKS = ("w13",) if _FPCACHE_MODE == "w13" else ("w13", "w2")
_FPCACHE_BY_WEIGHT: dict[tuple, tuple] = {}


def _fp8_cache(quant_info):
    key = (quant_info.w13.data_ptr(), quant_info.w2.data_ptr(), _FPCACHE_STACKS)
    hit = _FPCACHE_BY_WEIGHT.get(key)
    if hit is None and torch.cuda.is_current_stream_capturing():
        return None  # never allocate the cache inside graph capture
    if hit is None:
        from sglang.kernels.ops.moe.sm12x_nvfp4_w4a8_moe import build_fp8_cache

        cache = build_fp8_cache(
            quant_info.w13,
            quant_info.w13_sf,
            quant_info.w2,
            quant_info.w2_sf,
            sf_swizzled=True,
            stacks=_FPCACHE_STACKS,
        )
        # Source refs pin the storage the data_ptr key names, so a key hit
        # always refers to the same live weight tensors.
        hit = (quant_info.w13, quant_info.w2, cache)
        _FPCACHE_BY_WEIGHT[key] = hit
        logger.info(
            "sm12x_nvfp4_w4a8: built FP8 weight cache (%.2f GB)",
            sum(t.numel() for t in cache if t is not None) / 1e9,
        )
    return hit[2]


@dataclass
class Sm12xNvfp4W4A8MoeQuantInfo(MoeQuantInfo):
    """Canonical NVFP4 weight payload (same storage as the W4A16 runner).

    No activation-scale fields: FP8 activation scales are dynamic per token.
    ``w13_gs`` may be [E] or [E, 2] (separate gate/up global scales).
    """

    w13: torch.Tensor  # uint8 [E, 2I, H/2], [gate; up] rows
    w13_sf: torch.Tensor  # fp8 [E, pad128(2I), H/16], 128x4-swizzled
    # (torchao swizzle_blockscale); run_moe_w4a8(sf_swizzled=True) addresses it
    w13_gs: torch.Tensor  # f32 [E] or [E, 2]
    w2: torch.Tensor  # uint8 [E, H, I/2]
    w2_sf: torch.Tensor  # fp8 [E, pad128(H), I/16], swizzled
    w2_gs: torch.Tensor  # f32 [E]


def _workspace(bucket: int, h: int, i: int, e: int, topk: int, device) -> dict:
    from sglang.kernels.ops.moe.sm12x_nvfp4_w4a8_moe import allocate_workspace

    key = (bucket, h, i, e, topk, device)
    ws = _WORKSPACE_CACHE.get(key)
    if ws is None:
        ws = allocate_workspace(
            num_tokens=bucket,
            hidden_size=h,
            intermediate_size=i,
            num_experts=e,
            top_k=topk,
            device=device,
        )
        _WORKSPACE_CACHE[key] = ws
    return ws


@register_fused_func("none", "sm12x_nvfp4_w4a8")
def fused_experts_none_to_sm12x_nvfp4_w4a8(
    dispatch_output,
    quant_info: Sm12xNvfp4W4A8MoeQuantInfo,
    runner_config,
) -> StandardCombineInput:
    from sglang.kernels.ops.moe.sm12x_nvfp4_w4a8_moe import run_moe_w4a8
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    assert isinstance(quant_info, Sm12xNvfp4W4A8MoeQuantInfo), (
        f"Unexpected quant_info type for sm12x_nvfp4_w4a8: {type(quant_info)}"
    )
    cfg = runner_config
    if cfg.num_fused_shared_experts:
        raise NotImplementedError(
            "sm12x_nvfp4_w4a8 expects shared experts to run outside the kernel."
        )
    if cfg.apply_router_weight_on_input:
        raise NotImplementedError(
            "apply_router_weight_on_input is not supported by sm12x_nvfp4_w4a8."
        )
    hidden = dispatch_output.hidden_states
    if dispatch_output.hidden_states_scale is not None:
        raise NotImplementedError(
            "sm12x_nvfp4_w4a8 expects unquantized BF16 activations."
        )

    topk_output = dispatch_output.topk_output
    topk_ids, topk_weights = topk_output.topk_ids, topk_output.topk_weights

    t, h = hidden.shape
    e, two_i, _ = quant_info.w13.shape
    i = quant_info.w2.shape[2] * 2
    topk = topk_ids.shape[1]
    max_tokens = max(1, envs.SGLANG_SM12X_W4A16_MOE_MAX_TOKENS.get())

    # Same bucket ladder as the W4A16 runner: round up to a bounded compile/
    # workspace set; oversized batches run at their exact (aligned) size.
    bucket = t if t > max_tokens else _map_to_bucket(t, max_tokens)
    if bucket != t:
        ids = _pad_rows(topk_ids, bucket, torch.int32, e)
        weights = _pad_rows(topk_weights, bucket, torch.float32, 0.0)
        x = _pad_rows(hidden, bucket, torch.bfloat16, 0.0)
    else:
        ids = topk_ids.to(torch.int32)
        weights = topk_weights.to(torch.float32)
        x = hidden

    # Keep the align histogram in range: padded/expert-offload ids (>= E) get
    # zero router weight, so routing them to expert E-1 adds no output.
    ids = ids.clamp(min=-1, max=e - 1)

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
        workspace=_workspace(bucket, h, i, e, topk, hidden.device),
        fp8_cache=None if _FPCACHE_OFF else _fp8_cache(quant_info),
        sf_swizzled=True,
    )
    return StandardCombineInput(hidden_states=out[:t])
