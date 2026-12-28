"""SM12x W5A8 (MXFP5 = E2M2 5-bit + ue8m0 weight, e4m3 activation) fused MoE runner.

Drives the QMMA cubin pair built offline from ``~/gemm_dev/w5/w5a8.cu`` (entries
``w5a8_gemm`` dense / ``w5a8_gemm_grouped`` grouped; loaded by
``sglang.kernels.ops.moe.sm12x_w5a8_moe``). Contract: the router output is
sorted expert-major into a padded row stream (16 rows per tile), both GEMMs
consume the same sorted stream and tile map, and combine scatters the
per-slot results back to tokens with the top-k weights.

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

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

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

_BM = 16
_E4M3_MAX = 448.0
_SENTINEL = 0xFFFFFFFF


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


def _quant_e4m3_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """e4m3 per-1x128 amax/448 quant. Zero (padding) rows quantize to zeros,
    which the kernel turns into zero outputs that combine drops."""
    m, k = x.shape
    g = x.view(m, k // 128, 128)
    s = (g.abs().amax(-1, keepdim=True) / _E4M3_MAX).clamp_(min=1e-12)
    q = (g / s).to(torch.float8_e4m3fn)
    return q.view(m, k).view(torch.uint8), s.squeeze(-1).float()


def _sorted_routing(topk_ids: torch.Tensor, num_experts: int):
    """Expert-major sort of the flat (token,k) slots, CUDA-graph-safe: every
    quantity stays on device with data-independent shapes (bounds from slot
    and expert counts only, no host reads)."""
    slots = topk_ids.numel()
    flat = topk_ids.reshape(-1).to(torch.int32)
    order = torch.argsort(flat, stable=True)
    es = flat[order]
    counts = torch.bincount(es, minlength=num_experts)
    tiles = (counts + _BM - 1) // _BM
    cum_tiles = torch.cumsum(tiles, 0)
    moff = cum_tiles * _BM - tiles * _BM  # sorted-row base per expert
    runpos = (
        torch.arange(slots, device=flat.device, dtype=torch.int32)
        - (torch.cumsum(counts, 0) - counts)[es]
    )
    row_sorted = moff[es] + runpos
    # Worst-case tile budget: every active expert wastes < 1 tile of padding.
    tiles_cap = min(num_experts, slots) + (slots + _BM - 1) // _BM
    t_idx = torch.arange(tiles_cap, device=flat.device, dtype=torch.int32)
    live = t_idx < cum_tiles[-1]
    e_tile = torch.searchsorted(cum_tiles, t_idx.to(torch.int32), right=True).clamp(
        max=num_experts - 1
    )
    t_start = t_idx - (cum_tiles - tiles)[e_tile]
    map_u32 = torch.where(
        live,
        (
            (e_tile.to(torch.int64) << 16)
            | (moff[e_tile] + t_idx * _BM - t_start * _BM).to(torch.int64)
        ).to(torch.int32),
        torch.tensor(-1, dtype=torch.int32, device=flat.device),
    ).view(torch.uint32)
    return order, row_sorted, map_u32, tiles_cap, tiles_cap * _BM


@register_fused_func("none", "sm12x_mxfp5")
def fused_experts_none_to_sm12x_w5a8(
    dispatch_output: StandardDispatchOutput,
    quant_info: Sm12xW5A8MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    from sglang.kernels.ops.moe.sm12x_w5a8_moe import w5a8_moe_grouped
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

    order, row_sorted, map_u32, tiles_cap, tpad = _sorted_routing(topk_ids, e)
    if tpad >= 1 << 16:
        raise NotImplementedError(
            f"padded row count {tpad} exceeds the 16-bit row0 field of the "
            f"tile map; chunk the batch (topk {topk} x {t} tokens)."
        )
    tok_sorted = (order // topk).to(torch.int64)
    row_sorted = row_sorted.to(torch.int64)

    # GEMM1 on the expert-sorted stream: gather rows first so the kernel reads
    # contiguous bucket-padded A (one physical row per (token,k) slot).
    a_u8, a_s = _quant_e4m3_rows(hidden.float())
    a_buf = torch.zeros(tpad, h, dtype=torch.uint8, device=dev)
    as_buf = torch.zeros(tpad, h // 128, dtype=torch.float32, device=dev)
    a_buf[row_sorted] = a_u8[tok_sorted]
    as_buf[row_sorted] = a_s[tok_sorted]

    c1 = torch.zeros(tpad, n13, dtype=torch.bfloat16, device=dev)
    # KS=1: the kernel never touches WSP/CNT then (ops contract).
    w5a8_moe_grouped(
        a_buf,
        quant_info.w13,
        c1,
        as_buf,
        quant_info.w13_e8,
        map_u32,
        n13,
        h,
        None,
        None,
        1,
    )

    inter = torch.nn.functional.silu(c1[:, :i].float()) * c1[:, i:].float()
    a2_u8, a2_s = _quant_e4m3_rows(inter)

    c2 = torch.zeros(tpad, h, dtype=torch.bfloat16, device=dev)
    w5a8_moe_grouped(
        a2_u8, quant_info.w2, c2, a2_s, quant_info.w2_e8, map_u32, h, i, None, None, 1
    )

    out = torch.zeros(t, h, dtype=torch.float32, device=dev)
    contrib = c2[row_sorted].float() * topk_weights.reshape(-1, 1)[order]
    out.index_add_(0, tok_sorted, contrib)
    return StandardCombineInput(hidden_states=out.to(torch.bfloat16))
