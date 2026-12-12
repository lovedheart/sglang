# Fused GDN chunk state-scan + output kernel (DeltaFlow-style: state and
# intermediates never leave the compute tile).
#
# Fuses `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` (chunk_delta_h.py) and
# `chunk_fwd_kernel_o` (chunk_o.py) into one persistent-per-(seq,head,v-slice)
# scan: h lives in FP32 registers across chunks, v_new is consumed in-register
# for both the intra-chunk output and the state update, and only `o` (plus the
# pool/track epilogues) touches HBM. This removes the per-chunk h buffer and
# v_new write+read round-trip measured at ~805 MB per 16k tokens (32 heads,
# dk=dv=128) — see digest/tasks/deltaflow-fwd-h-fusion-nsys-1211.md.
#
# Scope: GDN only (the scalar chunk-local `g` is required; no per-channel gk,
# no USE_EXP2), K <= 256 on the blockdim64 pattern, BT = CHUNK_SIZE = 64.
# Numerics note: verified bitwise identical to the 4-kernel path on the tested
# Qwen GDN shapes (o, in-place pool, fp32 track; single/partial/varlen). The
# only theoretical divergence is the fp32 accumulation order inside the
# 64-wide dot tiles; it never materialized on sm_120 (o/pool/track relL2 0.00,
# see test/registered/kernels/ops/attention/test_gdn_fused_ho.py). The track
# snapshot is the accepted decision point: one fp32 rounding where the old
# mode-2 tracker double-rounded through the bf16 pool.
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.op import exp, safe_exp
from sglang.srt.environ import envs


def gdn_fused_ho_enabled() -> bool:
    """Env gate for the fused h+o path (off by default until the P4 server
    acceptance lands). BV/NW/NS tune the fused tile; BV=128 needs 8 warps."""
    return envs.SGLANG_GDN_FUSED_HO.get()


def gdn_fused_ho_supported(device: torch.device) -> bool:
    """Gate plus platform check for the fused scan. The kernel is Triton/CUDA:
    on Intel XPU the reference path swaps in vendor kernels, and the CPU/NPU
    kernels report supports_track_state_snapshot=False, so the flag must never
    route those devices here. ROCm reports device.type 'cuda' too, but the
    bit-exactness and perf verification covers NVIDIA only -- keep HIP off."""
    return (
        gdn_fused_ho_enabled() and device.type == "cuda" and torch.version.hip is None
    )


def gdn_fused_ho_config():
    bv = envs.SGLANG_GDN_FUSED_HO_BV.get()
    nw = envs.SGLANG_GDN_FUSED_HO_NW.get()
    ns = envs.SGLANG_GDN_FUSED_HO_NS.get()
    # BV sizes tl.arange/tl.dot tiles (power-of-two, >=16); NW/NS go straight
    # to the Triton launcher. Fail at config read with a named error instead
    # of an opaque Triton compile/launch abort mid-prefill.
    if bv < 16 or bv & (bv - 1):
        raise ValueError(
            f"SGLANG_GDN_FUSED_HO_BV must be a power of two >= 16, got {bv}"
        )
    if nw < 1 or ns < 1:
        raise ValueError(
            f"SGLANG_GDN_FUSED_HO_NW/NS must be >= 1, got nw={nw}, ns={ns}"
        )
    return bv, nw, ns


@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_h_o_kernel(
    q,
    k,
    u,  # recomputed values [B,T,H,V]: intra-chunk output correction + state update
    w,  # erase weights [B,T,H,K]
    g,
    o,
    initial_state,
    initial_state_indices,
    stride_init_state,
    cu_seqlens,
    track_state,
    track_chunk_idx,
    stride_track_state,
    output_indices,
    scale,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    INPLACE_UPDATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    TRACK_STATE: tl.constexpr,
    HAS_OUTPUT_INDICES: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)

    # ---- state in registers: h[BV, K] as K/64 fp32 tiles (blockdim64 pattern)
    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([BV, 64], dtype=tl.float32)

    # Widen before the products: casting afterwards only widens a wrapped int32.
    bos = bos.to(tl.int64)
    q += (bos * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    u += (bos * H + i_h) * V
    w += (bos * H + i_h) * K
    if HAS_OUTPUT_INDICES:
        o += i_h * V
    else:
        o += (bos * H + i_h) * V
    stride_v = H * V
    stride_k = Hg * K
    stride_w = H * K

    index = tl.load(initial_state_indices + i_n).to(tl.int64)
    valid_state = index >= 0
    h0 = initial_state + index * stride_init_state
    ht = initial_state + index * stride_init_state
    if USE_INITIAL_STATE:
        h0 = h0 + i_h * V * K
    if INPLACE_UPDATE:
        ht = ht + i_h * V * K

    if TRACK_STATE:
        i_track = tl.load(track_chunk_idx + i_n).to(tl.int32)
        p_track_base = track_state + i_n.to(tl.int64) * stride_track_state + i_h * V * K
    else:
        i_track = -1
        p_track_base = track_state

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K
    m_h1 = m_v[:, None] & m_k1[None, :]
    m_h2 = m_v[:, None] & m_k2[None, :]
    m_h3 = m_v[:, None] & m_k3[None, :]
    m_h4 = m_v[:, None] & m_k4[None, :]

    if USE_INITIAL_STATE and valid_state:
        p_h0_1 = h0 + o_v[:, None] * K + o_k1[None, :]
        b_h1 += tl.load(p_h0_1, mask=m_h1, other=0.0).to(tl.float32)
        if K > 64:
            p_h0_2 = h0 + o_v[:, None] * K + o_k2[None, :]
            b_h2 += tl.load(p_h0_2, mask=m_h2, other=0.0).to(tl.float32)
        if K > 128:
            p_h0_3 = h0 + o_v[:, None] * K + o_k3[None, :]
            b_h3 += tl.load(p_h0_3, mask=m_h3, other=0.0).to(tl.float32)
        if K > 192:
            p_h0_4 = h0 + o_v[:, None] * K + o_k4[None, :]
            b_h4 += tl.load(p_h0_4, mask=m_h4, other=0.0).to(tl.float32)

    o_i = tl.arange(0, BT)
    m_A = o_i[:, None] >= o_i[None, :]

    # ---- fused scan: state update + chunk output in one pass
    for i_t in range(NT):
        o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
        m_t = o_t < T

        if TRACK_STATE:
            if i_t == i_track:
                p_t1 = p_track_base + o_v[:, None] * K + o_k1[None, :]
                tl.store(p_t1, b_h1, mask=m_h1)
                if K > 64:
                    p_t2 = p_track_base + o_v[:, None] * K + o_k2[None, :]
                    tl.store(p_t2, b_h2, mask=m_h2)
                if K > 128:
                    p_t3 = p_track_base + o_v[:, None] * K + o_k3[None, :]
                    tl.store(p_t3, b_h3, mask=m_h3)
                if K > 192:
                    p_t4 = p_track_base + o_v[:, None] * K + o_k4[None, :]
                    tl.store(p_t4, b_h4, mask=m_h4)

        # v_new = U - W @ h^T   (h operand rounded to the dot dtype, from fp32
        # registers — the reference instead reads its bf16-rounded h from HBM)
        p_w = w + o_t[:, None] * stride_w + o_k1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
        if K > 64:
            p_w = w + o_t[:, None] * stride_w + o_k2[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
        if K > 128:
            p_w = w + o_t[:, None] * stride_w + o_k3[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
        if K > 192:
            p_w = w + o_t[:, None] * stride_w + o_k4[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))
        m_tv = m_t[:, None] & m_v[None, :]
        p_u = u + o_t[:, None] * stride_v + o_v[None, :]
        b_v = tl.load(p_u, mask=m_tv, other=0.0) - b_v  # raw v_new, fp32

        last_idx = min((i_t + 1) * BT, T) - 1
        # scalar g is required (asserted in the wrapper): GDN chunk-local cumsum
        b_g_last = tl.load(g + bos * H + last_idx * H + i_h)
        p_g = g + bos * H + i_h + o_t * H
        b_g = tl.load(p_g, mask=m_t, other=0.0)
        b_v_hupd = b_v * safe_exp(b_g_last - b_g)[:, None]
        b_decay = exp(b_g_last)

        # o = (Q @ h^T) * exp(g) * scale + tril(Q K^T * exp(g_i - g_j)) @ v_new
        b_o = tl.zeros([BT, BV], dtype=tl.float32)
        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        p_q = q + o_t[:, None] * stride_k + o_k1[None, :]
        b_q = tl.load(p_q, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        p_k = k + o_k1[:, None] + o_t[None, :] * stride_k
        b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_o += tl.dot(b_q, tl.trans(b_h1).to(b_q.dtype))
        b_A += tl.dot(b_q, b_k)
        if K > 64:
            p_q = q + o_t[:, None] * stride_k + o_k2[None, :]
            b_q2 = tl.load(p_q, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            p_k = k + o_k2[:, None] + o_t[None, :] * stride_k
            b_k2 = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_o += tl.dot(b_q2, tl.trans(b_h2).to(b_q2.dtype))
            b_A += tl.dot(b_q2, b_k2)
        if K > 128:
            p_q = q + o_t[:, None] * stride_k + o_k3[None, :]
            b_q3 = tl.load(p_q, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            p_k = k + o_k3[:, None] + o_t[None, :] * stride_k
            b_k3 = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_o += tl.dot(b_q3, tl.trans(b_h3).to(b_q3.dtype))
            b_A += tl.dot(b_q3, b_k3)
        if K > 192:
            p_q = q + o_t[:, None] * stride_k + o_k4[None, :]
            b_q4 = tl.load(p_q, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            p_k = k + o_k4[:, None] + o_t[None, :] * stride_k
            b_k4 = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_o += tl.dot(b_q4, tl.trans(b_h4).to(b_q4.dtype))
            b_A += tl.dot(b_q4, b_k4)

        b_o = b_o * exp(b_g)[:, None]
        b_A = b_A * safe_exp(b_g[:, None] - b_g[None, :])
        b_A = tl.where(m_A, b_A, 0)

        if HAS_OUTPUT_INDICES:
            destinations = tl.load(output_indices + bos + o_t, mask=m_t, other=0).to(
                tl.int64
            )
            p_o = o + destinations[:, None] * (H * V) + o_v[None, :]
        else:
            p_o = o + o_t[:, None] * stride_v + o_v[None, :]
        # both dots take bf16 operands exactly as chunk_fwd_o does against its
        # HBM-resident (bf16-rounded) v_new; ours rounds at use instead of at
        # a store earlier in the scan.
        b_v_bf16 = b_v.to(k.dtype.element_ty)
        b_o = b_o * scale + tl.dot(b_A.to(k.dtype.element_ty), b_v_bf16) * scale
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_tv)

        # state update: h = h * decay + K^T @ (v_new * exp(g_last - g))
        b_h1 = b_h1 * b_decay
        if K > 64:
            b_h2 = b_h2 * b_decay
        if K > 192:
            b_h4 = b_h4 * b_decay
        if K > 128:
            b_h3 = b_h3 * b_decay

        b_vh = b_v_hupd.to(k.dtype.element_ty)
        b_h1 += tl.trans(tl.dot(b_k, b_vh))
        if K > 64:
            b_h2 += tl.trans(tl.dot(b_k2, b_vh))
        if K > 128:
            b_h3 += tl.trans(tl.dot(b_k3, b_vh))
        if K > 192:
            b_h4 += tl.trans(tl.dot(b_k4, b_vh))

    # epilogue: in-place pool update (matches fwd_h semantics)
    if INPLACE_UPDATE and valid_state:
        p_ht1 = ht + o_v[:, None] * K + o_k1[None, :]
        tl.store(p_ht1, b_h1.to(p_ht1.dtype.element_ty), mask=m_h1)
        if K > 64:
            p_ht2 = ht + o_v[:, None] * K + o_k2[None, :]
            tl.store(p_ht2, b_h2.to(p_ht2.dtype.element_ty), mask=m_h2)
        if K > 128:
            p_ht3 = ht + o_v[:, None] * K + o_k3[None, :]
            tl.store(p_ht3, b_h3.to(p_ht3.dtype.element_ty), mask=m_h3)
        if K > 192:
            p_ht4 = ht + o_v[:, None] * K + o_k4[None, :]
            tl.store(p_ht4, b_h4.to(p_ht4.dtype.element_ty), mask=m_h4)


def chunk_gated_delta_rule_fwd_h_o(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: Optional[torch.LongTensor] = None,
    inplace_update: bool = True,
    out: Optional[torch.Tensor] = None,
    output_indices: Optional[torch.Tensor] = None,
    track_state: Optional[torch.Tensor] = None,
    track_chunk_idx: Optional[torch.Tensor] = None,
    bv: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """Fused replacement for chunk_gated_delta_rule_fwd_h + chunk_fwd_o.

    Returns o [B, T, H, V]. `initial_state` [N, H, V, K] is updated in place at
    the pool slots given by `initial_state_indices`. GDN path only: requires a
    scalar per-token `g` (chunk-local cumsum) and K <= 256.
    """
    B, T, Hg, K = k.shape
    H = u.shape[-2]
    V = u.shape[-1]
    BT = 64
    assert g is not None, "fused h+o targets the GDN scalar-g path only"
    assert K <= 256, "fused kernel supports K <= 256 (blockdim64 pattern)"
    assert (out is None) == (output_indices is None), (
        "out and output_indices must be supplied together"
    )
    assert (track_state is None) == (track_chunk_idx is None), (
        "track_state and track_chunk_idx must be passed together"
    )
    if track_state is not None:
        # The caller rounds once to the pool dtype; a narrower buffer would
        # silently double-round the snapshot.
        assert track_state.dtype == torch.float32, (
            f"track_state must be fp32, got {track_state.dtype}"
        )

    # One program per (v-tile, seq, head) and the kernel derives NT per program
    # (from cu_seqlens when varlen, from T otherwise), so no chunk table is needed.
    N = B if cu_seqlens is None else len(cu_seqlens) - 1

    # Match chunk_fwd_o's zeros-fill (chunk_o.py:276): rows past the last
    # sequence belong to no program (captured-bucket tails), and the extend
    # contract is that they stay zero — an empty buffer would leak stale
    # allocator/graph-pool bytes, possibly NaN, into activations.
    o = torch.zeros_like(u) if out is None else out

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), N * H)

    chunk_gated_delta_rule_fwd_h_o_kernel[grid](
        q=q,
        k=k,
        u=u,
        w=w,
        g=g,
        o=o,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        stride_init_state=(initial_state.stride(0) if initial_state is not None else 0),
        cu_seqlens=cu_seqlens,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
        stride_track_state=(track_state.stride(0) if track_state is not None else 0),
        output_indices=output_indices,
        scale=scale,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BV=bv,
        USE_INITIAL_STATE=initial_state is not None,
        INPLACE_UPDATE=inplace_update,
        IS_VARLEN=cu_seqlens is not None,
        TRACK_STATE=track_state is not None,
        HAS_OUTPUT_INDICES=out is not None,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return o
