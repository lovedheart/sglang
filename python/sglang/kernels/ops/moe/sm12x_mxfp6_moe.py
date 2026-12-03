"""SM12x MXFP6-e2m3 grouped MoE GEMMs (Triton), used by the sm12x_nvfp4_bf16
runner's MXFP6 arm.

Weights are MXFP6: OCP e2m3 magnitudes with a UE8M0 (pow-2) scale per 1x32,
stored as 3 byte-planes of the packed 4-codes-per-3-bytes stream (plane r
holds byte 3j+r of quad j) so every weight load is an aligned power-of-2 run.

Two grouped kernels share one alignment layout:
  - decode  (W6A16): BF16 activations, weights dequantized in-register via a
    64-entry signed LUT, bf16 tl.dot.
  - prefill (W6A8): BF16 activations quantized to FP8-e4m3 per 1x128 with
    FP32 scales; e2m3 codes map exactly into e4m3 (value subset), so the dot
    runs at FP8 rate via tl.dot_scaled and the SM120 block_scale MMA applies
    the weight UE8M0 scales in hardware (only the FP32 act scale flushes,
    once per 1x128 chunk).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

FP6_MAX = 7.5

_TABLES: dict[tuple, torch.Tensor] = {}


def _fp6_magnitudes() -> torch.Tensor:
    # OCP MX E2M3: 2 exp bits (no inf/nan), bias 1, 3 mantissa bits, max 7.5
    mags = []
    for e in range(4):
        for m in range(8):
            frac = (m / 8.0) if e == 0 else (1.0 + m / 8.0)
            mags.append(frac * 2.0 ** max(e - 1, 0))
    return torch.tensor(mags, dtype=torch.float32)


def _table(device: torch.device, kind: str) -> torch.Tensor:
    # torch.device("cuda") != torch.device("cuda:0"); key on the index instead
    key = (str(device), kind)
    t = _TABLES.get(key)
    if t is None:
        mags = _fp6_magnitudes()
        if kind == "f32":
            t = torch.cat([mags, -mags]).to(device)
        else:
            both = torch.cat(
                [mags.to(torch.float8_e4m3fn), (-mags).to(torch.float8_e4m3fn)]
            )
            t = both.view(torch.uint8).to(device)  # e2m3 values are exact in e4m3
        _TABLES[key] = t
    return t


# ===== Quantization (offline / weight-load time) =====


@torch.no_grad()
def quantize_mxfp6(
    w: torch.Tensor, chunk_rows: int = 8192
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """[R, K] float weights -> 3 packed-code planes [R, K//4] uint8 and
    UE8M0 scales [R, K//32] uint8 (byte = exponent + 127)."""
    assert w.shape[1] % 128 == 0 and w.shape[0] % 4 == 0
    dev = w.device
    mags = _fp6_magnitudes().to(dev)
    r, k = w.shape
    planes = [torch.empty((r, k // 4), dtype=torch.uint8, device=dev) for _ in range(3)]
    scales = torch.empty((r, k // 32), dtype=torch.uint8, device=dev)
    for r0 in range(0, r, chunk_rows):
        w32 = w[r0 : r0 + chunk_rows].to(torch.float32)
        nr = w32.shape[0]
        wb = w32.reshape(nr, k // 32, 32)
        amax = wb.abs().amax(-1, keepdim=True)
        e = torch.ceil(torch.log2(amax.clamp(min=1e-30) / FP6_MAX)).clamp(-127, 127)
        q = (wb / torch.exp2(e)).clamp(-FP6_MAX, FP6_MAX)
        a = q.abs()
        idx = torch.bucketize(a, mags)
        idx_lo = (idx - 1).clamp(0, 31)
        lo, hi = mags[idx_lo], mags[idx.clamp(0, 31)]
        code = torch.where(a - lo <= hi - a, idx_lo, idx).clamp(0, 31).to(torch.uint8)
        code = (code | (q < 0).to(torch.uint8) << 5).reshape(nr, k)
        c = code.reshape(nr, k // 4, 4).to(torch.int16)
        planes[0][r0 : r0 + nr] = (c[..., 0] | (c[..., 1] << 6)).to(torch.uint8)
        planes[1][r0 : r0 + nr] = ((c[..., 1] >> 2) | (c[..., 2] << 4)).to(torch.uint8)
        planes[2][r0 : r0 + nr] = ((c[..., 2] >> 4) | (c[..., 3] << 2)).to(torch.uint8)
        scales[r0 : r0 + nr] = (e + 127).byte().squeeze(-1)
    return planes, scales


# ===== Routing alignment (device-only, so launches are CUDA-graph safe) =====


@triton.jit
def _moe_align_kernel(
    IDS,  # [n] int32 expert ids per slot
    CNT,  # [EB] int32 histogram (zeroed by caller)
    CNT2,  # [EB] int32 per-expert fill counters (zeroed by caller)
    SCR,  # [2*EB] int32 scratch: blk_start | inclusive csum_blk
    TOK,  # [cap] int32 out: slot ids, sentinel cap (pre-filled by caller)
    EXPID,  # [max_blocks] int32 out: expert of each block
    NPP,  # [1] int32 out: num_tokens_post_padded
    n,
    E,
    max_blocks,
    BM: tl.constexpr,
    EB: tl.constexpr,
    LOG_E: tl.constexpr,
    CHUNK: tl.constexpr,
):
    # One CTA owns everything: E and the block prefix sums fit in registers,
    # and at decode sizes the torch-op version cost ~34 us per MoE call in
    # ~15 tiny launches -- more than either GEMM at T <= 4.
    offs0 = tl.arange(0, CHUNK)
    eb = tl.arange(0, EB)
    for i0 in range(0, n, CHUNK):
        m = i0 + offs0 < n
        idx = tl.load(IDS + i0 + offs0, mask=m, other=0)
        tl.atomic_add(CNT + idx, 1, mask=m)
    tl.debug_barrier()
    cnt = tl.load(CNT + eb, mask=eb < E, other=0)
    blocks = tl.where(eb < E, (cnt + BM - 1) // BM, 0)
    csum_blk = tl.cumsum(blocks)  # inclusive
    blk_start = csum_blk - blocks  # exclusive
    tl.store(SCR + eb, blk_start, mask=eb < E)
    tl.store(SCR + E + eb, csum_blk, mask=eb < E)
    tl.store(NPP, tl.max(csum_blk) * BM)
    tl.debug_barrier()
    # expert_ids[b] = first e with csum_blk[e] > b (binary search on L1)
    for b0 in range(0, max_blocks, CHUNK):
        bs = b0 + offs0
        lo = tl.zeros((CHUNK,), dtype=tl.int32)
        hi = tl.full((CHUNK,), E, dtype=tl.int32)
        for _ in tl.static_range(LOG_E):
            # clamp: lo==hi==E (bs past the last block) would index SCR[E+E]
            # past the scratch; such blocks are gated out by npp anyway
            mid = tl.minimum((lo + hi) // 2, E - 1)
            go_right = tl.load(SCR + E + mid) <= bs
            lo = tl.where(go_right, mid + 1, lo)
            hi = tl.where(go_right, hi, mid)
        tl.store(EXPID + bs, tl.minimum(lo, E - 1), mask=bs < max_blocks)
    # Scatter slots to their (block, row); the fill counter's non-deterministic
    # intra-expert order is invisible to the GEMM: every output row is
    # computed from its own slot row, so y[slot] is identical bit-for-bit.
    for i0 in range(0, n, CHUNK):
        m = i0 + offs0 < n
        idx = tl.load(IDS + i0 + offs0, mask=m, other=0)
        r = tl.atomic_add(CNT2 + idx, 1, mask=m)
        blk = tl.load(SCR + idx, mask=m, other=0) + r // BM
        tl.store(TOK + blk * BM + r % BM, i0 + offs0, mask=m)


def _moe_align_fused(
    ids: torch.Tensor, num_experts: int, block_m: int, n: int, cap: int, max_blocks: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    eb = triton.next_power_of_2(num_experts)
    # one zeroed scratch for both counters (a single memset launch); the
    # sentinel fill rides torch.full's vectorized init
    z = torch.zeros(2 * eb, dtype=torch.int32, device=ids.device)
    scr = torch.empty(2 * eb, dtype=torch.int32, device=ids.device)
    sorted_slot_ids = torch.full((cap,), cap, dtype=torch.int32, device=ids.device)
    expert_ids = torch.empty(max_blocks, dtype=torch.int32, device=ids.device)
    npp = torch.empty(1, dtype=torch.int32, device=ids.device)
    _moe_align_kernel[(1,)](
        ids,
        z,
        z[eb:],
        scr,
        sorted_slot_ids,
        expert_ids,
        npp,
        n,
        num_experts,
        max_blocks,
        BM=block_m,
        EB=eb,
        LOG_E=eb.bit_length(),
        CHUNK=2048,
        num_warps=8,
    )
    return sorted_slot_ids, expert_ids, npp, max_blocks


def _moe_align_torch(
    ids: torch.Tensor, num_experts: int, block_m: int, cap: int, max_blocks: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    # The multi-kernel torch pipeline is ~flat ~250-270 us on full 8192-token
    # prefill batches (its elementwise/sort work is bandwidth-efficient),
    # where the single-CTA fused kernel serializes to ~380 us. Keep it for
    # large n; the fused kernel wins below (6 us vs 50 us at decode sizes).
    n = ids.numel()
    device = ids.device
    # scatter_add instead of bincount: bincount stages a CPU scalar during
    # capture and aborts the CUDA graph
    cnt = torch.zeros(num_experts, dtype=torch.int32, device=device)
    cnt.scatter_add_(
        0, ids.to(torch.int64), torch.ones(n, dtype=torch.int32, device=device)
    )
    blocks = (cnt + block_m - 1) // block_m
    csum_cnt = torch.cumsum(cnt, 0)
    expert_start = csum_cnt - cnt
    blk_start = torch.cumsum(blocks, 0) - blocks
    csum_blk = torch.cumsum(blocks, 0)

    order = torch.argsort(ids, stable=True).to(torch.int32)  # slot ids by expert
    row = torch.arange(n, dtype=torch.int32, device=device)
    e_slot = torch.searchsorted(csum_cnt, row, right=True).clamp(max=num_experts - 1)
    row_in_expert = row - expert_start[e_slot]
    dst = (
        blk_start[e_slot] + row_in_expert // block_m
    ) * block_m + row_in_expert % block_m
    sorted_slot_ids = torch.full((cap,), cap, dtype=torch.int32, device=device)
    sorted_slot_ids.scatter_(0, dst, order)

    block_of = torch.arange(max_blocks, dtype=torch.int32, device=device)
    expert_ids = (
        torch.searchsorted(csum_blk, block_of, right=True)
        .clamp(max=num_experts - 1)
        .to(torch.int32)
    )
    npp = (csum_blk[-1] * block_m).to(torch.int32).reshape(1)
    return sorted_slot_ids, expert_ids, npp, max_blocks


# 65536 slots == 6554 tokens at top-10: decode, CUDA-graph batches, and
# chunked-prefill tails take the fused kernel; only full-size prefill chunks
# take the torch pipeline (measured crossover ~6k tokens, 4090: 207 vs 272 us).
_FUSED_ALIGN_MAX_SLOTS = 65536


def moe_align(
    topk_ids: torch.Tensor, num_experts: int, block_m: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """topk_ids [T, topk] int (all entries valid; padding slots are not
    supported -- the fused path launches at the exact token count).
    Returns (sorted_slot_ids [cap] int32 holding original slot ids, sentinel
    = cap; expert_ids [max_blocks] int32; num_tokens_post_padded int32[1];
    max_blocks). All ops are device-only so CUDA-graph capture succeeds."""
    ids = topk_ids.reshape(-1).to(torch.int32)
    n = ids.numel()
    # Only experts with count > 0 open blocks, and at most min(E, n) experts
    # can be touched, so padded rows never exceed n + min(E, n) * (block_m - 1).
    # The old cap (n + E * (block_m - 1)) was 6x the true bound for decode
    # batches and launched thousands of counter-check-only CTAs per GEMM.
    cap = n + min(num_experts, n) * (block_m - 1)
    max_blocks = (cap + block_m - 1) // block_m
    if n <= _FUSED_ALIGN_MAX_SLOTS:
        return _moe_align_fused(ids, num_experts, block_m, n, cap, max_blocks)
    return _moe_align_torch(ids, num_experts, block_m, cap, max_blocks)


# ===== Activation quantization for the W6A8 arm =====


@triton.jit
def _act_quant_fp8_kernel(X, Q, S, K: tl.constexpr, GB: tl.constexpr):
    row = tl.program_id(0)
    kb = tl.program_id(1)
    x = tl.load(X + row.to(tl.int64) * K + kb * GB + tl.arange(0, GB)).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), 0), 1e-12)
    s = amax / 448.0
    tl.store(S + row * (K // GB) + kb, s)
    tl.store(
        Q + row.to(tl.int64) * K + kb * GB + tl.arange(0, GB),
        (x / s).to(Q.dtype.element_ty),
    )


def act_quant_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r, k = x.shape
    q = torch.empty((r, k), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((r, k // 128), dtype=torch.float32, device=x.device)
    _act_quant_fp8_kernel[(r, k // 128)](x, q, s, K=k, GB=128)
    return q, s


@triton.jit
def _act_quant_mxfp8_kernel(
    X, Q, S, K: tl.constexpr, GB: tl.constexpr, NG: tl.constexpr
):
    # GB payload columns per CTA holding NG 1x32 scale groups; 32-wide CTAs
    # quadruple the launch grid at prefill sizes for no benefit.
    row = tl.program_id(0)
    kb = tl.program_id(1)
    off = row.to(tl.int64) * K + kb * GB + tl.arange(0, GB)
    x = tl.load(X + off).to(tl.float32)
    xg = tl.reshape(x, (NG, 32))
    amax = tl.maximum(tl.max(tl.abs(xg), 1), 1e-30)
    e = tl.clamp(tl.ceil(tl.log2(amax / 448.0)), -127.0, 127.0)
    tl.store(S + row * (K // 32) + kb * NG + tl.arange(0, NG), (e + 127.0).to(tl.uint8))
    tl.store(
        Q + off, tl.reshape(xg / tl.exp2(e)[:, None], (GB,)).to(Q.dtype.element_ty)
    )


def act_quant_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """OCP MX recipe: e4m3 payload + UE8M0 (power-of-two) scale per 1x32.
    The scale byte rides tl.dot_scaled's lhs block-scale slot, so the GEMM
    needs no manual FP32 flush and BK can widen to the load pipeline."""
    r, k = x.shape
    assert k % 128 == 0, "k must be a multiple of the 4-group CTA width"
    q = torch.empty((r, k), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((r, k // 32), dtype=torch.uint8, device=x.device)
    _act_quant_mxfp8_kernel[(r, k // 128)](x, q, s, K=k, GB=128, NG=4)
    return q, s


# ===== Grouped GEMM kernels =====
# Grid is fixed at max_blocks * cdiv(N, BN); blocks at or past
# num_tokens_post_padded exit on the device counter.
#
# Y rows are indexed by the ORIGINAL slot id (token * topk + k), so the
# combine step is a plain reshape/sum with no gather.


@triton.jit
def _w6a16_body(
    A,
    P0,
    P1,
    P2,
    WS,
    TABLE,
    Y,
    TOK,
    EXP,
    NPP,
    NSLOTS,
    stride_am,
    stride_ym,
    N,
    K,
    NG,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    AK_DIV: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    npp = tl.load(NPP)
    if pid_m * BM >= npp:
        return
    eid = tl.load(EXP + pid_m)
    offs_id = pid_m * BM + tl.arange(0, BM)
    offs_token = tl.load(TOK + offs_id)
    # TOK holds original slot ids; rows in each expert's partial last block
    # keep the sentinel, so validity is a slot-space test, not offs_id < npp
    valid = offs_token < NSLOTS
    # invalid rows read row 0 so pipelined cp.async never dereferences the
    # sentinel; their stores are masked off
    tok_c = tl.where(valid, offs_token, 0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    a_ptrs = (
        A
        + (tok_c // AK_DIV)[:, None].to(tl.int64) * stride_am
        + tl.arange(0, BK)[None, :]
    )
    b_row = (eid.to(tl.int64) * N + offs_n)[:, None] * (K // 4)
    qc = tl.arange(0, BK // 4)[None, :]
    p0p = P0 + b_row + qc
    p1p = P1 + b_row + qc
    p2p = P2 + b_row + qc
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(a_ptrs, mask=valid[:, None], other=0.0)
        w3 = (
            tl.load(p0p).to(tl.uint32)
            | (tl.load(p1p).to(tl.uint32) << 8)
            | (tl.load(p2p).to(tl.uint32) << 16)
        )
        v0 = w3 & 63
        v1 = (w3 >> 6) & 63
        v2 = (w3 >> 12) & 63
        v3 = w3 >> 18
        # join nests inner-dim-major, so this interleaves back to v0..v3 order
        codes = tl.reshape(tl.join(tl.join(v0, v2), tl.join(v1, v3)), (BN, BK)).to(
            tl.int32
        )
        mag = tl.load(TABLE + (codes & 63))
        kg = (k0 + tl.arange(0, BK)) // 32
        sbyte = tl.load(WS + (eid * N + offs_n[:, None]) * NG + kg[None, :])
        b = (mag * tl.exp2(sbyte.to(tl.float32) - 127.0)).to(tl.bfloat16)
        acc += tl.dot(a, b.T)
        a_ptrs += BK
        p0p += BK // 4
        p1p += BK // 4
        p2p += BK // 4
    y_ptrs = Y + offs_token[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=valid[:, None])


@triton.jit
def _w6a8_body(
    AQ,
    AS,  # FP32 act scales per 1x128 (legacy arm; unused when MX8)
    A_SC,  # u8 act UE8M0 scales per 1x32; all-127 == identity on legacy
    P0,
    P1,
    P2,
    WS,
    TABLE8,
    Y,
    TOK,
    EXP,
    NPP,
    NSLOTS,
    stride_am,
    stride_ym,
    N,
    K,
    NG,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    AK_DIV: tl.constexpr,
    MX8: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    npp = tl.load(NPP)
    if pid_m * BM >= npp:
        return
    eid = tl.load(EXP + pid_m)
    offs_id = pid_m * BM + tl.arange(0, BM)
    offs_token = tl.load(TOK + offs_id)
    valid = offs_token < NSLOTS
    tok_c = tl.where(valid, offs_token, 0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    arow = tok_c // AK_DIV
    a_ptrs = AQ + arow[:, None].to(tl.int64) * stride_am + tl.arange(0, BK)[None, :]
    as_ptrs = AS + arow * (K // 128)
    b_row = (eid.to(tl.int64) * N + offs_n)[:, None] * (K // 4)
    qc = tl.arange(0, BK // 4)[None, :]
    p0p = P0 + b_row + qc
    p1p = P1 + b_row + qc
    p2p = P2 + b_row + qc
    sk = tl.arange(0, BK // 32)[None, :]
    ws_ptrs = WS + (eid * N + offs_n[:, None]) * NG + sk
    asc_ptrs = A_SC + arow[:, None] * (K // 32) + sk
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    # Weight UE8M0 scales ride the mma.sync kind::mxf8f6f4.block_scale operand
    # (SM120 hardware, free).  Legacy arm: A_SC is all-127 identity and the
    # FP32 act scale flushes once per 1x128 chunk.  MX8 arm: A_SC carries the
    # UE8M0 act scales per 1x32 in the same HW slot, so no flush is needed
    # and BK only widens the load pipeline.
    for k0 in range(0, K, BK):
        w3 = (
            tl.load(p0p).to(tl.uint32)
            | (tl.load(p1p).to(tl.uint32) << 8)
            | (tl.load(p2p).to(tl.uint32) << 16)
        )
        v0 = w3 & 63
        v1 = (w3 >> 6) & 63
        v2 = (w3 >> 12) & 63
        v3 = w3 >> 18
        codes = tl.reshape(tl.join(tl.join(v0, v2), tl.join(v1, v3)), (BN, BK)).to(
            tl.int32
        )
        b8 = tl.load(TABLE8 + (codes & 63))
        a = tl.load(a_ptrs, mask=valid[:, None], other=0.0)
        part = tl.dot_scaled(
            a, tl.load(asc_ptrs + k0 // 32), "e4m3", b8.T, tl.load(ws_ptrs), "e4m3"
        )
        if MX8:
            acc += part
        else:
            asc = tl.load(as_ptrs + k0 // 128)
            acc += part * asc[:, None]
        a_ptrs += BK
        p0p += BK // 4
        p1p += BK // 4
        p2p += BK // 4
        ws_ptrs += BK // 32
    y_ptrs = Y + offs_token[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=valid[:, None])


# ===== Entry points =====

CFG_W6A16 = (16, 64, 64, 8, 3)  # BM, BN, BK, warps, stages (sweep winner)
CFG_W6A8 = (64, 64, 128, 4, 2)  # BM, BN, BK, warps, stages (sweep winner)
# Decode-shaped batches touch few experts, so small tiles keep every SM busy
# with less padding (1.12-1.18x at T=1..4 on real Qwen3.8 L47 weights; the
# large tiles only win from ~48 tokens up where they amortize better).
CFG_W6A8_DECODE = (32, 32, 128, 4, 2)
# MX8 act arm (UE8M0 act scales in the HW slot, no flush): BK is free up to
# the smem budget, so gemm1 runs BK=512 decode / BK=256 prefill (the legacy
# BK=128 pays 4 flush-FMAs per chunk at 47.6% DRAM; BK=512 hits 77.6%).
CFG_W6A8_MX8 = (64, 64, 256, 4, 2)
CFG_W6A8_MX8_DECODE = (32, 32, 512, 4, 2)


def _ones_scale(rows: int, k: int, device: torch.device) -> torch.Tensor:
    # lhs scale operand for tl.dot_scaled: UE8M0 byte 127 == 2**0 (identity);
    # the weight side carries the real scales through the hardware MMA
    return torch.full((rows, k // 32), 127, dtype=torch.uint8, device=device)


def _swiglu(y13: torch.Tensor, inter: int) -> torch.Tensor:
    return F.silu(y13[:, :inter].float()) * y13[:, inter : 2 * inter].float()


def run_moe_mxfp6(
    x: torch.Tensor,  # [T, H] bf16
    topk_ids: torch.Tensor,  # [T, topk] int32
    topk_weights: torch.Tensor,  # [T, topk] fp32
    w13: tuple[list[torch.Tensor], torch.Tensor],  # (planes, scales) for [E*2I, H]
    w2: tuple[list[torch.Tensor], torch.Tensor],  # (planes, scales) for [E*H, I]
    inter: int,
    prefill: bool = False,
    mxfp8_act: bool = False,
    cfg1=None,
    cfg2=None,
) -> torch.Tensor:
    """Grouped MXFP6 MoE: gemm1 -> swiglu -> gemm2 -> weighted topk sum.

    ``prefill=False`` runs W6A16 (BF16 activations); ``True`` runs W6A8
    (FP8-e4m3 activations).  ``mxfp8_act=True`` selects the MX activation
    recipe (UE8M0 1x32 scales in the MMA slot, wide BK); ``False`` keeps the
    legacy FP32 1x128 flush."""
    t, h = x.shape
    topk = topk_ids.shape[1]
    dev = x.device
    if cfg1 is None:
        if prefill:
            if mxfp8_act:
                cfg1 = CFG_W6A8_MX8_DECODE if t <= 32 else CFG_W6A8_MX8
            else:
                cfg1 = CFG_W6A8_DECODE if t <= 32 else CFG_W6A8
        else:
            cfg1 = CFG_W6A16
    if cfg2 is None:
        # gemm2 has K=inter=640, so BK must stay at 128 even on the MX8 arm.
        cfg2 = (CFG_W6A8_DECODE if t <= 32 else CFG_W6A8) if prefill else cfg1
    assert h % cfg1[2] == 0 and inter % cfg2[2] == 0, "BK must divide the gemm K"
    if prefill and not mxfp8_act:
        # The legacy flush applies one FP32 scale per flush, so BK may not
        # exceed the 1x128 scale group.
        assert cfg1[2] <= 128 and cfg2[2] <= 128, "legacy arm is capped at BK=128"
    bm = max(cfg1[0], cfg2[0])
    num_experts = w13[1].shape[0] // (2 * inter)
    tok, exp, npp, max_blocks = moe_align(topk_ids, num_experts, bm)
    slots = t * topk
    y13 = torch.empty((slots, 2 * inter), dtype=torch.bfloat16, device=dev)
    if prefill:
        if mxfp8_act:
            xq, x8 = act_quant_mxfp8(x)
            xs = x8  # AS is compile-time dead when MX8
            x_asc = x8
        else:
            xq, xs = act_quant_fp8(x)
            x_asc = _ones_scale(xq.shape[0], h, dev)
        _w6a8_body[(max_blocks * triton.cdiv(2 * inter, cfg1[1]),)](
            xq,
            xs,
            x_asc,
            *w13[0],
            w13[1],
            _table(dev, "f8"),
            y13,
            tok,
            exp,
            npp,
            slots,
            xq.stride(0),
            y13.stride(0),
            2 * inter,
            h,
            h // 32,
            BM=cfg1[0],
            BN=cfg1[1],
            BK=cfg1[2],
            AK_DIV=topk,
            MX8=mxfp8_act,
            num_warps=cfg1[3],
            num_stages=cfg1[4],
        )
        a2 = _swiglu(y13, inter).to(torch.bfloat16)
        if mxfp8_act:
            a2q, a28 = act_quant_mxfp8(a2)
            a2s = a28
            a2_asc = a28
        else:
            a2q, a2s = act_quant_fp8(a2)
            a2_asc = _ones_scale(a2q.shape[0], inter, dev)
        y2 = torch.empty((slots, h), dtype=torch.bfloat16, device=dev)
        _w6a8_body[(max_blocks * triton.cdiv(h, cfg2[1]),)](
            a2q,
            a2s,
            a2_asc,
            *w2[0],
            w2[1],
            _table(dev, "f8"),
            y2,
            tok,
            exp,
            npp,
            slots,
            a2q.stride(0),
            y2.stride(0),
            h,
            inter,
            inter // 32,
            BM=cfg2[0],
            BN=cfg2[1],
            BK=cfg2[2],
            AK_DIV=1,
            MX8=mxfp8_act,
            num_warps=cfg2[3],
            num_stages=cfg2[4],
        )
    else:
        _w6a16_body[(max_blocks * triton.cdiv(2 * inter, cfg1[1]),)](
            x,
            *w13[0],
            w13[1],
            _table(dev, "f32"),
            y13,
            tok,
            exp,
            npp,
            slots,
            x.stride(0),
            y13.stride(0),
            2 * inter,
            h,
            h // 32,
            BM=cfg1[0],
            BN=cfg1[1],
            BK=cfg1[2],
            AK_DIV=topk,
            num_warps=cfg1[3],
            num_stages=cfg1[4],
        )
        a2 = _swiglu(y13, inter).to(torch.bfloat16)
        y2 = torch.empty((slots, h), dtype=torch.bfloat16, device=dev)
        _w6a16_body[(max_blocks * triton.cdiv(h, cfg2[1]),)](
            a2,
            *w2[0],
            w2[1],
            _table(dev, "f32"),
            y2,
            tok,
            exp,
            npp,
            slots,
            a2.stride(0),
            y2.stride(0),
            h,
            inter,
            inter // 32,
            BM=cfg2[0],
            BN=cfg2[1],
            BK=cfg2[2],
            AK_DIV=1,
            num_warps=cfg2[3],
            num_stages=cfg2[4],
        )
    out = (y2.view(t, topk, h).float() * topk_weights.float().unsqueeze(-1)).sum(1)
    return out.to(x.dtype)
