"""SM12x NVFP4 W4A8 grouped MoE: FP4 weights decoded to FP8 in-kernel.

Five phases, mirroring the sm12x_nvfp4_bf16 runner structure:
  0. per-token dynamic FP8 quantization of the BF16 activations
  1. moe_align_block_size routing into BM-aligned expert tiles
  2. grouped GEMM1 (gate|up): fp8 activations x in-kernel-decoded fp8 weights
  3. silu*up activation + per-row dynamic FP8 requantization
  4. grouped GEMM2 (down) -> per-pair BF16 partials (sid-indexed, one writer
     per row) + a fixed-k-order FP32 combine into the token output

Scale bytes are e4m3 magnitudes whose bit 7 is a MixFP4 selector: 0 = NVFP4
e2m1 nibble, 1 = e0m3 integer nibble {0..7}. Decode runs through PRMT register
tables at ~1 instruction per weight (bit-exact vs the previous where-chain for
flag=0); the scaled product lands on fp8 with a single RTNE rounding (~0.03
rel error floor) before the fp8 tensor-core dot -- by default via the
half-domain fused path (exact in f16, see _PRMT_ASM_H2), with an fp32
multiply chain kept as SGLANG_SM12X_W4A8_H2DECODE=0 fallback.

Finalize is deterministic and CUDA-graph safe: GEMM2 writes one BF16 partial
per routed pair (sid-indexed, single writer per row) and a fixed-k-order FP32
combine reduces each token's topk partials, so repeated calls (and graph
replays) are bit-exact. For a FIXED kernel configuration (BK, fused/split
mode) results are invariant to the BM/BN/warp retuning below; BK, the fused/
split GEMM2 mode, and the FP8-cache gate change the accumulation split and can
shift results by a few ulps (each configuration is still deterministic).

Optional build_fp8_cache() pre-decodes FP4 weights to FP8 once; the GEMMs then
skip the in-loop PRMT decode (bit-identical, -19% at >=70 tokens/expert with
the H2 decode; below the 64 tpe gate it is skipped -- the doubled streamed
fp8 bytes then cost more than the H2 decode they remove).
"""

import os

import torch
import triton
import triton.language as tl

# Fused path: GEMM1 epilogue runs silu*up + per-(row,128-col) fp8 quant,
# deleting the inter buffer and _act_quant (one launch, ~166 MB less traffic at
# T4096, per-block scales are more accurate than per-row); it wins at large
# token counts, so it is picked by _select below. SGLANG_SM12X_W4A8_FUSED=0/1
# pins it off/on.
# GEMM1 intermediate dtype. bf16 default: fp8 saves ~36us but doubles the end-to-end
# quant error (silu acts on rounded gate/up), so fp8 is opt-in for stats-only paths.
_INTERDT = {"fp8": torch.float8_e4m3fn, "bf16": torch.bfloat16, "f32": torch.float32}


# Tile knobs (env-tunable for offline sweeps; numerics-neutral since the K
# reduction order is fixed). BM is shared by moe_align, both GEMMs and the act
# requant, so it stays one knob. BN/BK/warps/stages are per-GEMM.
def _cfg(name):
    v = os.environ.get(name)
    return tuple(int(x) for x in v.split(",")) if v else None


_BM_ENV = int(os.environ.get("SGLANG_SM12X_W4A8_BM", "0"))  # 0 = auto
_CFG1_ENV = _cfg("SGLANG_SM12X_W4A8_CFG1")  # GEMM1 BN,BK,warps,stages
_CFG2_ENV = _cfg("SGLANG_SM12X_W4A8_CFG2")  # GEMM2 BN,BK,warps,stages
_FUSED_ENV = os.environ.get("SGLANG_SM12X_W4A8_FUSED")
# Fused-path launch configs. GEMM1 BN stays 128 (a2 scale granularity is one
# scale per 128 out-cols); GEMM2 BN is free. Unset GEMM2 default auto-shapes
# for the cached-fp8 path (see run_moe_w4a8).
_FUSED1_ENV = _cfg("SGLANG_SM12X_W4A8_FUSED1") or (128, 8, 3)  # BK, warps, stages
_FUSED2_ENV = _cfg("SGLANG_SM12X_W4A8_FUSED2")  # BN, BK, warps, stages

# Regimes keyed by average routed tokens/expert = num_tokens*topk/E (tuned on
# RTX PRO 5090, E=512 topk=10 H=2560 I=640): at low tpe the small tile cuts
# padding waste and GEMM1 latency; at high tpe BM=64 fused wins (BM=128
# collapses at T=4096, BN=128 tiles lose on the weight-heavy GEMM2).
# Cache gate re-tuned on RTX PRO 6000 fused path WITH the H2 decode
# (T=3072 tpe=60: uncached still wins; T=3584 tpe=70: both-stacks -19%):
# H2 removed most of the decode tax, so below 64 tokens/expert the doubled
# streamed fp8 bytes cost more than the decode they remove.
_FPCACHE_MIN_TPE = float(os.environ.get("SGLANG_SM12X_W4A8_FPCACHE_MIN_TPE", "64"))
_SMALL = (32, (256, 128, 8, 3), (128, 128, 4, 3), False)
_LARGE = (64, (256, 128, 8, 3), (128, 64, 4, 2), True)
_TPE_SPLIT = 32.0


_OVERRIDE = None  # bench hook: (block_m, cfg1, cfg2, fused) pins all choices
# Half-domain fused decode (see _PRMT_ASM_H2): bit-identical by construction
# and ~1.2x faster uncached on RTX PRO 6000, so it is the default; set
# SGLANG_SM12X_W4A8_H2DECODE=0 to fall back to the f32 decode chain.
_H2_FALSY = ("0", "false", "no", "n", "off")
_H2_TRUTHY = ("1", "true", "yes", "y", "on")
_h2v = os.environ.get("SGLANG_SM12X_W4A8_H2DECODE", "").strip().lower()
if _h2v == "":
    _USE_DECODE_H2 = True
elif _h2v in _H2_FALSY or _h2v in _H2_TRUTHY:
    _USE_DECODE_H2 = _h2v not in _H2_FALSY
else:
    raise ValueError(f"SGLANG_SM12X_W4A8_H2DECODE: unrecognized value {_h2v!r}")


def _select(num_tokens, top_k, num_experts):
    """(block_m, gemm1 cfg, gemm2 cfg, fused); monotone in num_tokens so a
    bucket-cached workspace sized at the bucket always covers a smaller call."""
    if _OVERRIDE is not None:
        return _OVERRIDE
    reg = _SMALL if num_tokens * top_k <= _TPE_SPLIT * num_experts else _LARGE
    bm, cfg1, cfg2, fused = reg
    if _BM_ENV > 0:
        bm = _BM_ENV
    if _CFG1_ENV is not None:
        cfg1 = _CFG1_ENV
    if _CFG2_ENV is not None:
        cfg2 = _CFG2_ENV
    if _FUSED_ENV is not None:
        fused = _FUSED_ENV == "1"
    return bm, cfg1, cfg2, fused


from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)

_FP8 = torch.float8_e4m3fn
_ONE = None  # placeholder; set per-call below (dummy gs for non-scaled gemms)


# Deterministic finalize (replaces the old bf16 atomic-add finalize, whose
# CTA-arrival-order rounding broke bit-exact replay): GEMM2 stores one BF16
# partial per routed pair, indexed by sid, and _combine reduces each token's
# TOPK partials in fixed k-order with an FP32 accumulator. Every pair is
# written exactly once, so no atomics are needed anywhere in the kernel;
# tile-config changes cannot alter per-pair results (row-major tl.dot with a
# fixed ascending K order), so the tuning sweep below is numerics-neutral.
_COMBINE_BN = 128


@triton.jit
def _combine(
    part_ptr, ids_ptr, out_ptr, E, TOPK: tl.constexpr, N: tl.constexpr, BN: tl.constexpr
):
    """out[t] = FP32 sum of part[t*TOPK + k] over k in fixed ascending order,
    skipping pairs whose expert id is out of [0, E) (padding / non-local), so
    a reused workspace needs no memset: every in-range pair's partial row is
    rewritten by GEMM2 each launch and out-of-range rows are never read."""
    t = tl.program_id(0)
    nb = tl.program_id(1)
    cols = nb * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k in range(TOPK):
        e = tl.load(ids_ptr + t * TOPK + k)
        p = tl.load(part_ptr + (t * TOPK + k) * N + cols).to(tl.float32)
        acc += tl.where((e >= 0) & (e < E), p, 0.0)
    tl.store(out_ptr + t * N + cols, acc.to(out_ptr.dtype.element_ty))


_PRMT_TABLE_ASM = """mov.b32 ta1, 0x3C383000;
mov.b32 ta2, 0x4C484440;
mov.b32 tb1, 0x44403800;
mov.b32 tb2, 0x4E4C4A48;
"""

# Nibble-index build for one 32-bit word (input in x): byte-per-lane PRMT
# selector. Shared verbatim by both decode asm blocks so a table or mask
# edit moves BOTH paths (the committed cross-path test catches any drift
# that this sharing does not prevent).
_PRMT_NIBBLE_ASM = """shr.b32 t1, x, 4;
shr.b32 t2, x, 8;
shr.b32 t3, x, 12;
or.b32 sel, x, t1;
or.b32 t2, t2, t3;
and.b32 sel, sel, 0x00FF;
and.b32 t2, t2, 0xFF00;
or.b32 sel, sel, t2;
prmt.b32 ma, ta1, ta2, sel;
prmt.b32 mb, tb1, tb2, sel;
lop3.b32 g, ma, mb, fm, 0xD8;
"""

# MixFP4 decode: per-16-block e2m1<->e0m3 choice selected by scale-byte bit 7
# (flag=0 => plain NVFP4 e2m1, bit-identical to _e2m1). Magnitudes are PRMT.b32
# register tables of e4m3 bytes:
#   e2m1 {0,.5,1,1.5,2,3,4,6} -> 00 30 38 3C 40 44 48 4C   (ta*)
#   e0m3 {0..7}                -> 00 38 40 44 48 4A 4C 4E   (tb*)
# One PRMT per 4 bytes; lop3 0xD8 picks the table per byte; sign via SHL/AND/OR.
# PRMT nibble indices must stay <= 7 (mask 0x07070707): bit 3 triggers PRMT
# sign-extension mode. Verified bit-exact vs the where-chain on sm_120.
_PRMT_ASM = tl.constexpr(
    "\n{\n"
    ".reg .b32 ta1, ta2, tb1, tb2, x, t1, t2, t3, sel, fm, ma, mb, g;\n"
    + _PRMT_TABLE_ASM
    + "and.b32 fm, $3, 0x01010101;\n"
    "mul.lo.u32 fm, fm, 255;\n"
    "and.b32 x, $2, 0x07070707;\n" + _PRMT_NIBBLE_ASM + "shl.b32 t1, $2, 4;\n"
    "and.b32 t1, t1, 0x80808080;\n"
    "or.b32 $0, g, t1;\n"
    "shr.b32 x, $2, 4;\n"
    "and.b32 x, x, 0x07070707;\n" + _PRMT_NIBBLE_ASM + "and.b32 t1, $2, 0x80808080;\n"
    "or.b32 $1, g, t1;\n"
    "}"
)


@triton.jit
def _decode_prmt(packed, flag):
    """(lo, hi) fp8 signed magnitudes per nibble; flag picks e2m1 vs e0m3."""
    return tl.inline_asm_elementwise(
        asm=_PRMT_ASM,
        constraints="=r,=r,r,r",
        args=[packed, flag],
        dtype=(tl.float8e4nv, tl.float8e4nv),
        is_pure=True,
        pack=4,
    )


# Fused decode+scale in the f16 domain. The e2m1/e0m3 magnitudes (significand
# <= 3 bits; e0m3 reaches 7) times an e4m3 scale (<= 4 bits) is exact in f16
# (product uses <= 7 significand bits, range [2^-10, 3136] within f16
# normals), so
# mul.rn.f16x2 introduces no rounding and cvt.rn.satfinite.e4m3x2.f16x2 is
# the same single RTNE rounding the fp32 path performs -- bit-identical by
# construction, while skipping the fp8->fp32->mul->fp32->fp8 chain and its
# wide f32 register tensors (the decode tax ncu profiles as the ALU-bound
# majority of the uncached kernels). sfbyte carries the raw scale byte:
# bit 7 selects the e0m3 table (mixfp4), bits 6:0 are the e4m3 scale.
_PRMT_ASM_H2 = tl.constexpr(
    "\n{\n"
    ".reg .b32 ta1, ta2, tb1, tb2, x, t1, t2, t3, sel, fm, ma, mb, g;\n"
    ".reg .b32 mlo0, mlo1, mhi0, mhi1, sv0, sv1, h0, h1, h2, h3;\n"
    ".reg .b16 e0, e1, sf0, sf1, p0, p1, p2, p3;\n"
    + _PRMT_TABLE_ASM
    + "and.b32 fm, $3, 0x80808080;\n"
    "shr.b32 fm, fm, 7;\n"
    "mul.lo.u32 fm, fm, 255;\n"
    "and.b32 x, $2, 0x07070707;\n" + _PRMT_NIBBLE_ASM + "shl.b32 t1, $2, 4;\n"
    "and.b32 t1, t1, 0x80808080;\n"
    "or.b32 g, g, t1;\n"
    "mov.b32 {e0, e1}, g;\n"
    "cvt.rn.f16x2.e4m3x2 mlo0, e0;\n"
    "cvt.rn.f16x2.e4m3x2 mlo1, e1;\n"
    "shr.b32 x, $2, 4;\n"
    "and.b32 x, x, 0x07070707;\n" + _PRMT_NIBBLE_ASM + "and.b32 t1, $2, 0x80808080;\n"
    "or.b32 g, g, t1;\n"
    "mov.b32 {e0, e1}, g;\n"
    "cvt.rn.f16x2.e4m3x2 mhi0, e0;\n"
    "cvt.rn.f16x2.e4m3x2 mhi1, e1;\n"
    "and.b32 x, $3, 0x7F7F7F7F;\n"
    "mov.b32 {sf0, sf1}, x;\n"
    "cvt.rn.f16x2.e4m3x2 sv0, sf0;\n"
    "cvt.rn.f16x2.e4m3x2 sv1, sf1;\n"
    "mul.rn.f16x2 h0, mlo0, sv0;\n"
    "mul.rn.f16x2 h1, mlo1, sv1;\n"
    "cvt.rn.satfinite.e4m3x2.f16x2 p0, h0;\n"
    "cvt.rn.satfinite.e4m3x2.f16x2 p1, h1;\n"
    "mov.b32 $0, {p0, p1};\n"
    "mul.rn.f16x2 h2, mhi0, sv0;\n"
    "mul.rn.f16x2 h3, mhi1, sv1;\n"
    "cvt.rn.satfinite.e4m3x2.f16x2 p2, h2;\n"
    "cvt.rn.satfinite.e4m3x2.f16x2 p3, h3;\n"
    "mov.b32 $1, {p2, p3};\n"
    "}"
)


@triton.jit
def _decode_prmt_h2(packed, sfbyte):
    """(lo, hi) scaled fp8 per nibble: PRMT magnitude table -> f16 -> HMUL2
    (exact) -> satfinite e4m3. Bit-identical to _decode_prmt + fp32 scale."""
    return tl.inline_asm_elementwise(
        asm=_PRMT_ASM_H2,
        constraints="=r,=r,r,r",
        args=[packed, sfbyte],
        dtype=(tl.float8e4nv, tl.float8e4nv),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _row_quant(x_ptr, q_ptr, s_ptr, n_cols: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0)
    offs = tl.arange(0, BK)
    m = offs < n_cols
    v = tl.load(x_ptr + r * n_cols + offs, mask=m, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(v), axis=0), 1e-12)
    scale = amax / 448.0
    tl.store(
        q_ptr + r * n_cols + offs,
        tl.clamp(v / scale, -448.0, 448.0).to(q_ptr.dtype.element_ty),
        mask=m,
    )
    tl.store(s_ptr + r, scale)


@triton.jit
def _wide(v, WIDE: tl.constexpr):
    """int64 only when a stack's element count can cross 2^31; the constexpr
    branch costs nothing on normal-size weights."""
    if WIDE:
        return v.to(tl.int64)
    else:
        return v


@triton.jit
def _sf_sw(row, col, SFK: tl.constexpr):
    """Canonical 128x4 swizzled scale offset for linear scale coord (row, col).

    Matches ``swizzle_blockscale``: [Mp, Kp] -> (Mp/128, Kp/4) tiles of
    (32 rows x 4 row-groups x 4 subcols); requires Kp == K // 16 a multiple of
    4 and Mp == NPB (rows padded to 128), so the per-expert base row e*NPB
    folds into the tile-row term exactly.
    """
    return (
        ((row >> 7) * (SFK >> 2) + (col >> 2)) * 512
        + (row & 31) * 16
        + ((row >> 5) & 3) * 4
        + (col & 3)
    )


@triton.jit
def _w4a8_gemm(
    a_ptr,
    a_s_ptr,
    w_ptr,
    sf_ptr,
    gs_ptr,
    sid_ptr,
    ntp_ptr,
    eid_ptr,
    rw_ptr,
    out_ptr,
    npair,
    N: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    GATED: tl.constexpr,
    OUT_MODE: tl.constexpr,  # 0: inter rows by sorted slot (GEMM1); 1: pair partials by sid
    FP8W: tl.constexpr,  # weights pre-decoded to fp8 (build_fp8_cache)
    SFSW: tl.constexpr,
    EW: tl.constexpr,  # scale factors in canonical 128x4 swizzle (pad128 rows)
    NPB: tl.constexpr,  # swizzled scale rows per expert (pad128(N)); unused if not SFSW
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_n = N // BN
    pid_m = pid // tiles_n
    pid_n = pid % tiles_n
    if pid_m * BM >= tl.load(ntp_ptr):
        return
    e = tl.load(eid_ptr + pid_m)
    if e < 0:
        return
    r = pid_m * BM + tl.arange(0, BM)
    sid = tl.load(sid_ptr + r)
    valid = sid < npair
    tok = tl.minimum(sid, npair - 1) // TOPK
    ns = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, K // BK):
        kc = kb * BK + tl.arange(0, BK)
        if OUT_MODE == 0:
            a = tl.load(a_ptr + tok[:, None] * K + kc[None, :])
        else:
            a = tl.load(a_ptr + r[:, None] * K + kc[None, :])
        if FP8W:
            w8 = tl.load(w_ptr + _wide(e * N + ns[:, None], EW) * K + kc[None, :])
        else:
            j = kb * (BK // 2) + tl.arange(0, BK // 2)
            packed = tl.load(
                w_ptr + _wide(e * N + ns[:, None], EW) * (K // 2) + j[None, :]
            )
            sfo = kb * (BK // 16) + tl.arange(0, BK // 16)
            if SFSW:
                sfb = tl.load(
                    sf_ptr + _sf_sw(e * NPB + ns[:, None], sfo[None, :], K // 16)
                ).to(tl.int32)
            else:
                sfb = tl.load(
                    sf_ptr + (e * N + ns[:, None]) * (K // 16) + sfo[None, :]
                ).to(tl.int32)
            flag = ((sfb >> 7) & 1).to(tl.uint8)  # MixFP4: per-16 e2m1 vs e0m3
            sf = (
                (sfb & 0x7F).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
            )
            sf8 = tl.reshape(
                tl.broadcast_to(sf[:, :, None], (BN, BK // 16, 8)), (BN, BK // 2)
            )
            f8 = tl.reshape(
                tl.broadcast_to(flag.to(tl.uint8)[:, :, None], (BN, BK // 16, 8)),
                (BN, BK // 2),
            )
            wlo, whi = _decode_prmt(packed, f8)
            wlo = (wlo.to(tl.float32) * sf8).to(tl.float8e4nv)
            whi = (whi.to(tl.float32) * sf8).to(tl.float8e4nv)
            w8 = tl.interleave(wlo, whi)
        acc = tl.dot(a, tl.trans(w8), acc)
    if OUT_MODE == 0:
        a_s = tl.load(a_s_ptr + tok, mask=valid, other=0.0)
        if GATED:
            acc = (
                acc
                * tl.where(
                    ns < N // 2, tl.load(gs_ptr + e * 2), tl.load(gs_ptr + e * 2 + 1)
                )[None, :]
            )
        acc = acc * a_s[:, None]
        tl.store(
            out_ptr + r[:, None] * N + ns[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=valid[:, None],
        )
    else:
        acc = acc * tl.load(a_s_ptr + r)[:, None] * tl.load(gs_ptr + e)
        rw = tl.load(rw_ptr + sid, mask=valid, other=0.0)
        # Per-pair FP32->BF16 partial row keyed by sid: exactly one writer per
        # row (each in-range pair occupies one sorted slot), so a plain store
        # is race-free; _combine's id check covers pairs GEMM2 never touches.
        tl.store(
            out_ptr + _wide(sid, EW)[:, None] * N + ns[None, :],
            (acc * rw[:, None]).to(out_ptr.dtype.element_ty),
            mask=valid[:, None],
        )


@triton.jit
def _act_quant(
    g_ptr,
    u_ptr,
    gs_ptr,
    sid_ptr,
    eid_ptr,
    ntp_ptr,
    a2_ptr,
    a2s_ptr,
    npair,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    GSC: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    GBM: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid * BM >= tl.load(ntp_ptr):
        return
    r = pid * BM + tl.arange(0, BM)
    valid = r < tl.load(ntp_ptr)
    sid = tl.load(sid_ptr + r, mask=valid, other=0)
    tok = tl.minimum(sid, npair - 1) // TOPK
    c = tl.arange(0, BK)
    cm = c < K
    g = tl.load(
        g_ptr + r[:, None] * (2 * K) + c[None, :],
        mask=valid[:, None] & cm[None, :],
        other=0.0,
    )
    u = tl.load(
        u_ptr + r[:, None] * (2 * K) + c[None, :],
        mask=valid[:, None] & cm[None, :],
        other=0.0,
    )
    if GSC:
        e = tl.maximum(tl.load(eid_ptr + r // GBM), 0)  # GBM: gemm align block (64)
        gg = tl.load(gs_ptr + e * 2)
        gu = tl.load(gs_ptr + e * 2 + 1)
        g = g * gg[:, None]
        u = u * gu[:, None]
    act = (g * tl.sigmoid(g)) * u
    amax = tl.maximum(tl.max(tl.abs(act), axis=1), 1e-12)
    s = amax / 448.0
    tl.store(
        a2_ptr + r[:, None] * K + c[None, :],
        tl.clamp(act / s[:, None], -448.0, 448.0).to(a2_ptr.dtype.element_ty),
        mask=valid[:, None] & cm[None, :],
    )
    tl.store(a2s_ptr + r, s, mask=valid)


@triton.jit
def _gemm1_fused(
    a_ptr,
    a_s_ptr,
    w_ptr,
    sf_ptr,
    gs_ptr,
    sid_ptr,
    ntp_ptr,
    eid_ptr,
    a2_ptr,
    a2s_ptr,
    npair,
    I_: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    NBK: tl.constexpr,
    FP8W: tl.constexpr,
    SFSW: tl.constexpr,
    EW: tl.constexpr,
    NPB: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    H2: tl.constexpr,
):
    """Gate+up in one tile (cols n and I+n), silu*up epilogue, per-128-col fp8 quant."""
    pid = tl.program_id(0)
    tiles_n = I_ // BN
    pid_m = pid // tiles_n
    pid_n = pid % tiles_n
    if pid_m * BM >= tl.load(ntp_ptr):
        return
    e = tl.load(eid_ptr + pid_m)
    if e < 0:
        return
    r = pid_m * BM + tl.arange(0, BM)
    sid = tl.load(sid_ptr + r)
    valid = sid < npair
    tok = tl.minimum(sid, npair - 1) // TOPK
    ns = pid_n * BN + tl.arange(0, BN)
    NI = 2 * I_
    accg = tl.zeros((BM, BN), dtype=tl.float32)
    accu = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, K // BK):
        kc = kb * BK + tl.arange(0, BK)
        a = tl.load(a_ptr + tok[:, None] * K + kc[None, :])
        if FP8W:
            wg = tl.load(w_ptr + (e * NI + ns[:, None]) * K + kc[None, :])
            wu = tl.load(w_ptr + (e * NI + I_ + ns[:, None]) * K + kc[None, :])
        else:
            j = kb * (BK // 2) + tl.arange(0, BK // 2)
            sfo = kb * (BK // 16) + tl.arange(0, BK // 16)
            pg = tl.load(w_ptr + (e * NI + ns[:, None]) * (K // 2) + j[None, :])
            pu = tl.load(w_ptr + (e * NI + I_ + ns[:, None]) * (K // 2) + j[None, :])
            if SFSW:
                sg = tl.load(
                    sf_ptr + _sf_sw(e * NPB + ns[:, None], sfo[None, :], K // 16)
                )
                su = tl.load(
                    sf_ptr + _sf_sw(e * NPB + I_ + ns[:, None], sfo[None, :], K // 16)
                )
            else:
                sg = tl.load(sf_ptr + (e * NI + ns[:, None]) * (K // 16) + sfo[None, :])
                su = tl.load(
                    sf_ptr + (e * NI + I_ + ns[:, None]) * (K // 16) + sfo[None, :]
                )
            if H2:
                b8g = tl.reshape(
                    tl.broadcast_to(sg[:, :, None], (BN, BK // 16, 8)), (BN, BK // 2)
                ).to(tl.uint8)
                b8u = tl.reshape(
                    tl.broadcast_to(su[:, :, None], (BN, BK // 16, 8)), (BN, BK // 2)
                ).to(tl.uint8)
                lg, hg = _decode_prmt_h2(pg, b8g)
                lu, hu = _decode_prmt_h2(pu, b8u)
                wg = tl.interleave(lg, hg)
                wu = tl.interleave(lu, hu)
            else:
                fg = ((sg.to(tl.int32) >> 7) & 1).to(tl.uint8)
                fu = ((su.to(tl.int32) >> 7) & 1).to(tl.uint8)
                vg = (sg & 0x7F).to(tl.float8e4nv, bitcast=True).to(tl.float32)
                vu = (su & 0x7F).to(tl.float8e4nv, bitcast=True).to(tl.float32)
                f8g = tl.reshape(
                    tl.broadcast_to(fg[:, :, None], (BN, BK // 16, 8)), (BN, BK // 2)
                )
                f8u = tl.reshape(
                    tl.broadcast_to(fu[:, :, None], (BN, BK // 16, 8)), (BN, BK // 2)
                )
                s8g = tl.reshape(
                    tl.broadcast_to(vg[:, :, None], (BN, BK // 16, 8)), (BN, BK // 2)
                )
                s8u = tl.reshape(
                    tl.broadcast_to(vu[:, :, None], (BN, BK // 16, 8)), (BN, BK // 2)
                )
                lg, hg = _decode_prmt(pg, f8g)
                lu, hu = _decode_prmt(pu, f8u)
                lg = (lg.to(tl.float32) * s8g).to(tl.float8e4nv)
                hg = (hg.to(tl.float32) * s8g).to(tl.float8e4nv)
                lu = (lu.to(tl.float32) * s8u).to(tl.float8e4nv)
                hu = (hu.to(tl.float32) * s8u).to(tl.float8e4nv)
                wg = tl.interleave(lg, hg)
                wu = tl.interleave(lu, hu)
        accg = tl.dot(a, tl.trans(wg), accg)
        accu = tl.dot(a, tl.trans(wu), accu)
    a_s = tl.load(a_s_ptr + tok, mask=valid, other=0.0)
    g = accg * (a_s * tl.load(gs_ptr + e * 2))[:, None]
    u = accu * (a_s * tl.load(gs_ptr + e * 2 + 1))[:, None]
    act = (g * tl.sigmoid(g)) * u
    amax = tl.maximum(tl.max(tl.abs(act), axis=1), 1e-12)
    s = amax / 448.0
    tl.store(
        a2_ptr + r[:, None] * I_ + ns[None, :],
        tl.clamp(act / s[:, None], -448.0, 448.0).to(a2_ptr.dtype.element_ty),
        mask=valid[:, None],
    )
    tl.store(a2s_ptr + r * NBK + pid_n, s, mask=valid)


@triton.jit
def _gemm2_fused(
    a_ptr,
    a2s_ptr,
    w_ptr,
    sf_ptr,
    gs_ptr,
    sid_ptr,
    ntp_ptr,
    eid_ptr,
    rw_ptr,
    out_ptr,
    npair,
    N: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    NBK: tl.constexpr,
    FP8W: tl.constexpr,
    SFSW: tl.constexpr,
    EW: tl.constexpr,
    NPB: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    H2: tl.constexpr,
):
    """Down GEMM, per-K-block row scale inside the k-loop, sid-keyed partials
    consumed by _combine (deterministic; see finalize note at top of file)."""
    pid = tl.program_id(0)
    tiles_n = N // BN
    pid_m = pid // tiles_n
    pid_n = pid % tiles_n
    if pid_m * BM >= tl.load(ntp_ptr):
        return
    e = tl.load(eid_ptr + pid_m)
    if e < 0:
        return
    r = pid_m * BM + tl.arange(0, BM)
    sid = tl.load(sid_ptr + r)
    valid = sid < npair
    ns = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, K // BK):
        kc = kb * BK + tl.arange(0, BK)
        a = tl.load(a_ptr + r[:, None] * K + kc[None, :])
        s_kb = tl.load(a2s_ptr + r * NBK + (kb * BK) // 128, mask=valid, other=0.0)
        if FP8W:
            w8 = tl.load(w_ptr + _wide(e * N + ns[:, None], EW) * K + kc[None, :])
        else:
            j = kb * (BK // 2) + tl.arange(0, BK // 2)
            packed = tl.load(
                w_ptr + _wide(e * N + ns[:, None], EW) * (K // 2) + j[None, :]
            )
            sfo = kb * (BK // 16) + tl.arange(0, BK // 16)
            if SFSW:
                sfb = tl.load(
                    sf_ptr + _sf_sw(e * NPB + ns[:, None], sfo[None, :], K // 16)
                )
            else:
                sfb = tl.load(sf_ptr + (e * N + ns[:, None]) * (K // 16) + sfo[None, :])
            if H2:
                sf8 = tl.reshape(
                    tl.broadcast_to(sfb[:, :, None], (BN, BK // 16, 8)), (BN, BK // 2)
                ).to(tl.uint8)
                lo, hi = _decode_prmt_h2(packed, sf8)
            else:
                flag = ((sfb.to(tl.int32) >> 7) & 1).to(tl.uint8)
                sfv = (sfb & 0x7F).to(tl.float8e4nv, bitcast=True).to(tl.float32)
                sf8 = tl.reshape(
                    tl.broadcast_to(sfv[:, :, None], (BN, BK // 16, 8)), (BN, BK // 2)
                )
                f8 = tl.reshape(
                    tl.broadcast_to(flag[:, :, None], (BN, BK // 16, 8)), (BN, BK // 2)
                )
                lo, hi = _decode_prmt(packed, f8)
                lo = (lo.to(tl.float32) * sf8).to(tl.float8e4nv)
                hi = (hi.to(tl.float32) * sf8).to(tl.float8e4nv)
            w8 = tl.interleave(lo, hi)
        acc += tl.dot(a, tl.trans(w8)) * s_kb[:, None]
    acc = acc * tl.load(gs_ptr + e)
    rw = tl.load(rw_ptr + sid, mask=valid, other=0.0)
    # Per-pair BF16 partial row keyed by sid (see _w4a8_gemm mode 1); the
    # fixed-k-order _combine replaces the old bf16 atomic finalize.
    tl.store(
        out_ptr + _wide(sid, EW)[:, None] * N + ns[None, :],
        (acc * rw[:, None]).to(out_ptr.dtype.element_ty),
        mask=valid[:, None],
    )


@triton.jit
def _decode_w8(
    w_ptr,
    sf_ptr,
    out_ptr,
    n_rows,
    K: tl.constexpr,
    N: tl.constexpr,
    SFSW: tl.constexpr,
    NPB: tl.constexpr,
    BR: tl.constexpr,
    BLK: tl.constexpr,
    EW: tl.constexpr,
):
    """One-shot NVFP4->FP8 decode of a whole [rows, K/2] x [rows, K/16] weight
    stack (rows = E*R flattened); identical elementwise math to the in-GEMM
    decode, so cached bytes are bit-exact with the FP4 path."""
    pr = tl.program_id(0)
    pk = tl.program_id(1)
    rows = pr * BR + tl.arange(0, BR)
    rmask = rows < n_rows
    rk = pk * BLK + tl.arange(0, BLK)
    j = pk * (BLK // 2) + tl.arange(0, BLK // 2)
    packed = tl.load(
        w_ptr + rows[:, None] * (K // 2) + j[None, :], mask=rmask[:, None], other=0
    )
    sfo = pk * (BLK // 16) + tl.arange(0, BLK // 16)
    if SFSW:
        sfrow = (rows // N) * NPB + (rows % N)
        sfb = tl.load(
            sf_ptr + _sf_sw(sfrow[:, None], sfo[None, :], K // 16),
            mask=rmask[:, None],
            other=0,
        ).to(tl.int32)
    else:
        sfb = tl.load(
            sf_ptr + rows[:, None] * (K // 16) + sfo[None, :],
            mask=rmask[:, None],
            other=0,
        ).to(tl.int32)
    flag = ((sfb >> 7) & 1).to(tl.uint8)
    sf = (sfb & 0x7F).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sf8 = tl.reshape(
        tl.broadcast_to(sf[:, :, None], (BR, BLK // 16, 8)), (BR, BLK // 2)
    )
    f8 = tl.reshape(
        tl.broadcast_to(flag[:, :, None], (BR, BLK // 16, 8)), (BR, BLK // 2)
    )
    lo, hi = _decode_prmt(packed, f8)
    lo = (lo.to(tl.float32) * sf8).to(tl.float8e4nv)
    hi = (hi.to(tl.float32) * sf8).to(tl.float8e4nv)
    tl.store(
        out_ptr + _wide(rows, EW)[:, None] * K + rk[None, :],
        tl.interleave(lo, hi),
        mask=rmask[:, None],
    )


def build_fp8_cache(w13, w13_sf, w2, w2_sf, sf_swizzled=False, stacks=("w13", "w2")):
    """Decode packed-NVFP4 weights to plain FP8 once (2x the bytes, no scales).

    GEMMs run bit-identical FP8 dots on cached weights, removing the per-tile
    PRMT/cvt decode and its register->smem layout conversion. Caller keeps the
    cache alive with the weights (it is keyed on their storage).
    ``sf_swizzled=True`` reads the canonical 128x4-swizzled, pad128 scale
    payload (see ``swizzle_blockscale``) instead of the raw linear layout.
    ``stacks`` selects which stacks to decode; skipped entries come back as
    None and keep the in-loop FP4 decode. GEMM1 carries most of the win, so
    stacks=("w13",) trades 1/3 of the cache bytes for a small latency loss."""
    e, two_i, kh = w13.shape
    h, ih = w2.shape[1], w2.shape[2] * 2
    assert kh * 2 % 128 == 0 and ih % 128 == 0, (
        "FP8 cache requires K % 128 == 0 for both weight stacks"
    )
    out13 = (
        torch.empty(e, two_i, kh * 2, dtype=_FP8, device=w13.device)
        if "w13" in stacks
        else None
    )
    out2 = (
        torch.empty(e, h, ih, dtype=_FP8, device=w2.device) if "w2" in stacks else None
    )
    for w, sf, o, K, n in (
        (w13, w13_sf, out13, kh * 2, two_i),
        (w2, w2_sf, out2, ih, h),
    ):
        if o is None:
            continue
        assert not sf_swizzled or (K // 16) % 4 == 0, (
            f"swizzled SF needs pad4 SF cols (K/16={K // 16})"
        )
        rows = w.shape[0] * w.shape[1]
        blk = min(128, K)
        _decode_w8[(triton.cdiv(rows, 32), K // blk)](
            w.view(torch.uint8),
            sf.view(torch.int8),
            o,
            rows,
            K=K,
            N=n,
            SFSW=sf_swizzled,
            EW=rows * K >= 2**31,
            NPB=(n + 127) // 128 * 128,
            BR=32,
            BLK=blk,
            num_warps=4,
        )
    return out13, out2


def allocate_workspace(
    num_tokens, hidden_size, intermediate_size, num_experts, top_k, device
):
    device = torch.device(device)
    block_m = _select(num_tokens, top_k, num_experts)[0]
    npair = num_tokens * top_k
    cap = npair + (num_experts + 1) * (block_m - 1)
    cap = (cap + 3) // 4 * 4
    eblocks = triton.cdiv(cap, block_m)
    z = torch.zeros  # convenience
    ws = {
        "cap": cap,
        "sorted": z(cap, dtype=torch.int32, device=device),
        "expert_ids": z(eblocks, dtype=torch.int32, device=device),
        "ntp": z(1, dtype=torch.int32, device=device),
        "cumsum": z(num_experts + 1, dtype=torch.int32, device=device),
        "a8": z(cap, hidden_size, dtype=_FP8, device=device),
        "a_s": z(cap, dtype=torch.float32, device=device),
        "inter": z(
            cap,
            2 * intermediate_size,
            dtype=_INTERDT[os.environ.get("SGLANG_SM12X_W4A8_INTER", "bf16")],
            device=device,
        ),
        "a2": z(cap, intermediate_size, dtype=_FP8, device=device),
        "a2_s": z(cap, dtype=torch.float32, device=device),
        # per-(row, 128-col-block) activation scales for the fused path
        "a2_s2": z(cap, intermediate_size // 128, dtype=torch.float32, device=device),
        # per-pair GEMM2 partials (mode 1) -> _combine; bf16, [npair, hidden].
        "part": torch.empty(npair, hidden_size, dtype=torch.bfloat16, device=device),
    }
    return ws


def _align(topk_ids, num_experts, block, ws):
    return moe_align_block_size(topk_ids.int(), block, num_experts)


def run_moe_w4a8(
    hidden_states,
    topk_ids,
    topk_weights,
    w13,
    w13_sf,
    w13_gs,
    w2,
    w2_sf,
    w2_gs,
    workspace=None,
    fp8_cache=None,
    sf_swizzled=False,
):
    t, h = hidden_states.shape
    e, two_i, _ = w13.shape
    i = w2.shape[2] * 2
    topk = topk_ids.shape[1]
    dev = hidden_states.device
    npair = t * topk
    # 64-bit weight/partials offsets only when the stacks can cross 2**31
    ew1 = e * two_i * h >= 2**31
    ew2 = max(e * h * i, npair * h) >= 2**31
    bm, cfg1, cfg2, fused = _select(t, topk, e)
    # Canonical (CUTLASS) scale payload: 128x4-swizzled with rows padded to
    # 128 (swizzle_blockscale); weights stay unpadded. Raw-linear callers
    # (tests, builder fixtures) keep sf_swizzled=False.
    pb13 = (two_i + 127) // 128 * 128
    pb2 = (h + 127) // 128 * 128
    if sf_swizzled:
        assert (h // 16) % 4 == 0 and (i // 16) % 4 == 0, (
            "canonical 128x4 swizzle needs (K/16) % 4 == 0 for both GEMMs"
        )
        assert w13_sf.shape[1] == pb13 and w13_sf.shape[2] == h // 16, (
            f"w13_sf {tuple(w13_sf.shape)} not canonical (rows pad128({two_i}), {h // 16})"
        )
        assert w2_sf.shape[1] == pb2 and w2_sf.shape[2] == i // 16, (
            f"w2_sf {tuple(w2_sf.shape)} not canonical (rows pad128({h}), {i // 16})"
        )
    assert w2_gs.ndim == 1 and w2_gs.numel() == e, (
        f"w2_gs must be per-expert [E], got {tuple(w2_gs.shape)}"
    )
    # fp8_cache=(w13_8, w2_8) from build_fp8_cache: bit-identical, no in-loop
    # decode, but streams 2x the weight bytes. Crossover on RTX PRO 6000 with
    # the H2 decode: net loss below tpe~60, -19% at tpe=70+ ->
    # _FPCACHE_MIN_TPE=64. Hoisted above the legality asserts: the fused BN
    # check must key on the SAME condition the launch uses (stacks= can drop
    # one cache, making a gate-only BN=256 requirement spuriously reject
    # h % 256 != 0 shapes that actually launch with BN=128).
    w13_8, w2_8 = fp8_cache if fp8_cache is not None else (None, None)
    _gate = npair >= _FPCACHE_MIN_TPE * e
    fp8w1 = w13_8 is not None and _gate
    fp8w2 = w2_8 is not None and _gate
    # Tile legality: the K loop and the N grid drop a silent remainder.
    if fused:
        assert i % 128 == 0, f"inter {i} not a multiple of fused gemm1 BN 128"
        assert h % _FUSED1_ENV[0] == 0, (
            f"hidden {h} not a multiple of BK {_FUSED1_ENV[0]}"
        )
        # Resolve the fused gemm2 cfg ONCE (separate assert-side and
        # launch-side copies can drift -- that drift caused the round-3
        # gate/launch mismatch). BN=256 needs H % 256 == 0 for the column
        # tiles; such H falls back to BN=128 instead of rejecting a perfectly
        # launchable call (default cache build + H=640 used to assert
        # mid-forward). An explicit SGLANG_SM12X_W4A8_FUSED2 stays strict.
        cfg2f = _FUSED2_ENV or (
            (256, 128, 8, 2) if (fp8w2 and h % 256 == 0) else (128, 128, 4, 2)
        )
        bn2f, bk2f, _, _ = cfg2f
        assert bk2f == 128, "fused gemm2 a2_s2 addressing requires BK == 128"
        assert h % bn2f == 0, f"hidden {h} not a multiple of gemm2 BN {bn2f}"
    else:
        bn1, bk1, _, _ = cfg1
        bn2, bk2, _, _ = cfg2
        assert h % bk1 == 0, f"hidden {h} not a multiple of gemm1 BK {bk1}"
        assert (2 * i) % bn1 == 0, f"2*inter {2 * i} not a multiple of gemm1 BN {bn1}"
        assert h % bk2 == 0, f"hidden {h} not a multiple of gemm2 BK {bk2}"
        assert h % bn2 == 0, f"hidden {h} not a multiple of gemm2 BN {bn2}"
    if w13_gs.ndim == 1:
        w13_gs = torch.stack([w13_gs, w13_gs], 1)
    ws = (
        workspace
        if workspace is not None
        else allocate_workspace(t, h, i, e, topk, dev)
    )
    global _ONE
    if _ONE is None or _ONE.device != dev:
        _ONE = torch.ones((), dtype=torch.float32, device=dev)

    # Half-domain fused decode only applies where the FP4 nibbles are
    # decoded in-loop; cached stacks go straight to the dot.
    h21 = _USE_DECODE_H2 and not fp8w1
    h22 = _USE_DECODE_H2 and not fp8w2
    x8, x_s = ws["a8"], ws["a_s"]
    _row_quant[(t,)](
        hidden_states,
        x8[:t],
        x_s[:t],
        n_cols=h,
        BK=triton.next_power_of_2(h),
        num_warps=8,
    )

    sids, eids, ntp = _align(topk_ids.int(), e, bm, ws)
    rp = sids.numel()
    tiles = rp // bm
    a2 = ws["a2"][:rp]
    part = (
        ws["part"]
        if ws["part"].shape[0] >= npair
        else torch.empty(npair, h, dtype=torch.bfloat16, device=dev)
    )
    ids_flat = topk_ids.reshape(-1)

    def _finalize():
        out = torch.empty(t, h, dtype=torch.bfloat16, device=dev)
        _combine[(t, h // _COMBINE_BN)](
            part, ids_flat, out, e, TOPK=topk, N=h, BN=_COMBINE_BN, num_warps=4
        )
        return out

    if fused:
        nbf = i // 128
        a2s2 = ws["a2_s2"][:rp]
        bkf1, nwf1, nsf1 = _FUSED1_ENV
        bn2f, bk2f, nw2f, ns2f = cfg2f
        _gemm1_fused[(tiles * nbf,)](
            x8,
            x_s,
            (w13_8 if fp8w1 else w13).view(
                torch.uint8 if not fp8w1 else torch.float8_e4m3fn
            ),
            w13_sf.view(torch.int8),
            w13_gs,
            sids,
            ntp,
            eids,
            a2,
            a2s2,
            npair,
            I_=i,
            K=h,
            TOPK=topk,
            NBK=nbf,
            FP8W=fp8w1,
            SFSW=sf_swizzled,
            EW=ew1,
            NPB=pb13,
            BM=bm,
            BN=128,
            BK=bkf1,
            H2=h21,
            num_warps=nwf1,
            num_stages=nsf1,
        )
        _gemm2_fused[(tiles * (h // bn2f),)](
            a2,
            a2s2,
            (w2_8 if fp8w2 else w2).view(
                torch.uint8 if not fp8w2 else torch.float8_e4m3fn
            ),
            w2_sf.view(torch.int8),
            w2_gs,
            sids,
            ntp,
            eids,
            topk_weights,
            part,
            npair,
            N=h,
            K=i,
            TOPK=topk,
            NBK=nbf,
            FP8W=fp8w2,
            SFSW=sf_swizzled,
            EW=ew2,
            NPB=pb2,
            BM=bm,
            BN=bn2f,
            BK=bk2f,
            H2=h22,
            num_warps=nw2f,
            num_stages=ns2f,
        )
        return _finalize()

    inter, a2_s = ws["inter"][:rp], ws["a2_s"][:rp]
    bn1, bk1, nw1, ns1 = cfg1
    bn2, bk2, nw2, ns2 = cfg2
    _w4a8_gemm[(tiles * (2 * i // bn1),)](
        x8,
        x_s,
        (w13_8 if fp8w1 else w13).view(
            torch.uint8 if not fp8w1 else torch.float8_e4m3fn
        ),
        w13_sf.view(torch.int8),
        _ONE,
        sids,
        ntp,
        eids,
        topk_weights,
        inter,
        npair,
        N=2 * i,
        K=h,
        TOPK=topk,
        GATED=False,
        OUT_MODE=0,
        FP8W=fp8w1,
        SFSW=sf_swizzled,
        EW=ew1,
        NPB=pb13,
        BM=bm,
        BN=bn1,
        BK=bk1,
        num_warps=nw1,
        num_stages=ns1,
    )

    _act_quant[(triton.cdiv(rp, 8),)](
        inter,
        inter[:, i:],
        w13_gs,
        sids,
        eids,
        ntp,
        a2,
        a2_s,
        npair,
        K=i,
        TOPK=topk,
        GSC=True,
        BM=8,
        GBM=bm,
        BK=triton.next_power_of_2(i),
        num_warps=4,
    )

    _w4a8_gemm[(tiles * (h // bn2),)](
        a2,
        a2_s,
        (w2_8 if fp8w2 else w2).view(torch.uint8 if not fp8w2 else torch.float8_e4m3fn),
        w2_sf.view(torch.int8),
        w2_gs,
        sids,
        ntp,
        eids,
        topk_weights,
        part,
        npair,
        N=h,
        K=i,
        TOPK=topk,
        GATED=False,
        OUT_MODE=1,
        FP8W=fp8w2,
        SFSW=sf_swizzled,
        EW=ew2,
        NPB=pb2,
        BM=bm,
        BN=bn2,
        BK=bk2,
        num_warps=nw2,
        num_stages=ns2,
    )
    return _finalize()
