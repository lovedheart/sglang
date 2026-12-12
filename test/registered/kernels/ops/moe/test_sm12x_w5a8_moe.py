"""W5A8 (E2M2 5-bit packed + ue8m0 W-scales, e4m3 A + fp32 1x128 scales)
MoE GEMM numerics vs an fp64 oracle over the SAME quantized operands: the
residual is kernel-path error plus bf16 output rounding (measured floor
~1.65e-3), so the gate is 2e-3. Quantizers mirror gemm_dev/w5/test_w5a8.py.
"""

from __future__ import annotations

import pytest
import torch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)):
    pytest.skip("W5A8 cubin is sm_120a", allow_module_level=True)

from sglang.kernels.ops.moe.sm12x_w5a8_moe import (
    is_sm12x_w5a8_available,
    w5a8_gemm,
    w5a8_group_prep,
    w5a8_moe_grouped,
)

if not is_sm12x_w5a8_available():
    pytest.skip("sm12x_w5a8_moe cubin unavailable", allow_module_level=True)

REL_L2_TOL = 2e-3

# E2M2 magnitudes; code = sign(bit4) | exp(bits1-2)<<2 | mant(bits0-1).
MAG = torch.tensor(
    [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 7],
    dtype=torch.float64,
)
MID = (MAG[1:] + MAG[:-1]) / 2


def q_w5(W):
    """W [N,K] f64 -> (codes5 [N,K] int64, ue8m0 e8 [N/32,K/32] uint8)."""
    n, k = W.shape
    Wb = W.view(n // 32, 32, k // 32, 32)
    amax = Wb.abs().amax(dim=(1, 3))
    e = torch.ceil(torch.log2(amax.clamp(min=1e-30) / 6.0))
    Ws = Wb / torch.pow(2.0, e)[:, None, :, None]
    idx = torch.bucketize(Ws.abs(), MID)
    return (idx + 16 * (Ws < 0).long()).view(n, k), (e + 127).to(torch.uint8)


def dequant_w(codes, e8):
    v = MAG[codes & 15] * torch.where((codes & 16) != 0, -1.0, 1.0)
    s = torch.pow(2.0, e8.double() - 127)
    n, k = codes.shape
    return (v.view(n // 32, 32, k // 32, 32) * s[:, None, :, None]).view(n, k)


def pack5(codes):
    """codes [N,K] int64 (0..31) -> uint8 [N, 5K/8], LSB-first 5-bit stream."""
    n, k = codes.shape
    c = codes.to(torch.int64)
    groups = c.view(n, k // 8, 8) << torch.arange(0, 40, 5, dtype=torch.int64)
    acc = groups.sum(-1)  # 8 codes -> 40 bits
    bytes_ = (
        acc[:, :, None] >> (8 * torch.arange(5, dtype=torch.int64))[None, None, :]
    ) & 0xFF
    return bytes_.to(torch.uint8).reshape(n, 5 * k // 8)


def q_act(A):
    """A [M,K] f64 -> (e4m3 uint8 [M,K], fp32 scales [M,K/128])."""
    m, k = A.shape
    Ab = A.view(m, k // 128, 128)
    s = (Ab.abs().amax(dim=2) / 448.0).clamp(min=1e-30)
    q = (Ab / s[:, :, None]).to(torch.float8_e4m3fn)
    return q.view(m, k).view(torch.uint8), s.float()


def _operands(m, k, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(m, k, generator=g, dtype=torch.float64)


def _rel_l2(out_f64, ref_f64):
    return ((out_f64 - ref_f64).norm() / ref_f64.norm()).item()


def _dense_case(m, n, k, seed=0):
    W = _operands(n, k, seed)
    A = _operands(m, k, seed + 1000)
    codes, e8 = q_w5(W)
    Au8, a_s = q_act(A)
    Adq = (
        Au8.view(torch.float8_e4m3fn)
        .double()
        .view(m, k // 128, 128)
        .mul(a_s.double()[:, :, None])
        .view(m, k)
    )
    ref = Adq.cuda() @ dequant_w(codes, e8).cuda().T

    C = torch.zeros(m, n, dtype=torch.bfloat16, device="cuda")
    w5a8_gemm(
        Au8.cuda().contiguous(),
        pack5(codes).cuda(),
        C,
        a_s.cuda().contiguous(),
        e8.cuda().contiguous(),
    )
    torch.cuda.synchronize()
    return _rel_l2(C.double(), ref)


class TestDense:
    @pytest.mark.parametrize(
        "m,n,k", [(16, 1024, 1536), (1, 1024, 1536), (64, 512, 1536)]
    )
    def test_rel_l2(self, m, n, k):
        rel = _dense_case(m, n, k)
        assert rel <= REL_L2_TOL, (m, n, k, rel)

    def test_splitk_within_band(self):
        # K1536 -> nk=12, KS=4 legal: fp32 partial reduction lands in the
        # same oracle band as KS=1 (counter self-reset verified by the
        # shared-buffer double launch).
        n, k = 1024, 1536
        W = _operands(n, k, 5)
        codes, e8 = q_w5(W)
        for m in (1, 16, 33):
            A = _operands(m, k, 105)
            Au8, a_s = q_act(A)
            Adq = (
                Au8.view(torch.float8_e4m3fn)
                .double()
                .view(m, k // 128, 128)
                .mul(a_s.double()[:, :, None])
                .view(m, k)
            )
            ref = Adq.cuda() @ dequant_w(codes, e8).cuda().T
            for ks in (1, 4):
                C = torch.zeros(m, n, dtype=torch.bfloat16, device="cuda")
                w5a8_gemm(
                    Au8.cuda().contiguous(),
                    pack5(codes).cuda(),
                    C,
                    a_s.cuda().contiguous(),
                    e8.cuda().contiguous(),
                    KS=ks,
                )
                torch.cuda.synchronize()
                rel = _rel_l2(C.double(), ref)
                assert rel <= REL_L2_TOL, (m, ks, rel)


class TestGrouped:
    def test_t60_e16_topk8(self):
        T, E, topk, n, k = 60, 16, 8, 1024, 1536
        g = torch.Generator(device="cpu").manual_seed(3)
        W = torch.randn(E, n, k, generator=g, dtype=torch.float64)
        A = torch.randn(T, k, generator=g, dtype=torch.float64)
        logits = torch.randn(T, E, generator=g)
        topk_ids = logits.topk(topk, dim=1).indices.to("cuda")
        topk_weights = torch.softmax(logits, 1).gather(1, topk_ids.to("cpu")).to("cuda")

        plan = w5a8_group_prep(topk_ids, topk_weights, E)
        tpad = plan.row_count

        codes_all = torch.empty(E, n, k, dtype=torch.int64)
        e8_all = torch.empty(E, n // 32, k // 32, dtype=torch.uint8)
        Wq = torch.empty(E, n, k, dtype=torch.float64)
        for e in range(E):
            codes_all[e], e8_all[e] = q_w5(W[e])
            Wq[e] = dequant_w(codes_all[e], e8_all[e])
        Bp = pack5(codes_all.view(E * n, k)).cuda()
        e8s = e8_all.cuda().contiguous()

        Au8, a_s = q_act(A)  # [T,K] u8, [T,K/128] f32
        perm = plan.sorted_rows_perm.long()
        vm = plan.valid_rows
        A_sorted = torch.zeros(tpad, k, dtype=torch.uint8, device="cuda")
        a_sorted = torch.zeros(tpad, k // 128, dtype=torch.float32, device="cuda")
        A_sorted[vm] = Au8.cuda()[perm[vm]]
        a_sorted[vm] = a_s.cuda()[perm[vm]]

        C = torch.zeros(tpad, n, dtype=torch.bfloat16, device="cuda")
        w5a8_moe_grouped(A_sorted, Bp, C, a_sorted, e8s, plan.map, n, k, KS=1)
        torch.cuda.synchronize()

        counts = plan.counts.tolist()
        tiles = plan.tiles.tolist()
        perm_cpu = plan.sorted_rows_perm.cpu()
        Cs = C.cpu().double()
        num = den = 0.0
        row = 0
        for e in range(E):
            c = counts[e]
            if c:
                # the expert's c real rows are contiguous at its 16-aligned
                # base; perm maps them back to the original token rows.
                tok = perm_cpu[row : row + c]
                Adq = (
                    Au8.cpu()[tok]
                    .view(torch.float8_e4m3fn)
                    .double()
                    .view(c, k // 128, 128)
                    * a_s.cpu()[tok].double()[:, :, None]
                ).view(c, k)
                ref = Adq @ Wq[e].T
                num += ((Cs[row : row + c] - ref) ** 2).sum()
                den += (ref**2).sum()
            row += tiles[e] * 16
        rel = (num / den) ** 0.5
        assert rel <= REL_L2_TOL, rel

    def test_padded_cta_noop(self):
        # A spare bucket tile (0xFFFFFFFF) must not write C: same data, cap+8
        # tiles, and the padded-region rows stay exactly zero.
        T, E, topk, n, k = 8, 2, 2, 64, 128
        g = torch.Generator(device="cpu").manual_seed(11)
        W = torch.randn(E, n, k, generator=g, dtype=torch.float64)
        A = torch.randn(T, k, generator=g, dtype=torch.float64)
        topk_ids = torch.randint(0, E, (T, topk), generator=g).to("cuda")
        topk_weights = torch.rand(T, topk, generator=g).to("cuda")
        plan = w5a8_group_prep(
            topk_ids, topk_weights, E, tiles_cap=(T * topk // 16 + E) + 8
        )
        c0, e0 = q_w5(W[0])
        c1, e1 = q_w5(W[1])
        Bp = pack5(torch.stack([c0, c1]).view(2 * n, k)).cuda()
        e8s = torch.stack([e0, e1]).cuda().contiguous()
        Au8, a_s = q_act(A)
        A_sorted = torch.zeros(plan.row_count, k, dtype=torch.uint8, device="cuda")
        a_sorted = torch.zeros(
            plan.row_count, k // 128, dtype=torch.float32, device="cuda"
        )
        vm = plan.valid_rows
        A_sorted[vm] = Au8.cuda()[plan.sorted_rows_perm.long()[vm]]
        a_sorted[vm] = a_s.cuda()[plan.sorted_rows_perm.long()[vm]]
        C = torch.zeros(plan.row_count, n, dtype=torch.bfloat16, device="cuda")
        w5a8_moe_grouped(A_sorted, Bp, C, a_sorted, e8s, plan.map, n, k, KS=1)
        torch.cuda.synchronize()
        assert C[~vm].abs().sum().item() == 0.0
