"""W5A8 (E2M2 5-bit packed + ue8m0 W-scales, e4m3 A + fp32 1x128 scales)
MoE GEMM numerics vs an fp64 oracle over the SAME quantized operands: the
residual is kernel-path error plus bf16 output rounding (measured floor
~1.65e-3), so the gate is 2e-3. Quantizers mirror gemm_dev/w5/test_w5a8.py.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)):
    pytest.skip("W5A8 cubin is sm_120a", allow_module_level=True)

from sglang.kernels.ops.moe.sm12x_w5a8_moe import (
    act_quant_scatter,
    is_sm12x_w5a8_available,
    silu_mul_quant,
    w5a8_gemm,
    w5a8_group_prep,
    w5a8_moe_grouped,
)

if not is_sm12x_w5a8_available():
    pytest.skip("sm12x_w5a8_moe cubin unavailable", allow_module_level=True)

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.sm12x_mxfp5 import (
    Sm12xW5A8MoeQuantInfo,
    _quant_e4m3_rows,
    fused_experts_none_to_sm12x_w5a8,
)
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput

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


class TestActivationKernels:
    """The fused activation kernels replace plain torch ops, so they must return
    *bit-identical* codes and scales: the scale is fp32 and the GEMM multiplies
    every output row by it, so a one-ulp difference there is a real (if tiny)
    change to each downstream value, and the runner's bit-exact-repeat promise
    is stated at bit level, not at tolerance level."""

    @staticmethod
    def _stress(rows, cols, seed, dtype=torch.bfloat16):
        """Row amplitudes spread over 1e-9 .. 1e4, plus all-zero, saturating and
        subnormal rows: the quantizer's amax/448 path is where a different
        rounding would first show up."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        scale = torch.pow(10.0, torch.rand(rows, generator=g) * 13 - 9)[:, None]
        x = (torch.randn(rows, cols, generator=g, dtype=torch.float32) * scale).to(
            dtype
        )
        if rows > 2:
            x[0] = 0.0
            x[1] = 1e4
            x[2] = 1e-9
        return x.cuda()

    def test_act_quant_scatter_matches_torch(self):
        """Quantize-and-write-into-the-sorted-row must equal quantizing the
        tokens and gathering them, code for code and scale for scale."""
        for seed, (tokens, topk, h, dt) in enumerate(
            [
                (1, 1, 256, torch.bfloat16),
                (1, 8, 256, torch.bfloat16),
                (4, 8, 256, torch.bfloat16),
                (33, 4, 128, torch.bfloat16),
                (2048, 8, 2048, torch.float32),
            ]
        ):
            # The last case is big and full-mantissa on purpose: Triton's "/" on
            # two fp32 tensors is div.full (~1 ulp), and its error only crosses
            # an e4m3 boundary once every few million codes -- and never at all
            # on bf16-sourced activations, whose 8-bit mantissas quantize
            # identically either way. Measured: 0 diffs over 4.7e7 bf16-derived
            # codes, so only fp32 inputs of this size can see the difference.
            hidden = self._stress(tokens, h, seed + 100, dt)
            g = torch.Generator(device="cpu").manual_seed(seed + 200)
            ids = (
                torch.randint(0, 16, (tokens, topk), generator=g).cuda().to(torch.int32)
            )
            weights = (
                torch.rand(ids.shape, generator=g).cuda().float()
            )  # not softmaxed; the kernel never reads the values
            plan = w5a8_group_prep(ids, weights, 16)
            tpad = plan.row_count
            slot_row = plan.slot_row.to(torch.int64)
            tok = torch.arange(ids.numel(), device="cuda", dtype=torch.int64) // topk
            a_u8, a_s = _quant_e4m3_rows(hidden.float())
            ref_q = torch.zeros(tpad, h, dtype=torch.uint8, device="cuda")
            ref_s = torch.zeros(tpad, h // 128, dtype=torch.float32, device="cuda")
            ref_q[slot_row] = a_u8[tok]
            ref_s[slot_row] = a_s[tok]
            q, s = act_quant_scatter(hidden, plan.slot_row, tpad, topk)
            assert torch.equal(q, ref_q), f"codes differ at tokens={tokens}"
            assert torch.equal(s, ref_s), f"scales differ at tokens={tokens}"

    def test_silu_mul_quant_matches_torch(self):
        """SwiGLU + e4m3 requant + router weight folded into the scale, against
        silu, the fp32 multiply, _quant_e4m3_rows and the scale multiply. Zero
        weights (padding rows) and a zero input row are part of the case: they
        are where a clamp or a NaN could hide."""
        for seed, (rows, i) in enumerate(
            [(16, 256), (528, 128), (33, 640), (1, 256), (257, 128)]
        ):
            c1 = self._stress(rows, 2 * i, seed + 300)
            g = torch.Generator(device="cpu").manual_seed(seed + 400)
            w = torch.rand(rows, generator=g).float().cuda()
            w[: max(1, rows // 4)] = 0.0
            inter = F.silu(c1[:, :i].float()) * c1[:, i:].float()
            ref_q, ref_s = _quant_e4m3_rows(inter)
            ref_s = ref_s * w.unsqueeze(-1)
            q, s = silu_mul_quant(c1, w, i)
            assert torch.equal(q, ref_q), f"codes differ at rows={rows}"
            assert torch.equal(s, ref_s), f"scales differ at rows={rows}"


class TestRunner:
    """The sm12x_mxfp5 fused MoE runner (moe_runner/sm12x_mxfp5.py), which owns
    its activation quantization, tile map consumption and top-k combine. The
    tests above drive w5a8_group_prep directly, so none of them executes the
    runner's own use of the plan."""

    # N = 2I gate|up rows, K = hidden; 5K/8 and 5I/8 stay 16B-multiples.
    T, E, TOPK, N, K = 64, 16, 8, 512, 256
    # Each GEMM's floor is bf16 output rounding (~1.65e-3), but the SwiGLU
    # intermediate is re-quantized to e4m3, so a near-boundary c1 value flips a
    # code here and not in the reference: measured 6.6e-3..1.2e-2 across three
    # seeds at this geometry. Per-GEMM fidelity is TestGrouped's gate; this one
    # rules out wrong operands.
    REL_TOL = 3e-2
    REPEATS = 10

    def _case(self, seed=5, zero_slot=None):
        g = torch.Generator(device="cpu").manual_seed(seed)
        T, E, topk, n, k = self.T, self.E, self.TOPK, self.N, self.K
        W13 = torch.randn(E, n, k, generator=g, dtype=torch.float64)
        W2 = torch.randn(E, k, n // 2, generator=g, dtype=torch.float64)
        A = torch.randn(T, k, generator=g, dtype=torch.float64)
        logits = torch.randn(T, E, generator=g)
        topk_ids = logits.topk(topk, dim=1).indices.to("cuda").to(torch.int32)
        topk_weights = (
            torch.softmax(logits, 1).gather(1, topk_ids.cpu()).to("cuda").float()
        )
        if zero_slot is not None:
            topk_weights[zero_slot] = 0.0

        b13, b13_e8, b2, b2_e8, w13q, w2q = [], [], [], [], [], []
        for e in range(E):
            codes, e8 = q_w5(W13[e])
            b13.append(pack5(codes))
            b13_e8.append(e8)
            w13q.append(dequant_w(codes, e8))
            codes, e8 = q_w5(W2[e])
            b2.append(pack5(codes))
            b2_e8.append(e8)
            w2q.append(dequant_w(codes, e8))
        quant_info = Sm12xW5A8MoeQuantInfo(
            w13=torch.stack(b13).cuda(),
            w13_e8=torch.stack(b13_e8).cuda(),
            w2=torch.stack(b2).cuda(),
            w2_e8=torch.stack(b2_e8).cuda(),
        )
        w13q, w2q = torch.stack(w13q).cuda(), torch.stack(w2q).cuda()

        hidden = A.to(torch.bfloat16).cuda()
        q, s = _quant_e4m3_rows(hidden.double())
        adq = (
            q.view(torch.float8_e4m3fn)
            .double()
            .view(T, k // 128, 128)
            .mul(s.double()[:, :, None])
            .view(T, k)
        )

        ref = torch.zeros(T, k, dtype=torch.float64, device="cuda")
        for tok in range(T):
            for j in range(topk):
                e = int(topk_ids[tok, j])
                y13 = (adq[tok] @ w13q[e].T).to(torch.bfloat16)
                inter = (
                    torch.nn.functional.silu(y13[: n // 2].float())
                    * y13[n // 2 :].float()
                )
                q2, s2 = _quant_e4m3_rows(inter.double()[None, :])
                inter_dq = (
                    q2.view(torch.float8_e4m3fn)
                    .double()
                    .view(1, -1, 128)
                    .mul(s2.double()[:, :, None])
                    .view(-1)
                )
                ref[tok] += inter_dq @ w2q[e].T * float(topk_weights[tok, j])

        cfg = MoeRunnerConfig(
            num_experts=E,
            hidden_size=k,
            intermediate_size_per_partition=n // 2,
            top_k=topk,
            num_fused_shared_experts=0,
            activation="silu",
            is_gated=True,
        )
        dispatch = StandardDispatchOutput(
            hidden_states=hidden,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=topk_weights, topk_ids=topk_ids, router_logits=logits
            ),
        )
        return dispatch, quant_info, cfg, ref

    def test_runner_matches_dequantized_reference(self):
        """The runner must feed the cubin the row ranges the plan describes. A
        runner-built map that shifted each tile by the expert's tile index
        instead of its intra-expert tile made most CTAs read and write rows
        outside the sorted stream: the output stopped tracking the dequantized
        weights at all (rel-L2 ~1.0 instead of ~1e-2)."""
        dispatch, quant_info, cfg, ref = self._case()
        out = fused_experts_none_to_sm12x_w5a8(dispatch, quant_info, cfg).hidden_states
        rel = _rel_l2(out.double(), ref)
        assert rel <= self.REL_TOL, rel

    def test_runner_output_matches_unfused_activations(self):
        """The fused activation kernels must leave the layer bit-identical, so
        compare the runner against the same layer written with plain torch ops:
        quantize the tokens, gather them into the sorted stream, SwiGLU, requant,
        and fold the router weight into gemm2's activation scale by hand."""
        dispatch, quant_info, cfg, _ = self._case(seed=41)
        fused = fused_experts_none_to_sm12x_w5a8(
            dispatch, quant_info, cfg
        ).hidden_states

        ids = dispatch.topk_output.topk_ids
        weights = dispatch.topk_output.topk_weights
        hidden = dispatch.hidden_states
        t, h = hidden.shape
        topk = ids.shape[1]
        n13 = quant_info.w13.shape[1]
        i = n13 // 2
        plan = w5a8_group_prep(ids, weights, cfg.num_experts)
        tpad = plan.row_count
        slot_row = plan.slot_row.to(torch.int64)
        tok = torch.arange(ids.numel(), device="cuda", dtype=torch.int64) // topk

        a_u8, a_s = _quant_e4m3_rows(hidden.float())
        a_buf = torch.zeros(tpad, h, dtype=torch.uint8, device="cuda")
        as_buf = torch.zeros(tpad, h // 128, dtype=torch.float32, device="cuda")
        a_buf[slot_row] = a_u8[tok]
        as_buf[slot_row] = a_s[tok]
        c1 = torch.zeros(tpad, n13, dtype=torch.bfloat16, device="cuda")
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
        inter = F.silu(c1[:, :i].float()) * c1[:, i:].float()
        a2_u8, a2_s = _quant_e4m3_rows(inter)
        c2 = torch.zeros(tpad, h, dtype=torch.bfloat16, device="cuda")
        w5a8_moe_grouped(
            a2_u8,
            quant_info.w2,
            c2,
            a2_s * plan.sorted_weights.unsqueeze(-1),
            quant_info.w2_e8,
            plan.map,
            h,
            i,
            None,
            None,
            1,
        )
        ref = (
            c2[slot_row].view(t, topk, h).sum(1, dtype=torch.float32).to(torch.bfloat16)
        )
        assert torch.equal(fused.view(torch.uint8), ref.view(torch.uint8))

    def test_runner_output_is_bitwise_repeatable(self):
        """Greedy serving needs the same logits for the same batch. Combining by
        accumulating each slot into its token row (index_add_) leaves the fp32
        summation order to atomic arrival, which repeated inputs answered
        differently: 21-29 of 30 repeats diverged at this geometry, depending on
        operand values and on whether the slots were walked in stream or slot
        order."""
        from sglang.kernels.ops.moe.sm12x_w5a8_moe import is_sm12x_w5a8_available

        assert is_sm12x_w5a8_available()
        dispatch, quant_info, cfg, _ = self._case(seed=9)
        base = (
            fused_experts_none_to_sm12x_w5a8(dispatch, quant_info, cfg)
            .hidden_states.view(torch.uint8)
            .clone()
        )
        for i in range(self.REPEATS):
            out = fused_experts_none_to_sm12x_w5a8(
                dispatch, quant_info, cfg
            ).hidden_states.view(torch.uint8)
            assert torch.equal(out, base), f"repeat {i} diverged"

    def test_runner_output_is_cuda_graph_replay_bit_exact(self):
        """Decode runs the layer inside a CUDA graph, and the routing path must
        stay capture-legal: torch.bincount round-trips through the host and
        aborts capture, which is why the expert counts come from a scatter_add_
        of ones. Capture must also produce the eager result bit for bit."""
        dispatch, quant_info, cfg, _ = self._case(seed=11)
        eager = fused_experts_none_to_sm12x_w5a8(
            dispatch, quant_info, cfg
        ).hidden_states
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = fused_experts_none_to_sm12x_w5a8(dispatch, quant_info, cfg)
            out = replay.hidden_states
        graph.replay()  # capture records without executing; the pool is garbage until now
        torch.cuda.synchronize()
        assert torch.equal(out, eager)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)

    @staticmethod
    def _plan_signature(plan):
        """The path-independent facts a plan encodes: the tile words it hands the
        cubin, the rows the slots occupy (as a multiset, because the fused kernel
        picks intra-expert order with atomics), the weight riding on each slot,
        and the token rows the stream gathers. Two builders may permute slots
        inside an expert and still agree on all of it."""
        slot_row = plan.slot_row.long()
        return (
            plan.counts.cpu(),
            plan.tiles.cpu(),
            torch.sort(plan.map[plan.map >= 0].cpu())[0],
            torch.sort(slot_row.cpu())[0],
            plan.sorted_weights.cpu()[slot_row.cpu()],
            torch.sort(plan.sorted_rows_perm.cpu()[plan.valid_rows.cpu()])[0],
        )

    def test_fused_prep_matches_torch_pipeline(self):
        """The fused single-launch builder must hand the GEMMs the same plan the
        ~20-op torch pipeline builds. Compared through the runner as well, which
        is the only check that the row assignment, the tile words and the sorted
        weights stay mutually consistent -- and it must reach the same answer
        bit for bit, since each sorted row is computed from its own slot."""
        from sglang.kernels.ops.moe import sm12x_w5a8_moe
        from sglang.kernels.ops.moe.sm12x_w5a8_moe import _FUSED_PREP_MAX_SLOTS

        dispatch, quant_info, cfg, _ = self._case(seed=23)
        ids = dispatch.topk_output.topk_ids
        weights = dispatch.topk_output.topk_weights
        a = w5a8_group_prep(ids, weights, self.E, fused=True)
        b = w5a8_group_prep(ids, weights, self.E, fused=False)
        for x, y in zip(self._plan_signature(a), self._plan_signature(b)):
            assert torch.equal(x, y)

        # Past the fused clamp the default dispatch must hand over to the torch
        # pipeline; check both the parity there and the dispatch choice itself,
        # or the large-batch path would never be exercised.
        g = torch.Generator(device="cpu").manual_seed(31)
        big_slots = _FUSED_PREP_MAX_SLOTS + self.TOPK
        big_ids = (
            torch.randint(0, self.E, (big_slots // self.TOPK, self.TOPK), generator=g)
            .to("cuda")
            .to(torch.int32)
        )
        big_w = torch.rand(big_ids.shape, generator=g).to("cuda").float()
        big = [w5a8_group_prep(big_ids, big_w, self.E, fused=f) for f in (True, False)]
        big.append(w5a8_group_prep(big_ids, big_w, self.E))  # default dispatch
        for x, y in zip(self._plan_signature(big[0]), self._plan_signature(big[1])):
            assert torch.equal(x, y)
        # The default must pick the torch builder here. Compare the unsorted
        # placement: the fused kernel orders slots inside an expert by atomic
        # arrival, so bit-equality with the stable torch order means it sat out.
        assert torch.equal(big[2].slot_row, big[1].slot_row)
        assert not torch.equal(big[0].slot_row, big[1].slot_row)

        real = w5a8_group_prep
        out = {}
        try:
            for arm in (True, False):
                sm12x_w5a8_moe.w5a8_group_prep = lambda *_, fused=arm, **kw: real(
                    *_, **{**kw, "fused": fused}
                )
                out[arm] = fused_experts_none_to_sm12x_w5a8(
                    dispatch, quant_info, cfg
                ).hidden_states
        finally:
            sm12x_w5a8_moe.w5a8_group_prep = real
        assert torch.equal(out[True], out[False])

    def test_runner_zero_router_weight_matches_reference(self):
        """The router weight rides in gemm2's activation scale, so a zero weight
        makes that row's scale zero -- a value the activation scale alone never
        takes (_quant_e4m3_rows floors it at 1e-12). A zero scale must still
        yield an exact zero contribution: if the kernel ever derived anything
        from a_s, this is where the row turns into NaN or garbage."""
        dispatch, quant_info, cfg, ref = self._case(seed=17, zero_slot=(3, 0))
        out = fused_experts_none_to_sm12x_w5a8(dispatch, quant_info, cfg).hidden_states
        assert torch.isfinite(out).all()
        rel = _rel_l2(out.double(), ref)
        assert rel <= self.REL_TOL, rel
