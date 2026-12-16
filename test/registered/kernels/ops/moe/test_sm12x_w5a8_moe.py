"""W5A8 (E2M2 5-bit packed + ue8m0 W-scales, e4m3 A + fp32 1x128 scales)
MoE GEMM numerics vs an fp64 oracle over the SAME quantized operands: the
residual is kernel-path error plus bf16 output rounding (measured floor
~1.65e-3), so the gate is 2e-3. Quantizers mirror gemm_dev/w5/test_w5a8.py.
"""

from __future__ import annotations

import ast
import inspect
import os

import pytest
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)):
    pytest.skip("W5A8 cubin is sm_120a", allow_module_level=True)

from sglang.kernels.ops.moe import sm12x_w5a8_moe
from sglang.kernels.ops.moe.sm12x_w5a8_moe import (
    _TILE_M,
    act_quant_scatter,
    is_sm12x_w5a8_available,
    quantize_w5a8,
    silu_mul_quant,
    w5a8_combine,
    w5a8_gemm,
    w5a8_group_prep,
    w5a8_moe_grouped,
)

if not is_sm12x_w5a8_available():
    pytest.skip("sm12x_w5a8_moe cubin unavailable", allow_module_level=True)

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.sm12x_mxfp5 import (
    Sm12xW5A8MoeQuantInfo,
    fused_experts_none_to_sm12x_w5a8,
)
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput

REL_L2_TOL = 2e-3


def _quant_e4m3_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """e4m3 per-1x128 amax/448 quant -- the plain-torch oracle the Triton
    activation kernels are held bit-exact against. The runner used to compute
    activations with exactly this; only the kernels remain on the hot path."""
    m, k = x.shape
    g = x.view(m, k // 128, 128)
    s = (g.abs().amax(-1, keepdim=True) / 448.0).clamp_(min=1e-12)
    q = (g / s).to(torch.float8_e4m3fn)
    return q.view(m, k).view(torch.uint8), s.squeeze(-1).float()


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
    def test_kernel_entry_points_keep_their_debug_decorator(self):
        """:func:`debug_kernel_api` returns the function UNCHANGED when
        SGLANG_KERNEL_API_LOGLEVEL is 0 (kernel_api_logging.py:408), so at the
        default level a lost decorator leaves nothing for introspection or the
        suite to see. Inserting a helper between the decorator and its ``def``
        once left ``w5a8_gemm`` bare, which is precisely the state in which you
        want the logging to exist: debugging a kernel crash. Checked on the AST,
        because the live object is indistinguishable from the undecorated one
        until logging is turned on."""
        tree = ast.parse(inspect.getsource(sm12x_w5a8_moe))
        decorators = {
            node.name: [ast.unparse(d) for d in node.decorator_list]
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        for name in (
            "w5a8_gemm",
            "w5a8_moe_grouped",
            "act_quant_scatter",
            "silu_mul_quant",
            "w5a8_combine",
        ):
            assert "debug_kernel_api" in decorators[name], (
                f"{name} lost its @debug_kernel_api"
            )
        assert decorators["_require_flat"] == [], (
            "a helper inserted above a decorated function tends to steal its decorator"
        )

    def test_cubin_wrappers_reject_strided_arguments(self):
        """The cubin wrappers must refuse a strided view, naming the argument,
        before they allocate.

        The C++ binding already rejects a non-contiguous tensor it verifies
        (jit/include/sgl_kernel/tensor.h: RuntimeCheck(view.is_contiguous())
        whenever the binding declares no .with_strides()), so nothing is silently
        misread here. What the Python guard buys: a ValueError naming the
        argument, raised before the split-K pick, the workspace allocation and --
        on the grouped path -- the Bp reshape, which copies a strided [E, N, 5K/8]
        into a contiguous [E*N, 5K/8] and so is the one case the binding could
        never have seen. One case per argument, each with the right shape and a
        stride the shape guard cannot see."""
        k, n, rows = 256, 64, 16
        ok = {
            "A_u8": torch.zeros(rows, k, dtype=torch.uint8, device="cuda"),
            "Bp": torch.zeros(n, 5 * k // 8, dtype=torch.uint8, device="cuda"),
            "C": torch.zeros(rows, n, dtype=torch.bfloat16, device="cuda"),
            "a_s": torch.zeros(rows, k // 128, dtype=torch.float32, device="cuda"),
            "w_e8": torch.zeros(n // 32, k // 32, dtype=torch.uint8, device="cuda"),
        }
        map_ok = torch.zeros(2, dtype=torch.int32, device="cuda")
        for name, t in list(ok.items()) + [("MAP", map_ok)]:
            if name == "MAP":
                strided = torch.zeros(4, dtype=torch.int32, device="cuda")[::2]
            else:
                wide = torch.zeros(
                    *t.shape[:-1], 2 * t.shape[-1], dtype=t.dtype, device="cuda"
                )
                strided = wide[..., ::2]
            assert strided.shape == t.shape, name
            # Torch skips size-1 dims when computing contiguity, so the fixture
            # needs extent >= 2 on the axis it slices; this asserts it really has
            # a stride, else the guard below would pass vacuously.
            assert not strided.is_contiguous(), f"{name}: fixture not strided"
            args = dict(ok)
            args[name] = strided
            with pytest.raises(ValueError, match=f"^{name} must be contiguous"):
                w5a8_moe_grouped(
                    args["A_u8"],
                    args["Bp"],
                    args["C"],
                    args["a_s"],
                    args["w_e8"],
                    args["MAP"] if name == "MAP" else map_ok,
                    n,
                    k,
                    KS=1,
                )
            if name != "MAP":  # the dense entry has no tile map
                with pytest.raises(ValueError, match=f"^{name} must be contiguous"):
                    w5a8_gemm(
                        args["A_u8"], args["Bp"], args["C"], args["a_s"], args["w_e8"]
                    )
        # A contiguous call must still work: the guard may not reject the shapes
        # or dtypes the cubin actually takes.
        C = torch.zeros(rows, n, dtype=torch.bfloat16, device="cuda")
        w5a8_gemm(ok["A_u8"], ok["Bp"], C, ok["a_s"], ok["w_e8"], KS=1)
        torch.cuda.synchronize()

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
        """Row amplitudes spread over 1e-9 .. 1e4, plus the three rows whose
        group scale is decided by an edge of the quantizer: all-zero (hits the
        1e-12 floor), 1e4 (saturates the code at 448) and 1e-11 (amax/448 =
        2.2e-14, so the floor -- not the amax -- sets the scale; 1e-9 would not
        reach it, 2.2e-12 > 1e-12)."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        scale = torch.pow(10.0, torch.rand(rows, generator=g) * 13 - 9)[:, None]
        x = (torch.randn(rows, cols, generator=g, dtype=torch.float32) * scale).to(
            dtype
        )
        if rows > 2:
            x[0] = 0.0
            x[1] = 1e4
            x[2] = 1e-11
        return x.cuda()

    def test_act_quant_scatter_matches_torch(self):
        """Quantize-and-write-into-the-sorted-row must equal quantizing the
        tokens and gathering them, code for code and scale for scale."""
        for seed, (tokens, topk, h, dt) in enumerate(
            [
                (1, 1, 256, torch.bfloat16),
                (2, 8, 256, torch.bfloat16),
                (4, 8, 256, torch.bfloat16),
                (33, 4, 128, torch.bfloat16),
                (64, 6, 640, torch.bfloat16),  # topk not a power of two
                (64, 10, 640, torch.bfloat16),  # -> tok = slots // topk needs topk
                (4096, 8, 2048, torch.float32),
            ]
        ):
            # The last case is big and full-mantissa on purpose: Triton's "/" on
            # two fp32 tensors is div.full (~1 ulp), and its error only crosses
            # an e4m3 boundary once every few million codes -- and never at all
            # on bf16-sourced activations, whose 8-bit mantissas quantize
            # identically either way (0 diffs over 4.7e7 bf16-derived codes).
            # Sized to 8.4e6 codes because at 4.2e6 a div_rn -> / swap on the
            # *code* quotient produced only ~5 diffs and survived one battery
            # run: the case has to be several times the defect's mean spacing.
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

    def test_act_quant_scatter_with_underbounded_plan(self, monkeypatch):
        """A tiles_cap below the batch's needs drops slots: the plan builder
        leaves their slot_row pointing outside the buffer, so the quantizer must
        skip them instead of storing there. The routing is fixed, not random --
        expert 0 gets exactly four slots, so the plan's 16-row buffer always
        keeps twelve rows nobody claimed and the "stayed zero" half of the check
        cannot pass by covering an empty slice."""
        tokens, topk, h = 64, 4, 256
        ids = torch.full((tokens, topk), 1, dtype=torch.int32)
        # Four slots for expert 0, the rest for expert 1 -- and deliberately NOT
        # slots 0..3. A slot quantizes token `slot // topk`, so slots 0..3 are
        # all token 0, which _stress zeroes; every content assertion below then
        # holds against a q the kernel never wrote (measured: expert 0's rows
        # were four copies of an all-zero quantization). Slots 12/16/20/24 are
        # four DISTINCT ordinary tokens, so q[row] carries four different
        # nonzero code rows and `torch.equal(q[row], codes[tok])` can fail.
        ids.view(-1)[[12, 16, 20, 24]] = 0
        weights = torch.full((tokens, topk), 0.5, dtype=torch.float32)
        plan = w5a8_group_prep(
            ids.cuda(), weights.cuda(), 16, tiles_cap=1, fused=True
        )  # fused=True: only the fused builder tolerates an under-bounding cap
        rows = plan.row_count
        assert rows == _TILE_M  # tiles_cap=1 -> exactly one bucket
        assert (plan.slot_row >= rows).any()  # the bound is actually exercised
        hidden = self._stress(tokens, h, 11, torch.bfloat16)
        q, s = act_quant_scatter(hidden, plan.slot_row, rows, topk)
        codes, scales = _quant_e4m3_rows(hidden.float())
        claimed = plan.slot_row < rows
        row = plan.slot_row[claimed]
        tok = (
            torch.arange(tokens * topk, device="cuda", dtype=torch.int32)[claimed]
            // topk
        )
        assert row.shape[0] == 4  # exactly expert 0's four slots landed
        assert (q[row] != 0).any(), "expert 0's rows are all zero: no content test"
        assert torch.equal(q[row], codes[tok])
        assert torch.equal(s[row], scales[tok])
        untouched = torch.ones(rows, dtype=torch.bool, device="cuda")
        untouched[row] = False
        assert untouched.any()  # a vacuous slice must not pass this test
        assert (q[untouched] == 0).all() and (s[untouched] == 0).all()

        # The bound is two-sided, so a negative row is skipped too. slot_row is a
        # plain map, so a caller (or a future sentinel in the builder) can hold
        # one; torch's a_buf[slot_row] would have read it as "from the end".
        # Neither half of the bound is provable from here -- a write outside the
        # allocation is not observable through q/s -- so the evidence is
        #     PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck \
        #         python <this geometry>
        # which reports 0 errors as written, ~1986 invalid writes with the upper
        # bound deleted and ~18 with only the lower one (counts scale with the
        # number of dropped slots). The assertions below pin the semantics.
        marked = plan.slot_row.clone()
        dropped = int(row[0].item())
        marked[marked == dropped] = -1
        keep = row[1:]  # rank order is expert-local, so the rest are untouched

        # Run the negative-row case with each output buffer sitting between two
        # poisoned canaries. Both halves of the kernel's row bound are memory
        # safety, which the returned tensors cannot show: a store outside the
        # allocation is invisible through q and s, so without this the bound
        # could be deleted and every test would stay green (measured). The
        # sanitizer agrees -- 0 errors as committed, ~1986 invalid writes with
        # the upper bound deleted, ~18 with the lower one at this geometry.
        pads = []
        real_zeros, real_empty = torch.zeros, torch.empty

        def spy(*shape, **kw):
            pad = 4
            full = real_empty(shape[0] + 2 * pad, *shape[1:], **kw)
            full.view(torch.uint8).fill_(0xAA)
            inner = full[pad : pad + shape[0]]
            inner.zero_()  # the wrapper asks for zeros, so inside must be zeros
            pads.append((full, pad))
            return inner

        monkeypatch.setattr(torch, "zeros", spy)
        try:
            q2, s2 = act_quant_scatter(hidden, marked, rows, topk)
        finally:
            monkeypatch.setattr(torch, "zeros", real_zeros)
        # The canary loop below inspects exactly what the spy intercepted, so an
        # empty intercept set would silently disarm it -- e.g. if the wrapper
        # allocated with torch.empty(...).zero_() instead. Measured: with that
        # swap alone (and the lower row bound also deleted) the suite stayed
        # 16/16 green.
        assert len(pads) == 2, (
            f"expected q and s from torch.zeros, intercepted {len(pads)} "
            "allocation(s); the wrapper no longer allocates as this test assumes"
        )
        for full, pad in pads:
            head, tail = full[:pad], full[pad + rows :]
            assert (head.view(torch.uint8) == 0xAA).all(), "a store escaped below"
            assert (tail.view(torch.uint8) == 0xAA).all(), "a store escaped above"
        # Canaries first, semantic asserts after: with the upper bound deleted
        # the writes that escape are rows 16..267, not the `dropped` row (which
        # is one of expert 0's kept rows 0..3), so the assert below would fire
        # only because a wandered write also touched `s` -- it would report "a
        # row changed" instead of "a store went out of bounds".
        assert torch.equal(q2[keep], q[keep]) and torch.equal(s2[keep], s[keep])
        assert (q2[dropped] == 0).all() and (s2[dropped] == 0).all()

    def test_activation_wrappers_reject_mismatched_shapes(self):
        """Each kernel addresses its tensors flat, so every extent it assumes is
        a contract; the plain-torch path it replaced raised on all of these, and
        silu_mul_quant's outputs are torch.empty -- an unchecked i would hand
        gemm2 uninitialized codes instead of an error."""
        h = torch.zeros(2, 256, dtype=torch.bfloat16, device="cuda")
        slot = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        c1 = torch.zeros(2, 512, dtype=torch.bfloat16, device="cuda")
        w = torch.ones(2, dtype=torch.float32, device="cuda")
        with pytest.raises(ValueError, match="hidden size"):
            act_quant_scatter(
                torch.zeros(2, 250, dtype=torch.bfloat16, device="cuda"), slot, 2, 2
            )
        with pytest.raises(ValueError, match="slot_row"):
            act_quant_scatter(
                h, torch.tensor([0], dtype=torch.int32, device="cuda"), 2, 2
            )
        # A 2-D map with the RIGHT number of entries: only the ndim clause is
        # breached, so this is the case that falsifies it. (match="1-D" is the
        # ndim message alone; "slot_row" appears in both messages.)
        with pytest.raises(ValueError, match="1-D"):
            act_quant_scatter(
                h,
                torch.tensor([[0, 1], [0, 1]], dtype=torch.int32, device="cuda"),
                2,
                2,
            )
        # i % 128 and n13 != 2*i share one message, so a case that violates BOTH
        # cannot falsify the first clause alone. Here n13 == 2*i exactly, so the
        # only breach is i % 128 -- deleting that clause must turn this RED.
        with pytest.raises(ValueError, match="128"):
            silu_mul_quant(
                torch.zeros(2, 254, dtype=torch.bfloat16, device="cuda"), w, 127
            )
        with pytest.raises(ValueError, match="2\\*"):
            silu_mul_quant(c1, w, 127)
        with pytest.raises(ValueError, match="2\\*"):
            silu_mul_quant(
                torch.zeros(2, 384, dtype=torch.bfloat16, device="cuda"), w, 128
            )
        with pytest.raises(ValueError, match="weights"):
            silu_mul_quant(c1, torch.ones(1, dtype=torch.float32, device="cuda"), 256)
        # ... and the over-long case, which is the silent one: a longer map still
        # fills every row it addresses, it just labels them wrong.
        with pytest.raises(ValueError, match="weights"):
            silu_mul_quant(c1, torch.ones(4, dtype=torch.float32, device="cuda"), 256)
        with pytest.raises(ValueError, match="weights"):
            silu_mul_quant(
                c1, torch.ones(2, 2, dtype=torch.float32, device="cuda"), 256
            )
        # The valid map is indexed per row, so a wrong length or a 2-D shape
        # silently masks the wrong rows -- and no other test passes one at all.
        # The two clauses get one case each: (3,) breaches only the length, and
        # (1, 2) has numel == rows so it breaches only ndim.
        with pytest.raises(ValueError, match="valid"):
            silu_mul_quant(
                c1, w, 256, valid=torch.ones(3, dtype=torch.bool, device="cuda")
            )
        with pytest.raises(ValueError, match="valid"):
            silu_mul_quant(
                c1, w, 256, valid=torch.ones(1, 2, dtype=torch.bool, device="cuda")
            )

    def test_silu_mul_quant_matches_torch(self):
        """SwiGLU + e4m3 requant + router weight folded into the scale, against
        silu, the fp32 multiply, _quant_e4m3_rows and the scale multiply.

        Sized for the defect that matters here: ``y`` is full-mantissa fp32 even
        when c1 is bf16, and a ~1-ulp division error flips an e4m3 code only a
        few times per million codes, so the (8192, 640) case carries the check --
        5.2e6 codes, where the 1.3e5 of the smaller cases cannot see it at all.
        Zero weights (padding rows) and a zero input row are part of the case
        too, but placed past the _stress specials: on a zero-weight row the
        scale is exactly +0.0 on both sides, so those rows compare nothing.
        """
        for seed, (rows, i) in enumerate(
            [(16, 256), (528, 128), (33, 640), (1, 256), (257, 128), (8192, 640)]
        ):
            c1 = self._stress(rows, 2 * i, seed + 300)
            g = torch.Generator(device="cpu").manual_seed(seed + 400)
            w = torch.rand(rows, generator=g).float().cuda()
            zeroed = slice(max(3, rows // 2), None)  # clear of the _stress rows
            w[zeroed] = 0.0
            inter = F.silu(c1[:, :i].float()) * c1[:, i:].float()
            ref_q, ref_s = _quant_e4m3_rows(inter)
            ref_s = ref_s * w.unsqueeze(-1)
            q, s = silu_mul_quant(c1, w, i)
            assert torch.equal(q, ref_q), f"codes differ at rows={rows}"
            assert torch.equal(s, ref_s), f"scales differ at rows={rows}"
            if w[zeroed].numel():
                assert (s[zeroed] == 0.0).all()
                assert ref_q[zeroed].any()  # codes live: only the scale is zeroed


class TestCombine:
    """The top-k combine: gather each slot's gemm2 row and sum in fixed slot
    order. It replaces ``c2[slot_row].view(t, topk, h).sum(1, dtype=float32)``,
    which materialises a [t*topk, h] bf16 gather (52 MB at T=1024 with top-10
    and h=2560) and reads it back once."""

    @staticmethod
    def _operands(t, topk, h, seed, pad_rows=16, spread=False):
        """c2 plus a slot -> row map. Deliberately NOT a plan: a plan claims
        every row, and the unclaimed tail is what test_read_set covers.

        ``spread`` multiplies each row by 10**-3..10**3. gemm2's real output rows
        all share a scale, so the default is what the layer sees; the spread
        version exists to force catastrophic cancellation inside a top-k sum,
        which is where two fp32 accumulation orders can disagree."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        n = t * topk
        rows = n + pad_rows
        c2 = torch.randn(rows, h, generator=g)
        if spread:
            c2 = c2 * torch.pow(
                10.0, torch.randint(-3, 3, (rows, 1), generator=g).double()
            )
        c2 = c2.to(torch.bfloat16).cuda()
        slot_row = torch.randint(0, rows, (n,), generator=g, dtype=torch.int32).cuda()
        return c2, slot_row

    def test_combine_matches_torch_gather_sum(self):
        """Bit-identical to the expression it replaces at decode sizes. The
        crossover is measured, not derived: torch's own fp32 accumulation order
        over the reduced axis is a ReduceOp internal that depends on the shape
        (it is not sequential, not pairwise, not a warp tree -- all three were
        checked against it), and it is NOT monotone in the size: at the real
        top-10 / h=2560 geometry T=64 agreed while T=32 differed on 3 elements.
        So equality is asserted on operands with the magnitudes gemm2 actually
        produces, over the shapes and seeds below (all bit-identical out to
        T=1024, 2.6M outputs). test_combine_error_is_order_only covers the
        cancellation regime, where no reimplementation of torch's order is safe.
        """
        for seed, (t, topk, h) in enumerate(
            [
                (1, 10, 2560),
                (8, 10, 2560),
                (16, 10, 2560),
                (64, 10, 2560),
                (256, 10, 2560),
                (1024, 10, 2560),
                (1, 1, 128),
                (3, 10, 640),
                (37, 6, 384),
                (16, 8, 256),
            ]
        ):
            for rep in range(2):
                c2, slot_row = self._operands(t, topk, h, 1000 * rep + seed)
                ref = (
                    c2[slot_row.to(torch.int64)]
                    .view(t, topk, h)
                    .sum(1, dtype=torch.float32)
                    .to(torch.bfloat16)
                )
                got = w5a8_combine(c2, slot_row, topk)
                assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8)), (
                    t,
                    topk,
                    h,
                    rep,
                )

    def test_combine_is_a_sequential_fp32_sum(self):
        """The reference that cannot move: one thread per output element walking
        k in slot order means the result must equal an explicit sequential fp32
        accumulation, at ANY magnitudes. Torch's own order over the reduced axis
        is a ReduceOp internal that changes with shape, so bit-equality with
        sum(1, dtype=float32) is an observation about operands (the test above),
        not a contract this kernel could break by being itself."""
        for seed, (t, topk, h) in enumerate(
            [(1, 10, 2560), (32, 10, 2560), (64, 10, 2560), (256, 10, 2560)]
        ):
            c2, slot_row = self._operands(t, topk, h, seed + 40, spread=True)
            rows = slot_row.to(torch.int64).view(t, topk)
            acc = torch.zeros(t, h, dtype=torch.float32, device=c2.device)
            for k in range(topk):
                acc += c2[rows[:, k]].float()
            assert torch.equal(
                w5a8_combine(c2, slot_row, topk).view(torch.uint8),
                acc.to(torch.bfloat16).view(torch.uint8),
            ), (t, topk, h, seed)

    def test_combine_order_is_pinned_by_a_cancelling_pair(self):
        """A sequential reference only pins the ORDER if the other order gives a
        different answer, and on random operands it usually does not: measured,
        a reversed k walk is invisible on 32/32 seeds at t=1 and 15/32 at t=32,
        which is why this fixture is built rather than sampled.

        Slots 0 and 1 are +-2**26, where one fp32 ulp is 4, and the remaining
        slots are 0.1. Walking up k cancels the pair first, so the eight smalls
        survive (0.80078125); walking down k adds them onto 2**26 first, which
        loses them all, and the pair then leaves exactly 0.0. Every element
        discriminates, with no seed involved."""
        t, topk, h = 4, 10, 128
        c2 = torch.zeros(t * topk, h, dtype=torch.bfloat16, device="cuda")
        slot_row = torch.arange(t * topk, dtype=torch.int32, device="cuda")
        view = c2.view(t, topk, h)
        view[:, 0] = 2.0**26
        view[:, 1] = -(2.0**26)
        view[:, 2:] = 0.1
        rows = slot_row.to(torch.int64).view(t, topk)
        fwd = torch.zeros(t, h, dtype=torch.float32, device="cuda")
        rev = torch.zeros(t, h, dtype=torch.float32, device="cuda")
        for k in range(topk):
            fwd += c2[rows[:, k]].float()
        for k in reversed(range(topk)):
            rev += c2[rows[:, k]].float()
        fwd, rev = fwd.to(torch.bfloat16), rev.to(torch.bfloat16)
        # Non-vacuity of the reference pair itself: if these ever agree, the
        # assertion below compares the kernel against a reference it cannot
        # distinguish from its opposite and the order is no longer pinned.
        assert not torch.equal(fwd, rev), "the fixture stopped discriminating order"
        assert (fwd != rev).all()
        assert float(fwd[0, 0]) == 0.80078125 and float(rev[0, 0]) == 0.0
        got = w5a8_combine(c2, slot_row, topk)
        assert torch.equal(got, fwd), "the k walk is no longer slot order"

    def test_combine_error_is_order_only(self):
        """Where the two disagree (measured: T >= 32 at h=2560 with spread
        magnitudes), the fused kernel must be no further from the exact fp64 sum
        than torch is -- i.e. the difference is accumulation ORDER, not accuracy
        -- and the disagreement must stay at the last-ulp level in element count.

        Every constant here is the 32-seed sweep of this geometry, not the three
        seeds below (w5a8_combine_bound.py); each has at least 2x headroom.
        A ratio alone is unusable: err_ref is 0 whenever torch happens to be
        exact, and the measured worst ratio was then 7e22.
        """
        n_sel, worsts = 0, []
        for seed, (t, topk, h) in enumerate(
            [(32, 10, 2560), (256, 10, 2560), (1024, 10, 2560)]
        ):
            c2, slot_row = self._operands(t, topk, h, seed + 60, spread=True)
            exact = (
                c2[slot_row.to(torch.int64)]
                .double()
                .view(t, topk, h)
                .sum(1)
                .to(torch.bfloat16)
                .float()
            )
            ref = (
                c2[slot_row.to(torch.int64)]
                .view(t, topk, h)
                .sum(1, dtype=torch.float32)
                .to(torch.bfloat16)
                .float()
            )
            got = w5a8_combine(c2, slot_row, topk).float()
            scale = exact.abs().clamp_min(1e-6)
            err_got = ((got - exact).abs() / scale).mean().item()
            err_ref = ((ref - exact).abs() / scale).mean().item()
            # Both errors are ~2e-7 (they share the final bf16 rounding, so only
            # the order-induced extra rounding shows up). The factor of 8 covers a
            # measured ratio of 4.0; the floor covers the err_ref == 0 case, where
            # err_got stayed at or below 2.7e-7.
            assert err_got <= 8 * err_ref + 1e-6, (err_got, err_ref)
            diff = got.to(torch.bfloat16) != ref.to(torch.bfloat16)
            frac = diff.float().mean().item()
            # Measured max 4.9e-5.
            assert frac < 1e-4, frac
            # Every differing element must be a rounding step apart at ITS OWN
            # magnitude; a cancellation element (|sum| far below the terms) can
            # be more, so exclude those by the term-magnitude floor.
            terms = c2[slot_row.to(torch.int64)].float().view(t, topk, h).abs().amax(1)
            solid = ref.abs() > 1e-3 * terms
            # step is HALF a bf16 ulp (2**floor(log2|x| - 8)), so 4.0 means 2 ulp.
            # The sweep's max is exactly 2.000 -- one ulp -- on all three shapes.
            step = torch.ldexp(
                torch.ones_like(ref), ref.abs().clamp_min(1e-30).log2().floor() - 8
            )
            sel = diff & solid
            n_sel += int(sel.sum())
            if sel.any():
                worsts.append(((got - ref).abs() / step)[sel])
        # Pooled over the loop, and with the sample size asserted: at the shipped
        # seeds the per-shape selection is only 1, 5 and 13 elements out of
        # t*topk*h = 819200 / 6553600 / 26214400, and it is empty on 18/32 seeds
        # at T=32 -- a max over one element, or over nothing, is not a bound.
        assert n_sel >= 8, f"only {n_sel} differing elements to measure"
        worst = torch.cat(worsts).max().item()
        # Measured max exactly 2.000 (one ulp); 4.0 leaves one ulp of headroom.
        assert worst <= 4.0, worst

    def test_combine_store_stays_inside_its_rows(self, monkeypatch):
        """The store needs its own column bound: with h=640 the second tile is
        512 lanes wide and only 128 live, so an unmasked store writes 384
        elements past the row. Nothing else in the suite sees that -- deleting
        the store mask left every other combine test green while
        compute-sanitizer reported 12 invalid 8-byte writes for the same variant.

        One token, and a second physical row behind it as the canary: padding the
        columns instead would not work, because the kernel addresses OUT flat and
        a column-padded view has the wrong strides."""
        t, topk, h = 1, 2, 640  # h is not a multiple of the 512-wide column tile
        c2, slot_row = self._operands(t, topk, h, 12)
        real_empty, seen = torch.empty, []

        def spy(*size, **kw):
            if len(size) == 2 and size[0] == t and size[1] == h:
                full = real_empty(t + 1, h, **kw)
                full.view(torch.uint8).fill_(0xAA)
                full[:t].zero_()  # the wrapper hands back uninitialized memory
                seen.append(full)
                return full[:t]
            return real_empty(*size, **kw)

        monkeypatch.setattr(torch, "empty", spy)
        try:
            out = w5a8_combine(c2, slot_row, topk)
        finally:
            monkeypatch.setattr(torch, "empty", real_empty)
        # Non-empty interception: an empty `seen` would make the next loop vacuous.
        assert len(seen) == 1, seen
        for full in seen:
            assert (full[t:].view(torch.uint8) == 0xAA).all(), "wrote past the row"
        ref = (
            c2[slot_row.to(torch.int64)].view(t, topk, h).sum(1, dtype=torch.float32)
        ).to(torch.bfloat16)
        assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))

    def test_combine_read_set_is_exactly_the_claimed_rows(self):
        """Unclaimed rows may hold anything, including a previous CUDA-graph
        replay's data or NaN: gemm2 never writes spare-tile rows, and c2 is
        torch.empty now. Poison them and the output must not move."""
        t, topk, h = 64, 8, 512
        c2, slot_row = self._operands(t, topk, h, 77)
        base = w5a8_combine(c2, slot_row, topk)
        poisoned = c2.clone()
        claimed = torch.zeros(c2.shape[0], dtype=torch.bool, device="cuda")
        claimed[slot_row.to(torch.int64)] = True
        assert not claimed.all(), "the fixture must leave rows nobody claims"
        poisoned[~claimed] = float("nan")
        assert torch.equal(
            w5a8_combine(poisoned, slot_row, topk).view(torch.uint8),
            base.view(torch.uint8),
        )

    def test_combine_skips_out_of_range_rows(self):
        """slot_row is a caller-visible map, so a row outside the buffer is
        possible; torch's gather would read a negative index from the END of the
        buffer, silently mixing in another token's row. Contributing 0.0 is the
        safe failure, and it is what the two-sided bound in the kernel gives.

        The out-of-range rows have to read NON-ZERO bytes for this to test
        anything: with a freshly cudaMalloc'd buffer the slack page is zero, so
        removing the bound still produced the right answer. The pool below is
        wider than the view handed to the kernel, so an unbounded read lands on
        7.0 rows instead of on zeros."""
        topk, h = 2, 128
        # Row r of the pool holds the value r, so a read of any row -- including
        # an out-of-range one -- is identifiable in the sum.
        pool = (
            torch.arange(6, dtype=torch.float32, device="cuda")[:, None]
            .expand(6, h)
            .to(torch.bfloat16)
        )
        c2 = pool[:4]  # 4 logical rows, physical rows 4 and 5 right past them
        assert c2.is_contiguous(), "a copied view would hide the out-of-range rows"
        slot_row = torch.tensor(
            [0, 1, 4, 5, -1, 1, 0, 0], dtype=torch.int32, device="cuda"
        )
        got = w5a8_combine(c2, slot_row, topk).float()
        # token 0 = rows 0,1 -> 1.0.  token 1 = rows 4,5: past the buffer, so 0.0
        # (9.0 without the upper bound).  token 2 = rows -1,1: a torch gather
        # would alias -1 to row 3 and give 4.0, the bound makes it 1.0.
        # token 3 = rows 0,0 -> 0.0.
        assert got.shape == (4, h)
        assert torch.equal(
            got,
            torch.tensor([[1.0], [0.0], [1.0], [0.0]], device="cuda")
            .expand(4, h)
            .contiguous(),
        )
        assert pool[4, 0].item() == 4.0, "the sentinel rows must hold real data"
        torch.cuda.synchronize()

    def test_combine_accepts_a_strided_map(self):
        """The kernel indexes the map flat, so a strided one must be normalised
        (act_quant_scatter does the same). Without .contiguous() this reads
        different rows and 1023 of 1024 outputs change."""
        t, topk, h = 8, 2, 128
        c2, packed = self._operands(2 * t, topk, h, 5)
        even = packed[::2]
        assert not even.is_contiguous(), "the fixture must actually be strided"
        assert torch.equal(
            w5a8_combine(c2, even, topk),
            w5a8_combine(c2, even.contiguous(), topk),
        )

    def test_combine_rejects_bad_arguments(self):
        c2 = torch.zeros(8, 128, dtype=torch.bfloat16, device="cuda")
        ok = torch.arange(8, dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match="bf16"):
            w5a8_combine(c2.float(), ok, 2)
        with pytest.raises(ValueError, match="bf16"):
            w5a8_combine(c2[0], ok, 2)
        with pytest.raises(ValueError, match="topk"):
            w5a8_combine(c2, ok[:3], 2)  # length not a multiple of topk
        with pytest.raises(ValueError, match="topk"):
            w5a8_combine(c2, ok, 0)
        with pytest.raises(ValueError, match="1-D"):
            w5a8_combine(c2, ok.view(2, 4), 2)

    def test_combine_is_bitwise_repeatable(self):
        """Fixed order and no atomics: this is what makes a repeated batch
        repeat bit for bit (the index_add_ combine it replaced did not)."""
        c2, slot_row = self._operands(64, 10, 2560, 5)
        base = w5a8_combine(c2, slot_row, 10).view(torch.uint8).clone()
        for _ in range(10):
            assert torch.equal(w5a8_combine(c2, slot_row, 10).view(torch.uint8), base)


class TestUninitializedGemmOutputs:
    """Both GEMM outputs are torch.empty: gemm1 leaves its padding rows and
    spare tiles unwritten, and a CUDA graph replays over pool memory that holds
    the previous batch. Nothing may read those bytes -- silu_mul_quant masks by
    plan.valid_rows and the combine reads only claimed rows."""

    def test_silu_normalises_a_strided_valid_map(self):
        """VALID is indexed by row, so a strided view has to be normalised the
        way c1 and weights are. Measured before the fix: an all-True [rows] view
        with stride 2 passed the shape guard (1-D, right numel) and zeroed every
        odd row, because the kernel walked the storage prefix instead."""
        rows, i = 16, 256
        g = torch.Generator(device="cpu").manual_seed(1)
        c1 = torch.randn(rows, 2 * i, generator=g).to(torch.bfloat16).cuda()
        weights = torch.full((rows,), 0.5, dtype=torch.float32, device="cuda")
        base = torch.ones(2 * rows, dtype=torch.bool, device="cuda")
        base[1::2] = False
        strided = base[::2]  # all True, 1-D, numel == rows, stride 2
        assert not strided.is_contiguous() and bool(strided.all())
        q_s, s_s = silu_mul_quant(c1, weights, i, valid=strided)
        q_c, s_c = silu_mul_quant(c1, weights, i, valid=strided.contiguous())
        assert torch.equal(q_s, q_c) and torch.equal(s_s, s_c), (
            "a strided valid map masked rows by storage position, not by view"
        )
        assert (q_s != 0).any(), "an all-valid map must leave real codes"

    def test_silu_ignores_garbage_on_invalid_rows(self):
        rows, i = 32, 256
        g = torch.Generator(device="cpu").manual_seed(8)
        good = torch.randn(rows, 2 * i, generator=g).to(torch.bfloat16).cuda()
        valid = torch.zeros(rows, dtype=torch.bool, device="cuda")
        # NOT tile-aligned for the default BR=8: rows 5..7 of the first tile stay
        # valid-False, so a kernel that skipped a whole tile on any invalid row
        # would zero rows 0..4 too and fail the torch.equal below.
        valid[:5] = True
        weights = torch.zeros(rows, dtype=torch.float32, device="cuda")
        weights[:5] = 0.5
        for fill in (float("nan"), float("inf"), -float("nan")):
            c1 = good.clone()
            c1[~valid] = fill
            q, s = silu_mul_quant(c1, weights, i, valid=valid)
            q0, s0 = silu_mul_quant(
                torch.where(valid[:, None], good, torch.zeros_like(good)), weights, i
            )
            assert torch.equal(q, q0) and torch.equal(s, s0), f"fill={fill}"
        # Rows the mask keeps must be untouched by the mask path.
        q_plain, s_plain = silu_mul_quant(good, weights, i)
        q_masked, s_masked = silu_mul_quant(good, weights, i, valid=valid)
        assert torch.equal(q_plain[:5], q_masked[:5]) and torch.equal(
            s_plain[:5], s_masked[:5]
        )
        # Rows 5..7 sit in the SAME tile as the valid rows and are still inert:
        # zero codes and a zero scale.
        assert (q_masked[5:] == 0).all() and (s_masked[5:] == 0).all()
        assert not (q_masked[:5] == 0).all(), "the kept rows must be non-trivial"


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
        if os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING") == "1":
            # The documented memory-check recipe (compute-sanitizer +
            # PYTORCH_NO_CUDA_MEMORY_CACHING=1, which is what makes in-segment OOB
            # visible at all) removes the caching allocator, and capture needs its
            # private pool: cudaStreamBeginCapture fails with
            # cudaErrorStreamCaptureUnsupported. Nothing is wrong with the layer --
            # skip rather than report a failure that would send someone hunting a
            # memory bug that is not there.
            pytest.skip("CUDA graph capture needs torch's caching allocator")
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


class TestRequantBackend:
    """The on-the-fly W5A8 arm requantizes a BF16 checkpoint on the GPU while
    ``build_w5_ckpt.py`` produced the same payload on the CPU, so the payload must
    not depend on which backend ran the quantizer."""

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("scale", [1.0, 1e-20, 1e20])
    def test_payload_is_the_same_bytes_on_cpu_and_cuda(self, dtype, scale):
        """The bytes must not depend on which backend ran the quantizer: the
        loader requantizes on the GPU while ``build_w5_ckpt.py`` ran on the CPU.
        This pins CPU/CUDA agreement, not the exponent rule -- a float32
        ``ceil(log2(amax / 6))`` would agree with itself across backends here. The
        guard against a transcendental regression is the ``mant-one-ulp-over``
        digest case. The tiny and huge scales cover an exponent floor/ceiling the
        mid range cannot reach, and one row is zeroed to cover the all-zero tile."""
        g = torch.Generator().manual_seed(4)
        w = torch.randn(64, 96, generator=g, dtype=torch.float32).to(dtype) * scale
        w[0] = 0.0
        w[1, 0] = 1e-30 if scale == 1.0 else scale * 1e-30
        cpu_packed, cpu_scale = quantize_w5a8(w)
        cuda_packed, cuda_scale = quantize_w5a8(w.cuda())
        assert torch.equal(cpu_packed, cuda_packed.cpu())
        assert torch.equal(cpu_scale, cuda_scale.cpu())

    def test_a_float64_weight_takes_the_float64_path_and_agrees(self):
        """The producer runs in float64; a float64 weight must reach the same
        bytes as the float32 bulk path the loader uses."""
        g = torch.Generator().manual_seed(11)
        w = torch.randn(64, 96, generator=g, dtype=torch.float32)
        packed32, scale32 = quantize_w5a8(w)
        packed64, scale64 = quantize_w5a8(w.double())
        assert torch.equal(packed32, packed64)
        assert torch.equal(scale32, scale64)


class TestPrewarm:
    """``prewarm_sm12x_w5a8`` (called from the W5A8 method's create_weights)
    must pay the cubin-load + Triton-compile cost on an unfilled payload, be
    idempotent per geometry, and never raise: the first real forward is still
    the authoritative error path."""

    # Satisfies the cubin band: K%128==0, 5K/8 % 16 == 0, N%32==0.
    E, H, I, TOPK = 16, 256, 256, 8

    def _layer(self, device):
        from types import SimpleNamespace

        from sglang.srt.layers.moe.moe_runner.sm12x_mxfp5 import _PREWARMED

        e, h, i = self.E, self.H, self.I
        layer = SimpleNamespace()
        layer.w13_weight = torch.zeros(
            e, 2 * i, 5 * h // 8, dtype=torch.uint8, device=device
        )
        layer.w13_weight_scale_e8 = torch.full(
            (e, 2 * i // 32, h // 32), 127, dtype=torch.uint8, device=device
        )
        layer.w2_weight = torch.zeros(
            e, h, 5 * i // 8, dtype=torch.uint8, device=device
        )
        layer.w2_weight_scale_e8 = torch.full(
            (e, h // 32, i // 32), 127, dtype=torch.uint8, device=device
        )
        layer.moe_runner_config = MoeRunnerConfig(
            num_experts=e,
            hidden_size=h,
            intermediate_size_per_partition=i,
            top_k=self.TOPK,
            num_fused_shared_experts=0,
            activation="silu",
            is_gated=True,
        )
        key = (
            layer.w13_weight.device.index,
            tuple(layer.w13_weight.shape),
            tuple(layer.w2_weight.shape),
            self.TOPK,
        )
        _PREWARMED.discard(key)
        return layer, key

    def test_prewarm_warms_once_per_geometry(self, monkeypatch):
        import sglang.srt.layers.moe.moe_runner.sm12x_mxfp5 as runner_mod

        layer, key = self._layer("cuda")
        calls = []
        real = runner_mod.fused_experts_none_to_sm12x_w5a8

        def counting(*args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)

        monkeypatch.setattr(runner_mod, "fused_experts_none_to_sm12x_w5a8", counting)
        runner_mod.prewarm_sm12x_w5a8(layer)
        assert len(calls) == 1, "the 1-token warmup forward did not run"
        assert key in runner_mod._PREWARMED
        runner_mod.prewarm_sm12x_w5a8(layer)
        assert len(calls) == 1, "a warmed geometry must not launch again"
        runner_mod._PREWARMED.discard(key)

    def test_prewarm_is_a_noop_off_cuda(self):
        from sglang.srt.layers.moe.moe_runner.sm12x_mxfp5 import (
            _PREWARMED,
            prewarm_sm12x_w5a8,
        )

        layer, key = self._layer("meta")
        prewarm_sm12x_w5a8(layer)  # meta-device construction must not JIT
        assert key not in _PREWARMED

    def test_prewarm_swallows_a_kernel_failure(self, monkeypatch):
        import sglang.kernels.ops.moe.sm12x_w5a8_moe as kmod
        import sglang.srt.layers.moe.moe_runner.sm12x_mxfp5 as runner_mod

        layer, key = self._layer("cuda")
        monkeypatch.setattr(kmod, "is_sm12x_w5a8_available", lambda: False)
        runner_mod.prewarm_sm12x_w5a8(layer)  # must not raise
        assert key not in runner_mod._PREWARMED

        monkeypatch.setattr(kmod, "is_sm12x_w5a8_available", lambda: True)
        monkeypatch.setattr(
            kmod, "w5a8_group_prep", lambda *a, **k: (_ for _ in ()).throw(RuntimeError)
        )
        runner_mod.prewarm_sm12x_w5a8(layer)  # broken pipeline: still no raise
        assert key not in runner_mod._PREWARMED
