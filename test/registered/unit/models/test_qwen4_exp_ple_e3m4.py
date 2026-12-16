"""fp8_e3m4 storage for the offloaded Qwen4-Exp PLE table.

The checkpoint holds each shard's codes as one 4-bit value per byte
(s|eee|mmmm, exponent bias 3) in a float8_e4m3fn container, plus one float32
scale per row, produced by an offline per-row 21-divisor sweep (ReMe
digest/tasks/ple-fp8-e3m4-per-row-20261216). The container dtype is a byte
carrier, not the format: a gather that decoded these bytes as e4m3 would serve
silently wrong embeddings, so this test pins the serving side -- the Triton
gather's decode, its per-row scale, and the config gate that selects them.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.srt.layers.fp8_lm_head import _e3m4_tables
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.layers.vocab_parallel_embedding import (
    VocabParallelEmbeddingShardIndices,
)
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpPinnedHostEmbedding,
    _ple_table_is_e3m4,
    _ple_table_is_fp8,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_accelerator = torch.accelerator.current_accelerator()
DEVICE = _accelerator.type if _accelerator is not None else None

pytestmark = pytest.mark.skipif(DEVICE is None, reason="a device is required.")

# The positive branch of the fp8_e3m4 code grid, code = (sign << 7) |
# (exponent << 4) | mantissa. Taken from the decoder the serving path is
# required to match (_e3m4_tables, shared by fp8_lm_head and the sm120 e3m4
# GEMV kernels) rather than re-derived here: a locally derived grid would
# agree with this file's own expectations instead of with the format, which is
# exactly how a wrong subnormal step could pass every test below. Code 127 is
# the format's single NaN, so only codes 0..126 are finite.
E3M4_POS_MAGNITUDES, E3M4_MIDPOINTS = _e3m4_tables()
E3M4_MAGNITUDES = torch.cat([E3M4_POS_MAGNITUDES, torch.tensor([float("nan")])]).to(
    torch.float32
)
# The 127 finite magnitudes; the quantizer may only pick from these.
E3M4_FINITE = E3M4_MAGNITUDES[:127]


def quantize_e3m4_rows(values: torch.Tensor, *, scale_rel: float = 7.5):
    """values [N, D] fp32 -> (uint8 e3m4 codes [N, D], fp32 scales [N,1]) in the
    offline builder's layout, plus the bf16 dequant reference.

    Uses the fixed amax*7.5/30 divisor rather than the builder's 21-divisor
    sweep: the sweep only picks the scale, and what is under test here is how
    the gather reads back whatever scale and codes a builder wrote. Pass
    scale_rel=7.5/8 to exercise the top binades too -- the default divisor
    caps |u| at 4.0, which never reaches codes for magnitudes 8..30.
    """
    scales = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) * scale_rel / 30.0
    u = (values / scales).clamp(-30.0, 30.0)
    grid = E3M4_FINITE.to(values.device)
    # argmin over the 127 finite magnitudes only: code 127 is NaN and
    # must never be emitted.
    codes = (u.abs().unsqueeze(-1) - grid).abs().argmin(dim=-1).to(torch.int32)
    codes = codes | torch.where(u < 0, 128, 0).to(torch.int32)
    # grid holds magnitudes only; the sign lives in bit 7 of the code.
    # Index by the magnitude code: bit 7 of ``codes`` is the sign, and the grid
    # holds the 127 finite magnitudes only.
    ref = torch.sign(u) * grid[codes.bitwise_and(127).to(torch.long)] * scales
    return codes.to(torch.uint8), scales, ref.to(torch.bfloat16)


def _make_e3m4_source(*, embedding_dim=160, vocab_start=0, vocab_end=8):
    local_rows = vocab_end - vocab_start
    weight = nn.Parameter(
        torch.zeros(
            (local_rows, embedding_dim), dtype=torch.float8_e4m3fn, device=DEVICE
        ),
        requires_grad=False,
    )
    set_weight_attrs(
        weight,
        {
            "input_dim": 1,
            "output_dim": 0,
            "weight_loader": lambda *_a, **_k: None,
        },
    )
    shard_indices = VocabParallelEmbeddingShardIndices(
        padded_org_vocab_start_index=vocab_start,
        padded_org_vocab_end_index=vocab_end,
        padded_added_vocab_start_index=vocab_end,
        padded_added_vocab_end_index=vocab_end,
        org_vocab_start_index=vocab_start,
        org_vocab_end_index=vocab_end,
        added_vocab_start_index=vocab_end,
        added_vocab_end_index=vocab_end,
    )
    return SimpleNamespace(
        weight=weight,
        quant_config=None,
        enable_tp=True,
        use_attn_tp_group=False,
        tp_size=1,
        num_embeddings=vocab_end,
        org_vocab_size=vocab_end,
        padding_size=1,
        num_added_embeddings=0,
        use_presharded_weights=False,
        org_vocab_size_padded=vocab_end,
        num_embeddings_padded=vocab_end,
        shard_indices=shard_indices,
        embedding_dim=embedding_dim,
        weight_scale=torch.ones(1, dtype=torch.bfloat16, device=DEVICE),
        quant_method=UnquantizedEmbeddingMethod(),
        num_embeddings_per_partition=local_rows,
        num_org_embeddings_per_partition=local_rows,
        num_added_embeddings_per_partition=0,
    )


def test_e3m4_code_grid_matches_the_format_spec():
    """The grid the test decodes with must be the format's own: scaled by
    2**(7-e), each binade's magnitudes are exactly the integers 16..31."""
    assert E3M4_MAGNITUDES.shape == (128,)
    assert E3M4_MAGNITUDES[0] == 0.0
    assert E3M4_MAGNITUDES[1] == 2.0**-6  # smallest subnormal
    assert E3M4_MAGNITUDES[15] == 15.0 * 2.0**-6  # largest subnormal
    assert E3M4_MAGNITUDES[16] == 0.25  # smallest normal, 2**(1-3)
    assert E3M4_MAGNITUDES[48] == 1.0
    assert E3M4_MAGNITUDES[126] == 30.0  # largest finite
    assert torch.isnan(E3M4_MAGNITUDES[127])  # the format's single NaN code
    # Normals: scaling a binade by 2**(7-e) leaves the integers 16..31, i.e.
    # the mantissa step is 1/16 of the binade. Binade 7 is the exception: its
    # last code (127) is NaN, so the ladder stops at 30. Subnormals: 2**6
    # leaves 0..15, and the largest subnormal must stay below (contiguous with)
    # the smallest normal -- a 2**-10 step would leave a 16x gap.
    for e in range(1, 8):
        row = E3M4_MAGNITUDES[16 * e : 16 * (e + 1)] * (2.0 ** (7 - e))
        want = torch.arange(16.0, 32.0) if e < 7 else torch.arange(16.0, 31.0)
        assert torch.equal(row[: want.numel()], want), f"binade {e}"
        if e == 7:
            assert torch.isnan(row[-1])
    sub = E3M4_MAGNITUDES[:16] * (2.0**6)
    assert torch.equal(sub, torch.arange(16, dtype=torch.float32))
    assert E3M4_MAGNITUDES[15] < E3M4_MAGNITUDES[16]


def test_e3m4_gather_matches_dequant_reference():
    torch.manual_seed(0)
    embedding_dim = 160
    rows = torch.randn(8, embedding_dim, device=DEVICE) * torch.exp(
        torch.randn(8, 1, device=DEVICE) * 3
    )
    codes, scales, ref = quantize_e3m4_rows(rows, scale_rel=7.5 / 8)
    offloaded = Qwen4ExpPinnedHostEmbedding(_make_e3m4_source(), is_e3m4=True)
    offloaded.weight.view(torch.uint8).copy_(codes.to(offloaded.weight.device))
    offloaded.row_scales.copy_(scales.to(offloaded.row_scales.device))

    ids = torch.tensor([[0, 7, 3], [4, 1, 6]], device=DEVICE)
    # Bit-exact: a decoder that merely approximates the grid differs in the
    # last bf16 bits, which is the failure this guards.
    torch.testing.assert_close(
        offloaded.gather(ids),
        ref.index_select(0, ids.flatten()).reshape(2, 3, embedding_dim),
        rtol=0,
        atol=0,
    )


def test_e3m4_gather_tp_shard_boundaries():
    torch.manual_seed(1)
    rows = torch.randn(4, 160, device=DEVICE)
    codes, scales, ref = quantize_e3m4_rows(rows)
    # This rank owns the vocabulary window [4, 8).
    offloaded = Qwen4ExpPinnedHostEmbedding(
        _make_e3m4_source(vocab_start=4, vocab_end=8), is_e3m4=True
    )
    offloaded.weight.view(torch.uint8).copy_(codes.to(offloaded.weight.device))
    offloaded.row_scales.copy_(scales.to(offloaded.row_scales.device))

    out = offloaded.gather(torch.tensor([[-1, 3, 4], [7, 8, 100]], device=DEVICE))
    torch.testing.assert_close(out[0, 2], ref[0], rtol=0, atol=0)  # global 4 -> row 0
    torch.testing.assert_close(out[1, 0], ref[3], rtol=0, atol=0)  # global 7 -> row 3
    assert torch.count_nonzero(out[0, :2]) == 0  # 3 and below: other shard
    assert torch.count_nonzero(out[1, 1:]) == 0  # 8 and 100: out of vocabulary


def test_e3m4_config_gate_and_guards():
    from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig

    cfg = Qwen4ExpTextConfig(
        vocab_size=64,
        hidden_size=16,
        hc_count=2,
        ple_embed_dim=64,
        ple_embedding_dtype="fp8_e3m4",
    )
    assert _ple_table_is_e3m4(cfg)
    # Same container dtype as fp8_e4m3, so the routes must stay disjoint. Pass a
    # real Fp8Config: with quant_config=None the fp8 predicate returns False
    # before it ever consults the config, so None cannot show the two are apart.
    from sglang.srt.layers.quantization.fp8 import Fp8Config

    plain = Qwen4ExpTextConfig(
        vocab_size=64, hidden_size=16, hc_count=2, ple_embed_dim=64
    )
    assert _ple_table_is_fp8(plain, Fp8Config(), "model.ngram_embedding")
    assert not _ple_table_is_fp8(cfg, Fp8Config(), "model.ngram_embedding")
    # A typo must fail loudly rather than fall through to the bf16 table.
    with pytest.raises(ValueError, match="ple_embedding_dtype"):
        Qwen4ExpTextConfig(
            vocab_size=64,
            hidden_size=16,
            hc_count=2,
            ple_embed_dim=64,
            ple_embedding_dtype="fp8-e3m4",
        )
    assert not _ple_table_is_e3m4(plain)
    assert not _ple_table_is_fp8(plain, None, "model.ngram_embedding")

    bf16 = _make_e3m4_source()
    bf16.weight = nn.Parameter(
        torch.zeros((8, 160), dtype=torch.bfloat16, device=DEVICE), requires_grad=False
    )
    with pytest.raises(TypeError, match="fp8_e3m4"):
        Qwen4ExpPinnedHostEmbedding(bf16, is_e3m4=True)


def test_ple_table_formats_reject_a_missing_offload_gather(monkeypatch):
    """The packed formats are decoded by the offload gather and by nothing else,
    so both ways of losing that gather must fail at construction instead of
    serving the stored bytes: offload switched off, or hi_engram replacing the
    embedding module (which serves rows as stored, so fp6 needs this gate just as
    much as e3m4 does)."""
    from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig
    from sglang.srt.models import qwen4_exp as qe

    def _cfg(dtype):
        return Qwen4ExpTextConfig(
            vocab_size=64,
            hidden_size=16,
            hc_count=2,
            ple_embed_dim=64,
            ple_embedding_dtype=dtype,
        )

    def _hi_engram(enabled):
        monkeypatch.setattr(
            qe,
            "get_memory",
            lambda: SimpleNamespace(enable_hi_engram=enabled),
        )

    _hi_engram(False)
    for packed in ("fp6_e2m3", "fp8_e3m4"):
        with pytest.raises(ValueError, match="requires ple_offload_embedding"):
            qe._check_ple_table_backend_support(_cfg(packed), offload_embedding=False)
        # Offloaded and no hi_engram: the gather that decodes the rows is present.
        qe._check_ple_table_backend_support(_cfg(packed), offload_embedding=True)

    _hi_engram(True)
    for packed in ("fp6_e2m3", "fp8_e3m4"):
        with pytest.raises(ValueError, match="hi_engram replaces"):
            qe._check_ple_table_backend_support(_cfg(packed), offload_embedding=True)

    # A bf16 table needs neither: it is what hi_engram serves raw, and what an
    # nn.Embedding holds.
    for offload in (False, True):
        qe._check_ple_table_backend_support(_cfg(None), offload_embedding=offload)
        qe._check_ple_table_backend_support(_cfg("bf16"), offload_embedding=offload)


def test_e3m4_flag_drives_row_scales_from_config():
    """The config gate and the wrapper's row-scale allocation must stay wired
    together: dropping is_e3m4= from the construction site loses row_scales,
    takes the e4m3 decode branch, and serves silently wrong embeddings."""
    from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig

    cfg = Qwen4ExpTextConfig(
        vocab_size=64,
        hidden_size=16,
        hc_count=2,
        ple_embed_dim=64,
        ple_embedding_dtype="fp8_e3m4",
    )
    offloaded = Qwen4ExpPinnedHostEmbedding(
        _make_e3m4_source(), is_e3m4=_ple_table_is_e3m4(cfg)
    )
    assert offloaded._has_row_scales
    assert offloaded.row_scales is not None and offloaded.row_scales.numel() == 8
    plain = Qwen4ExpTextConfig(
        vocab_size=64, hidden_size=16, hc_count=2, ple_embed_dim=64
    )
    unflagged = Qwen4ExpPinnedHostEmbedding(
        _make_e3m4_source(), is_e3m4=_ple_table_is_e3m4(plain)
    )
    assert not unflagged._has_row_scales and unflagged.row_scales is None


def test_e3m4_file_backend_table_tag_differs_from_fp8(monkeypatch):
    """The file backend names its table by shape + dtype + tag, and an e3m4
    table is shape- and dtype-identical to an fp8_e4m3 one, so the tag suffix
    is the only thing that keeps a shared table_dir from handing one format's
    bytes to the other."""
    import sglang.srt.models.qwen4_exp as mod

    tags = []
    real = mod.allocate_ple_host_table

    def spy(*, tag=None, **kwargs):
        tags.append(tag)
        return real(**{**kwargs, "backend": "pinned", "table_dir": None}, tag=tag)

    monkeypatch.setattr(mod, "allocate_ple_host_table", spy)
    Qwen4ExpPinnedHostEmbedding(_make_e3m4_source(), is_e3m4=True, backend="file")
    Qwen4ExpPinnedHostEmbedding(_make_e3m4_source(), is_e3m4=False, backend="file")
    assert len(tags) == 2 and tags[0] != tags[1], tags
    assert tags[0].endswith("-fp8e3m4") and not tags[1].endswith("-fp8e3m4")


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
