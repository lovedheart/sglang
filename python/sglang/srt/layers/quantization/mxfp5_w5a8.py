# SPDX-License-Identifier: Apache-2.0
"""W5A8 (a.k.a. MXFP5) MoE checkpoints: E2M2 weight codes + ue8m0 block scales.

Per expert projection a checkpoint stores ``.weight`` = uint8 ``[N, 5K/8]``
(E2M2 codes, 8 codes per 5 bytes, LSB-first) and ``.weight_scale_e8`` = uint8
``[N/32, K/32]`` (bias-127 exponent of the power-of-two scale
``2 ** ceil(log2(amax / 6))`` of each 32x32 block), plus an
``hf_quant_config.json`` with ``quant_algo = W5A8_E2M2_UE8M0``.
``sm12x_w5a8_moe.quantize_w5a8`` reproduces those bytes exactly, which is what
lets a BF16 checkpoint be quantized at load time instead (see
``Mxfp5W5A8MoEMethod._requant_from_bf16``).  The rule is nearest-of-16 E2M2
signed-magnitude codes with **ties toward zero** (an exact midpoint keeps the
smaller magnitude; ties are 1.9% of a real expert's elements), -0 folded into
+0, eight codes per five bytes LSB-first.

Only the routed-expert projections are quantized; attention, dense MLP and
shared-expert weights stay in the checkpoint's own BF16, so every non-FusedMoE
layer is handed back to the unquantized method.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

import torch

from sglang.kernels.ops.moe.sm12x_w5a8_moe import quantize_w5a8
from sglang.srt.environ import envs
from sglang.srt.layers.moe import MoeRunner, MoeRunnerConfig
from sglang.srt.layers.moe.utils import (
    MoeRunnerBackend,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

W5A8_QUANT_ALGO = "W5A8_E2M2_UE8M0"

# Scale grid of the producer: one ue8m0 per (32 rows x 32 cols) block.
_W5_BLOCK = 32
# Eight E2M2 codes per five packed bytes along K, so a K-wide row costs 5K/8
# bytes. The kernel reads rows with a 16-byte-aligned stride.
_PACKED_NUM = 5
_PACKED_DEN = 8
_KERNEL_K_MULTIPLE = 128
_PACKED_ROW_BYTES = 16
# ue8m0 (bias-127) for a factor of exactly 1.0: the neutral scale for blocks a
# given rank never writes.
_UE8M0_ONE = 127


def _packed_cols(k: int, what: str) -> int:
    """Packed row width for a K-wide weight, or the error explaining why the
    W5A8 kernels cannot consume that K."""
    if k % _KERNEL_K_MULTIPLE != 0:
        raise NotImplementedError(
            f"W5A8 needs {what} = {k} to be a multiple of "
            f"{_KERNEL_K_MULTIPLE} (scale grid + kernel K tiling)."
        )
    packed = _PACKED_NUM * k // _PACKED_DEN
    if packed % _PACKED_ROW_BYTES != 0:
        raise NotImplementedError(
            f"W5A8 needs the packed row stride of {what} = {k} ({packed} B) to "
            f"be a multiple of {_PACKED_ROW_BYTES} bytes."
        )
    return packed


# A BF16 source names one MoE layer's experts either under the MLP
# (`layers.<id>.mlp.experts.`, HF/ModelOpt's spelling) or bare
# (`layers.<id>.experts.`). Which spelling the *served* module tree uses says
# nothing about the source, which a different tool produced, so both are probed.
# A source weight must still be a plain float matrix; is_floating_point() alone
# would accept float8_e4m3fn, i.e. an already-quantized checkpoint.
FLOAT_SOURCE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


_SOURCE_EXPERT_BASES = ("layers.{id}.mlp.experts.", "layers.{id}.experts.")


def source_expert_keys(weight_map: Dict[str, Any], layer_id: int):
    """``({suffix: key}, base)`` for one layer's expert tensors in a safetensors
    ``weight_map``, ``suffix`` being what follows ``base``. Draft (``mtp.layers``
    with the same id) tensors are skipped: they hold a different tensor. Built in
    one pass so that requantizing a layer does not scan the whole index per
    expert -- a 61-layer model pays that once per layer instead of 3x per layer."""
    for base in (b.format(id=layer_id) for b in _SOURCE_EXPERT_BASES):
        found: Dict[str, str] = {}
        for key in weight_map:
            if _DRAFT_MOE_PREFIX_RE.search(key):
                continue
            at = key.find(base)
            if (at == 0 or (at > 0 and key[at - 1] == ".")) and at + len(base) < len(
                key
            ):
                found.setdefault(key[at + len(base) :], key)
        if found:
            return found, base
    return {}, ""


class ExpertSource:
    """One MoE layer's BF16 expert weights, read out of a source checkpoint.

    Two layouts exist. ModelOpt's exports store each projection as a single
    ``[E, rows, cols]`` tensor, so an expert is a slice of it; every HF MoE
    export instead gives each expert its own ``gate_proj`` / ``up_proj`` /
    ``down_proj`` matrix. Every arm that requantizes from
    ``SGLANG_SM12X_BF16_SRC`` has to take either, so the layout probe, the
    shard-handle cache and the per-tensor checks live here instead of being
    copied per arm -- the copies had already drifted apart, and one of them
    could not read a stacked source at all.

    Callers must run :meth:`close` in a ``finally``: ``safe_open`` has no
    ``close()``, only ``__exit__``, so the shard handles are held in an
    ExitStack.
    """

    def __init__(
        self,
        label: str,
        src: str,
        layer_id: int,
        num_experts: int,
        device: str = "cpu",
    ):
        from safetensors import safe_open

        self.label = label
        self.src = src
        self.num_experts = num_experts
        self.device = device
        self._safe_open = safe_open
        index_path = os.path.join(src, "model.safetensors.index.json")
        if not os.path.exists(index_path):
            raise RuntimeError(
                f"{label}: SGLANG_SM12X_BF16_SRC={src!r} has no "
                "model.safetensors.index.json, so its experts cannot be read."
            )
        with open(index_path) as fh:
            weight_map = json.load(fh)["weight_map"]
        self.keys, self.base = source_expert_keys(weight_map, layer_id)
        if not self.keys:
            raise RuntimeError(
                f"{label}: SGLANG_SM12X_BF16_SRC={src!r} declares no expert tensors "
                f"under layers.{layer_id}.(mlp.)experts., so this layer cannot be "
                "quantized from it."
            )
        self.stacked = "gate_up_proj" in self.keys
        if not self.stacked:
            missing = {
                f"0.{name}.weight" for name in ("gate_proj", "up_proj", "down_proj")
            } - self.keys.keys()
            if missing:
                raise RuntimeError(
                    f"{label}: SGLANG_SM12X_BF16_SRC={src!r} declares neither the "
                    f"stacked {self.base}gate_up_proj nor the per-expert "
                    f"{self.base}{sorted(missing)[0]}, so this layer cannot be "
                    "quantized from it."
                )
        self._weight_map = weight_map
        self._shards = contextlib.ExitStack()
        self._handles: Dict[str, Any] = {}

    def matrix(self, expert: int, name: str, rows: int, cols: int) -> torch.Tensor:
        """One expert's ``name`` matrix as ``(rows, cols)``, read from the shard
        holding it. ``name`` is ``gate_up_proj`` / ``down_proj`` for a stacked
        source and ``gate_proj`` / ``up_proj`` / ``down_proj`` for a per-expert one.
        """
        suffix = name if self.stacked else f"{expert}.{name}.weight"
        key = self.keys.get(suffix)
        if key is None:
            raise RuntimeError(
                f"{self.label}: {self.src!r} declares no {self.base}{suffix}, so "
                "this layer cannot be quantized from it."
            )
        path = self._weight_map[key]
        path = path if os.path.isabs(path) else os.path.join(self.src, path)
        handle = self._handles.get(path)
        if handle is None:
            handle = self._handles[path] = self._shards.enter_context(
                self._safe_open(path, framework="pt", device=self.device)
            )
        if self.stacked:
            lanes = handle.get_slice(key)
            stored = lanes.get_shape()[0]  # PySafeSlice has no .shape
            if expert >= stored:
                raise RuntimeError(
                    f"{self.label}: {key} stores {stored} experts, fewer than the "
                    f"{self.num_experts} this layer has."
                )
            tensor = lanes[expert]
        else:
            tensor = handle.get_tensor(key)
        if tensor.dtype not in FLOAT_SOURCE_DTYPES:
            raise RuntimeError(
                f"{self.label}: {key} is {tensor.dtype}, not one of "
                f"{[str(d) for d in FLOAT_SOURCE_DTYPES]}; requantizing an "
                "already-quantized source would stack its error on top."
            )
        if tuple(tensor.shape) != (rows, cols):
            raise RuntimeError(
                f"{self.label}: {key} is {tuple(tensor.shape)}, expected "
                f"{(rows, cols)} for {self.base}{suffix}."
            )
        return tensor

    def close(self) -> None:
        """Release the shard handles. Required on the error path too."""
        self._shards.close()


# `layers.<id>.mlp.experts` for most exports, `layers.<id>.experts` for bare-name
# ones; a prefix whose id cannot be read is invisible to the arm. Kept identical
# to modelopt_quant's _MXFP6_MOE_LAYER_RE so the two arms agree.
_W5A8_MOE_LAYER_RE = re.compile(r"layers\.(\d+)(?:\.mlp)?\.experts$")
# A speculative-decode (MTP/NEXTN) subtree renumbers its layers from 0, so the
# ids in SGLANG_SM12X_MXFP5_LAYERS name the target model, never the draft.
_DRAFT_MOE_PREFIX_RE = re.compile(r"(?:^|\.)mtp\.")


def _quantize_expert(
    gate_up: tuple[torch.Tensor, torch.Tensor], down: torch.Tensor
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """One expert's ``(w1, s1, w3, s3, w2, s2)`` payload from its BF16 matrices.

    Split out so the requant loop can run it on a thread pool: ``quantize_w5a8``
    reduces only by ``max`` and is otherwise elementwise, so its result cannot
    depend on the thread count or on which other experts are in flight, and a
    payload quantized in the pool is bit-identical to a serial one. The gate/up
    halves stay separate matrices here, which is what keeps their scale tiles
    row-aligned with the two halves of ``w13``.
    """
    w1, w1_scale = quantize_w5a8(gate_up[0])
    w3, w3_scale = quantize_w5a8(gate_up[1])
    w2, w2_scale = quantize_w5a8(down)
    return w1, w1_scale, w3, w3_scale, w2, w2_scale


# Requantizing a 512-expert layer costs ~1 s of reads against ~110 ms/expert of
# CPU float64 grid math, so the quantizer is the part worth parallelizing. Four
# threads is where the measured speedup flattens on a 16-core host (102 ms/expert
# with one thread, 51 ms with four) while leaving cores for the rest of startup.
_REQUANT_THREADS = 4
_REQUANT_CHUNK = 8


def _requant_threads(num_experts: int) -> int:
    return max(1, min(_REQUANT_THREADS, num_experts, os.cpu_count() or 1))


_LAYER_ID_RE = re.compile(r"[0-9]+")


def parse_layer_ids(spec: str, name: str) -> Set[int]:
    """The layer ids in a comma-separated env value like ``"5,6,7"``. Spaces and
    empty fields are ignored (``"5, 6,"`` is the same list); anything else raises
    naming ``name``, so a typo is never read as a different layer -- ``int()``
    alone would accept ``"-1"`` (which names no layer, so the request would be
    silently dropped) and ``"1_0"`` (which is 10). Both SM12x arms parse their
    list with this so that they cannot disagree about which ids a value names."""
    ids: Set[int] = set()
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if _LAYER_ID_RE.fullmatch(token) is None:
            raise ValueError(f"{name} lists {token!r}, which is not a layer id.")
        ids.add(int(token))
    return ids


def _w5a8_requant_layer_id(prefix: str) -> int:
    """The target-model layer this MoE should requantize from BF16, else -1.

    Gating on the module prefix (not the runtime layer id) is what keeps a
    draft model, whose single layer also carries id 0, off this arm.  An unset
    ``SGLANG_SM12X_MXFP5_LAYERS`` turns the path off; an empty value covers every
    MoE layer; any other value lists the ids.  Both that list and
    ``SGLANG_SM12X_BF16_SRC`` are required -- naming layers without a weight
    source is a configuration mistake, so it warns instead of quietly serving
    zero weights.
    """
    match = _W5A8_MOE_LAYER_RE.search(prefix)
    if match is None or _DRAFT_MOE_PREFIX_RE.search(prefix):
        return -1
    spec = envs.SGLANG_SM12X_MXFP5_LAYERS.get()
    if spec is None:
        return -1
    layer_id = int(match.group(1))
    if spec.strip() and layer_id not in parse_layer_ids(
        spec, "SGLANG_SM12X_MXFP5_LAYERS"
    ):
        return -1
    if not envs.SGLANG_SM12X_BF16_SRC.get():
        logger.warning_once(
            f"SGLANG_SM12X_MXFP5_LAYERS selects MoE layer {layer_id}, but "
            "SGLANG_SM12X_BF16_SRC is unset, so its experts load from the "
            "served checkpoint instead of being requantized from that source."
        )
        return -1
    return layer_id


def _mxfp6_lists(layer_id: int) -> bool:
    """Whether SGLANG_SM12X_MXFP6_LAYERS names this layer id. An unset or empty
    value names none, which is the opposite of the W5A8 list, where empty means
    every MoE layer."""
    spec = envs.SGLANG_SM12X_MXFP6_LAYERS.get() or ""
    return layer_id in parse_layer_ids(spec, "SGLANG_SM12X_MXFP6_LAYERS")


def sm12x_mxfp5_method(prefix: str, host_method) -> Optional[Mxfp5W5A8MoEMethod]:
    """The W5A8 method for a MoE layer listed in SGLANG_SM12X_MXFP5_LAYERS, or
    None, so a model whose checkpoint is NVFP4 (or whose other MoE layers take
    the MXFP6 arm) can run the listed layers on the W5A8 kernels. It works
    because each layer builds its own runner in ``create_moe_runner``, so the
    model's global ``--moe-runner-backend`` only describes the layers that do
    not take this method. ``host_method`` is the method the checkpoint asked
    for: its runner is this layer's host, and a checkpoint that already declares
    MXFP6 for the layer conflicts with the request, like the MXFP6 env list does.
    """
    layer_id = _w5a8_requant_layer_id(prefix)
    if layer_id < 0:
        return None
    claimed_by = (
        "SGLANG_SM12X_MXFP6_LAYERS"
        if _mxfp6_lists(layer_id)
        else (
            "the checkpoint's MXFP6 declaration"
            if getattr(host_method, "mxfp6_baked_layer_id", None) is not None
            else None
        )
    )
    if claimed_by is not None:
        raise ValueError(
            f"MoE layer {layer_id} is claimed by both SGLANG_SM12X_MXFP5_LAYERS "
            f"and {claimed_by}; pick one arm per layer."
        )
    return Mxfp5W5A8MoEMethod(
        prefix=prefix, host_runner_backend=host_method._moe_runner_backend
    )


def _discard_weight(*args, **kwargs) -> None:
    """Weight loader that stores nothing: the requant path supplies the bytes."""


class Mxfp5W5A8Config(QuantizationConfig):
    """Checkpoint contract for the fork's SM12x W5A8 fused MoE kernels."""

    @classmethod
    def get_name(cls) -> str:
        return "mxfp5_w5a8"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        # The fused kernels take BF16 activations and quantize them to e4m3
        # per 1x128 block internally.
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 120

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return ["hf_quant_config.json"]

    @classmethod
    def override_quantization_method(cls, hf_quant_config, user_quant) -> Optional[str]:
        if hf_quant_config is None:
            return None
        section = hf_quant_config.get("quantization", hf_quant_config)
        if not isinstance(section, dict):
            return None
        if str(section.get("quant_algo", "")).upper() == W5A8_QUANT_ALGO:
            return cls.get_name()
        return None

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> Mxfp5W5A8Config:
        # Two spellings of the same declaration: the ``hf_quant_config.json``
        # sidecar nests the recipe under "quantization", while a
        # ``config.json`` quantization_config names only the method -- the
        # packing is fixed by this class, so nothing else needs restating.
        section = config.get("quantization")
        if not isinstance(section, dict):
            section = config
        quant_algo = section.get("quant_algo", W5A8_QUANT_ALGO)
        if str(quant_algo).upper() != W5A8_QUANT_ALGO:
            raise ValueError(
                f"mxfp5_w5a8 got quant_algo {quant_algo!r}; expected {W5A8_QUANT_ALGO}."
            )
        block = list(section.get("block", [_W5_BLOCK, _W5_BLOCK]))
        if block != [_W5_BLOCK, _W5_BLOCK]:
            raise ValueError(
                f"mxfp5_w5a8 supports only a {_W5_BLOCK}x{_W5_BLOCK} scale grid; "
                f"checkpoint declares {block}."
            )
        return cls()

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        if isinstance(layer, FusedMoE):
            return Mxfp5W5A8MoEMethod(prefix=prefix)
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        return None

    def can_fuse_shared_expert(self) -> bool:
        # The fused kernel addresses routed experts only; a shared expert has
        # no slot in the packed payload, and the producer keeps it in BF16.
        return False

    def get_scaled_act_names(self) -> List[str]:
        return []


class Mxfp5W5A8MoEMethod(FusedMoEMethodBase):
    """Load the packed expert payload and run it through the SM12x fused MoE.

    The checkpoint's layout already is the kernel's layout -- 32x32 scale
    blocks, gate rows ahead of up rows -- so loading is a copy and there is no
    dequantization or repacking step. Reached either as the model's method
    (``--quantization mxfp5_w5a8``) or per layer on an NVFP4 model, where
    ``SGLANG_SM12X_MXFP5_LAYERS`` picks the layers and every other MoE layer
    keeps the checkpoint's own method.
    """

    def __init__(self, prefix: str, *, host_runner_backend: Any = None):
        """``host_runner_backend`` is what the rest of the model runs: passed by
        ``sm12x_mxfp5_method`` when a listed layer joins a ``sm12x_nvfp4_bf16``
        model, which stays on its own kernels while this one runs the W5A8 ones
        (each layer makes its own runner). Left unset for
        ``--quantization mxfp5_w5a8``, where the global backend has to be
        ``sm12x_mxfp5`` itself. Both cases need ``SGLANG_SM12X_BF16_SRC``
        whenever the served checkpoint is not already W5A8."""
        super().__init__()
        self.prefix = prefix
        backend = host_runner_backend or get_moe_runner_backend()
        if backend.is_sm12x_mxfp5():
            self._moe_runner_backend = backend
        elif host_runner_backend is not None and backend.is_sm12x_nvfp4_bf16():
            self._moe_runner_backend = MoeRunnerBackend.SM12X_MXFP5
        else:
            if host_runner_backend is not None:
                raise NotImplementedError(
                    "SGLANG_SM12X_MXFP5_LAYERS selects an MoE layer, but the "
                    f"host model runs --moe-runner-backend {backend.value}; the "
                    "W5A8 arm only hosts on sm12x_nvfp4_bf16."
                )
            raise NotImplementedError(
                "quantization=mxfp5_w5a8 has no weight path outside the W5A8 "
                f"kernels; run with --moe-runner-backend sm12x_mxfp5 (got "
                f"{backend.value})."
            )
        if not get_platform().is_sm120:
            raise NotImplementedError(
                "moe_runner_backend=sm12x_mxfp5 requires an SM120/SM121 "
                "(Blackwell GeForce / RTX PRO) GPU."
            )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        if layer.moe_ep_size != 1 or layer.moe_tp_size != 1:
            raise NotImplementedError(
                "mxfp5_w5a8 does not support expert or tensor parallelism "
                f"(got ep={layer.moe_ep_size}, tp={layer.moe_tp_size})."
            )
        if with_bias:
            raise NotImplementedError("the W5A8 kernels take no expert bias.")
        if not layer.moe_runner_config.is_gated:
            raise NotImplementedError("the W5A8 kernels implement gated SwiGLU only.")

        requant_id = _w5a8_requant_layer_id(self.prefix)
        if requant_id >= 0:
            # These four parameters are filled from SGLANG_SM12X_BF16_SRC after
            # loading, so the loader must not touch them: a BF16 checkpoint
            # would hand it gate_proj tensors that cannot fit a uint8 payload,
            # and a W5A8 checkpoint's bytes would be overwritten anyway.
            extra_weight_attrs = {
                **extra_weight_attrs,
                "weight_loader": _discard_weight,
            }
        layer._w5a8_requant_layer_id = requant_id

        self.hidden_size = hidden_size
        self.intermediate_size_per_partition = intermediate_size_per_partition
        hidden_packed = _packed_cols(hidden_size, "hidden_size")
        intermediate_packed = _packed_cols(
            intermediate_size_per_partition, "intermediate_size_per_partition"
        )
        inter_rows = 2 * intermediate_size_per_partition
        scale_dtype = torch.uint8

        # gate/up fusion: the loader writes gate_proj into the first row half
        # and up_proj into the second, which is the kernel's [gate; up] order.
        w13_weight = torch.nn.Parameter(
            torch.zeros(
                layer.num_local_experts, inter_rows, hidden_packed, dtype=torch.uint8
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w13_scale = torch.nn.Parameter(
            torch.full(
                (
                    layer.num_local_experts,
                    inter_rows // _W5_BLOCK,
                    hidden_size // _W5_BLOCK,
                ),
                fill_value=_UE8M0_ONE,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale_e8", w13_scale)
        set_weight_attrs(w13_scale, extra_weight_attrs)
        w13_scale.quant_method = "group"

        w2_weight = torch.nn.Parameter(
            torch.zeros(
                layer.num_local_experts,
                hidden_size,
                intermediate_packed,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        w2_scale = torch.nn.Parameter(
            torch.full(
                (
                    layer.num_local_experts,
                    hidden_size // _W5_BLOCK,
                    intermediate_size_per_partition // _W5_BLOCK,
                ),
                fill_value=_UE8M0_ONE,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale_e8", w2_scale)
        set_weight_attrs(w2_scale, extra_weight_attrs)
        w2_scale.quant_method = "group"

        # An NVFP4 checkpoint also carries the per-tensor globals of the payload this
        # method replaces, and qwen4_exp's loader raises KeyError on a checkpoint
        # tensor with no parameter -- which killed the server at the first W5A8
        # layer. They get a parameter here and are dropped: the W5A8 kernels read
        # the ue8m0 grid above, never a global scale.
        w13_global = torch.nn.Parameter(
            torch.zeros(layer.num_local_experts, 2, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale_2", w13_global)
        set_weight_attrs(w13_global, {"weight_loader": _discard_weight})
        w2_global = torch.nn.Parameter(
            torch.zeros(layer.num_local_experts, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale_2", w2_global)
        set_weight_attrs(w2_global, {"weight_loader": _discard_weight})

    def _requant_from_bf16(self, layer: torch.nn.Module, layer_id: int) -> None:
        """Fill the packed payload and ue8m0 scales from a BF16 checkpoint.

        ``SGLANG_SM12X_BF16_SRC`` names the directory; the served model path may
        be anything (typically the low-bit checkpoint this layer would otherwise
        load), so the experts are read straight from that directory rather than
        from whatever the loader was given.  Requantizing from the served
        low-bit weights would stack their error on top.

        Each projection is quantized on its own, which is bit-identical to
        quantizing the fused ``w13`` matrix: a 32-row scale block never straddles
        the gate/up boundary (the intermediate size is a multiple of 32, checked
        below) and no layout step permutes columns. That also makes the two source
        layouts interchangeable -- a stacked ``gate_up_proj`` is split into its
        halves here, and quantizing those halves apart gives the same bytes as the
        per-expert ``gate_proj`` / ``up_proj`` matrices holding the same rows.
        """
        src = envs.SGLANG_SM12X_BF16_SRC.get()
        intermediate = self.intermediate_size_per_partition
        if intermediate % _W5_BLOCK:
            raise NotImplementedError(
                "mxfp5_w5a8 requantization needs the intermediate size to be a "
                f"multiple of {_W5_BLOCK} so gate and up rows never share a scale "
                f"block (got {intermediate})."
            )
        source = ExpertSource(
            f"W5A8 layer {layer_id}", src, layer_id, layer.num_local_experts
        )
        num_experts = layer.num_local_experts
        try:
            with ThreadPoolExecutor(max_workers=_requant_threads(num_experts)) as pool:
                for start in range(0, num_experts, _REQUANT_CHUNK):
                    # The reads stay on this thread -- ExpertSource caches one handle
                    # per shard, its read path is not known to be thread-safe, and a
                    # chunk bounds how many BF16 experts are in flight -- while the
                    # quantizer, which is what the launch actually waits on, runs on
                    # the pool.
                    pending = []
                    for e in range(start, min(start + _REQUANT_CHUNK, num_experts)):
                        if source.stacked:
                            w13 = source.matrix(
                                e, "gate_up_proj", 2 * intermediate, self.hidden_size
                            )
                            gate_up = (w13[:intermediate], w13[intermediate:])
                        else:
                            gate_up = (
                                source.matrix(
                                    e, "gate_proj", intermediate, self.hidden_size
                                ),
                                source.matrix(
                                    e, "up_proj", intermediate, self.hidden_size
                                ),
                            )
                        down = source.matrix(
                            e, "down_proj", self.hidden_size, intermediate
                        )
                        pending.append(
                            (e, pool.submit(_quantize_expert, gate_up, down))
                        )
                    for e, future in pending:
                        w1, w1_scale, w3, w3_scale, w2, w2_scale = future.result()
                        # w13 is [gate rows; up rows]; its scale grid is block-indexed.
                        layer.w13_weight.data[e, :intermediate] = w1
                        layer.w13_weight.data[e, intermediate:] = w3
                        layer.w13_weight_scale_e8.data[
                            e, : intermediate // _W5_BLOCK
                        ] = w1_scale
                        layer.w13_weight_scale_e8.data[
                            e, intermediate // _W5_BLOCK :
                        ] = w3_scale
                        layer.w2_weight.data[e] = w2
                        layer.w2_weight_scale_e8.data[e] = w2_scale
        finally:
            source.close()
        logger.info(
            "mxfp5_w5a8 layer %d: quantized %d experts from %s",
            layer_id,
            layer.num_local_experts,
            src,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Fail on a payload that does not match the kernel contract.

        The checkpoint grid is the kernel grid, so this validates rather than
        transforms: the shapes below are what the fused func derives its
        ``H``/``I`` from, and a producer that changed the packing without
        updating ``hf_quant_config.json`` would otherwise reach the kernel as
        silently wrong bytes.
        """
        requant_id = getattr(layer, "_w5a8_requant_layer_id", -1)
        if requant_id >= 0:
            self._requant_from_bf16(layer, requant_id)

        experts = layer.num_local_experts
        hidden = self.hidden_size
        intermediate = self.intermediate_size_per_partition
        expected = {
            "w13_weight": (
                experts,
                2 * intermediate,
                _packed_cols(hidden, "hidden_size"),
            ),
            "w13_weight_scale_e8": (
                experts,
                2 * intermediate // _W5_BLOCK,
                hidden // _W5_BLOCK,
            ),
            "w2_weight": (
                experts,
                hidden,
                _packed_cols(intermediate, "intermediate_size_per_partition"),
            ),
            "w2_weight_scale_e8": (
                experts,
                hidden // _W5_BLOCK,
                intermediate // _W5_BLOCK,
            ),
        }
        for name, shape in expected.items():
            param = getattr(layer, name)
            if tuple(param.shape) != shape:
                raise ValueError(
                    f"mxfp5_w5a8 layer {self.prefix} holds {name} of shape "
                    f"{tuple(param.shape)}, the W5A8 kernels need {shape}."
                )
            if param.dtype != torch.uint8:
                raise ValueError(
                    f"mxfp5_w5a8 layer {self.prefix} holds {name} as "
                    f"{param.dtype}, the W5A8 kernels need raw uint8 bytes."
                )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        if moe_runner_config.activation != "silu" or not moe_runner_config.is_gated:
            raise NotImplementedError(
                "mxfp5_w5a8's fused kernel implements plain silu-gated SwiGLU; "
                f"this model asks for activation={moe_runner_config.activation!r}, "
                f"is_gated={moe_runner_config.is_gated}."
            )
        for flag, name in (
            (moe_runner_config.gemm1_alpha, "gemm1_alpha"),
            (moe_runner_config.gemm1_clamp_limit, "gemm1_clamp_limit"),
            (moe_runner_config.swiglu_limit, "swiglu_limit"),
        ):
            if flag is not None:
                raise NotImplementedError(
                    f"mxfp5_w5a8's fused kernel does not support {name}."
                )
        if moe_runner_config.num_fused_shared_experts:
            raise NotImplementedError(
                "mxfp5_w5a8 runs shared experts outside the fused kernel, but "
                f"{moe_runner_config.num_fused_shared_experts} of them are "
                "fused into this layer; serve with "
                "--disable-shared-experts-fusion."
            )
        a2a_backend = get_moe_a2a_backend()
        if not a2a_backend.is_none():
            raise NotImplementedError(
                "mxfp5_w5a8's fused kernel is registered for the none "
                f"dispatcher only (got --moe-a2a-backend {a2a_backend.value})."
            )
        self.runner = MoeRunner(self._moe_runner_backend, moe_runner_config)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.moe_runner.sm12x_mxfp5 import (
            Sm12xW5A8MoeQuantInfo,
        )

        quant_info = Sm12xW5A8MoeQuantInfo(
            w13=layer.w13_weight.data,
            w13_e8=layer.w13_weight_scale_e8.data,
            w2=layer.w2_weight.data,
            w2_e8=layer.w2_weight_scale_e8.data,
        )
        return self.runner.run(dispatch_output, quant_info)
