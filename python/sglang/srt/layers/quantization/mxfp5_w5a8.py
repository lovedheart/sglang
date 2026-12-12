# SPDX-License-Identifier: Apache-2.0
"""W5A8 (a.k.a. MXFP5) MoE checkpoints: E2M2 weight codes + ue8m0 block scales.

Producer: ``~/gemm_dev/w5/build_w5_ckpt.py``. Per expert projection it writes
``.weight`` = uint8 ``[N, 5K/8]`` (E2M2 codes, 8 codes per 5 bytes, LSB-first)
and ``.weight_scale_e8`` = uint8 ``[N/32, K/32]`` (bias-127 exponent of
``ceil(amax / 6)`` per 32x32 block), plus an ``hf_quant_config.json`` with
``quant_algo = W5A8_E2M2_UE8M0``.

Only the routed-expert projections are quantized; attention, dense MLP and
shared-expert weights stay in the checkpoint's own BF16, so every non-FusedMoE
layer is handed back to the unquantized method.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch

from sglang.srt.layers.moe import MoeRunner, MoeRunnerConfig
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import get_platform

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
    dequantization or repacking step.
    """

    def __init__(self, prefix: str):
        super().__init__()
        self.prefix = prefix
        moe_runner_backend = get_moe_runner_backend()
        if not moe_runner_backend.is_sm12x_mxfp5():
            raise NotImplementedError(
                "quantization=mxfp5_w5a8 has no weight path outside the W5A8 "
                f"kernels; run with --moe-runner-backend sm12x_mxfp5 (got "
                f"{moe_runner_backend.value})."
            )
        if not get_platform().is_sm120:
            raise NotImplementedError(
                "moe_runner_backend=sm12x_mxfp5 requires an SM120/SM121 "
                "(Blackwell GeForce / RTX PRO) GPU."
            )
        self._moe_runner_backend = moe_runner_backend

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

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Fail on a payload that does not match the kernel contract.

        The checkpoint grid is the kernel grid, so this validates rather than
        transforms: the shapes below are what the fused func derives its
        ``H``/``I`` from, and a producer that changed the packing without
        updating ``hf_quant_config.json`` would otherwise reach the kernel as
        silently wrong bytes.
        """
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
