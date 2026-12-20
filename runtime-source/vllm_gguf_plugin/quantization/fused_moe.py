# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial

import torch
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.torch_utils import direct_register_custom_op

from .. import ops
from .params import (
    GGUFUninitializedWeightParameter,
    GGUFUninitializedWeightTypeParameter,
    _gguf_mixed_gate_up_weight_loader,
    _gguf_moe_weight_loader,
    _gguf_moe_weight_type_loader,
)
from .utils import MMQ_QUANT_TYPES, MMVQ_QUANT_TYPES, logger


def _fused_moe_gguf(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    w3: torch.Tensor | None = None,
    qweight_type3: int = -1,
) -> torch.Tensor:
    """Routed GGUF MoE: ``w2(act(w13(x)))`` weighted by ``topk_weights``.

    Same-type layers pass the fused ``w13`` (gate rows then up rows) in ``w1``
    and no ``w3``. When ``ffn_gate_exps`` and ``ffn_up_exps`` use different
    GGUF quant types, ``w1`` holds only the gate rows (``qweight_type``) and
    ``w3`` the up rows (``qweight_type3``): each runs its own quant-type kernel
    and the outputs are concatenated into the ``[gate, up]`` layout that the
    fused ``w13`` produces, so the activation and ``w2`` stages are shared.
    """
    activation_enum = MoEActivation.from_str(activation)
    split_gate_up = w3 is not None

    def act(inp: torch.Tensor):
        d = inp.shape[-1] // 2
        output_shape = inp.shape[:-1] + (d,)
        out = torch.empty(output_shape, dtype=inp.dtype, device=inp.device)
        apply_moe_activation(activation_enum, out, inp)
        return out

    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    out_hidden_states = torch.empty_like(x)
    import os
    if (
        w1.is_cuda
        and w1.dtype == torch.uint8
        and w2.dtype == torch.uint8
        and (not split_gate_up or w3.dtype == torch.uint8)
        and x.dtype in (torch.bfloat16, torch.float16)
        and os.environ.get("KAILLM_GGUF_MOE_CUDA", "1") != "0"
    ):
        from ..inkling import iq_cuda as _iq_cuda
        cap = torch.cuda.get_device_capability(x.device)
        iq_device_ok = cap >= (8, 0) or (
            cap == (7, 5)
            and (
                bool(getattr(_iq_cuda, "_SUPPORTS_SM75", False))
                or hasattr(_iq_cuda, "_TURING_DP4A_MAX_R")
            )
        )
        k1 = x.shape[-1]
        n1 = w1.shape[1]
        # Fused w13 stacks gate and up rows (n1 == 2 * I); split w1 is gate only.
        k2 = n1 if split_gate_up else n1 // 2
        if (
            iq_device_ok
            and _iq_cuda.can_run_gguf_moe_cuda(qweight_type, k1)
            and _iq_cuda.can_run_gguf_moe_cuda(qweight_type2, k2)
            and (
                not split_gate_up
                or _iq_cuda.can_run_gguf_moe_cuda(qweight_type3, k1)
            )
        ):
            if activation_enum == MoEActivation.SILU and not split_gate_up:
                fused_out = _iq_cuda.run_iq_moe_pair_fused(
                    x, w1, w2, topk_ids, topk_weights,
                    qweight_type, qweight_type2, k2, w2.shape[1],
                )
                if fused_out is not None:
                    out_hidden_states.copy_(fused_out)
                    return out_hidden_states
            num_tokens, _ = x.shape
            top_k = topk_ids.shape[1]
            out = _iq_cuda.run_iq_moe_cuda(x, w1, topk_ids, qweight_type, n1, k1, True).to(x.dtype)
            if split_gate_up:
                up = _iq_cuda.run_iq_moe_cuda(
                    x, w3, topk_ids, qweight_type3, w3.shape[1], k1, True
                ).to(x.dtype)
                out = torch.cat((out, up), dim=-1)
            out = act(out)
            out = _iq_cuda.run_iq_moe_cuda(out, w2, topk_ids, qweight_type2, w2.shape[1], k2, False).to(x.dtype)
            out = out.reshape(num_tokens, top_k, w2.shape[1]).mul_(
                topk_weights.view(num_tokens, top_k, 1).to(x.dtype)
            )
            ops.moe_sum(out, out_hidden_states)
            return out_hidden_states
    if (
        qweight_type2 in MMQ_QUANT_TYPES
        and qweight_type in MMQ_QUANT_TYPES
        and (not split_gate_up or qweight_type3 in MMQ_QUANT_TYPES)
        and x.shape[0] > 64
    ):
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]
        block_size = ops.ggml_moe_get_block_size(qweight_type)

        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids, block_size, E
        )
        out = ops.ggml_moe_a8(
            x,
            w1,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type,
            N,
            top_k,
            num_tokens,
        )
        if split_gate_up:
            block_size3 = ops.ggml_moe_get_block_size(qweight_type3)
            align3 = (
                (sorted_token_ids, expert_ids, num_tokens_post_padded)
                if block_size3 == block_size
                else moe_align_block_size(topk_ids, block_size3, E)
            )
            up = ops.ggml_moe_a8(
                x, w3, *align3, qweight_type3, w3.shape[1], top_k, num_tokens
            )
            out = torch.cat((out, up), dim=-1)
        out = act(out)
        out = ops.ggml_moe_a8(
            out,
            w2,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type2,
            w2.shape[1],
            1,
            num_tokens * top_k,
        )
        out = out.reshape(num_tokens, top_k, w2.shape[1]).mul_(
            topk_weights.view(num_tokens, top_k, 1)
        )
        ops.moe_sum(out, out_hidden_states)
    elif (
        qweight_type2 in MMVQ_QUANT_TYPES
        and qweight_type in MMVQ_QUANT_TYPES
        and (not split_gate_up or qweight_type3 in MMVQ_QUANT_TYPES)
    ):
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]

        out = ops.ggml_moe_a8_vec(x, w1, topk_ids, top_k, qweight_type, N, num_tokens)
        if split_gate_up:
            up = ops.ggml_moe_a8_vec(
                x, w3, topk_ids, top_k, qweight_type3, w3.shape[1], num_tokens
            )
            out = torch.cat((out, up), dim=-1)
        out = act(out)

        out = ops.ggml_moe_a8_vec(
            out, w2, topk_ids, 1, qweight_type2, w2.shape[1], num_tokens * top_k
        )
        out = out.reshape(num_tokens, top_k, w2.shape[1]).mul_(
            topk_weights.view(num_tokens, top_k, 1)
        )
        ops.moe_sum(out, out_hidden_states)
    else:
        from . import fused_mul_mat_gguf as fused_mul_mat_gguf_op

        logger.warning_once(
            "There is no support for fast MoE kernel "
            "for current quantization method. "
            "Falling back to slow implementation. "
        )
        for tok, (w, idx) in enumerate(zip(topk_weights, topk_ids)):
            inp = x[tok].reshape((1,) + x.shape[1:])
            current_hidden_state = None
            for ww, ii in zip(w, idx):
                out = fused_mul_mat_gguf_op(inp, w1[ii], qweight_type)
                if split_gate_up:
                    up = fused_mul_mat_gguf_op(inp, w3[ii], qweight_type3)
                    out = torch.cat((out, up), dim=-1)
                out = act(out)
                current_state = fused_mul_mat_gguf_op(out, w2[ii], qweight_type2).mul_(
                    ww
                )
                if current_hidden_state is None:
                    current_hidden_state = current_state
                else:
                    current_hidden_state.add_(current_state)
            out_hidden_states[tok] = current_hidden_state
    return out_hidden_states


def _fused_moe_gguf_fake(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    w3: torch.Tensor | None = None,
    qweight_type3: int = -1,
) -> torch.Tensor:
    del w1, w2, topk_weights, topk_ids, qweight_type, qweight_type2, activation
    del w3, qweight_type3
    return torch.empty_like(x)


try:
    direct_register_custom_op(
        op_name="_fused_moe_gguf",
        op_func=_fused_moe_gguf,
        fake_impl=_fused_moe_gguf_fake,
    )
    fused_moe_gguf = torch.ops.vllm._fused_moe_gguf
except AttributeError as error:
    raise error


def enable_mixed_gguf_gate_up(layer: RoutedExperts) -> None:
    """Store a layer's differently quantized gate and up experts separately.

    Call before loading weights, only for layers whose ``ffn_gate_exps`` and
    ``ffn_up_exps`` GGUF tensors use different quant types. ``w13_qweight``
    then holds only the gate rows and the new ``w3_qweight`` the up rows, each
    in its own packed byte width. Layers left alone keep the fused ``w13``.
    """
    if "w3_qweight" in layer._parameters:
        return
    if layer.moe_config.moe_parallel_config.tp_size != 1:
        raise NotImplementedError(
            "Mixed GGUF gate/up expert loading requires tensor parallel size one"
        )
    gate = layer.w13_qweight
    gate.weight_loader = partial(_gguf_mixed_gate_up_weight_loader, layer)
    up = GGUFUninitializedWeightParameter(requires_grad=False, device=gate.device)
    up.tensor_shape = gate.tensor_shape
    for attr in ("is_transposed", "_kaillm_cpu_offload", "_kaillm_cpu_pin"):
        if hasattr(gate, attr):
            setattr(up, attr, getattr(gate, attr))
    layer.register_parameter("w3_qweight", up)


def _split_gate_up_types(layer: RoutedExperts) -> tuple[int, int]:
    shard_types = layer.w13_qweight_type.shard_weight_type
    try:
        return shard_types["w1"], shard_types["w3"]
    except KeyError as error:
        raise RuntimeError(
            "Mixed GGUF gate/up experts need both gate and up quant types; "
            f"loaded {sorted(shard_types)}"
        ) from error


class GGUFMoEMethod(FusedMoEMethodBase):
    """MoE method for GGUF."""

    def __init__(
        self,
        quant_config,
        moe: FusedMoEConfig,
    ):
        super().__init__(moe)
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del params_dtype
        base_weight_loader = extra_weight_attrs.pop("weight_loader")
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        w13_qweight = GGUFUninitializedWeightParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight,
            {
                "weight_loader": partial(
                    _gguf_moe_weight_loader, layer, base_weight_loader
                ),
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        layer.register_parameter("w13_qweight", w13_qweight)

        w13_qweight_type = GGUFUninitializedWeightTypeParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight_type,
            {
                "weight_loader": _gguf_moe_weight_type_loader,
                "weight_type": 0,
                "shard_weight_type": {},
                "num_elements": 1,
                "ignore_warning": True,
            },
        )
        set_weight_attrs(w13_qweight_type, extra_weight_attrs)
        layer.register_parameter("w13_qweight_type", w13_qweight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        w2_qweight = GGUFUninitializedWeightParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight,
            {
                "weight_loader": partial(
                    _gguf_moe_weight_loader, layer, base_weight_loader
                ),
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        layer.register_parameter("w2_qweight", w2_qweight)

        w2_qweight_type = GGUFUninitializedWeightTypeParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight_type,
            {
                "weight_loader": _gguf_moe_weight_type_loader,
                "weight_type": 0,
                "shard_weight_type": {},
                "num_elements": 1,
                "ignore_warning": True,
            },
        )
        set_weight_attrs(w2_qweight_type, extra_weight_attrs)
        layer.register_parameter("w2_qweight_type", w2_qweight_type)

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        del layer
        return None

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        if layer.apply_router_weight_on_input:
            raise NotImplementedError(
                "Apply router weight on input is not supported for"
                "fused GGUF MoE method."
            )

        from . import fused_moe_gguf as fused_moe_gguf_op

        if not layer.w13_qweight.is_cuda and x.is_cuda:
            return _apply_cpu_offloaded_gguf_moe(
                layer, x, topk_weights, topk_ids, fused_moe_gguf_op
            )

        w3 = layer._parameters.get("w3_qweight")
        if w3 is None:
            return fused_moe_gguf_op(
                x,
                layer.w13_qweight,
                layer.w2_qweight,
                topk_weights,
                topk_ids,
                layer.w13_qweight_type.weight_type,
                layer.w2_qweight_type.weight_type,
                layer.activation.value,
            )
        gate_type, up_type = _split_gate_up_types(layer)
        return fused_moe_gguf_op(
            x,
            layer.w13_qweight,
            layer.w2_qweight,
            topk_weights,
            topk_ids,
            gate_type,
            layer.w2_qweight_type.weight_type,
            layer.activation.value,
            w3,
            up_type,
        )


try:
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture as _moe_eager_break
except ImportError:
    def _moe_eager_break(fn):
        return fn


_OFFLOAD_STAGE: dict = {}


def _stage_and_copy_experts(
    w_host: torch.Tensor,
    ids_cpu: torch.Tensor,
    dev: torch.device,
    slot_key: str,
) -> torch.Tensor:
    """Gather `ids_cpu` experts from CPU (pageable or pinned) into a tiny reusable pinned
    staging buffer and async-DMA into a reusable GPU buffer (2-slot event double-buffered).

    Eliminates per-layer CPU/GPU malloc/free and gives full PCIe DMA throughput even when
    the 9 GiB expert tables are kept pageable in low-RAM / 0B-swap containers.
    """
    u = int(ids_cpu.numel())
    tail_shape = tuple(w_host.shape[1:])
    dtype = w_host.dtype
    if not dev.type == "cuda":
        return w_host.index_select(0, ids_cpu).to(dev)

    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (dev_idx, slot_key, dtype, tail_shape)
    entry = _OFFLOAD_STAGE.get(key)
    if entry is None:
        entry = {"cap": 0, "parity": 0, "cpu": [None, None], "gpu": [None, None], "ev": [None, None]}
        _OFFLOAD_STAGE[key] = entry
    slot = entry["parity"] & 1
    entry["parity"] += 1

    if u > entry["cap"]:
        new_cap = max(u, 16 if u <= 16 else 64)
        for s in range(2):
            ev = entry["ev"][s]
            if ev is not None:
                ev.synchronize()
            try:
                entry["cpu"][s] = torch.empty((new_cap, *tail_shape), dtype=dtype, device="cpu", pin_memory=True)
            except RuntimeError:
                entry["cpu"][s] = torch.empty((new_cap, *tail_shape), dtype=dtype, device="cpu")
            entry["gpu"][s] = torch.empty((new_cap, *tail_shape), dtype=dtype, device=dev)
            entry["ev"][s] = torch.cuda.Event()
        entry["cap"] = new_cap

    ev = entry["ev"][slot]
    if ev is not None:
        ev.synchronize()
    cpu_buf = entry["cpu"][slot][:u]
    gpu_buf = entry["gpu"][slot][:u]
    torch.index_select(w_host, 0, ids_cpu, out=cpu_buf)
    gpu_buf.copy_(cpu_buf, non_blocking=cpu_buf.is_pinned())
    ev.record(torch.cuda.current_stream(dev))
    return gpu_buf


@_moe_eager_break
def _apply_cpu_offloaded_gguf_moe(
    layer: RoutedExperts,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    fused_moe_gguf_op,
) -> torch.Tensor:
    """Execute CPU-offloaded GGUF experts by streaming only active experts to GPU.

    For Qwen4-35B-A3B (E=256, top_k=8, H=2048, I=512), decode streams at most 8
    experts (~4.6 MiB/layer) per token via a tiny reusable pinned staging buffer;
    prefill chunks active experts (default 64 = ~36 MiB max transient VRAM).
    """
    import os

    if x.shape[0] == 0:
        return torch.empty_like(x)
    dev = x.device
    w3_host = getattr(layer, "w3_qweight", None)
    if w3_host is None:
        type13 = layer.w13_qweight_type.weight_type
        type3 = -1
    else:
        type13, type3 = _split_gate_up_types(layer)
    type2 = layer.w2_qweight_type.weight_type
    act_name = layer.activation.value
    flat_ids = topk_ids.reshape(-1)
    unique_e, inv = torch.unique(flat_ids, sorted=True, return_inverse=True)
    inv_2d = inv.reshape_as(topk_ids).to(topk_ids.dtype)
    unique_cpu = unique_e.to(device="cpu", dtype=torch.long)
    u = int(unique_cpu.numel())
    chunk_e = max(1, int(os.environ.get("KAILLM_GGUF_OFFLOAD_EXPERT_CHUNK", "64")))

    w13_host = layer.w13_qweight
    w2_host = layer.w2_qweight
    if u <= chunk_e:
        w13_sub = _stage_and_copy_experts(w13_host, unique_cpu, dev, "w13")
        w2_sub = _stage_and_copy_experts(w2_host, unique_cpu, dev, "w2")
        if w3_host is None:
            return fused_moe_gguf_op(
                x, w13_sub, w2_sub, topk_weights, inv_2d, type13, type2, act_name
            )
        w3_sub = _stage_and_copy_experts(w3_host, unique_cpu, dev, "w3")
        return fused_moe_gguf_op(
            x, w13_sub, w2_sub, topk_weights, inv_2d, type13, type2, act_name,
            w3_sub, type3,
        )

    acc = torch.zeros_like(x, dtype=torch.float32)
    zeros_w = torch.zeros_like(topk_weights)
    zeros_id = torch.zeros_like(inv_2d)
    for c0 in range(0, u, chunk_e):
        c1 = min(c0 + chunk_e, u)
        in_chunk = (inv_2d >= c0) & (inv_2d < c1)
        tok_mask = in_chunk.any(dim=1)
        if not bool(tok_mask.any()):
            continue
        ids_c = unique_cpu[c0:c1]
        w13_c = _stage_and_copy_experts(w13_host, ids_c, dev, "w13")
        w2_c = _stage_and_copy_experts(w2_host, ids_c, dev, "w2")
        m_sub = in_chunk[tok_mask]
        w_sub = torch.where(m_sub, topk_weights[tok_mask], zeros_w[tok_mask])
        id_sub = torch.where(m_sub, inv_2d[tok_mask] - c0, zeros_id[tok_mask])
        if w3_host is None:
            y_sub = fused_moe_gguf_op(
                x[tok_mask], w13_c, w2_c, w_sub, id_sub, type13, type2, act_name
            )
        else:
            w3_c = _stage_and_copy_experts(w3_host, ids_c, dev, "w3")
            y_sub = fused_moe_gguf_op(
                x[tok_mask], w13_c, w2_c, w_sub, id_sub, type13, type2, act_name,
                w3_c, type3,
            )
        acc[tok_mask] += y_sub.float()
    return acc.to(x.dtype)
