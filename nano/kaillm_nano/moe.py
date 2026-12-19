"""Marlin MXFP4 rank-local routed contribution, before the TP reduction."""
from types import SimpleNamespace
from contextlib import nullcontext
import torch
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig, MoEActivation,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    prepare_moe_mxfp4_layer_for_marlin,
)
from vllm.scalar_type import scalar_types
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor


def repack(w1, w2, s1, s2):
    result = prepare_moe_mxfp4_layer_for_marlin(
        SimpleNamespace(params_dtype=torch.bfloat16), w1, w2, s1, s2, None, None)
    return result[:4]


def run(x, tensors, weights, ids, count, mapping=None):
    a, b, sa, sb = tensors
    return fused_marlin_moe(
        x, a, b, None, None, sa, sb, weights, ids, scalar_types.float4_e2m1f.id,
        global_num_experts=count, expert_map=mapping,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        activation_config=ApplyMoEActivationConfig(activation_clamped_relu2_limit=16.))


class SplitExperts:
    """Allocate final storage by placement, consume bounded batches of OCP tensors."""

    def __init__(self, hot, count, batches, host_limit_bytes):
        hot = set(hot)
        if count < 1 or not hot <= set(range(count)):
            raise ValueError("invalid expert placement")
        self.count = count
        self.cold_ids = sorted(set(range(count))-hot)
        self.pinned = []
        self.groups = []
        locations = {}
        for cold, group in enumerate((sorted(hot), sorted(set(range(count)) - hot))):
            if not group:
                continue
            mapping = torch.full((count,), -1, dtype=torch.int32, device="cpu")
            for i, expert in enumerate(group):
                mapping[expert] = i
                locations[expert] = (len(self.groups), i)
            self.groups.append((cold, len(group), mapping.cuda(), []))
        seen = set()
        for experts, tensors in batches:
            if not experts or any(len(t) != len(experts) for t in tensors):
                raise ValueError("invalid batch")
            packed = repack(*tensors)
            if not seen:
                per = sum(t[0].numel() * t.element_size() for t in packed)
                self.bytes_per_expert = per
                if (count - len(hot)) * per > host_limit_bytes:
                    raise MemoryError("pinned expert budget exceeded")
                if len(hot) * per > torch.cuda.mem_get_info()[0]:
                    raise MemoryError("insufficient free VRAM for hot experts")
                for cold, n, _, storage in self.groups:
                    for t in packed:
                        buf = torch.empty((n, *t.shape[1:]), dtype=t.dtype,
                                          device="cpu" if cold else "cuda", pin_memory=bool(cold))
                        storage.append(buf)
            for j, expert in enumerate(experts):
                if expert in seen or expert not in locations:
                    raise ValueError("invalid or duplicate expert")
                index, offset = locations[expert]
                for dst, src in zip(self.groups[index][3], packed, strict=True):
                    dst[offset].copy_(src[j])
                seen.add(expert)
        if len(seen) != count:
            raise ValueError("incomplete layer")
        for cold, _, _, storage in self.groups:
            if cold:
                self.pinned.extend(storage)
                storage[:] = [get_accelerator_view_from_cpu_tensor(t) for t in storage]

    @property
    def storage_bytes(self):
        return sum(t.numel()*t.element_size() for _,_,_,storage in self.groups for t in storage)

    def __call__(self, x, weights, ids, timings=None):
        result = None
        for cold, n, mapping, storage in self.groups:
            name = "moe_cold_uva" if cold else "moe_hot"
            with timings.span(name,x.device) if timings is not None else nullcontext():
                partial = run(x, storage, weights, ids, self.count,
                              mapping if n < self.count else None)
            result = partial if result is None else result + partial
        return result
