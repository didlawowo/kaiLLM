# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 (`deepseek41`) MoE routing, clamped SwiGLU, Dondon & TP-sharded Chimachima ITQ-MoE.

Supports both:
  1. Dondon stock 3D stacked GGML experts (`blk.{L}.ffn_{gate,up,down}_exps.weight`)
  2. Chimachima `itq-moe` experts via `yaqa.manifest`:
       - Split canonical layout: `blk.{L}.ffn_{gate,up,down}_exps.weight` (matched to
         `ds41_banks.py` `w1`/`w3`/`w2` and `ds41_export.py`)
       - Optional fused layout: `blk.{L}.ffn_gate_up_exps.weight` + `blk.{L}.ffn_down_exps.weight`
     with rank-local expert sharding across tensor-parallel ranks (`[e_start, e_end)`,
     avoiding 4× expert replication on multi-GPU TP=4 hosts!), 1D/2D `su`/`sv`, optional
     S6 `post_output_scale`, and optional BF16 dense MoE compensators
     (`kaillm.inkling.comp.version=1`: `blk.{L}.ffn_comp_{a,b}.weight`, added on rank 0 only
     so AllReduce sums it exactly once).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import gguf
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..inkling.comp import LayerCompensator, read_compensators
from ..inkling.itq_moe import ITQExpertStage, SplitGateUp
from ..weight_utils import _evict_gguf_reader_pages
from ..yaqa_gguf import (
    check_itq_moe_components,
    itq_moe_formats,
    itq_moe_nvfp4_experts,
    itq_moe_nvfp4_row_bytes,
    itq_moe_offsets,
    load_yaqa_components,
    read_yaqa_manifest,
    validate_yaqa_descriptor,
)

_ITQ_EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.weight$")

_SCALAR_GGUF_TO_TORCH = {
    0: torch.float32,
    1: torch.float16,
    24: torch.int8,
    25: torch.int16,
    26: torch.int32,
    27: torch.int64,
    28: torch.float64,
    30: torch.bfloat16,
}


def _resolve_tp_rank_size(
    tp_rank: int | None = None, tp_size: int | None = None
) -> tuple[int, int]:
    if tp_rank is not None and tp_size is not None:
        return int(tp_rank), max(1, int(tp_size))
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        r = get_tensor_model_parallel_rank() if tp_rank is None else int(tp_rank)
        s = get_tensor_model_parallel_world_size() if tp_size is None else int(tp_size)
        return int(r), max(1, int(s))
    except Exception:
        return int(tp_rank or 0), max(1, int(tp_size or 1))


def expert_shard_range(num_experts: int, shard_rank: int, shard_size: int) -> tuple[int, int]:
    """Return contiguous rank-local expert range `[e_start, e_end)` partitioning `num_experts`."""
    E = int(num_experts)
    r = int(shard_rank)
    s = int(shard_size)
    if s < 1 or not 0 <= r < s:
        raise ValueError(f"Invalid expert shard rank={r} for shard_size={s}")
    if E < s:
        raise ValueError(f"Cannot shard {E} experts across {s} ranks without empty ranks")
    base, rem = divmod(E, s)
    start = r * base + min(r, rem)
    end = start + base + (1 if r < rem else 0)
    return start, end


def slice_itq_moe_components_from_reader(
    reader: gguf.GGUFReader,
    descriptor: dict,
    expert_start: int,
    expert_end: int,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Load ONLY experts `[expert_start, expert_end)` directly from a GGUF memmap reader.

    Slices the packed `stream` byte range `[offsets[expert_start] : offsets[expert_end]]`
    directly off the read-only memmap without copying other ranks' experts into RAM or VRAM.
    """
    E, m, n = descriptor["shape"]
    if not (0 <= expert_start < expert_end <= E):
        raise ValueError(
            f"Invalid expert slice [{expert_start}, {expert_end}) for E={E}"
        )
    if expert_start == 0 and expert_end == E:
        return dict(descriptor), load_yaqa_components(reader, descriptor)

    tensors = {tensor.name: tensor for tensor in reader.tensors}
    validate_yaqa_descriptor(descriptor, tensors)

    formats = itq_moe_formats(descriptor)
    offsets = itq_moe_offsets(descriptor)
    nv_all = itq_moe_nvfp4_experts(descriptor)
    local_formats = formats[expert_start:expert_end]
    local_E = expert_end - expert_start
    local_nv_global_slots = [
        (slot, e - expert_start)
        for slot, e in enumerate(nv_all)
        if expert_start <= e < expert_end
    ]
    local_present_V = sorted({V for V, _ in local_formats if V})

    local_desc = dict(descriptor)
    local_desc["shape"] = [local_E, m, n]
    for key in ("V", "bps"):
        val = descriptor[key]
        if isinstance(val, list):
            local_desc[key] = val[expert_start:expert_end]
    if descriptor.get("version") == 2 and "nvfp4_experts" in descriptor:
        local_desc["nvfp4_experts"] = [local_e for _, local_e in local_nv_global_slots]

    local_components_map = dict(descriptor["components"])
    for V in (2, 4):
        tk = f"table_v{V}"
        if tk in local_components_map and V not in local_present_V:
            local_components_map.pop(tk)
    if "nvfp4" in local_components_map and not local_nv_global_slots:
        local_components_map.pop("nvfp4")
    local_desc["components"] = local_components_map

    def _read_tensor(tensor) -> torch.Tensor:
        qtype_id = int(tensor.tensor_type)
        if qtype_id not in _SCALAR_GGUF_TO_TORCH:
            raise ValueError("YAQA components require ordinary scalar GGUF types")
        raw = np.array(tensor.data, copy=True).view(np.uint8)
        value = torch.from_numpy(raw.reshape(-1)).view(_SCALAR_GGUF_TO_TORCH[qtype_id])
        return value.reshape(tuple(reversed(tensor.shape.tolist())))

    result: dict[str, torch.Tensor] = {}
    for field, tname in local_components_map.items():
        tensor = tensors[tname]
        qtype_id = int(tensor.tensor_type)
        if qtype_id not in _SCALAR_GGUF_TO_TORCH:
            raise ValueError("YAQA components require ordinary scalar GGUF types")
        if field == "stream":
            b0, b1 = offsets[expert_start], offsets[expert_end]
            flat_view = tensor.data.view(np.uint8).reshape(-1)
            sliced = np.array(flat_view[b0:b1], copy=True)
            result["stream"] = torch.from_numpy(sliced).view(torch.int8)
            continue
        if field == "nvfp4":
            rb = itq_moe_nvfp4_row_bytes(n)
            per_exp_bytes = m * rb
            flat_view = tensor.data.view(np.uint8).reshape(-1)
            chunks = [
                np.array(
                    flat_view[slot * per_exp_bytes : (slot + 1) * per_exp_bytes],
                    copy=True,
                )
                for slot, _ in local_nv_global_slots
            ]
            joined = np.concatenate(chunks, axis=0) if chunks else np.empty((0,), dtype=np.uint8)
            result["nvfp4"] = torch.from_numpy(joined).view(torch.int8)
            continue

        full = _read_tensor(tensor)
        if field == "wscale":
            result[field] = full.reshape(E)[expert_start:expert_end].contiguous()
        elif field in ("su", "sv", "post_input_scale"):
            result[field] = (
                full[expert_start:expert_end].contiguous() if full.dim() == 2 else full
            )
        elif field == "post_output_scale":
            result[field] = full[expert_start:expert_end].contiguous()
        elif field == "pass_output_scale":
            result[field] = full[:, expert_start:expert_end, :].contiguous()
        else:
            result[field] = full

    return local_desc, check_itq_moe_components(local_desc, result)


def clamped_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    """DeepSeek-V4.1 clamped SwiGLU (`upstream/inference/model.py:845-850`)."""
    g = gate.float()
    u = up.float()
    if limit and limit > 0.0:
        u = torch.clamp(u, min=-float(limit), max=float(limit))
        g = torch.clamp(g, max=float(limit))
    return F.silu(g) * u


class Deepseek41MoERouter(nn.Module):
    """DeepSeek-V4.1 `sqrtsoftplus` router with text & optional VL selection bias."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        *,
        route_scale: float = 1.5,
        norm_topk_prob: bool = True,
        has_vl_bias: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.route_scale = float(route_scale)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.weight = nn.Parameter(
            torch.empty((self.num_experts, self.hidden_size), dtype=torch.float32),
            requires_grad=False,
        )
        self.bias = nn.Parameter(torch.zeros((self.num_experts,), dtype=torch.float32), requires_grad=False)
        if has_vl_bias:
            self.bias_vl = nn.Parameter(
                torch.zeros((self.num_experts,), dtype=torch.float32), requires_grad=False
            )
        else:
            self.register_parameter("bias_vl", None)

    def forward(
        self,
        x: torch.Tensor,
        *,
        image_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(topk_weights [T, k] f32, topk_ids [T, k] i64)`."""
        logits = F.linear(x.float(), self.weight.float())
        scores = F.softplus(logits).sqrt()
        bias = self.bias.float()
        if image_mask is not None and self.bias_vl is not None:
            bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl.float(), bias)
        topk_ids = (scores + bias).topk(self.top_k, dim=-1).indices
        weights = scores.gather(1, topk_ids)
        if self.norm_topk_prob and self.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.route_scale
        return weights, topk_ids


class Deepseek41RoutedExperts(nn.Module):
    """Routed experts block supporting both Dondon 3D GGML and Chimachima `itq-moe` + BF16 comp."""

    def __init__(
        self,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        moe_intermediate_size: int,
        swiglu_limit: float = 10.0,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.hidden_size = int(hidden_size)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.swiglu_limit = float(swiglu_limit)
        self.tp_rank = int(tp_rank)
        self.tp_size = max(1, int(tp_size))
        self.expert_start, self.expert_end = expert_shard_range(
            self.num_experts, self.tp_rank, self.tp_size
        )
        self.num_local_experts = self.expert_end - self.expert_start

        # Chimachima ITQ stages (populated by load_deepseek41_itq_and_comp)
        self.itq_gate_up: ITQExpertStage | SplitGateUp | None = None
        self.itq_down: ITQExpertStage | None = None
        self.comp: LayerCompensator | None = None

        # Dondon 3D stacked tensors (CPU reference / direct buffer storage)
        self.dondon_gate: tuple[torch.Tensor, int] | None = None
        self.dondon_up: tuple[torch.Tensor, int] | None = None
        self.dondon_down: tuple[torch.Tensor, int] | None = None

    @property
    def mode(self) -> str:
        if self.itq_gate_up is not None and self.itq_down is not None:
            return "itq-moe"
        if self.dondon_gate is not None and self.dondon_up is not None and self.dondon_down is not None:
            return "dondon"
        return "uninitialized"

    @staticmethod
    def _dequant_expert_slice(data: torch.Tensor, qtype_id: int, e: int, out_rows: int, in_cols: int) -> torch.Tensor:
        sl = data[e]
        qtype = gguf.GGMLQuantizationType(int(qtype_id))
        if qtype.name in ("F32", "F16", "BF16"):
            return sl.float().reshape(out_rows, in_cols)
        arr = np.ascontiguousarray(sl.detach().cpu().numpy())
        deq = gguf.quants.dequantize(arr, qtype)
        return torch.from_numpy(np.ascontiguousarray(deq, dtype=np.float32)).reshape(out_rows, in_cols)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        T = hidden_states.shape[0]
        if T == 0:
            return torch.empty_like(hidden_states)
        k = topk_ids.shape[1]
        if self.itq_gate_up is not None and self.itq_down is not None:
            if self.tp_size > 1:
                local_mask = (topk_ids >= self.expert_start) & (topk_ids < self.expert_end)
                local_ids = torch.where(
                    local_mask, topk_ids - self.expert_start, torch.full_like(topk_ids, -1)
                )
                mask_flat = local_mask.reshape(-1, 1)
                h = self.itq_gate_up.run(hidden_states, local_ids, shared=True)
                h = torch.where(mask_flat, h, torch.zeros_like(h))
                gate = h[:, : self.moe_intermediate_size]
                up = h[:, self.moe_intermediate_size :]
                act = clamped_swiglu(gate, up, self.swiglu_limit).to(hidden_states.dtype)
                y = self.itq_down.run(act, local_ids, shared=False)
                y = torch.where(mask_flat, y, torch.zeros_like(y))
                w_local = torch.where(
                    local_mask, topk_weights.float(), torch.zeros_like(topk_weights.float())
                )
                out = (y.view(T, k, self.hidden_size) * w_local.unsqueeze(-1)).sum(dim=1)
            else:
                h = self.itq_gate_up.run(hidden_states, topk_ids, shared=True)  # [T*k, 2*I] f32
                gate = h[:, : self.moe_intermediate_size]
                up = h[:, self.moe_intermediate_size :]
                act = clamped_swiglu(gate, up, self.swiglu_limit).to(hidden_states.dtype)
                y = self.itq_down.run(act, topk_ids, shared=False)  # [T*k, D] f32
                out = (y.view(T, k, self.hidden_size) * topk_weights.float().unsqueeze(-1)).sum(dim=1)
        elif self.dondon_gate is not None and self.dondon_up is not None and self.dondon_down is not None:
            gw, gt = self.dondon_gate
            uw, ut = self.dondon_up
            dw, dt = self.dondon_down
            xf = hidden_states.float()
            out = torch.zeros((T, self.hidden_size), dtype=torch.float32, device=hidden_states.device)
            for t_idx in range(T):
                for s_idx in range(k):
                    e = int(topk_ids[t_idx, s_idx].item())
                    w_g = self._dequant_expert_slice(gw, gt, e, self.moe_intermediate_size, self.hidden_size).to(xf.device)
                    w_u = self._dequant_expert_slice(uw, ut, e, self.moe_intermediate_size, self.hidden_size).to(xf.device)
                    w_d = self._dequant_expert_slice(dw, dt, e, self.hidden_size, self.moe_intermediate_size).to(xf.device)
                    act = clamped_swiglu(xf[t_idx : t_idx + 1] @ w_g.t(), xf[t_idx : t_idx + 1] @ w_u.t(), self.swiglu_limit)
                    out[t_idx] += topk_weights[t_idx, s_idx].float() * (act @ w_d.t()).squeeze(0)
        else:
            raise RuntimeError("Deepseek41RoutedExperts has neither itq-moe nor Dondon weights loaded")

        if self.comp is not None and self.tp_rank == 0:
            out = self.comp(out, hidden_states.float(), 0)
        return out.to(hidden_states.dtype)


class Deepseek41ITQExperts(nn.Module):
    """Rank-local TP-sharded Chimachima ITQ-MoE experts block for vLLM `DeepseekV4MoE.experts`.

    Each TP rank owns ONLY experts `[expert_start, expert_end)` (`E // tp_size` experts, e.g.
    `96` out of `384` on TP=4 -> `20.5 GB` VRAM/rank instead of replicating `82 GB × 4`).
    Runs replicated `sqrtsoftplus` routing, evaluates rank-local ITQ experts with fixed-shape
    `-1` masking (zero host sync, CUDA-graph safe), adds rank-0 compensator + rank-local
    `shared_experts` partial sum, and performs a single `tensor_model_parallel_all_reduce`
    when `reduce_results and tp_size > 1`.
    """

    def __init__(
        self,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        moe_intermediate_size: int,
        swiglu_limit: float = 10.0,
        renormalize: bool = True,
        scoring_func: str = "sqrtsoftplus",
        routed_scaling_factor: float = 1.5,
        gate: nn.Module,
        shared_experts: nn.Module | None = None,
        reduce_results: bool = True,
        use_sequence_parallel: bool = False,
        image_sentinel_lo: int = 0,
        tp_rank: int | None = None,
        tp_size: int | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        r, s = _resolve_tp_rank_size(tp_rank, tp_size)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.hidden_size = int(hidden_size)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.swiglu_limit = float(swiglu_limit) if swiglu_limit is not None else 0.0
        self.renormalize = bool(renormalize)
        self.scoring_func = str(scoring_func)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.reduce_results = bool(reduce_results)
        self.use_sequence_parallel = bool(use_sequence_parallel)
        self.image_sentinel_lo = int(image_sentinel_lo)
        self.prefix = prefix
        self.has_fused_shared_experts = False
        self.tp_rank = r
        self.tp_size = s
        self.expert_start, self.expert_end = expert_shard_range(self.num_experts, r, s)
        self.num_local_experts = self.expert_end - self.expert_start

        # Keep non-owning references so `named_parameters()` never duplicates `ffn.gate` / `ffn.shared_experts`.
        object.__setattr__(self, "_gate_ref", gate)
        object.__setattr__(self, "_shared_ref", shared_experts)

        self.itq_gate_up: ITQExpertStage | SplitGateUp | None = None
        self.itq_down: ITQExpertStage | None = None
        self.comp: LayerCompensator | None = None

    def update_expert_map(self) -> None:
        return

    def _route(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate = self._gate_ref
        out = gate(hidden_states)
        logits = out[0] if isinstance(out, tuple) else out
        logits_f = logits.float()
        if self.scoring_func == "sqrtsoftplus":
            scores = F.softplus(logits_f).sqrt()
        elif self.scoring_func == "sigmoid":
            scores = torch.sigmoid(logits_f)
        else:
            scores = F.softmax(logits_f, dim=-1)

        bias = getattr(gate, "e_score_correction_bias", None)
        if bias is None:
            bias = getattr(gate, "bias", None)
        sel_scores = scores + bias.float() if bias is not None else scores

        bias_vl = getattr(gate, "bias_vl", None)
        if bias_vl is not None and input_ids is not None and self.image_sentinel_lo > 0:
            image_mask = (input_ids >= self.image_sentinel_lo) & (
                input_ids < self.image_sentinel_lo + 5
            )
            sel_scores = torch.where(
                image_mask.unsqueeze(-1), scores + bias_vl.float(), sel_scores
            )

        topk_ids = sel_scores.topk(self.top_k, dim=-1).indices
        weights = scores.gather(1, topk_ids)
        if self.renormalize and self.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.routed_scaling_factor
        return weights, topk_ids

    def forward_local_partial(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run this TP rank's local experts + rank-0 compensator + local shared MLP without AllReduce."""
        if self.itq_gate_up is None or self.itq_down is None:
            raise RuntimeError(
                f"Deepseek41ITQExperts ({self.prefix}) has no ITQ stages loaded"
            )
        T = hidden_states.shape[0]
        if T == 0:
            return torch.empty_like(hidden_states)

        topk_weights, topk_ids = self._route(hidden_states, input_ids=input_ids)
        k = topk_ids.shape[1]
        if self.tp_size > 1:
            local_mask = (topk_ids >= self.expert_start) & (topk_ids < self.expert_end)
            local_ids = torch.where(
                local_mask, topk_ids - self.expert_start, torch.full_like(topk_ids, -1)
            )
            mask_flat = local_mask.reshape(-1, 1)
            h = self.itq_gate_up.run(hidden_states, local_ids, shared=True)
            h = torch.where(mask_flat, h, torch.zeros_like(h))
            act = clamped_swiglu(
                h[:, : self.moe_intermediate_size],
                h[:, self.moe_intermediate_size :],
                self.swiglu_limit,
            ).to(hidden_states.dtype)
            y = self.itq_down.run(act, local_ids, shared=False)
            y = torch.where(mask_flat, y, torch.zeros_like(y))
            w_local = torch.where(
                local_mask, topk_weights.float(), torch.zeros_like(topk_weights.float())
            )
            routed = (y.view(T, k, self.hidden_size) * w_local.unsqueeze(-1)).sum(dim=1)
        else:
            h = self.itq_gate_up.run(hidden_states, topk_ids, shared=True)
            act = clamped_swiglu(
                h[:, : self.moe_intermediate_size],
                h[:, self.moe_intermediate_size :],
                self.swiglu_limit,
            ).to(hidden_states.dtype)
            y = self.itq_down.run(act, topk_ids, shared=False)
            routed = (
                y.view(T, k, self.hidden_size) * topk_weights.float().unsqueeze(-1)
            ).sum(dim=1)

        if self.comp is not None and self.tp_rank == 0:
            routed = self.comp(routed, hidden_states.float(), 0)

        out = routed.to(hidden_states.dtype)
        shared = self._shared_ref
        if shared is not None:
            out = out + shared(hidden_states)
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del router_logits
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden_size)
        if x.shape[0] == 0:
            return hidden_states.new_empty(orig_shape)

        if self.use_sequence_parallel and self.tp_size > 1:
            from vllm.models.common.ops.sequence_parallel import (
                sp_all_gather,
                sp_reduce_scatter,
            )

            x_full = sp_all_gather(x)
            ids_full = sp_all_gather(input_ids) if input_ids is not None else None
            partial = self.forward_local_partial(x_full, input_ids=ids_full)
            out = sp_reduce_scatter(partial)
            return out.reshape(orig_shape)

        out = self.forward_local_partial(x, input_ids=input_ids)
        if self.reduce_results and self.tp_size > 1:
            from vllm.distributed import tensor_model_parallel_all_reduce

            out = tensor_model_parallel_all_reduce(out)
        return out.reshape(orig_shape)


def load_deepseek41_itq_stages_from_gguf(
    paths: Iterable[str | Path],
    *,
    num_layers: int,
    hidden_size: int,
    moe_intermediate_size: int,
    device: torch.device | str = "cpu",
    layer_ids: Iterable[int] | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> tuple[dict[int, dict[str, object]], dict[int, LayerCompensator]]:
    """Load rank-local Chimachima `itq-moe` stages and optional BF16 compensators from GGUF shard(s).

    When `tp_size > 1`, each rank reads ONLY its disjoint expert slice `[e_start, e_end)` directly
    from the GGUF memmap (`1/tp_size` of expert bytes, zero 4× duplication!).
    When `layer_ids` is provided (e.g. PP stages), only those layers are loaded.
    """
    from ..deepseek41_metadata import _is_engram_only_gguf

    r = int(tp_rank)
    s = max(1, int(tp_size))
    if not 0 <= r < s:
        raise ValueError(f"Invalid tp_rank={r} for tp_size={s}")
    allowed_layers = None if layer_ids is None else {int(il) for il in layer_ids}

    dev = torch.device(device)
    path_list = [str(p) for p in paths if not _is_engram_only_gguf(Path(p))]
    raw_stages: dict[tuple[int, str], tuple[ITQExpertStage, int, int, int]] = {}

    for path in path_list:
        reader = gguf.GGUFReader(path)
        try:
            manifest = read_yaqa_manifest(reader)
            for name, desc in manifest.items():
                if desc.get("codec") != "itq-moe":
                    continue
                m = _ITQ_EXPERT_RE.match(name)
                if m is None:
                    raise ValueError(f"Unsupported DeepSeek-V4.1 itq-moe tensor name: {name}")
                layer_idx = int(m.group(1))
                if layer_idx >= num_layers:
                    continue
                if allowed_layers is not None and layer_idx not in allowed_layers:
                    continue
                part = m.group(2)
                key = (layer_idx, part)
                if key in raw_stages:
                    raise ValueError(f"Duplicate DeepSeek-V4.1 itq-moe stage across shards: {name}")
                E_global = int(desc["shape"][0])
                e_start, e_end = expert_shard_range(E_global, r, s)
                local_desc, local_comps = slice_itq_moe_components_from_reader(
                    reader, desc, e_start, e_end
                )
                stage = ITQExpertStage(local_desc, local_comps, dev)
                stage.allow_negative_ids = s > 1
                raw_stages[key] = (stage, e_start, e_end, E_global)
        finally:
            _evict_gguf_reader_pages(reader, path)
            del reader

    itq_by_layer: dict[int, dict[str, object]] = {}
    layers_seen = sorted({il for il, _ in raw_stages})
    for il in layers_seen:
        has_fused = (il, "gate_up") in raw_stages
        has_gate = (il, "gate") in raw_stages
        has_up = (il, "up") in raw_stages
        has_down = (il, "down") in raw_stages
        if has_fused and (has_gate or has_up):
            raise ValueError(f"DeepSeek-V4.1 layer {il}: cannot mix fused gate_up with split gate/up")
        if has_fused:
            gu_stage, e_start, e_end, E_global = raw_stages[(il, "gate_up")]
        elif has_gate and has_up:
            g_stage, e_start, e_end, E_global = raw_stages[(il, "gate")]
            u_stage, u_start, u_end, u_E = raw_stages[(il, "up")]
            if (e_start, e_end, E_global) != (u_start, u_end, u_E):
                raise ValueError(f"DeepSeek-V4.1 layer {il}: gate/up expert shard mismatch")
            gu_stage = SplitGateUp(g_stage, u_stage)
        else:
            raise ValueError(
                f"DeepSeek-V4.1 layer {il}: incomplete itq-moe gate/up stages "
                f"(gate={has_gate}, up={has_up}, gate_up={has_fused})"
            )
        if not has_down:
            raise ValueError(f"DeepSeek-V4.1 layer {il}: missing itq-moe down stage")
        dn_stage, d_start, d_end, d_E = raw_stages[(il, "down")]
        if (e_start, e_end, E_global) != (d_start, d_end, d_E):
            raise ValueError(f"DeepSeek-V4.1 layer {il}: gate_up/down expert shard mismatch")
        if gu_stage.rows != 2 * moe_intermediate_size or getattr(gu_stage, "n", hidden_size) != hidden_size:
            raise ValueError(
                f"DeepSeek-V4.1 layer {il}: itq-moe gate_up shape [{gu_stage.rows}, {getattr(gu_stage, 'n', None)}] "
                f"!= [{2 * moe_intermediate_size}, {hidden_size}]"
            )
        if dn_stage.rows != hidden_size or dn_stage.n != moe_intermediate_size:
            raise ValueError(
                f"DeepSeek-V4.1 layer {il}: itq-moe down shape [{dn_stage.rows}, {dn_stage.n}] "
                f"!= [{hidden_size}, {moe_intermediate_size}]"
            )
        itq_by_layer[il] = {
            "gate_up": gu_stage,
            "down": dn_stage,
            "expert_start": e_start,
            "expert_end": e_end,
            "num_experts": E_global,
            "num_local_experts": e_end - e_start,
            "tp_rank": r,
            "tp_size": s,
        }

    comp_by_layer: dict[int, LayerCompensator] = {}
    if r == 0:
        comp_parts = read_compensators(path_list, int(hidden_size), int(num_layers), 0, 0, 1)
        if comp_parts:
            for il, parts in comp_parts.items():
                if il < num_layers and (allowed_layers is None or il in allowed_layers):
                    comp_by_layer[il] = LayerCompensator(parts, dev)
    return itq_by_layer, comp_by_layer


def _get_layer_moe_block(layer: nn.Module) -> nn.Module | None:
    """Return a DeepSeek-V4.1 layer's MoE container (`.ffn` in vLLM, `.mlp` in unit mocks)."""
    ffn = getattr(layer, "ffn", None)
    if ffn is not None:
        return ffn
    return getattr(layer, "mlp", None)


def _infer_target_device(lm: nn.Module) -> torch.device:
    """Pick the accelerator device for ITQ stages, ignoring CPU-pinned `embed_tokens`."""
    accel = next(
        (p.device for p in lm.parameters() if p.device.type not in ("meta", "cpu")),
        None,
    )
    if accel is not None:
        return accel
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    first_non_meta = next(
        (p.device for p in lm.parameters() if p.device.type != "meta"),
        None,
    )
    return first_non_meta if first_non_meta is not None else torch.device("cpu")


def load_deepseek41_itq_and_comp(
    model: nn.Module,
    device: torch.device | str | None = None,
    *,
    tp_rank: int | None = None,
    tp_size: int | None = None,
    strict: bool = True,
) -> tuple[int, int]:
    """Attach rank-local ITQ-MoE stages and optional BF16 compensators onto DeepSeek-V4.1 `.ffn`.

    Works on both unwrapped (`DeepseekV41LLMForCausalLM`) and VL-wrapped (`DeepseekV41ForCausalLM`)
    models, respects PP (`PPMissingLayer`), and shards experts cleanly across TP ranks with ZERO
    4× duplication.
    """
    lm = getattr(model, "language_model", model)
    paths = getattr(model, "gguf_paths", None) or getattr(lm, "gguf_paths", None) or []
    if not paths:
        return 0, 0
    cfg = getattr(lm, "config", None) or getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "get_text_config"):
        cfg = cfg.get_text_config()
    inner = getattr(lm, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if layers is None:
        if strict:
            raise RuntimeError(
                f"Cannot load DeepSeek-V4.1 ITQ-MoE stages: {type(model).__name__} has no `.model.layers`"
            )
        return 0, 0

    if device is None:
        device = _infer_target_device(lm)
    r, s = _resolve_tp_rank_size(tp_rank, tp_size)

    owned_layers = [
        il
        for il in range(min(int(cfg.num_hidden_layers), len(layers)))
        if type(layers[il]).__name__ != "PPMissingLayer"
    ]
    itq_by_layer, comp_by_layer = load_deepseek41_itq_stages_from_gguf(
        paths,
        num_layers=int(cfg.num_hidden_layers),
        hidden_size=int(cfg.hidden_size),
        moe_intermediate_size=int(cfg.moe_intermediate_size),
        device=device,
        layer_ids=owned_layers,
        tp_rank=r,
        tp_size=s,
    )

    for il, stages in itq_by_layer.items():
        moe = _get_layer_moe_block(layers[il])
        if moe is None or getattr(moe, "experts", None) is None:
            raise RuntimeError(
                f"DeepSeek-V4.1 layer {il} has no `.ffn.experts` (or `.mlp.experts`) for ITQ-MoE"
            )
        ex = moe.experts
        ex.itq_gate_up = stages["gate_up"]
        ex.itq_down = stages["down"]
        ex.expert_start = int(stages["expert_start"])
        ex.expert_end = int(stages["expert_end"])
        ex.num_local_experts = int(stages["num_local_experts"])
        ex.tp_rank = int(stages["tp_rank"])
        ex.tp_size = int(stages["tp_size"])
        # Mirror local expert count metadata on the MoE block when present.
        if hasattr(moe, "n_local_experts"):
            moe.n_local_experts = ex.num_local_experts
        if hasattr(moe, "n_local_physical_experts"):
            moe.n_local_physical_experts = ex.num_local_experts
        if hasattr(moe, "experts_start_idx"):
            moe.experts_start_idx = ex.expert_start
        if hasattr(moe, "experts_end_idx"):
            moe.experts_end_idx = ex.expert_end

    for il, comp in comp_by_layer.items():
        moe = _get_layer_moe_block(layers[il])
        if moe is None or getattr(moe, "experts", None) is None:
            raise RuntimeError(
                f"DeepSeek-V4.1 layer {il} has no `.ffn.experts` (or `.mlp.experts`) for compensator"
            )
        moe.experts.comp = comp

    expected_itq = getattr(cfg, "deepseek41_itq_moe_layers", None)
    if strict and expected_itq is not None:
        expected_owned = sorted(set(int(x) for x in expected_itq) & set(owned_layers))
        missing_itq = [il for il in expected_owned if il not in itq_by_layer]
        if missing_itq:
            raise RuntimeError(
                f"DeepSeek-V4.1 ITQ-MoE failed to attach owned layers ({len(missing_itq)}): {missing_itq[:8]}"
            )

    lm._kaillm_ds41_itq_loaded = True
    model._kaillm_ds41_itq_loaded = True
    return len(itq_by_layer), len(comp_by_layer)
