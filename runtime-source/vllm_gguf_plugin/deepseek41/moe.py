# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 (`deepseek41`) MoE routing, clamped SwiGLU, Dondon & Chimachima ITQ-MoE.

Supports both:
  1. Dondon stock 3D stacked GGML experts (`blk.{L}.ffn_{gate,up,down}_exps.weight`)
  2. Chimachima `itq-moe` experts via `yaqa.manifest`:
       - Split canonical layout: `blk.{L}.ffn_{gate,up,down}_exps.weight` (matched to
         `ds41_banks.py` `w1`/`w3`/`w2` and `ds41_export.py`)
       - Optional fused layout: `blk.{L}.ffn_gate_up_exps.weight` + `blk.{L}.ffn_down_exps.weight`
     with both 1D shared `(n,)`/`(m,)` and 2D per-expert `(E, n)`/`(E, m)` signs `su`/`sv`,
     optional S6 `post_output_scale`, and optional BF16 dense MoE compensators
     (`kaillm.inkling.comp.version=1`: `blk.{L}.ffn_comp_{a,b}.weight`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import gguf
import torch
import torch.nn.functional as F
from torch import nn

from ..inkling.comp import LayerCompensator, read_compensators
from ..inkling.itq_moe import ITQExpertStage, SplitGateUp
from ..yaqa_gguf import load_yaqa_components, read_yaqa_manifest

_ITQ_EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.weight$")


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
        self.weight = nn.Parameter(torch.empty((self.num_experts, self.hidden_size), dtype=torch.float32), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros((self.num_experts,), dtype=torch.float32), requires_grad=False)
        if has_vl_bias:
            self.bias_vl = nn.Parameter(torch.zeros((self.num_experts,), dtype=torch.float32), requires_grad=False)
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
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.hidden_size = int(hidden_size)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.swiglu_limit = float(swiglu_limit)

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
        import numpy as np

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

        if self.comp is not None:
            out = self.comp(out, hidden_states.float(), 0)
        return out.to(hidden_states.dtype)


def load_deepseek41_itq_stages_from_gguf(
    paths: Iterable[str | Path],
    *,
    num_layers: int,
    hidden_size: int,
    moe_intermediate_size: int,
    device: torch.device | str = "cpu",
) -> tuple[dict[int, dict[str, object]], dict[int, LayerCompensator]]:
    """Load Chimachima `itq-moe` stages and optional BF16 compensators from GGUF shard(s).

    Returns `(itq_by_layer, comp_by_layer)` where `itq_by_layer[L]` has keys
    `{"gate_up": ITQExpertStage | SplitGateUp, "down": ITQExpertStage}`.
    """
    from ..deepseek41_metadata import _is_engram_only_gguf

    dev = torch.device(device)
    path_list = [str(p) for p in paths if not _is_engram_only_gguf(Path(p))]
    raw_stages: dict[tuple[int, str], ITQExpertStage] = {}

    for path in path_list:
        reader = gguf.GGUFReader(path)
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
            part = m.group(2)
            key = (layer_idx, part)
            if key in raw_stages:
                raise ValueError(f"Duplicate DeepSeek-V4.1 itq-moe stage across shards: {name}")
            comps = load_yaqa_components(reader, desc)
            raw_stages[key] = ITQExpertStage(desc, comps, dev)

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
            gu_stage: ITQExpertStage | SplitGateUp = raw_stages[(il, "gate_up")]
        elif has_gate and has_up:
            gu_stage = SplitGateUp(raw_stages[(il, "gate")], raw_stages[(il, "up")])
        else:
            raise ValueError(
                f"DeepSeek-V4.1 layer {il}: incomplete itq-moe gate/up stages "
                f"(gate={has_gate}, up={has_up}, gate_up={has_fused})"
            )
        if not has_down:
            raise ValueError(f"DeepSeek-V4.1 layer {il}: missing itq-moe down stage")
        dn_stage = raw_stages[(il, "down")]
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
        itq_by_layer[il] = {"gate_up": gu_stage, "down": dn_stage}

    comp_parts = read_compensators(path_list, int(hidden_size), int(num_layers), 0, 0, 1)
    comp_by_layer: dict[int, LayerCompensator] = {}
    if comp_parts:
        for il, parts in comp_parts.items():
            if il < num_layers:
                comp_by_layer[il] = LayerCompensator(parts, dev)
    return itq_by_layer, comp_by_layer


def load_deepseek41_itq_and_comp(model: nn.Module, device: torch.device | str) -> tuple[int, int]:
    """Attach ITQExpertStage/SplitGateUp and optional BF16 compensators onto a DeepSeek-V4.1 model."""
    paths = getattr(model, "gguf_paths", []) or []
    if not paths:
        return 0, 0
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    layers = model.model.layers
    itq_by_layer, comp_by_layer = load_deepseek41_itq_stages_from_gguf(
        paths,
        num_layers=int(cfg.num_hidden_layers),
        hidden_size=int(cfg.hidden_size),
        moe_intermediate_size=int(cfg.moe_intermediate_size),
        device=device,
    )
    for il, stages in itq_by_layer.items():
        ex = layers[il].mlp.experts
        ex.itq_gate_up = stages["gate_up"]
        ex.itq_down = stages["down"]
    for il, comp in comp_by_layer.items():
        layers[il].mlp.experts.comp = comp
    return len(itq_by_layer), len(comp_by_layer)
