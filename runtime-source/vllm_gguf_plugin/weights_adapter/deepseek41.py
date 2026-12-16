# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 (`deepseek41`) GGUF weights adapter for Dondon & Chimachima ITQ-MoE.

Supports:
  - Canonical `llama-cpp-ds41` / Unsloth 1214 text tensor naming (1,042 text tensors)
  - Original untouched BF16 `token_embd.weight` pinned on CPU (excluded from GPU VRAM)
  - Concatenated host-RAM `per_layer_token_embd.weight` (`IQ4_NL`, layers 1 & 14)
  - CSA2 + DSpark (`kv_source_layers`, `index_source_layers`, arbitrary `compress_ratios`
    including 1214's `[0, 4, 1, ...]`, `candidate_source_layer`, `o_groups`, `o_lora_rank`,
    `attn_sinks`, `hc_*` Hyper-Connections)
  - Both Dondon 3D stacked routed experts (`blk.{L}.ffn_{gate,up,down}_exps.weight`) AND
    Chimachima `itq-moe` routed experts (`yaqa.manifest` split `gate`/`up`/`down` or fused
    `gate_up`/`down`) + optional BF16 MoE compensators (`blk.{L}.ffn_comp_{a,b}.weight`).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import gguf

from ..deepseek41.embedding import TOKEN_EMBD_NAME, install_deepseek41_cpu_embedding, is_cpu_pinned_token_embd
from ..deepseek41.engram import ENGRAM_TABLE_NAME, Deepseek41EngramHashLayout
from ..deepseek41_metadata import (
    deepseek41_config_dict,
    resolve_deepseek41_shards,
    validate_deepseek41_csa2_topology,
)
from ..inkling.comp import is_comp_tensor
from ..qwen4_metadata import read_gguf_header_full
from ..weight_utils import SCALAR_GGUF_TYPES, _evict_gguf_reader_pages, gguf_quant_weights_iterator_multi
from ..yaqa_gguf import read_yaqa_profile
from .base import BaseGGUFWeightsAdapter, GGUFLoadSpec

logger = logging.getLogger(__name__)

TABLE = ENGRAM_TABLE_NAME
_ITQ_EXPERT_LOGICAL_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.weight$")

GLOBAL: dict[str, str] = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}

LAYER_BASE: dict[str, str] = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn_sinks.weight": "self_attn.attn_sink",
    "attn_q_a.weight": "self_attn.wq_a.weight",
    "attn_q_a_norm.weight": "self_attn.q_norm.weight",
    "attn_q_b.weight": "self_attn.wq_b.weight",
    "attn_kv.weight": "self_attn.wkv.weight",
    "attn_kv_a_norm.weight": "self_attn.kv_norm.weight",
    "attn_output_a.weight": "self_attn.wo_a.weight",
    "attn_output_b.weight": "self_attn.wo_b.weight",
    "hc_attn_fn.weight": "hc_attn_fn",
    "hc_attn_base.weight": "hc_attn_base",
    "hc_attn_scale.weight": "hc_attn_scale",
    "hc_ffn_fn.weight": "hc_ffn_fn",
    "hc_ffn_base.weight": "hc_ffn_base",
    "hc_ffn_scale.weight": "hc_ffn_scale",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "exp_probs_b.bias": "mlp.gate.bias",
    "ffn_gate_shexp.weight": "mlp.shared_experts.w1.weight",
    "ffn_up_shexp.weight": "mlp.shared_experts.w3.weight",
    "ffn_down_shexp.weight": "mlp.shared_experts.w2.weight",
}

LAYER_OPTIONAL: dict[str, str] = {
    "exp_probs_b_vl.bias": "mlp.gate.bias_vl",
}

LAYER_DONDON_EXPERTS: dict[str, str] = {
    "ffn_gate_exps.weight": "mlp.experts.gate.weight",
    "ffn_up_exps.weight": "mlp.experts.up.weight",
    "ffn_down_exps.weight": "mlp.experts.down.weight",
}

LAYER_KV_SOURCE: dict[str, str] = {
    "attn_compressor_kv.weight": "self_attn.compressor.wkv.weight",
    "attn_compressor_norm.weight": "self_attn.compressor.norm.weight",
    "indexer.attn_k.weight": "self_attn.indexer.wk.weight",
    "indexer.k_norm.weight": "self_attn.indexer.k_norm.weight",
}

LAYER_KV_WGATE: dict[str, str] = {
    "attn_compressor_gate.weight": "self_attn.compressor.wgate.weight",
}

LAYER_INDEX_SOURCE: dict[str, str] = {
    "indexer.attn_q_b.weight": "self_attn.indexer.wq_b.weight",
    "indexer.proj.weight": "self_attn.indexer.weights_proj.weight",
}

LAYER_ENGRAM: dict[str, str] = {
    "engram_kv.weight": "engram.wkv.weight",
    "engram_gate.weight": "engram.gate.weight",
}

# Linear modules that vLLM allocates with quant_config (GGUF linear method when quantized).
LINEAR_SUFFIXES = frozenset(
    (
        "wq_a",
        "wq_b",
        "wkv",
        "wo_a",
        "wo_b",
        "w1",
        "w2",
        "w3",
        "wk",
        "weights_proj",
    )
)

_QUANT_OK = frozenset(("model.embed_tokens.weight", "lm_head.weight"))


def takes_quantized(target: str) -> bool:
    if target in _QUANT_OK or ".mlp.experts." in target:
        return True
    if not target.endswith(".weight"):
        return False
    mod = target.rsplit(".", 1)[0]
    return mod.rsplit(".", 1)[-1] in LINEAR_SUFFIXES


def _tensor_nbytes(shape: tuple[int, ...], qtype: gguf.GGMLQuantizationType) -> int:
    n_elems = 1
    for dim in shape:
        n_elems *= int(dim)
    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    if n_elems % block_size != 0:
        raise ValueError(
            f"Tensor elements {n_elems} not divisible by block_size {block_size} for {qtype.name}"
        )
    return (n_elems // block_size) * type_size


def iter_dequantized(paths: list[str], names: dict[str, str]):
    """Dequantize small non-linear parameters on CPU if a GGUF quantized them."""
    import numpy as np
    import torch
    from gguf.quants import dequantize

    for path in paths:
        for t in gguf.GGUFReader(str(path)).tensors:
            if t.name in names:
                arr = dequantize(t.data, t.tensor_type).astype(np.float32, copy=False)
                shape = tuple(reversed([int(x) for x in t.shape]))
                yield names[t.name], torch.from_numpy(np.ascontiguousarray(arr).reshape(shape))


def _collect_itq_layers(
    itq_moe_logical: set[str] | tuple[str, ...] | list[str],
    num_layers: int,
) -> set[int]:
    by_layer: dict[int, set[str]] = {}
    for logical in itq_moe_logical:
        m = _ITQ_EXPERT_LOGICAL_RE.match(logical)
        if m is None:
            raise ValueError(f"Unsupported DeepSeek-V4.1 itq-moe logical tensor name: {logical}")
        il = int(m.group(1))
        if il < num_layers:
            by_layer.setdefault(il, set()).add(m.group(2))
    for il, parts in by_layer.items():
        valid_split = parts == {"gate", "up", "down"}
        valid_fused = parts == {"gate_up", "down"}
        if not (valid_split or valid_fused):
            raise ValueError(
                f"Incomplete or mixed DeepSeek-V4.1 itq-moe descriptor set at layer {il}: {sorted(parts)}"
            )
    return set(by_layer)


def deepseek41_name_map(
    config: Any,
    names: set[str],
    *,
    itq_moe_logical: set[str] | tuple[str, ...] | list[str] = (),
    ignored_components: set[str] | frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Build strict one-to-one GGUF -> model parameter name map for `deepseek41`.

    Validates:
      - All required global and per-layer tensors are present.
      - KV source layers own `attn_compressor_{kv,norm}` + `indexer.{attn_k,k_norm}` and
        `attn_compressor_gate` iff `compress_ratios[il] > 1`.
      - Indexer source layers own `indexer.{attn_q_b,proj}`.
      - Engram layers own `engram_{kv,gate}`.
      - Every layer uses either Dondon 3D stacked experts (`ffn_{gate,up,down}_exps.weight`)
        OR a complete Chimachima `itq-moe` set (split `gate`/`up`/`down` or fused `gate_up`/`down`).
      - Zero unmapped/stray tensors (e.g., `output.bias` is rejected!).
    """
    n_layers = int(config.num_hidden_layers)
    ratios = [int(r) for r in config.compress_ratios]
    kv_sources = set(int(x) for x in (config.kv_source_layer_ids or ()))
    idx_sources = set(int(x) for x in (config.index_source_layer_ids or ()))
    engram_layers = set(int(x) for x in (config.engram_layer_ids or ()))

    validate_deepseek41_csa2_topology(
        num_layers=n_layers,
        compress_ratios=ratios,
        kv_source_layers=sorted(kv_sources),
        index_source_layers=sorted(idx_sources),
        candidate_source_layer=int(getattr(config, "candidate_source_layer_id", -1)),
        candidate_topk_blocks=int(getattr(config, "candidate_topk_blocks", 0)),
        candidate_block_size=int(getattr(config, "candidate_block_size", 0)),
    )

    itq_layers = _collect_itq_layers(itq_moe_logical, n_layers)

    expected_required: dict[str, str] = {
        "token_embd.weight": GLOBAL["token_embd.weight"],
        "output_norm.weight": GLOBAL["output_norm.weight"],
    }
    if not bool(getattr(config, "tie_word_embeddings", False)):
        expected_required["output.weight"] = GLOBAL["output.weight"]

    expected_optional: dict[str, str] = {}
    if bool(getattr(config, "tie_word_embeddings", False)):
        expected_optional["output.weight"] = GLOBAL["output.weight"]

    for il in range(n_layers):
        src = f"blk.{il}."
        dst = f"model.layers.{il}."
        for k, v in LAYER_BASE.items():
            expected_required[src + k] = dst + v
        for k, v in LAYER_OPTIONAL.items():
            expected_optional[src + k] = dst + v
        if il not in itq_layers:
            for k, v in LAYER_DONDON_EXPERTS.items():
                expected_required[src + k] = dst + v
        if il in kv_sources:
            for k, v in LAYER_KV_SOURCE.items():
                expected_required[src + k] = dst + v
            if ratios[il] > 1:
                for k, v in LAYER_KV_WGATE.items():
                    expected_required[src + k] = dst + v
        if il in idx_sources:
            for k, v in LAYER_INDEX_SOURCE.items():
                expected_required[src + k] = dst + v
        if il in engram_layers:
            for k, v in LAYER_ENGRAM.items():
                expected_required[src + k] = dst + v

    effective = {
        n
        for n in names
        if n != TABLE
        and not n.startswith("itq.table.")
        and n not in ignored_components
        and not is_comp_tensor(n)
        and not (
            n.startswith("blk.")
            and len(n.split(".")) >= 3
            and n.split(".")[1].isdigit()
            and int(n.split(".")[1]) >= n_layers
        )
    }

    missing = sorted(set(expected_required) - effective)
    if missing:
        raise ValueError(f"Missing DeepSeek-V4.1 GGUF tensors ({len(missing)}): {missing[:8]}")

    allowed = set(expected_required) | set(expected_optional)
    unexpected = sorted(effective - allowed)
    if unexpected:
        raise ValueError(f"Unmapped DeepSeek-V4.1 GGUF tensors ({len(unexpected)}): {unexpected[:8]}")

    mapping = dict(expected_required)
    for k, v in expected_optional.items():
        if k in effective:
            mapping[k] = v
    return mapping


def plan_deepseek41_placement(
    tensor_meta: dict[str, dict[str, Any]],
    *,
    require_bf16_token_embd: bool = True,
) -> dict[str, Any]:
    """Compute device placement and exact GPU vs CPU/host byte accounting for DeepSeek-V4.1.

    Rules:
      - `token_embd.weight` -> `"cpu_pinned"` (MUST be untouched `BF16`, excluded from GPU VRAM!)
      - `per_layer_token_embd.weight` -> `"host_engram"` (excluded from GPU VRAM!)
      - All other tensors -> `"gpu"` (included in `gpu_vram_bytes`, deduplicating repeated `itq.table.*`).
    """
    placement: dict[str, str] = {}
    gpu_bytes = 0
    cpu_embed_bytes = 0
    host_engram_bytes = 0

    for name, entry in sorted(tensor_meta.items()):
        qtype = entry["tensor_type"]
        nbytes = _tensor_nbytes(entry["shape"], qtype)
        if name == TOKEN_EMBD_NAME:
            is_cpu_pinned_token_embd(name, qtype.name, require_bf16=require_bf16_token_embd)
            placement[name] = "cpu_pinned"
            cpu_embed_bytes += nbytes
        elif name == TABLE:
            placement[name] = "host_engram"
            host_engram_bytes += nbytes
        else:
            placement[name] = "gpu"
            gpu_bytes += nbytes

    return {
        "placement": placement,
        "gpu_vram_bytes": gpu_bytes,
        "cpu_pinned_embed_bytes": cpu_embed_bytes,
        "host_engram_bytes": host_engram_bytes,
        "total_text_bytes": gpu_bytes + cpu_embed_bytes,
        "total_all_bytes": gpu_bytes + cpu_embed_bytes + host_engram_bytes,
    }


class Deepseek41GGUFAdapter(BaseGGUFWeightsAdapter):
    @classmethod
    def matches(cls, config: Any) -> bool:
        text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
        return getattr(text_cfg, "model_type", None) in ("deepseek_v41", "deepseek_v41_text")

    def prepare_loading(self, model_path: str | Path, model_config: Any) -> GGUFLoadSpec:
        paths = resolve_deepseek41_shards(model_path)
        metadata, _, _ = read_gguf_header_full(paths[0])

        # Fast header scan across all shards (never mmaps a 110 GB Engram shard via GGUFReader).
        tensor_meta: dict[str, dict[str, Any]] = {}
        shard_tensor_names: dict[Path, set[str]] = {}
        engram_info: dict[str, Any] | None = None
        for shard in paths:
            _, entries, _ = read_gguf_header_full(shard)
            s_names: set[str] = set()
            for entry in entries:
                name = entry["name"]
                if name in tensor_meta:
                    # Shared ITQ lookup tables (`itq.table.*`) may be embedded in every shard so
                    # per-shard `read_yaqa_profile` validates standalone; verify shape/type match.
                    if name.startswith("itq.table."):
                        prev = tensor_meta[name]
                        if prev["shape"] != entry["shape"] or prev["tensor_type"] != entry["tensor_type"]:
                            raise ValueError(f"Mismatched duplicated ITQ table tensor across shards: {name}")
                        s_names.add(name)
                        continue
                    raise ValueError(f"Duplicate DeepSeek-V4.1 GGUF tensor across shards: {name}")
                entry["path"] = str(shard)
                tensor_meta[name] = entry
                s_names.add(name)
                if name == TABLE:
                    dim, rows = int(entry["shape"][0]), int(entry["shape"][1])
                    qtype = entry["tensor_type"]
                    engram_info = {
                        "path": str(shard),
                        "offset": int(entry["data_offset"]),
                        "nbytes": _tensor_nbytes(entry["shape"], qtype),
                        "ggml_type": qtype.name,
                        "rows": rows,
                        "dim": dim,
                    }
            shard_tensor_names[shard] = s_names

        # Inspect non-Engram shards for Chimachima `itq-moe` manifests (`yaqa.manifest`).
        active_shards = [
            shard for shard in paths if shard_tensor_names[shard] - {TABLE}
        ]
        itq_moe_descriptors: dict[str, dict[str, Any]] = {}
        components: set[str] = set()
        for shard in active_shards:
            reader = gguf.GGUFReader(str(shard))
            try:
                profile = read_yaqa_profile(reader)
                if profile is not None:
                    for name, desc in profile["tensors"].items():
                        if name in itq_moe_descriptors:
                            raise ValueError(f"Duplicate logical YAQA tensor across shards: {name}")
                        if desc.get("codec") != "itq-moe":
                            raise ValueError(
                                f"Unsupported YAQA codec {desc.get('codec')!r} on DeepSeek-V4.1 tensor {name}"
                            )
                        itq_moe_descriptors[name] = desc
                        components.update(desc.get("components", {}).values())
            finally:
                _evict_gguf_reader_pages(reader, str(shard))
                del reader

        raw_names = set(tensor_meta)
        tensor_shapes = {n: e["shape"] for n, e in tensor_meta.items()}
        config_dict = deepseek41_config_dict(metadata, raw_names, tensor_shapes)
        text_config = (
            model_config.hf_config.get_text_config()
            if hasattr(model_config.hf_config, "get_text_config")
            else model_config.hf_config
        )
        for key in ("num_hidden_layers", "hidden_size", "vocab_size", "compress_ratios"):
            if getattr(text_config, key) != config_dict[key]:
                raise ValueError(
                    f"HF config {key} disagrees with GGUF metadata: "
                    f"{getattr(text_config, key)!r} vs {config_dict[key]!r}"
                )
        text_config.tie_word_embeddings = config_dict["tie_word_embeddings"]

        # Validate CPU-pinned BF16 `token_embd.weight` and compute exact GPU/CPU/host placement.
        placement_info = plan_deepseek41_placement(tensor_meta, require_bf16_token_embd=True)
        text_config.cpu_pinned_token_embd = True
        text_config.deepseek41_placement_summary = {
            "gpu_vram_bytes": placement_info["gpu_vram_bytes"],
            "cpu_pinned_embed_bytes": placement_info["cpu_pinned_embed_bytes"],
            "host_engram_bytes": placement_info["host_engram_bytes"],
            "total_text_bytes": placement_info["total_text_bytes"],
            "token_embd_placement": placement_info["placement"].get(TOKEN_EMBD_NAME),
            "engram_placement": placement_info["placement"].get(TABLE),
        }
        self.placement_info = placement_info

        # Attach host-RAM concatenated Engram table & hash layout (0 bytes GPU VRAM).
        raw_tmap = metadata.get("deepseek41.engram.token_map", metadata.get("deepseek41.engram_compressed_token_map", []))
        token_map = [int(x) for x in raw_tmap] if raw_tmap else []
        if engram_info is not None:
            text_config.deepseek41_engram_table = engram_info
            text_config.deepseek41_engram_token_map = token_map
            if config_dict["engram_layer_ids"]:
                text_config.deepseek41_engram_layout = Deepseek41EngramHashLayout(
                    layer_ids=tuple(config_dict["engram_layer_ids"]),
                    ngram_size=int(config_dict["engram_max_ngram_size"]),
                    heads_per_ngram=int(config_dict["engram_n_heads"]),
                    head_dim=int(config_dict["engram_head_dim"]),
                    multipliers=tuple(config_dict["engram_layer_multipliers"]),
                    head_offsets=tuple(config_dict["engram_head_offsets"]),
                    head_vocab_sizes=tuple(config_dict["engram_head_vocab_sizes"]),
                    pad_token_id=int(config_dict["engram_pad_token_id"]),
                    token_map=tuple(token_map),
                )
        elif config_dict["engram_layer_ids"]:
            text_config.deepseek41_engram_table = None
            text_config.deepseek41_engram_token_map = token_map

        # Record Chimachima `itq-moe` layers and optional BF16 MoE compensators.
        itq_layers = sorted(_collect_itq_layers(set(itq_moe_descriptors), int(text_config.num_hidden_layers)))
        comp_names = {n for n in raw_names if is_comp_tensor(n)}
        text_config.deepseek41_has_itq_moe = bool(itq_layers)
        text_config.deepseek41_itq_moe_layers = itq_layers
        text_config.deepseek41_has_comp = bool(comp_names)
        self.itq_moe_descriptors = itq_moe_descriptors
        self.comp_names = sorted(comp_names)

        mapping = deepseek41_name_map(
            text_config,
            raw_names,
            itq_moe_logical=set(itq_moe_descriptors),
            ignored_components=components,
        )

        unquantized: list[str] = []
        for g_name, target in mapping.items():
            qtype_name = tensor_meta[g_name]["tensor_type"].name
            if qtype_name in SCALAR_GGUF_TYPES and target.endswith(".weight"):
                mod = target.rsplit(".", 1)[0]
                if (
                    target in _QUANT_OK
                    or mod.rsplit(".", 1)[-1] in LINEAR_SUFFIXES
                ):
                    unquantized.append(mod)

        self.dequant_names = {
            g_name: target
            for g_name, target in mapping.items()
            if not takes_quantized(target)
            and tensor_meta[g_name]["tensor_type"].name not in SCALAR_GGUF_TYPES
        }
        direct = {g_name: target for g_name, target in mapping.items() if g_name not in self.dequant_names}

        self.load_spec = GGUFLoadSpec(
            weights_source=[str(p) for p in active_shards],
            unquantized_modules=sorted(set(unquantized)),
            gguf_to_hf_name_map=direct,
            yaqa_subset=bool(itq_moe_descriptors),
            compact_gguf=False,
        )
        return self.load_spec

    def prepare_model(self, model: Any) -> None:
        model.gguf_paths = list(self.load_spec.weights_source)
        text_cfg = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
        if bool(getattr(text_cfg, "cpu_pinned_token_embd", True)):
            install_deepseek41_cpu_embedding(
                model,
                num_embeddings=int(text_cfg.vocab_size),
                embedding_dim=int(text_cfg.hidden_size),
            )

    def prepare_weights(self, model_config: Any):
        yield from iter_dequantized(self.load_spec.weights_source, self.dequant_names)
        yield from gguf_quant_weights_iterator_multi(
            self.load_spec.weights_source,
            self.load_spec.gguf_to_hf_name_map,
        )
