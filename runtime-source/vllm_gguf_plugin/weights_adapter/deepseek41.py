# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 (`deepseek41`) GGUF weights adapter for Dondon & Chimachima ITQ-MoE.

Supports:
  - Canonical `llama-cpp-ds41` / Unsloth 1214 text tensor naming (1,042 text tensors)
  - Emits native HF DeepSeek-V4.1 checkpoint names compatible with BOTH vLLM `0.34.0`
    `DeepseekV41LLMForCausalLM` (text-only default) AND `DeepseekV41ForCausalLM`
    (VL-wrapped `language_model.*`)
  - Original untouched BF16 `token_embd.weight` pinned on CPU (excluded from GPU VRAM)
  - Concatenated host-RAM `per_layer_token_embd.weight` (`IQ4_NL`, layers 1 & 14)
  - CSA2 + DSpark (`kv_source_layers`, `index_source_layers`, arbitrary `compress_ratios`
    including 1214's `[0, 4, 1, ...]`, `candidate_source_layer`, `o_groups`, `o_lora_rank`,
    `attn_sinks`, `hc_*` Hyper-Connections)
  - Both Dondon 3D stacked routed experts (`blk.{L}.ffn_{gate,up,down}_exps.weight`) AND
    TP-sharded Chimachima `itq-moe` routed experts (`yaqa.manifest` split `gate`/`up`/`down`
    or fused `gate_up`/`down`) + optional BF16 MoE compensators (`blk.{L}.ffn_comp_{a,b}.weight`).
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

import gguf
import torch

from ..deepseek41.embedding import (
    TOKEN_EMBD_NAME,
    install_deepseek41_cpu_embedding,
    is_cpu_pinned_token_embd,
)
from ..deepseek41.engram import (
    ENGRAM_TABLE_NAME,
    Deepseek41EngramHashLayout,
    install_deepseek41_host_engram,
)
from ..deepseek41.moe import load_deepseek41_gguf_experts, load_deepseek41_itq_and_comp
from ..deepseek41_metadata import (
    deepseek41_config_dict,
    resolve_deepseek41_shards,
    validate_deepseek41_csa2_topology,
)
from ..inkling.comp import is_comp_tensor
from ..qwen4_metadata import read_gguf_header_full
from ..weight_utils import (
    SCALAR_GGUF_TYPES,
    _evict_gguf_reader_pages,
    gguf_quant_weights_iterator_multi,
)
from ..yaqa_gguf import read_yaqa_profile
from .base import BaseGGUFWeightsAdapter, GGUFLoadSpec

logger = logging.getLogger(__name__)

TABLE = ENGRAM_TABLE_NAME
_ITQ_EXPERT_LOGICAL_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.weight$")

_SCALAR_DTYPE_TO_QTYPE = {
    torch.float32: int(gguf.GGMLQuantizationType.F32),
    torch.float16: int(gguf.GGMLQuantizationType.F16),
    torch.bfloat16: int(gguf.GGMLQuantizationType.BF16),
}

# Native HF DeepSeek-V4.1 checkpoint names consumed by BOTH
# `DeepseekV41LLMForCausalLM.hf_to_vllm_mapper` AND `DeepseekV41ForCausalLM.hf_to_vllm_mapper`.
GLOBAL: dict[str, str] = {
    "token_embd.weight": "embed.weight",
    "output_norm.weight": "norm.weight",
    "output.weight": "head.weight",
}

LAYER_BASE: dict[str, str] = {
    "attn_norm.weight": "attn_norm.weight",
    "attn_sinks.weight": "attn.attn_sink",
    "attn_q_a.weight": "attn.wq_a.weight",
    "attn_q_a_norm.weight": "attn.q_norm.weight",
    "attn_q_b.weight": "attn.wq_b.weight",
    "attn_kv.weight": "attn.wkv.weight",
    "attn_kv_a_norm.weight": "attn.kv_norm.weight",
    "attn_output_a.weight": "attn.wo_a.weight",
    "attn_output_b.weight": "attn.wo_b.weight",
    "hc_attn_fn.weight": "hc_attn_fn",
    "hc_attn_base.weight": "hc_attn_base",
    "hc_attn_scale.weight": "hc_attn_scale",
    "hc_ffn_fn.weight": "hc_ffn_fn",
    "hc_ffn_base.weight": "hc_ffn_base",
    "hc_ffn_scale.weight": "hc_ffn_scale",
    "ffn_norm.weight": "ffn_norm.weight",
    "ffn_gate_inp.weight": "ffn.gate.weight",
    "exp_probs_b.bias": "ffn.gate.bias",
    "ffn_gate_shexp.weight": "ffn.shared_experts.w1.weight",
    "ffn_up_shexp.weight": "ffn.shared_experts.w3.weight",
    "ffn_down_shexp.weight": "ffn.shared_experts.w2.weight",
}

LAYER_OPTIONAL: dict[str, str] = {
    "exp_probs_b_vl.bias": "ffn.gate.bias_vl",
}

LAYER_DONDON_EXPERTS: dict[str, str] = {
    "ffn_gate_exps.weight": "ffn.experts.w1.weight",
    "ffn_up_exps.weight": "ffn.experts.w3.weight",
    "ffn_down_exps.weight": "ffn.experts.w2.weight",
}

LAYER_KV_SOURCE: dict[str, str] = {
    "attn_compressor_kv.weight": "attn.compressor.wkv.weight",
    "attn_compressor_norm.weight": "attn.compressor.norm.weight",
    "indexer.attn_k.weight": "attn.indexer.wk.weight",
    "indexer.k_norm.weight": "attn.indexer.k_norm.weight",
}

LAYER_KV_WGATE: dict[str, str] = {
    "attn_compressor_gate.weight": "attn.compressor.wgate.weight",
}

LAYER_INDEX_SOURCE: dict[str, str] = {
    "indexer.attn_q_b.weight": "attn.indexer.wq_b.weight",
    "indexer.proj.weight": "attn.indexer.weights_proj.weight",
}

LAYER_ENGRAM: dict[str, str] = {
    "engram_kv.weight": "engram.wkv.weight",
    # GGUF folds `engram.q_weight * engram.k_weight` into `engram_gate.weight`;
    # `prepare_weights` yields `engram.q_weight` from `engram_gate.weight` and
    # synthesizes `engram.k_weight = ones` so `q * k == engram_gate`.
    "engram_gate.weight": "engram.q_weight",
}

# Exact target suffixes that vLLM allocates with `quant_config=GGUFConfig` (can receive
# `.qweight` + `.qweight_type`). Explicitly EXCLUDES:
#   - `embed.weight` (CPU-pinned untouched BF16)
#   - `attn.wo_a.weight` (read directly via `wo_a.weight` in `deep_gemm_fp8_o_proj` BMM!)
#   - `attn.compressor.{wkv,wgate}.weight` (`quant_config=None` in vLLM `DeepseekCompressor`)
#   - `attn.indexer.{wk,weights_proj}.weight` (`quant_config=None` in vLLM `DeepseekV4Indexer`)
#   - `ffn.gate.weight` (`GateLinear`, `quant_config=None`)
_QUANTIZED_TARGET_SUFFIXES = (
    ".attn.wq_a.weight",
    ".attn.wkv.weight",
    ".attn.wq_b.weight",
    ".attn.wo_b.weight",
    ".attn.indexer.wq_b.weight",
    ".ffn.shared_experts.w1.weight",
    ".ffn.shared_experts.w2.weight",
    ".ffn.shared_experts.w3.weight",
    ".engram.wkv.weight",
)

_QUANT_OK = frozenset(("head.weight",))
_ROW_PARALLEL_QUANT_SUFFIXES = (
    ".ffn.shared_experts.w2.weight",
    ".attn.wo_b.weight",
)


def _infer_tp_size(model_config: Any) -> int:
    pcfg = getattr(model_config, "parallel_config", None)
    if pcfg is not None and getattr(pcfg, "tensor_parallel_size", None) is not None:
        return max(1, int(pcfg.tensor_parallel_size))
    tp = getattr(model_config, "tensor_parallel_size", None)
    if tp is not None:
        return max(1, int(tp))
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        return max(1, int(get_tensor_model_parallel_world_size()))
    except Exception:
        pass
    try:
        from vllm.config import get_current_vllm_config_or_none

        vcfg = get_current_vllm_config_or_none()
        if vcfg is not None and getattr(vcfg, "parallel_config", None) is not None:
            return max(1, int(vcfg.parallel_config.tensor_parallel_size))
    except Exception:
        pass
    return 1


def takes_quantized(target: str) -> bool:
    """Return True iff vLLM's target module can receive GGUF `.qweight`/`.qweight_type`."""
    if target in _QUANT_OK or ".ffn.experts." in target:
        return True
    return target.endswith(_QUANTIZED_TARGET_SUFFIXES)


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
    """Dequantize small or BMM/unquantized GGUF tensors on CPU into dense float32."""
    if not names:
        return
    import numpy as np
    from gguf.quants import dequantize

    for path in paths:
        reader = gguf.GGUFReader(str(path))
        try:
            for t in reader.tensors:
                if t.name in names:
                    arr = dequantize(t.data, t.tensor_type).astype(np.float32, copy=False)
                    shape = tuple(reversed([int(x) for x in t.shape]))
                    yield names[t.name], torch.from_numpy(np.ascontiguousarray(arr).reshape(shape))
        finally:
            _evict_gguf_reader_pages(reader, str(path))
            del reader


def iter_dequantized_bf16(
    paths: list[str],
    names: dict[str, str],
    *,
    row_chunk: int = 4096,
):
    """Dequantize or cast non-BF16 CPU-pinned GGUF tensors (e.g. quantized `token_embd.weight`)
    in bounded row chunks straight into contiguous CPU `torch.bfloat16`.
    """
    if not names:
        return
    import numpy as np
    from gguf.quants import dequantize

    for path in paths:
        reader = gguf.GGUFReader(str(path))
        try:
            for t in reader.tensors:
                if t.name not in names:
                    continue
                target = names[t.name]
                shape = tuple(reversed([int(x) for x in t.shape]))
                qtype = t.tensor_type
                if qtype.name == "BF16":
                    raw_u16 = np.array(t.data.view(np.uint8), copy=True).view(np.uint16)
                    if getattr(reader, "byte_order", "I") == "S":
                        raw_u16 = raw_u16.byteswap()
                    yield target, torch.from_numpy(np.ascontiguousarray(raw_u16)).view(torch.bfloat16).reshape(shape)
                    continue
                if qtype.name in SCALAR_GGUF_TYPES:
                    arr = np.array(t.data, copy=True)
                    yield target, torch.from_numpy(arr).reshape(shape).to(dtype=torch.bfloat16).contiguous()
                    continue
                if len(shape) == 2:
                    rows, cols = shape
                    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
                    row_bytes = (cols // block_size) * type_size
                    data_2d = t.data.view(np.uint8).reshape(rows, row_bytes)
                    out = torch.empty((rows, cols), dtype=torch.bfloat16, device="cpu")
                    step = max(1, int(row_chunk))
                    for r0 in range(0, rows, step):
                        r1 = min(rows, r0 + step)
                        chunk_f32 = dequantize(np.ascontiguousarray(data_2d[r0:r1]), qtype).astype(
                            np.float32, copy=False
                        )
                        out[r0:r1].copy_(
                            torch.from_numpy(np.ascontiguousarray(chunk_f32).reshape(r1 - r0, cols)).to(
                                torch.bfloat16
                            )
                        )
                    yield target, out
                else:
                    arr = dequantize(t.data, qtype).astype(np.float32, copy=False)
                    yield target, torch.from_numpy(np.ascontiguousarray(arr).reshape(shape)).to(
                        dtype=torch.bfloat16
                    ).contiguous()
        finally:
            _evict_gguf_reader_pages(reader, str(path))
            del reader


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
    """Build strict one-to-one GGUF -> HF DeepSeek-V4.1 parameter name map.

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
    ratios = [int(r) for r in list(config.compress_ratios)[:n_layers]]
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
        dst = f"layers.{il}."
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


def _model_has_bias_vl_param(model: Any) -> bool:
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if not layers:
        return False
    for layer in layers:
        if type(layer).__name__ == "PPMissingLayer":
            continue
        moe = getattr(layer, "ffn", None) or getattr(layer, "mlp", None)
        gate = getattr(moe, "gate", None) if moe is not None else None
        if gate is not None and getattr(gate, "bias_vl", None) is not None:
            return True
    return False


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
        hf_cfg = model_config.hf_config
        text_config = hf_cfg.get_text_config() if hasattr(hf_cfg, "get_text_config") else hf_cfg
        n_layers = int(config_dict["num_hidden_layers"])
        for key in ("num_hidden_layers", "hidden_size", "vocab_size"):
            if getattr(text_config, key) != config_dict[key]:
                raise ValueError(
                    f"HF config {key} disagrees with GGUF metadata: "
                    f"{getattr(text_config, key)!r} vs {config_dict[key]!r}"
                )
        # Upstream HF config.json may include trailing MTP compress_ratios entries (e.g. 43 vs 40).
        hf_ratios = [int(r) for r in list(getattr(text_config, "compress_ratios"))[:n_layers]]
        gguf_ratios = [int(r) for r in list(config_dict["compress_ratios"])[:n_layers]]
        if hf_ratios != gguf_ratios:
            raise ValueError(
                f"HF config compress_ratios disagrees with GGUF metadata: {hf_ratios!r} vs {gguf_ratios!r}"
            )
        text_config.tie_word_embeddings = config_dict["tie_word_embeddings"]

        # Validate CPU-pinned `token_embd.weight` and compute exact GPU/CPU/host placement.
        # Fast-path keeps untouched BF16 zero-dequant; if an Unsloth GGUF quantized `token_embd.weight`,
        # dequantize to CPU-pinned BF16 on load unless `KAILLM_DEEPSEEK41_STRICT_BF16_EMBED=1`.
        strict_bf16_embed = os.environ.get("KAILLM_DEEPSEEK41_STRICT_BF16_EMBED", "0") == "1"
        placement_info = plan_deepseek41_placement(
            tensor_meta, require_bf16_token_embd=strict_bf16_embed
        )
        self._dequant_bf16_names: dict[str, str] = {}
        token_embd_meta = tensor_meta.get(TOKEN_EMBD_NAME)
        if token_embd_meta is not None and token_embd_meta["tensor_type"].name != "BF16":
            logger.warning(
                "DeepSeek-V4.1 %s is %s (non-BF16); dequantizing to CPU-pinned BF16 on load "
                "(0 B GPU VRAM). Set KAILLM_DEEPSEEK41_STRICT_BF16_EMBED=1 to enforce strict BF16.",
                TOKEN_EMBD_NAME,
                token_embd_meta["tensor_type"].name,
            )
            self._dequant_bf16_names[TOKEN_EMBD_NAME] = GLOBAL[TOKEN_EMBD_NAME]
        placement_summary = {
            "gpu_vram_bytes": placement_info["gpu_vram_bytes"],
            "cpu_pinned_embed_bytes": placement_info["cpu_pinned_embed_bytes"],
            "host_engram_bytes": placement_info["host_engram_bytes"],
            "total_text_bytes": placement_info["total_text_bytes"],
            "token_embd_placement": placement_info["placement"].get(TOKEN_EMBD_NAME),
            "engram_placement": placement_info["placement"].get(TABLE),
        }
        for cfg_obj in (hf_cfg, text_config):
            cfg_obj.cpu_pinned_token_embd = True
            cfg_obj.deepseek41_placement_summary = placement_summary
        self.placement_info = placement_info

        # Attach host-RAM concatenated Engram table & hash layout (0 bytes GPU VRAM).
        raw_tmap = metadata.get(
            "deepseek41.engram.token_map", metadata.get("deepseek41.engram_compressed_token_map", [])
        )
        token_map = [int(x) for x in raw_tmap] if raw_tmap else []
        engram_layout = None
        if engram_info is not None and config_dict["engram_layer_ids"]:
            engram_layout = Deepseek41EngramHashLayout(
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
        for cfg_obj in (hf_cfg, text_config):
            cfg_obj.deepseek41_engram_table = engram_info
            cfg_obj.deepseek41_engram_token_map = token_map
            if engram_layout is not None:
                cfg_obj.deepseek41_engram_layout = engram_layout

        # Record Chimachima `itq-moe` layers, Dondon / Unsloth 3D GGML MoE layers, and BF16 compensators.
        itq_layers = sorted(_collect_itq_layers(set(itq_moe_descriptors), n_layers))
        itq_layer_set = set(itq_layers)
        dondon_layers = sorted(
            il
            for il in range(n_layers)
            if il not in itq_layer_set
            and all(f"blk.{il}.{suf}" in raw_names for suf in LAYER_DONDON_EXPERTS)
        )
        comp_names = {n for n in raw_names if is_comp_tensor(n)}
        for cfg_obj in (hf_cfg, text_config):
            cfg_obj.deepseek41_has_itq_moe = bool(itq_layers)
            cfg_obj.deepseek41_itq_moe_layers = itq_layers
            cfg_obj.deepseek41_has_gguf_moe = bool(dondon_layers)
            cfg_obj.deepseek41_gguf_moe_layers = dondon_layers
            cfg_obj.deepseek41_has_comp = bool(comp_names)
        self.itq_moe_descriptors = itq_moe_descriptors
        self.dondon_layers = dondon_layers
        self.comp_names = sorted(comp_names)

        mapping = deepseek41_name_map(
            text_config,
            raw_names,
            itq_moe_logical=set(itq_moe_descriptors),
            ignored_components=components,
        )
        # 3D stacked GGML routed experts are loaded rank-locally off memmap by `Deepseek41GGUFExperts`
        # (1× total VRAM, preserving full `moe_intermediate_size = 2304 = 9 * 256` per expert).
        dondon_expert_keys = {
            f"blk.{il}.{suf}" for il in dondon_layers for suf in LAYER_DONDON_EXPERTS
        }

        # Build `unquantized_modules`:
        # - Always keep `model.embed_tokens` (CPU BF16) and every `layers.{il}.attn.wo_a`
        #   (read directly via `wo_a.weight` in `deep_gemm_fp8_o_proj` BMM!) unquantized.
        # - Mark any quantized-capable linear / `lm_head` whose GGUF tensor is scalar.
        # - Mark any RowParallel quantized tensor (e.g. `ffn_down_shexp` with `QK_K=256` under TP=4
        #   where `2304 // 4 = 576 % 256 != 0`) unquantized and dequantize it safely on CPU!
        unquantized: list[str] = ["model.embed_tokens"]
        for il in range(n_layers):
            unquantized.append(f"layers.{il}.attn.wo_a")

        tp_size = _infer_tp_size(model_config)
        forced_dequant_row_parallel: set[str] = set()
        target_to_qtype: dict[str, str] = {}
        for g_name, target in mapping.items():
            if g_name in dondon_expert_keys:
                continue
            qtype = tensor_meta[g_name]["tensor_type"]
            qtype_name = qtype.name
            target_to_qtype[target] = qtype_name
            if qtype_name in SCALAR_GGUF_TYPES and takes_quantized(target):
                if target == "head.weight":
                    unquantized.append("lm_head")
                elif target.endswith(".weight"):
                    unquantized.append(target.rsplit(".", 1)[0])
            elif (
                tp_size > 1
                and qtype_name not in SCALAR_GGUF_TYPES
                and target.endswith(_ROW_PARALLEL_QUANT_SUFFIXES)
            ):
                block_size, _ = gguf.GGML_QUANT_SIZES[qtype]
                in_cols = int(tensor_meta[g_name]["shape"][0])
                if in_cols % tp_size != 0 or (in_cols // tp_size) % block_size != 0:
                    forced_dequant_row_parallel.add(g_name)
                    unquantized.append(target.rsplit(".", 1)[0])

        if forced_dequant_row_parallel:
            first_g = sorted(forced_dequant_row_parallel)[0]
            first_qt = tensor_meta[first_g]["tensor_type"]
            first_bs, _ = gguf.GGML_QUANT_SIZES[first_qt]
            first_cols = int(tensor_meta[first_g]["shape"][0])
            logger.info(
                "DeepSeek-V4.1 TP=%d: dequantizing %d RowParallel tensor(s) whose per-rank cols "
                "are not divisible by GGML block_size (e.g. %s %s: cols=%d -> %d %% %d != 0)",
                tp_size,
                len(forced_dequant_row_parallel),
                first_g,
                first_qt.name,
                first_cols,
                first_cols // tp_size,
                first_bs,
            )

        # Detect mixed scalar+quantized fused shards (`fused_wqa_wkv`, `shared_experts.gate_up_proj`).
        mixed_scalar_fused: set[str] = set()
        for il in range(n_layers):
            for pair in (
                (f"layers.{il}.attn.wq_a.weight", f"layers.{il}.attn.wkv.weight"),
                (
                    f"layers.{il}.ffn.shared_experts.w1.weight",
                    f"layers.{il}.ffn.shared_experts.w3.weight",
                ),
            ):
                q0, q1 = target_to_qtype.get(pair[0]), target_to_qtype.get(pair[1])
                if q0 is None or q1 is None:
                    continue
                s0, s1 = q0 in SCALAR_GGUF_TYPES, q1 in SCALAR_GGUF_TYPES
                if s0 != s1:
                    mixed_scalar_fused.add(pair[0] if s0 else pair[1])
        self._mixed_scalar_fused_targets = mixed_scalar_fused

        self.dequant_names = {
            g_name: target
            for g_name, target in mapping.items()
            if g_name not in dondon_expert_keys
            and g_name not in self._dequant_bf16_names
            and (not takes_quantized(target) or g_name in forced_dequant_row_parallel)
            and tensor_meta[g_name]["tensor_type"].name not in SCALAR_GGUF_TYPES
        }
        direct = {
            g_name: target
            for g_name, target in mapping.items()
            if g_name not in dondon_expert_keys
            and g_name not in self._dequant_bf16_names
            and g_name not in self.dequant_names
        }
        self._model_has_bias_vl = int(getattr(text_config, "vision_n_layers", 0) or 0) > 0

        self.load_spec = GGUFLoadSpec(
            weights_source=[str(p) for p in active_shards],
            unquantized_modules=sorted(set(unquantized)),
            gguf_to_hf_name_map=direct,
            yaqa_subset=bool(itq_moe_descriptors),
            compact_gguf=False,
        )
        return self.load_spec

    def prepare_model(self, model: Any) -> None:
        lm = getattr(model, "language_model", model)
        paths = list(self.load_spec.weights_source)
        model.gguf_paths = paths
        lm.gguf_paths = paths

        cfg = getattr(lm, "config", None) or self.config
        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg

        # 1. Fail-closed CPU-pinned BF16 `token_embd.weight` placement.
        if bool(getattr(text_cfg, "cpu_pinned_token_embd", True)):
            install_deepseek41_cpu_embedding(
                model,
                num_embeddings=int(text_cfg.vocab_size),
                embedding_dim=int(text_cfg.hidden_size),
                strict=True,
            )

        # 2. Fail-closed host-RAM `IQ4_NL` Engram attachment on owned Engram layers (1, 14).
        if getattr(text_cfg, "deepseek41_engram_table", None) is not None:
            install_deepseek41_host_engram(model, text_cfg, strict=True)

        # 3. Record whether `gate.bias_vl` is allocated on this model (skip if vision_n_layers == 0).
        self._model_has_bias_vl = _model_has_bias_vl_param(model)

        # 4. Attach rank-local TP-sharded ITQ-MoE stages & compensators onto `.ffn` (no 4× duplication).
        if getattr(text_cfg, "deepseek41_has_itq_moe", False) or (
            getattr(text_cfg, "deepseek41_has_comp", False)
            and not getattr(text_cfg, "deepseek41_has_gguf_moe", False)
        ):
            if not getattr(lm, "_kaillm_ds41_itq_loaded", False):
                n_itq, n_comp = load_deepseek41_itq_and_comp(model, strict=True)
                logger.info(
                    "Attached DeepSeek-V4.1 rank-local ITQ-MoE extensions in prepare_model: "
                    "itq_layers=%d, compensators=%d",
                    n_itq,
                    n_comp,
                )

        # 5. Attach rank-local TP-sharded 3D GGML experts (`UD-IQ1_*` / `dondon-120gb`) onto `.ffn`.
        if getattr(text_cfg, "deepseek41_has_gguf_moe", False):
            if not getattr(lm, "_kaillm_ds41_gguf_experts_loaded", False):
                n_gguf, n_comp = load_deepseek41_gguf_experts(model, strict=True)
                logger.info(
                    "Attached DeepSeek-V4.1 rank-local 3D GGML experts in prepare_model: "
                    "gguf_layers=%d, compensators=%d",
                    n_gguf,
                    n_comp,
                )

    def _emit_weight(self, name: str, tensor: torch.Tensor):
        if name.endswith(".ffn.gate.bias_vl") and not self._model_has_bias_vl:
            return
        if name in self._mixed_scalar_fused_targets and name.endswith(".weight"):
            qtype_id = _SCALAR_DTYPE_TO_QTYPE.get(tensor.dtype)
            if qtype_id is not None:
                stem = name[:-7]
                yield stem + ".qweight_type", torch.tensor(qtype_id, dtype=torch.uint8)
                yield stem + ".qweight", tensor
                return
        yield name, tensor
        if name.endswith(".engram.q_weight"):
            # Pair folded `engram_gate` (loaded as `q_weight`) with `k_weight = ones` so
            # vLLM's `_fused_engram_post_wkv_kernel` (`hidden * q * k * key`) is mathematically exact.
            yield name[:-8] + "k_weight", torch.ones_like(tensor, dtype=torch.bfloat16)

    def prepare_weights(self, model_config: Any):
        del model_config
        for name, tensor in iter_dequantized_bf16(
            self.load_spec.weights_source, getattr(self, "_dequant_bf16_names", {})
        ):
            yield from self._emit_weight(name, tensor)
        for name, tensor in iter_dequantized(self.load_spec.weights_source, self.dequant_names):
            yield from self._emit_weight(name, tensor)
        for name, tensor in gguf_quant_weights_iterator_multi(
            self.load_spec.weights_source,
            self.load_spec.gguf_to_hf_name_map,
        ):
            yield from self._emit_weight(name, tensor)
