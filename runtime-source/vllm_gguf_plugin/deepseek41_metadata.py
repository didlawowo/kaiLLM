# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 (`deepseek41`) GGUF metadata, CSA2/DSpark topology & tokenizer conversion.

Parses canonical `deepseek41` GGUF files (stock `llama-cpp-ds41` / Dondon 3D stacked
experts as well as Chimachima `itq-moe` + optional BF16 compensators) without GPU
imports. Validates:
  - CSA2 + DSpark topology (`kv_source_layers`, `index_source_layers`, `compress_ratios`
    supporting arbitrary non-negative ratios including 1017 `[0, 0, 2, ..., 1, ...]` AND
    1214 `[0, 4, 1, ...]`, `candidate_source_layer`, `o_groups`, `o_lora_rank`, `hc_*`)
  - Concatenated host-RAM Engram layout (`ple.layers`, `ple.ngram_size`,
    `ple.heads_per_ngram`, `embedding_length_per_layer_input`, `ple.layer_multipliers`,
    `ple.head_offsets`, `ple.head_vocab_sizes`, `engram.pad_token_id`, `engram.token_map`)
  - Tokenizer & chat template preservation (including numeric `reasoning_effort=50/75`
    and full context length `>= 327680` / `1048576` with zero silent clipping).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from filelock import FileLock

from .qwen35_metadata import resolve_gguf_shards
from .qwen4_metadata import read_gguf_header_full

DEEPSEEK41_METADATA_VERSION = 2
ARCH = "deepseek41"
INT32_MAX = (1 << 31) - 1

# Exact DeepSeek-V3/V4/V4.1 ByteLevel BPE pre-tokenizer regex stages (matches upstream/tokenizer.json).
DEEPSEEK41_PRETOKENIZERS = [
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+|"
    r" ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
]

_ACCEPTED_PRETOKENIZERS = frozenset(
    (
        None,
        "",
        "default",
        "joyai-llm",
        "deepseek-v3",
        "deepseek-v3.2",
        "deepseek-v4",
        "deepseek-r1",
        "deepseek41",
        "deepseek-llm",
        "deepseek-coder",
        "gpt2",
    )
)
_GATING_FUNC_MAP = {
    1: "softmax",
    2: "sigmoid",
    4: "sqrtsoftplus",
}


def _req(md: dict[str, Any], name: str) -> Any:
    key = f"{ARCH}.{name}"
    if key not in md:
        raise ValueError(f"Missing required DeepSeek-V4.1 GGUF metadata: {key}")
    return md[key]


def _as_list(value: Any, n: int | None = None) -> list[Any]:
    if value is None:
        return [] if n is None else [0] * n
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    return [value] if n is None else [value] * n


def _is_engram_only_gguf(path: Path) -> bool:
    try:
        _, tensors, _ = read_gguf_header_full(path)
        return len(tensors) == 1 and tensors[0]["name"] == "per_layer_token_embd.weight"
    except (OSError, struct.error, ValueError):
        return False


def resolve_deepseek41_shards(model: str | Path) -> list[Path]:
    """Resolve DeepSeek-V4.1 GGUF shard(s) plus optional external host Engram shard.

    Checks `KAILLM_DEEPSEEK41_ENGRAM` first, then `KAILLM_QWEN4_PLE` (shared `--ple` CLI flag),
    then standard multi-shard GGUF discovery (`resolve_gguf_shards`).
    """
    path = Path(model)
    engram_env = (
        os.environ.get("KAILLM_DEEPSEEK41_ENGRAM", "").strip()
        or os.environ.get("KAILLM_QWEN4_PLE", "").strip()
    )
    if engram_env:
        engram_path = Path(engram_env).expanduser()
        if not engram_path.is_file():
            raise FileNotFoundError(f"DeepSeek-V4.1 Engram file not found: {engram_path}")
        match = re.fullmatch(r"(.*)-(\d+)-of-(\d+)\.gguf", path.name, re.IGNORECASE)
        if match is not None:
            prefix, index, count = match.groups()
            total = int(count)
            shards: list[Path] = []
            for i in range(1, total + 1):
                sp = path.with_name(f"{prefix}-{i:0{len(index)}d}-of-{count}.gguf")
                if not sp.is_file():
                    if i == 1:
                        raise FileNotFoundError(sp)
                    continue
                if _is_engram_only_gguf(sp):
                    continue
                shards.append(sp)
            if engram_path.resolve() not in {p.resolve() for p in shards}:
                shards.append(engram_path)
            return shards
        if not path.is_file():
            raise FileNotFoundError(path)
        shards = [path]
        if engram_path.resolve() != path.resolve():
            shards.append(engram_path)
        return shards
    return resolve_gguf_shards(path)


def validate_deepseek41_csa2_topology(
    *,
    num_layers: int,
    compress_ratios: list[int] | tuple[int, ...],
    kv_source_layers: list[int] | tuple[int, ...],
    index_source_layers: list[int] | tuple[int, ...],
    candidate_source_layer: int = -1,
    candidate_topk_blocks: int = 0,
    candidate_block_size: int = 0,
) -> dict[str, Any]:
    """Validate DS4.1 CSA2 KV/indexer/candidate topology for any non-negative compress_ratios.

    Supports both DeepSeek-V4.1-Flash-1017 (`[0, 0, 2, ..., 1, ...]`) and
    DeepSeek-V4.1-Flash-1214 (`[0, 4, 1, ...]`) ratios (i.e. any ratio `r >= 0`,
    not restricted to `r <= 2`!).
    """
    n_layer = int(num_layers)
    if n_layer < 1:
        raise ValueError(f"DeepSeek-V4.1 block_count must be >= 1, got {n_layer}")
    ratios = [int(r) for r in compress_ratios]
    if len(ratios) < n_layer:
        raise ValueError(
            f"DeepSeek-V4.1 compress_ratios length ({len(ratios)}) is shorter than block_count ({n_layer})"
        )
    if any(r < 0 for r in ratios[:n_layer]):
        raise ValueError(f"DeepSeek-V4.1 compress_ratios must be non-negative: {ratios[:n_layer]}")

    kv_src = [int(x) for x in kv_source_layers]
    idx_src = [int(x) for x in index_source_layers]
    if kv_src != sorted(set(kv_src)):
        raise ValueError(f"DeepSeek-V4.1 kv_source_layers must be strictly ascending unique ids: {kv_src}")
    if idx_src != sorted(set(idx_src)):
        raise ValueError(f"DeepSeek-V4.1 index_source_layers must be strictly ascending unique ids: {idx_src}")
    if any(il < 0 or il >= n_layer for il in kv_src) or any(il < 0 or il >= n_layer for il in idx_src):
        raise ValueError("DeepSeek-V4.1 kv/index source layer out of range")

    kv_set = set(kv_src)
    idx_set = set(idx_src)
    kv_map = [-1] * n_layer
    idx_map = [-1] * n_layer
    last_kv = -1
    last_idx = -1
    for il in range(n_layer):
        ratio = ratios[il]
        is_kv = il in kv_set
        is_idx = il in idx_set
        if (is_kv or is_idx) and ratio == 0:
            raise ValueError(f"DeepSeek-V4.1 source layer {il} has compress ratio 0")
        if is_kv:
            last_kv = il
        if is_idx:
            last_idx = il
        if ratio == 0:
            continue
        if (
            last_kv < 0
            or last_idx < last_kv
            or ratios[last_kv] != ratio
            or ratios[last_idx] != ratio
        ):
            raise ValueError(
                f"DeepSeek-V4.1 layer {il}: ratio {ratio} without a matching kv/index source "
                f"(last_kv={last_kv}, last_idx={last_idx})"
            )
        kv_map[il] = last_kv
        idx_map[il] = last_idx

    cs = int(candidate_source_layer)
    if cs >= 0:
        if (
            cs >= n_layer
            or idx_map[cs] != cs
            or int(candidate_block_size) <= 0
            or int(candidate_topk_blocks) <= 0
        ):
            raise ValueError(
                "DeepSeek-V4.1 invalid candidate selection: source must be an index source "
                "and candidate block_size / top_k_blocks must be > 0"
            )
        for il in range(cs + 1, n_layer):
            if idx_map[il] == il and ratios[il] != ratios[cs]:
                raise ValueError(
                    f"DeepSeek-V4.1 candidate consumer index layer {il} (ratio {ratios[il]}) "
                    f"must share candidate source layer {cs}'s ratio ({ratios[cs]})"
                )

    wgate_layers = [il for il in kv_src if ratios[il] > 1]
    distinct_ratios = sorted({r for r in ratios[:n_layer] if r > 0})
    return {
        "kv_source_map": kv_map,
        "index_source_map": idx_map,
        "kv_wgate_layers": wgate_layers,
        "distinct_nonzero_ratios": distinct_ratios,
    }


def validate_deepseek41_engram_metadata(
    *,
    num_layers: int,
    engram_layers: list[int],
    ngram_size: int,
    heads_per_ngram: int,
    head_dim: int,
    layer_multipliers: list[int],
    head_offsets: list[int],
    head_vocab_sizes: list[int],
    pad_token_id: int,
    token_map: list[int],
    table_shape: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Validate concatenated host-RAM Engram metadata matching `deepseek41.cpp:85-164`."""
    n_e = len(engram_layers)
    if n_e == 0:
        return {
            "enabled": False,
            "n_modules": 0,
            "n_cols": 0,
            "total_rows": 0,
            "layer_row_ranges": {},
            "primes_nested": [],
            "multipliers_nested": [],
        }
    n_gram = int(ngram_size)
    n_heads = int(heads_per_ngram)
    h_dim = int(head_dim)
    n_cols = (n_gram - 1) * n_heads if n_gram >= 2 else 0
    if (
        n_cols == 0
        or h_dim <= 0
        or len(layer_multipliers) != n_e * n_gram
        or len(head_vocab_sizes) != n_e * n_cols
        or len(head_offsets) != n_e * n_cols
    ):
        raise ValueError(
            "DeepSeek-V4.1 engram metadata dimensions inconsistent: "
            f"n_e={n_e}, n_gram={n_gram}, n_heads={n_heads}, head_dim={h_dim}, "
            f"len(mult)={len(layer_multipliers)}, len(primes)={len(head_vocab_sizes)}, "
            f"len(offsets)={len(head_offsets)}"
        )
    if token_map and not (0 <= int(pad_token_id) < len(token_map)):
        raise ValueError(
            f"DeepSeek-V4.1 engram_pad_token_id ({pad_token_id}) out of range for token_map ({len(token_map)})"
        )
    for idx, lid in enumerate(engram_layers):
        if lid < 0 or lid >= num_layers or (idx > 0 and lid <= engram_layers[idx - 1]):
            raise ValueError(f"DeepSeek-V4.1 engram layer {lid} out of range or out of order")

    max_row = 0
    for c in range(n_e * n_cols):
        prime = int(head_vocab_sizes[c])
        offset = int(head_offsets[c])
        if prime < 2 or offset < 0 or offset + prime > INT32_MAX:
            raise ValueError(f"DeepSeek-V4.1 engram head {c}: invalid bucket range offset={offset}, prime={prime}")
        max_row = max(max_row, offset + prime)

    if table_shape is not None:
        if len(table_shape) != 2:
            raise ValueError(f"per_layer_token_embd.weight must be 2D [head_dim, rows], got {table_shape}")
        tbl_dim, tbl_rows = int(table_shape[0]), int(table_shape[1])
        if tbl_dim != h_dim:
            raise ValueError(f"per_layer_token_embd.weight dim {tbl_dim} != engram_head_dim {h_dim}")
        if tbl_rows < max_row:
            raise ValueError(
                f"per_layer_token_embd.weight has {tbl_rows} rows, fewer than required {max_row}"
            )

    layer_row_ranges: dict[int, tuple[int, int]] = {}
    primes_nested: list[list[list[int]]] = []
    multipliers_nested: list[list[int]] = []
    num_embeddings: list[int] = []
    for e_idx, lid in enumerate(engram_layers):
        c0 = e_idx * n_cols
        c1 = c0 + n_cols
        offs_e = [int(x) for x in head_offsets[c0:c1]]
        sizes_e = [int(x) for x in head_vocab_sizes[c0:c1]]
        start = min(offs_e)
        end = max(o + s for o, s in zip(offs_e, sizes_e))
        layer_row_ranges[int(lid)] = (start, end)
        num_embeddings.append(sum(sizes_e))
        primes_nested.append(
            [sizes_e[o * n_heads : (o + 1) * n_heads] for o in range(n_gram - 1)]
        )
        m0 = e_idx * n_gram
        multipliers_nested.append([int(x) for x in layer_multipliers[m0 : m0 + n_gram]])

    return {
        "enabled": True,
        "n_modules": n_e,
        "n_cols": n_cols,
        "total_rows": max_row,
        "num_embeddings": num_embeddings,
        "layer_row_ranges": layer_row_ranges,
        "primes_nested": primes_nested,
        "multipliers_nested": multipliers_nested,
    }


def deepseek41_config_dict(
    md: dict[str, Any],
    tensor_names: set[str] | None = None,
    tensor_shapes: dict[str, tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """Build a `DeepseekV41Config`-compatible dict from canonical `deepseek41` GGUF metadata."""
    if md.get("general.architecture") != ARCH:
        raise ValueError(f"Expected a {ARCH!r} GGUF checkpoint, got {md.get('general.architecture')!r}")

    n_layers = int(_req(md, "block_count"))
    hidden_size = int(_req(md, "embedding_length"))
    context_length = int(_req(md, "context_length"))
    n_heads = int(_req(md, "attention.head_count"))
    n_kv_heads = int(md.get(f"{ARCH}.attention.head_count_kv", 1))
    head_dim = int(_req(md, "attention.key_length"))
    value_dim = int(md.get(f"{ARCH}.attention.value_length", head_dim))
    if value_dim != head_dim:
        raise ValueError(f"DeepSeek-V4.1 expects key_length == value_length ({head_dim} vs {value_dim})")

    rope_dim = int(_req(md, "rope.dimension_count"))
    rope_theta = float(_req(md, "rope.freq_base"))
    rms_eps = float(_req(md, "attention.layer_norm_rms_epsilon"))
    q_lora_rank = int(_req(md, "attention.q_lora_rank"))
    o_groups = int(_req(md, "attention.output_group_count"))
    o_lora_rank = int(_req(md, "attention.output_lora_rank"))
    sliding_window = int(_req(md, "attention.sliding_window"))

    compress_ratios = [int(r) for r in _as_list(_req(md, "attention.compress_ratios"))]
    compress_rope_theta = float(md.get(f"{ARCH}.attention.compress_rope_freq_base", 160000.0))
    kv_source_layers = [int(x) for x in _as_list(md.get(f"{ARCH}.attention.kv_source_layers", []))]
    index_source_layers = [int(x) for x in _as_list(md.get(f"{ARCH}.attention.indexer.source_layers", []))]

    index_n_heads = int(_req(md, "attention.indexer.head_count"))
    index_head_dim = int(_req(md, "attention.indexer.key_length"))
    index_topk = int(_req(md, "attention.indexer.top_k"))
    if index_topk <= 0:
        raise ValueError(f"DeepSeek-V4.1 indexer top_k must be > 0, got {index_topk}")

    cand_src = int(md.get(f"{ARCH}.attention.indexer.candidate_source_layer", -1))
    cand_topk_blocks = int(md.get(f"{ARCH}.attention.indexer.candidate_top_k_blocks", 0))
    cand_block_size = int(md.get(f"{ARCH}.attention.indexer.candidate_block_size", 0))

    topo = validate_deepseek41_csa2_topology(
        num_layers=n_layers,
        compress_ratios=compress_ratios,
        kv_source_layers=kv_source_layers,
        index_source_layers=index_source_layers,
        candidate_source_layer=cand_src,
        candidate_topk_blocks=cand_topk_blocks,
        candidate_block_size=cand_block_size,
    )

    moe_inter = int(_req(md, "expert_feed_forward_length"))
    ffn_len = int(md.get(f"{ARCH}.feed_forward_length", moe_inter))
    n_experts = int(_req(md, "expert_count"))
    n_experts_used = int(_req(md, "expert_used_count"))
    n_shared = int(md.get(f"{ARCH}.expert_shared_count", 1))
    route_scale = float(md.get(f"{ARCH}.expert_weights_scale", 1.5))
    norm_topk = bool(md.get(f"{ARCH}.expert_weights_norm", True))
    gating_id = int(md.get(f"{ARCH}.expert_gating_func", 4))
    if gating_id != 4:
        raise ValueError(
            f"DeepSeek-V4.1 expects expert_gating_func == 4 (SQRTSOFTPLUS), got {gating_id}"
        )
    scoring_func = _GATING_FUNC_MAP[gating_id]

    clamp_exp_raw = md.get(f"{ARCH}.swiglu_clamp_exp", 10.0)
    clamp_exp = [float(x) for x in _as_list(clamp_exp_raw, n_layers)]
    clamp_shexp_raw = md.get(f"{ARCH}.swiglu_clamp_shexp", clamp_exp_raw)
    clamp_shexp = [float(x) for x in _as_list(clamp_shexp_raw, n_layers)]
    swiglu_limit = float(clamp_exp[0]) if clamp_exp else 10.0

    hc_mult = int(_req(md, "hyper_connection.count"))
    hc_sinkhorn_iters = int(_req(md, "hyper_connection.sinkhorn_iterations"))
    hc_eps = float(_req(md, "hyper_connection.epsilon"))
    num_hash_layers = int(md.get(f"{ARCH}.hash_layer_count", 0))
    leading_dense = int(md.get(f"{ARCH}.leading_dense_block_count", 0))

    # Engram / PLE metadata (canonical `ple.*` + `engram.*`, with optional alias fallbacks)
    engram_layers = [int(x) for x in _as_list(md.get(f"{ARCH}.ple.layers", []))]
    ngram_size = int(md.get(f"{ARCH}.ple.ngram_size", 4))
    heads_per_ngram = int(md.get(f"{ARCH}.ple.heads_per_ngram", 8))
    engram_head_dim = int(md.get(f"{ARCH}.embedding_length_per_layer_input", 256))
    raw_mult = md.get(f"{ARCH}.ple.layer_multipliers", md.get(f"{ARCH}.engram_multipliers", []))
    raw_offs = md.get(f"{ARCH}.ple.head_offsets", [])
    raw_primes = md.get(f"{ARCH}.ple.head_vocab_sizes", md.get(f"{ARCH}.engram_primes", []))
    raw_tmap = md.get(f"{ARCH}.engram.token_map", md.get(f"{ARCH}.engram_compressed_token_map", []))
    engram_pad_id = int(md.get(f"{ARCH}.engram.pad_token_id", 2))

    layer_multipliers = [int(x) for x in _as_list(raw_mult)]
    head_vocab_sizes = [int(x) for x in _as_list(raw_primes)]
    if raw_offs:
        head_offsets = [int(x) for x in _as_list(raw_offs)]
    elif head_vocab_sizes:
        acc = 0
        head_offsets = []
        for p in head_vocab_sizes:
            head_offsets.append(acc)
            acc += p
    else:
        head_offsets = []
    token_map = [int(x) for x in _as_list(raw_tmap)]
    table_shape = (tensor_shapes or {}).get("per_layer_token_embd.weight")

    engram_info = validate_deepseek41_engram_metadata(
        num_layers=n_layers,
        engram_layers=engram_layers,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        head_dim=engram_head_dim,
        layer_multipliers=layer_multipliers,
        head_offsets=head_offsets,
        head_vocab_sizes=head_vocab_sizes,
        pad_token_id=engram_pad_id,
        token_map=token_map,
        table_shape=table_shape,
    )

    rope_scaling = None
    if f"{ARCH}.rope.scaling.type" in md:
        rtype = str(md[f"{ARCH}.rope.scaling.type"]).strip().lower()
        if rtype and rtype != "none":
            rope_scaling = {
                "rope_type": rtype,
                "factor": float(md.get(f"{ARCH}.rope.scaling.factor", 1.0)),
                "original_max_position_embeddings": int(
                    md.get(f"{ARCH}.rope.scaling.original_context_length", 65536)
                ),
                "beta_fast": float(md.get(f"{ARCH}.rope.scaling.yarn_beta_fast", 32.0)),
                "beta_slow": float(md.get(f"{ARCH}.rope.scaling.yarn_beta_slow", 1.0)),
            }
            if f"{ARCH}.rope.scaling.yarn_ext_factor" in md:
                rope_scaling["extrapolation_factor"] = float(md[f"{ARCH}.rope.scaling.yarn_ext_factor"])
            if f"{ARCH}.rope.scaling.yarn_attn_factor" in md:
                rope_scaling["attention_factor"] = float(md[f"{ARCH}.rope.scaling.yarn_attn_factor"])

    tokens_list = md.get("tokenizer.ggml.tokens")
    vocab_size = int(
        md.get(f"{ARCH}.vocab_size")
        or (len(tokens_list) if tokens_list is not None else 0)
        or ((tensor_shapes or {}).get("token_embd.weight", (0, 0))[1])
    )
    if vocab_size <= 0:
        raise ValueError("Could not determine DeepSeek-V4.1 vocab_size from GGUF metadata or tensors")

    compressed_vocab_size = (max(token_map) + 1) if token_map else 0
    engram_vocab_base = (head_vocab_sizes[0] - 1) if head_vocab_sizes else 0
    has_vision = bool(
        tensor_names and any(n.startswith(("vision.", "v.", "mm.", "aligner.")) for n in tensor_names)
    )
    arch_name = "DeepseekV41ForCausalLM" if has_vision else "DeepseekV41LLMForCausalLM"

    return {
        "architectures": [arch_name],
        "model_type": "deepseek_v41",
        "vision_n_layers": int(md.get(f"{ARCH}.vision.block_count", 0)) if has_vision else 0,
        "image_token_id": int(md.get(f"{ARCH}.image_token_id", 129264)),
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": ffn_len,
        "moe_intermediate_size": moe_inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "qk_rope_head_dim": rope_dim,
        "q_lora_rank": q_lora_rank,
        "o_lora_rank": o_lora_rank,
        "o_groups": o_groups,
        "hidden_act": "silu",
        "swiglu_limit": swiglu_limit,
        "swiglu_clamp_exp": clamp_exp,
        "swiglu_clamp_shexp": clamp_shexp,
        "rms_norm_eps": rms_eps,
        "max_position_embeddings": context_length,
        "rope_theta": rope_theta,
        "rope_scaling": rope_scaling,
        "leading_dense_block_count": leading_dense,
        "n_routed_experts": n_experts,
        "n_shared_experts": n_shared,
        "num_experts_per_tok": n_experts_used,
        "scoring_func": scoring_func,
        "topk_method": "noaux_tc",
        "norm_topk_prob": norm_topk,
        "routed_scaling_factor": route_scale,
        "sliding_window": sliding_window,
        "compress_ratios": compress_ratios,
        "compress_rope_theta": compress_rope_theta,
        "kv_source_layer_ids": kv_source_layers,
        "index_source_layer_ids": index_source_layers,
        "kv_source_map": topo["kv_source_map"],
        "index_source_map": topo["index_source_map"],
        "index_n_heads": index_n_heads,
        "index_head_dim": index_head_dim,
        "index_topk": index_topk,
        "candidate_source_layer_id": cand_src,
        "candidate_topk_blocks": cand_topk_blocks,
        "candidate_block_size": cand_block_size,
        "hc_mult": hc_mult,
        "hc_sinkhorn_iters": hc_sinkhorn_iters,
        "hc_eps": hc_eps,
        "num_hash_layers": num_hash_layers,
        "engram_layer_ids": engram_layers,
        "engram_num_embeddings": engram_info.get("num_embeddings", []),
        "engram_max_ngram_size": ngram_size,
        "engram_vocab_size": engram_vocab_base,
        "engram_n_heads": heads_per_ngram,
        "engram_head_dim": engram_head_dim,
        "engram_pad_token_id": engram_pad_id,
        "engram_compressed_vocab_size": compressed_vocab_size,
        "engram_layer_multipliers": layer_multipliers,
        "engram_head_offsets": head_offsets,
        "engram_head_vocab_sizes": head_vocab_sizes,
        "num_nextn_predict_layers": int(md.get(f"{ARCH}.nextn_predict_layers", 0)),
        "dspark_block_size": int(md.get(f"{ARCH}.dspark.block_size", 5)),
        "dspark_noise_token_id": int(md.get(f"{ARCH}.dspark.noise_token_id", 128799)),
        "dspark_target_layer_ids": [int(x) for x in _as_list(md.get(f"{ARCH}.dspark.target_layers", []))],
        "dspark_markov_rank": int(md.get(f"{ARCH}.dspark.markov_rank", 256)),
        "dspark_n_routed_experts": int(md.get(f"{ARCH}.dspark.expert_count", 128)),
        "dspark_num_experts_per_tok": int(md.get(f"{ARCH}.dspark.expert_used_count", 3)),
        "tie_word_embeddings": (False if tensor_names is None else ("output.weight" not in tensor_names)),
        "bos_token_id": md.get("tokenizer.ggml.bos_token_id"),
        "eos_token_id": md.get("tokenizer.ggml.eos_token_id"),
        "pad_token_id": md.get("tokenizer.ggml.padding_token_id"),
        "cpu_pinned_token_embd": True,
        "torch_dtype": "bfloat16",
    }


def deepseek41_tokenizer_dicts(md: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build `tokenizer.json` and `tokenizer_config.json` from DeepSeek-V4.1 GGUF metadata."""
    pre = md.get("tokenizer.ggml.pre")
    if pre not in _ACCEPTED_PRETOKENIZERS:
        raise ValueError(f"Unsupported DeepSeek-V4.1 GGUF pre-tokenizer: {pre!r}")
    tokens = list(md["tokenizer.ggml.tokens"])
    raw_types = md.get("tokenizer.ggml.token_type")
    types = list(raw_types) if raw_types is not None else [1] * len(tokens)
    merges = list(md.get("tokenizer.ggml.merges", []))
    if len(tokens) != len(types):
        raise ValueError(f"GGUF tokenizer tokens ({len(tokens)}) != token_type ({len(types)})")
    added = [
        {
            "id": i,
            "content": t,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": int(ty) == 3,
        }
        for i, (t, ty) in enumerate(zip(tokens, types))
        if int(ty) in (3, 4)
    ]
    # Preserve low-ID special/control tokens (e.g. DeepSeek IDs 0, 1, 2: BOS/EOS/PAD)
    # inside BPE `model.vocab` as well as `added_tokens`, matching upstream `tokenizer.json`
    # so `build_compressed_token_map` produces the exact expected compressed vocab size (99,092).
    last_base_id = max(
        (i for i, ty in enumerate(types) if int(ty) not in (3, 4)),
        default=-1,
    )
    vocab = {
        t: i
        for i, (t, ty) in enumerate(zip(tokens, types))
        if int(ty) not in (3, 4) or i <= last_base_id
    }
    tok = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": {"type": "Sequence", "normalizers": []},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                *(
                    {"type": "Split", "pattern": {"Regex": rx}, "behavior": "Isolated", "invert": False}
                    for rx in DEEPSEEK41_PRETOKENIZERS
                ),
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ],
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": False,
            "use_regex": True,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [m.split(" ", 1) if isinstance(m, str) else list(m) for m in merges],
        },
    }
    bos, eos, pad = (md.get(f"tokenizer.ggml.{k}_token_id") for k in ("bos", "eos", "padding"))
    ctx_len = int(md.get(f"{ARCH}.context_length", 1048576))
    cfg: dict[str, Any] = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": ctx_len,
        "add_bos_token": bool(md.get("tokenizer.ggml.add_bos_token", False)),
        "add_eos_token": bool(md.get("tokenizer.ggml.add_eos_token", False)),
        "clean_up_tokenization_spaces": False,
        "bos_token": tokens[int(bos)] if bos is not None and 0 <= int(bos) < len(tokens) else None,
        "eos_token": tokens[int(eos)] if eos is not None and 0 <= int(eos) < len(tokens) else None,
        "pad_token": tokens[int(pad)] if pad is not None and 0 <= int(pad) < len(tokens) else None,
    }
    if md.get("tokenizer.chat_template"):
        cfg["chat_template"] = md["tokenizer.chat_template"]
    return tok, cfg


def prepare_deepseek41_metadata(model: str | Path, cache_dir: str | Path | None = None) -> Path | None:
    """Write config.json, tokenizer files, and Engram token map for a `deepseek41` GGUF.

    Returns the cache directory path, or None if `model` is not a `deepseek41` GGUF.
    """
    shards = resolve_deepseek41_shards(model)
    md, first_tensors, _ = read_gguf_header_full(shards[0])
    if md.get("general.architecture") != ARCH:
        return None
    names = {t["name"] for t in first_tensors}
    shapes = {t["name"]: t["shape"] for t in first_tensors}
    for shard in shards[1:]:
        _, entries, _ = read_gguf_header_full(shard)
        for entry in entries:
            names.add(entry["name"])
            shapes[entry["name"]] = entry["shape"]

    key = hashlib.sha256(
        json.dumps(
            [
                [str(p.resolve()) for p in shards],
                [os.path.getsize(p) for p in shards],
                DEEPSEEK41_METADATA_VERSION,
            ]
        ).encode()
    ).hexdigest()[:20]
    root = (
        Path(cache_dir or os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "kaillm"
        / "deepseek41-metadata"
        / key
    )
    with FileLock(str(root) + ".lock"):
        if (root / "config.json").is_file():
            return root
        root.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".deepseek41-", dir=root.parent))
        cfg = deepseek41_config_dict(md, names, shapes)
        (tmp / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        if "tokenizer.ggml.tokens" in md:
            tok, tok_cfg = deepseek41_tokenizer_dicts(md)
            (tmp / "tokenizer.json").write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")
            (tmp / "tokenizer_config.json").write_text(
                json.dumps(tok_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        token_map = np.asarray(
            md.get(f"{ARCH}.engram.token_map", md.get(f"{ARCH}.engram_compressed_token_map", [])),
            dtype=np.int32,
        )
        if token_map.size:
            np.save(tmp / "engram_token_map.npy", token_map)
        tmp.replace(root)
    return root
