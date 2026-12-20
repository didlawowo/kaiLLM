# SPDX-License-Identifier: Apache-2.0
"""Offline CPU unit tests for DeepSeek-V4.1 (`deepseek41`) kaiLLM adapter & runtime support.

Covers:
  1. Canonical `deepseek41` metadata & 1,042-tensor Unsloth 1214 manifest validation
     (both 1017 `[0, 0, 2, ..., 1, ...]` and 1214 `[0, 0, 4, ..., 1, ...]` compress_ratios).
  2. CSA2 + DSpark (`dflash` single-pass mHC) validation & `serve.py --dspark` dry-run.
  3. Synthetic multi-shard Dondon GGUF (3D stacked experts, Q8_0 shared experts, Q6_K lm_head,
     untouched CPU-pinned BF16 `token_embd.weight`, `exp_probs_b` + `exp_probs_b_vl`,
     `engram_gate.weight`) + separate host-RAM `IQ4_NL` concatenated Engram shard, including
     exact VRAM placement & byte accounting.
  4. Synthetic multi-shard Chimachima `itq-moe` GGUF (1D shared `su`/`sv` `SplitGateUp` AND
     2D per-expert `su`/`sv`, per-shard `yaqa.manifest` + shared `itq.table.{v4t12,v2t10}`,
     `post_output_scale`, optional BF16 `ffn_comp_{a,b}.weight`) with numerical forward parity
     against dense `yaqa_gguf.reconstruct_itq_moe` + `inkling.comp.reference_delta`.
  5. Host Engram concatenated slicing, rolling XOR hash parity with `upstream/inference/engram.py`
     (including prefill+decode carry-over), `IQ4_NL` gather parity, and gate math parity with
     `deepseek41.cpp`.
  6. OpenAI server / chat template handling: numeric `reasoning_effort=50` & `75` verbatim
     without string rewriting (verified against real `chat_template.jinja` & `protocol.py`),
     and `max_tokens=262144` with `max_model_len >= 327680` (zero silent clipping).
  7. Live cross-fixture producer-consumer parity against `ds41_export.py --self-test`
     (when present in the surrounding `ds41_forge` workspace).
"""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SOURCE = REPO_ROOT / "runtime-source"
GGUF_READER = RUNTIME_SOURCE / "gguf-reader"
for _p in (str(REPO_ROOT), str(RUNTIME_SOURCE), str(GGUF_READER)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gguf
import numpy as np
import torch
import torch.nn.functional as F

from kaillm import cli as kaillm_cli
from vllm_gguf_plugin import deepseek41_metadata as ds41_meta
from vllm_gguf_plugin import serve as plugin_serve
from vllm_gguf_plugin import serving_defaults, yaqa_gguf
from vllm_gguf_plugin.deepseek41 import (
    CPUPinnedBF16Embedding,
    Deepseek41EngramHashLayout,
    Deepseek41GGUFExperts,
    Deepseek41GGUFHostEngramEmbedding,
    Deepseek41HostEngramTable,
    Deepseek41ITQExperts,
    Deepseek41MoERouter,
    Deepseek41RoutedExperts,
    GGUF3DExpertStage,
    SplitGGUFGateUp,
    clamped_swiglu,
    compute_engram_gate_output,
    install_deepseek41_cpu_embedding,
    install_deepseek41_host_engram,
    load_deepseek41_gguf_experts,
    load_deepseek41_gguf_stages_from_gguf,
    load_deepseek41_itq_and_comp,
    load_deepseek41_itq_stages_from_gguf,
    normalize_deepseek41_reasoning_effort,
    parse_deepseek41_dspark_gguf,
    render_deepseek41_chat_prompt,
    validate_deepseek41_dspark_config,
    validate_deepseek41_generation_limits,
)
from vllm_gguf_plugin.inkling.comp import (
    KEY_PASS_RANK,
    KEY_RANK,
    KEY_VERSION,
    VERSION as COMP_VERSION,
    reference_delta,
)
from vllm_gguf_plugin.weights_adapter.deepseek41 import (
    Deepseek41GGUFAdapter,
    deepseek41_name_map,
    plan_deepseek41_placement,
)

FORGE_DIR = Path(os.environ.get("DS41_FORGE_DIR", str(REPO_ROOT.parent)))
UPSTREAM_TEMPLATE_PATH = FORGE_DIR / "upstream" / "chat_template.jinja"
DS41_EXPORT_PATH = FORGE_DIR / "ds41_export.py"
LLAMA_GGUF_PY_DIR = FORGE_DIR / "llama-cpp-ds41" / "gguf-py"
PROTOCOL_PATH = (
    RUNTIME_SOURCE
    / "vllm-overrides"
    / "vllm"
    / "entrypoints"
    / "openai"
    / "chat_completion"
    / "protocol.py"
)

_FALLBACK_DS41_TEMPLATE = """{%- if thinking_mode is not defined -%}
    {%- if thinking is defined and thinking is not none -%}
        {%- set thinking_mode = "thinking" if thinking else "chat" -%}
    {%- elif enable_thinking is defined and enable_thinking is not none -%}
        {%- set thinking_mode = "thinking" if enable_thinking else "chat" -%}
    {%- else -%}
        {%- set thinking_mode = "chat" if (reasoning_effort is defined and reasoning_effort == "none") else "thinking" -%}
    {%- endif -%}
{%- endif -%}
{%- if reasoning_effort is not defined or reasoning_effort is none -%}{%- set reasoning_effort = "high" -%}{%- endif -%}
{%- set effort_map = {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100} -%}
{%- if reasoning_effort is string and reasoning_effort in effort_map -%}
    {%- set budget = effort_map[reasoning_effort] -%}
{%- elif reasoning_effort is integer and 1 <= reasoning_effort <= 100 -%}
    {%- set budget = reasoning_effort -%}
{%- else -%}
    {{- raise_exception("Invalid reasoning effort: " ~ reasoning_effort) -}}
{%- endif -%}
<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: {{ budget }} (range 1-100, the higher the value, the more thorough the reasoning)

{%- for m in messages -%}{% if m.role == "user" %}<｜User｜>{{ m.content }}{% endif %}{%- endfor -%}
{%- if add_generation_prompt -%}<｜Assistant｜>{% if thinking_mode == "thinking" %}<think>{% else %}</think>{% endif %}{%- endif -%}"""


def _bf16_tensor_u16(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy())


def _add_bf16(w: gguf.GGUFWriter, name: str, t: torch.Tensor) -> None:
    w.add_tensor(name, _bf16_tensor_u16(t), raw_dtype=gguf.GGMLQuantizationType.BF16)


def _add_f32(w: gguf.GGUFWriter, name: str, t: torch.Tensor) -> None:
    w.add_tensor(name, np.ascontiguousarray(t.to(torch.float32).cpu().numpy()), raw_dtype=gguf.GGMLQuantizationType.F32)


def _pack_synthetic_q6_k(rows: int, cols: int, *, seed: int = 456) -> np.ndarray:
    """Synthesize valid GGML `Q6_K` packed bytes `[rows, (cols // 256) * 210]` in pure numpy."""
    if cols % 256 != 0:
        raise ValueError(f"Q6_K requires cols % 256 == 0, got {cols}")
    n_blocks = cols // 256
    rng = np.random.default_rng(seed)
    ql = rng.integers(0, 256, size=(rows, n_blocks, 128), dtype=np.uint8)
    qh = rng.integers(0, 256, size=(rows, n_blocks, 64), dtype=np.uint8)
    sc = rng.integers(-16, 16, size=(rows, n_blocks, 16), dtype=np.int8).view(np.uint8)
    d = rng.uniform(0.01, 0.05, size=(rows, n_blocks, 1)).astype(np.float16).view(np.uint8)
    blocks = np.concatenate([ql, qh, sc, d], axis=-1)  # [rows, n_blocks, 210]
    return np.ascontiguousarray(blocks.reshape(rows, n_blocks * 210), dtype=np.uint8)


def _add_quant(w: gguf.GGUFWriter, name: str, t: torch.Tensor, qtype: gguf.GGMLQuantizationType) -> None:
    if qtype == gguf.GGMLQuantizationType.Q6_K and t.ndim == 2:
        q = _pack_synthetic_q6_k(int(t.shape[0]), int(t.shape[1]))
        w.add_tensor(name, q, raw_dtype=qtype)
        return
    arr = np.ascontiguousarray(t.to(torch.float32).cpu().numpy())
    q = gguf.quants.quantize(arr, qtype)
    w.add_tensor(name, q, raw_dtype=qtype)


def _pack_synthetic_iq4_nl(total_rows: int, head_dim: int, *, seed: int = 123) -> np.ndarray:
    """Synthesize valid GGML `IQ4_NL` packed bytes `[total_rows, (head_dim // 32) * 18]` in pure numpy."""
    if head_dim % 32 != 0:
        raise ValueError(f"IQ4_NL requires head_dim % 32 == 0, got {head_dim}")
    n_blocks = head_dim // 32
    rng = np.random.default_rng(seed)
    scales = rng.uniform(0.01, 0.08, size=(total_rows, n_blocks, 1)).astype(np.float16)
    scale_bytes = scales.view(np.uint8)  # [rows, n_blocks, 2]
    nibbles = rng.integers(0, 256, size=(total_rows, n_blocks, 16), dtype=np.uint8)
    blocks = np.concatenate([scale_bytes, nibbles], axis=-1)  # [rows, n_blocks, 18]
    return np.ascontiguousarray(blocks.reshape(total_rows, n_blocks * 18), dtype=np.uint8)


def _build_1042_unsloth_1214_names(
    *,
    num_layers: int = 40,
    compress_ratios: list[int],
    kv_sources: list[int],
    index_sources: list[int],
    engram_layers: list[int],
    include_dondon_experts: bool = True,
) -> set[str]:
    names: set[str] = {
        "token_embd.weight",
        "output_norm.weight",
        "output.weight",
    }
    kv_set = set(kv_sources)
    idx_set = set(index_sources)
    eng_set = set(engram_layers)
    for il in range(num_layers):
        p = f"blk.{il}."
        for suf in (
            "attn_norm.weight",
            "attn_sinks.weight",
            "attn_q_a.weight",
            "attn_q_a_norm.weight",
            "attn_q_b.weight",
            "attn_kv.weight",
            "attn_kv_a_norm.weight",
            "attn_output_a.weight",
            "attn_output_b.weight",
            "hc_attn_fn.weight",
            "hc_attn_base.weight",
            "hc_attn_scale.weight",
            "hc_ffn_fn.weight",
            "hc_ffn_base.weight",
            "hc_ffn_scale.weight",
            "ffn_norm.weight",
            "ffn_gate_inp.weight",
            "exp_probs_b.bias",
            "exp_probs_b_vl.bias",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ):
            names.add(p + suf)
        if include_dondon_experts:
            for suf in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):
                names.add(p + suf)
        if il in kv_set:
            for suf in (
                "attn_compressor_kv.weight",
                "attn_compressor_norm.weight",
                "indexer.attn_k.weight",
                "indexer.k_norm.weight",
            ):
                names.add(p + suf)
            if compress_ratios[il] > 1:
                names.add(p + "attn_compressor_gate.weight")
        if il in idx_set:
            names.add(p + "indexer.attn_q_b.weight")
            names.add(p + "indexer.proj.weight")
        if il in eng_set:
            names.add(p + "engram_kv.weight")
            names.add(p + "engram_gate.weight")
    return names


def _write_ds41_common_kv(
    w: gguf.GGUFWriter,
    *,
    num_layers: int,
    hidden_size: int,
    moe_inter: int,
    vocab_size: int,
    n_experts: int,
    top_k: int,
    compress_ratios: list[int],
    kv_sources: list[int],
    index_sources: list[int],
    engram_layers: list[int],
    engram_head_dim: int,
    engram_primes_flat: list[int],
    engram_offsets_flat: list[int],
    engram_multipliers_flat: list[int],
    engram_token_map: list[int],
    context_length: int = 1048576,
    candidate_source_layer: int = -1,
    candidate_topk_blocks: int = 0,
    candidate_block_size: int = 0,
    comp_rank: int = 0,
    chat_template: str | None = None,
) -> None:
    arch = "deepseek41"
    w.add_name("DeepSeek-V4.1-Synthetic-Test")
    w.add_uint32(f"{arch}.block_count", num_layers)
    w.add_uint32(f"{arch}.context_length", context_length)
    w.add_uint32(f"{arch}.embedding_length", hidden_size)
    w.add_uint32(f"{arch}.feed_forward_length", moe_inter)
    w.add_uint32(f"{arch}.vocab_size", vocab_size)
    w.add_uint32(f"{arch}.leading_dense_block_count", 0)

    w.add_uint32(f"{arch}.attention.head_count", 4)
    w.add_uint32(f"{arch}.attention.head_count_kv", 1)
    w.add_uint32(f"{arch}.attention.key_length", 32)
    w.add_uint32(f"{arch}.attention.value_length", 32)
    w.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_uint32(f"{arch}.attention.q_lora_rank", 32)
    w.add_uint32(f"{arch}.attention.output_group_count", 2)
    w.add_uint32(f"{arch}.attention.output_lora_rank", 32)
    w.add_uint32(f"{arch}.attention.sliding_window", 512)
    w.add_array(f"{arch}.attention.compress_ratios", compress_ratios)
    w.add_float32(f"{arch}.attention.compress_rope_freq_base", 160000.0)
    w.add_array(f"{arch}.attention.kv_source_layers", kv_sources)

    w.add_uint32(f"{arch}.attention.indexer.head_count", 4)
    w.add_uint32(f"{arch}.attention.indexer.key_length", 16)
    w.add_uint32(f"{arch}.attention.indexer.top_k", 128)
    w.add_array(f"{arch}.attention.indexer.source_layers", index_sources)
    if candidate_source_layer >= 0:
        w.add_uint32(f"{arch}.attention.indexer.candidate_source_layer", candidate_source_layer)
        w.add_uint32(f"{arch}.attention.indexer.candidate_top_k_blocks", candidate_topk_blocks)
        w.add_uint32(f"{arch}.attention.indexer.candidate_block_size", candidate_block_size)

    w.add_uint32(f"{arch}.rope.dimension_count", 16)
    w.add_float32(f"{arch}.rope.freq_base", 1000000.0)
    w.add_string(f"{arch}.rope.scaling.type", "yarn")
    w.add_float32(f"{arch}.rope.scaling.factor", 16.0)
    w.add_uint32(f"{arch}.rope.scaling.original_context_length", 65536)
    w.add_float32(f"{arch}.rope.scaling.yarn_beta_fast", 32.0)
    w.add_float32(f"{arch}.rope.scaling.yarn_beta_slow", 1.0)

    w.add_uint32(f"{arch}.expert_count", n_experts)
    w.add_uint32(f"{arch}.expert_used_count", top_k)
    w.add_uint32(f"{arch}.expert_feed_forward_length", moe_inter)
    w.add_uint32(f"{arch}.expert_shared_count", 1)
    w.add_float32(f"{arch}.expert_weights_scale", 1.5)
    w.add_bool(f"{arch}.expert_weights_norm", True)
    w.add_uint32(f"{arch}.expert_gating_func", 4)  # SQRTSOFTPLUS
    w.add_array(f"{arch}.swiglu_clamp_exp", [10.0] * num_layers)
    w.add_array(f"{arch}.swiglu_clamp_shexp", [10.0] * num_layers)

    w.add_uint32(f"{arch}.hyper_connection.count", 4)
    w.add_uint32(f"{arch}.hyper_connection.sinkhorn_iterations", 20)
    w.add_float32(f"{arch}.hyper_connection.epsilon", 1e-6)
    w.add_uint32(f"{arch}.hash_layer_count", 0)

    # Tokenizer (including joyai-llm pre-tokenizer emitted by llama-cpp-ds41 / ds41_export.py!)
    tokens = [f"<tok_{i}>" for i in range(vocab_size)]
    tokens[0], tokens[1], tokens[2] = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<pad>"
    tok_types = [3, 3, 3] + [1] * (vocab_size - 3)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "joyai-llm")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.token_type", tok_types)
    w.add_array("tokenizer.ggml.merges", [])
    w.add_uint32("tokenizer.ggml.bos_token_id", 0)
    w.add_uint32("tokenizer.ggml.eos_token_id", 1)
    w.add_uint32("tokenizer.ggml.padding_token_id", 2)
    if chat_template is not None:
        w.add_string("tokenizer.chat_template", chat_template)

    if engram_layers:
        w.add_array(f"{arch}.ple.layers", engram_layers)
        w.add_uint32(f"{arch}.ple.ngram_size", 4)
        w.add_uint32(f"{arch}.ple.heads_per_ngram", 2)
        w.add_uint32(f"{arch}.embedding_length_per_layer_input", engram_head_dim)
        w.add_array(f"{arch}.ple.layer_multipliers", engram_multipliers_flat)
        w.add_array(f"{arch}.ple.head_offsets", engram_offsets_flat)
        w.add_array(f"{arch}.ple.head_vocab_sizes", engram_primes_flat)
        w.add_uint32(f"{arch}.engram.pad_token_id", 2)
        w.add_array(f"{arch}.engram.token_map", engram_token_map)

    if comp_rank > 0:
        w.add_uint32(KEY_VERSION, COMP_VERSION)
        w.add_uint32(KEY_RANK, comp_rank)
        w.add_uint32(KEY_PASS_RANK, 0)


def _add_layer_non_expert_tensors(
    w: gguf.GGUFWriter,
    il: int,
    *,
    hidden_size: int,
    moe_inter: int,
    n_experts: int,
    compress_ratio: int,
    is_kv_src: bool,
    is_idx_src: bool,
    is_engram: bool,
    engram_head_dim: int,
    engram_n_cols: int,
    rng: torch.Generator,
) -> None:
    p = f"blk.{il}."
    D = hidden_size
    I = moe_inter
    H = 4
    hd = 32
    q_rank = 32
    o_groups = 2
    o_rank = 32
    idx_h = 4
    idx_hd = 16
    hc = 4

    _add_f32(w, p + "attn_norm.weight", torch.ones(D))
    _add_f32(w, p + "attn_sinks.weight", torch.zeros(H))
    _add_quant(w, p + "attn_q_a.weight", torch.randn((q_rank, D), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
    _add_f32(w, p + "attn_q_a_norm.weight", torch.ones(q_rank))
    _add_quant(w, p + "attn_q_b.weight", torch.randn((H * hd, q_rank), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
    _add_quant(w, p + "attn_kv.weight", torch.randn((hd, D), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
    _add_f32(w, p + "attn_kv_a_norm.weight", torch.ones(hd))
    _add_quant(w, p + "attn_output_a.weight", torch.randn((o_groups * o_rank, H * hd), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
    _add_quant(w, p + "attn_output_b.weight", torch.randn((D, o_groups * o_rank), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)

    for hc_name in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
        shape = (hc + 2, hc) if hc_name.endswith("base") else ((hc, D) if hc_name.endswith("fn") else (3,))
        _add_f32(w, p + hc_name + ".weight", torch.ones(shape))

    _add_f32(w, p + "ffn_norm.weight", torch.ones(D))
    _add_f32(w, p + "ffn_gate_inp.weight", torch.randn((n_experts, D), generator=rng) * 0.05)
    _add_f32(w, p + "exp_probs_b.bias", torch.linspace(-0.1, 0.1, n_experts))
    _add_f32(w, p + "exp_probs_b_vl.bias", torch.linspace(0.1, -0.1, n_experts))

    # Shared experts locked to Q8_0
    _add_quant(w, p + "ffn_gate_shexp.weight", torch.randn((I, D), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
    _add_quant(w, p + "ffn_up_shexp.weight", torch.randn((I, D), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
    _add_quant(w, p + "ffn_down_shexp.weight", torch.randn((D, I), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)

    if is_kv_src:
        _add_bf16(w, p + "attn_compressor_kv.weight", torch.randn((hd, hd), generator=rng) * 0.02)
        _add_f32(w, p + "attn_compressor_norm.weight", torch.ones(hd))
        if compress_ratio > 1:
            _add_bf16(w, p + "attn_compressor_gate.weight", torch.randn((compress_ratio, hd), generator=rng) * 0.02)
        _add_bf16(w, p + "indexer.attn_k.weight", torch.randn((idx_hd, hd), generator=rng) * 0.02)
        _add_f32(w, p + "indexer.k_norm.weight", torch.ones(idx_hd))

    if is_idx_src:
        _add_bf16(w, p + "indexer.attn_q_b.weight", torch.randn((idx_h * idx_hd, q_rank), generator=rng) * 0.02)
        _add_bf16(w, p + "indexer.proj.weight", torch.randn((idx_h, D), generator=rng) * 0.02)

    if is_engram:
        _add_quant(
            w,
            p + "engram_kv.weight",
            torch.randn(((hc + 1) * D, engram_n_cols * engram_head_dim), generator=rng) * 0.02,
            gguf.GGMLQuantizationType.Q8_0,
        )
        _add_f32(w, p + "engram_gate.weight", torch.full((hc, D), 0.5))


def _write_synthetic_engram_shard(
    path: Path,
    *,
    total_rows: int,
    head_dim: int,
    seed: int = 123,
) -> np.ndarray:
    """Write standalone host-only concatenated `per_layer_token_embd.weight` (`IQ4_NL`) and return exact dequantized f32."""
    qtype = gguf.GGMLQuantizationType.IQ4_NL
    q = _pack_synthetic_iq4_nl(total_rows, head_dim, seed=seed)
    deq = gguf.quants.dequantize(q, qtype).astype(np.float32).reshape(total_rows, head_dim)
    w = gguf.GGUFWriter(str(path), arch="deepseek41")
    w.add_name("DeepSeek-V4.1-Synthetic-Engram")
    w.add_tensor("per_layer_token_embd.weight", q, raw_dtype=qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return deq


def _write_synthetic_dondon_multishard(
    root: Path,
    *,
    num_layers: int = 4,
    hidden_size: int = 256,
    moe_inter: int = 64,
    vocab_size: int = 64,
    n_experts: int = 4,
    top_k: int = 2,
    embed_qtype: gguf.GGMLQuantizationType = gguf.GGMLQuantizationType.BF16,
) -> dict[str, object]:
    """Create a 2-shard synthetic Dondon `deepseek41` GGUF + separate `IQ4_NL` Engram shard."""
    compress_ratios = [0, 0, 4, 1][:num_layers]
    kv_sources = [2, 3]
    index_sources = [2, 3]
    engram_layers = [1, 3]
    engram_head_dim = 32
    primes = [11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
    offsets = [sum(primes[:i]) for i in range(len(primes))]
    total_engram_rows = sum(primes)
    mults = [101, 203, 305, 407, 509, 611, 713, 815]
    token_map = [i % 48 for i in range(vocab_size)]

    tmpl_text = (
        UPSTREAM_TEMPLATE_PATH.read_text(encoding="utf-8")
        if UPSTREAM_TEMPLATE_PATH.is_file()
        else _FALLBACK_DS41_TEMPLATE
    )

    rng = torch.Generator().manual_seed(7)
    embed_w = torch.randn((vocab_size, hidden_size), generator=rng).to(torch.bfloat16)

    shard1 = root / "ds41-dondon-00001-of-00002.gguf"
    shard2 = root / "ds41-dondon-00002-of-00002.gguf"
    engram_shard = root / "ds41-engram-iq4nl.gguf"
    engram_deq = _write_synthetic_engram_shard(
        engram_shard, total_rows=total_engram_rows, head_dim=engram_head_dim
    )

    exps_ref: dict[int, dict[str, torch.Tensor]] = {}
    for si, (sp, layer_ids) in enumerate(((shard1, [0, 1]), (shard2, [2, 3]))):
        w = gguf.GGUFWriter(str(sp), arch="deepseek41")
        if si == 0:
            _write_ds41_common_kv(
                w,
                num_layers=num_layers,
                hidden_size=hidden_size,
                moe_inter=moe_inter,
                vocab_size=vocab_size,
                n_experts=n_experts,
                top_k=top_k,
                compress_ratios=compress_ratios,
                kv_sources=kv_sources,
                index_sources=index_sources,
                engram_layers=engram_layers,
                engram_head_dim=engram_head_dim,
                engram_primes_flat=primes,
                engram_offsets_flat=offsets,
                engram_multipliers_flat=mults,
                engram_token_map=token_map,
                chat_template=tmpl_text,
            )
            if embed_qtype == gguf.GGMLQuantizationType.BF16:
                _add_bf16(w, "token_embd.weight", embed_w)
            else:
                _add_quant(w, "token_embd.weight", embed_w.float(), embed_qtype)
        else:
            w.add_name("DeepSeek-V4.1-Synthetic-Test")

        for il in layer_ids:
            _add_layer_non_expert_tensors(
                w,
                il,
                hidden_size=hidden_size,
                moe_inter=moe_inter,
                n_experts=n_experts,
                compress_ratio=compress_ratios[il],
                is_kv_src=il in kv_sources,
                is_idx_src=il in index_sources,
                is_engram=il in engram_layers,
                engram_head_dim=engram_head_dim,
                engram_n_cols=6,
                rng=rng,
            )
            g_w = torch.randn((n_experts, moe_inter, hidden_size), generator=rng) * 0.05
            u_w = torch.randn((n_experts, moe_inter, hidden_size), generator=rng) * 0.05
            d_w = torch.randn((n_experts, hidden_size, moe_inter), generator=rng) * 0.05
            _add_quant(w, f"blk.{il}.ffn_gate_exps.weight", g_w, gguf.GGMLQuantizationType.Q8_0)
            _add_quant(w, f"blk.{il}.ffn_up_exps.weight", u_w, gguf.GGMLQuantizationType.Q8_0)
            _add_quant(w, f"blk.{il}.ffn_down_exps.weight", d_w, gguf.GGMLQuantizationType.Q8_0)
            exps_ref[il] = {"gate": g_w, "up": u_w, "down": d_w}

        if si == 1:
            _add_f32(w, "output_norm.weight", torch.ones(hidden_size))
            _add_quant(
                w,
                "output.weight",
                torch.randn((vocab_size, hidden_size), generator=rng) * 0.02,
                gguf.GGMLQuantizationType.Q6_K,
            )

        w.add_uint16("split.no", si)
        w.add_uint16("split.count", 2)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file(progress=False)
        w.close()

    return {
        "shard1": shard1,
        "shard2": shard2,
        "engram_shard": engram_shard,
        "embed_w": embed_w,
        "engram_deq": engram_deq,
        "hidden_size": hidden_size,
        "moe_inter": moe_inter,
        "vocab_size": vocab_size,
        "primes": primes,
        "offsets": offsets,
        "mults": mults,
        "token_map": token_map,
        "exps_ref": exps_ref,
        "compress_ratios": compress_ratios,
    }


def _write_synthetic_chimachima_multishard(
    root: Path,
    *,
    per_expert_signs: bool = False,
    with_comp: bool = True,
    with_post_output_scale: bool = True,
) -> dict[str, object]:
    """Create a 2-shard Chimachima `deepseek41` GGUF with `yaqa.manifest` `itq-moe` + optional BF16 comp."""
    num_layers = 4
    hidden_size = 256
    moe_inter = 64
    vocab_size = 64
    n_experts = 4
    top_k = 2
    comp_rank = 16 if with_comp else 0
    compress_ratios = [0, 0, 4, 1]
    kv_sources = [2, 3]
    index_sources = [2, 3]
    engram_layers = [1, 3]
    engram_head_dim = 32
    primes = [11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
    offsets = [sum(primes[:i]) for i in range(len(primes))]
    mults = [101, 203, 305, 407, 509, 611, 713, 815]
    token_map = [i % 48 for i in range(vocab_size)]

    rng = torch.Generator().manual_seed(42)
    embed_w = torch.randn((vocab_size, hidden_size), generator=rng).to(torch.bfloat16)

    lut_rng = np.random.default_rng(2026)
    table_v4 = lut_rng.integers(-120, 121, size=(4096, 4), dtype=np.int8)
    table_v2 = lut_rng.integers(-120, 121, size=(1024, 2), dtype=np.int8)

    Vs = [4, 4, 2, 4]
    bps_list = [6, 8, 5, 4]

    shard1 = root / "ds41-chima-00001-of-00002.gguf"
    shard2 = root / "ds41-chima-00002-of-00002.gguf"
    comp_ref: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    for si, (sp, layer_ids) in enumerate(((shard1, [0, 1]), (shard2, [2, 3]))):
        w = gguf.GGUFWriter(str(sp), arch="deepseek41")
        if si == 0:
            _write_ds41_common_kv(
                w,
                num_layers=num_layers,
                hidden_size=hidden_size,
                moe_inter=moe_inter,
                vocab_size=vocab_size,
                n_experts=n_experts,
                top_k=top_k,
                compress_ratios=compress_ratios,
                kv_sources=kv_sources,
                index_sources=index_sources,
                engram_layers=engram_layers,
                engram_head_dim=engram_head_dim,
                engram_primes_flat=primes,
                engram_offsets_flat=offsets,
                engram_multipliers_flat=mults,
                engram_token_map=token_map,
                comp_rank=comp_rank,
            )
            _add_bf16(w, "token_embd.weight", embed_w)
        else:
            w.add_name("DeepSeek-V4.1-Synthetic-Chima")

        manifest = {"version": 1, "tensors": {}}

        for il in layer_ids:
            _add_layer_non_expert_tensors(
                w,
                il,
                hidden_size=hidden_size,
                moe_inter=moe_inter,
                n_experts=n_experts,
                compress_ratio=compress_ratios[il],
                is_kv_src=il in kv_sources,
                is_idx_src=il in index_sources,
                is_engram=il in engram_layers,
                engram_head_dim=engram_head_dim,
                engram_n_cols=6,
                rng=rng,
            )

            su_gu_1d = lut_rng.choice(np.array([-1, 1], dtype=np.int8), size=(hidden_size,))
            for part, m, n, rot_in, rot_out in (
                ("gate", moe_inter, hidden_size, "block256", "block64"),
                ("up", moe_inter, hidden_size, "block256", "block64"),
                ("down", hidden_size, moe_inter, "block64", "block256"),
            ):
                logical = f"blk.{il}.ffn_{part}_exps.weight"
                stem = f"blk.{il}.ffn_{part}_exps.itq"
                total_bytes = sum(yaqa_gguf.itq_moe_stream_bytes(m, n, V, bps) for V, bps in zip(Vs, bps_list))
                stream_i8 = lut_rng.integers(-128, 128, size=(total_bytes,), dtype=np.int8)
                if per_expert_signs:
                    su = lut_rng.choice(np.array([-1, 1], dtype=np.int8), size=(n_experts, n))
                    sv = lut_rng.choice(np.array([-1, 1], dtype=np.int8), size=(n_experts, m))
                else:
                    su = su_gu_1d if part in ("gate", "up") else lut_rng.choice(np.array([-1, 1], dtype=np.int8), size=(n,))
                    sv = lut_rng.choice(np.array([-1, 1], dtype=np.int8), size=(m,))
                wscale = lut_rng.uniform(0.0005, 0.002, size=(n_experts,)).astype(np.float32)

                comps = {
                    "stream": f"{stem}.stream",
                    "su": f"{stem}.su",
                    "sv": f"{stem}.sv",
                    "wscale": f"{stem}.wscale",
                    "table_v4": "itq.table.v4t12",
                    "table_v2": "itq.table.v2t10",
                }
                w.add_tensor(comps["stream"], stream_i8, raw_dtype=gguf.GGMLQuantizationType.I8)
                w.add_tensor(comps["su"], np.ascontiguousarray(su, dtype=np.int8), raw_dtype=gguf.GGMLQuantizationType.I8)
                w.add_tensor(comps["sv"], np.ascontiguousarray(sv, dtype=np.int8), raw_dtype=gguf.GGMLQuantizationType.I8)
                w.add_tensor(comps["wscale"], wscale, raw_dtype=gguf.GGMLQuantizationType.F32)

                if with_post_output_scale:
                    comps["post_output_scale"] = f"{stem}.post_output_scale"
                    pos = lut_rng.uniform(0.85, 1.15, size=(n_experts, m)).astype(np.float16)
                    w.add_tensor(comps["post_output_scale"], pos, raw_dtype=gguf.GGMLQuantizationType.F16)

                manifest["tensors"][logical] = {
                    "version": 1,
                    "codec": "itq-moe",
                    "shape": [n_experts, m, n],
                    "L": 16,
                    "hash": "mul",
                    "layout": "tile16-rowmajor-steps-lsb",
                    "V": list(Vs),
                    "bps": list(bps_list),
                    "rotation_in": rot_in,
                    "rotation_out": rot_out,
                    "components": comps,
                }

            if with_comp:
                ca = (torch.randn((comp_rank, hidden_size), generator=rng) * 0.05).to(torch.bfloat16)
                cb = (torch.randn((hidden_size, comp_rank), generator=rng) * 0.05).to(torch.bfloat16)
                _add_bf16(w, f"blk.{il}.ffn_comp_a.weight", ca)
                _add_bf16(w, f"blk.{il}.ffn_comp_b.weight", cb)
                comp_ref[il] = (ca, cb)

        if si == 1:
            _add_f32(w, "output_norm.weight", torch.ones(hidden_size))
            _add_quant(
                w,
                "output.weight",
                torch.randn((vocab_size, hidden_size), generator=rng) * 0.02,
                gguf.GGMLQuantizationType.Q6_K,
            )

        w.add_tensor("itq.table.v4t12", table_v4, raw_dtype=gguf.GGMLQuantizationType.I8)
        w.add_tensor("itq.table.v2t10", table_v2, raw_dtype=gguf.GGMLQuantizationType.I8)
        w.add_string("yaqa.manifest", json.dumps(manifest, separators=(",", ":")))
        w.add_uint16("split.no", si)
        w.add_uint16("split.count", 2)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file(progress=False)
        w.close()

    return {
        "shard1": shard1,
        "shard2": shard2,
        "hidden_size": hidden_size,
        "moe_inter": moe_inter,
        "num_layers": num_layers,
        "n_experts": n_experts,
        "top_k": top_k,
        "comp_ref": comp_ref,
    }


def _write_synthetic_dspark_gguf(
    path: Path,
    *,
    n_stage: int = 2,
    hidden_size: int = 256,
    moe_inter: int = 64,
    vocab_size: int = 64,
    target_layers: list[int] | None = None,
    compress_ratios: list[int] | None = None,
    single_pass: bool = True,
) -> Path:
    taps = [0, 2] if target_layers is None else target_layers
    ratios = [0] * n_stage if compress_ratios is None else compress_ratios
    w = gguf.GGUFWriter(str(path), arch="dflash")
    w.add_name("DeepSeek-V4.1-DSpark-Synthetic")
    w.add_bool("dflash.hyper_connection.single_pass", single_pass)
    w.add_uint32("dflash.block_count", n_stage)
    w.add_uint32("dflash.embedding_length", hidden_size)
    w.add_uint32("dflash.expert_feed_forward_length", moe_inter)
    w.add_uint32("dflash.attention.head_count", 4)
    w.add_uint32("dflash.attention.key_length", 32)
    w.add_uint32("dflash.rope.dimension_count", 16)
    w.add_uint32("dflash.attention.q_lora_rank", 32)
    w.add_uint32("dflash.attention.output_group_count", 2)
    w.add_uint32("dflash.attention.output_lora_rank", 32)
    w.add_uint32("dflash.attention.sliding_window", 512)
    w.add_array("dflash.attention.compress_ratios", ratios)
    w.add_uint32("dflash.expert_count", 4)
    w.add_uint32("dflash.expert_used_count", 2)
    w.add_uint32("dflash.hyper_connection.count", 4)
    w.add_uint32("dflash.hyper_connection.sinkhorn_iterations", 20)
    w.add_float32("dflash.hyper_connection.epsilon", 1e-6)
    w.add_uint32("dflash.block_size", 5)
    w.add_uint32("tokenizer.ggml.mask_token_id", vocab_size - 1)
    w.add_array("dflash.target_layers", taps)

    rng = torch.Generator().manual_seed(99)
    _add_bf16(w, "fc.weight", torch.randn((hidden_size, len(taps) * hidden_size), generator=rng) * 0.02)
    _add_f32(w, "enc.output_norm.weight", torch.ones(hidden_size))
    _add_f32(w, "output_norm.weight", torch.ones(hidden_size))
    _add_bf16(w, "markov_w1.weight", torch.randn((16, vocab_size), generator=rng) * 0.02)
    _add_bf16(w, "markov_w2.weight", torch.randn((vocab_size, 16), generator=rng) * 0.02)
    _add_f32(w, "conf_proj.weight", torch.randn((1, hidden_size), generator=rng) * 0.02)

    for sid in range(n_stage):
        p = f"blk.{sid}."
        _add_f32(w, p + "attn_norm.weight", torch.ones(hidden_size))
        _add_f32(w, p + "attn_sinks.weight", torch.zeros(4))
        _add_bf16(w, p + "attn_q_a.weight", torch.randn((32, hidden_size), generator=rng) * 0.02)
        _add_f32(w, p + "attn_q_a_norm.weight", torch.ones(32))
        _add_bf16(w, p + "attn_q_b.weight", torch.randn((128, 32), generator=rng) * 0.02)
        _add_bf16(w, p + "attn_kv.weight", torch.randn((32, hidden_size), generator=rng) * 0.02)
        _add_f32(w, p + "attn_kv_a_norm.weight", torch.ones(32))
        _add_bf16(w, p + "attn_output_a.weight", torch.randn((64, 128), generator=rng) * 0.02)
        _add_bf16(w, p + "attn_output_b.weight", torch.randn((hidden_size, 64), generator=rng) * 0.02)
        for hc_name in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
            _add_f32(w, p + hc_name + ".weight", torch.ones(4))
        _add_f32(w, p + "ffn_gate_inp.weight", torch.randn((4, hidden_size), generator=rng) * 0.02)
        _add_f32(w, p + "exp_probs_b.bias", torch.zeros(4))
        _add_f32(w, p + "ffn_norm.weight", torch.ones(hidden_size))
        _add_quant(w, p + "ffn_gate_exps.weight", torch.randn((4, moe_inter, hidden_size), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
        _add_quant(w, p + "ffn_up_exps.weight", torch.randn((4, moe_inter, hidden_size), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
        _add_quant(w, p + "ffn_down_exps.weight", torch.randn((4, hidden_size, moe_inter), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
        _add_quant(w, p + "ffn_gate_shexp.weight", torch.randn((moe_inter, hidden_size), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
        _add_quant(w, p + "ffn_up_shexp.weight", torch.randn((moe_inter, hidden_size), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
        _add_quant(w, p + "ffn_down_shexp.weight", torch.randn((hidden_size, moe_inter), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return path


class TestDeepseek41Adapter(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Exact 1,042-tensor Unsloth 1214 manifest & 1017/1214 parity
    # ------------------------------------------------------------------
    def test_unsloth_1214_1042_tensor_manifest(self) -> None:
        kv_sources = [2, 8, 14, 20]
        index_sources = [2, 8, 14, 20, 24, 28, 32, 36]
        engram_layers = [1, 14]
        ratios_1214 = [0, 0] + [4] * 18 + [1] * 20
        ratios_1017 = [0, 0] + [2] * 18 + [1] * 20

        for label, ratios in (("1214", ratios_1214), ("1017", ratios_1017)):
            with self.subTest(variant=label):
                cfg = SimpleNamespace(
                    num_hidden_layers=40,
                    compress_ratios=ratios,
                    kv_source_layer_ids=kv_sources,
                    index_source_layer_ids=index_sources,
                    engram_layer_ids=engram_layers,
                    candidate_source_layer_id=20,
                    candidate_topk_blocks=64,
                    candidate_block_size=64,
                    tie_word_embeddings=False,
                )
                names = _build_1042_unsloth_1214_names(
                    num_layers=40,
                    compress_ratios=ratios,
                    kv_sources=kv_sources,
                    index_sources=index_sources,
                    engram_layers=engram_layers,
                )
                self.assertEqual(len(names), 1042)
                mapping = deepseek41_name_map(cfg, names)
                self.assertEqual(len(mapping), 1042)
                self.assertEqual(len(set(mapping.values())), 1042)
                self.assertEqual(mapping["token_embd.weight"], "embed.weight")
                self.assertEqual(mapping["output.weight"], "head.weight")
                self.assertIn("blk.2.attn_compressor_gate.weight", mapping)
                self.assertIn("blk.8.attn_compressor_gate.weight", mapping)
                self.assertIn("blk.14.attn_compressor_gate.weight", mapping)
                self.assertNotIn("blk.20.attn_compressor_gate.weight", mapping)
                self.assertEqual(mapping["blk.1.engram_gate.weight"], "layers.1.engram.q_weight")
                self.assertEqual(mapping["blk.14.engram_kv.weight"], "layers.14.engram.wkv.weight")

                with self.assertRaisesRegex(ValueError, "Unmapped"):
                    deepseek41_name_map(cfg, names | {"output.bias"})
                with self.assertRaisesRegex(ValueError, "Missing"):
                    deepseek41_name_map(cfg, names - {"blk.2.attn_compressor_gate.weight"})
                with self.assertRaisesRegex(ValueError, "Unmapped"):
                    deepseek41_name_map(cfg, names | {"blk.20.attn_compressor_gate.weight"})

                non_exp_names = _build_1042_unsloth_1214_names(
                    num_layers=40,
                    compress_ratios=ratios,
                    kv_sources=kv_sources,
                    index_sources=index_sources,
                    engram_layers=engram_layers,
                    include_dondon_experts=False,
                )
                self.assertEqual(len(non_exp_names), 922)
                itq_logical = {
                    f"blk.{il}.ffn_{part}_exps.weight"
                    for il in range(40)
                    for part in ("gate", "up", "down")
                }
                self.assertEqual(len(deepseek41_name_map(cfg, non_exp_names, itq_moe_logical=itq_logical)), 922)
                itq_fused = {
                    f"blk.{il}.ffn_{part}_exps.weight"
                    for il in range(40)
                    for part in ("gate_up", "down")
                }
                self.assertEqual(len(deepseek41_name_map(cfg, non_exp_names, itq_moe_logical=itq_fused)), 922)

    # ------------------------------------------------------------------
    # 2. CSA2 1214 compress_ratios + DSpark (`dflash`) validation
    # ------------------------------------------------------------------
    def test_csa2_1214_ratios_and_dspark_validation(self) -> None:
        ratios_1214 = [0, 0] + [4] * 18 + [1] * 20
        topo = ds41_meta.validate_deepseek41_csa2_topology(
            num_layers=40,
            compress_ratios=ratios_1214,
            kv_source_layers=[2, 8, 14, 20],
            index_source_layers=[2, 8, 14, 20, 24, 28, 32, 36],
            candidate_source_layer=20,
            candidate_topk_blocks=64,
            candidate_block_size=64,
        )
        self.assertEqual(topo["kv_wgate_layers"], [2, 8, 14])
        self.assertEqual(topo["distinct_nonzero_ratios"], [1, 4])
        self.assertEqual(topo["kv_source_map"][0], -1)
        self.assertEqual(topo["kv_source_map"][7], 2)
        self.assertEqual(topo["kv_source_map"][19], 14)
        self.assertEqual(topo["kv_source_map"][39], 20)
        self.assertEqual(topo["index_source_map"][27], 24)
        self.assertEqual(topo["index_source_map"][39], 36)

        with self.assertRaises(ValueError):
            ds41_meta.validate_deepseek41_csa2_topology(
                num_layers=4, compress_ratios=[0, 0, 0, 1], kv_source_layers=[2], index_source_layers=[2]
            )
        with self.assertRaises(ValueError):
            ds41_meta.validate_deepseek41_csa2_topology(
                num_layers=4, compress_ratios=[0, 0, 4, 2], kv_source_layers=[2], index_source_layers=[2]
            )
        with self.assertRaises(ValueError):
            ds41_meta.validate_deepseek41_csa2_topology(
                num_layers=6,
                compress_ratios=[0, 0, 4, 4, 1, 1],
                kv_source_layers=[2, 4],
                index_source_layers=[2, 4],
                candidate_source_layer=2,
                candidate_topk_blocks=8,
                candidate_block_size=32,
            )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dondon = _write_synthetic_dondon_multishard(tmp)
            dspark_path = _write_synthetic_dspark_gguf(tmp / "ds41-dspark.gguf")
            target_cfg = SimpleNamespace(num_hidden_layers=4, hidden_size=256, vocab_size=64)
            dcfg = parse_deepseek41_dspark_gguf(dspark_path, target_config=target_cfg)
            self.assertEqual(dcfg["architecture"], "dflash")
            self.assertEqual(dcfg["target_layers"], [0, 2])
            self.assertEqual(dcfg["block_size"], 5)
            self.assertTrue(dcfg["hyper_connection_single_pass"])

            with self.assertRaises(ValueError):
                validate_deepseek41_dspark_config({**dcfg, "target_layers": [0, 9]}, target_cfg)
            bad_dspark = _write_synthetic_dspark_gguf(
                tmp / "ds41-dspark-badratio.gguf", compress_ratios=[0, 2]
            )
            with self.assertRaises(ValueError):
                parse_deepseek41_dspark_gguf(bad_dspark, target_config=target_cfg)
            bad_sp = _write_synthetic_dspark_gguf(tmp / "ds41-dspark-badsp.gguf", single_pass=False)
            with self.assertRaises(ValueError):
                parse_deepseek41_dspark_gguf(bad_sp, target_config=target_cfg)

            args = plugin_serve.parser().parse_args(
                [
                    str(dondon["shard1"]),
                    "--dspark",
                    str(dspark_path),
                    "--ple",
                    str(dondon["engram_shard"]),
                    "--max-model-len",
                    "327680",
                    "--dry-run",
                    "--compute-capability",
                    "12.0",
                ]
            )
            family = serving_defaults.inspect(dondon["shard1"])
            self.assertEqual(family["architecture"], "deepseek41")
            self.assertFalse(family["itq"])
            self.assertEqual(family["environment"]["KAILLM_HOST_EMBEDDING"], "1")
            selected = {"conditional_adapter": None, "environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm120"}}
            prepared = plugin_serve.prepare_command(args, selected, family=family)
            self.assertEqual(prepared["speculative_method"], "dflash")
            self.assertEqual(prepared["num_speculative_tokens"], 4)
            cmd = prepared["command"]
            self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "327680")
            self.assertEqual(cmd[cmd.index("--reasoning-parser") + 1], "deepseek_v41")
            self.assertEqual(cmd[cmd.index("--tool-call-parser") + 1], "deepseek_v41")
            self.assertIn("--enable-auto-tool-choice", cmd)
            self.assertEqual(
                prepared["environment"]["KAILLM_DEEPSEEK41_ENGRAM"],
                os.path.abspath(dondon["engram_shard"]),
            )
            self.assertEqual(
                prepared["environment"]["KAILLM_DEEPSEEK41_DSPARK"],
                os.path.abspath(dspark_path),
            )
            self.assertEqual(prepared["environment"]["KAILLM_HOST_EMBEDDING"], "1")

    # ------------------------------------------------------------------
    # 3. Synthetic multi-shard Dondon + CPU-pinned BF16 embed + VRAM math
    # ------------------------------------------------------------------
    def test_synthetic_dondon_multishard_and_cpu_pinned_bf16_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fx = _write_synthetic_dondon_multishard(tmp)
            shard1 = fx["shard1"]
            engram_shard = fx["engram_shard"]
            D = int(fx["hidden_size"])
            I = int(fx["moe_inter"])
            V = int(fx["vocab_size"])

            old_env = os.environ.get("KAILLM_DEEPSEEK41_ENGRAM")
            os.environ["KAILLM_DEEPSEEK41_ENGRAM"] = str(engram_shard)
            try:
                meta_dir = ds41_meta.prepare_deepseek41_metadata(shard1, cache_dir=tmp / "cache")
                self.assertIsNotNone(meta_dir)
                cfg_json = json.loads((meta_dir / "config.json").read_text(encoding="utf-8"))
                tok_cfg = json.loads((meta_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
                self.assertEqual(cfg_json["model_type"], "deepseek_v41")
                self.assertEqual(cfg_json["compress_ratios"], [0, 0, 4, 1])
                self.assertEqual(cfg_json["max_position_embeddings"], 1048576)
                self.assertEqual(tok_cfg["model_max_length"], 1048576)
                self.assertTrue(cfg_json["cpu_pinned_token_embd"])
                self.assertTrue((meta_dir / "engram_token_map.npy").is_file())

                hf_cfg = SimpleNamespace(**cfg_json)
                model_cfg = SimpleNamespace(hf_config=hf_cfg)
                adapter = Deepseek41GGUFAdapter(hf_cfg)
                self.assertTrue(Deepseek41GGUFAdapter.matches(hf_cfg))
                load_spec = adapter.prepare_loading(shard1, model_cfg)

                self.assertEqual(len(load_spec.weights_source), 2)
                self.assertNotIn(str(engram_shard), load_spec.weights_source)
                self.assertFalse(load_spec.yaqa_subset)

                pinfo = adapter.placement_info
                self.assertEqual(pinfo["placement"]["token_embd.weight"], "cpu_pinned")
                self.assertEqual(pinfo["placement"]["per_layer_token_embd.weight"], "host_engram")
                expected_embed_bytes = V * D * 2
                self.assertEqual(pinfo["cpu_pinned_embed_bytes"], expected_embed_bytes)
                self.assertGreater(pinfo["host_engram_bytes"], 0)
                self.assertEqual(
                    pinfo["total_text_bytes"],
                    pinfo["gpu_vram_bytes"] + pinfo["cpu_pinned_embed_bytes"],
                )
                self.assertEqual(
                    pinfo["total_all_bytes"],
                    pinfo["gpu_vram_bytes"] + pinfo["cpu_pinned_embed_bytes"] + pinfo["host_engram_bytes"],
                )

                raw_shards_size = fx["shard1"].stat().st_size + fx["shard2"].stat().st_size
                vram_est = kaillm_cli._gguf_vram_weight_bytes(shard1, "deepseek41")
                self.assertEqual(vram_est, raw_shards_size - expected_embed_bytes)
                self.assertTrue(kaillm_cli._is_host_engram_only_shard(engram_shard))

                min_kv, target_kv = kaillm_cli._estimate_kv_bytes(shard1, 327680)
                self.assertGreater(min_kv, 0)
                self.assertGreaterEqual(target_kv, min_kv)

                dummy_model = SimpleNamespace(model=SimpleNamespace(embed_tokens=SimpleNamespace()))
                emb_mod = install_deepseek41_cpu_embedding(dummy_model, num_embeddings=V, embedding_dim=D)
                self.assertIsInstance(emb_mod, CPUPinnedBF16Embedding)
                self.assertEqual(emb_mod.gpu_vram_bytes, 0)
                self.assertEqual(emb_mod.host_bytes, expected_embed_bytes)
                emb_mod.load_bf16_weight(fx["embed_w"])
                ids = torch.tensor([0, 7, V - 1, 12], dtype=torch.long)
                out = emb_mod(ids)
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(out, fx["embed_w"][ids]))
                with self.assertRaises(ValueError):
                    emb_mod.load_bf16_weight(fx["embed_w"].float())

                # Reject non-BF16 token_embd.weight when strict BF16 is requested (plan default & env),
                # while default adapter gracefully CPU-dequants quantized token_embd -> CPU BF16!
                bad_dir = tmp / "bad_q8_embed"
                bad_dir.mkdir()
                bad_fx = _write_synthetic_dondon_multishard(
                    bad_dir, embed_qtype=gguf.GGMLQuantizationType.Q8_0
                )
                with self.assertRaisesRegex(ValueError, "BF16"):
                    plan_deepseek41_placement(
                        {"token_embd.weight": {"shape": (D, V), "tensor_type": gguf.GGMLQuantizationType.Q8_0}}
                    )
                os.environ["KAILLM_DEEPSEEK41_STRICT_BF16_EMBED"] = "1"
                try:
                    with self.assertRaisesRegex(ValueError, "BF16"):
                        Deepseek41GGUFAdapter(hf_cfg).prepare_loading(bad_fx["shard1"], model_cfg)
                finally:
                    os.environ.pop("KAILLM_DEEPSEEK41_STRICT_BF16_EMBED", None)

                q_adapter = Deepseek41GGUFAdapter(hf_cfg)
                q_spec = q_adapter.prepare_loading(bad_fx["shard1"], model_cfg)
                self.assertEqual(q_adapter.placement_info["placement"]["token_embd.weight"], "cpu_pinned")
                self.assertNotIn("token_embd.weight", q_spec.gguf_to_hf_name_map)
                q_emitted = dict(q_adapter.prepare_weights(model_cfg))
                self.assertIn("embed.weight", q_emitted)
                self.assertEqual(q_emitted["embed.weight"].dtype, torch.bfloat16)
                self.assertEqual(q_emitted["embed.weight"].device.type, "cpu")
                q_emb = CPUPinnedBF16Embedding(V, D)
                q_emb.load_bf16_weight(q_emitted["embed.weight"], strict_bf16=True)
                self.assertEqual(q_emb.gpu_vram_bytes, 0)
            finally:
                if old_env is None:
                    os.environ.pop("KAILLM_DEEPSEEK41_ENGRAM", None)
                else:
                    os.environ["KAILLM_DEEPSEEK41_ENGRAM"] = old_env

            # Router (`sqrtsoftplus`, text vs VL bias) + clamped SwiGLU + Dondon 3D forward parity
            router = Deepseek41MoERouter(hidden_size=D, num_experts=4, top_k=2, route_scale=1.5)
            with torch.no_grad():
                router.weight.copy_(torch.randn(4, D, generator=torch.Generator().manual_seed(11)) * 0.1)
                router.bias.copy_(torch.tensor([10.0, 0.0, 0.0, 0.0]))
                router.bias_vl.copy_(torch.tensor([0.0, 0.0, 0.0, 10.0]))
            x = torch.randn((3, D), generator=torch.Generator().manual_seed(12), dtype=torch.bfloat16)
            w_txt, idx_txt = router(x)
            self.assertTrue(bool((idx_txt[:, 0] == 0).all()))
            img_mask = torch.tensor([False, True, False])
            w_mix, idx_mix = router(x, image_mask=img_mask)
            self.assertEqual(int(idx_mix[0, 0].item()), 0)
            self.assertEqual(int(idx_mix[1, 0].item()), 3)
            self.assertTrue(torch.allclose(w_mix.sum(dim=-1), torch.full((3,), 1.5), atol=1e-5))

            sw = clamped_swiglu(torch.tensor([20.0, -20.0]), torch.tensor([20.0, -20.0]), limit=10.0)
            expected_sw = F.silu(torch.tensor([10.0, -20.0])) * torch.tensor([10.0, -10.0])
            self.assertTrue(torch.allclose(sw, expected_sw, atol=1e-6))

            r0 = gguf.GGUFReader(str(shard1))
            tmap = {t.name: t for t in r0.tensors}
            ex = Deepseek41RoutedExperts(num_experts=4, top_k=2, hidden_size=D, moe_intermediate_size=I)
            ex.dondon_gate = (torch.from_numpy(np.array(tmap["blk.0.ffn_gate_exps.weight"].data, copy=True)), int(tmap["blk.0.ffn_gate_exps.weight"].tensor_type))
            ex.dondon_up = (torch.from_numpy(np.array(tmap["blk.0.ffn_up_exps.weight"].data, copy=True)), int(tmap["blk.0.ffn_up_exps.weight"].tensor_type))
            ex.dondon_down = (torch.from_numpy(np.array(tmap["blk.0.ffn_down_exps.weight"].data, copy=True)), int(tmap["blk.0.ffn_down_exps.weight"].tensor_type))
            self.assertEqual(ex.mode, "dondon")
            y_dondon = ex(x, w_txt, idx_txt)
            self.assertEqual(tuple(y_dondon.shape), (3, D))
            self.assertTrue(bool(torch.isfinite(y_dondon).all()))

    # ------------------------------------------------------------------
    # 4. Synthetic Chimachima `itq-moe` (1D shared & 2D per-expert signs) + BF16 comp parity
    # ------------------------------------------------------------------
    def test_synthetic_chimachima_itq_moe_and_compensator_parity(self) -> None:
        for mode_name, per_expert_signs, with_comp in (
            ("1d_shared_with_comp", False, True),
            ("2d_per_expert_no_comp", True, False),
        ):
            with self.subTest(mode=mode_name), tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                fx = _write_synthetic_chimachima_multishard(
                    tmp,
                    per_expert_signs=per_expert_signs,
                    with_comp=with_comp,
                    with_post_output_scale=True,
                )
                shard1, shard2 = fx["shard1"], fx["shard2"]

                for sp in (shard1, shard2):
                    prof = yaqa_gguf.read_yaqa_profile(sp)
                    self.assertIsNotNone(prof)
                    self.assertEqual(len(prof["tensors"]), 6)

                family = serving_defaults.inspect(shard1)
                self.assertEqual(family["architecture"], "deepseek41")
                self.assertTrue(family["itq"])

                meta_dir = ds41_meta.prepare_deepseek41_metadata(shard1, cache_dir=tmp / "cache")
                cfg_json = json.loads((meta_dir / "config.json").read_text(encoding="utf-8"))
                hf_cfg = SimpleNamespace(**cfg_json)
                adapter = Deepseek41GGUFAdapter(hf_cfg)
                spec = adapter.prepare_loading(shard1, SimpleNamespace(hf_config=hf_cfg))
                self.assertTrue(spec.yaqa_subset)
                self.assertTrue(hf_cfg.deepseek41_has_itq_moe)
                self.assertEqual(hf_cfg.deepseek41_itq_moe_layers, [0, 1, 2, 3])
                self.assertEqual(hf_cfg.deepseek41_has_comp, with_comp)

                itq_by_layer, comp_by_layer = load_deepseek41_itq_stages_from_gguf(
                    spec.weights_source,
                    num_layers=fx["num_layers"],
                    hidden_size=fx["hidden_size"],
                    moe_intermediate_size=fx["moe_inter"],
                    device="cpu",
                )
                self.assertEqual(sorted(itq_by_layer), [0, 1, 2, 3])
                self.assertEqual(len(comp_by_layer), 4 if with_comp else 0)

                rng = torch.Generator().manual_seed(314)
                x = torch.randn((5, fx["hidden_size"]), generator=rng, dtype=torch.bfloat16)
                topk_ids = torch.tensor([[0, 2], [1, 3], [2, 0], [3, 1], [0, 1]], dtype=torch.long)
                topk_w = torch.tensor(
                    [[0.9, 0.6], [1.0, 0.5], [0.75, 0.75], [0.4, 1.1], [0.8, 0.7]],
                    dtype=torch.float32,
                )

                reader1 = gguf.GGUFReader(str(shard1))
                m1 = yaqa_gguf.read_yaqa_manifest(reader1)
                w_gate_oracle = yaqa_gguf.reconstruct_itq_moe(
                    m1["blk.0.ffn_gate_exps.weight"],
                    yaqa_gguf.load_yaqa_components(reader1, m1["blk.0.ffn_gate_exps.weight"]),
                )
                w_up_oracle = yaqa_gguf.reconstruct_itq_moe(
                    m1["blk.0.ffn_up_exps.weight"],
                    yaqa_gguf.load_yaqa_components(reader1, m1["blk.0.ffn_up_exps.weight"]),
                )
                w_down_oracle = yaqa_gguf.reconstruct_itq_moe(
                    m1["blk.0.ffn_down_exps.weight"],
                    yaqa_gguf.load_yaqa_components(reader1, m1["blk.0.ffn_down_exps.weight"]),
                )

                ex = Deepseek41RoutedExperts(
                    num_experts=fx["n_experts"],
                    top_k=fx["top_k"],
                    hidden_size=fx["hidden_size"],
                    moe_intermediate_size=fx["moe_inter"],
                    swiglu_limit=10.0,
                )
                ex.itq_gate_up = itq_by_layer[0]["gate_up"]
                ex.itq_down = itq_by_layer[0]["down"]
                if with_comp:
                    ex.comp = comp_by_layer[0]
                self.assertEqual(ex.mode, "itq-moe")
                got = ex(x, topk_w, topk_ids).float()

                xf = x.float()
                ref = torch.zeros_like(xf)
                for t_idx in range(x.shape[0]):
                    for s_idx in range(2):
                        e = int(topk_ids[t_idx, s_idx].item())
                        g_e = xf[t_idx : t_idx + 1] @ w_gate_oracle[e].t()
                        u_e = xf[t_idx : t_idx + 1] @ w_up_oracle[e].t()
                        act_e = clamped_swiglu(g_e, u_e, limit=10.0).to(torch.bfloat16).float()
                        ref[t_idx] += topk_w[t_idx, s_idx] * (act_e @ w_down_oracle[e].t()).squeeze(0)
                if with_comp:
                    ca, cb = fx["comp_ref"][0]
                    ref = ref + reference_delta(xf, ca, cb, None, None, 0)

                ref_bf16 = ref.to(torch.bfloat16).float()
                max_diff = float((got - ref_bf16).abs().max().item())
                self.assertLess(max_diff, 5e-3, f"{mode_name}: ITQ-MoE forward drifted by {max_diff}")

    # ------------------------------------------------------------------
    # 5. Host Engram slicing, rolling XOR hash parity & gate math parity
    # ------------------------------------------------------------------
    def test_host_engram_slicing_rolling_xor_and_gate_math(self) -> None:
        primes = [11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
        offsets = [sum(primes[:i]) for i in range(len(primes))]
        mults = [101, 203, 305, 407, 509, 611, 713, 815]
        token_map = [(i * 7 + 3) % 48 for i in range(64)]
        pad_id = 2

        layout = Deepseek41EngramHashLayout(
            layer_ids=(1, 14),
            ngram_size=4,
            heads_per_ngram=2,
            head_dim=32,
            multipliers=tuple(mults),
            head_offsets=tuple(offsets),
            head_vocab_sizes=tuple(primes),
            pad_token_id=pad_id,
            token_map=tuple(token_map),
        )
        s1, e1 = layout.layer_slice_bounds(1)
        s14, e14 = layout.layer_slice_bounds(14)
        self.assertEqual((s1, e1), (0, sum(primes[:6])))
        self.assertEqual((s14, e14), (sum(primes[:6]), sum(primes)))
        self.assertEqual(e1, s14)
        self.assertEqual(layout.total_rows, sum(primes))

        seq = [5, 12, 19, 3, 27, 41, 8]
        tok_mask = [True, True, True, True, False, True, True]  # pos 4 is dead/image token
        pad_c = token_map[pad_id]
        mask64 = (1 << 64) - 1

        for lid, e_idx in ((1, 0), (14, 1)):
            idx_full = layout.hash_sequence(lid, seq, token_mask=tok_mask)
            self.assertEqual(tuple(idx_full.shape), (len(seq), 6))

            # Manual oracle verification at position t=5 (token 41, preceded by dead token at t=4 -> pad_c)
            m = mults[e_idx * 4 : (e_idx + 1) * 4]
            h2 = ((token_map[41] * m[0]) ^ (pad_c * m[1])) & mask64
            h3 = (h2 ^ (pad_c * m[2])) & mask64
            h4 = (h3 ^ (pad_c * m[3])) & mask64
            for k_idx, hval in enumerate((h2, h2, h3, h3, h4, h4)):
                c = e_idx * 6 + k_idx
                want = offsets[c] + (hval % primes[c])
                self.assertEqual(int(idx_full[5, k_idx].item()), want)

            # Prefill + decode split carry-over MUST match single-shot prefill bit-for-bit!
            idx_pre = layout.hash_sequence(lid, seq[:4], token_mask=tok_mask[:4], start_pos=0)
            idx_dec = layout.hash_sequence(
                lid, seq[4:], token_mask=tok_mask[4:], start_pos=4, prev_tokens=seq[:4]
            )
            self.assertTrue(torch.equal(torch.cat([idx_pre, idx_dec], dim=0), idx_full))

        # Host IQ4_NL gather parity against gguf.quants.dequantize
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "engram.gguf"
            deq_ref = _write_synthetic_engram_shard(ep, total_rows=layout.total_rows, head_dim=32)
            _, entries, _ = ds41_meta.read_gguf_header_full(ep)
            e0 = entries[0]
            tbl_cfg = SimpleNamespace(
                deepseek41_engram_table={
                    "path": str(ep),
                    "offset": int(e0["data_offset"]),
                    "nbytes": (layout.total_rows * 32 // 32) * 18,
                    "ggml_type": "IQ4_NL",
                    "rows": layout.total_rows,
                    "dim": 32,
                }
            )
            tbl = Deepseek41HostEngramTable.from_config(tbl_cfg)
            self.assertIsNotNone(tbl)
            self.assertEqual(tbl.gpu_vram_bytes, 0)
            for lid in (1, 14):
                row_ids = layout.hash_sequence(lid, seq, token_mask=tok_mask)
                got_emb = tbl.gather_layer_embeddings(
                    layout, lid, seq, token_mask=tok_mask, device="cpu", dtype=torch.float32
                )
                want_emb = torch.from_numpy(deq_ref[row_ids.numpy()]).reshape(len(seq), 6 * 32)
                max_err = float((got_emb - want_emb).abs().max().item())
                self.assertLess(max_err, 1e-6)

        # Gate math parity with deepseek41.cpp:540-575 (including dot == 0 -> sign +1 & keep=0 masking)
        rng = torch.Generator().manual_seed(77)
        T, hc, D, enc_dim = 3, 4, 16, 6 * 32
        x_streams = torch.randn((T, hc, D), generator=rng)
        rows_in = torch.randn((T, enc_dim), generator=rng)
        kv_w = torch.randn(((hc + 1) * D, enc_dim), generator=rng) * 0.1
        gate_w = torch.randn((hc, D), generator=rng)
        # Force token 1 stream 0 to have exact dot == 0
        x_streams[1, 0].zero_()
        keep = torch.tensor([[[1.0]], [[1.0]], [[0.0]]])
        got_out = compute_engram_gate_output(
            x_streams, rows_in, kv_w, gate_w, rms_norm_eps=1e-20, keep=keep
        )
        self.assertEqual(tuple(got_out.shape), (T, hc, D))
        # Token 2 masked by keep=0 -> exact residual pass-through x_streams[2]
        self.assertTrue(torch.allclose(got_out[2], x_streams[2], atol=1e-6))

        # Verify token 1 stream 0 (dot == 0 -> copysign(sqrt(1e-6), +0) = +1e-3 -> sigmoid(1e-3))
        kv_ref = rows_in @ kv_w.t()
        k_ref = kv_ref[:, : hc * D].reshape(T, hc, D)
        v_ref = kv_ref[:, hc * D :].reshape(T, 1, D)
        expected_g10 = float(torch.sigmoid(torch.tensor(math.sqrt(1e-6))).item())
        self.assertTrue(torch.allclose(got_out[1, 0], x_streams[1, 0] + expected_g10 * v_ref[1, 0], atol=1e-6))

        # Manual scalar verification on token 0, stream 2
        q02 = x_streams[0, 2]
        q02_n = q02 * torch.rsqrt((q02 * q02).mean() + 1e-20)
        k02 = k_ref[0, 2]
        k02_n = k02 * torch.rsqrt((k02 * k02).mean() + 1e-20)
        dot = float(((q02_n * k02_n) * gate_w[2]).sum().item()) / math.sqrt(float(D))
        scaled = (1.0 if dot >= 0.0 else -1.0) * math.sqrt(max(abs(dot), 1e-6))
        want_02 = x_streams[0, 2] + float(torch.sigmoid(torch.tensor(scaled)).item()) * v_ref[0, 0]
        self.assertTrue(torch.allclose(got_out[0, 2], want_02, atol=1e-6))

    # ------------------------------------------------------------------
    # 6. OpenAI reasoning_effort=50/75 & max_tokens=262144 / max_model_len>=327680
    # ------------------------------------------------------------------
    def test_openai_reasoning_effort_and_262k_no_clipping(self) -> None:
        tmpl = (
            UPSTREAM_TEMPLATE_PATH.read_text(encoding="utf-8")
            if UPSTREAM_TEMPLATE_PATH.is_file()
            else _FALLBACK_DS41_TEMPLATE
        )
        msgs = [{"role": "user", "content": "Prove that there are infinitely many primes."}]

        for eff in (50, 75):
            norm = normalize_deepseek41_reasoning_effort(eff)
            self.assertIs(type(norm), int)
            self.assertEqual(norm, eff)
            rendered = render_deepseek41_chat_prompt(tmpl, msgs, reasoning_effort=eff)
            self.assertIn(f"Reasoning Effort: {eff}", rendered)
            self.assertEqual(rendered.count("<think>"), 1)
            self.assertNotIn("<think></think><think>", rendered)

        # Prove why numeric 50 must NEVER be rewritten to "medium" (maps to 75!)
        rendered_medium = render_deepseek41_chat_prompt(tmpl, msgs, reasoning_effort="medium")
        self.assertIn("Reasoning Effort: 75", rendered_medium)

        for bad in (True, False, 0, -5, 101, 50.0, "ultra"):
            with self.assertRaises(ValueError):
                normalize_deepseek41_reasoning_effort(bad)

        # Directly verify vLLM OpenAI `protocol.py` `_validate_reasoning_effort` implementation
        src = PROTOCOL_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        ns: dict[str, object] = {"Any": object}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "_VALID_REASONING_EFFORT_STRINGS":
                        exec(compile(ast.Module(body=[node], type_ignores=[]), str(PROTOCOL_PATH), "exec"), ns)
            elif isinstance(node, ast.FunctionDef) and node.name == "_validate_reasoning_effort":
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(PROTOCOL_PATH), "exec"), ns)
        proto_validate = ns["_validate_reasoning_effort"]
        self.assertEqual(proto_validate(50), 50)
        self.assertIs(type(proto_validate(50)), int)
        self.assertEqual(proto_validate(75), 75)
        self.assertIs(type(proto_validate(75)), int)
        self.assertEqual(proto_validate("high"), "high")
        self.assertIsNone(proto_validate(None))
        for bad in (True, False, 0, 101, 50.5, "superhigh"):
            with self.assertRaises(ValueError):
                proto_validate(bad)
        self.assertIn('elif "reasoning_effort" not in user_kwargs:', src)
        self.assertIn("ReasoningEffortParam", src)

        ok = validate_deepseek41_generation_limits(
            max_tokens=262144, max_model_len=327680, prompt_tokens=16384
        )
        self.assertEqual(ok["max_tokens"], 262144)
        self.assertEqual(ok["max_model_len"], 327680)
        self.assertEqual(ok["headroom_tokens"], 65536)

        ok_512k = validate_deepseek41_generation_limits(
            max_tokens=262144, max_model_len=524288, prompt_tokens=131072
        )
        self.assertEqual(ok_512k["max_tokens"], 262144)

        with self.assertRaises(ValueError):
            validate_deepseek41_generation_limits(max_tokens=262144, max_model_len=262144, prompt_tokens=100)
        with self.assertRaises(ValueError):
            validate_deepseek41_generation_limits(max_tokens=262144, max_model_len=327680, prompt_tokens=70000)

    # ------------------------------------------------------------------
    # 7. Live cross-fixture parity against `ds41_export.py --self-test`
    # ------------------------------------------------------------------
    @unittest.skipUnless(
        DS41_EXPORT_PATH.is_file() and LLAMA_GGUF_PY_DIR.is_dir(),
        "ds41_export.py cross-fixture producer not present in standalone checkout",
    )
    def test_live_exporter_self_test_cross_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["PYTHONPATH"] = str(LLAMA_GGUF_PY_DIR)
            proc = subprocess.run(
                [sys.executable, str(DS41_EXPORT_PATH), "--self-test", "--self-test-dir", str(out_dir)],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"ds41_export.py --self-test failed:\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}",
            )

            dondon_gguf = out_dir / "out_dondon" / "ds41-mini-dondon.gguf"
            engram_gguf = out_dir / "out_dondon" / "ds41-mini-engram-IQ4_NL.gguf"
            chima_gguf = out_dir / "out_chima" / "ds41-mini-chima.gguf"
            self.assertTrue(dondon_gguf.is_file(), f"Missing {dondon_gguf}")
            self.assertTrue(engram_gguf.is_file(), f"Missing {engram_gguf}")
            self.assertTrue(chima_gguf.is_file(), f"Missing {chima_gguf}")

            # 7a. Consume Dondon + standalone IQ4_NL Engram shard through kaiLLM-ds41
            old_env = os.environ.get("KAILLM_DEEPSEEK41_ENGRAM")
            os.environ["KAILLM_DEEPSEEK41_ENGRAM"] = str(engram_gguf)
            try:
                fam_d = serving_defaults.inspect(dondon_gguf)
                self.assertEqual(fam_d["architecture"], "deepseek41")
                self.assertFalse(fam_d["itq"])
                meta_d = ds41_meta.prepare_deepseek41_metadata(dondon_gguf, cache_dir=out_dir / "cache_d")
                cfg_d = SimpleNamespace(**json.loads((meta_d / "config.json").read_text(encoding="utf-8")))
                adp_d = Deepseek41GGUFAdapter(cfg_d)
                spec_d = adp_d.prepare_loading(dondon_gguf, SimpleNamespace(hf_config=cfg_d))
                self.assertFalse(spec_d.yaqa_subset)
                self.assertEqual(adp_d.placement_info["placement"]["token_embd.weight"], "cpu_pinned")
                self.assertEqual(adp_d.placement_info["placement"]["per_layer_token_embd.weight"], "host_engram")
                self.assertNotIn(str(engram_gguf), spec_d.weights_source)
                engram_tbl = Deepseek41HostEngramTable.from_config(cfg_d)
                self.assertIsNotNone(engram_tbl)
                self.assertEqual(engram_tbl.gpu_vram_bytes, 0)
                # Verify Dondon 3D GGML experts are detected and excluded from direct streaming map
                self.assertTrue(cfg_d.deepseek41_has_gguf_moe)
                self.assertEqual(cfg_d.deepseek41_gguf_moe_layers, list(range(int(cfg_d.num_hidden_layers))))
                self.assertFalse(any("_exps.weight" in k for k in spec_d.gguf_to_hf_name_map))

                # Load REAL exported Dondon GGUF across TP=4 ranks via Deepseek41GGUFExperts & verify 1x bytes + parity!
                D_d = int(cfg_d.hidden_size)
                I_d = int(cfg_d.moe_intermediate_size)
                E_d = int(cfg_d.n_routed_experts)
                k_d = int(cfg_d.num_experts_per_tok)
                n_layers_d = int(cfg_d.num_hidden_layers)
                r_d = gguf.GGUFReader(str(dondon_gguf))
                tmap_d = {t.name: t for t in r_d.tensors}
                exact_exp_bytes_l0 = (
                    int(tmap_d["blk.0.ffn_gate_exps.weight"].data.nbytes)
                    + int(tmap_d["blk.0.ffn_up_exps.weight"].data.nbytes)
                    + int(tmap_d["blk.0.ffn_down_exps.weight"].data.nbytes)
                )
                g0_w = torch.from_numpy(
                    np.array(
                        gguf.quants.dequantize(
                            tmap_d["blk.0.ffn_gate_inp.weight"].data,
                            tmap_d["blk.0.ffn_gate_inp.weight"].tensor_type,
                        ),
                        dtype=np.float32,
                        copy=True,
                    ).reshape(E_d, D_d)
                )
                g0_b = torch.from_numpy(
                    np.array(tmap_d["blk.0.exp_probs_b.bias"].data, dtype=np.float32, copy=True).reshape(E_d)
                )

                class _FixedGate(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.weight = torch.nn.Parameter(g0_w.clone(), requires_grad=False)
                        self.e_score_correction_bias = torch.nn.Parameter(g0_b.clone(), requires_grad=False)
                        self.bias_vl = None

                    def forward(self, inp):
                        return F.linear(inp.float(), self.weight.float()), None

                tp4_dondon_models = []
                tp4_l0_bytes = 0
                for rank in range(4):
                    layers_r = torch.nn.ModuleList()
                    for il in range(n_layers_d):
                        gt = _FixedGate()
                        ex = Deepseek41GGUFExperts(
                            num_experts=E_d,
                            top_k=k_d,
                            hidden_size=D_d,
                            moe_intermediate_size=I_d,
                            swiglu_limit=float(cfg_d.swiglu_limit),
                            routed_scaling_factor=float(cfg_d.routed_scaling_factor),
                            gate=gt,
                            shared_experts=None,
                            reduce_results=False,
                            tp_rank=rank,
                            tp_size=4,
                            prefix=f"model.layers.{il}.ffn.experts",
                        )
                        ffn_mod = torch.nn.Module()
                        ffn_mod.gate = gt
                        ffn_mod.experts = ex
                        lyr = torch.nn.Module()
                        lyr.ffn = ffn_mod
                        layers_r.append(lyr)
                    inner = torch.nn.Module()
                    inner.layers = layers_r
                    lm_r = torch.nn.Module()
                    lm_r.model = inner
                    lm_r.config = cfg_d
                    lm_r.gguf_paths = list(spec_d.weights_source)
                    n_g, _ = load_deepseek41_gguf_experts(lm_r, device="cpu", tp_rank=rank, tp_size=4, strict=True)
                    self.assertEqual(n_g, n_layers_d)
                    tp4_l0_bytes += lm_r.model.layers[0].ffn.experts.local_expert_nbytes
                    tp4_dondon_models.append(lm_r)

                # Exact 1x byte ownership across 4 TP ranks (zero 4x replication!)
                self.assertEqual(tp4_l0_bytes, exact_exp_bytes_l0)
                x_d = torch.randn((3, D_d), generator=torch.Generator().manual_seed(707), dtype=torch.bfloat16) * 2.5
                tp4_sum = sum(
                    m.model.layers[0].ffn.experts.forward_local_partial(x_d).float() for m in tp4_dondon_models
                )
                # Reference single-rank dense dequant oracle on real exported Dondon GGUF
                ref_gate_d = _FixedGate()
                ref_ex_d = Deepseek41GGUFExperts(
                    num_experts=E_d,
                    top_k=k_d,
                    hidden_size=D_d,
                    moe_intermediate_size=I_d,
                    swiglu_limit=float(cfg_d.swiglu_limit),
                    routed_scaling_factor=float(cfg_d.routed_scaling_factor),
                    gate=ref_gate_d,
                    shared_experts=None,
                    reduce_results=False,
                    tp_rank=0,
                    tp_size=1,
                )
                ref_stages_d, _ = load_deepseek41_gguf_stages_from_gguf(
                    spec_d.weights_source,
                    num_layers=n_layers_d,
                    hidden_size=D_d,
                    moe_intermediate_size=I_d,
                    device="cpu",
                    layer_ids=[0],
                    tp_rank=0,
                    tp_size=1,
                )
                ref_ex_d.gguf_gate_up = ref_stages_d[0]["gate_up"]
                ref_ex_d.gguf_down = ref_stages_d[0]["down"]
                ref_out_d = ref_ex_d.forward_local_partial(x_d).float()
                self.assertTrue(
                    torch.allclose(tp4_sum.to(torch.bfloat16).float(), ref_out_d, atol=2e-2, rtol=2e-2),
                    f"Real exported Dondon TP=4 parity drifted: max={(tp4_sum - ref_out_d).abs().max().item()}",
                )
            finally:
                if old_env is None:
                    os.environ.pop("KAILLM_DEEPSEEK41_ENGRAM", None)
                else:
                    os.environ["KAILLM_DEEPSEEK41_ENGRAM"] = old_env

            # 7b. Consume Chimachima ITQ-MoE + comp32 GGUF through kaiLLM-ds41 & verify oracle parity!
            fam_c = serving_defaults.inspect(chima_gguf)
            self.assertEqual(fam_c["architecture"], "deepseek41")
            self.assertTrue(fam_c["itq"])
            prof_c = yaqa_gguf.read_yaqa_profile(chima_gguf)
            self.assertIsNotNone(prof_c)
            meta_c = ds41_meta.prepare_deepseek41_metadata(chima_gguf, cache_dir=out_dir / "cache_c")
            cfg_c = SimpleNamespace(**json.loads((meta_c / "config.json").read_text(encoding="utf-8")))
            adp_c = Deepseek41GGUFAdapter(cfg_c)
            spec_c = adp_c.prepare_loading(chima_gguf, SimpleNamespace(hf_config=cfg_c))
            self.assertTrue(spec_c.yaqa_subset)
            self.assertTrue(cfg_c.deepseek41_has_itq_moe)
            self.assertTrue(cfg_c.deepseek41_has_comp)

            itq_layers, comp_layers = load_deepseek41_itq_stages_from_gguf(
                spec_c.weights_source,
                num_layers=int(cfg_c.num_hidden_layers),
                hidden_size=int(cfg_c.hidden_size),
                moe_intermediate_size=int(cfg_c.moe_intermediate_size),
                device="cpu",
            )
            self.assertEqual(len(itq_layers), int(cfg_c.num_hidden_layers))
            self.assertEqual(len(comp_layers), int(cfg_c.num_hidden_layers))

            # Run layer-0 ITQ + comp forward vs dense oracle on exporter's ACTUAL Chimachima GGUF!
            D_c = int(cfg_c.hidden_size)
            I_c = int(cfg_c.moe_intermediate_size)
            E_c = int(cfg_c.n_routed_experts)
            k_c = int(cfg_c.num_experts_per_tok)
            ex_c = Deepseek41RoutedExperts(
                num_experts=E_c,
                top_k=k_c,
                hidden_size=D_c,
                moe_intermediate_size=I_c,
                swiglu_limit=float(cfg_c.swiglu_limit),
            )
            ex_c.itq_gate_up = itq_layers[0]["gate_up"]
            ex_c.itq_down = itq_layers[0]["down"]
            ex_c.comp = comp_layers[0]

            rng = torch.Generator().manual_seed(909)
            x_c = torch.randn((3, D_c), generator=rng, dtype=torch.bfloat16)
            topk_ids = torch.arange(k_c, dtype=torch.long).unsqueeze(0).expand(3, -1).contiguous()
            topk_w = torch.full((3, k_c), 1.5 / k_c, dtype=torch.float32)
            got_c = ex_c(x_c, topk_w, topk_ids).float()

            r_c = gguf.GGUFReader(str(chima_gguf))
            m_c = yaqa_gguf.read_yaqa_manifest(r_c)
            wg = yaqa_gguf.reconstruct_itq_moe(
                m_c["blk.0.ffn_gate_exps.weight"],
                yaqa_gguf.load_yaqa_components(r_c, m_c["blk.0.ffn_gate_exps.weight"]),
            )
            wu = yaqa_gguf.reconstruct_itq_moe(
                m_c["blk.0.ffn_up_exps.weight"],
                yaqa_gguf.load_yaqa_components(r_c, m_c["blk.0.ffn_up_exps.weight"]),
            )
            wd = yaqa_gguf.reconstruct_itq_moe(
                m_c["blk.0.ffn_down_exps.weight"],
                yaqa_gguf.load_yaqa_components(r_c, m_c["blk.0.ffn_down_exps.weight"]),
            )
            xf = x_c.float()
            ref_c = torch.zeros_like(xf)
            for t_idx in range(3):
                for s_idx in range(k_c):
                    e = int(topk_ids[t_idx, s_idx].item())
                    act = clamped_swiglu(
                        xf[t_idx : t_idx + 1] @ wg[e].t(),
                        xf[t_idx : t_idx + 1] @ wu[e].t(),
                        limit=float(cfg_c.swiglu_limit),
                    ).to(torch.bfloat16).float()
                    ref_c[t_idx] += topk_w[t_idx, s_idx] * (act @ wd[e].t()).squeeze(0)
            ref_c = ref_c + reference_delta(
                xf, comp_layers[0].a.cpu(), comp_layers[0].b.cpu(), None, None, 0
            )
            ref_c_bf16 = ref_c.to(torch.bfloat16).float()
            max_diff = float((got_c - ref_c_bf16).abs().max().item())
            rel_diff = max_diff / max(float(ref_c_bf16.abs().max().item()), 1e-6)
            self.assertLess(rel_diff, 1e-2, f"Exporter Chimachima GGUF forward parity drifted: abs={max_diff}, rel={rel_diff}")

    # ------------------------------------------------------------------
    # 8. AutoConfig registration (`deepseek_v41` + `deepseek_v41_text`) & SHA-256 locks
    # ------------------------------------------------------------------
    def test_autoconfig_registration_and_catalog_integrity(self) -> None:
        import hashlib
        import importlib.util
        import types
        from transformers import AutoConfig
        from transformers.configuration_utils import PretrainedConfig

        from vllm_gguf_plugin.deepseek41_registration import register_deepseek41

        cfg_path = (
            RUNTIME_SOURCE
            / "vllm-overrides"
            / "vllm"
            / "transformers_utils"
            / "configs"
            / "deepseek_v41.py"
        )
        spec = importlib.util.spec_from_file_location("vllm.transformers_utils.configs.deepseek_v41", cfg_path)
        assert spec is not None and spec.loader is not None
        override_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(override_mod)

        # Build a minimal stock-style single-class module (only DeepseekV41Config, no DeepseekV41TextConfig)
        stock_mod = types.ModuleType("vllm.transformers_utils.configs.deepseek_v41")

        class _StockDeepseekV41Config(PretrainedConfig):
            model_type = "deepseek_v41"

        stock_mod.DeepseekV41Config = _StockDeepseekV41Config

        mod_keys = (
            "vllm",
            "vllm.transformers_utils",
            "vllm.transformers_utils.configs",
            "vllm.transformers_utils.configs.deepseek_v41",
        )
        saved_mods = {k: sys.modules.get(k) for k in mod_keys}
        try:
            for label, cfg_mod in (("override_module", override_mod), ("stock_single_class_fallback", stock_mod)):
                with self.subTest(mode=label):
                    pkg_vllm = types.ModuleType("vllm")
                    pkg_tu = types.ModuleType("vllm.transformers_utils")
                    pkg_cfgs = types.ModuleType("vllm.transformers_utils.configs")
                    pkg_vllm.transformers_utils = pkg_tu
                    pkg_tu.configs = pkg_cfgs
                    pkg_cfgs.deepseek_v41 = cfg_mod
                    sys.modules["vllm"] = pkg_vllm
                    sys.modules["vllm.transformers_utils"] = pkg_tu
                    sys.modules["vllm.transformers_utils.configs"] = pkg_cfgs
                    sys.modules["vllm.transformers_utils.configs.deepseek_v41"] = cfg_mod

                    self.assertTrue(register_deepseek41(register_model=False))

                    c_main = AutoConfig.for_model("deepseek_v41")
                    c_text = AutoConfig.for_model("deepseek_v41_text")
                    self.assertEqual(c_main.model_type, "deepseek_v41")
                    self.assertEqual(c_text.model_type, "deepseek_v41_text")
                    self.assertIsNot(type(c_main), type(c_text))
                    self.assertTrue(issubclass(type(c_text), type(c_main)))
                    self.assertTrue(Deepseek41GGUFAdapter.matches(c_main))
                    self.assertTrue(Deepseek41GGUFAdapter.matches(c_text))
                    if label == "override_module":
                        self.assertEqual(c_main.vision_n_layers, 0)
                        self.assertEqual(c_text.vision_n_layers, 0)
        finally:
            for k, old in saved_mods.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old

        # Verify protocol.py SHA-256 matches both serving-catalog.json copies and source-lock.json
        proto_sha = hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()
        for cat_rel in ("deployment/serving-catalog.json", "vllm_gguf_plugin/native/serving-catalog.json"):
            cat = json.loads((RUNTIME_SOURCE / cat_rel).read_text(encoding="utf-8"))
            for target_id, target in cat["targets"].items():
                pinned = target["core_contract"]["files"]["entrypoints/openai/chat_completion/protocol.py"]
                self.assertEqual(pinned, proto_sha, f"{cat_rel} target {target_id} protocol.py SHA-256 stale")

        lock = json.loads((RUNTIME_SOURCE / "source-lock.json").read_text(encoding="utf-8"))["source_files"]
        for rel, want in lock.items():
            got = hashlib.sha256((RUNTIME_SOURCE / rel).read_bytes()).hexdigest()
            self.assertEqual(got, want, f"source-lock.json hash mismatch for {rel}")

        # Verify sm_120 YAQA provider source pins (yaqa_residual_epilogue.MMA_SHA & yaqa_raw_factor_post.POST_PINS)
        from vllm_gguf_plugin.quantization import (
            yaqa_raw_factor_post as yrfp,
            yaqa_residual_epilogue as yre,
        )

        qdir = RUNTIME_SOURCE / "vllm_gguf_plugin" / "quantization"
        mma_sha = hashlib.sha256((qdir / "yaqa_mma.py").read_bytes()).hexdigest()
        self.assertEqual(yre.MMA_SHA, mma_sha, "yaqa_residual_epilogue.MMA_SHA drifted from yaqa_mma.py")
        if sys.version_info >= (3, 12):
            contract = yre.source_contract(qdir / "yaqa_mma.py", qdir / "yaqa_kernels.py")
            self.assertEqual(contract["original_unsafe_module_sha256"], mma_sha)
        self.assertEqual(set(yrfp.POST_PINS), {"yaqa_grouped_k4.py", "yaqa_grouped_k234.py"})
        for fname, pinned_sha in yrfp.POST_PINS.items():
            actual_sha = hashlib.sha256((qdir / fname).read_bytes()).hexdigest()
            self.assertEqual(
                pinned_sha,
                actual_sha,
                f"yaqa_raw_factor_post.POST_PINS[{fname!r}] drifted from disk SHA-256",
            )

    # ------------------------------------------------------------------
    # 9. Unwrapped (`DeepseekV41LLMForCausalLM`) & VL-wrapped (`DeepseekV41ForCausalLM`) mapping
    # ------------------------------------------------------------------
    def test_wrapped_and_unwrapped_vllm_mapper_and_prepare_weights(self) -> None:
        from vllm_gguf_plugin.deepseek41.runtime_patches import _add_head_prefix_rule

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fx = _write_synthetic_dondon_multishard(tmp)
            meta_dir = ds41_meta.prepare_deepseek41_metadata(fx["shard1"], cache_dir=tmp / "cache")
            cfg_json = json.loads((meta_dir / "config.json").read_text(encoding="utf-8"))
            # Text-only GGUF targets DeepseekV41LLMForCausalLM directly (no VL tower wrapper!)
            self.assertEqual(cfg_json["architectures"], ["DeepseekV41LLMForCausalLM"])
            self.assertEqual(cfg_json["vision_n_layers"], 0)

            # Upstream HF config with trailing MTP compress_ratios (len N+3) must validate cleanly.
            cfg_with_mtp_ratios = dict(cfg_json)
            cfg_with_mtp_ratios["compress_ratios"] = list(cfg_json["compress_ratios"]) + [0, 0, 0]
            hf_cfg = SimpleNamespace(**cfg_with_mtp_ratios)
            adapter = Deepseek41GGUFAdapter(hf_cfg)
            spec = adapter.prepare_loading(fx["shard1"], SimpleNamespace(hf_config=hf_cfg))

            # `wo_a` MUST be marked unquantized (BMM reads `wo_a.weight` directly!) and dequantized.
            for il in range(4):
                self.assertIn(f"layers.{il}.attn.wo_a", spec.unquantized_modules)
                self.assertIn(f"blk.{il}.attn_output_a.weight", adapter.dequant_names)
            self.assertIn("model.embed_tokens", spec.unquantized_modules)

            emitted = list(adapter.prepare_weights(SimpleNamespace(hf_config=hf_cfg)))
            emitted_names = {n for n, _ in emitted}
            emitted_dict = dict(emitted)

            # vision_n_layers == 0 -> bias_vl MUST NOT be emitted (prevents KeyError on text-only models!).
            self.assertFalse(any(n.endswith(".ffn.gate.bias_vl") for n in emitted_names))
            # Quantized Q6_K output.weight yields head.qweight + head.qweight_type
            self.assertIn("head.qweight", emitted_names)
            self.assertIn("head.qweight_type", emitted_names)
            # Engram folded engram_gate -> q_weight + synthesized k_weight == ones(bf16)
            for lid in (1, 3):
                self.assertIn(f"layers.{lid}.engram.q_weight", emitted_names)
                self.assertIn(f"layers.{lid}.engram.k_weight", emitted_names)
                kw = emitted_dict[f"layers.{lid}.engram.k_weight"]
                self.assertEqual(kw.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(kw, torch.ones_like(kw)))
            # wo_a yielded as dense .weight (NOT .qweight)
            for il in range(4):
                self.assertIn(f"layers.{il}.attn.wo_a.weight", emitted_names)
                self.assertNotIn(f"layers.{il}.attn.wo_a.qweight", emitted_names)

            # Simulate vLLM's exact WeightsMapper for BOTH unwrapped LLM and VL-wrapped models.
            class _MiniMapper:
                def __init__(self, prefix_map, suffix_map, substr_map):
                    self.orig_to_new_prefix = dict(prefix_map)
                    self.orig_to_new_suffix = dict(suffix_map)
                    self.orig_to_new_substr = dict(substr_map)

                def apply(self, name: str) -> str:
                    for old, new in self.orig_to_new_prefix.items():
                        if name.startswith(old):
                            name = new + name[len(old) :]
                            break
                    for old, new in self.orig_to_new_suffix.items():
                        if name.endswith(old):
                            name = name[: -len(old)] + new
                            break
                    for old, new in self.orig_to_new_substr.items():
                        if old in name:
                            name = name.replace(old, new)
                    return name

            llm_mapper = _add_head_prefix_rule(
                _MiniMapper(
                    {"layers.": "model.layers.", "embed.": "model.embed.", "norm.": "model.norm."},
                    {
                        "head.weight": "lm_head.weight",
                        "embed.weight": "embed_tokens.weight",
                        ".ffn.gate.bias": ".ffn.gate.e_score_correction_bias",
                    },
                    {".shared_experts.w2": ".shared_experts.down_proj"},
                ),
                "lm_head.",
            )
            vl_mapper = _add_head_prefix_rule(
                _MiniMapper(
                    {
                        "layers.": "language_model.model.layers.",
                        "embed.": "language_model.model.embed.",
                        "norm.": "language_model.model.norm.",
                    },
                    {
                        "head.weight": "language_model.lm_head.weight",
                        "embed.weight": "embed_tokens.weight",
                        ".ffn.gate.bias": ".ffn.gate.e_score_correction_bias",
                    },
                    {".shared_experts.w2": ".shared_experts.down_proj"},
                ),
                "language_model.lm_head.",
            )

            for root_prefix, mapper in (("", llm_mapper), ("language_model.", vl_mapper)):
                # Verify scalar `head.weight` does NOT double-rewrite to `lm_lm_head.weight`!
                self.assertEqual(mapper.apply("head.weight"), f"{root_prefix}lm_head.weight")
                self.assertEqual(mapper.apply("head.qweight"), f"{root_prefix}lm_head.qweight")
                self.assertEqual(mapper.apply("head.qweight_type"), f"{root_prefix}lm_head.qweight_type")
                # Idempotent when applied a second time
                self.assertEqual(
                    mapper.apply(f"{root_prefix}lm_head.weight"),
                    f"{root_prefix}lm_head.weight",
                )

                mapped_names = {mapper.apply(n) for n in emitted_names}
                self.assertIn(f"{root_prefix}model.embed_tokens.weight", mapped_names)
                self.assertIn(f"{root_prefix}model.norm.weight", mapped_names)
                self.assertIn(f"{root_prefix}lm_head.qweight", mapped_names)
                self.assertIn(f"{root_prefix}lm_head.qweight_type", mapped_names)
                self.assertIn(f"{root_prefix}model.layers.0.ffn.gate.e_score_correction_bias", mapped_names)
                self.assertIn(f"{root_prefix}model.layers.0.ffn.shared_experts.down_proj.qweight", mapped_names)
                self.assertIn(f"{root_prefix}model.layers.0.attn.wo_a.weight", mapped_names)
                self.assertIn(f"{root_prefix}model.layers.1.engram.q_weight", mapped_names)
                self.assertIn(f"{root_prefix}model.layers.1.engram.k_weight", mapped_names)
                # No un-rerooted `layers.` or `head.` names left behind
                self.assertFalse(any(m.startswith(("layers.", "head.", "embed.", "norm.")) for m in mapped_names))

    # ------------------------------------------------------------------
    # 10. Fail-closed CPU BF16 embedding installer + UVA wiring & replay
    # ------------------------------------------------------------------
    def test_cpu_bf16_embedding_fail_closed_uva_and_replay(self) -> None:
        V, D = 32, 64
        w_ref = torch.randn((V, D), generator=torch.Generator().manual_seed(1234)).to(torch.bfloat16)

        # Unwrapped (`DeepseekV41LLMForCausalLM`) AND VL-wrapped (`DeepseekV41ForCausalLM`) both work!
        unwrapped = SimpleNamespace(model=SimpleNamespace(embed_tokens=SimpleNamespace()))
        wrapped = SimpleNamespace(
            language_model=SimpleNamespace(model=SimpleNamespace(embed_tokens=SimpleNamespace()))
        )
        for label, mdl in (("unwrapped", unwrapped), ("vl_wrapped", wrapped)):
            with self.subTest(model=label):
                emb = install_deepseek41_cpu_embedding(mdl, num_embeddings=V, embedding_dim=D, strict=True)
                self.assertIsInstance(emb, CPUPinnedBF16Embedding)
                self.assertEqual(emb.weight.device.type, "cpu")
                self.assertEqual(emb.weight.dtype, torch.bfloat16)
                self.assertEqual(emb.gpu_vram_bytes, 0)
                # `.to()` must never silently move weight off CPU.
                emb._apply(lambda t: t)
                emb.assert_cpu_bf16_placement()

                # Wire mock UVA alias hook & verify load_bf16_weight calls maybe_register_uva() immediately!
                uva_calls: list[int] = []

                def _mock_uva_hook(cpu_tensor: torch.Tensor) -> torch.Tensor:
                    uva_calls.append(int(cpu_tensor.data_ptr()))
                    # Return a zero-copy alias view over the exact same CPU storage to simulate UVA replay.
                    return cpu_tensor.view(cpu_tensor.shape)

                emb._uva_hook = _mock_uva_hook
                # Load via vLLM's weight_loader contract (`param.weight_loader(param, loaded_weight)`)
                emb.weight.weight_loader(emb.weight, w_ref)
                self.assertTrue(emb._uva_registration_attempted)
                self.assertEqual(len(uva_calls), 1)
                self.assertTrue(emb.has_uva)

                # Replay with two distinct token ID batches through the UVA alias path!
                ids_a = torch.tensor([0, 5, 17, V - 1], dtype=torch.long)
                ids_b = torch.tensor([3, 12, 2, 19], dtype=torch.long)
                out_a = emb(ids_a)
                out_b = emb(ids_b)
                self.assertEqual(out_a.dtype, torch.bfloat16)
                self.assertEqual(out_b.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(out_a, w_ref[ids_a]))
                self.assertTrue(torch.equal(out_b, w_ref[ids_b]))

                # Reloading new weights into the zero-copy UVA backing immediately reflects on replay!
                w_ref2 = torch.randn((V, D), generator=torch.Generator().manual_seed(5678)).to(torch.bfloat16)
                emb.weight.weight_loader(emb.weight, w_ref2)
                self.assertTrue(emb.has_uva)
                self.assertEqual(int(emb._uva_alias.data_ptr()), int(emb.weight.data.data_ptr()))
                self.assertTrue(torch.equal(emb(ids_a), w_ref2[ids_a]))

                # Reject detached UVA copy (different data_ptr) so stale uninitialized memory can never be served!
                emb._uva_alias = None
                emb._uva_alias_ptr = None
                emb._uva_hook = lambda cpu_t: cpu_t.clone()
                self.assertFalse(emb.maybe_register_uva())
                self.assertFalse(emb.has_uva)
                self.assertTrue(torch.equal(emb(ids_b), w_ref2[ids_b]))

                # Accepting a `(alias, new_backing)` pair with matching pointers re-binds `weight.data` cleanly!
                def _rebind_uva_hook(cpu_t: torch.Tensor):
                    pinned_copy = cpu_t.clone()
                    return pinned_copy.view(pinned_copy.shape), pinned_copy

                emb._uva_hook = _rebind_uva_hook
                self.assertTrue(emb.maybe_register_uva())
                self.assertTrue(emb.has_uva)
                self.assertEqual(int(emb._uva_alias.data_ptr()), int(emb.weight.data.data_ptr()))
                emb.load_bf16_weight(w_ref)
                self.assertTrue(torch.equal(emb(ids_a), w_ref[ids_a]))

                # Fallback when UVA returns None still returns exact rows cleanly.
                emb._uva_alias = None
                emb._uva_alias_ptr = None
                emb._uva_hook = lambda _t: None
                self.assertFalse(emb.maybe_register_uva())
                self.assertFalse(emb.has_uva)
                self.assertTrue(torch.equal(emb(ids_b), w_ref[ids_b]))

        # Non-first PP rank (`PPMissingLayer`) skips cleanly without error.
        PPMissingLayer = type("PPMissingLayer", (), {})
        pp_nonfirst = SimpleNamespace(model=SimpleNamespace(embed_tokens=PPMissingLayer()))
        self.assertIsNone(install_deepseek41_cpu_embedding(pp_nonfirst, num_embeddings=V, embedding_dim=D, strict=True))

        # Fail-closed when `.model` or `.embed_tokens` is missing!
        with self.assertRaises(RuntimeError):
            install_deepseek41_cpu_embedding(SimpleNamespace(), num_embeddings=V, embedding_dim=D, strict=True)
        with self.assertRaises(RuntimeError):
            install_deepseek41_cpu_embedding(
                SimpleNamespace(model=SimpleNamespace(embed_tokens=None)),
                num_embeddings=V,
                embedding_dim=D,
                strict=True,
            )

    # ------------------------------------------------------------------
    # 11. prepare_model Host-RAM IQ4_NL Engram attachment + known row match
    # ------------------------------------------------------------------
    def test_prepare_model_host_engram_attachment_and_sidecar_row_match(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fx = _write_synthetic_dondon_multishard(tmp)
            shard1 = fx["shard1"]
            engram_shard = fx["engram_shard"]
            engram_deq = fx["engram_deq"]  # exact f32 [total_rows, 32]
            primes = fx["primes"]
            layer0_rows = sum(primes[:6])
            layer1_rows = sum(primes[6:])

            old_env = os.environ.get("KAILLM_DEEPSEEK41_ENGRAM")
            os.environ["KAILLM_DEEPSEEK41_ENGRAM"] = str(engram_shard)
            try:
                meta_dir = ds41_meta.prepare_deepseek41_metadata(shard1, cache_dir=tmp / "cache")
                cfg_json = json.loads((meta_dir / "config.json").read_text(encoding="utf-8"))

                for label, wrap_vl in (("unwrapped", False), ("vl_wrapped", True)):
                    with self.subTest(model=label):
                        hf_cfg = SimpleNamespace(**cfg_json)
                        adapter = Deepseek41GGUFAdapter(hf_cfg)
                        adapter.prepare_loading(shard1, SimpleNamespace(hf_config=hf_cfg))

                        layers = []
                        for il in range(4):
                            engram_mod = (
                                SimpleNamespace(
                                    embed_tokens=SimpleNamespace(placeholder=True),
                                    staged_rows=torch.empty((8, 6, 32), dtype=torch.bfloat16),
                                )
                                if il in (1, 3)
                                else None
                            )
                            layers.append(
                                SimpleNamespace(
                                    engram=engram_mod,
                                    ffn=SimpleNamespace(
                                        gate=SimpleNamespace(bias_vl=None),
                                        experts=SimpleNamespace(),
                                    ),
                                )
                            )
                        inner_lm = SimpleNamespace(
                            config=hf_cfg,
                            model=SimpleNamespace(embed_tokens=SimpleNamespace(), layers=layers),
                        )
                        model = SimpleNamespace(language_model=inner_lm, config=hf_cfg) if wrap_vl else inner_lm

                        adapter.prepare_model(model)
                        self.assertIsInstance(inner_lm.model.embed_tokens, CPUPinnedBF16Embedding)
                        for il in range(4):
                            self.assertIsNotNone(getattr(layers[il].ffn.experts, "gguf_gate_up", None))
                            self.assertIsNotNone(getattr(layers[il].ffn.experts, "gguf_down", None))

                        emb1 = layers[1].engram.embed_tokens
                        emb3 = layers[3].engram.embed_tokens
                        self.assertIsInstance(emb1, Deepseek41GGUFHostEngramEmbedding)
                        self.assertIsInstance(emb3, Deepseek41GGUFHostEngramEmbedding)
                        self.assertEqual(emb1.gpu_vram_bytes, 0)
                        self.assertEqual(emb3.gpu_vram_bytes, 0)
                        self.assertEqual(emb1.layer_row_offset, 0)
                        self.assertEqual(emb3.layer_row_offset, layer0_rows)
                        self.assertEqual(emb1.num_embeddings, layer0_rows)
                        self.assertEqual(emb3.num_embeddings, layer1_rows)
                        # Both layers share the exact same host mmap table handle!
                        self.assertIs(emb1.table, emb3.table)

                        # Known-row dequantization parity against sidecar GGUF for BOTH layers (TP=1)!
                        idx_l1 = torch.tensor([[0, 11, 24, 41, 60, 83], [5, 15, 30, 50, 70, 100]], dtype=torch.long)
                        out_l1 = torch.empty((2, 6, 32), dtype=torch.float32)
                        emb1.lookup(idx_l1, out_l1)
                        want_l1 = torch.from_numpy(engram_deq[idx_l1.numpy()])
                        self.assertLess(float((out_l1 - want_l1).abs().max().item()), 1e-5)

                        idx_l3 = torch.tensor([[0, 31, 68, 109, 152, 199], [7, 40, 80, 120, 160, 210]], dtype=torch.long)
                        out_l3 = torch.empty((2, 6, 32), dtype=torch.float32)
                        emb3.lookup(idx_l3, out_l3)
                        want_l3 = torch.from_numpy(engram_deq[(idx_l3 + layer0_rows).numpy()])
                        self.assertLess(float((out_l3 - want_l3).abs().max().item()), 1e-5)

                        # TP=2 head-sharded lookup parity (rank 0 owns heads 0..2, rank 1 owns heads 3..5)!
                        r0 = Deepseek41GGUFHostEngramEmbedding(
                            emb3.table,
                            num_embeddings=layer1_rows,
                            dim=32,
                            head_sizes=primes[6:],
                            layer_row_offset=layer0_rows,
                            layer_id=3,
                            tp_rank=0,
                            tp_size=2,
                        )
                        r1 = Deepseek41GGUFHostEngramEmbedding(
                            emb3.table,
                            num_embeddings=layer1_rows,
                            dim=32,
                            head_sizes=primes[6:],
                            layer_row_offset=layer0_rows,
                            layer_id=3,
                            tp_rank=1,
                            tp_size=2,
                        )
                        out_r0 = torch.empty((2, 3, 32), dtype=torch.float32)
                        out_r1 = torch.empty((2, 3, 32), dtype=torch.float32)
                        r0.lookup(idx_l3, out_r0)
                        r1.lookup(idx_l3, out_r1)
                        gathered = torch.cat([out_r0, out_r1], dim=1)
                        self.assertLess(float((gathered - want_l3).abs().max().item()), 1e-5)
            finally:
                if old_env is None:
                    os.environ.pop("KAILLM_DEEPSEEK41_ENGRAM", None)
                else:
                    os.environ["KAILLM_DEEPSEEK41_ENGRAM"] = old_env

    # ------------------------------------------------------------------
    # 12. Rank-local TP-sharded ITQ-MoE on `.ffn` across ALL 40 layers (ZERO 4× replication!)
    # ------------------------------------------------------------------
    def test_tp_rank_local_itq_moe_ffn_40_layers_no_replication(self) -> None:
        num_layers = 40
        hidden_size = 64
        moe_inter = 32
        n_experts = 16  # 4 experts/rank on TP=4 (exact analogue of 384 -> 96/rank!)
        top_k = 4
        comp_rank = 8
        tp_size = 4

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gguf_path = tmp / "ds41-chima-40L.gguf"
            lut_rng = np.random.default_rng(777)
            table_v4 = lut_rng.integers(-120, 121, size=(4096, 4), dtype=np.int8)
            Vs = [4] * n_experts
            bps_list = [4 + (e % 3) * 2 for e in range(n_experts)]  # mixed bps across experts!

            w = gguf.GGUFWriter(str(gguf_path), arch="deepseek41")
            w.add_name("DeepSeek-V4.1-40L-TP-Test")
            w.add_uint32(KEY_VERSION, COMP_VERSION)
            w.add_uint32(KEY_RANK, comp_rank)
            w.add_uint32(KEY_PASS_RANK, 0)
            manifest = {"version": 1, "tensors": {}}
            rng = torch.Generator().manual_seed(2027)

            for il in range(num_layers):
                su_gu = lut_rng.choice(np.array([-1, 1], dtype=np.int8), size=(hidden_size,))
                for part, m, n, rot_in, rot_out in (
                    ("gate", moe_inter, hidden_size, "block64", "block32"),
                    ("up", moe_inter, hidden_size, "block64", "block32"),
                    ("down", hidden_size, moe_inter, "block32", "block64"),
                ):
                    logical = f"blk.{il}.ffn_{part}_exps.weight"
                    stem = f"blk.{il}.ffn_{part}_exps.itq"
                    total_bytes = sum(
                        yaqa_gguf.itq_moe_stream_bytes(m, n, V, bps) for V, bps in zip(Vs, bps_list)
                    )
                    stream_i8 = lut_rng.integers(-128, 128, size=(total_bytes,), dtype=np.int8)
                    su = su_gu if part in ("gate", "up") else lut_rng.choice(np.array([-1, 1], dtype=np.int8), size=(n,))
                    sv = lut_rng.choice(np.array([-1, 1], dtype=np.int8), size=(m,))
                    wscale = lut_rng.uniform(0.001, 0.003, size=(n_experts,)).astype(np.float32)
                    pos = lut_rng.uniform(0.9, 1.1, size=(n_experts, m)).astype(np.float16)
                    comps = {
                        "stream": f"{stem}.stream",
                        "su": f"{stem}.su",
                        "sv": f"{stem}.sv",
                        "wscale": f"{stem}.wscale",
                        "post_output_scale": f"{stem}.post_output_scale",
                        "table_v4": "itq.table.v4t12",
                    }
                    w.add_tensor(comps["stream"], stream_i8, raw_dtype=gguf.GGMLQuantizationType.I8)
                    w.add_tensor(comps["su"], su, raw_dtype=gguf.GGMLQuantizationType.I8)
                    w.add_tensor(comps["sv"], sv, raw_dtype=gguf.GGMLQuantizationType.I8)
                    w.add_tensor(comps["wscale"], wscale, raw_dtype=gguf.GGMLQuantizationType.F32)
                    w.add_tensor(comps["post_output_scale"], pos, raw_dtype=gguf.GGMLQuantizationType.F16)
                    manifest["tensors"][logical] = {
                        "version": 1,
                        "codec": "itq-moe",
                        "shape": [n_experts, m, n],
                        "L": 16,
                        "hash": "mul",
                        "layout": "tile16-rowmajor-steps-lsb",
                        "V": list(Vs),
                        "bps": list(bps_list),
                        "rotation_in": rot_in,
                        "rotation_out": rot_out,
                        "components": comps,
                    }
                ca = (torch.randn((comp_rank, hidden_size), generator=rng) * 0.05).to(torch.bfloat16)
                cb = (torch.randn((hidden_size, comp_rank), generator=rng) * 0.05).to(torch.bfloat16)
                _add_bf16(w, f"blk.{il}.ffn_comp_a.weight", ca)
                _add_bf16(w, f"blk.{il}.ffn_comp_b.weight", cb)

            w.add_tensor("itq.table.v4t12", table_v4, raw_dtype=gguf.GGMLQuantizationType.I8)
            w.add_string("yaqa.manifest", json.dumps(manifest, separators=(",", ":")))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file(progress=False)
            w.close()

            cfg = SimpleNamespace(
                num_hidden_layers=num_layers,
                hidden_size=hidden_size,
                moe_intermediate_size=moe_inter,
                n_routed_experts=n_experts,
                num_experts_per_tok=top_k,
                deepseek41_has_itq_moe=True,
                deepseek41_itq_moe_layers=list(range(num_layers)),
                deepseek41_has_comp=True,
            )

            # Shared deterministic gate + shared_experts weights across TP=1 reference and TP=4 ranks.
            gate_w = torch.randn((n_experts, hidden_size), generator=torch.Generator().manual_seed(55)) * 0.1
            gate_b = torch.linspace(-0.2, 0.2, n_experts)
            sh_w1 = torch.randn((moe_inter, hidden_size), generator=torch.Generator().manual_seed(56)) * 0.05
            sh_w3 = torch.randn((moe_inter, hidden_size), generator=torch.Generator().manual_seed(57)) * 0.05
            sh_w2 = torch.randn((hidden_size, moe_inter), generator=torch.Generator().manual_seed(58)) * 0.05

            class _MockGate(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.weight = torch.nn.Parameter(gate_w.clone(), requires_grad=False)
                    self.e_score_correction_bias = torch.nn.Parameter(gate_b.clone(), requires_grad=False)
                    self.bias_vl = None

                def forward(self, x):
                    return F.linear(x.float(), self.weight.float()), None

            class _MockSharedShard(torch.nn.Module):
                def __init__(self, r: int, s: int):
                    super().__init__()
                    step = moe_inter // s
                    self.w1 = sh_w1[r * step : (r + 1) * step]
                    self.w3 = sh_w3[r * step : (r + 1) * step]
                    self.w2 = sh_w2[:, r * step : (r + 1) * step]

                def forward(self, x):
                    g = F.linear(x.float(), self.w1)
                    u = F.linear(x.float(), self.w3)
                    act = clamped_swiglu(g, u, limit=10.0)
                    return F.linear(act, self.w2).to(x.dtype)

            def _build_mock_model(r: int, s: int, *, wrap_vl: bool):
                layers = []
                for il in range(num_layers):
                    gate = _MockGate()
                    shared = _MockSharedShard(r, s)
                    ex = Deepseek41ITQExperts(
                        num_experts=n_experts,
                        top_k=top_k,
                        hidden_size=hidden_size,
                        moe_intermediate_size=moe_inter,
                        swiglu_limit=10.0,
                        renormalize=True,
                        scoring_func="sqrtsoftplus",
                        routed_scaling_factor=1.5,
                        gate=gate,
                        shared_experts=shared,
                        reduce_results=False,
                        tp_rank=r,
                        tp_size=s,
                        prefix=f"model.layers.{il}.ffn.experts",
                    )
                    layers.append(SimpleNamespace(ffn=SimpleNamespace(gate=gate, shared_experts=shared, experts=ex)))
                lm = SimpleNamespace(config=cfg, gguf_paths=[str(gguf_path)], model=SimpleNamespace(layers=layers))
                return SimpleNamespace(language_model=lm, config=cfg, gguf_paths=[str(gguf_path)]) if wrap_vl else lm

            # Load unsharded TP=1 reference (wrapped in VL to exercise unwrap path too!)
            ref_model = _build_mock_model(0, 1, wrap_vl=True)
            n_itq_ref, n_comp_ref = load_deepseek41_itq_and_comp(ref_model, device="cpu", tp_rank=0, tp_size=1, strict=True)
            self.assertEqual(n_itq_ref, num_layers)
            self.assertEqual(n_comp_ref, num_layers)

            ref_layers = ref_model.language_model.model.layers
            ref_stream_bytes = sum(
                l.ffn.experts.itq_gate_up.gate.words.nbytes
                + l.ffn.experts.itq_gate_up.up.words.nbytes
                + l.ffn.experts.itq_down.words.nbytes
                for l in ref_layers
            )

            # Load 4 TP ranks onto `.ffn` (alternating wrapped/unwrapped!) and verify ZERO 4× replication!
            rank_models = []
            total_rank_stream_bytes = 0
            covered_ranges_l0: list[tuple[int, int]] = []
            for r in range(tp_size):
                m_r = _build_mock_model(r, tp_size, wrap_vl=(r % 2 == 1))
                n_itq, n_comp = load_deepseek41_itq_and_comp(m_r, device="cpu", tp_rank=r, tp_size=tp_size, strict=True)
                self.assertEqual(n_itq, num_layers)
                # Only rank 0 loads LayerCompensator so AllReduce adds comp exactly 1×!
                self.assertEqual(n_comp, num_layers if r == 0 else 0)
                lm_r = getattr(m_r, "language_model", m_r)
                for il in range(num_layers):
                    ex = lm_r.model.layers[il].ffn.experts
                    self.assertEqual(ex.expert_start, r * (n_experts // tp_size))
                    self.assertEqual(ex.expert_end, (r + 1) * (n_experts // tp_size))
                    self.assertEqual(ex.num_local_experts, n_experts // tp_size)
                    self.assertEqual(ex.itq_gate_up.E, n_experts // tp_size)
                    self.assertEqual(ex.itq_down.E, n_experts // tp_size)
                    self.assertTrue(ex.itq_down.allow_negative_ids)
                    self.assertEqual(ex.comp is not None, r == 0)
                    total_rank_stream_bytes += (
                        ex.itq_gate_up.gate.words.nbytes
                        + ex.itq_gate_up.up.words.nbytes
                        + ex.itq_down.words.nbytes
                    )
                ex0 = lm_r.model.layers[0].ffn.experts
                covered_ranges_l0.append((ex0.expert_start, ex0.expert_end))
                rank_models.append(lm_r)

            self.assertEqual(covered_ranges_l0, [(0, 4), (4, 8), (8, 12), (12, 16)])
            # Sum of stream bytes across ALL 4 ranks equals 1× unsharded (up to <=4B/stage word alignment pad)!
            max_align_pad = num_layers * 3 * tp_size * 4
            self.assertLessEqual(abs(total_rank_stream_bytes - ref_stream_bytes), max_align_pad)
            self.assertLess(total_rank_stream_bytes, ref_stream_bytes * 1.1)

            # Numerical forward parity: sum of 4 rank-local partials == TP=1 full output across layers 0 & 39!
            x = torch.randn((6, hidden_size), generator=torch.Generator().manual_seed(999), dtype=torch.bfloat16)
            for check_layer in (0, 39):
                ref_out = ref_layers[check_layer].ffn.experts.forward_local_partial(x).float()
                tp_sum = sum(
                    rm.model.layers[check_layer].ffn.experts.forward_local_partial(x).float()
                    for rm in rank_models
                )
                max_diff = float((tp_sum - ref_out).abs().max().item())
                self.assertLess(
                    max_diff,
                    2e-2,
                    f"Layer {check_layer} TP=4 sharded ITQ-MoE partial sum drifted from TP=1: {max_diff}",
                )

    # ------------------------------------------------------------------
    # 13. Synthesized GGUF tokenizer preserves low-ID specials & exact 99,092 Engram cvocab
    # ------------------------------------------------------------------
    def test_synthesized_gguf_tokenizer_compressed_vocab_99092(self) -> None:
        from tokenizers import Regex, Tokenizer, normalizers

        def _build_compressed_vocab(tok: Tokenizer) -> tuple[list[int], int]:
            sentinel = "\ue000"
            norm = normalizers.Sequence(
                [
                    normalizers.NFKC(),
                    normalizers.NFD(),
                    normalizers.StripAccents(),
                    normalizers.Lowercase(),
                    normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
                    normalizers.Replace(Regex(r"^ $"), sentinel),
                    normalizers.Strip(),
                    normalizers.Replace(sentinel, " "),
                ]
            )
            k2i: dict[str, int] = {}
            out: list[int] = []
            for tid in range(tok.get_vocab_size()):
                txt = tok.decode([tid], skip_special_tokens=False)
                key = tok.id_to_token(tid) if "\ufffd" in txt else (norm.normalize_str(txt) or txt)
                cid = k2i.get(key)
                if cid is None:
                    cid = len(k2i)
                    k2i[key] = cid
                out.append(cid)
            return out, len(k2i)

        # Synthetic low-ID special tokens (0, 1, 2) + normal base tokens + trailing added tokens
        synth_tokens = [
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜▁pad▁｜>",
            "hello",
            "Hello",
            "world",
            "<｜place▁holder▁no▁0｜>",
        ]
        synth_types = [3, 3, 3, 1, 1, 1, 3]
        tok_dict, _ = ds41_meta.deepseek41_tokenizer_dicts(
            {
                "tokenizer.ggml.pre": "deepseek-v3",
                "tokenizer.ggml.tokens": synth_tokens,
                "tokenizer.ggml.token_type": synth_types,
                "tokenizer.ggml.merges": [],
                "tokenizer.ggml.bos_token_id": 0,
                "tokenizer.ggml.eos_token_id": 1,
                "tokenizer.ggml.padding_token_id": 2,
            }
        )
        # IDs 0, 1, 2 MUST be present in BOTH model.vocab AND added_tokens; ID 6 only in added_tokens!
        for tid in (0, 1, 2):
            self.assertEqual(tok_dict["model"]["vocab"][synth_tokens[tid]], tid)
        self.assertNotIn(synth_tokens[6], tok_dict["model"]["vocab"])
        t_small = Tokenizer.from_str(json.dumps(tok_dict))
        self.assertEqual(t_small.decode([0], skip_special_tokens=False), "<｜begin▁of▁sentence｜>")
        self.assertEqual(t_small.decode([1], skip_special_tokens=False), "<｜end▁of▁sentence｜>")
        self.assertEqual(t_small.decode([2], skip_special_tokens=False), "<｜▁pad▁｜>")
        _, small_cvocab = _build_compressed_vocab(t_small)
        # "hello" & "Hello" collapse -> 7 tokens become 6 distinct compressed IDs!
        self.assertEqual(small_cvocab, 6)

        # Full 129,280-token exact parity against upstream/tokenizer.json (when present)
        upstream_tok_path = FORGE_DIR / "upstream" / "tokenizer.json"
        if upstream_tok_path.is_file():
            raw = json.loads(upstream_tok_path.read_text(encoding="utf-8"))
            mv = raw["model"]["vocab"]
            at_by_id = {x["id"]: x for x in raw["added_tokens"]}
            n_tok = max(max(mv.values()), max(at_by_id)) + 1
            tokens = [""] * n_tok
            types = [1] * n_tok
            for t, idx in mv.items():
                tokens[idx] = t
            for idx, x in at_by_id.items():
                tokens[idx] = x["content"]
                types[idx] = 3 if x.get("special") else 4
            merges = [" ".join(m) if isinstance(m, list) else m for m in raw["model"]["merges"]]
            syn_dict, _ = ds41_meta.deepseek41_tokenizer_dicts(
                {
                    "tokenizer.ggml.pre": "deepseek-v3",
                    "tokenizer.ggml.tokens": tokens,
                    "tokenizer.ggml.token_type": types,
                    "tokenizer.ggml.merges": merges,
                    "tokenizer.ggml.bos_token_id": 0,
                    "tokenizer.ggml.eos_token_id": 1,
                    "tokenizer.ggml.padding_token_id": 2,
                }
            )
            m_up, c_up = _build_compressed_vocab(Tokenizer.from_str(json.dumps(raw)))
            m_syn, c_syn = _build_compressed_vocab(Tokenizer.from_str(json.dumps(syn_dict)))
            self.assertEqual(c_up, 99092)
            self.assertEqual(c_syn, 99092)
            self.assertEqual(m_syn, m_up)

    # ------------------------------------------------------------------
    # 14. Verifier defect regressions (#270): GPU device infer, 1x MoE forward, CUDA _finish -1 zeroing
    # ------------------------------------------------------------------
    def test_verifier_defect_regressions_device_moe_forward_and_finish(self) -> None:
        import types
        from vllm_gguf_plugin.deepseek41.moe import _infer_target_device
        from vllm_gguf_plugin.inkling.itq_moe import ITQExpertStage

        # 14a. Defect #1: `_infer_target_device` ignores CPU-pinned `embed_tokens` and picks accelerator device!
        cpu_emb = CPUPinnedBF16Embedding(16, 32)
        fake_cuda_dev = SimpleNamespace(type="cuda", index=2)
        fake_gpu_param = SimpleNamespace(device=fake_cuda_dev)

        class _FakeLM:
            def parameters(self):
                # Mirrors real DeepseekV4Model parameter order: CPU embed_tokens comes FIRST!
                yield cpu_emb.weight
                yield fake_gpu_param

        picked = _infer_target_device(_FakeLM())
        self.assertIs(picked, fake_cuda_dev)
        self.assertNotEqual(picked.type, "cpu")

        # 14b. Defect #2: Patched `DeepseekV4MoE.forward` delegates cleanly to `Deepseek41ITQExperts`
        # so `gate`, `shared_experts`, and `tensor_model_parallel_all_reduce` each execute EXACTLY ONCE!
        gate_calls = [0]
        shared_calls = [0]
        allreduce_calls = [0]
        stock_forward_calls = [0]

        D, I, E, k = 32, 16, 8, 2
        gate_w = torch.randn((E, D), generator=torch.Generator().manual_seed(1)) * 0.1
        gate_b = torch.zeros(E)

        class _CountingGate(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(gate_w, requires_grad=False)
                self.e_score_correction_bias = torch.nn.Parameter(gate_b, requires_grad=False)
                self.bias_vl = None

            def forward(self, x):
                gate_calls[0] += 1
                return F.linear(x.float(), self.weight.float()), None

        class _CountingShared(torch.nn.Module):
            def forward(self, x):
                shared_calls[0] += 1
                return x * 0.25

        class _StubITQStage:
            def __init__(self, out_dim: int):
                self.out_dim = out_dim

            def run(self, x, ids, shared, pass_index=None):
                del x, pass_index
                R = ids.numel()
                return torch.full((R, self.out_dim), 0.1, dtype=torch.float32)

        class _StubDeepseekV4MoE(torch.nn.Module):
            def forward(self, hidden_states, input_ids=None, mega_gate_metadata=None):
                stock_forward_calls[0] += 1
                raise AssertionError("Stock DeepseekV4MoE.forward must NOT run for Deepseek41ITQExperts!")

            def defer_finalize(self):
                raise AssertionError("Stock defer_finalize must NOT run for Deepseek41ITQExperts!")

            def defers_finalize(self, num_tokens: int) -> bool:
                return True

        # Install the exact `DeepseekV4MoE.forward` patch from `runtime_patches._patch_nvidia_models`
        # using lightweight stub modules so the real patch code executes end-to-end on CPU.
        from vllm_gguf_plugin.deepseek41 import runtime_patches as rp

        stub_dist = types.ModuleType("vllm.distributed")

        def _counting_all_reduce(t: torch.Tensor) -> torch.Tensor:
            allreduce_calls[0] += 1
            return t

        stub_dist.tensor_model_parallel_all_reduce = _counting_all_reduce
        stub_dist.get_tensor_model_parallel_rank = lambda: 0
        stub_dist.get_tensor_model_parallel_world_size = lambda: 4

        stub_model_mod = types.ModuleType("vllm.models.deepseek_v41.nvidia.model")
        stub_model_mod._make_deepseek_v4_weights_mapper = lambda ed, lsn="weight_scale_inv": SimpleNamespace(
            orig_to_new_prefix={"layers.": "model.layers."},
            orig_to_new_suffix={"head.weight": "lm_head.weight"},
        )
        stub_model_mod.DeepseekV4MoE = _StubDeepseekV4MoE
        stub_model_mod.DeepseekV4Model = type(
            "DeepseekV4Model", (), {"__init__": lambda self, **kw: None, "get_expert_mapping": lambda self: [("x",)]}
        )
        stub_model_mod.DeepseekV41LLMForCausalLM = type(
            "DeepseekV41LLMForCausalLM",
            (),
            {
                "packed_modules_mapping": {"gate_up_proj": ["w1", "w3"]},
                "__init__": lambda self, **kw: None,
                "load_weights": lambda self, w: set(),
            },
        )
        stub_vl_mod = types.ModuleType("vllm.models.deepseek_v41.nvidia.vl_model")
        stub_vl_mod._make_deepseek_v4_vl_weights_mapper = lambda ed, lsn: SimpleNamespace(
            orig_to_new_prefix={"layers.": "language_model.model.layers."},
            orig_to_new_suffix={"head.weight": "language_model.lm_head.weight"},
        )
        stub_vl_mod.DeepseekV41ForCausalLM = type("DeepseekV41ForCausalLM", (), {})

        stub_pkg_vllm = types.ModuleType("vllm")
        stub_pkg_models = types.ModuleType("vllm.models")
        stub_pkg_ds41 = types.ModuleType("vllm.models.deepseek_v41")
        stub_pkg_nv = types.ModuleType("vllm.models.deepseek_v41.nvidia")
        stub_pkg_vllm.distributed = stub_dist
        stub_pkg_vllm.models = stub_pkg_models
        stub_pkg_models.deepseek_v41 = stub_pkg_ds41
        stub_pkg_ds41.nvidia = stub_pkg_nv
        stub_pkg_nv.model = stub_model_mod
        stub_pkg_nv.vl_model = stub_vl_mod

        mod_map = {
            "vllm": stub_pkg_vllm,
            "vllm.distributed": stub_dist,
            "vllm.models": stub_pkg_models,
            "vllm.models.deepseek_v41": stub_pkg_ds41,
            "vllm.models.deepseek_v41.nvidia": stub_pkg_nv,
            "vllm.models.deepseek_v41.nvidia.model": stub_model_mod,
            "vllm.models.deepseek_v41.nvidia.vl_model": stub_vl_mod,
        }
        saved = {k_m: sys.modules.get(k_m) for k_m in mod_map}
        try:
            sys.modules.update(mod_map)
            rp._patch_nvidia_models()

            moe = object.__new__(_StubDeepseekV4MoE)
            torch.nn.Module.__init__(moe)
            moe.gate = _CountingGate()
            moe.shared_experts = _CountingShared()
            moe.experts = Deepseek41ITQExperts(
                num_experts=E,
                top_k=k,
                hidden_size=D,
                moe_intermediate_size=I,
                gate=moe.gate,
                shared_experts=moe.shared_experts,
                reduce_results=True,
                tp_rank=0,
                tp_size=4,
            )
            moe.experts.itq_gate_up = _StubITQStage(2 * I)
            moe.experts.itq_down = _StubITQStage(D)

            x = torch.randn((3, D), dtype=torch.bfloat16)
            out = moe(x, input_ids=torch.tensor([1, 2, 3]))
            self.assertEqual(tuple(out.shape), (3, D))
            self.assertEqual(stock_forward_calls[0], 0)
            self.assertEqual(gate_calls[0], 1)
            self.assertEqual(shared_calls[0], 1)
            self.assertEqual(allreduce_calls[0], 1)
            self.assertFalse(moe.defers_finalize(3))
            moe.defer_finalize()
            # Verify runtime_patches passes `is_sequence_parallel=False` to DeepseekV4MLP!
            rp_src = (RUNTIME_SOURCE / "vllm_gguf_plugin" / "deepseek41" / "runtime_patches.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("is_sequence_parallel=False", rp_src)
        finally:
            for k_m, old in saved.items():
                if old is None:
                    sys.modules.pop(k_m, None)
                else:
                    sys.modules[k_m] = old

        # 14c. Defect #4: `ITQExpertStage._finish` zeroes `ids < 0` rows even when uninitialized VRAM holds NaN/Inf!
        from vllm_gguf_plugin.inkling import itq_moe as itq_moe_mod

        fake_stage = object.__new__(ITQExpertStage)
        fake_stage.m = 16
        fake_stage.block_out = 16
        fake_stage.per_expert_sv = False
        fake_stage._sv_kernel = torch.ones(16, dtype=torch.int8)
        fake_stage.pos = torch.ones((4, 16), dtype=torch.float32)
        fake_stage.pass_scale = None
        fake_stage.allow_negative_ids = True

        y_in = torch.tensor(
            [
                [1.0] * 16,
                [float("nan")] * 16,
                [float("inf")] * 16,
                [2.0] * 16,
            ],
            dtype=torch.float32,
        )
        ids_in = torch.tensor([[0, -1], [-1, 2]], dtype=torch.long)

        orig_lib = itq_moe_mod._lib
        orig_glue = itq_moe_mod._itq_glue
        orig_cur_stream = torch.cuda.current_stream
        try:
            class _FakeLib:
                def itq_post(self, y_ptr, sv_ptr, _a, _b, out_ptr, rc, m, _ld1, _ld2, _blk, _stream):
                    del sv_ptr, _a, _b, _ld1, _ld2, _blk, _stream
                    import ctypes

                    # Copy BF16-cast y_in directly into `out` buffer so NaN/Inf from uninit rows survive itq_post!
                    src = y_in[:rc].to(torch.bfloat16).contiguous()
                    ctypes.memmove(out_ptr, src.data_ptr(), src.numel() * 2)
                    return 0

            itq_moe_mod._lib = lambda _dev: _FakeLib()
            itq_moe_mod._itq_glue = lambda _dev: False
            torch.cuda.current_stream = lambda _dev=None: SimpleNamespace(cuda_stream=0)

            res = fake_stage._finish(y_in, ids_in, pass_index=None)
            self.assertTrue(bool(torch.isfinite(res).all()))
            self.assertTrue(torch.equal(res[0], torch.ones(16)))
            self.assertTrue(torch.equal(res[1], torch.zeros(16)))
            self.assertTrue(torch.equal(res[2], torch.zeros(16)))
            self.assertTrue(torch.equal(res[3], torch.full((16,), 2.0)))
        finally:
            itq_moe_mod._lib = orig_lib
            itq_moe_mod._itq_glue = orig_glue
            torch.cuda.current_stream = orig_cur_stream

        # 14d. Upstream vLLM #59203 backport: SM120 selects block_size=[64] on both DS4.1 backends
        # while preserving upstream block sizes on SM90/SM100 (and subclass inheritance!).
        cap_family = [120]

        class _FakePlatform:
            @staticmethod
            def is_device_capability_family(fam: int) -> bool:
                return cap_family[0] == fam

        stub_plat_mod = types.ModuleType("vllm.platforms")
        stub_plat_mod.current_platform = _FakePlatform()

        class _StubIdxBackend:
            @staticmethod
            def get_supported_kernel_block_sizes(kv_cache_spec=None):
                del kv_cache_spec
                return [64 if stub_plat_mod.current_platform.is_device_capability_family(90) else 128]

        class _StubSparseIdxBackend(_StubIdxBackend):
            pass

        class _StubFIBackend:
            @staticmethod
            def get_supported_kernel_block_sizes(kv_cache_spec=None):
                del kv_cache_spec
                return [128]

        stub_idx_mod = types.ModuleType("vllm.v1.attention.backends.mla.indexer")
        stub_idx_mod.DeepseekV41IndexerBackend = _StubIdxBackend
        stub_fi_mod = types.ModuleType("vllm.models.deepseek_v41.nvidia.flashinfer_sparse")
        stub_fi_mod.DeepseekV4FlashInferMLASparseBackend = _StubFIBackend

        bs_mods = {
            "vllm": types.ModuleType("vllm"),
            "vllm.platforms": stub_plat_mod,
            "vllm.v1": types.ModuleType("vllm.v1"),
            "vllm.v1.attention": types.ModuleType("vllm.v1.attention"),
            "vllm.v1.attention.backends": types.ModuleType("vllm.v1.attention.backends"),
            "vllm.v1.attention.backends.mla": types.ModuleType("vllm.v1.attention.backends.mla"),
            "vllm.v1.attention.backends.mla.indexer": stub_idx_mod,
            "vllm.models": types.ModuleType("vllm.models"),
            "vllm.models.deepseek_v41": types.ModuleType("vllm.models.deepseek_v41"),
            "vllm.models.deepseek_v41.nvidia": types.ModuleType("vllm.models.deepseek_v41.nvidia"),
            "vllm.models.deepseek_v41.nvidia.flashinfer_sparse": stub_fi_mod,
        }
        bs_mods["vllm"].platforms = stub_plat_mod
        bs_mods["vllm"].v1 = bs_mods["vllm.v1"]
        bs_mods["vllm.v1"].attention = bs_mods["vllm.v1.attention"]
        bs_mods["vllm.v1.attention"].backends = bs_mods["vllm.v1.attention.backends"]
        bs_mods["vllm.v1.attention.backends"].mla = bs_mods["vllm.v1.attention.backends.mla"]
        bs_mods["vllm.v1.attention.backends.mla"].indexer = stub_idx_mod
        bs_mods["vllm"].models = bs_mods["vllm.models"]
        bs_mods["vllm.models"].deepseek_v41 = bs_mods["vllm.models.deepseek_v41"]
        bs_mods["vllm.models.deepseek_v41"].nvidia = bs_mods["vllm.models.deepseek_v41.nvidia"]
        bs_mods["vllm.models.deepseek_v41.nvidia"].flashinfer_sparse = stub_fi_mod

        saved_bs = {k_m: sys.modules.get(k_m) for k_m in bs_mods}
        try:
            sys.modules.update(bs_mods)
            rp._patch_sm120_block_sizes()
            # Idempotent re-invocation
            rp._patch_sm120_block_sizes()

            # SM120 -> [64] on both backends AND DeepseekV41SparseIndexerBackend subclass!
            cap_family[0] = 120
            self.assertEqual(_StubIdxBackend.get_supported_kernel_block_sizes(), [64])
            self.assertEqual(_StubSparseIdxBackend.get_supported_kernel_block_sizes(), [64])
            self.assertEqual(_StubFIBackend.get_supported_kernel_block_sizes(), [64])

            # SM100 -> preserves upstream [128]
            cap_family[0] = 100
            self.assertEqual(_StubIdxBackend.get_supported_kernel_block_sizes(), [128])
            self.assertEqual(_StubFIBackend.get_supported_kernel_block_sizes(), [128])

            # SM90 -> preserves upstream [64] on indexer, [128] on flashinfer
            cap_family[0] = 90
            self.assertEqual(_StubIdxBackend.get_supported_kernel_block_sizes(), [64])
            self.assertEqual(_StubFIBackend.get_supported_kernel_block_sizes(), [128])
        finally:
            for k_m, old in saved_bs.items():
                if old is None:
                    sys.modules.pop(k_m, None)
                else:
                    sys.modules[k_m] = old

    # ------------------------------------------------------------------
    # 15. TP=4 Deepseek41GGUFExperts (mixed IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S,
    #     1x bytes, clamped SwiGLU=10.0, 1x gate/shared/all_reduce, NaN-safe -1)
    # ------------------------------------------------------------------
    def test_tp4_gguf_3d_experts_mixed_iq_quants_clamped_swiglu_and_nan_safety(self) -> None:
        import types
        from vllm_gguf_plugin.deepseek41 import runtime_patches as rp

        # `inkling/iq_cuda.py` imports `moe_triton` (which imports `triton` on GPU hosts);
        # stub `moe_triton` cleanly on CPU-only test environments so we verify the real `iq_cuda`.
        _moe_triton_key = "vllm_gguf_plugin.inkling.moe_triton"
        _iq_cuda_key = "vllm_gguf_plugin.inkling.iq_cuda"
        _saved_triton_mods = {
            _moe_triton_key: sys.modules.get(_moe_triton_key),
            _iq_cuda_key: sys.modules.get(_iq_cuda_key),
        }
        try:
            from vllm_gguf_plugin.inkling import iq_cuda
        except ModuleNotFoundError as exc:
            if exc.name != "triton":
                raise
            stub_mt = types.ModuleType(_moe_triton_key)
            for fn_name in (
                "grouped_moe_triton",
                "grouped_moe_triton_fp8",
                "grouped_moe_triton_fp8_blk128",
                "grouped_moe_triton_i8",
                "grouped_moe_triton_i8_blk128",
                "quantize_fp8_blk128",
                "quantize_fp8_rowwise",
                "quantize_i8_blk128",
                "quantize_i8_rowwise",
                "swiglu_and_quant_fp8_blk128",
                "swiglu_and_quant_fp8_row",
                "swiglu_and_quant_i8_blk128",
                "swiglu_and_quant_i8_row",
            ):
                setattr(stub_mt, fn_name, None)
            sys.modules[_moe_triton_key] = stub_mt
            sys.modules.pop(_iq_cuda_key, None)
            from vllm_gguf_plugin.inkling import iq_cuda

        try:
            self._run_tp4_gguf_3d_experts_test_body(rp, iq_cuda, types)
        finally:
            for km, old in _saved_triton_mods.items():
                if old is None:
                    sys.modules.pop(km, None)
                else:
                    sys.modules[km] = old

    def _run_tp4_gguf_3d_experts_test_body(self, rp, iq_cuda, types) -> None:

        # Verify Blackwell sm_120 `can_run_gguf_moe_cuda` passes for ALL target GGML expert types
        # at full DeepSeek-V4.1 dims (`hidden=5120`, `moe_inter=2304 = 9 * 256`)!
        for qname in (
            "IQ1_S",
            "IQ1_M",
            "IQ2_XXS",
            "IQ2_XS",
            "IQ2_S",
            "IQ3_XXS",
            "IQ3_S",
            "IQ4_NL",
            "IQ4_XS",
            "Q2_K",
            "Q3_K",
            "Q4_K",
            "Q5_K",
            "Q6_K",
            "Q8_0",
            "BF16",
        ):
            qid = int(getattr(gguf.GGMLQuantizationType, qname))
            self.assertTrue(iq_cuda.can_run_gguf_moe_cuda(qid, 5120), f"{qname} failed cols=5120")
            self.assertTrue(iq_cuda.can_run_gguf_moe_cuda(qid, 2304), f"{qname} failed cols=2304")
            # Confirm why stock TP=4 column-sharding (`2304 // 4 = 576`) fails on QK_K=256 types!
            if qname not in ("IQ4_NL", "Q8_0", "BF16"):
                self.assertFalse(iq_cuda.can_run_gguf_moe_cuda(qid, 576), f"{qname} unexpectedly accepted cols=576")

        def _synth_iq_3d(E: int, rows: int, cols: int, qtype: gguf.GGMLQuantizationType, seed: int) -> np.ndarray:
            bs, ts = gguf.GGML_QUANT_SIZES[qtype]
            assert cols % bs == 0
            n_blk = cols // bs
            rng_np = np.random.default_rng(seed)
            raw = rng_np.integers(0, 256, size=(E, rows, n_blk, ts), dtype=np.uint8)
            if qtype == gguf.GGMLQuantizationType.IQ1_M:
                sc = np.full((E, rows, n_blk, 4), 0x3400, dtype=np.uint16).view(np.uint8)
                raw[..., 48:56] = sc
            else:
                d_u8 = rng_np.uniform(0.01, 0.04, size=(E, rows, n_blk, 1)).astype(np.float16).view(np.uint8)
                raw[..., 0:2] = d_u8
            return np.ascontiguousarray(raw.reshape(E, rows, n_blk * ts))

        D, I, E, k, n_layers = 256, 256, 8, 2, 2
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            shard1 = tmp / "ds41-mixed-iq-00001-of-00002.gguf"
            shard2 = tmp / "ds41-mixed-iq-00002-of-00002.gguf"

            # Layer 0: mixed per-projection quant types (IQ1_S gate, IQ1_M up, IQ2_XXS down) -> SplitGGUFGateUp
            # Layer 1: matching gate/up (IQ2_XS/IQ2_XS) + IQ2_S down -> fused GGUF3DExpertStage!
            # Also split layer 0 across shard1 (gate) and shard2 (up, down) to verify cross-shard pairing!
            l0_gate = _synth_iq_3d(E, I, D, gguf.GGMLQuantizationType.IQ1_S, seed=101)
            l0_up = _synth_iq_3d(E, I, D, gguf.GGMLQuantizationType.IQ1_M, seed=102)
            l0_down = _synth_iq_3d(E, D, I, gguf.GGMLQuantizationType.IQ2_XXS, seed=103)
            l1_gate = _synth_iq_3d(E, I, D, gguf.GGMLQuantizationType.IQ2_XS, seed=201)
            l1_up = _synth_iq_3d(E, I, D, gguf.GGMLQuantizationType.IQ2_XS, seed=202)
            l1_down = _synth_iq_3d(E, D, I, gguf.GGMLQuantizationType.IQ2_S, seed=203)

            w1 = gguf.GGUFWriter(str(shard1), "deepseek41")
            w1.add_uint32("deepseek41.block_count", n_layers)
            w1.add_tensor("blk.0.ffn_gate_exps.weight", l0_gate, raw_dtype=gguf.GGMLQuantizationType.IQ1_S)
            w1.add_tensor("blk.1.ffn_gate_exps.weight", l1_gate, raw_dtype=gguf.GGMLQuantizationType.IQ2_XS)
            w1.write_header_to_file()
            w1.write_kv_data_to_file()
            w1.write_tensors_to_file()
            w1.close()

            w2 = gguf.GGUFWriter(str(shard2), "deepseek41")
            w2.add_uint32("deepseek41.block_count", n_layers)
            w2.add_tensor("blk.0.ffn_up_exps.weight", l0_up, raw_dtype=gguf.GGMLQuantizationType.IQ1_M)
            w2.add_tensor("blk.0.ffn_down_exps.weight", l0_down, raw_dtype=gguf.GGMLQuantizationType.IQ2_XXS)
            w2.add_tensor("blk.1.ffn_up_exps.weight", l1_up, raw_dtype=gguf.GGMLQuantizationType.IQ2_XS)
            w2.add_tensor("blk.1.ffn_down_exps.weight", l1_down, raw_dtype=gguf.GGMLQuantizationType.IQ2_S)
            w2.write_header_to_file()
            w2.write_kv_data_to_file()
            w2.write_tensors_to_file()
            w2.close()

            exact_l0_bytes = int(l0_gate.nbytes + l0_up.nbytes + l0_down.nbytes)
            exact_l1_bytes = int(l1_gate.nbytes + l1_up.nbytes + l1_down.nbytes)

            rng = torch.Generator().manual_seed(555)
            gate_w_by_l = [torch.randn((E, D), generator=rng) * 0.1 for _ in range(n_layers)]
            gate_b_by_l = [torch.linspace(-0.2, 0.2, E) for _ in range(n_layers)]
            shared_scale = 0.125

            class _DetGate(torch.nn.Module):
                def __init__(self, w: torch.Tensor, b: torch.Tensor):
                    super().__init__()
                    self.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
                    self.e_score_correction_bias = torch.nn.Parameter(b.clone(), requires_grad=False)
                    self.bias_vl = None

                def forward(self, inp):
                    return F.linear(inp.float(), self.weight.float()), None

            class _TP4SharedPartial(torch.nn.Module):
                def forward(self, inp):
                    # Each of 4 ranks contributes 1/4 so AllReduce sums to `inp * shared_scale`.
                    return (inp.float() * (shared_scale / 4.0)).to(inp.dtype)

            cfg = SimpleNamespace(
                num_hidden_layers=n_layers,
                hidden_size=D,
                moe_intermediate_size=I,
                n_routed_experts=E,
                num_experts_per_tok=k,
                swiglu_limit=10.0,
                routed_scaling_factor=1.5,
                deepseek41_has_gguf_moe=True,
                deepseek41_gguf_moe_layers=[0, 1],
            )

            rank_models = []
            bytes_l0_total = 0
            bytes_l1_total = 0
            for rank in range(4):
                layers_r = torch.nn.ModuleList()
                for il in range(n_layers):
                    gt = _DetGate(gate_w_by_l[il], gate_b_by_l[il])
                    sh = _TP4SharedPartial()
                    ex = Deepseek41GGUFExperts(
                        num_experts=E,
                        top_k=k,
                        hidden_size=D,
                        moe_intermediate_size=I,
                        swiglu_limit=10.0,
                        routed_scaling_factor=1.5,
                        gate=gt,
                        shared_experts=sh,
                        reduce_results=False,
                        tp_rank=rank,
                        tp_size=4,
                        prefix=f"model.layers.{il}.ffn.experts",
                    )
                    ffn = torch.nn.Module()
                    ffn.gate = gt
                    ffn.shared_experts = sh
                    ffn.experts = ex
                    lyr = torch.nn.Module()
                    lyr.ffn = ffn
                    layers_r.append(lyr)
                inner = torch.nn.Module()
                inner.layers = layers_r
                lm = torch.nn.Module()
                lm.model = inner
                lm.config = cfg
                lm.gguf_paths = [str(shard1), str(shard2)]

                n_g, n_c = load_deepseek41_gguf_experts(lm, device="cpu", tp_rank=rank, tp_size=4, strict=True)
                self.assertEqual((n_g, n_c), (2, 0))
                ex0 = lm.model.layers[0].ffn.experts
                ex1 = lm.model.layers[1].ffn.experts
                # Layer 0 has mixed gate/up quant types -> SplitGGUFGateUp
                self.assertIsInstance(ex0.gguf_gate_up, SplitGGUFGateUp)
                self.assertEqual(ex0.gguf_gate_up.gate.qtype_name, "IQ1_S")
                self.assertEqual(ex0.gguf_gate_up.up.qtype_name, "IQ1_M")
                self.assertEqual(ex0.gguf_down.qtype_name, "IQ2_XXS")
                # Layer 1 has matching gate/up quant types -> single fused GGUF3DExpertStage!
                self.assertIsInstance(ex1.gguf_gate_up, GGUF3DExpertStage)
                self.assertEqual(ex1.gguf_gate_up.qtype_name, "IQ2_XS")
                self.assertEqual(ex1.gguf_gate_up.rows, 2 * I)
                self.assertEqual(ex1.gguf_down.qtype_name, "IQ2_S")
                self.assertEqual((ex0.expert_start, ex0.expert_end, ex0.num_local_experts), (rank * 2, rank * 2 + 2, 2))
                self.assertEqual((ex1.expert_start, ex1.expert_end, ex1.num_local_experts), (rank * 2, rank * 2 + 2, 2))
                bytes_l0_total += ex0.local_expert_nbytes
                bytes_l1_total += ex1.local_expert_nbytes
                rank_models.append(lm)

            # (a) Exact 1x byte ownership across 4 TP ranks (zero 4x replication!)
            self.assertEqual(bytes_l0_total, exact_l0_bytes)
            self.assertEqual(bytes_l1_total, exact_l1_bytes)

            # (b) Exact numerical forward parity vs manual dequantized reference INCLUDING swiglu_limit=10.0!
            # Use large input magnitude so gate/up activations exceed ±10.0 and clamping is actively exercised!
            x_big = torch.randn((4, D), generator=torch.Generator().manual_seed(808), dtype=torch.bfloat16) * 8.0
            for il, (g_raw, g_qt, u_raw, u_qt, d_raw, d_qt) in enumerate(
                [
                    (
                        l0_gate,
                        gguf.GGMLQuantizationType.IQ1_S,
                        l0_up,
                        gguf.GGMLQuantizationType.IQ1_M,
                        l0_down,
                        gguf.GGMLQuantizationType.IQ2_XXS,
                    ),
                    (
                        l1_gate,
                        gguf.GGMLQuantizationType.IQ2_XS,
                        l1_up,
                        gguf.GGMLQuantizationType.IQ2_XS,
                        l1_down,
                        gguf.GGMLQuantizationType.IQ2_S,
                    ),
                ]
            ):
                tp4_out = sum(
                    m.model.layers[il].ffn.experts.forward_local_partial(x_big).float() for m in rank_models
                )
                # Manual reference from raw GGUF bytes
                wg = torch.from_numpy(np.ascontiguousarray(gguf.quants.dequantize(g_raw, g_qt), dtype=np.float32)).reshape(E, I, D)
                wu = torch.from_numpy(np.ascontiguousarray(gguf.quants.dequantize(u_raw, u_qt), dtype=np.float32)).reshape(E, I, D)
                wd = torch.from_numpy(np.ascontiguousarray(gguf.quants.dequantize(d_raw, d_qt), dtype=np.float32)).reshape(E, D, I)
                logits = F.linear(x_big.float(), gate_w_by_l[il].float())
                scores = F.softplus(logits).sqrt()
                topk_ids = (scores + gate_b_by_l[il]).topk(k, dim=-1).indices
                topk_w = scores.gather(1, topk_ids)
                topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * 1.5

                ref_clamped = torch.zeros((4, D), dtype=torch.float32)
                ref_unclamped = torch.zeros((4, D), dtype=torch.float32)
                max_pre_act = 0.0
                for ti in range(4):
                    xf = x_big[ti : ti + 1].float()
                    for si in range(k):
                        ei = int(topk_ids[ti, si].item())
                        g_val = xf @ wg[ei].t()
                        u_val = xf @ wu[ei].t()
                        max_pre_act = max(max_pre_act, float(g_val.abs().max().item()), float(u_val.abs().max().item()))
                        act_c = clamped_swiglu(g_val, u_val, limit=10.0).to(torch.bfloat16).float()
                        act_u = (F.silu(g_val) * u_val).to(torch.bfloat16).float()
                        ref_clamped[ti] += topk_w[ti, si] * (act_c @ wd[ei].t()).squeeze(0)
                        ref_unclamped[ti] += topk_w[ti, si] * (act_u @ wd[ei].t()).squeeze(0)
                ref_clamped += x_big.float() * shared_scale
                ref_unclamped += x_big.float() * shared_scale

                # Ensure test actually triggered >10.0 clamping so unclamped bug would be caught!
                self.assertGreater(max_pre_act, 15.0, f"Layer {il} test input did not trigger swiglu_limit=10.0!")
                rel_clamped = float((tp4_out - ref_clamped).abs().max().item()) / max(
                    float(ref_clamped.abs().max().item()), 1e-6
                )
                rel_unclamped = float((tp4_out - ref_unclamped).abs().max().item()) / max(
                    float(ref_unclamped.abs().max().item()), 1e-6
                )
                self.assertLess(rel_clamped, 2e-2, f"Layer {il} TP=4 clamped parity failed: rel={rel_clamped}")
                self.assertGreater(rel_unclamped, 0.25, f"Layer {il} failed to enforce swiglu_limit=10.0!")

            # (c) Patched DeepseekV4MoE.forward delegates cleanly to Deepseek41GGUFExperts:
            #     1x gate, 1x shared_experts, 1x all_reduce, 0 stock forward, get_expert_mapping == []!
            counts = {"gate": 0, "shared": 0, "allreduce": 0, "stock": 0}

            class _CntGate(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.weight = torch.nn.Parameter(gate_w_by_l[0].clone(), requires_grad=False)
                    self.e_score_correction_bias = torch.nn.Parameter(gate_b_by_l[0].clone(), requires_grad=False)
                    self.bias_vl = None

                def forward(self, inp):
                    counts["gate"] += 1
                    return F.linear(inp.float(), self.weight.float()), None

            class _CntShared(torch.nn.Module):
                def forward(self, inp):
                    counts["shared"] += 1
                    return inp * 0.25

            class _StubMoE(torch.nn.Module):
                def forward(self, hidden_states, input_ids=None, mega_gate_metadata=None):
                    counts["stock"] += 1
                    raise AssertionError("Stock DeepseekV4MoE.forward must NOT run for Deepseek41GGUFExperts!")

                def defer_finalize(self):
                    raise AssertionError("Stock defer_finalize must NOT run for Deepseek41GGUFExperts!")

                def defers_finalize(self, num_tokens: int) -> bool:
                    return True

            class _StubModel:
                def __init__(self, ffn_layer):
                    self.start_layer = 0
                    self.end_layer = 1
                    self.layers = [SimpleNamespace(ffn=ffn_layer)]

                def get_expert_mapping(self):
                    return [("should_not_be_returned",)]

            stub_dist = types.ModuleType("vllm.distributed")

            def _cnt_ar(t: torch.Tensor) -> torch.Tensor:
                counts["allreduce"] += 1
                return t

            stub_dist.tensor_model_parallel_all_reduce = _cnt_ar
            stub_dist.get_tensor_model_parallel_rank = lambda: 0
            stub_dist.get_tensor_model_parallel_world_size = lambda: 4

            stub_model_mod = types.ModuleType("vllm.models.deepseek_v41.nvidia.model")
            stub_model_mod._make_deepseek_v4_weights_mapper = lambda ed, lsn="weight_scale_inv": SimpleNamespace(
                orig_to_new_prefix={"layers.": "model.layers."},
                orig_to_new_suffix={"head.weight": "lm_head.weight"},
            )
            stub_model_mod.DeepseekV4MoE = _StubMoE
            stub_model_mod.DeepseekV4Model = _StubModel
            stub_model_mod.DeepseekV41LLMForCausalLM = type(
                "DeepseekV41LLMForCausalLM",
                (),
                {
                    "packed_modules_mapping": {"gate_up_proj": ["w1", "w3"]},
                    "__init__": lambda self, **kw: None,
                    "load_weights": lambda self, w: set(),
                },
            )
            stub_vl_mod = types.ModuleType("vllm.models.deepseek_v41.nvidia.vl_model")
            stub_vl_mod._make_deepseek_v4_vl_weights_mapper = lambda ed, lsn: SimpleNamespace(
                orig_to_new_prefix={"layers.": "language_model.model.layers."},
                orig_to_new_suffix={"head.weight": "language_model.lm_head.weight"},
            )
            stub_vl_mod.DeepseekV41ForCausalLM = type("DeepseekV41ForCausalLM", (), {})

            stub_pkg_vllm = types.ModuleType("vllm")
            stub_pkg_models = types.ModuleType("vllm.models")
            stub_pkg_ds41 = types.ModuleType("vllm.models.deepseek_v41")
            stub_pkg_nv = types.ModuleType("vllm.models.deepseek_v41.nvidia")
            stub_pkg_vllm.distributed = stub_dist
            stub_pkg_vllm.models = stub_pkg_models
            stub_pkg_models.deepseek_v41 = stub_pkg_ds41
            stub_pkg_ds41.nvidia = stub_pkg_nv
            stub_pkg_nv.model = stub_model_mod
            stub_pkg_nv.vl_model = stub_vl_mod
            mod_map = {
                "vllm": stub_pkg_vllm,
                "vllm.distributed": stub_dist,
                "vllm.models": stub_pkg_models,
                "vllm.models.deepseek_v41": stub_pkg_ds41,
                "vllm.models.deepseek_v41.nvidia": stub_pkg_nv,
                "vllm.models.deepseek_v41.nvidia.model": stub_model_mod,
                "vllm.models.deepseek_v41.nvidia.vl_model": stub_vl_mod,
            }
            saved = {km: sys.modules.get(km) for km in mod_map}
            try:
                sys.modules.update(mod_map)
                rp._patch_nvidia_models()
                moe = object.__new__(_StubMoE)
                torch.nn.Module.__init__(moe)
                moe.gate = _CntGate()
                moe.shared_experts = _CntShared()
                moe.experts = Deepseek41GGUFExperts(
                    num_experts=E,
                    top_k=k,
                    hidden_size=D,
                    moe_intermediate_size=I,
                    swiglu_limit=10.0,
                    routed_scaling_factor=1.5,
                    gate=moe.gate,
                    shared_experts=moe.shared_experts,
                    reduce_results=True,
                    tp_rank=0,
                    tp_size=4,
                )
                moe.experts.gguf_gate_up = rank_models[0].model.layers[0].ffn.experts.gguf_gate_up
                moe.experts.gguf_down = rank_models[0].model.layers[0].ffn.experts.gguf_down

                out_moe = moe(x_big[:2], input_ids=torch.tensor([1, 2]))
                self.assertEqual(tuple(out_moe.shape), (2, D))
                self.assertEqual(counts, {"gate": 1, "shared": 1, "allreduce": 1, "stock": 0})
                self.assertFalse(moe.defers_finalize(2))
                moe.defer_finalize()
                stub_mdl = object.__new__(_StubModel)
                stub_mdl.start_layer = 0
                stub_mdl.end_layer = 1
                stub_mdl.layers = [SimpleNamespace(ffn=moe)]
                self.assertEqual(stub_mdl.get_expert_mapping(), [])
            finally:
                for km, old in saved.items():
                    if old is None:
                        sys.modules.pop(km, None)
                    else:
                        sys.modules[km] = old

            # (d) Zero NaN/Inf on `ids < 0` even when a stage returns poisoned NaN/Inf on skipped rows!
            clean_ex = rank_models[0].model.layers[0].ffn.experts
            clean_partial = clean_ex.forward_local_partial(x_big)

            class _PoisonedStage:
                def __init__(self, inner_stage):
                    self.inner = inner_stage

                def run(self, x, ids, shared):
                    res = self.inner.run(x, ids, shared=shared).clone()
                    neg = (ids.reshape(-1) < 0)
                    if bool(neg.any().item()):
                        res[neg] = float("nan")
                        neg_idx = torch.nonzero(neg, as_tuple=False).squeeze(-1)
                        res[neg_idx[0]] = float("inf")
                    return res

            poison_ex = Deepseek41GGUFExperts(
                num_experts=E,
                top_k=k,
                hidden_size=D,
                moe_intermediate_size=I,
                swiglu_limit=10.0,
                routed_scaling_factor=1.5,
                gate=clean_ex._gate_ref,
                shared_experts=clean_ex._shared_ref,
                reduce_results=False,
                tp_rank=0,
                tp_size=4,
            )
            poison_ex.gguf_gate_up = _PoisonedStage(clean_ex.gguf_gate_up)
            poison_ex.gguf_down = _PoisonedStage(clean_ex.gguf_down)
            poison_partial = poison_ex.forward_local_partial(x_big)
            self.assertTrue(bool(torch.isfinite(poison_partial).all()), "NaN/Inf leaked from ids < 0 slots!")
            self.assertTrue(torch.equal(poison_partial, clean_partial))

            # Verify GGUF3DExpertStage.run CUDA path pre-zeros `out` when `allow_negative_ids=True`
            # and passes exact args to `iq_cuda.run_iq_moe_cuda`!
            stage_cuda_test = GGUF3DExpertStage(
                int(gguf.GGMLQuantizationType.IQ1_S),
                torch.from_numpy(l0_gate[:2]),
                I,
                D,
                device="cpu",
                allow_negative_ids=True,
            )
            captured_cuda_calls: list[dict] = []
            orig_run_iq = iq_cuda.run_iq_moe_cuda

            def _fake_run_iq_moe_cuda(x, w, ids, qt, rows, cols, shared, out=None):
                captured_cuda_calls.append(
                    {
                        "qt": qt,
                        "rows": rows,
                        "cols": cols,
                        "shared": shared,
                        "out_is_zero": out is not None and bool((out == 0).all().item()),
                        "out_shape": tuple(out.shape) if out is not None else None,
                    }
                )
                return out if out is not None else torch.zeros((ids.numel(), rows), dtype=torch.float32)

            class _FakeCudaTensor(torch.Tensor):
                @property
                def is_cuda(self):
                    return True

            try:
                iq_cuda.run_iq_moe_cuda = _fake_run_iq_moe_cuda
                stage_cuda_test._can_iq_cuda = True
                stage_cuda_test.data = stage_cuda_test.data.as_subclass(_FakeCudaTensor)
                x_fake_cuda = x_big[:2].as_subclass(_FakeCudaTensor)
                ids_neg = torch.tensor([[0, -1], [-1, 1]], dtype=torch.long)
                out_c = stage_cuda_test.run(x_fake_cuda, ids_neg, shared=True)
                self.assertEqual(len(captured_cuda_calls), 1)
                self.assertEqual(captured_cuda_calls[0]["qt"], int(gguf.GGMLQuantizationType.IQ1_S))
                self.assertEqual(captured_cuda_calls[0]["rows"], I)
                self.assertEqual(captured_cuda_calls[0]["cols"], D)
                self.assertTrue(captured_cuda_calls[0]["shared"])
                self.assertTrue(captured_cuda_calls[0]["out_is_zero"])
                self.assertEqual(captured_cuda_calls[0]["out_shape"], (4, I))
                self.assertTrue(bool(torch.isfinite(out_c).all()))
            finally:
                iq_cuda.run_iq_moe_cuda = orig_run_iq

    # ------------------------------------------------------------------
    # 16. Unsloth UD-IQ1_* hardening: missing deepseek41.vocab_size, native shard-5 Engram
    #     (no env var), quantized token_embd -> CPU BF16, & QK_K=256 ffn_down_shexp TP=4 fallback
    # ------------------------------------------------------------------
    def test_unsloth_ud_iq1_hardening_missing_vocab_native_shard5_quant_embed_and_shexp_tp4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Use D=512, I=512 so Q6_K (QK_K=256) is valid globally (512 % 256 == 0)
            # while under TP=4 `ffn_down_shexp` has `512 // 4 = 128`, `128 % 256 != 0`!
            D, I, V, E, top_k, n_layers = 512, 512, 32, 4, 2, 2
            compress_ratios = [0, 4]
            kv_sources = [1]
            idx_sources = [1]
            engram_layers = [1]
            engram_head_dim = 32
            n_cols = 6
            primes_flat = [11, 13, 17, 19, 23, 29]
            offs_flat = []
            acc = 0
            for p_val in primes_flat:
                offs_flat.append(acc)
                acc += p_val
            total_engram_rows = acc
            mults_flat = [11, 23, 37, 53]
            token_map = list(range(V))

            shard1 = tmp / "DeepSeek-V4.1-UD-IQ1_S-00001-of-00003.gguf"
            shard2 = tmp / "DeepSeek-V4.1-UD-IQ1_S-00002-of-00003.gguf"
            shard3 = tmp / "DeepSeek-V4.1-UD-IQ1_S-00003-of-00003.gguf"
            ext_engram = tmp / "external-engram-IQ4_NL.gguf"
            rng = torch.Generator().manual_seed(919)

            # Shard 1: OMITS `deepseek41.vocab_size` (like Unsloth!), quantizes `token_embd.weight` to Q8_0,
            # and quantizes `ffn_{gate,up,down}_shexp.weight` to Q6_K (QK_K=256)!
            w1 = gguf.GGUFWriter(str(shard1), "deepseek41")
            _write_ds41_common_kv(
                w1,
                num_layers=n_layers,
                hidden_size=D,
                moe_inter=I,
                vocab_size=V,
                n_experts=E,
                top_k=top_k,
                compress_ratios=compress_ratios,
                kv_sources=kv_sources,
                index_sources=idx_sources,
                engram_layers=engram_layers,
                engram_head_dim=engram_head_dim,
                engram_primes_flat=primes_flat,
                engram_offsets_flat=offs_flat,
                engram_multipliers_flat=mults_flat,
                engram_token_map=token_map,
            )
            # Remove `deepseek41.vocab_size` to mirror Unsloth UD-IQ1_S metadata!
            w1.kv_data[0].pop("deepseek41.vocab_size", None)
            embed_f32 = torch.randn((V, D), generator=rng) * 0.05
            embed_q8 = gguf.quants.quantize(embed_f32.numpy(), gguf.GGMLQuantizationType.Q8_0)
            w1.add_tensor("token_embd.weight", embed_q8, raw_dtype=gguf.GGMLQuantizationType.Q8_0)

            def _add_unsloth_layer(writer: gguf.GGUFWriter, il: int) -> None:
                p = f"blk.{il}."
                _add_f32(writer, p + "attn_norm.weight", torch.ones(D))
                _add_f32(writer, p + "attn_sinks.weight", torch.zeros(4))
                _add_quant(writer, p + "attn_q_a.weight", torch.randn((32, D), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
                _add_f32(writer, p + "attn_q_a_norm.weight", torch.ones(32))
                _add_quant(writer, p + "attn_q_b.weight", torch.randn((128, 32), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
                _add_quant(writer, p + "attn_kv.weight", torch.randn((32, D), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
                _add_f32(writer, p + "attn_kv_a_norm.weight", torch.ones(32))
                _add_quant(writer, p + "attn_output_a.weight", torch.randn((64, 128), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
                _add_quant(writer, p + "attn_output_b.weight", torch.randn((D, 64), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
                for hc_name in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
                    shp = (6, 4) if hc_name.endswith("base") else ((4, D) if hc_name.endswith("fn") else (3,))
                    _add_f32(writer, p + hc_name + ".weight", torch.ones(shp))
                _add_f32(writer, p + "ffn_norm.weight", torch.ones(D))
                _add_f32(writer, p + "ffn_gate_inp.weight", torch.randn((E, D), generator=rng) * 0.05)
                _add_f32(writer, p + "exp_probs_b.bias", torch.zeros(E))
                # Shared experts in Q6_K (QK_K=256!)
                _add_quant(writer, p + "ffn_gate_shexp.weight", torch.randn((I, D), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q6_K)
                _add_quant(writer, p + "ffn_up_shexp.weight", torch.randn((I, D), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q6_K)
                _add_quant(writer, p + "ffn_down_shexp.weight", torch.randn((D, I), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q6_K)
                # Routed 3D experts
                _add_quant(writer, p + "ffn_gate_exps.weight", torch.randn((E, I, D), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
                _add_quant(writer, p + "ffn_up_exps.weight", torch.randn((E, I, D), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
                _add_quant(writer, p + "ffn_down_exps.weight", torch.randn((E, D, I), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
                if il in kv_sources:
                    _add_f32(writer, p + "attn_compressor_kv.weight", torch.randn((32, 32 * compress_ratios[il]), generator=rng) * 0.02)
                    _add_f32(writer, p + "attn_compressor_norm.weight", torch.ones(32))
                    _add_f32(writer, p + "attn_compressor_gate.weight", torch.randn((compress_ratios[il], 32), generator=rng) * 0.02)
                    _add_f32(writer, p + "indexer.attn_k.weight", torch.randn((16, D), generator=rng) * 0.02)
                    _add_f32(writer, p + "indexer.k_norm.weight", torch.ones(16))
                if il in idx_sources:
                    _add_quant(writer, p + "indexer.attn_q_b.weight", torch.randn((64, 32), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
                    _add_f32(writer, p + "indexer.proj.weight", torch.randn((4, D), generator=rng) * 0.02)
                if il in engram_layers:
                    _add_quant(writer, p + "engram_kv.weight", torch.randn((5 * D, engram_head_dim * n_cols), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q8_0)
                    _add_f32(writer, p + "engram_gate.weight", torch.ones(D))

            _add_unsloth_layer(w1, 0)
            w1.write_header_to_file()
            w1.write_kv_data_to_file()
            w1.write_tensors_to_file()
            w1.close()

            w2 = gguf.GGUFWriter(str(shard2), "deepseek41")
            _add_unsloth_layer(w2, 1)
            _add_f32(w2, "output_norm.weight", torch.ones(D))
            _add_quant(w2, "output.weight", torch.randn((V, D), generator=rng) * 0.02, gguf.GGMLQuantizationType.Q6_K)
            w2.write_header_to_file()
            w2.write_kv_data_to_file()
            w2.write_tensors_to_file()
            w2.close()

            # Shard 3: native shard-5-style `per_layer_token_embd.weight` (`IQ4_NL`)
            iq4_native = _pack_synthetic_iq4_nl(total_engram_rows, engram_head_dim, seed=313)
            w3 = gguf.GGUFWriter(str(shard3), "deepseek41")
            w3.add_tensor("per_layer_token_embd.weight", iq4_native, raw_dtype=gguf.GGMLQuantizationType.IQ4_NL)
            w3.write_header_to_file()
            w3.write_kv_data_to_file()
            w3.write_tensors_to_file()
            w3.close()

            # External sidecar Engram file to confirm override works too
            iq4_ext = _pack_synthetic_iq4_nl(total_engram_rows, engram_head_dim, seed=414)
            we = gguf.GGUFWriter(str(ext_engram), "deepseek41")
            we.add_tensor("per_layer_token_embd.weight", iq4_ext, raw_dtype=gguf.GGMLQuantizationType.IQ4_NL)
            we.write_header_to_file()
            we.write_kv_data_to_file()
            we.write_tensors_to_file()
            we.close()

            old_env = os.environ.pop("KAILLM_DEEPSEEK41_ENGRAM", None)
            old_ple = os.environ.pop("KAILLM_QWEN4_PLE", None)
            try:
                # 16a. Native shard-5 Engram discovery (NO env var) + missing deepseek41.vocab_size!
                meta_dir = ds41_meta.prepare_deepseek41_metadata(shard1, cache_dir=tmp / "cache_native")
                self.assertIsNotNone(meta_dir)
                cfg_dict = json.loads((meta_dir / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(cfg_dict["vocab_size"], V)

                # TP=4: triggers Q6_K `ffn_down_shexp` dequant fallback (`512 // 4 = 128 % 256 != 0`)
                hf_cfg_tp4 = SimpleNamespace(**cfg_dict)
                mcfg_tp4 = SimpleNamespace(hf_config=hf_cfg_tp4, tensor_parallel_size=4)
                adp_tp4 = Deepseek41GGUFAdapter(hf_cfg_tp4)
                spec_tp4 = adp_tp4.prepare_loading(shard1, mcfg_tp4)

                # Native shard 3 mounted as 0 B VRAM Engram and excluded from active_shards!
                self.assertEqual(hf_cfg_tp4.deepseek41_engram_table["path"], str(shard3))
                self.assertEqual(spec_tp4.weights_source, [str(shard1), str(shard2)])
                self.assertNotIn(str(shard3), spec_tp4.weights_source)
                self.assertTrue(hf_cfg_tp4.deepseek41_has_gguf_moe)
                self.assertEqual(hf_cfg_tp4.deepseek41_gguf_moe_layers, [0, 1])

                # `ffn_down_shexp` marked unquantized & dequantized under TP=4, while `gate/up` stay quantized!
                for il in range(n_layers):
                    self.assertIn(f"layers.{il}.ffn.shared_experts.w2", spec_tp4.unquantized_modules)
                    self.assertIn(f"blk.{il}.ffn_down_shexp.weight", adp_tp4.dequant_names)
                    self.assertNotIn(f"blk.{il}.ffn_down_shexp.weight", spec_tp4.gguf_to_hf_name_map)
                    self.assertIn(f"blk.{il}.ffn_gate_shexp.weight", spec_tp4.gguf_to_hf_name_map)
                    self.assertIn(f"blk.{il}.ffn_up_shexp.weight", spec_tp4.gguf_to_hf_name_map)

                emitted_tp4 = dict(adp_tp4.prepare_weights(mcfg_tp4))
                # Quantized Q8_0 token_embd -> exact CPU BF16 `embed.weight`!
                self.assertIn("embed.weight", emitted_tp4)
                self.assertEqual(emitted_tp4["embed.weight"].dtype, torch.bfloat16)
                expected_emb_bf16 = torch.from_numpy(
                    np.ascontiguousarray(
                        gguf.quants.dequantize(embed_q8, gguf.GGMLQuantizationType.Q8_0), dtype=np.float32
                    ).reshape(V, D)
                ).to(torch.bfloat16)
                self.assertTrue(torch.equal(emitted_tp4["embed.weight"], expected_emb_bf16))
                # `shared_experts.w2` emitted as dense `.weight` (NOT `.qweight`); `w1`/`w3` stay `.qweight`!
                for il in range(n_layers):
                    self.assertIn(f"layers.{il}.ffn.shared_experts.w2.weight", emitted_tp4)
                    self.assertNotIn(f"layers.{il}.ffn.shared_experts.w2.qweight", emitted_tp4)
                    self.assertIn(f"layers.{il}.ffn.shared_experts.w1.qweight", emitted_tp4)
                    self.assertIn(f"layers.{il}.ffn.shared_experts.w3.qweight", emitted_tp4)
                # 3D experts excluded from weight iterator (loaded directly off memmap by Deepseek41GGUFExperts)
                self.assertFalse(any(".ffn.experts." in k for k in emitted_tp4))

                # 16b. Under TP=1 (`512 % 256 == 0`), `ffn_down_shexp` stays quantized (zero unnecessary dequant)!
                hf_cfg_tp1 = SimpleNamespace(**cfg_dict)
                mcfg_tp1 = SimpleNamespace(hf_config=hf_cfg_tp1, tensor_parallel_size=1)
                adp_tp1 = Deepseek41GGUFAdapter(hf_cfg_tp1)
                spec_tp1 = adp_tp1.prepare_loading(shard1, mcfg_tp1)
                for il in range(n_layers):
                    self.assertNotIn(f"layers.{il}.ffn.shared_experts.w2", spec_tp1.unquantized_modules)
                    self.assertIn(f"blk.{il}.ffn_down_shexp.weight", spec_tp1.gguf_to_hf_name_map)

                # 16c. External sidecar override (`KAILLM_DEEPSEEK41_ENGRAM`) cleanly replaces native shard 3!
                os.environ["KAILLM_DEEPSEEK41_ENGRAM"] = str(ext_engram)
                hf_cfg_ext = SimpleNamespace(**cfg_dict)
                adp_ext = Deepseek41GGUFAdapter(hf_cfg_ext)
                spec_ext = adp_ext.prepare_loading(shard1, SimpleNamespace(hf_config=hf_cfg_ext, tensor_parallel_size=4))
                self.assertEqual(hf_cfg_ext.deepseek41_engram_table["path"], str(ext_engram))
                self.assertEqual(spec_ext.weights_source, [str(shard1), str(shard2)])

                # 16d. DS4.1 serving defaults: enable_prefix_caching=True, max_num_batched_tokens=8192,
                #      and explicit CLI flags cleanly override both!
                fam = serving_defaults.inspect(shard1)
                self.assertTrue(fam.get("enable_prefix_caching"))
                self.assertEqual(fam.get("max_num_batched_tokens"), 8192)
                p = plugin_serve.parser()
                args_def = p.parse_args([str(shard1), "--dry-run"])
                cmd_def = plugin_serve.prepare_command(
                    args_def, {"environment": {}}, "/usr/bin/python3", family=fam
                )["command"]
                self.assertIn("--enable-prefix-caching", cmd_def)
                self.assertNotIn("--no-enable-prefix-caching", cmd_def)
                mbt_idx = cmd_def.index("--max-num-batched-tokens")
                self.assertEqual(cmd_def[mbt_idx + 1], "8192")

                args_ovr = p.parse_args(
                    [str(shard1), "--no-enable-prefix-caching", "--max-num-batched-tokens", "2048", "--dry-run"]
                )
                cmd_ovr = plugin_serve.prepare_command(
                    args_ovr, {"environment": {}}, "/usr/bin/python3", family=fam
                )["command"]
                self.assertIn("--no-enable-prefix-caching", cmd_ovr)
                self.assertNotIn("--enable-prefix-caching", cmd_ovr)
                mbt_idx_ovr = cmd_ovr.index("--max-num-batched-tokens")
                self.assertEqual(cmd_ovr[mbt_idx_ovr + 1], "2048")
            finally:
                if old_env is None:
                    os.environ.pop("KAILLM_DEEPSEEK41_ENGRAM", None)
                else:
                    os.environ["KAILLM_DEEPSEEK41_ENGRAM"] = old_env
                if old_ple is not None:
                    os.environ["KAILLM_QWEN4_PLE"] = old_ple


if __name__ == "__main__":
    unittest.main(verbosity=2)
