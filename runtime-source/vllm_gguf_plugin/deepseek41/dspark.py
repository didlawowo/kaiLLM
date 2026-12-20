# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 DSpark (`dflash` single-pass mHC) draft GGUF validation & config extraction.

Matches `llama-cpp-ds41/conversion/deepseek41.py:DeepseekV41DSparkModel` (`--dspark`):
  - `general.architecture == "dflash"` with `dflash.hyper_connection.single_pass == true`
  - Root tensors: `fc.weight`, `enc.output_norm.weight`, `output_norm.weight`,
    `markov_w1.weight`, `markov_w2.weight`, `conf_proj.weight` (F32)
  - Stage blocks `blk.0..{n_stage-1}`: CSA2 (compress ratio 0) + mHC + MoE (`dspark_n_routed_experts`)
  - Shares `token_embd.weight` and `output.weight` with the target `deepseek41` model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..qwen4_metadata import read_gguf_header_full

DSPARK_REQUIRED_ROOT_TENSORS = frozenset(
    (
        "fc.weight",
        "enc.output_norm.weight",
        "output_norm.weight",
        "markov_w1.weight",
        "markov_w2.weight",
        "conf_proj.weight",
    )
)

DSPARK_STAGE_TENSORS = frozenset(
    (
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
        "ffn_gate_inp.weight",
        "exp_probs_b.bias",
        "ffn_norm.weight",
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
    )
)


def validate_deepseek41_dspark_config(
    dspark_cfg: dict[str, Any],
    target_config: Any,
) -> dict[str, Any]:
    """Validate DSpark draft config compatibility against a target `deepseek41` config."""
    target_layers = int(getattr(target_config, "num_hidden_layers"))
    target_hidden = int(getattr(target_config, "hidden_size"))
    target_vocab = int(getattr(target_config, "vocab_size"))

    if int(dspark_cfg["hidden_size"]) != target_hidden:
        raise ValueError(
            f"DeepSeek-V4.1 DSpark hidden_size {dspark_cfg['hidden_size']} != target {target_hidden}"
        )
    if int(dspark_cfg["block_size"]) < 2:
        raise ValueError(f"DeepSeek-V4.1 DSpark block_size must be >= 2, got {dspark_cfg['block_size']}")
    taps = [int(x) for x in dspark_cfg["target_layers"]]
    if not taps or taps != sorted(set(taps)) or taps[0] < 0 or taps[-1] >= target_layers:
        raise ValueError(
            f"DeepSeek-V4.1 DSpark target_layers {taps} out of range for target num_hidden_layers={target_layers}"
        )
    noise_id = int(dspark_cfg["mask_token_id"])
    if not (0 <= noise_id < target_vocab):
        raise ValueError(f"DeepSeek-V4.1 DSpark mask_token_id {noise_id} out of range [0, {target_vocab})")
    ratios = [int(r) for r in dspark_cfg.get("compress_ratios", [])]
    if any(r != 0 for r in ratios):
        raise ValueError(f"DeepSeek-V4.1 DSpark draft layers must have compress_ratio == 0, got {ratios}")
    if not bool(dspark_cfg.get("hyper_connection_single_pass", False)):
        raise ValueError("DeepSeek-V4.1 DSpark requires dflash.hyper_connection.single_pass == true")
    return dspark_cfg


def parse_deepseek41_dspark_gguf(
    path: str | Path,
    target_config: Any | None = None,
) -> dict[str, Any]:
    """Parse & validate a standalone DeepSeek-V4.1 DSpark (`dflash`) GGUF header."""
    md, entries, _ = read_gguf_header_full(path)
    if md.get("general.architecture") != "dflash":
        raise ValueError(f"Expected dflash architecture for DSpark GGUF, got {md.get('general.architecture')!r}")
    if not bool(md.get("dflash.hyper_connection.single_pass", False)):
        raise ValueError("Not a DeepSeek-V4.1 DSpark GGUF (missing dflash.hyper_connection.single_pass=true)")

    tensor_names = {e["name"] for e in entries}
    missing_root = sorted(DSPARK_REQUIRED_ROOT_TENSORS - tensor_names)
    if missing_root:
        raise ValueError(f"DeepSeek-V4.1 DSpark GGUF missing root tensors: {missing_root}")

    n_stage = int(md["dflash.block_count"])
    for sid in range(n_stage):
        expected = {f"blk.{sid}.{suf}" for suf in DSPARK_STAGE_TENSORS}
        missing = sorted(expected - tensor_names)
        if missing:
            raise ValueError(f"DeepSeek-V4.1 DSpark stage {sid} missing tensors: {missing}")

    cfg = {
        "architecture": "dflash",
        "model_type": "deepseek_v41_dspark",
        "num_hidden_layers": n_stage,
        "hidden_size": int(md["dflash.embedding_length"]),
        "moe_intermediate_size": int(md["dflash.expert_feed_forward_length"]),
        "num_attention_heads": int(md["dflash.attention.head_count"]),
        "num_key_value_heads": int(md.get("dflash.attention.head_count_kv", 1)),
        "head_dim": int(md["dflash.attention.key_length"]),
        "qk_rope_head_dim": int(md["dflash.rope.dimension_count"]),
        "q_lora_rank": int(md["dflash.attention.q_lora_rank"]),
        "o_groups": int(md["dflash.attention.output_group_count"]),
        "o_lora_rank": int(md["dflash.attention.output_lora_rank"]),
        "sliding_window": int(md["dflash.attention.sliding_window"]),
        "n_routed_experts": int(md["dflash.expert_count"]),
        "num_experts_per_tok": int(md["dflash.expert_used_count"]),
        "n_shared_experts": int(md.get("dflash.expert_shared_count", 1)),
        "compress_ratios": [int(x) for x in md.get("dflash.attention.compress_ratios", [0] * n_stage)],
        "hc_mult": int(md["dflash.hyper_connection.count"]),
        "hc_sinkhorn_iters": int(md["dflash.hyper_connection.sinkhorn_iterations"]),
        "hc_eps": float(md["dflash.hyper_connection.epsilon"]),
        "hyper_connection_single_pass": True,
        "block_size": int(md["dflash.block_size"]),
        "target_layers": [int(x) for x in md["dflash.target_layers"]],
        "sample_from_anchor": bool(md.get("dflash.sample_from_anchor", True)),
        "has_confidence_head": bool(md.get("dflash.has_confidence_head", True)),
        "mask_token_id": int(md["tokenizer.ggml.mask_token_id"]),
    }
    if target_config is not None:
        validate_deepseek41_dspark_config(cfg, target_config)
    return cfg
