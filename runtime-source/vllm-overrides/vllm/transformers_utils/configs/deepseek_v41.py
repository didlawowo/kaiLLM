# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 (`deepseek41`) text config for kaiLLM GGUF / ITQ-MoE serving.

Field names follow `deepseek-ai/DeepSeek-V4.1-Flash` `config.json` and kaiLLM's
GGUF metadata converter (`vllm_gguf_plugin/deepseek41_metadata.py`). Supports
CSA2 + DSpark (including both 1017 `[0, 0, 2, ..., 1, ...]` and 1214 `[0, 4, 1, ...]`
compress ratios), single-pass mHC Hyper-Connections, host-RAM concatenated Engram,
and CPU-pinned BF16 `token_embd.weight`.
"""

from __future__ import annotations

from typing import Any

from transformers.configuration_utils import PretrainedConfig

DEFAULTS: dict[str, Any] = dict(
    vocab_size=129280,
    hidden_size=5120,
    intermediate_size=2304,
    moe_intermediate_size=2304,
    num_hidden_layers=40,
    num_attention_heads=64,
    num_key_value_heads=1,
    head_dim=512,
    qk_rope_head_dim=64,
    q_lora_rank=1280,
    o_lora_rank=1024,
    o_groups=8,
    hidden_act="silu",
    swiglu_limit=10.0,
    swiglu_clamp_exp=None,
    swiglu_clamp_shexp=None,
    rms_norm_eps=1e-20,
    attention_bias=False,
    attention_dropout=0.0,
    initializer_range=0.02,
    use_cache=True,
    max_position_embeddings=1048576,
    rope_theta=10000.0,
    rope_scaling=None,
    leading_dense_block_count=0,
    n_routed_experts=384,
    n_shared_experts=1,
    num_experts_per_tok=6,
    scoring_func="sqrtsoftplus",
    topk_method="noaux_tc",
    norm_topk_prob=True,
    routed_scaling_factor=1.5,
    sliding_window=128,
    compress_ratios=None,
    compress_rope_theta=160000.0,
    kv_source_layer_ids=None,
    index_source_layer_ids=None,
    kv_source_map=None,
    index_source_map=None,
    index_n_heads=32,
    index_head_dim=128,
    index_topk=512,
    candidate_source_layer_id=-1,
    candidate_topk_blocks=0,
    candidate_block_size=0,
    hc_mult=4,
    hc_sinkhorn_iters=20,
    hc_eps=1e-6,
    num_hash_layers=0,
    engram_layer_ids=None,
    engram_num_embeddings=None,
    engram_max_ngram_size=4,
    engram_vocab_size=16000000,
    engram_n_heads=8,
    engram_head_dim=256,
    engram_pad_token_id=2,
    engram_compressed_vocab_size=0,
    engram_layer_multipliers=None,
    engram_head_offsets=None,
    engram_head_vocab_sizes=None,
    num_nextn_predict_layers=0,
    dspark_block_size=5,
    dspark_noise_token_id=128799,
    dspark_target_layer_ids=None,
    dspark_markov_rank=256,
    dspark_n_routed_experts=128,
    dspark_num_experts_per_tok=3,
    cpu_pinned_token_embd=True,
)


class DeepseekV41Config(PretrainedConfig):
    model_type = "deepseek_v41"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        tie_word_embeddings: bool = False,
        bos_token_id: int | None = 0,
        eos_token_id: int | None = 1,
        pad_token_id: int | None = 2,
        vision_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        text = dict(kwargs.pop("text_config", None) or {})
        vision = dict(vision_config or {})
        rope_scaling_from_text = text.pop("rope_scaling", None)
        values = {**DEFAULTS, **text, **{k: v for k, v in kwargs.items() if k in DEFAULTS}}
        if rope_scaling_from_text is not None and values.get("rope_scaling") is None:
            values["rope_scaling"] = rope_scaling_from_text
        rest = {k: v for k, v in kwargs.items() if k not in DEFAULTS}
        n = int(values["num_hidden_layers"])
        if values["compress_ratios"] is None:
            values["compress_ratios"] = [0] * n
        else:
            values["compress_ratios"] = [int(r) for r in values["compress_ratios"]]
        if values["kv_source_layer_ids"] is None:
            values["kv_source_layer_ids"] = []
        else:
            values["kv_source_layer_ids"] = [int(x) for x in values["kv_source_layer_ids"]]
        if values["index_source_layer_ids"] is None:
            values["index_source_layer_ids"] = []
        else:
            values["index_source_layer_ids"] = [int(x) for x in values["index_source_layer_ids"]]
        if values["engram_layer_ids"] is None:
            values["engram_layer_ids"] = []
        else:
            values["engram_layer_ids"] = [int(x) for x in values["engram_layer_ids"]]
        if values["dspark_target_layer_ids"] is None:
            values["dspark_target_layer_ids"] = []
        else:
            values["dspark_target_layer_ids"] = [int(x) for x in values["dspark_target_layer_ids"]]
        rope_scaling = values.pop("rope_scaling", None)
        for k, v in values.items():
            if k == "model_type":
                continue
            if isinstance(getattr(type(self), k, None), property):
                continue
            setattr(self, k, v)
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **rest,
        )
        # Preserve rope_scaling across both Transformers v4 (plain attribute) and v5 (rope_parameters property).
        if rope_scaling is not None:
            if isinstance(getattr(type(self), "rope_scaling", None), property):
                self.rope_parameters = rope_scaling
            else:
                self.rope_scaling = rope_scaling
        elif not hasattr(self, "rope_scaling"):
            self.rope_scaling = None

        quant_cfg = getattr(self, "quantization_config", None) or {}
        if not hasattr(self, "expert_dtype") and "expert_dtype" in quant_cfg:
            self.expert_dtype = quant_cfg["expert_dtype"]

        # Flat vision defaults matching vLLM 0.34.0's DeepseekV41ForCausalLM wrapper.
        self.vision_n_layers = vision.get("num_hidden_layers", 0)
        self.vision_dim = vision.get("hidden_size", 1024)
        self.vision_n_heads = vision.get("num_attention_heads", 16)
        self.vision_inter_dim = vision.get("intermediate_size", 2816)
        self.vision_patch_size = vision.get("patch_size", 14)
        self.vision_rope_theta = vision.get("rope_theta", 10000.0)
        self.vision_downsample_ratio = vision.get("downsample_ratio", 3)
        self.vision_max_n_token = vision.get("max_image_tokens", 1024)
        self.vision_min_pixels = vision.get("min_pixels", 295936)
        self.vision_max_wh_ratio = vision.get("max_wh_ratio")

    def compress_ratio_for(self, layer_idx: int) -> int:
        return int(self.compress_ratios[layer_idx])

    def is_kv_source(self, layer_idx: int) -> bool:
        return int(layer_idx) in self.kv_source_layer_ids

    def is_index_source(self, layer_idx: int) -> bool:
        return int(layer_idx) in self.index_source_layer_ids

    def has_compressor_gate(self, layer_idx: int) -> bool:
        return self.is_kv_source(layer_idx) and self.compress_ratio_for(layer_idx) > 1

    def is_engram_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self.engram_layer_ids

    def engram_module_index(self, layer_idx: int) -> int:
        if int(layer_idx) not in self.engram_layer_ids:
            return -1
        return list(self.engram_layer_ids).index(int(layer_idx))


class DeepseekV41TextConfig(DeepseekV41Config):
    """Text-only config alias for `model_type == "deepseek_v41_text"`."""

    model_type = "deepseek_v41_text"


__all__ = ["DeepseekV41Config", "DeepseekV41TextConfig"]
