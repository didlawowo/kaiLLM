# SPDX-License-Identifier: Apache-2.0
"""Runtime hooks for vLLM `0.34.0`'s `deepseek_v41` model family (GGUF + Chimachima ITQ-MoE).

Keeps `vllm-overrides` untouched by applying minimal, idempotent patches at plugin
registration time:
1. Extends `_make_deepseek_v4_weights_mapper` / `_make_deepseek_v4_vl_weights_mapper` with
   `"head." -> "lm_head."` / `"language_model.lm_head."` so quantized `head.qweight` /
   `head.qweight_type` map cleanly alongside `head.weight`, and attaches class-level
   `packed_modules_mapping` + `hf_to_vllm_mapper` onto `DeepseekV41ForCausalLM`.
2. Passes `quant_config` to `ParallelLMHead` in `DeepseekV41LLMForCausalLM.__init__` when
   serving GGUF so quantized `output.weight` (`Q6_K`/`Q8_0`) loads natively.
3. Instantiates `CPUPinnedBF16Embedding` directly in `DeepseekV4Model.__init__` when
   `cpu_pinned_token_embd=True` (0 B VRAM allocated, registers CUDA UVA immediately after
   weight load, and downgrades `FULL*` cudagraph mode cleanly if UVA is unavailable).
4. Intercepts `Engram._create_embedding` when `config.deepseek41_engram_table` is set,
   replacing the 23.6 GiB/rank uninitialized FP8 buffer with zero-VRAM host-mmap
   `Deepseek41GGUFHostEngramEmbedding` (sharing the `IQ4_NL` sidecar OS page cache across
   ranks and downgrading `FULL*` cudagraph mode to `PIECEWISE`/`NONE` for eager breaks).
5. Replaces `DeepseekV4MoE.experts` with rank-local TP-sharded `Deepseek41ITQExperts` on
   Chimachima `itq-moe` layers OR `Deepseek41GGUFExperts` on Dondon / Unsloth 3D GGML layers
   (owning `[e_start, e_end)` = `E // tp_size` experts per rank — avoiding 4× expert
   replication across GPUs, preserving full `moe_intermediate_size = 2304 = 9 * 256` for all
   `QK_K=256` Blackwell CUDA kernels + `swiglu_limit=10.0`, and skipping unused
   `FusedMoEFactory` allocations!).
6. Guards `rope_quant_unsupported_reason` when `wo_a` has no `.weight`.
7. Backports upstream vLLM `#59203` SM120 block-size fix (`[64]` instead of `[128]` on
   `is_device_capability_family(120)`) for `DeepseekV41IndexerBackend` and
   `DeepseekV4FlashInferMLASparseBackend`, avoiding DeepGEMM `block_kv == 32 or 64`
   assertion failures on DS4.1 `compress_ratio=1` layers `20..39`.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from functools import wraps

import torch
from torch import nn

from .embedding import CPUPinnedBF16Embedding
from .engram import (
    Deepseek41GGUFHostEngramEmbedding,
    Deepseek41HostEngramTable,
    _resolve_layer_engram_layout,
)
from .moe import (
    Deepseek41GGUFExperts,
    Deepseek41ITQExperts,
    _Deepseek41ShardedExpertsBase,
    load_deepseek41_gguf_experts,
    load_deepseek41_itq_and_comp,
)

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)

_INSTALLED = False


def _is_gguf_quant_config(quant_config) -> bool:
    if quant_config is None:
        return False
    get_name = getattr(quant_config, "get_name", None)
    return callable(get_name) and get_name() == "gguf"


def _downgrade_cudagraph_mode_for_eager_breaks(vllm_config, reason: str) -> bool:
    """Switch FULL* cudagraph modes to PIECEWISE (or NONE) when eager breaks are required."""
    if vllm_config is None:
        return False
    comp = getattr(vllm_config, "compilation_config", None)
    mode = getattr(comp, "cudagraph_mode", None)
    if mode is None:
        return False
    has_full = (
        bool(mode.has_full_cudagraphs())
        if hasattr(mode, "has_full_cudagraphs")
        else "FULL" in getattr(mode, "name", str(mode)).upper()
    )
    if not has_full:
        return False
    try:
        from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled

        breakable = bool(is_breakable_cudagraph_enabled())
    except ImportError:
        breakable = os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH", "0") == "1"
    try:
        from vllm.config.compilation import CUDAGraphMode

        target = CUDAGraphMode.PIECEWISE if breakable else CUDAGraphMode.NONE
    except ImportError:
        target = "PIECEWISE" if breakable else "NONE"
    prev_name = getattr(mode, "name", str(mode))
    new_name = getattr(target, "name", str(target))
    comp.cudagraph_mode = target
    msg = (
        f"kaiLLM deepseek41: {reason}; switching cudagraph_mode "
        f"{prev_name} -> {new_name}"
    )
    print(msg, file=sys.stderr, flush=True)
    logger.info("%s", msg)
    return True


def _add_head_prefix_rule(mapper, target_prefix: str):
    """Replace `head.weight` suffix rule with idempotent `head.` -> `<target_prefix>` prefix rule.

    Removing `head.weight` from `orig_to_new_suffix` prevents double-rewriting scalar
    `head.weight` -> `lm_head.weight` -> `lm_lm_head.weight`, while mapping `head.weight`,
    `head.qweight`, and `head.qweight_type` uniformly via `orig_to_new_prefix`.
    """
    orig_prefix = dict(getattr(mapper, "orig_to_new_prefix", None) or {})
    orig_prefix["head."] = target_prefix
    mapper.orig_to_new_prefix = orig_prefix
    orig_suffix = getattr(mapper, "orig_to_new_suffix", None)
    if orig_suffix is not None and "head.weight" in orig_suffix:
        new_suffix = dict(orig_suffix)
        new_suffix.pop("head.weight", None)
        mapper.orig_to_new_suffix = new_suffix
    return mapper


def _patch_engram_embedding() -> None:
    from vllm.models.deepseek_v41.common import engram as engram_mod

    cls = engram_mod.Engram
    if getattr(cls, "_kaillm_gguf_patched", False):
        return
    orig_create = cls._create_embedding

    @wraps(orig_create)
    def _create_embedding(self, layout, layer_hash_index: int):
        from vllm.config import get_current_vllm_config

        vcfg = get_current_vllm_config()
        cfg = vcfg.model_config.hf_config
        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        table = Deepseek41HostEngramTable.from_config(text_cfg)
        if table is None:
            return orig_create(self, layout, layer_hash_index)

        layer_id = int(layout.layer_ids[layer_hash_index])
        offset, num_emb, head_sizes = _resolve_layer_engram_layout(
            text_cfg,
            tuple(int(x) for x in layout.layer_ids),
            layer_id,
            layer_hash_index,
        )
        host_emb = Deepseek41GGUFHostEngramEmbedding(
            table,
            num_embeddings=num_emb,
            dim=int(layout.head_dim),
            head_sizes=head_sizes,
            layer_row_offset=offset,
            layer_id=layer_id,
        )
        logger.info(
            "Initialized DeepSeek-V4.1 GGUF zero-VRAM host-mmap Engram layer %d: "
            "type=%s, layer_offset=%d, layer_rows=%d, dim=%d, tp=%d/%d (0 B VRAM)",
            layer_id,
            table.type,
            offset,
            num_emb,
            table.dim,
            host_emb.tp_rank,
            host_emb.tp_size,
        )
        return host_emb

    cls._create_embedding = _create_embedding
    cls._kaillm_gguf_patched = True


def _patch_o_proj_guard() -> None:
    try:
        from vllm.models.deepseek_v4.nvidia.ops import o_proj as o_proj_mod
    except ImportError:
        return
    if getattr(o_proj_mod, "_kaillm_gguf_patched", False):
        return
    orig_reason = o_proj_mod.rope_quant_unsupported_reason

    @wraps(orig_reason)
    def _guarded_reason(layer: nn.Module) -> str | None:
        if not hasattr(layer.wo_a, "weight"):
            return "RopeQuant needs an FP8 wo_a"
        return orig_reason(layer)

    o_proj_mod.rope_quant_unsupported_reason = _guarded_reason
    o_proj_mod._kaillm_gguf_patched = True


def _patch_sm120_block_sizes() -> None:
    """Backport upstream vLLM #59203: select block_size=64 on SM120 for DS4.1 ratio-1 layers."""
    from vllm.platforms import current_platform

    try:
        from vllm.v1.attention.backends.mla import indexer as idx_mod
    except ImportError:
        idx_mod = None
    if idx_mod is not None:
        idx_cls = getattr(idx_mod, "DeepseekV41IndexerBackend", None)
        if idx_cls is not None and not getattr(idx_cls, "_kaillm_sm120_bs_patched", False):
            orig_idx_bs = idx_cls.get_supported_kernel_block_sizes

            @staticmethod
            def _sm120_idx_block_sizes(kv_cache_spec=None):
                if current_platform.is_device_capability_family(120):
                    return [64]
                return orig_idx_bs(kv_cache_spec)

            idx_cls.get_supported_kernel_block_sizes = _sm120_idx_block_sizes
            idx_cls._kaillm_sm120_bs_patched = True

    try:
        from vllm.models.deepseek_v41.nvidia import flashinfer_sparse as fi_mod
    except ImportError:
        fi_mod = None
    if fi_mod is not None:
        fi_cls = getattr(fi_mod, "DeepseekV4FlashInferMLASparseBackend", None)
        if fi_cls is not None and not getattr(fi_cls, "_kaillm_sm120_bs_patched", False):
            orig_fi_bs = fi_cls.get_supported_kernel_block_sizes

            @staticmethod
            def _sm120_fi_block_sizes(kv_cache_spec=None):
                if current_platform.is_device_capability_family(120):
                    return [64]
                return orig_fi_bs(kv_cache_spec)

            fi_cls.get_supported_kernel_block_sizes = _sm120_fi_block_sizes
            fi_cls._kaillm_sm120_bs_patched = True


def _patch_nvidia_models() -> None:
    from vllm.models.deepseek_v41.nvidia import model as model_mod
    from vllm.models.deepseek_v41.nvidia import vl_model as vl_mod

    if not getattr(model_mod, "_kaillm_gguf_patched", False):
        # 1. Extend weights mapper with idempotent `head.` -> `lm_head.` prefix for quantized lm_head.
        orig_make_mapper = model_mod._make_deepseek_v4_weights_mapper

        @wraps(orig_make_mapper)
        def _make_mapper_with_head(expert_dtype: str, linear_scale_name: str = "weight_scale_inv"):
            mapper = orig_make_mapper(expert_dtype, linear_scale_name)
            return _add_head_prefix_rule(mapper, "lm_head.")

        model_mod._make_deepseek_v4_weights_mapper = _make_mapper_with_head
        model_mod.DeepseekV41LLMForCausalLM.hf_to_vllm_mapper = _make_mapper_with_head("fp4")

        # 2. Patch DeepseekV4MoE for rank-local TP-sharded Chimachima ITQ-MoE AND 3D GGML experts.
        orig_moe_init = model_mod.DeepseekV4MoE.__init__
        orig_moe_forward = model_mod.DeepseekV4MoE.forward
        orig_defer_finalize = model_mod.DeepseekV4MoE.defer_finalize
        orig_defers_finalize = model_mod.DeepseekV4MoE.defers_finalize

        @wraps(orig_moe_init)
        def _moe_init(
            self,
            vllm_config,
            prefix: str = "",
            use_sequence_parallel: bool = False,
            reduce_results: bool = True,
        ):
            quant_config = vllm_config.quant_config
            config = vllm_config.model_config.hf_config
            text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
            use_itq = False
            use_gguf_moe = False
            layer_idx = model_mod.extract_layer_index(prefix)
            if _is_gguf_quant_config(quant_config) and layer_idx < int(text_cfg.num_hidden_layers):
                if getattr(text_cfg, "deepseek41_has_itq_moe", False):
                    itq_layers = getattr(text_cfg, "deepseek41_itq_moe_layers", None)
                    use_itq = itq_layers is None or layer_idx in itq_layers
                if not use_itq and getattr(text_cfg, "deepseek41_has_gguf_moe", False):
                    gguf_layers = getattr(text_cfg, "deepseek41_gguf_moe_layers", None)
                    use_gguf_moe = gguf_layers is None or layer_idx in gguf_layers

            if not (use_itq or use_gguf_moe):
                return orig_moe_init(
                    self,
                    vllm_config,
                    prefix=prefix,
                    use_sequence_parallel=use_sequence_parallel,
                    reduce_results=reduce_results,
                )

            nn.Module.__init__(self)
            from vllm.distributed import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )
            from vllm.model_executor.layers.linear import ReplicatedLinear
            from vllm.models.deepseek_v4.nvidia.model import DeepseekV4MLP

            tp_size = get_tensor_model_parallel_world_size()
            tp_rank = get_tensor_model_parallel_rank()

            self.tp_size = tp_size
            self.prefix = prefix
            self.use_sequence_parallel = bool(use_sequence_parallel)
            self.reduce_results = bool(reduce_results)
            self.use_native_mega_moe = False
            self.routed_scaling_factor = float(getattr(text_cfg, "routed_scaling_factor", 1.5))
            self.hidden_size = int(text_cfg.hidden_size)
            self.n_routed_experts = int(text_cfg.n_routed_experts)
            self.n_activated_experts = int(text_cfg.num_experts_per_tok)
            self.moe_intermediate_size = int(text_cfg.moe_intermediate_size)
            self.swiglu_limit = getattr(text_cfg, "swiglu_limit", 10.0)
            self.renormalize = bool(getattr(text_cfg, "norm_topk_prob", True))
            self.scoring_func = str(getattr(text_cfg, "scoring_func", "sqrtsoftplus"))

            try:
                from vllm.model_executor.layers.fused_moe.gate import GateLinear

                self.gate = GateLinear(
                    input_size=self.hidden_size,
                    output_size=self.n_routed_experts,
                    bias=False,
                    out_dtype=torch.float32,
                    prefix=f"{prefix}.gate",
                )
            except Exception:
                self.gate = ReplicatedLinear(
                    self.hidden_size,
                    self.n_routed_experts,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.gate",
                )

            self.gate.e_score_correction_bias = None
            self.gate.tid2eid = None
            self.gate.bias_vl = None
            vision_n_layers = int(getattr(text_cfg, "vision_n_layers", 0) or 0)
            self.image_sentinel_lo = (
                model_mod.IMAGE_SENTINEL_BASE_ID if vision_n_layers > 0 else 0
            )
            if getattr(text_cfg, "topk_method", "noaux_tc") == "noaux_tc":
                self.gate.e_score_correction_bias = nn.Parameter(
                    torch.empty(self.n_routed_experts, dtype=torch.float32),
                    requires_grad=False,
                )
            if vision_n_layers > 0:
                self.gate.bias_vl = nn.Parameter(
                    torch.empty(self.n_routed_experts, dtype=torch.float32),
                    requires_grad=False,
                )

            n_shared = getattr(text_cfg, "n_shared_experts", None)
            if n_shared is None or int(n_shared) <= 0:
                self.shared_experts = None
                self.n_shared_experts = 0
            else:
                self.n_shared_experts = int(n_shared)
                shared_inter = self.moe_intermediate_size * self.n_shared_experts
                self.shared_experts = DeepseekV4MLP(
                    hidden_size=self.hidden_size,
                    intermediate_size=shared_inter,
                    hidden_act=getattr(text_cfg, "hidden_act", "silu"),
                    swiglu_limit=self.swiglu_limit,
                    quant_config=quant_config,
                    reduce_results=False,
                    # Sharded experts forward already runs sp_all_gather before calling
                    # shared_experts (and reduces/reduce-scatters once), so keep TP sharding here.
                    is_sequence_parallel=False,
                    prefix=f"{prefix}.shared_experts",
                )

            experts_cls = Deepseek41ITQExperts if use_itq else Deepseek41GGUFExperts
            self.experts = experts_cls(
                num_experts=self.n_routed_experts,
                top_k=self.n_activated_experts,
                hidden_size=self.hidden_size,
                moe_intermediate_size=self.moe_intermediate_size,
                swiglu_limit=self.swiglu_limit,
                renormalize=self.renormalize,
                scoring_func=self.scoring_func,
                routed_scaling_factor=self.routed_scaling_factor,
                gate=self.gate,
                shared_experts=self.shared_experts,
                reduce_results=self.reduce_results,
                use_sequence_parallel=self.use_sequence_parallel,
                image_sentinel_lo=self.image_sentinel_lo,
                tp_rank=tp_rank,
                tp_size=tp_size,
                prefix=f"{prefix}.experts",
            )
            self.n_redundant_experts = 0
            self.n_logical_experts = self.n_routed_experts
            self.n_physical_experts = self.n_routed_experts
            self.n_local_physical_experts = self.experts.num_local_experts
            self.n_local_experts = self.experts.num_local_experts
            self.experts_start_idx = self.experts.expert_start
            self.experts_end_idx = self.experts.expert_end
            self.physical_expert_start = self.experts.expert_start
            self.physical_expert_end = self.experts.expert_end

        @wraps(orig_moe_forward)
        def _moe_forward(
            self,
            hidden_states: torch.Tensor,
            input_ids: torch.Tensor | None = None,
            mega_gate_metadata=None,
        ) -> torch.Tensor:
            if isinstance(getattr(self, "experts", None), _Deepseek41ShardedExpertsBase):
                return self.experts(hidden_states, input_ids=input_ids)
            return orig_moe_forward(self, hidden_states, input_ids, mega_gate_metadata)

        @wraps(orig_defer_finalize)
        def _defer_finalize(self) -> None:
            if isinstance(getattr(self, "experts", None), _Deepseek41ShardedExpertsBase):
                return
            return orig_defer_finalize(self)

        @wraps(orig_defers_finalize)
        def _defers_finalize(self, num_tokens: int) -> bool:
            if isinstance(getattr(self, "experts", None), _Deepseek41ShardedExpertsBase):
                return False
            return orig_defers_finalize(self, num_tokens)

        model_mod.DeepseekV4MoE.__init__ = _moe_init
        model_mod.DeepseekV4MoE.forward = _moe_forward
        model_mod.DeepseekV4MoE.defer_finalize = _defer_finalize
        model_mod.DeepseekV4MoE.defers_finalize = _defers_finalize

        # 3. Patch DeepseekV4Model.__init__ (CPU BF16 embed_tokens + eager-break cudagraph guard)
        #    and get_expert_mapping (skip unused 384-expert tuple table for ITQ-MoE).
        orig_model_init = model_mod.DeepseekV4Model.__init__
        orig_get_expert_mapping = model_mod.DeepseekV4Model.get_expert_mapping

        @wraps(orig_model_init)
        def _model_init(self, *, vllm_config, prefix: str = ""):
            quant_config = vllm_config.quant_config
            config = vllm_config.model_config.hf_config
            text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
            orig_vpe = model_mod.VocabParallelEmbedding
            if _is_gguf_quant_config(quant_config) and bool(
                getattr(text_cfg, "cpu_pinned_token_embd", True)
            ):
                def _cpu_bf16_vpe(num_embeddings, embedding_dim, *a, **kw):
                    del a, kw
                    return CPUPinnedBF16Embedding(num_embeddings, embedding_dim)

                model_mod.VocabParallelEmbedding = _cpu_bf16_vpe
            try:
                res = orig_model_init(self, vllm_config=vllm_config, prefix=prefix)
            finally:
                model_mod.VocabParallelEmbedding = orig_vpe

            self._kaillm_vllm_config = vllm_config
            if any(
                isinstance(m, Deepseek41GGUFHostEngramEmbedding) for m in self.modules()
            ):
                _downgrade_cudagraph_mode_for_eager_breaks(
                    vllm_config,
                    "demand-paged host-mmap IQ4_NL Engram active",
                )
            return res

        @wraps(orig_get_expert_mapping)
        def _get_expert_mapping(self):
            first_layer = next(
                (
                    layer
                    for layer in self.layers[self.start_layer : self.end_layer]
                    if hasattr(layer, "ffn")
                ),
                None,
            )
            if first_layer is not None and isinstance(
                getattr(first_layer.ffn, "experts", None), _Deepseek41ShardedExpertsBase
            ):
                return []
            return orig_get_expert_mapping(self)

        model_mod.DeepseekV4Model.__init__ = _model_init
        model_mod.DeepseekV4Model.get_expert_mapping = _get_expert_mapping

        # 4. Patch DeepseekV41LLMForCausalLM.__init__ (GGUF quant_config on ParallelLMHead)
        #    and load_weights (verify UVA on CPU BF16 embed_tokens + idempotent ITQ load).
        orig_causal_init = model_mod.DeepseekV41LLMForCausalLM.__init__
        orig_causal_load = model_mod.DeepseekV41LLMForCausalLM.load_weights

        @wraps(orig_causal_init)
        def _causal_init(self, *, vllm_config, prefix: str = ""):
            quant_config = vllm_config.quant_config
            orig_lm = model_mod.ParallelLMHead
            if _is_gguf_quant_config(quant_config):
                def _gguf_lm(*a, **kw):
                    kw.setdefault("quant_config", quant_config)
                    return orig_lm(*a, **kw)

                model_mod.ParallelLMHead = _gguf_lm
            try:
                res = orig_causal_init(self, vllm_config=vllm_config, prefix=prefix)
            finally:
                model_mod.ParallelLMHead = orig_lm
            self._kaillm_vllm_config = vllm_config
            return res

        @wraps(orig_causal_load)
        def _causal_load_weights(self, weights):
            loaded = orig_causal_load(self, weights)
            # Ensure zero-copy UVA is wired on CPU BF16 embed_tokens before CUDA graph capture.
            embed = getattr(getattr(self, "model", None), "embed_tokens", None)
            if isinstance(embed, CPUPinnedBF16Embedding):
                embed.assert_cpu_bf16_placement()
                embed.maybe_register_uva()
                if embed.requires_eager_break:
                    _downgrade_cudagraph_mode_for_eager_breaks(
                        getattr(self, "_kaillm_vllm_config", None),
                        "CPU-pinned BF16 token_embd UVA unavailable",
                    )
            # Idempotently attach rank-local ITQ-MoE / 3D GGML stages if prepare_model did not run them yet.
            cfg = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
            if (
                not getattr(self, "_kaillm_ds41_itq_loaded", False)
                and (
                    getattr(cfg, "deepseek41_has_itq_moe", False)
                    or (
                        getattr(cfg, "deepseek41_has_comp", False)
                        and not getattr(cfg, "deepseek41_has_gguf_moe", False)
                    )
                )
            ):
                n_itq, n_comp = load_deepseek41_itq_and_comp(self, strict=True)
                logger.info(
                    "Loaded DeepSeek-V4.1 rank-local ITQ-MoE extensions in load_weights: "
                    "itq_layers=%d, compensators=%d",
                    n_itq,
                    n_comp,
                )
            if (
                not getattr(self, "_kaillm_ds41_gguf_experts_loaded", False)
                and getattr(cfg, "deepseek41_has_gguf_moe", False)
            ):
                n_gguf, n_comp = load_deepseek41_gguf_experts(self, strict=True)
                logger.info(
                    "Loaded DeepSeek-V4.1 rank-local 3D GGML experts in load_weights: "
                    "gguf_layers=%d, compensators=%d",
                    n_gguf,
                    n_comp,
                )
            return loaded

        model_mod.DeepseekV41LLMForCausalLM.__init__ = _causal_init
        model_mod.DeepseekV41LLMForCausalLM.load_weights = _causal_load_weights
        model_mod._kaillm_gguf_patched = True

    if not getattr(vl_mod, "_kaillm_gguf_patched", False):
        orig_vl_mapper = vl_mod._make_deepseek_v4_vl_weights_mapper

        @wraps(orig_vl_mapper)
        def _make_vl_mapper_with_head(expert_dtype: str, linear_scale_name: str):
            mapper = orig_vl_mapper(expert_dtype, linear_scale_name)
            return _add_head_prefix_rule(mapper, "language_model.lm_head.")

        vl_mod._make_deepseek_v4_vl_weights_mapper = _make_vl_mapper_with_head
        # Expose class-level mapper and packed_modules_mapping so `configure_quant_config`
        # maps `unquantized_modules` identically for VL-wrapped checkpoints too.
        vl_mod.DeepseekV41ForCausalLM.packed_modules_mapping = dict(
            model_mod.DeepseekV41LLMForCausalLM.packed_modules_mapping
        )
        vl_mod.DeepseekV41ForCausalLM.hf_to_vllm_mapper = _make_vl_mapper_with_head(
            "fp4", "weight_scale_inv"
        )
        vl_mod._kaillm_gguf_patched = True


def install() -> bool:
    """Install all DeepSeek-V4.1 GGUF / ITQ-MoE / Host-Engram runtime hooks (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        _patch_sm120_block_sizes()
        _patch_engram_embedding()
        _patch_o_proj_guard()
        _patch_nvidia_models()
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("vllm"):
            return False
        raise
    _INSTALLED = True
    return True
