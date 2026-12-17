# SPDX-License-Identifier: Apache-2.0
"""Runtime hooks for `compatible-vllm`'s `qwen4_exp` model family.

Keeps `vllm-overrides` untouched by applying minimal, idempotent patches at plugin
registration time:
1. Intercepts `Qwen4ExpNGramEmbedding.__init__` when `config.qwen4_engram_table` is
   set, replacing the 40.96 GB BF16 allocation with `Qwen4GGUFHostNGramEmbedding`
   (0 MiB VRAM host-mmap lookup, UVA-pinned or demand-paged CPU mmap) and loading
   exact GGUF `ple_*` hash buffers.
2. Propagates `quant_config` to `embed_tokens` and `lm_head` in `Qwen4ExpModel`,
   `Qwen4ExpForCausalLM`, `Qwen4ExpMultiTokenPredictor`, and `Qwen4ExpMTP` when
   `quant_config` is `GGUFConfig` (keeps `IQ4_NL` embed + `Q5_K` lm_head quantized,
   saving ~1.4 GiB VRAM).
3. Adds `"indexer.index_qk_proj"` to `Qwen4ExpMTP.packed_modules_mapping["qkv_proj"]`
   so MTP's fused QSA QKV+indexer linear matches `Qwen4ExpForCausalLM`.
4. Enables `sm_75` FP16 & TU116 `NO_TC` safety (`HyperConnectionConfig.params_dtype`,
   FP16 QSA/indexer/cache support, bypassing the false FlashAttention check on sm_75,
   routing QSA kernels to `qsa_sm75`, and `SparseIndexerTopk` torch fallback if
   `persistent_topk` is unsupported on `sm_75`).
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import os
import re
import sys
from functools import wraps

import numpy as np
import torch

from .engram import Qwen4GGUFHostNGramEmbedding, Qwen4HostEngramTable

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)
_INSTALLED = False


def _downgrade_cudagraph_mode_for_eager_breaks(vllm_config, reason: str) -> bool:
    """Switch FULL* cudagraph modes to PIECEWISE (or NONE) when eager breaks are required.

    Demand-paged host-mmap Engram prefetch (`supports_prefetch=True`) and CPU-offloaded
    MoE experts rely on `@eager_break_during_capture`, which is only active when
    `CudaGraphManager.use_breakable_cg` is True (i.e. PIECEWISE + `VLLM_USE_BREAKABLE_CUDAGRAPH=1`).
    Under `FULL` / `FULL_DECODE_ONLY` / `FULL_AND_PIECEWISE`, raw `torch.cuda.graph(...)`
    capture runs host-sync D2H copies inside capture and fails.
    """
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
    # Vision plus paged Engram can need full eager mode when draft experts spill
    # to host RAM on tight-VRAM GPUs. Opt-in per deployment.
    if os.getenv("KAILLM_QWEN4_VISION_EAGER") == "1":
        target = getattr(type(mode), "NONE", "NONE")
    prev_name = getattr(mode, "name", str(mode))
    new_name = getattr(target, "name", str(target))
    comp.cudagraph_mode = target
    msg = (
        f"kaiLLM qwen4: {reason}; switching cudagraph_mode "
        f"{prev_name} -> {new_name}"
    )
    print(msg, file=sys.stderr, flush=True)
    logger.info("%s", msg)
    return True


def _is_gguf_quant_config(quant_config) -> bool:
    if quant_config is None:
        return False
    get_name = getattr(quant_config, "get_name", None)
    return callable(get_name) and get_name() == "gguf"


def _patch_ngram_embedding() -> None:
    from vllm.models.qwen4_exp.nvidia import ngram_embedding as mod

    cls = mod.Qwen4ExpNGramEmbedding
    if getattr(cls, "_kaillm_gguf_patched", False):
        return
    orig_init = cls.__init__

    @wraps(orig_init)
    def __init__(
        self,
        config,
        embedding_dim: int,
        ple_dense_layer_id: int,
        max_total_tokens: int,
        *,
        data_parallel_rank: int,
        prefix: str,
        quant_config=None,
        params_dtype: torch.dtype | None = None,
        use_sequence_parallel: bool = False,
    ) -> None:
        table = Qwen4HostEngramTable.from_config(config)
        if table is None:
            orig_init(
                self,
                config,
                embedding_dim,
                ple_dense_layer_id,
                max_total_tokens,
                data_parallel_rank=data_parallel_rank,
                prefix=prefix,
                quant_config=quant_config,
                params_dtype=params_dtype,
                use_sequence_parallel=use_sequence_parallel,
            )
            return

        torch.nn.Module.__init__(self)
        self.use_sequence_parallel = use_sequence_parallel
        self.embedding_dim = int(embedding_dim)
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.embedding_dim % self.ngram_heads:
            raise ValueError(
                f"ple_embed_dim ({self.embedding_dim}) not divisible by ngram_heads ({self.ngram_heads})"
            )
        self.head_dim = self.embedding_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.unigram_vocab_size = int(config.vocab_size)
        self.split_ngram_parts = int(getattr(config, "split_ngram_parts", 128))

        multipliers = getattr(config, "gguf_ple_layer_multipliers", None)
        if multipliers is None:
            multipliers = cls._make_layer_multipliers(
                ngram_size=self.ngram_size,
                unigram_vocab_size=self.unigram_vocab_size,
                seed=int(getattr(config, "seed", 1234)),
                ple_dense_layer_id=ple_dense_layer_id,
            )
        self.register_buffer(
            "layer_multipliers",
            torch.tensor(multipliers, dtype=torch.long),
            persistent=True,
        )

        sizes = getattr(config, "gguf_ple_head_vocab_sizes", None)
        offsets = getattr(config, "gguf_ple_head_offsets", None)
        if sizes is None or offsets is None:
            sizes, offsets, _ = cls._make_vocab_layout(
                ngram_vocab_size_base=int(config.ngram_vocab_size_base),
                ngram_heads=self.ngram_heads,
                ple_dense_layer_id=ple_dense_layer_id,
            )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(offsets, dtype=torch.long),
            persistent=True,
        )

        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        self.use_reduce_scatter = False
        self.ngram_embedding = Qwen4GGUFHostNGramEmbedding(
            table,
            num_ngram_heads=self.ngram_heads,
            max_total_tokens=max_total_tokens,
            params_dtype=params_dtype,
        )
        if self.ngram_embedding.supports_prefetch:
            self._prefetch_ids = torch.empty(
                max_total_tokens, self.ngram_heads, dtype=torch.long
            )
        logger.info(
            "Initialized Qwen4 GGUF zero-VRAM host-mmap PLE embedding %s: "
            "type=%s, rows=%d, dim=%d, uva=%s, prefetch=%s",
            f"{prefix}.ngram_embedding",
            table.type,
            table.rows,
            table.dim,
            table.has_uva,
            self.ngram_embedding.supports_prefetch,
        )

    cls.__init__ = __init__
    cls._kaillm_gguf_patched = True


def _is_gguf_draft_load(vllm_config) -> bool:
    """Return True when the MTP draft itself is loaded from a GGUF artifact."""
    load_cfg = getattr(vllm_config, "load_config", None)
    load_fmt = getattr(load_cfg, "load_format", None)
    if load_fmt is None:
        return True
    return str(load_fmt).lower() == "gguf"


def _resolve_standalone_mtp_vllm_config(vllm_config):
    """Switch to `draft_model_config` and drop target `GGUFConfig` for non-GGUF MTP drafts.

    When serving a GGUF target with an external standalone BF16 safetensors MTP draft
    (`draft_load_config={"load_format": "auto"}`), vLLM passes the target's `vllm_config`
    into `Qwen4ExpMTP` / `Qwen4ExpMultiTokenPredictor`. If the target GGUF has a quantized
    `output.weight` (e.g. Q5_K/Q6_K) or omits `nextn_predict_layers` (0 embedded MTP
    layers), keeping the target's `model_config` or `GGUFConfig` breaks draft init/loading.
    """
    if _is_gguf_draft_load(vllm_config):
        return vllm_config
    spec = getattr(vllm_config, "speculative_config", None)
    draft_mc = getattr(spec, "draft_model_config", None) if spec is not None else None
    if draft_mc is None:
        return vllm_config
    if dataclasses.is_dataclass(vllm_config):
        draft_vcfg = dataclasses.replace(vllm_config, model_config=draft_mc)
    else:
        draft_vcfg = copy.copy(vllm_config)
        draft_vcfg.model_config = draft_mc
    if _is_gguf_quant_config(getattr(draft_vcfg, "quant_config", None)):
        draft_vcfg.quant_config = None
    return draft_vcfg


def _is_standalone_non_gguf_mtp(vllm_config) -> bool:
    """Return True when a standalone non-GGUF MTP draft (e.g. BF16 safetensors) is configured."""
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None:
        return False
    dlc = getattr(spec, "draft_load_config", None)
    dfmt = getattr(dlc, "load_format", None) if dlc is not None else None
    if dfmt is not None:
        return str(dfmt).lower() != "gguf"
    dmc = getattr(spec, "draft_model_config", None)
    dmodel = str(getattr(dmc, "model", "") or "")
    tmodel = str(getattr(getattr(vllm_config, "model_config", None), "model", "") or "")
    if dmodel and not dmodel.lower().endswith(".gguf") and dmodel != tmodel:
        return True
    return not _is_gguf_draft_load(vllm_config)


def _load_qwen4_residual_perm_tensors(
    vllm_config,
    hidden_size: int,
    hc_count: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return `(perm, inv_perm, inv_p4)` int64 tensors when a permuted Qwen4 target GGUF
    is paired with an unpermuted standalone MTP draft (so MTP sees the unpermuted residual
    stream and `embed_tokens`, and its output is re-permuted for the shared `lm_head`).
    """
    if not _is_standalone_non_gguf_mtp(vllm_config):
        return (None, None, None)

    perm_arr = None
    mc = getattr(vllm_config, "model_config", None)
    hf_cfg = getattr(mc, "hf_config", None) if mc is not None else None
    text_cfg = hf_cfg.get_text_config() if (hf_cfg is not None and hasattr(hf_cfg, "get_text_config")) else hf_cfg
    meta_perm = getattr(text_cfg, "qwen4_residual_perm", None)
    if isinstance(meta_perm, (list, tuple, np.ndarray)):
        perm_arr = np.asarray(meta_perm, dtype=np.int64)
    else:
        env_p = os.environ.get("KAILLM_QWEN4_RESIDUAL_PERM", "").strip()
        if env_p and os.path.isfile(env_p):
            perm_arr = np.load(env_p).astype(np.int64)
        elif meta_perm is None:
            # __init__ runs before load_weights(); read qwen4.residual_perm from the
            # target GGUF header directly so standalone MTP auto-bridges with zero env vars.
            tmodel = str(getattr(mc, "model", "") or "")
            if tmodel and os.path.isdir(tmodel):
                comp_p = os.path.join(tmodel, "complete.json")
                if os.path.isfile(comp_p):
                    try:
                        import json as _json
                        tmodel = str(_json.loads(open(comp_p, encoding="utf-8").read()).get("source") or "")
                    except Exception:
                        tmodel = ""
            if tmodel and os.path.exists(tmodel):
                try:
                    import gguf
                    from ..qwen35_metadata import read_gguf_metadata, resolve_gguf_shards

                    shards = resolve_gguf_shards(tmodel)
                    if shards:
                        r = gguf.GGUFReader(str(shards[0]), "r")
                        if "qwen4.residual_perm" in r.fields:
                            md = read_gguf_metadata(r)
                            rp = md.get("qwen4.residual_perm")
                            if rp is not None:
                                perm_arr = np.asarray(rp, dtype=np.int64)
                                if text_cfg is not None:
                                    text_cfg.qwen4_residual_perm = [int(x) for x in perm_arr]
                        elif text_cfg is not None:
                            text_cfg.qwen4_residual_perm = False
                except Exception:
                    pass
    if perm_arr is None or perm_arr.ndim != 1 or perm_arr.size != hidden_size:
        return (None, None, None)

    inv_p = np.argsort(perm_arr).astype(np.int64)
    inv_p4 = np.concatenate([c * hidden_size + inv_p for c in range(hc_count)], axis=0)
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    return (
        torch.from_numpy(perm_arr.copy()).to(dev),
        torch.from_numpy(inv_p.copy()).to(dev),
        torch.from_numpy(inv_p4.copy()).to(dev),
    )


def _patch_quant_embed_and_hc_dtype() -> None:
    from vllm.models.qwen4_exp.nvidia import model as model_mod
    from vllm.models.qwen4_exp.nvidia import mtp as mtp_mod

    if not getattr(model_mod, "_kaillm_gguf_patched", False):
        orig_model_init = model_mod.Qwen4ExpModel.__init__
        orig_causal_init = model_mod.Qwen4ExpForCausalLM.__init__
        orig_causal_load = model_mod.Qwen4ExpForCausalLM.load_weights
        orig_layer_init = model_mod.Qwen4ExpDecoderLayer.__init__
        orig_moe_init = model_mod.Qwen4ExpSparseMoeBlock.__init__
        orig_hc_cfg = model_mod.HyperConnectionConfig

        @wraps(orig_moe_init)
        def moe_init(self, vllm_config, prefix="", reduce_results=True):
            quant_config = vllm_config.quant_config
            config = vllm_config.model_config.hf_text_config
            use_itq = False
            if (
                _is_gguf_quant_config(quant_config)
                and getattr(config, "qwen4_has_itq_moe", False)
                and not prefix.startswith("mtp.")
            ):
                itq_layers = getattr(config, "qwen4_itq_moe_layers", None)
                if itq_layers is None:
                    use_itq = True
                else:
                    m = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", prefix)
                    use_itq = m is not None and int(m.group(1)) in itq_layers
            if use_itq:
                torch.nn.Module.__init__(self)
                from vllm.model_executor.layers.linear import ReplicatedLinear
                from vllm.model_executor.models.qwen3_next import GateLinear, Qwen3NextMLP
                from .moe import Qwen4ITQExperts

                self.tp_size = 1
                self.ep_size = 1
                self.n_routed_experts = config.num_experts
                self.n_logical_experts = config.num_experts
                self.n_redundant_experts = 0
                self.n_physical_experts = config.num_experts
                self.n_local_physical_experts = config.num_experts
                self.is_sequence_parallel = False
                self.is_fused_shared_expert_enabled = False
                self.replicate_shared_expert = True
                self.enable_eplb = False
                self.gate = GateLinear(
                    config.hidden_size, config.num_experts, prefix=f"{prefix}.gate"
                )
                self.shared_expert_gate = ReplicatedLinear(
                    config.hidden_size,
                    1,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.shared_expert_gate",
                )
                self.shared_expert = Qwen3NextMLP(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.shared_expert_intermediate_size,
                    hidden_act=config.hidden_act,
                    quant_config=quant_config,
                    reduce_results=False,
                    expert_gate=self.shared_expert_gate,
                    is_sequence_parallel=False,
                    disable_tp=True,
                    prefix=f"{prefix}.shared_expert",
                )
                self.experts = Qwen4ITQExperts(
                    num_experts=config.num_experts,
                    top_k=config.num_experts_per_tok,
                    hidden_size=config.hidden_size,
                    intermediate_size=config.moe_intermediate_size,
                    renormalize=getattr(config, "norm_topk_prob", True),
                    gate=self.gate,
                    prefix=f"{prefix}.experts",
                )
                self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)
                return
            return orig_moe_init(self, vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results)

        @wraps(orig_causal_load)
        def causal_load_weights(self, weights):
            captured_bias = []

            def _filter_output_bias():
                for name, tensor in weights:
                    if name == "lm_head.bias":
                        captured_bias.append(tensor)
                        continue
                    yield name, tensor

            loaded = orig_causal_load(self, _filter_output_bias())
            text_cfg = (
                self.config.get_text_config()
                if hasattr(self.config, "get_text_config")
                else self.config
            )
            if hasattr(self, "lm_head"):
                first_param = next(self.lm_head.parameters(), None)
                dev = first_param.device if first_param is not None else torch.device("cpu")
                dtype = getattr(self.config, "dtype", None) or getattr(
                    getattr(self, "model_config", None), "dtype", torch.bfloat16
                )
                if not isinstance(dtype, torch.dtype):
                    dtype = torch.bfloat16
                num_local = getattr(self.lm_head, "num_embeddings_per_partition", None)
                if num_local is None and first_param is not None and first_param.ndim >= 1:
                    num_local = int(first_param.shape[0])
                if num_local is None:
                    num_local = int(getattr(text_cfg, "vocab_size", 0) or 0)
                v_start = int(getattr(self.lm_head, "vocab_start_index", 0) or 0)
                v_end = getattr(self.lm_head, "vocab_end_index", None)
                v_end_i = int(v_end) if v_end is not None else (v_start + int(num_local))

                bias_t = None
                if captured_bias:
                    raw_bias = captured_bias[-1]
                    if num_local and int(raw_bias.numel()) > int(num_local):
                        raw_bias = raw_bias[v_start : v_start + int(num_local)]
                    bias_t = raw_bias.to(device=dev, dtype=dtype).contiguous()
                    loaded.add("lm_head.bias")
                    logger.info(
                        "Loaded optional Qwen4 GGUF output.bias (%d elems, %s, nonzero=%d)",
                        int(bias_t.numel()),
                        str(bias_t.dtype),
                        int((bias_t != 0).sum().item()),
                    )

                lb_spec = os.getenv("KAILLM_LOOP_BREAKER", "").strip()
                if lb_spec and num_local:
                    from ..loop_breaker import apply_loop_breaker_to_bias

                    bias_t, lb_info = apply_loop_breaker_to_bias(
                        bias_t,
                        num_embeddings_per_partition=int(num_local),
                        vocab_start_index=v_start,
                        vocab_end_index=v_end_i,
                        spec=lb_spec,
                        device=dev,
                        dtype=dtype,
                    )
                    if lb_info is not None:
                        logger.info(
                            "Applied Qwen4 --loop-breaker %s (local_tokens=%d, merged_with_baked=%s)",
                            lb_info["normalized"],
                            lb_info["applied_local_tokens"],
                            lb_info["merged_with_baked"],
                        )

                if bias_t is not None:
                    self.lm_head.register_buffer("_kaillm_output_bias", bias_t, persistent=False)
            if _is_gguf_quant_config(getattr(self, "quant_config", None)) and (
                getattr(text_cfg, "qwen4_has_itq_moe", False)
                or getattr(text_cfg, "qwen4_has_comp", False)
            ):
                from .moe import load_qwen4_itq_and_comp

                first_param = next(self.parameters(), None)
                device = first_param.device if first_param is not None else torch.device("cpu")
                n_itq, n_comp = load_qwen4_itq_and_comp(self, device)
                logger.info(
                    "Loaded Qwen4 GGUF/kaiPTQ extensions: itq_stages=%d, compensators=%d",
                    n_itq,
                    n_comp,
                )
            if any(getattr(p, "_kaillm_cpu_offload", False) for p in self.parameters()):
                _downgrade_cudagraph_mode_for_eager_breaks(
                    getattr(self, "_kaillm_vllm_config", None),
                    "CPU-offloaded MoE experts active",
                )
            return loaded

        @wraps(orig_layer_init)
        def layer_init(self, vllm_config, layer_type, prefix=""):
            dtype = vllm_config.model_config.dtype
            if dtype != torch.bfloat16:
                def _hc_cfg(*a, **kw):
                    kw["params_dtype"] = dtype
                    return orig_hc_cfg(*a, **kw)
                prev = model_mod.HyperConnectionConfig
                model_mod.HyperConnectionConfig = _hc_cfg
                try:
                    return orig_layer_init(self, vllm_config, layer_type, prefix=prefix)
                finally:
                    model_mod.HyperConnectionConfig = prev
            return orig_layer_init(self, vllm_config, layer_type, prefix=prefix)

        @wraps(orig_model_init)
        def model_init(self, *, vllm_config, prefix=""):
            quant_config = vllm_config.quant_config
            dtype = vllm_config.model_config.dtype
            orig_vpe = model_mod.VocabParallelEmbedding
            prev_hc = model_mod.HyperConnectionConfig
            if _is_gguf_quant_config(quant_config):
                def _gguf_vpe(*a, **kw):
                    kw.setdefault("quant_config", quant_config)
                    kw.setdefault("prefix", model_mod.maybe_prefix(prefix, "embed_tokens"))
                    return orig_vpe(*a, **kw)
                model_mod.VocabParallelEmbedding = _gguf_vpe
            if dtype != torch.bfloat16:
                def _hc_cfg(*a, **kw):
                    kw["params_dtype"] = dtype
                    return orig_hc_cfg(*a, **kw)
                model_mod.HyperConnectionConfig = _hc_cfg
            try:
                result = orig_model_init(self, vllm_config=vllm_config, prefix=prefix)
            finally:
                model_mod.VocabParallelEmbedding = orig_vpe
                model_mod.HyperConnectionConfig = prev_hc
            self._kaillm_vllm_config = vllm_config
            tcfg = vllm_config.model_config.hf_text_config
            _, _, inv_p4 = _load_qwen4_residual_perm_tensors(
                vllm_config,
                int(getattr(tcfg, "hidden_size", 0) or 0),
                int(getattr(tcfg, "hc_count", 4) or 4),
            )
            self._kaillm_mtp_inv_p4 = inv_p4
            if inv_p4 is not None:
                logger.info(
                    "Qwen4 residual-stream permutation detected: enabled standalone MTP hidden-state bridge (%d dims).",
                    inv_p4.numel(),
                )
            if any(
                isinstance(m, Qwen4GGUFHostNGramEmbedding) and m.supports_prefetch
                for m in self.modules()
            ):
                _downgrade_cudagraph_mode_for_eager_breaks(
                    vllm_config,
                    "demand-paged host-mmap Engram active (UVA unavailable/disabled)",
                )
            return result

        orig_model_forward = getattr(model_mod.Qwen4ExpModel, "forward", None)
        if orig_model_forward is not None:
            @wraps(orig_model_forward)
            def model_forward_with_mtp_unperm(self, *args, **kwargs):
                out = orig_model_forward(self, *args, **kwargs)
                inv_p4 = getattr(self, "_kaillm_mtp_inv_p4", None)
                buf = getattr(self, "_mtp_hidden_buffer", None)
                if inv_p4 is not None and buf is not None and torch.is_tensor(out):
                    if inv_p4.device != buf.device:
                        inv_p4 = inv_p4.to(buf.device)
                        self._kaillm_mtp_inv_p4 = inv_p4
                    n = out.shape[0]
                    buf[:n].copy_(buf[:n].index_select(-1, inv_p4))
                return out

            model_mod.Qwen4ExpModel.forward = model_forward_with_mtp_unperm

        @wraps(orig_causal_init)
        def causal_init(self, *, vllm_config, prefix=""):
            quant_config = vllm_config.quant_config
            orig_lm = model_mod.ParallelLMHead
            if _is_gguf_quant_config(quant_config):
                def _gguf_lm(*a, **kw):
                    kw.setdefault("quant_config", quant_config)
                    return orig_lm(*a, **kw)
                model_mod.ParallelLMHead = _gguf_lm
            try:
                result = orig_causal_init(self, vllm_config=vllm_config, prefix=prefix)
            finally:
                model_mod.ParallelLMHead = orig_lm
            self._kaillm_vllm_config = vllm_config
            return result

        orig_compute_logits = getattr(model_mod.Qwen4ExpForCausalLM, "compute_logits", None)
        if orig_compute_logits is not None:
            @wraps(orig_compute_logits)
            def compute_logits_with_bias(self, hidden_states):
                bias = getattr(getattr(self, "lm_head", None), "_kaillm_output_bias", None)
                if bias is not None:
                    return self.logits_processor(self.lm_head, hidden_states, embedding_bias=bias)
                return orig_compute_logits(self, hidden_states)

            model_mod.Qwen4ExpForCausalLM.compute_logits = compute_logits_with_bias

        model_mod.Qwen4ExpSparseMoeBlock.__init__ = moe_init
        model_mod.Qwen4ExpDecoderLayer.__init__ = layer_init
        model_mod.Qwen4ExpModel.__init__ = model_init
        model_mod.Qwen4ExpForCausalLM.__init__ = causal_init
        model_mod.Qwen4ExpForCausalLM.load_weights = causal_load_weights
        model_mod._kaillm_gguf_patched = True

    if not getattr(mtp_mod, "_kaillm_gguf_patched", False):
        # Ensure MTP's fused QSA QKV+indexer linear matches Qwen4ExpForCausalLM.
        if "indexer.index_qk_proj" not in mtp_mod.Qwen4ExpMTP.packed_modules_mapping.get("qkv_proj", []):
            mtp_mod.Qwen4ExpMTP.packed_modules_mapping = {
                **mtp_mod.Qwen4ExpMTP.packed_modules_mapping,
                "qkv_proj": ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"],
            }

        orig_pred_init = mtp_mod.Qwen4ExpMultiTokenPredictor.__init__
        orig_mtp_init = mtp_mod.Qwen4ExpMTP.__init__
        orig_mtp_hc = mtp_mod.HyperConnectionConfig

        @wraps(orig_pred_init)
        def pred_init(self, *, vllm_config, prefix=""):
            target_vllm_config = vllm_config
            vllm_config = _resolve_standalone_mtp_vllm_config(vllm_config)
            dtype = vllm_config.model_config.dtype
            quant_config = vllm_config.quant_config
            prev_hc = mtp_mod.HyperConnectionConfig
            orig_make_draft = mtp_mod._make_draft_vllm_config
            # Keep `self.embed_tokens` unquantized (vLLM replaces it with target's
            # `embed_tokens` right after loading, matching `Qwen3_5MTP`), but ensure
            # `_make_draft_vllm_config` preserves the configured GGUF/YAQA quant_config
            # (`yaqa_sources`, `unquantized_modules`, `compact_gguf`) and records
            # `_qwen4_mtp_layer_offset` for `mtp.layers.<num_layers+idx>` prefix lookup
            # when the MTP draft itself is loaded from GGUF.
            if _is_gguf_quant_config(quant_config) and _is_gguf_draft_load(vllm_config):
                def _gguf_make_draft(vcfg, mtp_start_layer_idx):
                    draft_vcfg = orig_make_draft(vcfg, mtp_start_layer_idx)
                    mtp_mod.configure_quant_config(quant_config, mtp_mod.Qwen4ExpMTP)
                    quant_config._qwen4_mtp_layer_offset = int(mtp_start_layer_idx)
                    draft_vcfg.quant_config = quant_config
                    return draft_vcfg
                mtp_mod._make_draft_vllm_config = _gguf_make_draft
            if dtype != torch.bfloat16:
                def _hc_cfg(*a, **kw):
                    kw["params_dtype"] = dtype
                    return orig_mtp_hc(*a, **kw)
                mtp_mod.HyperConnectionConfig = _hc_cfg
            try:
                res = orig_pred_init(self, vllm_config=vllm_config, prefix=prefix)
            finally:
                mtp_mod._make_draft_vllm_config = orig_make_draft
                mtp_mod.HyperConnectionConfig = prev_hc
            tcfg = target_vllm_config.model_config.hf_text_config
            _, inv_perm, _ = _load_qwen4_residual_perm_tensors(
                target_vllm_config,
                int(getattr(tcfg, "hidden_size", 0) or 0),
                int(getattr(tcfg, "hc_count", 4) or 4),
            )
            self._kaillm_mtp_inv_perm = inv_perm
            return res

        orig_pred_embed = getattr(mtp_mod.Qwen4ExpMultiTokenPredictor, "embed_input_ids", None)
        if orig_pred_embed is not None:
            @wraps(orig_pred_embed)
            def pred_embed_with_unperm(self, input_ids):
                out = orig_pred_embed(self, input_ids)
                inv_p = getattr(self, "_kaillm_mtp_inv_perm", None)
                if inv_p is not None:
                    if inv_p.device != out.device:
                        inv_p = inv_p.to(out.device)
                        self._kaillm_mtp_inv_perm = inv_p
                    out = out.index_select(-1, inv_p)
                return out

            mtp_mod.Qwen4ExpMultiTokenPredictor.embed_input_ids = pred_embed_with_unperm

        @wraps(orig_mtp_init)
        def mtp_init(self, *, vllm_config, prefix=""):
            target_vllm_config = vllm_config
            vllm_config = _resolve_standalone_mtp_vllm_config(vllm_config)
            quant_config = vllm_config.quant_config
            orig_lm = mtp_mod.ParallelLMHead
            if _is_gguf_quant_config(quant_config) and _is_gguf_draft_load(vllm_config):
                def _gguf_lm(*a, **kw):
                    kw.setdefault("quant_config", quant_config)
                    return orig_lm(*a, **kw)
                mtp_mod.ParallelLMHead = _gguf_lm
            try:
                res = orig_mtp_init(self, vllm_config=vllm_config, prefix=prefix)
            finally:
                mtp_mod.ParallelLMHead = orig_lm
            tcfg = target_vllm_config.model_config.hf_text_config
            perm, _, _ = _load_qwen4_residual_perm_tensors(
                target_vllm_config,
                int(getattr(tcfg, "hidden_size", 0) or 0),
                int(getattr(tcfg, "hc_count", 4) or 4),
            )
            self._kaillm_mtp_perm = perm
            return res

        orig_mtp_compute_logits = getattr(mtp_mod.Qwen4ExpMTP, "compute_logits", None)
        if orig_mtp_compute_logits is not None:
            @wraps(orig_mtp_compute_logits)
            def mtp_compute_logits_with_perm_and_bias(self, hidden_states, spec_step_idx=0):
                perm = getattr(self, "_kaillm_mtp_perm", None)
                if perm is not None and not getattr(self, "_kaillm_mtp_own_lm_head", False):
                    if perm.device != hidden_states.device:
                        perm = perm.to(hidden_states.device)
                        self._kaillm_mtp_perm = perm
                    hidden_states = hidden_states.index_select(-1, perm)
                bias = getattr(getattr(self, "lm_head", None), "_kaillm_output_bias", None)
                if bias is not None:
                    return self.logits_processor(self.lm_head, hidden_states, embedding_bias=bias)
                return orig_mtp_compute_logits(self, hidden_states, spec_step_idx=spec_step_idx)

            mtp_mod.Qwen4ExpMTP.compute_logits = mtp_compute_logits_with_perm_and_bias

        orig_mtp_load_weights = getattr(mtp_mod.Qwen4ExpMTP, "load_weights", None)
        if orig_mtp_load_weights is not None:
            @wraps(orig_mtp_load_weights)
            def mtp_load_weights_with_quant(self, weights):
                loaded = orig_mtp_load_weights(self, weights)
                from .mtp_quant import maybe_quantize_qwen4_mtp

                maybe_quantize_qwen4_mtp(self)
                return loaded

            mtp_mod.Qwen4ExpMTP.load_weights = mtp_load_weights_with_quant

        # Allow quantized standalone MTP draft heads to keep their own quantized lm_head
        # without triggering torch.equal(draft.weight, target.weight) on GGUF ParallelLMHead.
        try:
            from vllm.v1.worker.gpu.spec_decode.eagle import utils as _eagle_utils

            if not getattr(_eagle_utils, "_kaillm_should_share_patched", False):
                _orig_should_share = _eagle_utils._should_share

                @wraps(_orig_should_share)
                def _kaillm_should_share(eagle, flag, draft, target):
                    if flag == "has_own_lm_head" and getattr(eagle, "_kaillm_mtp_own_lm_head", False):
                        return False
                    if draft is not None and target is not None:
                        if not hasattr(draft, "weight") or not hasattr(target, "weight"):
                            return not getattr(eagle, flag, False)
                    return _orig_should_share(eagle, flag, draft, target)

                _eagle_utils._should_share = _kaillm_should_share
                _eagle_utils._kaillm_should_share_patched = True
        except Exception:
            pass

        mtp_mod.Qwen4ExpMultiTokenPredictor.__init__ = pred_init
        mtp_mod.Qwen4ExpMTP.__init__ = mtp_init
        mtp_mod._kaillm_gguf_patched = True


def _bind_qsa_decode_args(
    q,
    k_cache,
    page_table,
    visible_blocks,
    token_topk,
    compress_ratio,
    decode_query_len,
    block_indices,
):
    return (
        q,
        k_cache,
        page_table,
        visible_blocks,
        token_topk,
        compress_ratio,
        decode_query_len,
        block_indices,
    )


def _bind_qsa_prefill_args(
    q,
    k_cache,
    page_table,
    query_start_loc,
    visible_blocks,
    token_topk,
    compress_ratio,
    max_query_len,
    block_indices,
    max_seq_len,
):
    return (
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        token_topk,
        compress_ratio,
        max_query_len,
        block_indices,
        max_seq_len,
    )


class _LogitsBudgetEnvs:
    """`vllm.envs` seen by `qsa_indexer` with a smaller `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`.

    `vllm.envs` is cached after start-up, so changing `os.environ` would not reach the
    indexer: its module-level `envs` name is swapped for the duration of one call.
    """

    def __init__(self, base, max_logits_mb: int) -> None:
        self._base = base
        self.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB = int(max_logits_mb)

    def __getattr__(self, name):
        return getattr(self._base, name)


def _make_prefill_workspace_guard(idx_ops):
    """Build the OOM policy of `qsa_select_paged_prefill` from the environment."""
    from .prefill_workspace import (
        PrefillWorkspaceGuard,
        minimum_budget_mib,
        prefill_workspace_mode,
        stock_budget_mib,
    )

    def capturing() -> bool:
        return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()

    def empty_cache() -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oom = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError
    guard = PrefillWorkspaceGuard(
        prefill_workspace_mode(),
        stock_budget_mib(idx_ops.envs),
        minimum_budget_mib(),
        empty_cache=empty_cache,
        oom_types=(oom,),
        capturing=capturing,
    )
    logger.info(
        "Qwen4 QSA prefill workspace: mode=%s, stock budget %d MiB, minimum %d MiB",
        guard.mode,
        guard.default_mib,
        guard.min_mib,
    )
    return guard


def _patch_qsa_sm75() -> None:
    """Allow FP16 & TU116 NO_TC execution in QSA attention, indexer, and caches."""
    from vllm.models.qwen4_exp.common import qsa_cache as cache_mod
    from vllm.models.qwen4_exp.nvidia import indexer_qsa as idx_mod
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as idx_ops

    if getattr(qsa_mod, "_kaillm_sm75_patched", False):
        return

    # 1. Backend supported dtypes: allow float16 alongside bfloat16 (exact FP16 KV on sm_75!).
    if torch.float16 not in qsa_mod.Qwen4ExpQSAFlashAttentionBackend.supported_dtypes:
        qsa_mod.Qwen4ExpQSAFlashAttentionBackend.supported_dtypes = [
            *qsa_mod.Qwen4ExpQSAFlashAttentionBackend.supported_dtypes,
            torch.float16,
        ]
    if "float16" not in qsa_mod.Qwen4ExpQSAFlashAttentionBackend.supported_kv_cache_dtypes:
        qsa_mod.Qwen4ExpQSAFlashAttentionBackend.supported_kv_cache_dtypes = [
            *qsa_mod.Qwen4ExpQSAFlashAttentionBackend.supported_kv_cache_dtypes,
            "float16",
        ]
    if torch.float16 not in cache_mod.QSAStateBackend.supported_dtypes:
        cache_mod.QSAStateBackend.supported_dtypes = [
            *cache_mod.QSAStateBackend.supported_dtypes,
            torch.float16,
        ]
    if "float16" not in cache_mod.QSAStateBackend.supported_kv_cache_dtypes:
        cache_mod.QSAStateBackend.supported_kv_cache_dtypes = [
            *cache_mod.QSAStateBackend.supported_kv_cache_dtypes,
            "float16",
        ]

    # 2. Qwen4ExpQSAFlashAttentionImpl & Builder: bypass false FlashAttention checks on sm_75 & allow FP16.
    impl_cls = qsa_mod.Qwen4ExpQSAFlashAttentionImpl
    orig_impl_init = impl_cls.__init__
    builder_cls = qsa_mod.Qwen4ExpQSAMetadataBuilder
    orig_builder_init = builder_cls.__init__

    def _run_with_fa_bypass(fn, *args, **kwargs):
        from vllm.v1.attention.backends import flash_attn as fa_mod

        orig_fa_check = qsa_mod.is_flash_attn_varlen_func_available
        orig_fa_ver = getattr(fa_mod, "get_flash_attn_version", None)
        orig_fa_avail = getattr(fa_mod, "is_flash_attn_varlen_func_available", None)
        is_sm75 = torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0)
        # QSA never calls FlashAttention (it uses Triton QSA kernels); sm_75 lacks FA2.
        qsa_mod.is_flash_attn_varlen_func_available = lambda: True
        if is_sm75:
            if orig_fa_ver is not None:
                fa_mod.get_flash_attn_version = lambda *a, **kw: 2
            if orig_fa_avail is not None:
                fa_mod.is_flash_attn_varlen_func_available = lambda: True
        try:
            return fn(*args, **kwargs)
        finally:
            qsa_mod.is_flash_attn_varlen_func_available = orig_fa_check
            if is_sm75:
                if orig_fa_ver is not None:
                    fa_mod.get_flash_attn_version = orig_fa_ver
                if orig_fa_avail is not None:
                    fa_mod.is_flash_attn_varlen_func_available = orig_fa_avail

    @wraps(orig_builder_init)
    def builder_init(self, *args, **kwargs):
        return _run_with_fa_bypass(orig_builder_init, self, *args, **kwargs)

    builder_cls.__init__ = builder_init

    @wraps(orig_impl_init)
    def impl_init(self, *args, **kwargs):
        # Temporarily map "float16" -> "auto" past the upstream kv_cache_dtype guard if needed.
        if len(args) >= 7 and args[6] in ("float16", "half"):
            args = (*args[:6], "auto", *args[7:])
        elif kwargs.get("kv_cache_dtype") in ("float16", "half"):
            kwargs["kv_cache_dtype"] = "auto"
        return _run_with_fa_bypass(orig_impl_init, self, *args, **kwargs)

    impl_cls.__init__ = impl_init

    orig_forward_qsa = impl_cls.forward_qsa

    @wraps(orig_forward_qsa)
    def forward_qsa(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        token_to_req,
        use_prefill_config,
        output_gate,
        output_scale=None,
        output_block_scale=None,
    ):
        use_sm75 = query.dtype == torch.float16 or (
            query.is_cuda and torch.cuda.get_device_capability(query.device) < (8, 0)
        )
        if not use_sm75:
            return orig_forward_qsa(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                token_to_req,
                use_prefill_config,
                output_gate,
                output_scale=output_scale,
                output_block_scale=output_block_scale,
            )
        if getattr(layer, "kv_packed_layout", None) is not None:
            raise NotImplementedError(
                "KAILLM_QWEN4_QSA_KV_PACKING needs BF16 and sm_80 or later: "
                "the sm_75 QSA kernels only read a plain K/V cache"
            )
        from .qsa_sm75 import qsa_sparse_paged_attention_sm75

        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        qsa_sparse_paged_attention_sm75(
            query[:num_tokens],
            key_cache,
            value_cache,
            layer.topk_indices_buffer[:num_tokens],
            attn_metadata.block_table,
            token_to_req[:num_tokens],
            use_prefill_config,
            output[:num_tokens],
            output_gate=output_gate[:num_tokens],
        )
        return output

    impl_cls.forward_qsa = forward_qsa

    # 3. Qwen4ExpQSAAttention & QSAIndexer: allow FP16 model_config.dtype & disable BF16-only fused prepare.
    orig_qsa_init = qsa_mod.Qwen4ExpQSAAttention.__init__
    orig_idx_init = idx_mod.QSAIndexer.__init__

    @wraps(orig_idx_init)
    def idx_init(self, *, vllm_config, config, layer_id, rotary_emb, quant_config=None, prefix=""):
        orig_dtype = vllm_config.model_config.dtype
        if orig_dtype == torch.float16:
            vllm_config.model_config.dtype = torch.bfloat16
            try:
                orig_idx_init(
                    self,
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=layer_id,
                    rotary_emb=rotary_emb,
                    quant_config=quant_config,
                    prefix=prefix,
                )
            finally:
                vllm_config.model_config.dtype = orig_dtype
            self.use_fused_pre_indexer = False
            self.indexer_dtype = torch.float16
            # Ensure QSA key caches use FP16 (not BF16) on sm_75.
            for cache_name in ("raw_key_cache", "compressed_key_cache"):
                cache = getattr(self, cache_name, None)
                if cache is not None and hasattr(cache, "dtype"):
                    cache.dtype = torch.float16
            return
        orig_idx_init(
            self,
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=rotary_emb,
            quant_config=quant_config,
            prefix=prefix,
        )

    @wraps(orig_qsa_init)
    def qsa_init(self, *, vllm_config, config, layer_id, quant_config=None, reduce_results=True, prefix=""):
        # When fuse_indexer_projection=True (lora_config is None), Qwen4ExpQSAAttention
        # builds throw-away 3-shard QKVParallelLinear & QSAIndexer.index_qk_proj before
        # immediately replacing both with the 4-shard Qwen4ExpQSAQKVIndexerLinear.
        # Skip eager YAQA/compact materialization on those throw-away modules so only the
        # final 4-shard Qwen4ExpQSAQKVIndexerLinear consumes the packed qkv_proj shards.
        skip_temp = vllm_config.lora_config is None and _is_gguf_quant_config(quant_config)
        orig_qkv_cls = qsa_mod.QKVParallelLinear
        orig_idx_cls = qsa_mod.QSAIndexer

        def _make_temp_wrapper(cls):
            def _wrapped(*a, **kw):
                quant_config._qwen4_skip_yaqa_temp = True
                try:
                    return cls(*a, **kw)
                finally:
                    quant_config._qwen4_skip_yaqa_temp = False
            return _wrapped

        orig_dtype = vllm_config.model_config.dtype
        if skip_temp:
            qsa_mod.QKVParallelLinear = _make_temp_wrapper(orig_qkv_cls)
            qsa_mod.QSAIndexer = _make_temp_wrapper(orig_idx_cls)
        try:
            if orig_dtype == torch.float16:
                vllm_config.model_config.dtype = torch.bfloat16
                try:
                    orig_qsa_init(
                        self,
                        vllm_config=vllm_config,
                        config=config,
                        layer_id=layer_id,
                        quant_config=quant_config,
                        reduce_results=reduce_results,
                        prefix=prefix,
                    )
                finally:
                    vllm_config.model_config.dtype = orig_dtype
                self.kv_cache_torch_dtype = torch.float16
                self.use_fused_qsa_prepare = False
                # orig_qsa_init called QSAIndexer while model_config.dtype was temporarily
                # bfloat16, so enforce FP16 on the indexer and both QSA side caches here too!
                idx = getattr(self, "indexer", None)
                if idx is not None:
                    idx.use_fused_pre_indexer = False
                    idx.indexer_dtype = torch.float16
                    for cache_name in ("raw_key_cache", "compressed_key_cache"):
                        cache = getattr(idx, cache_name, None)
                        if cache is not None and hasattr(cache, "dtype"):
                            cache.dtype = torch.float16
                return
            orig_qsa_init(
                self,
                vllm_config=vllm_config,
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                reduce_results=reduce_results,
                prefix=prefix,
            )
        finally:
            if skip_temp:
                qsa_mod.QKVParallelLinear = orig_qkv_cls
                qsa_mod.QSAIndexer = orig_idx_cls

    idx_mod.QSAIndexer.__init__ = idx_init
    qsa_mod.Qwen4ExpQSAAttention.__init__ = qsa_init

    # 3b. QSAIndexer.forward: on sm < 80 / FP16 unfused path, provide pure-PyTorch FP32
    # `gemma_rmsnorm` fallback so `from flashinfer.norm import gemma_rmsnorm` never fails on Turing.
    orig_idx_forward = idx_mod.QSAIndexer.forward

    def _gemma_rmsnorm_torch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        rrms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        return (xf * rrms * (1.0 + weight.float())).to(x.dtype)

    @wraps(orig_idx_forward)
    def idx_forward_safe(self, *args, **kwargs):
        proj = args[0] if args else kwargs.get("projected_qk")
        need_fallback = (
            proj is not None
            and (
                proj.dtype == torch.float16
                or (proj.is_cuda and torch.cuda.get_device_capability(proj.device) < (8, 0))
            )
        )
        if not need_fallback:
            return orig_idx_forward(self, *args, **kwargs)
        import sys
        import types

        orig_fi = sys.modules.get("flashinfer")
        orig_fi_norm = sys.modules.get("flashinfer.norm")
        orig_fn = getattr(orig_fi_norm, "gemma_rmsnorm", None) if orig_fi_norm is not None else None
        if orig_fi_norm is not None:
            orig_fi_norm.gemma_rmsnorm = _gemma_rmsnorm_torch
        else:
            stub_norm = types.ModuleType("flashinfer.norm")
            stub_norm.gemma_rmsnorm = _gemma_rmsnorm_torch
            if orig_fi is None:
                stub_fi = types.ModuleType("flashinfer")
                stub_fi.norm = stub_norm
                sys.modules["flashinfer"] = stub_fi
            sys.modules["flashinfer.norm"] = stub_norm
        try:
            return orig_idx_forward(self, *args, **kwargs)
        finally:
            if orig_fi_norm is not None:
                if orig_fn is not None:
                    orig_fi_norm.gemma_rmsnorm = orig_fn
            else:
                sys.modules.pop("flashinfer.norm", None)
                if orig_fi is None:
                    sys.modules.pop("flashinfer", None)

    idx_mod.QSAIndexer.forward = idx_forward_safe

    # 4. Route QSA indexer scoring & warmup to sm75-safe path on sm < 80 / FP16.
    orig_select_decode = idx_ops.qsa_select_paged_decode
    orig_select_prefill = idx_ops.qsa_select_paged_prefill
    orig_warmup_qsa = qsa_ops.warmup_qsa_sparse_paged_attention
    orig_warmup_idx = idx_ops.warmup_qsa_mqa_paged_decode

    @wraps(orig_warmup_qsa)
    def warmup_qsa_safe(*args, **kwargs):
        if torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0):
            return
        return orig_warmup_qsa(*args, **kwargs)

    @wraps(orig_warmup_idx)
    def warmup_idx_safe(*args, **kwargs):
        if torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0):
            return
        return orig_warmup_idx(*args, **kwargs)

    @wraps(orig_select_decode)
    def select_decode_safe(*args, **kwargs):
        q = args[0] if args else kwargs["q"]
        if q.dtype != torch.float16 and (not q.is_cuda or torch.cuda.get_device_capability(q.device) >= (8, 0)):
            return orig_select_decode(*args, **kwargs)
        (
            q,
            k_cache,
            page_table,
            visible_blocks,
            token_topk,
            compress_ratio,
            decode_query_len,
            block_indices,
        ) = _bind_qsa_decode_args(*args, **kwargs)
        from .qsa_sm75 import qsa_mqa_logits_sm75

        num_rows = q.shape[0]
        if num_rows == 0:
            return
        block_topk = token_topk // compress_ratio
        columns = page_table.shape[1] * k_cache.shape[1]
        max_cols = max(columns, 1)
        logits = torch.full((num_rows, max_cols), float("-inf"), dtype=torch.float32, device=q.device)
        num_requests = num_rows // decode_query_len
        token_to_req = (
            torch.arange(num_requests, dtype=torch.int32, device=q.device)
            .repeat_interleave(decode_query_len)
        )
        qsa_mqa_logits_sm75(q, k_cache, page_table, token_to_req, visible_blocks, logits)
        k_eff = min(block_topk, max_cols)
        block_ids = torch.topk(logits, k_eff, dim=-1).indices.to(torch.int32)
        in_range = torch.arange(k_eff, device=q.device).unsqueeze(0) < visible_blocks[:num_rows].unsqueeze(1)
        block_ids = torch.where(in_range, block_ids, -1)
        block_indices[:, :k_eff].copy_(block_ids)
        if k_eff < block_topk:
            block_indices[:, k_eff:].fill_(-1)

    prefill_guard = _make_prefill_workspace_guard(idx_ops)

    # `qsa_select_paged_prefill` allocates its two workspaces (logits and top-k) before
    # writing any rows of `block_indices`, so a failed allocation leaves the output buffer
    # untouched and the call can be replayed cleanly with a smaller budget.
    # Re-entrancy guard falls back to the stock budget if a nested call ever occurs.
    prefill_in_flight = False

    def select_prefill_with_budget(budget_mib, args, kwargs):
        nonlocal prefill_in_flight
        if budget_mib is None:
            return orig_select_prefill(*args, **kwargs)
        if prefill_in_flight:
            logger.warning(
                "Qwen4 QSA prefill: re-entrant call, keeping the stock logits workspace"
            )
            return orig_select_prefill(*args, **kwargs)
        stock_envs = idx_ops.envs
        prefill_in_flight = True
        idx_ops.envs = _LogitsBudgetEnvs(stock_envs, budget_mib)
        try:
            return orig_select_prefill(*args, **kwargs)
        finally:
            idx_ops.envs = stock_envs
            prefill_in_flight = False

    @wraps(orig_select_prefill)
    def select_prefill_safe(*args, **kwargs):
        q = args[0] if args else kwargs["q"]
        if q.dtype != torch.float16 and (not q.is_cuda or torch.cuda.get_device_capability(q.device) >= (8, 0)):
            if prefill_guard.mode == "strict":
                return orig_select_prefill(*args, **kwargs)
            return prefill_guard.run(
                lambda budget_mib: select_prefill_with_budget(budget_mib, args, kwargs)
            )
        (
            q,
            k_cache,
            page_table,
            query_start_loc,
            visible_blocks,
            token_topk,
            compress_ratio,
            max_query_len,
            block_indices,
            max_seq_len,
        ) = _bind_qsa_prefill_args(*args, **kwargs)
        del max_query_len
        from .qsa_sm75 import qsa_mqa_logits_sm75

        num_rows = q.shape[0]
        if num_rows == 0:
            return
        block_topk = token_topk // compress_ratio
        columns = page_table.shape[1] * k_cache.shape[1]
        seq_blocks = (int(max_seq_len) + compress_ratio - 1) // compress_ratio
        max_cols = min(max(seq_blocks, 1), max(columns, 1))
        logits = torch.full((num_rows, max_cols), float("-inf"), dtype=torch.float32, device=q.device)
        rel_starts = query_start_loc - query_start_loc[0]
        row_idx = torch.arange(num_rows, device=q.device, dtype=rel_starts.dtype)
        token_to_req = torch.searchsorted(rel_starts[1:], row_idx, right=True).clamp_(
            0, max(page_table.shape[0] - 1, 0)
        ).to(torch.int32)
        qsa_mqa_logits_sm75(q, k_cache, page_table, token_to_req, visible_blocks[:num_rows], logits)
        k_eff = min(block_topk, max_cols)
        block_ids = torch.topk(logits, k_eff, dim=-1).indices.to(torch.int32)
        in_range = torch.arange(k_eff, device=q.device).unsqueeze(0) < visible_blocks[:num_rows].unsqueeze(1)
        block_ids = torch.where(in_range, block_ids, -1)
        block_indices[:, :k_eff].copy_(block_ids)
        if k_eff < block_topk:
            block_indices[:, k_eff:].fill_(-1)

    qsa_ops.warmup_qsa_sparse_paged_attention = warmup_qsa_safe
    idx_ops.warmup_qsa_mqa_paged_decode = warmup_idx_safe
    idx_ops.qsa_select_paged_decode = select_decode_safe
    idx_ops.qsa_select_paged_prefill = select_prefill_safe
    qsa_mod._kaillm_sm75_patched = True


def _patch_qsa_prepare_sm86(environ=None) -> None:
    """Opt-in fused QSA prepare on sm_86 with an FP8 main cache (see ``qsa_prepare_sm86``).

    ``KAILLM_QWEN4_QSA_PREPARE_CUDA`` unset or ``off`` patches nothing. ``auto`` wraps
    ``Qwen4ExpQSAAttention.__init__`` (after the sm_75 wrapper) to turn the fused prepare on
    where the release keeps it off, and routes the indexer's ``qsa_prepare`` through the
    sm_86 kernel for an FP8 cache. Every other call reaches the release launcher unchanged.
    """
    from .qsa_prepare_sm86 import OFF, Sm86PrepareRoute, prepare_mode

    mode = prepare_mode(environ)
    if mode == OFF:
        return
    from vllm.models.qwen4_exp.nvidia import indexer_qsa as idx_mod
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod

    if getattr(idx_mod, "_kaillm_qsa_prepare_sm86", None) is not None:
        return
    route = Sm86PrepareRoute(mode=mode)
    release_prepare = idx_mod.qsa_prepare
    orig_init = qsa_mod.Qwen4ExpQSAAttention.__init__

    @wraps(orig_init)
    def qsa_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        try:
            if torch.cuda.is_available():
                capability = tuple(torch.cuda.get_device_capability())
                device = torch.device("cuda", torch.cuda.current_device())
            else:
                capability, device = None, torch.device("cpu")
            route.maybe_enable(self, capability, device)
        except Exception:  # noqa: BLE001 - the release path must stay usable
            logger.exception("Qwen4 QSA prepare sm86: layer check failed, release path kept")

    @wraps(release_prepare)
    def qsa_prepare(*args, **kwargs):
        return route.dispatch(release_prepare, args, kwargs)

    qsa_mod.Qwen4ExpQSAAttention.__init__ = qsa_init
    idx_mod.qsa_prepare = qsa_prepare
    idx_mod._kaillm_qsa_prepare_sm86 = route
    logger.info("Qwen4 QSA prepare sm86: hook installed (%s=%s)", "KAILLM_QWEN4_QSA_PREPARE_CUDA", mode)


def _patch_gdn_sm75() -> None:
    """Route GDN chunk prefill on sm < 80 to pure-PyTorch FP32 cuBLAS (zero Triton tl.dot/mma.sync)."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() >= (8, 0):
        return
    try:
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
    except ImportError:
        return
    if not getattr(gdn, "_kaillm_sm75_gdn_patched", False):
        orig_chunk = getattr(gdn, "fla_chunk_gated_delta_rule", None)
        if orig_chunk is not None:
            @wraps(orig_chunk)
            def chunk_sm75(*args, **kwargs):
                q = args[0] if args else kwargs.get("q")
                if q is not None and q.is_cuda and torch.cuda.get_device_capability(q.device) < (8, 0):
                    from .qsa_sm75 import chunk_gated_delta_rule_sm75

                    return chunk_gated_delta_rule_sm75(*args, **kwargs)
                return orig_chunk(*args, **kwargs)

            gdn.fla_chunk_gated_delta_rule = chunk_sm75
            try:
                from vllm.third_party.flash_linear_attention.ops import chunk as fla_chunk_mod

                if getattr(fla_chunk_mod, "chunk_gated_delta_rule", None) is orig_chunk:
                    fla_chunk_mod.chunk_gated_delta_rule = chunk_sm75
            except ImportError:
                pass
            # Also intercept ChunkGatedDeltaRule.forward_native / forward_cuda if present.
            chunk_op_cls = getattr(gdn, "ChunkGatedDeltaRule", None)
            if chunk_op_cls is not None:
                for meth_name in ("forward_native", "forward_cuda"):
                    orig_m = getattr(chunk_op_cls, meth_name, None)
                    if callable(orig_m):
                        def _make_sm75_meth(fn):
                            @wraps(fn)
                            def _wrapped(self_op, *a, **kw):
                                q = a[0] if a else kw.get("q")
                                if q is not None and q.is_cuda and torch.cuda.get_device_capability(q.device) < (8, 0):
                                    from .qsa_sm75 import chunk_gated_delta_rule_sm75

                                    return chunk_gated_delta_rule_sm75(*a, **kw)
                                return fn(self_op, *a, **kw)
                            return _wrapped
                        setattr(chunk_op_cls, meth_name, _make_sm75_meth(orig_m))
        gdn._kaillm_sm75_gdn_patched = True

    # Skip FLA Triton GDN warmup on sm < 80 so TU116 NO_TC never launches tl.dot kernels at boot.
    try:
        from vllm.model_executor.warmup import qwen_triton_warmup as qtw

        if not getattr(qtw, "_kaillm_sm75_patched", False):
            for attr in dir(qtw):
                if attr.startswith("warmup_") and callable(getattr(qtw, attr)):
                    orig_w = getattr(qtw, attr)

                    def _make_noop(fn):
                        @wraps(fn)
                        def _wrapped(*a, **kw):
                            if torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0):
                                return
                            return fn(*a, **kw)
                        return _wrapped

                    setattr(qtw, attr, _make_noop(orig_w))
            qtw._kaillm_sm75_patched = True
    except ImportError:
        pass


def _is_qwen4_draft(model) -> bool:
    return type(model).__name__ == "Qwen4ExpMTP"


def _apply_draft_graph_policy(speculator, cudagraph_mode) -> str | None:
    """Downgrade the draft's CUDA graph managers per `draft_graphs.draft_graph_policy`.

    Only the Qwen4-Exp MTP draft is touched; the target model runner keeps its graphs.
    Returns the policy applied, or None when the speculator is not a Qwen4 draft.
    """
    from .draft_graphs import (
        CAPTURE_ALL,
        DRAFT_EAGER,
        draft_graph_policy,
        module_has_host_experts,
    )

    model = getattr(speculator, "model", None)
    if model is None or not _is_qwen4_draft(model):
        return None
    policy, reason = draft_graph_policy(module_has_host_experts(model))
    if policy == CAPTURE_ALL or not cudagraph_mode:
        return policy
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.cudagraph_utils import (
        SpeculatorCudaGraphManager,
    )

    speculator.prefill_cudagraph_manager = SpeculatorCudaGraphManager(
        speculator.vllm_config,
        speculator.device,
        CUDAGraphMode.NONE,
        speculator.num_speculative_steps + 1,
    )
    if policy == DRAFT_EAGER:
        speculator.decode_cudagraph_manager = SpeculatorCudaGraphManager(
            speculator.vllm_config,
            speculator.device,
            CUDAGraphMode.NONE,
            decode_query_len=1,
        )
    msg = (
        f"kaiLLM qwen4: MTP draft CUDA graphs -> {policy} "
        f"(draft prefill eager{', draft decode eager' if policy == DRAFT_EAGER else ''}; "
        f"target graphs unchanged): {reason}"
    )
    print(msg, file=sys.stderr, flush=True)
    logger.info("%s", msg)
    return policy


def _patch_mtp_draft_cudagraphs() -> None:
    """Hook the target-dependent AR speculator so the Qwen4 MTP draft cannot break capture."""
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as spec_mod

    cls = spec_mod.TargetDependentARSpeculator
    if getattr(cls, "_kaillm_qwen4_draft_graphs", False):
        return
    orig_init_cg = cls.init_cudagraph_manager

    @wraps(orig_init_cg)
    def init_cudagraph_manager(self, cudagraph_mode):
        orig_init_cg(self, cudagraph_mode)
        _apply_draft_graph_policy(self, cudagraph_mode)

    cls.init_cudagraph_manager = init_cudagraph_manager
    cls._kaillm_qwen4_draft_graphs = True


def _device_capability(dev) -> tuple[int, int] | None:
    try:
        return tuple(torch.cuda.get_device_capability(dev))
    except Exception:  # noqa: BLE001 - no CUDA device: the gate stays closed
        return None


def _patch_moe_grouped(environ=None) -> bool:
    """Route 33..255-route ITQ MoE GEMVs to the expert-grouped kernels (KAILLM_QWEN4_MOE_GROUPED).

    Off by default. ``auto`` acts on sm86 only. The choice depends on shapes alone, so it
    is stable under CUDA graphs; the first failure logs an error and goes back to the
    current dispatch for the rest of the process.
    """
    from . import moe_grouped as mg

    env = os.environ if environ is None else environ
    mode = mg.parse_mode(env)
    if mode == mg.OFF:
        return False
    from . import moe as moe_mod

    if getattr(moe_mod, "_kaillm_moe_grouped_patched", False):
        return True
    cfg = mg.GroupedConfig.from_env(env)
    orig = moe_mod._qwen4_itq_gemv
    caps: dict[str, tuple[int, int] | None] = {}
    state = {"failed": False}

    @wraps(orig)
    def _gemv(st, xq, xs, rows_act, ids32, R, act_div, dev, stream):
        if not state["failed"]:
            key = str(dev)
            if key not in caps:
                caps[key] = _device_capability(dev)
            if mg.device_enabled(mode, caps[key]):
                kernel = mg.select_kernel(int(R), int(st.E), int(st.m), int(st.n), cfg)
                if kernel is not None:
                    try:
                        return moe_mod._qwen4_itq_gemv_grouped(
                            st, xq, xs, rows_act, ids32, R, act_div, dev, stream, mg.bm_of(kernel)
                        )
                    except Exception:  # noqa: BLE001 - fall back to the measured dispatch
                        state["failed"] = True
                        logger.exception(
                            "Qwen4 grouped MoE: %s failed at R=%d E=%d m=%d n=%d; "
                            "back to the current dispatch for this process",
                            kernel, int(R), int(st.E), int(st.m), int(st.n),
                        )
        return orig(st, xq, xs, rows_act, ids32, R, act_div, dev, stream)

    moe_mod._qwen4_itq_gemv = _gemv
    moe_mod._kaillm_moe_grouped_patched = True
    logger.info("Qwen4 grouped MoE: %s", mg.describe(mode, cfg))
    return True


def _itq_stages_by_layer(model) -> tuple[list[list], int, int]:
    """``([layer] -> [gate_up, down] stages, E, top_k)`` of the Qwen4 ITQ experts of ``model``."""
    from .moe import Qwen4ITQExperts

    layers = getattr(getattr(model, "model", None), "layers", None) or []
    out: list[list] = []
    E = top_k = 0
    for layer in layers:
        ex = getattr(getattr(layer, "mlp", None), "experts", None)
        if isinstance(ex, Qwen4ITQExperts) and ex.itq_gate_up is not None and ex.itq_down is not None:
            out.append([ex.itq_gate_up, ex.itq_down])
            E = int(ex.itq_gate_up.E)
            top_k = int(getattr(ex, "top_k", 0) or top_k)
        else:
            out.append([])
    return out, E, top_k


def _after_itq_load(model, settings, state) -> None:
    """Profile counters and hot/cold placement once the ITQ stages of ``model`` exist."""
    import atexit

    from . import moe as moe_mod
    from . import moe_offload as mo

    stages, E, top_k = _itq_stages_by_layer(model)
    if not any(stages):
        return
    L = len(stages)
    key = mo.profile_key(L)
    if settings.mode != mo.OFF:
        if settings.profile_in is None:
            log = logger.error if settings.mode == mo.ON else logger.info
            log("Qwen4 expert offload: %s set without %s, every expert stays in VRAM",
                mo.MODE_ENV, mo.PROFILE_IN_ENV)
        else:
            try:
                profile = mo.load_profile(settings.profile_in, L, E)
            except (OSError, ValueError) as exc:
                log = logger.error if settings.mode == mo.ON else logger.warning
                log("Qwen4 expert offload: profile %s unusable (%s), every expert stays in VRAM",
                    settings.profile_in, exc)
            else:
                from ..inkling.expert_offload import _proc_mem_available_bytes

                summary = mo.apply_placement(
                    stages, profile, settings, _proc_mem_available_bytes(),
                    mo.read_cgroup_headroom(), top_k,
                )
                logger.info(
                    "Qwen4 expert offload (%s, coverage %.2f): planned %.2f GiB to host, freed %.2f GiB "
                    "VRAM over %d stages, host room %.2f GiB, ~%.1f MiB over PCIe per decode token%s",
                    settings.mode, settings.coverage, summary["planned_cold_bytes"] / mo.GIB,
                    summary["freed_bytes"] / mo.GIB, summary["stages"], summary["host_room_bytes"] / mo.GIB,
                    summary["pcie_bytes_per_decode_token"] / mo.MIB,
                    f" ({summary['refused']} refused)" if "refused" in summary else "",
                )
    if settings.profile_out is not None and state.get("profiler") is None:
        dev = stages[next(i for i, s in enumerate(stages) if s)][0].words.device
        if dev.type != "cuda":
            return
        prof = mo.ActivationProfiler(key, L, E, dev, settings.profile_out, settings.profile_every_s)
        index = {id(s[0]): i for i, s in enumerate(stages) if s}
        orig_run = moe_mod.run_fused_qwen4_itq_pair
        from ..inkling.itq_moe import DECODE_ROWS

        @wraps(orig_run)
        def _run_counted(gu, dn, x, ids, weights):
            layer = index.get(id(gu))
            if layer is not None:
                prof.count(layer, mo.DECODE if ids.numel() <= DECODE_ROWS else mo.PREFILL, ids)
            return orig_run(gu, dn, x, ids, weights)

        moe_mod.run_fused_qwen4_itq_pair = _run_counted
        state["profiler"] = prof
        atexit.register(prof.close)
        logger.info("Qwen4 expert profile: counting routes of %s into %s every %.0f s",
                    key, settings.profile_out, settings.profile_every_s)


def _patch_moe_offload(environ=None) -> bool:
    """Expert activation profile and VRAM/host placement (KAILLM_QWEN4_MOE_OFFLOAD, off by default)."""
    from . import moe_offload as mo

    env = os.environ if environ is None else environ
    settings = mo.OffloadSettings.from_env(env)
    if not settings.active:
        return False
    from . import moe as moe_mod

    if getattr(moe_mod, "_kaillm_moe_offload_patched", False):
        return True
    orig_load = moe_mod.load_qwen4_itq_and_comp
    state: dict = {}

    @wraps(orig_load)
    def _load(model, device):
        result = orig_load(model, device)
        try:
            _after_itq_load(model, settings, state)
        except Exception:  # noqa: BLE001 - placement is optional; the loaded stages are intact
            logger.exception("Qwen4 expert offload: placement skipped, every expert stays in VRAM")
        return result

    moe_mod.load_qwen4_itq_and_comp = _load
    moe_mod._kaillm_moe_offload_patched = True
    return True


def _patch_qsa_tiles_sm86(environ=None, qsa_ops=None) -> bool:
    """Measured sm86 QSA attention tiles over upstream ``_select_config`` (KAILLM_QWEN4_QSA_TILES).

    Off by default. ``auto`` acts on sm86 only, ``on`` on any card; both need the tile file
    of the GPU sweep (KAILLM_QWEN4_QSA_TILES_FILE): without it nothing is installed. A call no
    entry matches, a result of an unknown shape or any failure leaves the upstream tiles.
    """
    import inspect
    import sys

    from . import qsa_tiles_sm86 as qt

    env = os.environ if environ is None else environ
    mode = qt.parse_mode(env)
    if mode == qt.OFF:
        return False
    path = env.get(qt.FILE_ENV, "").strip()
    if not path:
        log = logger.error if mode == qt.ON else logger.info
        log("Qwen4 QSA tiles: %s=%s without %s, upstream tiles kept", qt.MODE_ENV, mode, qt.FILE_ENV)
        return False
    try:
        entries = qt.load_table(path)
    except (OSError, ValueError) as exc:
        logger.error("Qwen4 QSA tiles: %s unusable (%s), upstream tiles kept", path, exc)
        return False
    if qsa_ops is None:
        from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
    if getattr(qsa_ops, "_kaillm_qsa_tiles_patched", False):
        return True
    orig = getattr(qsa_ops, "_select_config", None)
    if orig is None or not callable(orig):
        logger.warning("Qwen4 QSA tiles: this vLLM has no ops.qsa._select_config, upstream tiles kept")
        return False
    try:
        sig = inspect.signature(orig)
    except (TypeError, ValueError):
        logger.warning("Qwen4 QSA tiles: _select_config signature unreadable, upstream tiles kept")
        return False
    state: dict = {"enabled": None, "failed": False, "warned": set(), "applied": set()}

    @wraps(orig)
    def _select_config(*args, **kwargs):
        result = orig(*args, **kwargs)
        if state["failed"]:
            return result
        try:
            if state["enabled"] is None:
                cap = _device_capability(torch.cuda.current_device()) if torch.cuda.is_available() else None
                state["enabled"] = qt.device_enabled(mode, cap)
            if not state["enabled"]:
                return result
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            entry = qt.match_entry(bound.arguments, entries)
            if entry is None:
                return result
            try:
                new = qt.apply_overrides(result, entry["set"])
            except (KeyError, TypeError) as exc:
                tag = str(exc)
                if tag not in state["warned"]:
                    state["warned"].add(tag)
                    logger.warning("Qwen4 QSA tiles: entry %s not applied (%s)", entry["match"], exc)
                return result
            tag = repr(sorted(entry["match"].items()))
            if tag not in state["applied"]:
                state["applied"].add(tag)
                logger.info("Qwen4 QSA tiles: %s -> %s (upstream %s)", entry["match"], entry["set"], result)
            return new
        except Exception:  # noqa: BLE001 - upstream tiles for the rest of the process
            state["failed"] = True
            logger.exception("Qwen4 QSA tiles: override failed, upstream tiles for this process")
            return result

    # Modules that imported the function by name keep their own reference: rebind those too.
    rebound = []
    for name, mod in list(sys.modules.items()):
        if mod is not None and name.startswith("vllm.models.qwen4_exp") and getattr(mod, "_select_config", None) is orig:
            mod._select_config = _select_config
            rebound.append(name)
    if getattr(qsa_ops, "_select_config", None) is not _select_config:
        qsa_ops._select_config = _select_config
        rebound.append(getattr(qsa_ops, "__name__", "ops.qsa"))
    qsa_ops._kaillm_qsa_tiles_patched = True
    logger.info("Qwen4 QSA tiles: %s, %d entries from %s, bound in %s", mode, len(entries), path, rebound)
    return True


def install() -> None:
    """Install all Qwen4-Exp GGUF runtime hooks (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        _patch_ngram_embedding()
        _patch_quant_embed_and_hc_dtype()
        _patch_qsa_sm75()
        _patch_gdn_sm75()
    except ImportError:
        # Older vLLM builds without vllm.models.qwen4_exp (e.g. CPU unit-test env).
        return
    try:
        _patch_qsa_prepare_sm86()
    except Exception:  # noqa: BLE001 - an opt-in kernel must never stop the server from starting
        logger.exception("Qwen4 QSA prepare sm86: hook not installed, release path kept")
    try:
        _patch_mtp_draft_cudagraphs()
    except ImportError:
        # vLLM without the model runner v2 target-dependent speculator.
        pass
    try:
        from . import prefill_metrics

        prefill_metrics.install()
    except Exception:  # noqa: BLE001 - a metric must never stop the server from starting
        logger.exception("Qwen4 QSA prefill workspace: metrics not installed")
    try:
        _patch_moe_grouped()
    except Exception:  # noqa: BLE001 - an optional kernel choice must never stop the server
        logger.exception("Qwen4 grouped MoE: hook not installed, current dispatch kept")
    try:
        _patch_moe_offload()
    except Exception:  # noqa: BLE001 - optional placement must never stop the server
        logger.exception("Qwen4 expert offload: hook not installed, every expert stays in VRAM")
    try:
        _patch_qsa_tiles_sm86()
    except Exception:  # noqa: BLE001 - optional tiles must never stop the server
        logger.exception("Qwen4 QSA tiles: hook not installed, upstream tiles kept")
    _INSTALLED = True
