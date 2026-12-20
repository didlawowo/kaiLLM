# SPDX-License-Identifier: Apache-2.0
"""Qwen4-Exp (`qwen4exp`) GGUF tensor mappings, transforms, and zero-VRAM Engram wiring."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable
from pathlib import Path

import gguf
import numpy as np
import torch
from vllm.logger import init_logger

from ..inkling.comp import is_comp_tensor
from ..qwen35_metadata import (
    QWEN35_GDN_NORM_DTYPE,
    QWEN35_GDN_NORM_IMPL,
)
from ..qwen4.engram import dequantize_engram_rows, effective_host_mem_bytes
from ..qwen4_metadata import (
    configure_qwen4_gguf_norm,
    qwen4_config_dict,
    read_gguf_header_full,
    resolve_qwen4_shards,
)
from ..qwen4_vision import (
    PATCH_EMBED_PROJ,
    PATCH_EMBED_SLICES,
    detect_mmproj,
    fuse_patch_embed,
    name_map as qwen4_vision_name_map,
)
from ..weight_utils import (
    SCALAR_GGUF_TYPES,
    _evict_gguf_reader_pages,
    gguf_quant_weights_iterator_multi,
    gguf_tensor_views,
)
from ..yaqa_gguf import read_yaqa_profile
from .base import BaseGGUFWeightsAdapter, GGUFLoadSpec
from .qwen35 import qwen35_v_head_permutations

logger = init_logger(__name__)


def _mixed_expert_gate_up_layers(
    tensor_meta: dict[str, dict], num_hidden_layers: int
) -> list[int]:
    """Decoder layers whose GGUF gate and up experts use different quant types."""
    layers = []
    for layer in range(num_hidden_layers):
        gate = tensor_meta.get(f"blk.{layer}.ffn_gate_exps.weight")
        up = tensor_meta.get(f"blk.{layer}.ffn_up_exps.weight")
        if gate is not None and up is not None and gate["tensor_type"] != up["tensor_type"]:
            layers.append(layer)
    return layers


def _split_mixed_gate_up_experts(decoder_layers, layer_ids: list[int]) -> None:
    """Give each listed decoder layer separate gate and up GGUF expert storage.

    Layers whose gate and up experts share a quant type keep the fused w13.
    """
    from ..quantization.fused_moe import enable_mixed_gguf_gate_up

    split = []
    for layer_idx in layer_ids:
        layer = decoder_layers[layer_idx] if layer_idx < len(decoder_layers) else None
        routed = (
            next((m for m in layer.modules() if "w13_qweight" in m._parameters), None)
            if layer is not None
            else None
        )
        if routed is None:
            print(
                f"kaiLLM qwen4: layer {layer_idx} mixes GGUF gate/up expert quant types "
                "but has no GGUF routed experts to split",
                file=sys.stderr,
                flush=True,
            )
            continue
        enable_mixed_gguf_gate_up(routed)
        split.append(layer_idx)
    if split:
        print(
            f"kaiLLM qwen4: split GGUF gate/up expert storage for mixed-quant layers {split}",
            file=sys.stderr,
            flush=True,
        )


_QSA_LAYER_TYPES = frozenset(("indexed_attention", "qwen_sparse_attention", "full_attention"))

# All 13 GemmaRMSNorm weight classes in Qwen4-Exp (llama.cpp adds +1.0 on export).
# Explicitly excludes `linear_attn.norm.weight` (RMSNormGated uses w, not 1 + w).
QWEN4_GEMMA_NORM_SUFFIXES = (
    ".hc_norm.weight",
    ".self_attn.q_norm.weight",
    ".self_attn.k_norm.weight",
    ".self_attn.indexer.q_layernorm.weight",
    ".self_attn.indexer.k_layernorm.weight",
    ".ple.norm_key.weight",
    ".ple.norm_query.weight",
    ".ple.norm_conv.weight",
    ".pre_fc_norm_embedding.weight",
    ".pre_fc_norm_hidden.weight",
)

# GatedResidual hyper-connection linear weights (instantiated with quant_config=None).
QWEN4_HC_LINEAR_SUFFIXES = (
    ".input_mix_weight_down.weight",
    ".block_inject_weight.weight",
    ".input_mix_weight_up.weight",
)

_SCALAR_DTYPE_TO_QTYPE = {
    torch.float32: int(gguf.GGMLQuantizationType.F32),
    torch.float16: int(gguf.GGMLQuantizationType.F16),
    torch.bfloat16: int(gguf.GGMLQuantizationType.BF16),
}


def _module_name(target: str) -> str:
    """Module owning a mapped parameter (`visual.merger.norm`, `visual.patch_embed.proj`)."""
    for slice_suffix in (".t0", ".t1"):
        if target.endswith(slice_suffix):
            target = target[: -len(slice_suffix)]
            break
    return target.rsplit(".", 1)[0]

_COMMON_LAYER_SUFFIXES = {
    "hc_attn_norm.weight": "attn_hyper_connection.hc_norm.weight",
    "hc_attn_down.weight": "attn_hyper_connection.input_mix_weight_down.weight",
    "hc_attn_inject.weight": "attn_hyper_connection.block_inject_weight.weight",
    "hc_attn_up.weight": "attn_hyper_connection.input_mix_weight_up.weight",
    "hc_ffn_norm.weight": "mlp_hyper_connection.hc_norm.weight",
    "hc_ffn_down.weight": "mlp_hyper_connection.input_mix_weight_down.weight",
    "hc_ffn_inject.weight": "mlp_hyper_connection.block_inject_weight.weight",
    "hc_ffn_up.weight": "mlp_hyper_connection.input_mix_weight_up.weight",
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
    "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
    "ffn_gate_exps.weight": "mlp.experts.0.gate_proj.weight",
    "ffn_up_exps.weight": "mlp.experts.0.up_proj.weight",
    "ffn_down_exps.weight": "mlp.experts.0.down_proj.weight",
}

_GDN_LAYER_SUFFIXES = {
    "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
    "attn_gate.weight": "linear_attn.in_proj_z.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_a": "linear_attn.A_log",
    "ssm_norm.weight": "linear_attn.norm.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight",
}

_QSA_LAYER_SUFFIXES = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "indexer.q_norm.weight": "self_attn.indexer.q_layernorm.weight",
    "indexer.k_norm.weight": "self_attn.indexer.k_layernorm.weight",
    "indexer.index_qk_proj.weight": "self_attn.indexer.index_qk_proj.weight",
}

_PLE_LAYER_SUFFIXES = {
    "ple_key.weight": "ple.key_proj.weight",
    "ple_value.weight": "ple.value_proj.weight",
    "ple_norm_key.weight": "ple.norm_key.weight",
    "ple_norm_query.weight": "ple.norm_query.weight",
    "ple_norm_conv.weight": "ple.norm_conv.weight",
    "ple_conv1d.weight": "ple.conv1d.weight",
}


def qwen4_name_map(
    num_layers: int,
    layer_types: list[str] | tuple[str, ...],
    ple_layer_ids: list[int] | tuple[int, ...] = (),
) -> dict[str, str]:
    """Build GGUF -> HF/vLLM weight name map for main `Qwen4ExpForCausalLM`."""
    mapping = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output.weight": "lm_head.weight",
        "output_hc_norm.weight": "model.hyper_connection_mixer.hc_norm.weight",
        "output_hc_down.weight": "model.hyper_connection_mixer.input_mix_weight_down.weight",
        "output_hc_up.weight": "model.hyper_connection_mixer.input_mix_weight_up.weight",
    }
    ple_set = set(int(x) for x in ple_layer_ids)
    for layer in range(num_layers):
        src = f"blk.{layer}."
        dst = f"model.layers.{layer}."
        for k, v in _COMMON_LAYER_SUFFIXES.items():
            mapping[src + k] = dst + v
        kind = layer_types[layer]
        if kind == "linear_attention":
            for k, v in _GDN_LAYER_SUFFIXES.items():
                mapping[src + k] = dst + v
        elif kind in _QSA_LAYER_TYPES:
            for k, v in _QSA_LAYER_SUFFIXES.items():
                mapping[src + k] = dst + v
        else:
            raise ValueError(f"Unsupported Qwen4 layer type at layer {layer}: {kind!r}")
        if (layer + 1) in ple_set:
            for k, v in _PLE_LAYER_SUFFIXES.items():
                mapping[src + k] = dst + v
    return mapping


def qwen4_mtp_name_map(num_layers: int, num_mtp_layers: int = 1) -> dict[str, str]:
    """Build GGUF -> HF/vLLM weight name map for native `Qwen4ExpMTP` (`blk.<num_layers>`)."""
    mtp0 = f"blk.{num_layers}."
    mapping = {
        "output.weight": "lm_head.weight",
        mtp0 + "nextn.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
        mtp0 + "nextn.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
        mtp0 + "nextn.fc_embedding.weight": "mtp.fc_embedding.weight",
        mtp0 + "nextn.fc_hidden.weight": "mtp.fc_hidden.weight",
        mtp0 + "nextn.hc_head_norm.weight": "mtp.hyper_connection_mixer.hc_norm.weight",
        mtp0 + "nextn.hc_head_down.weight": "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        mtp0 + "nextn.hc_head_up.weight": "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    }
    for mtp_idx in range(num_mtp_layers):
        src = f"blk.{num_layers + mtp_idx}."
        dst = f"mtp.layers.{mtp_idx}."
        for k, v in _COMMON_LAYER_SUFFIXES.items():
            mapping[src + k] = dst + v
        for k, v in _QSA_LAYER_SUFFIXES.items():
            mapping[src + k] = dst + v
    return mapping


def qwen4_fused_row_splits(
    text_config,
    tensor_shapes: dict[str, tuple[int, ...]],
    names: set[str],
    *,
    is_mtp: bool = False,
    num_mtp_layers: int = 1,
) -> dict[str, tuple[tuple[str, int], ...]]:
    """Resolve contiguous fused GDN (`attn_qkv_gate`, `ssm_beta_alpha`) & HC (`hc_*_down_inject`) splits."""
    splits: dict[str, tuple[tuple[str, int], ...]] = {}
    hc_lowrank = int(text_config.hc_lowrank)
    hc_count = int(text_config.hc_count)
    hidden = int(text_config.hidden_size)
    hc_hidden = hidden * hc_count

    layer_indices = (
        range(text_config.num_hidden_layers, text_config.num_hidden_layers + num_mtp_layers)
        if is_mtp
        else range(text_config.num_hidden_layers)
    )
    for layer in layer_indices:
        prefix = f"blk.{layer}."
        # Hyper-Connections fused down + inject: [hc_count*H, hc_lowrank + hc_count]
        for kind in ("hc_attn", "hc_ffn"):
            src = f"{prefix}{kind}_down_inject.weight"
            if src not in tensor_shapes:
                continue
            targets = (f"{prefix}{kind}_down.weight", f"{prefix}{kind}_inject.weight")
            if names.intersection(targets):
                raise ValueError(f"Both fused and split GGUF HC projections present: {src}")
            shape = tensor_shapes[src]
            if len(shape) != 2 or int(shape[0]) != hc_hidden or int(shape[1]) != hc_lowrank + hc_count:
                raise ValueError(f"Invalid GGUF HC down+inject shape for {src}: {tuple(shape)}")
            splits[src] = ((targets[0], hc_lowrank), (targets[1], hc_count))

        if is_mtp or text_config.layer_types[layer] != "linear_attention":
            continue
        # GDN fused QKV+gate and beta+alpha
        v_heads = int(text_config.linear_num_value_heads)
        v_rows = v_heads * int(text_config.linear_value_head_dim)
        qk_rows = 2 * int(text_config.linear_num_key_heads) * int(text_config.linear_key_head_dim)
        for fused, first, second, sizes in (
            ("attn_qkv_gate", "attn_qkv", "attn_gate", (qk_rows + v_rows, v_rows)),
            ("ssm_beta_alpha", "ssm_beta", "ssm_alpha", (v_heads, v_heads)),
        ):
            src = f"{prefix}{fused}.weight"
            if src not in tensor_shapes:
                continue
            targets = (f"{prefix}{first}.weight", f"{prefix}{second}.weight")
            if names.intersection(targets):
                raise ValueError(f"Both fused and split GGUF GDN projections present: {src}")
            shape = tensor_shapes[src]
            if len(shape) != 2 or int(shape[0]) != hidden or int(shape[1]) != sum(sizes):
                raise ValueError(f"Invalid GGUF GDN projection shape for {src}: {tuple(shape)}")
            splits[src] = tuple(zip(targets, sizes))
    return splits


def qwen4_indexer_row_concats(
    text_config,
    tensor_shapes: dict[str, tuple[int, ...]],
    names: set[str],
    *,
    is_mtp: bool = False,
    num_mtp_layers: int = 1,
) -> dict[str, tuple[str, ...]]:
    """Combine separate `indexer.q_proj` + `indexer.k_proj` into `indexer.index_qk_proj`."""
    concats: dict[str, tuple[str, ...]] = {}
    layer_indices = (
        range(text_config.num_hidden_layers, text_config.num_hidden_layers + num_mtp_layers)
        if is_mtp
        else range(text_config.num_hidden_layers)
    )
    for layer in layer_indices:
        if not is_mtp and text_config.layer_types[layer] not in _QSA_LAYER_TYPES:
            continue
        prefix = f"blk.{layer}.indexer."
        q_name = prefix + "q_proj.weight"
        k_name = prefix + "k_proj.weight"
        dst_name = prefix + "index_qk_proj.weight"
        if dst_name in names:
            continue
        if q_name in tensor_shapes and k_name in tensor_shapes:
            concats[dst_name] = (q_name, k_name)
    return concats


def qwen4_mtp_col_splits(
    text_config,
    tensor_shapes: dict[str, tuple[int, ...]],
    names: set[str],
) -> dict[str, tuple[tuple[str, int], ...]]:
    """Split `blk.<L>.nextn.eh_proj.weight [2H, H]` -> `[fc_embedding | fc_hidden]`."""
    prefix = f"blk.{text_config.num_hidden_layers}.nextn."
    src = prefix + "eh_proj.weight"
    if src not in tensor_shapes:
        return {}
    targets = (prefix + "fc_embedding.weight", prefix + "fc_hidden.weight")
    if names.intersection(targets):
        return {}
    hidden = int(text_config.hidden_size)
    shape = tensor_shapes[src]
    if len(shape) != 2 or int(shape[0]) != 2 * hidden or int(shape[1]) != hidden:
        raise ValueError(f"Invalid Qwen4 MTP eh_proj shape for {src}: {tuple(shape)}")
    return {src: ((targets[0], hidden), (targets[1], hidden))}


def is_qwen4_mtp(config) -> bool:
    archs = getattr(config, "architectures", None) or []
    text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
    return "Qwen4ExpMTP" in archs or getattr(text_cfg, "model_type", None) == "qwen4_exp_mtp"


def _drop_file_page_cache(paths: Iterable[str]) -> None:
    """Advise the OS to evict read-once GGUF shard page cache during low-RAM CPU offload."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    for path in paths:
        try:
            fd = os.open(str(path), os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        finally:
            os.close(fd)


def _tensor_nbytes(shape: tuple[int, ...], qtype: gguf.GGMLQuantizationType) -> int:
    n_elems = 1
    for d in shape:
        n_elems *= int(d)
    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    if n_elems % block_size != 0:
        raise ValueError(f"Tensor elements {n_elems} not divisible by block_size {block_size} for {qtype.name}")
    return (n_elems // block_size) * type_size


def _dequantize_linear_weight(
    qweight: torch.Tensor, qtype_id: int, out_cols: int, target_dtype: torch.dtype
) -> torch.Tensor:
    qtype = gguf.GGMLQuantizationType(int(qtype_id))
    rows = int(qweight.shape[0])
    if qtype.name in ("Q8_0", "IQ4_NL", "F32", "F16", "BF16"):
        return dequantize_engram_rows(qweight, qtype.name, out_cols, target_dtype)
    if torch.cuda.is_available():
        try:
            from .. import ops

            dev = torch.device("cuda", torch.cuda.current_device())
            q_dev = qweight.to(dev, non_blocking=False).contiguous()
            return ops.ggml_dequantize(q_dev, int(qtype_id), rows, out_cols, target_dtype)
        except Exception:
            pass
    arr = np.ascontiguousarray(qweight.detach().cpu().numpy())
    deq = gguf.quants.dequantize(arr, qtype)
    return torch.from_numpy(np.ascontiguousarray(deq)).reshape(rows, out_cols).to(target_dtype)


def _try_block_permute_columns(
    weight: torch.Tensor, qtype_id: int, columns: torch.Tensor
) -> torch.Tensor | None:
    """Permute quantized weight columns in-place if permutation moves whole GGML blocks."""
    if weight.dtype != torch.uint8:
        return weight[:, columns].contiguous()
    block, type_size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(int(qtype_id))]
    if columns.numel() % block != 0:
        return None
    blocks = columns.reshape(-1, block)
    starts = blocks[:, :1]
    if bool((starts % block == 0).all()) and torch.equal(
        blocks - starts,
        torch.arange(block, dtype=columns.dtype, device=columns.device).expand_as(blocks),
    ):
        order = (starts[:, 0] // block).to(torch.long)
        stored = weight.reshape(weight.shape[0], -1, type_size)
        return stored[:, order].reshape(weight.shape[0], -1).contiguous()
    return None


class Qwen4GGUFAdapter(BaseGGUFWeightsAdapter):
    @classmethod
    def matches(cls, config) -> bool:
        if is_qwen4_mtp(config):
            return True
        text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
        return getattr(text_cfg, "model_type", None) in (
            "qwen4_exp_text",
            "qwen4_moe_text",
            "qwen4_exp",
            "qwen4_moe",
        )

    def prepare_loading(self, model_path: str, model_config) -> GGUFLoadSpec:
        from ..qwen4.runtime_patches import install as install_qwen4_patches

        install_qwen4_patches()
        self.is_mtp = is_qwen4_mtp(model_config.hf_config)
        configure_qwen4_gguf_norm(model_config.hf_config)

        paths = resolve_qwen4_shards(model_path)
        metadata, _, _ = read_gguf_header_full(paths[0])

        # A Qwen3-VL projector beside the checkpoint serves the same shards as a VLM.
        # Only the multimodal target owns a tower: the MTP drafter is always text-only,
        # and `--language-model-only` skips loading projector weights while keeping the
        # `language_model.` prefix expected by `Qwen4ExpForConditionalGeneration`.
        is_multimodal = (
            not self.is_mtp
            and getattr(model_config.hf_config, "vision_config", None) is not None
        )
        mm_cfg = getattr(model_config, "multimodal_config", None)
        language_model_only = bool(getattr(mm_cfg, "language_model_only", False))
        self.mmproj = None
        if is_multimodal and not language_model_only:
            text_hidden = metadata.get("qwen4exp.embedding_length")
            self.mmproj = detect_mmproj(
                model_path,
                hidden_size=int(text_hidden) if text_hidden is not None else None,
            )
        self._vision_map: dict[str, str] = {}
        self._vision_modules: list[str] = []
        if self.mmproj is not None:
            projector_metadata, projector_tensors, _ = read_gguf_header_full(self.mmproj)
            projector_names = {t["name"] for t in projector_tensors}
            self._vision_map = qwen4_vision_name_map(projector_metadata, projector_names)
            self._vision_modules = [
                _module_name(target)
                for entry in projector_tensors
                if entry["name"] in self._vision_map
                and entry["tensor_type"].name in SCALAR_GGUF_TYPES
                for target in (self._vision_map[entry["name"]],)
            ]
            logger.info(
                "Qwen4-VL: %d projector tensors of %s served with %s",
                len(self._vision_map),
                self.mmproj.name,
                model_path,
            )

        # Fast header scan across all shards (avoids opening 11.52 GB shard-2 via gguf.GGUFReader).
        tensor_meta: dict[str, dict] = {}
        shard_tensor_names: dict[Path, set[str]] = {}
        engram_info: dict | None = None
        for shard in paths:
            _, entries, _ = read_gguf_header_full(shard)
            s_names: set[str] = set()
            for entry in entries:
                name = entry["name"]
                if name in tensor_meta:
                    raise ValueError(f"Duplicate GGUF tensor across shards: {name}")
                entry["path"] = str(shard)
                tensor_meta[name] = entry
                s_names.add(name)
                if name == "per_layer_token_embd.weight":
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

        # Only inspect non-Engram shards for YAQA/ITQ manifests.
        active_shards = [
            shard
            for shard in paths
            if shard_tensor_names[shard] - {"per_layer_token_embd.weight"}
        ]
        logical_linear: dict[str, dict] = {}
        itq_moe_descriptors: dict[str, dict] = {}
        components: set[str] = set()
        has_linear_yaqa = False
        for shard in active_shards:
            reader = gguf.GGUFReader(str(shard))
            try:
                profile = read_yaqa_profile(reader)
                if profile is not None:
                    descriptors = profile["tensors"]
                    if (logical_linear.keys() | itq_moe_descriptors.keys()) & descriptors.keys():
                        raise ValueError("Duplicate logical YAQA weights across GGUF shards")
                    for name, desc in descriptors.items():
                        components.update(desc.get("components", {}).values())
                        if desc.get("codec") == "itq-moe":
                            itq_moe_descriptors[name] = desc
                        else:
                            has_linear_yaqa = True
                            logical_linear[name] = desc
            finally:
                _evict_gguf_reader_pages(reader, str(shard))
                del reader

        raw_names = set(tensor_meta)
        tensor_shapes = {n: e["shape"] for n, e in tensor_meta.items()}
        config_dict = qwen4_config_dict(metadata, raw_names, tensor_shapes)
        text_config = model_config.hf_config.get_text_config()
        for key in ("num_hidden_layers", "hidden_size", "vocab_size", "layer_types"):
            if getattr(text_config, key) != config_dict[key]:
                raise ValueError(
                    f"HF config {key} disagrees with GGUF metadata: "
                    f"{getattr(text_config, key)!r} vs {config_dict[key]!r}"
                )
        text_config.tie_word_embeddings = config_dict["tie_word_embeddings"]
        self._mixed_gate_up_layers = (
            _mixed_expert_gate_up_layers(tensor_meta, text_config.num_hidden_layers)
            if not self.is_mtp
            else []
        )

        # Attach zero-VRAM host-mmap Engram descriptor & GGUF PLE hash buffers BEFORE initialize_model.
        if engram_info is not None and not self.is_mtp:
            text_config.qwen4_engram_table = engram_info
            for key in (
                "gguf_ple_layer_multipliers",
                "gguf_ple_head_offsets",
                "gguf_ple_head_vocab_sizes",
            ):
                if key in config_dict:
                    setattr(text_config, key, config_dict[key])
        elif not self.is_mtp and getattr(text_config, "ple_layer_ids", None):
            raise ValueError(
                "Qwen4-Exp model requires the external Engram table (per_layer_token_embd.weight). "
                "Pass --ple /path/to/engram.gguf_file or set KAILLM_QWEN4_PLE=/path/to/engram.gguf_file, "
                "or serve a 2-shard GGUF."
            )

        # Detect ITQ-MoE layers (`blk.<il>.ffn_{gate_up,down}_exps.weight`) and BF16 dense compensators.
        itq_moe_layers: set[int] = set()
        for name in itq_moe_descriptors:
            if name.startswith("blk."):
                parts = name.split(".")
                if len(parts) >= 3 and parts[1].isdigit():
                    itq_moe_layers.add(int(parts[1]))
        for il in sorted(itq_moe_layers):
            if il < text_config.num_hidden_layers and (
                f"blk.{il}.ffn_gate_up_exps.weight" not in itq_moe_descriptors
                or f"blk.{il}.ffn_down_exps.weight" not in itq_moe_descriptors
            ):
                raise ValueError(f"Incomplete Qwen4 itq-moe descriptor set for layer {il}")
        comp_names = {n for n in raw_names if is_comp_tensor(n)}
        if not self.is_mtp:
            main_itq_layers = sorted(
                il for il in itq_moe_layers if il < text_config.num_hidden_layers
            )
            text_config.qwen4_has_itq_moe = bool(main_itq_layers)
            text_config.qwen4_itq_moe_layers = main_itq_layers
            text_config.qwen4_has_comp = bool(comp_names)
            rperm = metadata.get("qwen4.residual_perm")
            if rperm is not None:
                text_config.qwen4_residual_perm = [int(x) for x in rperm]

        # Ignore YAQA/ITQ components, ITQ tables, BF16 compensators, and host-mmap Engram table.
        ignored_raw = set(components) | comp_names | {"per_layer_token_embd.weight"}
        ignored_raw.update(n for n in raw_names if n.startswith("itq.table."))
        effective_names = (raw_names - ignored_raw) | set(logical_linear)

        num_mtp = max(1, int(getattr(text_config, "mtp_num_hidden_layers", 1) or 1))
        row_splits = qwen4_fused_row_splits(
            text_config, tensor_shapes, effective_names, is_mtp=self.is_mtp, num_mtp_layers=num_mtp
        )
        row_concats = qwen4_indexer_row_concats(
            text_config, tensor_shapes, effective_names, is_mtp=self.is_mtp, num_mtp_layers=num_mtp
        )
        col_splits = (
            qwen4_mtp_col_splits(text_config, tensor_shapes, effective_names)
            if self.is_mtp
            else {}
        )

        # Compute virtual tensor metadata after row_splits / col_splits / row_concats.
        virtual_types: dict[str, gguf.GGMLQuantizationType] = {
            n: e["tensor_type"] for n, e in tensor_meta.items() if n not in ignored_raw
        }
        virtual_shapes: dict[str, tuple[int, ...]] = {
            n: e["shape"] for n, e in tensor_meta.items() if n not in ignored_raw
        }
        for src, parts in row_splits.items():
            qtype = virtual_types.pop(src)
            shape = virtual_shapes.pop(src)
            for dst_name, rows in parts:
                virtual_types[dst_name] = qtype
                virtual_shapes[dst_name] = (shape[0], rows)
        for src, parts in col_splits.items():
            qtype = virtual_types.pop(src)
            shape = virtual_shapes.pop(src)
            for dst_name, cols in parts:
                virtual_types[dst_name] = qtype
                virtual_shapes[dst_name] = (cols, shape[1])
        for dst_name, srcs in row_concats.items():
            qtype = virtual_types[srcs[0]]
            in_cols = virtual_shapes[srcs[0]][0]
            total_rows = sum(int(virtual_shapes[s][1]) for s in srcs)
            for s in srcs:
                virtual_types.pop(s)
                virtual_shapes.pop(s)
            virtual_types[dst_name] = qtype
            virtual_shapes[dst_name] = (in_cols, total_rows)
        virtual_names = set(virtual_types) | set(logical_linear)

        if self.is_mtp:
            mapping = qwen4_mtp_name_map(text_config.num_hidden_layers, num_mtp)
            if "output.bias" in virtual_names:
                mapping["output.bias"] = "lm_head.bias"
            missing = sorted(
                name
                for name in mapping
                if name not in virtual_names
                and not (name == "output.weight" and text_config.tie_word_embeddings)
            )
            if missing:
                raise ValueError(f"Missing Qwen4 MTP GGUF tensors: {missing}")
            mapping = {name: target for name, target in mapping.items() if name in virtual_names}
        else:
            ple_ids = getattr(text_config, "ple_layer_ids", None) or []
            mapping = qwen4_name_map(
                text_config.num_hidden_layers, text_config.layer_types, ple_ids
            )
            expected = set(mapping)
            if "output.bias" in virtual_names:
                mapping["output.bias"] = "lm_head.bias"
            if text_config.tie_word_embeddings:
                expected.discard("output.weight")
            for il in itq_moe_layers:
                if il < text_config.num_hidden_layers:
                    expected.discard(f"blk.{il}.ffn_gate_exps.weight")
                    expected.discard(f"blk.{il}.ffn_up_exps.weight")
                    expected.discard(f"blk.{il}.ffn_down_exps.weight")
            missing = sorted(expected - virtual_names)
            if missing:
                raise ValueError(f"Missing Qwen4 GGUF tensors: {missing}")
            main_names = {
                n
                for n in virtual_names
                if not n.startswith("blk.")
                or int(n.split(".")[1]) < text_config.num_hidden_layers
            }
            unexpected = sorted(main_names - mapping.keys())
            if unexpected:
                raise ValueError(f"Unmapped Qwen4 GGUF tensors: {unexpected}")
            mapping = {name: target for name, target in mapping.items() if name in virtual_names}

        # Projector tensors live in their own file: they are outside the text
        # mapping checks above and join the map once it has been filtered.
        if self._vision_map:
            mapping.update(self._vision_map)
        if is_multimodal:
            # The multimodal wrapper (`Qwen4ExpForConditionalGeneration`) holds
            # the text model under `language_model` (even with `--language-model-only`),
            # while text-only classes take bare `model.` / `lm_head.` prefixes.
            mapping = {
                source: (
                    "language_model." + target
                    if target.startswith(("model.", "lm_head."))
                    else target
                )
                for source, target in mapping.items()
            }

        unquantized = [
            mapping[name].removesuffix(".weight")
            for name, qtype in virtual_types.items()
            if name in mapping
            and name.endswith(".weight")
            and qtype.name in SCALAR_GGUF_TYPES
        ]
        if self.is_mtp:
            # Qwen4ExpMultiTokenPredictor constructs layer `idx` with prefix `mtp.layers.<num_layers+idx>`,
            # while mapping uses `mtp.layers.<idx>`. Register both prefixes for is_layer_skipped_gguf.
            extra_unq = []
            for mod_name in unquantized:
                if mod_name.startswith("mtp.layers."):
                    parts = mod_name.split(".", 3)
                    if len(parts) == 4 and parts[2].isdigit():
                        extra_unq.append(
                            f"mtp.layers.{text_config.num_hidden_layers + int(parts[2])}.{parts[3]}"
                        )
            unquantized.extend(extra_unq)

        # The vision tower is stored unquantized (BF16 weights, F32 norms): register its
        # modules so the GGUF path allocates them as plain parameters.
        unquantized.extend(self._vision_modules)

        # GDN V-head grouped->tiled inverse permutation (matches llama.cpp qwen35/qwen4exp GDN export).
        rows_perm: dict[str, torch.Tensor] = {}
        cols_perm: dict[str, torch.Tensor] = {}
        self._row_permutations: dict[str, torch.Tensor] = {}
        self._column_permutations: dict[str, torch.Tensor] = {}
        if not self.is_mtp and os.environ.get("KAILLM_QWEN4_VHEAD_PERM", "1") != "0":
            perms = qwen35_v_head_permutations(text_config)
            if perms is not None:
                for layer, kind in enumerate(text_config.layer_types):
                    if kind != "linear_attention":
                        continue
                    blk = f"blk.{layer}."
                    for target_dict, name, index in (
                        (rows_perm, "attn_qkv.weight", perms["qkv"]),
                        (rows_perm, "attn_gate.weight", perms["v"]),
                        (rows_perm, "ssm_alpha.weight", perms["heads"]),
                        (rows_perm, "ssm_beta.weight", perms["heads"]),
                        (rows_perm, "ssm_conv1d.weight", perms["qkv"]),
                        (rows_perm, "ssm_dt.bias", perms["heads"]),
                        (rows_perm, "ssm_a", perms["heads"]),
                        (cols_perm, "ssm_out.weight", perms["v"]),
                    ):
                        full_name = blk + name
                        if full_name not in logical_linear and full_name in mapping:
                            target_dict[full_name] = index
                self._row_permutations = {mapping[n]: idx for n, idx in rows_perm.items()}
                self._column_permutations = {mapping[n]: idx for n, idx in cols_perm.items()}

        # Track shapes of HC linears (for dequantization) and routed expert bytes (for 6 GB sm_75 offload).
        self._hc_linear_cols: dict[str, int] = {
            mapping[n]: int(virtual_shapes[n][0])
            for n in mapping
            if mapping[n].endswith(QWEN4_HC_LINEAR_SUFFIXES) and n in virtual_shapes
        }
        self._layer_expert_bytes: dict[int, int] = {}
        for n, entry in tensor_meta.items():
            if n.startswith("blk.") and "_exps.weight" in n:
                blk = int(n.split(".")[1])
                if not self.is_mtp and blk < text_config.num_hidden_layers:
                    self._layer_expert_bytes[blk] = (
                        self._layer_expert_bytes.get(blk, 0)
                        + _tensor_nbytes(entry["shape"], entry["tensor_type"])
                    )
                elif self.is_mtp and blk >= text_config.num_hidden_layers:
                    idx = blk - text_config.num_hidden_layers
                    self._layer_expert_bytes[idx] = (
                        self._layer_expert_bytes.get(idx, 0)
                        + _tensor_nbytes(entry["shape"], entry["tensor_type"])
                    )

        # Compact GGUF requires SM80+; keep False on sm_75 (and None on SM80+ so ITQ/compact works seamlessly).
        compact_override: bool | None = None
        if torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0):
            compact_override = False
        elif not has_linear_yaqa and os.getenv("VLLM_GGUF_BACKEND") != "compact":
            compact_override = False

        self.load_spec = GGUFLoadSpec(
            weights_source=[str(p) for p in active_shards]
            + ([str(self.mmproj)] if self.mmproj is not None else []),
            unquantized_modules=unquantized,
            gguf_to_hf_name_map=mapping,
            gguf_row_permutations=rows_perm or None,
            gguf_column_permutations=cols_perm or None,
            yaqa_subset=self.is_mtp or bool(logical_linear) or bool(itq_moe_descriptors),
            compact_gguf=compact_override,
            gguf_row_splits=row_splits or None,
            gguf_row_concats=row_concats or None,
            gguf_col_splits=col_splits or None,
        )
        return self.load_spec

    def prepare_model(self, model: torch.nn.Module) -> None:
        from vllm.model_executor.model_loader.reload import record_metadata_for_reloading

        model.gguf_paths = list(self.load_spec.weights_source)
        # Under `Qwen4ExpForConditionalGeneration`, unwrap `language_model` so
        # `causal_load_weights` loads ITQ stages + compensators once, QSA layers
        # share `topk_indices_buffer` (saving 1.21 GiB VRAM), and CPU expert
        # offload inspects the language model's decoder layers.
        text_model = getattr(model, "language_model", model)
        if text_model is not model:
            mmproj_str = str(self.mmproj) if self.mmproj is not None else None
            text_model.gguf_paths = [p for p in model.gguf_paths if p != mmproj_str]
        self._parameter_dtypes: dict[str, torch.dtype] = {}
        self._quantized_qkv_layers: set[str] = set()
        self._deferred_input_gathers: dict[str, torch.nn.Module] = {}

        _split_mixed_gate_up_experts(
            getattr(getattr(text_model, "model", None), "layers", ()),
            getattr(self, "_mixed_gate_up_layers", []),
        )

        # Share one QSA topk_indices_buffer across QSA layers (saves 9 x 134 MiB = 1.21 GiB VRAM).
        shared_topk = None
        for layer in getattr(getattr(text_model, "model", None), "layers", ()):
            sa = getattr(layer, "self_attn", None)
            if sa is not None and hasattr(sa, "topk_indices_buffer"):
                buf = sa.topk_indices_buffer
                if shared_topk is None:
                    shared_topk = buf
                elif tuple(buf.shape) == tuple(shared_topk.shape) and buf.dtype == shared_topk.dtype:
                    sa.register_buffer("topk_indices_buffer", shared_topk, persistent=False)

        text_config = self.config.get_text_config()
        hc_valid_rows = int(text_config.hc_lowrank) + int(text_config.hc_count)

        for mod_name, module in model.named_modules():
            # Zero-init the trailing 12 alignment padding rows on GatedResidual down+inject.
            if (
                mod_name.endswith("input_mix_weight_down_block_inject")
                and hasattr(module, "weight")
                and isinstance(module.weight, torch.nn.Parameter)
                and module.weight.shape[0] > hc_valid_rows
            ):
                with torch.no_grad():
                    module.weight.data[hc_valid_rows:].zero_()
            # Detect which QSA qkv_proj layers use GGUFLinearMethod (need .qweight/.qweight_type for shard 3).
            if mod_name.endswith(".self_attn.qkv_proj") and hasattr(module, "qweight"):
                prefix = mod_name.removesuffix(".qkv_proj")
                self._quantized_qkv_layers.add(prefix)
                if self.is_mtp and prefix.startswith("model."):
                    self._quantized_qkv_layers.add("mtp." + prefix.removeprefix("model."))
            # Record non-compact linear_attn.out_proj modules in case V-head column gather is needed.
            if mod_name.endswith(".linear_attn.out_proj") and not hasattr(module, "yaqa_parts"):
                self._deferred_input_gathers[mod_name + ".weight"] = module

        for name, param in model.named_parameters():
            if name.endswith(".linear_attn.norm.weight"):
                param.data = param.data.to(dtype=torch.float32)
                norm = model.get_submodule(name.rsplit(".", 1)[0])
                if param.device.type == "cuda" and hasattr(norm, "forward_cuda"):
                    norm._forward_method = norm.forward_cuda
                with param.device:
                    record_metadata_for_reloading(norm)
            self._parameter_dtypes[name] = param.data.dtype
            if self.is_mtp and name.startswith("model."):
                self._parameter_dtypes["mtp." + name.removeprefix("model.")] = param.data.dtype

        # Auto CPU-RAM GGUF expert offload for tight-VRAM GPUs (e.g. 6 GB RTX 2060 / GTX 1660 Super).
        self._maybe_plan_cpu_expert_offload(model)

    def _maybe_plan_cpu_expert_offload(self, model: torch.nn.Module) -> None:
        env = os.environ.get("KAILLM_QWEN4_EXPERT_OFFLOAD", "auto").strip().lower()
        if env in ("0", "false", "no", "off") or not torch.cuda.is_available():
            return
        force = env in ("1", "true", "yes", "on")
        text_model = getattr(model, "language_model", model)
        layers_list = getattr(getattr(text_model, "model", None), "layers", None)
        if layers_list is None or not len(layers_list):
            return
        total_exp = sum(self._layer_expert_bytes.values())
        if total_exp <= 0:
            return
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        if getattr(self, "is_mtp", False) and not force:
            # The draft loads after the target: host-RAM experts would put a host sync in
            # the draft's CUDA graphs (see qwen4/draft_graphs.py). Keep them when they fit.
            from ..qwen4.draft_graphs import mtp_keeps_experts_in_vram

            if mtp_keeps_experts_in_vram(free_bytes, total_exp):
                print(
                    f"kaiLLM qwen4: MTP draft experts kept in VRAM "
                    f"({total_exp / (1 << 20):.0f} MiB, GPU free={free_bytes / (1 << 30):.2f} GiB)",
                    file=sys.stderr,
                    flush=True,
                )
                return
        # Reserve space for remaining non-expert weights (~1.7 GiB on 6 GB, ~3.0 GiB on >=8 GB)
        # + exact KV cache + runtime scratch. On <=6 GB Turing GPUs (5.62 GiB usable), reserve
        # 5120 MiB so all 40/40 routed expert layers offload cleanly to CPU RAM, keeping VRAM
        # weights at ~2.30 GiB so 1.50 GiB exact FP16 KV + workspace fit with ample headroom.
        default_reserve = "5120" if total_bytes < 8 * (1 << 30) else "4608"
        kv_reserve = int(os.environ.get("KAILLM_QWEN4_OFFLOAD_RESERVE_MIB", default_reserve)) * (1 << 20)
        if not force and free_bytes >= total_exp + kv_reserve:
            return
        vram_budget = 0 if force and os.environ.get("KAILLM_QWEN4_OFFLOAD_ALL", "0") == "1" else max(
            0, free_bytes - kv_reserve
        )
        # Keep CPU-offloaded expert buffers pageable by default (exact 8.67 GiB RssAnon
        # instead of ~15 GiB PyTorch CachingHostAllocator power-of-2 pinned waste!): our
        # 2-slot reusable pinned DMA staging buffer in fused_moe.py already delivers full
        # pinned PCIe DMA speed using only ~24 MiB pinned RAM total.
        pin_env = os.environ.get("KAILLM_QWEN4_EXPERT_PIN", "auto").strip().lower()
        eff_total, eff_avail = effective_host_mem_bytes()
        if pin_env in ("1", "true", "yes", "on"):
            pin_experts = True
        else:
            pin_experts = False
        kept_vram = 0
        offloaded_layers: list[int] = []
        used = 0
        for idx, layer in enumerate(layers_list):
            mlp = getattr(layer, "mlp", None)
            experts = getattr(mlp, "experts", None)
            routed = getattr(experts, "routed_experts", experts)
            if routed is None or not (hasattr(routed, "w13_qweight") and hasattr(routed, "w2_qweight")):
                routed = next(
                    (
                        m
                        for m in layer.modules()
                        if hasattr(m, "w13_qweight") and hasattr(m, "w2_qweight")
                    ),
                    None,
                )
            if routed is None:
                continue
            lbytes = self._layer_expert_bytes.get(idx, 0)
            if not force and used + lbytes <= vram_budget:
                used += lbytes
                kept_vram += 1
            else:
                for name in ("w13_qweight", "w2_qweight", "w3_qweight"):
                    param = getattr(routed, name, None)
                    if param is not None:
                        param._kaillm_cpu_offload = True
                        param._kaillm_cpu_pin = pin_experts
                offloaded_layers.append(idx)
        self._cpu_expert_offload_active = bool(offloaded_layers)
        if offloaded_layers:
            mem_mode = "pinned" if pin_experts else "pageable"
            ram_info = (
                f", eff_RAM={eff_total / (1 << 30):.2f} GiB" if eff_total is not None else ""
            )
            print(
                f"kaiLLM qwen4: CPU-RAM expert offload active ({len(offloaded_layers)}/{len(layers_list)} layers "
                f"in {mem_mode} host RAM, {kept_vram} layers in VRAM; GPU free={free_bytes / (1 << 30):.2f} GiB / "
                f"{total_bytes / (1 << 30):.2f} GiB, experts={total_exp / (1 << 30):.2f} GiB{ram_info})",
                file=sys.stderr,
                flush=True,
            )

    def _attach_input_gather(self, module: torch.nn.Module, columns: torch.Tensor) -> None:
        if getattr(module, "_kaillm_vhead_gather_installed", False):
            return
        gather = torch.empty_like(columns)
        gather[columns] = torch.arange(columns.numel(), dtype=columns.dtype)
        orig_forward = module.forward
        cached: dict[torch.device, torch.Tensor] = {}

        def _forward_with_gather(x: torch.Tensor, *args, **kwargs):
            g = cached.get(x.device)
            if g is None:
                g = gather.to(device=x.device)
                cached[x.device] = g
            return orig_forward(x.index_select(-1, g), *args, **kwargs)

        module.forward = _forward_with_gather
        module._kaillm_vhead_gather_installed = True

    def prepare_weights(self, model_config) -> Iterable[tuple[str, torch.Tensor]]:
        target_default_dtype = getattr(model_config, "dtype", torch.bfloat16)
        if isinstance(target_default_dtype, str):
            target_default_dtype = getattr(torch, target_default_dtype, torch.bfloat16)
        pending_hc_types: dict[str, int] = {}
        pending_qtypes: dict[str, int] = {}
        exp_yields = 0
        patch_slices: dict[str, torch.Tensor] = {}

        def _cast_patch_embed(fused: torch.Tensor) -> torch.Tensor:
            target_dtype = getattr(self, "_parameter_dtypes", {}).get(PATCH_EMBED_PROJ)
            if (
                fused.is_floating_point()
                and target_dtype is not None
                and target_dtype.is_floating_point
            ):
                return fused.to(dtype=target_dtype)
            return fused

        for name, weight in gguf_quant_weights_iterator_multi(
            self.load_spec.weights_source,
            self.load_spec.gguf_to_hf_name_map,
            row_splits=self.load_spec.gguf_row_splits,
            row_concats=self.load_spec.gguf_row_concats,
            col_splits=self.load_spec.gguf_col_splits,
            evict_page_cache=bool(getattr(self, "_cpu_expert_offload_active", False)),
        ):
            # The vision tower's Conv3d weight arrives as two temporal slices: hold them
            # and emit the fused parameter once both are read.
            if name in PATCH_EMBED_SLICES:
                patch_slices[name] = weight
                if len(patch_slices) == len(PATCH_EMBED_SLICES):
                    fused = fuse_patch_embed(patch_slices)
                    patch_slices.clear()
                    if fused is not None:
                        yield PATCH_EMBED_PROJ, _cast_patch_embed(fused)
                continue
            is_type = name.endswith(".qweight_type")
            base = (
                name.removesuffix(".qweight_type") + ".weight"
                if is_type
                else (name.removesuffix(".qweight") + ".weight" if name.endswith(".qweight") else name)
            )

            # 1. Hyper-Connection linears are always unquantized in GatedResidual (quant_config=None).
            if base.endswith(QWEN4_HC_LINEAR_SUFFIXES):
                if is_type:
                    pending_hc_types[base] = int(weight.item())
                    continue
                if name.endswith(".qweight"):
                    qtype_id = pending_hc_types.pop(base)
                    cols = self._hc_linear_cols[base]
                    dst_dtype = self._parameter_dtypes.get(base, target_default_dtype)
                    weight = _dequantize_linear_weight(weight, qtype_id, cols, dst_dtype)
                    name = base
                else:
                    dst_dtype = self._parameter_dtypes.get(base, target_default_dtype)
                    if weight.is_floating_point():
                        weight = weight.to(dtype=dst_dtype)
                yield name, weight
                continue

            # Track qtype for non-HC quantized tensors (needed for block-aligned V-head col perm).
            if is_type:
                pending_qtypes[base] = int(weight.item())
                yield name, weight
                continue

            # 2. GDN V-head grouped->tiled inverse permutation (works on both scalar & quantized!).
            row_index = getattr(self, "_row_permutations", {}).get(base)
            col_index = getattr(self, "_column_permutations", {}).get(base)
            if row_index is not None:
                weight = weight[row_index].contiguous()
            if col_index is not None:
                if name.endswith(".qweight"):
                    qtype_id = pending_qtypes.get(base, 0)
                    permuted = _try_block_permute_columns(weight, qtype_id, col_index)
                    if permuted is not None:
                        weight = permuted
                    else:
                        # Non-block-aligned quant (e.g. Q6_K/Q4_K with dv=128): gather activations on forward.
                        mod = getattr(self, "_deferred_input_gathers", {}).get(base)
                        if mod is not None:
                            self._attach_input_gather(mod, col_index)
                else:
                    weight = weight[:, col_index].contiguous()

            # 3. Export inverse transforms.
            if name.endswith(".A_log"):
                if not torch.all(torch.isfinite(weight) & (weight < 0)):
                    raise ValueError(f"Expected finite negative GGUF SSM A: {name}")
                weight = torch.log(-weight.float())
            elif name.endswith(".conv1d.weight") and weight.ndim == 2:
                weight = weight.unsqueeze(1)
            elif name.endswith(".shared_expert_gate.weight") and weight.ndim == 1:
                weight = weight.unsqueeze(0)
            elif name.endswith(QWEN4_GEMMA_NORM_SUFFIXES):
                weight = weight.float() - 1.0

            # 4. Mixed-dtype QSA qkv_proj shard 3 (`indexer.index_qk_proj` BF16 beside Q6_K/Q4_K Q/K/V).
            if name.endswith(".self_attn.indexer.index_qk_proj.weight"):
                attn_prefix = name.removesuffix(".indexer.index_qk_proj.weight")
                if attn_prefix in getattr(self, "_quantized_qkv_layers", set()):
                    qtype_id = _SCALAR_DTYPE_TO_QTYPE.get(weight.dtype)
                    if qtype_id is not None:
                        stem = name.removesuffix(".weight")
                        yield stem + ".qweight_type", torch.tensor(qtype_id, dtype=torch.uint8)
                        yield stem + ".qweight", weight
                        continue

            # 5. Match destination floating dtype where known.
            target_dtype = getattr(self, "_parameter_dtypes", {}).get(name)
            if (
                weight.is_floating_point()
                and target_dtype is not None
                and target_dtype.is_floating_point
            ):
                weight = weight.to(dtype=target_dtype)

            # 6. Unbind 3D stacked routed expert tensors into per-expert yields for RoutedExperts.
            if weight.ndim == 3 and ".experts.0." in name:
                for expert_id, expert_weight in enumerate(weight.unbind(0)):
                    yield name.replace(".experts.0.", f".experts.{expert_id}."), expert_weight
                if getattr(self, "_cpu_expert_offload_active", False):
                    exp_yields += 1
                    if exp_yields % 6 == 0:
                        _drop_file_page_cache(self.load_spec.weights_source)
                continue

            yield name, weight

        if patch_slices:
            fused = fuse_patch_embed(patch_slices)
            if fused is not None:
                yield PATCH_EMBED_PROJ, _cast_patch_embed(fused)

        if getattr(self, "_cpu_expert_offload_active", False):
            _drop_file_page_cache(self.load_spec.weights_source)
