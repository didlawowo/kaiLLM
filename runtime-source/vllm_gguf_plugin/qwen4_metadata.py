# SPDX-License-Identifier: Apache-2.0
"""Standalone Qwen4-Exp (`qwen4exp`) GGUF metadata conversion, without GPU imports."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
from pathlib import Path

import gguf
from filelock import FileLock

from .qwen35_metadata import (
    QWEN35_GDN_NORM_DTYPE,
    QWEN35_GDN_NORM_IMPL,
    QWEN35_PRETOKENIZER,
    read_gguf_metadata,
    resolve_gguf_shards,
)

_CACHE_VERSION = 3
QWEN4_PRETOKENIZER = QWEN35_PRETOKENIZER

_GGUF_SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
_GGUF_STRING = 8
_GGUF_ARRAY = 9


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    if n % 3 == 0:
        return n == 3
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def _next_prime(n: int) -> int:
    cand = max(2, int(n))
    if cand > 2 and cand % 2 == 0:
        cand += 1
    while not _is_prime(cand):
        cand += 2 if cand > 2 else 1
    return cand


def peek_gguf_architecture(path: str | Path) -> str | None:
    """Fast header-only peek of `general.architecture` (milliseconds, no tensor load)."""
    try:
        with open(path, "rb", buffering=1 << 18) as stream:
            if stream.read(4) != b"GGUF":
                return None
            ver = struct.unpack("<I", stream.read(4))[0]
            if ver not in (2, 3):
                return None
            _ntensors, nkv = struct.unpack("<QQ", stream.read(16))

            def read_u64() -> int:
                return struct.unpack("<Q", stream.read(8))[0]

            def read_str() -> str:
                return stream.read(read_u64()).decode("utf-8", "replace")

            for _ in range(nkv):
                key = read_str()
                kind = struct.unpack("<I", stream.read(4))[0]
                if kind == _GGUF_STRING:
                    val = read_str()
                    if key == "general.architecture":
                        return val
                elif kind == _GGUF_ARRAY:
                    item, length = struct.unpack("<IQ", stream.read(12))
                    if item == _GGUF_STRING:
                        for _ in range(length):
                            stream.seek(read_u64(), 1)
                    elif item in _GGUF_SCALARS:
                        stream.seek(
                            length * struct.calcsize("<" + _GGUF_SCALARS[item]), 1
                        )
                    else:
                        return None
                elif kind in _GGUF_SCALARS:
                    stream.seek(struct.calcsize("<" + _GGUF_SCALARS[kind]), 1)
                else:
                    return None
    except (OSError, struct.error, ValueError):
        return None
    return None


def read_gguf_header_full(path: str | Path) -> tuple[dict, list[dict], int]:
    """Read full GGUF v2/v3 metadata, tensor descriptors, and data-section byte offset.

    Unlike `gguf.GGUFReader`, this streams only the header and does not require the
    full tensor payload to be present (also fast on large vocabularies and useful on
    header-only shards).
    """
    with open(path, "rb", buffering=1 << 20) as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        ver = struct.unpack("<I", stream.read(4))[0]
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver}: {path}")
        ntensors, nkv = struct.unpack("<QQ", stream.read(16))

        def read_u64() -> int:
            return struct.unpack("<Q", stream.read(8))[0]

        def read_str() -> str:
            return stream.read(read_u64()).decode("utf-8", "replace")

        metadata: dict = {}
        for _ in range(nkv):
            key = read_str()
            kind = struct.unpack("<I", stream.read(4))[0]
            if kind == _GGUF_STRING:
                metadata[key] = read_str()
            elif kind == _GGUF_ARRAY:
                item, length = struct.unpack("<IQ", stream.read(12))
                if item == _GGUF_STRING:
                    metadata[key] = [read_str() for _ in range(length)]
                elif item in _GGUF_SCALARS:
                    fmt = _GGUF_SCALARS[item]
                    sz = struct.calcsize("<" + fmt)
                    raw = stream.read(length * sz)
                    metadata[key] = list(struct.unpack("<" + fmt * length, raw))
                else:
                    raise ValueError(f"Unsupported GGUF array item type {item} for {key}")
            elif kind in _GGUF_SCALARS:
                fmt = _GGUF_SCALARS[kind]
                sz = struct.calcsize("<" + fmt)
                metadata[key] = struct.unpack("<" + fmt, stream.read(sz))[0]
            else:
                raise ValueError(f"Unsupported GGUF value type {kind} for {key}")

        tensors: list[dict] = []
        for _ in range(ntensors):
            name = read_str()
            ndims = struct.unpack("<I", stream.read(4))[0]
            dims = tuple(struct.unpack(f"<{ndims}Q", stream.read(8 * ndims)))
            qtype_id, rel_offset = struct.unpack("<IQ", stream.read(12))
            tensors.append(
                {
                    "name": name,
                    "shape": dims,
                    "tensor_type": gguf.GGMLQuantizationType(qtype_id),
                    "rel_offset": int(rel_offset),
                }
            )

        alignment = int(metadata.get("general.alignment", 32) or 32)
        pos = stream.tell()
        data_offset = ((pos + alignment - 1) // alignment) * alignment
        for entry in tensors:
            entry["data_offset"] = data_offset + entry["rel_offset"]
    return metadata, tensors, data_offset


def configure_qwen4_gguf_norm(config) -> bool:
    """Include Qwen4 GGUF GDN norm storage and CUDA dispatch in compilation hashes."""
    text_config = config.get_text_config()
    if text_config.model_type not in ("qwen4_exp_text", "qwen4_moe_text"):
        return False
    text_config.gguf_gdn_norm_dtype = QWEN35_GDN_NORM_DTYPE
    text_config.gguf_gdn_norm_impl = QWEN35_GDN_NORM_IMPL
    return True


def qwen4_eog_ids(metadata: dict) -> list[int]:
    """Match Qwen4 end-of-generation token detection."""
    names = {
        "<|im_end|>",
        "<|endoftext|>",
        "<|fim_pad|>",
        "<|repo_name|>",
        "<|file_sep|>",
    }
    ids = {
        i
        for i, token in enumerate(metadata["tokenizer.ggml.tokens"])
        if token in names
    }
    for key in ("tokenizer.ggml.eos_token_id", "qwen4exp.ple.eos_token_id"):
        if (tok_id := metadata.get(key)) is not None:
            ids.add(int(tok_id))
    return sorted(ids)


def _infer_ngram_vocab_base(head_vocab_sizes: list[int] | None) -> int:
    if not head_vocab_sizes:
        return 10_000_000
    first_prime = int(head_vocab_sizes[0])
    # Try clean million-rounded base (e.g. 10_000_000 -> 10_000_019, 20_000_000 -> 20_000_003).
    rounded = (first_prime // 1_000_000) * 1_000_000
    if rounded > 0 and _next_prime(rounded) == first_prime:
        return rounded
    return max(2, first_prime - 1)


def _infer_ngram_divisible_by(
    head_vocab_sizes: list[int] | None,
    tensor_shapes: dict[str, tuple[int, ...]] | None,
) -> int:
    if not head_vocab_sizes:
        return 512
    total_vocab = sum(int(x) for x in head_vocab_sizes)
    engram_shape = (tensor_shapes or {}).get("per_layer_token_embd.weight")
    if engram_shape and len(engram_shape) == 2:
        # GGUF shape order is (cols=head_dim, rows=padded_vocab)
        padded_rows = int(engram_shape[1])
        for divisor in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
            if ((total_vocab + divisor - 1) // divisor) * divisor == padded_rows:
                return divisor
    return 512


def qwen4_config_dict(
    metadata: dict,
    tensor_names: set[str],
    tensor_shapes: dict[str, tuple[int, ...]] | None = None,
) -> dict:
    """Build a `Qwen4ExpTextConfig`-compatible dict from `qwen4exp` GGUF metadata."""
    if metadata.get("general.architecture") != "qwen4exp":
        raise ValueError("Expected a qwen4exp GGUF checkpoint")
    prefix = "qwen4exp."

    def required(name: str):
        key = prefix + name
        if key not in metadata:
            raise ValueError(f"Missing required GGUF metadata: {key}")
        return metadata[key]

    block_count = int(required("block_count"))
    nextn_layers = int(metadata.get(prefix + "nextn_predict_layers", 0) or 0)
    layers = block_count - nextn_layers
    interval = int(metadata.get(prefix + "full_attention_interval", 4) or 4)
    value_heads = int(required("ssm.time_step_rank"))
    inner_size = int(required("ssm.inner_size"))
    head_dim = int(required("attention.key_length"))
    hidden_size = int(required("embedding_length"))
    if layers <= 0 or interval <= 0 or inner_size % value_heads:
        raise ValueError("Inconsistent Qwen4 layer or linear-attention dimensions")

    recurrent = metadata.get(prefix + "attention.recurrent_layers")
    if isinstance(recurrent, (list, tuple)) and len(recurrent) >= layers:
        layer_types = [
            "linear_attention" if bool(recurrent[i]) else "indexed_attention"
            for i in range(layers)
        ]
    else:
        layer_types = [
            "indexed_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(layers)
        ]

    rope_dim = int(required("rope.dimension_count"))
    partial_rotary_factor = float(rope_dim) / float(head_dim)
    mrope_section = [int(x) for x in required("rope.dimension_sections")[:3]]

    # PLE / Engram configuration (GGUF ple.layers is 0-indexed; HF/vLLM ple_layer_ids is 1-indexed)
    gguf_ple_layers = metadata.get(prefix + "ple.layers") or []
    ple_layer_ids = sorted(set(int(x) + 1 for x in gguf_ple_layers))
    ngram_size = int(metadata.get(prefix + "ple.ngram_size", 3) or 3)
    heads_per_ngram = int(metadata.get(prefix + "ple.heads_per_ngram", 8) or 8)
    ple_conv_kernel = int(metadata.get(prefix + "ple.conv_kernel", 4) or 4)
    ngram_heads = max(1, (ngram_size - 1) * heads_per_ngram)
    per_head_dim = metadata.get(prefix + "embedding_length_per_layer_input")
    ple_embed_dim = (
        int(per_head_dim) * ngram_heads
        if per_head_dim is not None
        else hidden_size
    )
    head_vocab_sizes_raw = metadata.get(prefix + "ple.head_vocab_sizes")
    head_vocab_sizes = (
        [int(x) for x in head_vocab_sizes_raw] if head_vocab_sizes_raw else None
    )
    head_offsets_raw = metadata.get(prefix + "ple.head_offsets")
    head_offsets = [int(x) for x in head_offsets_raw] if head_offsets_raw else None
    layer_multipliers_raw = metadata.get(prefix + "ple.layer_multipliers")
    layer_multipliers = (
        [int(x) for x in layer_multipliers_raw] if layer_multipliers_raw else None
    )

    # PLE boundary EOS token: Qwen4ExpNGramEmbedding & Qwen4ExpModelState use config.eos_token_id
    # as the n-gram reset delimiter (<|endoftext|>=248044), whereas chat stop is <|im_end|>=248046.
    ple_eos = metadata.get(prefix + "ple.eos_token_id")
    ggml_eos = metadata.get("tokenizer.ggml.eos_token_id")
    eos_token_id = int(ple_eos) if ple_eos is not None else (
        int(ggml_eos) if ggml_eos is not None else None
    )
    ggml_bos = metadata.get("tokenizer.ggml.bos_token_id")
    bos_token_id = int(ggml_bos) if ggml_bos is not None else eos_token_id
    ggml_pad = metadata.get("tokenizer.ggml.padding_token_id")
    pad_token_id = int(ggml_pad) if ggml_pad is not None else None

    has_mtp_weights = nextn_layers > 0 and any(
        name.startswith(f"blk.{layers}.nextn.") for name in tensor_names
    )

    config: dict = {
        "model_type": "qwen4_exp_text",
        "architectures": ["Qwen4ExpForCausalLM"],
        "dtype": "bfloat16",
        "vocab_size": len(metadata["tokenizer.ggml.tokens"]),
        "hidden_size": hidden_size,
        "num_hidden_layers": layers,
        "num_attention_heads": int(required("attention.head_count")),
        "num_key_value_heads": int(required("attention.head_count_kv")),
        "head_dim": head_dim,
        "max_position_embeddings": int(required("context_length")),
        "rms_norm_eps": float(required("attention.layer_norm_rms_epsilon")),
        "use_cache": True,
        "linear_conv_kernel_dim": int(required("ssm.conv_kernel")),
        "linear_key_head_dim": int(required("ssm.state_size")),
        "linear_value_head_dim": int(inner_size // value_heads),
        "linear_num_key_heads": int(required("ssm.group_count")),
        "linear_num_value_heads": value_heads,
        "mamba_ssm_dtype": "float32",
        "output_gate_type": str(metadata.get(prefix + "output_gate_type") or "sigmoid"),
        "gguf_gdn_norm_dtype": QWEN35_GDN_NORM_DTYPE,
        "gguf_gdn_norm_impl": QWEN35_GDN_NORM_IMPL,
        "moe_intermediate_size": int(required("expert_feed_forward_length")),
        "shared_expert_intermediate_size": int(
            metadata.get(
                prefix + "expert_shared_feed_forward_length",
                required("expert_feed_forward_length"),
            )
        ),
        "num_experts": int(required("expert_count")),
        "num_experts_per_tok": int(required("expert_used_count")),
        "norm_topk_prob": True,
        "output_router_logits": False,
        "router_aux_loss_coef": 0.001,
        "hc_count": int(metadata.get(prefix + "hyper_connection.count", 4) or 4),
        "hc_lowrank": int(metadata.get(prefix + "hyper_connection.low_rank", 256) or 256),
        "full_attention_interval": interval,
        "layer_types": layer_types,
        "partial_rotary_factor": partial_rotary_factor,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": float(required("rope.freq_base")),
            "partial_rotary_factor": partial_rotary_factor,
            "mrope_section": mrope_section,
            "mrope_interleaved": True,
        },
        "hidden_act": "silu",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "initializer_range": 0.02,
        "tie_word_embeddings": "output.weight" not in tensor_names,
        "eos_token_id": eos_token_id,
        "bos_token_id": bos_token_id,
        "pad_token_id": pad_token_id,
        "ple_layer_ids": ple_layer_ids,
        "ple_embed_dim": ple_embed_dim,
        "ple_conv_kernel_size": ple_conv_kernel,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "ngram_vocab_size_base": _infer_ngram_vocab_base(head_vocab_sizes),
        "make_ngram_vocab_size_divisible_by": _infer_ngram_divisible_by(
            head_vocab_sizes, tensor_shapes
        ),
        "seed": 1234,
        "split_ngram_parts": 128,
        "mtp_num_hidden_layers": nextn_layers if has_mtp_weights else 0,
        "mtp_use_dedicated_embeddings": False,
    }

    if (idx_heads := metadata.get(prefix + "attention.indexer.head_count")) is not None:
        compress_ratios = metadata.get(prefix + "attention.compress_ratios") or []
        pos_ratios = [int(r) for r in compress_ratios[:layers] if int(r) > 0]
        compress_ratio = pos_ratios[0] if pos_ratios else 4
        config.update(
            {
                "indexer_n_heads": int(idx_heads),
                "indexer_kv_heads": int(
                    metadata.get(prefix + "attention.indexer.head_count_kv", 1) or 1
                ),
                "indexer_head_dim": int(required("attention.indexer.key_length")),
                "indexer_budget": int(required("attention.indexer.top_k")),
                "indexer_compress_ratio": compress_ratio,
            }
        )

    if layer_multipliers is not None:
        config["gguf_ple_layer_multipliers"] = layer_multipliers
    if head_offsets is not None:
        config["gguf_ple_head_offsets"] = head_offsets
    if head_vocab_sizes is not None:
        config["gguf_ple_head_vocab_sizes"] = head_vocab_sizes
    if (rperm := metadata.get("qwen4.residual_perm")) is not None:
        config["qwen4_residual_perm"] = [int(x) for x in rperm]

    return config


def qwen4_tokenizer_dicts(metadata: dict) -> tuple[dict, dict]:
    """Preserve Qwen4 GGUF token IDs, control tokens, merges and chat template."""
    pre = metadata.get("tokenizer.ggml.pre")
    if pre not in ("qwen4", "qwen35", "qwen2"):
        raise ValueError(f"Unsupported Qwen4 GGUF tokenizer pre-tokenizer: {pre!r}")
    tokens = metadata["tokenizer.ggml.tokens"]
    types = metadata["tokenizer.ggml.token_type"]
    if len(tokens) != len(types) or len(set(tokens)) != len(tokens):
        raise ValueError("GGUF tokenizer token IDs are not a unique vocabulary")
    added = [
        {
            "id": i,
            "content": token,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": token_type == 3,
        }
        for i, (token, token_type) in enumerate(zip(tokens, types))
        if token_type in (3, 4)
    ]
    bytelevel = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": QWEN4_PRETOKENIZER},
                    "behavior": "Isolated",
                    "invert": False,
                },
                bytelevel,
            ],
        },
        "post_processor": bytelevel,
        "decoder": bytelevel,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": {token: i for i, token in enumerate(tokens)},
            "merges": [merge.split(" ") for merge in metadata["tokenizer.ggml.merges"]],
        },
    }
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": int(metadata["qwen4exp.context_length"]),
        "clean_up_tokenization_spaces": False,
        "fix_mistral_regex": False,
        "add_bos_token": bool(metadata.get("tokenizer.ggml.add_bos_token", False)),
        "add_eos_token": bool(metadata.get("tokenizer.ggml.add_eos_token", False)),
        "added_tokens_decoder": {
            str(token["id"]): {
                key: value for key, value in token.items() if key != "id"
            }
            for token in added
        },
        "additional_special_tokens": [
            token["content"] for token in added if token["special"]
        ],
    }
    for role, key in (
        ("bos", "bos"),
        ("eos", "eos"),
        ("pad", "padding"),
        ("unk", "unknown"),
    ):
        token_id = metadata.get(f"tokenizer.ggml.{key}_token_id")
        if token_id is not None:
            tokenizer_config[f"{role}_token"] = tokens[int(token_id)]
    if template := metadata.get("tokenizer.chat_template"):
        tokenizer_config["chat_template"] = template
    if tokenizer_config["add_bos_token"] or tokenizer_config["add_eos_token"]:
        raise ValueError("Automatic BOS/EOS insertion is not supported for qwen4exp")
    return tokenizer, tokenizer_config


def _is_engram_only_gguf(path: Path) -> bool:
    try:
        _, tensors, _ = read_gguf_header_full(path)
        return len(tensors) == 1 and tensors[0]["name"] == "per_layer_token_embd.weight"
    except (OSError, struct.error, ValueError):
        return False


def resolve_qwen4_shards(model: str | Path) -> list[Path]:
    """Resolve Qwen4 GGUF shard(s) plus optional external PLE/Engram file (`KAILLM_QWEN4_PLE`).

    Priority for the Engram (`per_layer_token_embd.weight`) table:
    1. Explicit ``KAILLM_QWEN4_PLE`` environment variable (appended to single-file GGUFs,
       or replacing any Engram-only shard in split ``-00001-of-00002.gguf`` layouts).
    2. Standard multi-shard GGUF discovery (`resolve_gguf_shards`).
    """
    path = Path(model)
    ple_env = os.environ.get("KAILLM_QWEN4_PLE", "").strip()
    if ple_env:
        ple_path = Path(ple_env).expanduser()
        if not ple_path.is_file():
            raise FileNotFoundError(f"KAILLM_QWEN4_PLE file not found: {ple_path}")
        match = re.fullmatch(r"(.*)-(\d+)-of-(\d+)\.gguf", path.name, re.IGNORECASE)
        if match is not None:
            prefix, index, count = match.groups()
            total = int(count)
            main_shards: list[Path] = []
            for i in range(1, total + 1):
                sp = path.with_name(f"{prefix}-{i:0{len(index)}d}-of-{count}.gguf")
                if not sp.is_file():
                    if i == 1:
                        raise FileNotFoundError(sp)
                    continue
                if _is_engram_only_gguf(sp):
                    continue
                main_shards.append(sp)
            if ple_path.resolve() not in {p.resolve() for p in main_shards}:
                main_shards.append(ple_path)
            return main_shards
        if not path.is_file():
            raise FileNotFoundError(path)
        shards = [path]
        if ple_path.resolve() != path.resolve():
            shards.append(ple_path)
        return shards
    return resolve_gguf_shards(path)


def text_only_metadata_dir(metadata_dir: str | Path) -> str:
    """Return a text-only twin of a multimodal GGUF metadata directory.

    A speculative drafter inherits the target's metadata directory; with a
    projector beside the checkpoint that directory is multimodal, while the MTP
    head predicts text only. Propagates the original GGUF file path in
    ``complete.json["source"]`` so MTP residual-permutation auto-detection keeps
    working.
    """
    source = Path(metadata_dir)
    config_path = source / "config.json"
    if not config_path.is_file():
        return str(source)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "vision_config" not in config:
        return str(source)
    destination = source.with_name(source.name + "-text")

    def _is_valid_twin(path: Path) -> bool:
        marker = path / "complete.json"
        if not marker.is_file():
            return False
        try:
            info = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return (
            isinstance(info, dict)
            and info.get("version") == _CACHE_VERSION
            and info.get("text_only") is True
            and (path / "config.json").is_file()
        )

    if _is_valid_twin(destination):
        return str(destination)

    gguf_source = str(source)
    src_complete = source / "complete.json"
    if src_complete.is_file():
        try:
            src_info = json.loads(src_complete.read_text(encoding="utf-8"))
            if isinstance(src_info, dict) and src_info.get("source"):
                gguf_source = str(src_info["source"])
        except (OSError, ValueError):
            pass

    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination) + ".lock"):
        if _is_valid_twin(destination):
            return str(destination)
        # An interrupted earlier attempt or older cache version can leave a partial dir behind.
        shutil.rmtree(destination, ignore_errors=True)
        text_config = dict(config.get("text_config") or config)
        text_config["architectures"] = ["Qwen4ExpForCausalLM"]
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            path = Path(tmp)
            for entry in source.iterdir():
                if entry.name in ("config.json", "complete.json", "preprocessor_config.json"):
                    continue
                target_entry = path / entry.name
                try:
                    target_entry.symlink_to(entry.resolve())
                except OSError:
                    if entry.is_dir():
                        shutil.copytree(entry, target_entry)
                    else:
                        shutil.copy2(entry, target_entry)
            (path / "config.json").write_text(
                json.dumps(text_config, ensure_ascii=False), encoding="utf-8"
            )
            (path / "complete.json").write_text(
                json.dumps(
                    {
                        "source": gguf_source,
                        "metadata_source": str(source),
                        "version": _CACHE_VERSION,
                        "text_only": True,
                    }
                ),
                encoding="utf-8",
            )
            path.rename(destination)
    return str(destination)


def prepare_qwen4_metadata(
    model: str | Path,
    cache_dir: str | Path | None = None,
    *,
    vision: bool = True,
) -> str | None:
    """Create local HF metadata for `qwen4exp`; return None for other architectures.

    `vision=False` writes text-only metadata (no projector, no multimodal config),
    which a speculative drafter can use even when the target serves images.
    """
    path = Path(model)
    if not path.is_file():
        return None
    if peek_gguf_architecture(path) != "qwen4exp":
        return None
    shards = resolve_qwen4_shards(path)
    if peek_gguf_architecture(shards[0]) != "qwen4exp":
        return None
    from .qwen4_vision import detect_mmproj

    # Read shard 0 header once when needed, or check embedding_length to avoid
    # pairing a projector from a different hidden_size model in a shared folder.
    mmproj = detect_mmproj(path) if vision else None
    mmproj_identity = None
    if mmproj is not None:
        st = mmproj.stat()
        mmproj_identity = (str(mmproj.resolve()), st.st_size, st.st_mtime_ns)
    fingerprint = repr(
        (
            "qwen4exp",
            _CACHE_VERSION,
            vision,
            [
                (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
                for p in shards
            ],
            mmproj_identity,
        )
    )
    key = hashlib.sha256(fingerprint.encode()).hexdigest()
    root = Path(cache_dir or os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    destination = root / "vllm-gguf" / key
    if (destination / "complete.json").is_file():
        return str(destination)
    metadata, shard0_tensors, _ = read_gguf_header_full(shards[0])
    # Re-validate mmproj against exact text hidden_size once shard0 metadata is read.
    if mmproj is not None:
        text_hidden = metadata.get("qwen4exp.embedding_length")
        if text_hidden is not None:
            validated = detect_mmproj(path, hidden_size=int(text_hidden))
            if validated != mmproj:
                mmproj = validated
                mmproj_identity = (
                    (str(mmproj.resolve()), mmproj.stat().st_size, mmproj.stat().st_mtime_ns)
                    if mmproj is not None
                    else None
                )
                fingerprint = repr(
                    (
                        "qwen4exp",
                        _CACHE_VERSION,
                        vision,
                        [
                            (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
                            for p in shards
                        ],
                        mmproj_identity,
                    )
                )
                key = hashlib.sha256(fingerprint.encode()).hexdigest()
                destination = root / "vllm-gguf" / key
                if (destination / "complete.json").is_file():
                    return str(destination)
    tensor_names: set[str] = {t["name"] for t in shard0_tensors}
    tensor_shapes: dict[str, tuple[int, ...]] = {
        t["name"]: t["shape"] for t in shard0_tensors
    }
    for shard in shards[1:]:
        _, shard_tensors, _ = read_gguf_header_full(shard)
        names = {t["name"] for t in shard_tensors}
        if tensor_names & names:
            raise ValueError(f"Duplicate tensors in GGUF shard {shard}")
        tensor_names.update(names)
        for t in shard_tensors:
            tensor_shapes[t["name"]] = t["shape"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination) + ".lock"):
        if (destination / "complete.json").is_file():
            return str(destination)
        config = qwen4_config_dict(metadata, tensor_names, tensor_shapes)
        tokenizer, tokenizer_config = qwen4_tokenizer_dicts(metadata)
        extra_files: dict = {}
        generation_pad_id = config["pad_token_id"]
        if mmproj is not None:
            from .qwen4_vision import (
                preprocessor_config_dict,
                vision_config_dict,
                vision_token_ids,
            )

            projector_metadata, projector_tensors, _ = read_gguf_header_full(mmproj)
            projector_names = {t["name"] for t in projector_tensors}
            text_config = dict(config)
            text_config.pop("architectures", None)
            generation_pad_id = text_config["pad_token_id"]
            config = {
                "model_type": "qwen4_exp",
                "architectures": ["Qwen4ExpForConditionalGeneration"],
                "text_config": text_config,
                "vision_config": vision_config_dict(
                    projector_metadata, projector_names
                ),
                "tie_word_embeddings": bool(text_config.get("tie_word_embeddings", False)),
                **vision_token_ids(metadata),
            }
            extra_files["preprocessor_config.json"] = preprocessor_config_dict(
                projector_metadata, projector_names
            )
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            path = Path(tmp)
            files = {
                "config.json": config,
                "tokenizer.json": tokenizer,
                "tokenizer_config.json": tokenizer_config,
                "generation_config.json": {
                    "eos_token_id": qwen4_eog_ids(metadata),
                    "pad_token_id": generation_pad_id,
                },
                "complete.json": {
                    "source": str(Path(model).resolve()),
                    "version": _CACHE_VERSION,
                },
                **extra_files,
            }
            for name, value in files.items():
                (path / name).write_text(
                    json.dumps(value, ensure_ascii=False), encoding="utf-8"
                )
            path.rename(destination)
    return str(destination)
