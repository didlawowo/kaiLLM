"""Small serving interface; the numerical runtime is an assembled frozen payload."""

import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

from . import __version__
from ._platform import IS_WINDOWS, exec_or_run
from .cuda_host_compiler import check_host_compiler
from .models import resolve_model, resolve_ple

_MIB = 2**20
_GIB = 2**30
_GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_GGUF_SPLIT = re.compile(r"^(?P<stem>.*)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)


def _read_gguf_kv_header(path: Path) -> dict:
    """Read GGUF v2/v3 scalar and small numeric/bool array metadata (no tensor data)."""
    try:
        with open(path, "rb", buffering=1 << 18) as stream:
            if stream.read(4) != b"GGUF":
                return {}
            version = struct.unpack("<I", stream.read(4))[0]
            if version not in (2, 3):
                return {}
            _tensors, count = struct.unpack("<QQ", stream.read(16))

            def read_u64():
                return struct.unpack("<Q", stream.read(8))[0]

            def read_str():
                return stream.read(read_u64()).decode("utf-8", "replace")

            metadata = {}
            for _ in range(count):
                key = read_str()
                kind = struct.unpack("<I", stream.read(4))[0]
                if kind == 8:
                    metadata[key] = read_str()
                elif kind == 9:
                    item, length = struct.unpack("<IQ", stream.read(12))
                    if item == 8:
                        for _ in range(length):
                            stream.seek(read_u64(), 1)
                    elif item in _GGUF_SCALARS:
                        fmt = _GGUF_SCALARS[item]
                        elem_size = struct.calcsize("<" + fmt)
                        if length <= 256:
                            metadata[key] = list(struct.unpack("<" + fmt * length, stream.read(length * elem_size)))
                        else:
                            stream.seek(length * elem_size, 1)
                    else:
                        return metadata
                elif kind in _GGUF_SCALARS:
                    fmt = _GGUF_SCALARS[kind]
                    metadata[key] = struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))[0]
                else:
                    return metadata
            return metadata
    except (OSError, struct.error, ValueError):
        return {}


def _gguf_shards(path: Path) -> list[Path]:
    match = _GGUF_SPLIT.match(path.name)
    if match is None:
        return [path]
    count = int(match["count"])
    return [path.with_name(f"{match['stem']}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]


def _is_host_engram_only_shard(path: Path) -> bool:
    """Return True if a GGUF shard stores only the zero-VRAM host-mmap PLE table."""
    try:
        with open(path, "rb", buffering=1 << 18) as stream:
            if stream.read(4) != b"GGUF":
                return False
            if struct.unpack("<I", stream.read(4))[0] not in (2, 3):
                return False
            ntensors, nkv = struct.unpack("<QQ", stream.read(16))
            if ntensors != 1:
                return False

            def read_u64():
                return struct.unpack("<Q", stream.read(8))[0]

            for _ in range(nkv):
                stream.seek(read_u64(), 1)
                kind = struct.unpack("<I", stream.read(4))[0]
                if kind == 8:
                    stream.seek(read_u64(), 1)
                elif kind == 9:
                    item, length = struct.unpack("<IQ", stream.read(12))
                    if item == 8:
                        for _ in range(length):
                            stream.seek(read_u64(), 1)
                    elif item in _GGUF_SCALARS:
                        stream.seek(length * struct.calcsize("<" + _GGUF_SCALARS[item]), 1)
                    else:
                        return False
                elif kind in _GGUF_SCALARS:
                    stream.seek(struct.calcsize("<" + _GGUF_SCALARS[kind]), 1)
                else:
                    return False
            name = stream.read(read_u64()).decode("utf-8", "replace")
            return name == "per_layer_token_embd.weight"
    except (OSError, struct.error, ValueError):
        return False


def _find_qwen4_mmproj(model_path: Path, hidden_size: int | None = None) -> Path | None:
    """Locate an adjacent compatible Qwen3-VL mmproj GGUF for auto-KV weight sizing."""
    override = os.environ.get("KAILLM_QWEN4_MMPROJ", "").strip()
    if override:
        if override.lower() in ("0", "false", "no", "off", "none"):
            return None
        cand = Path(override).expanduser()
        return cand if cand.is_file() else None
    seen_dirs: set[Path] = set()
    for directory in (model_path.parent, model_path.parent.parent):
        resolved_dir = directory.resolve()
        if resolved_dir in seen_dirs:
            continue
        seen_dirs.add(resolved_dir)
        for cand in sorted(directory.glob("*mmproj*.gguf")):
            if not cand.is_file():
                continue
            md = _read_gguf_kv_header(cand)
            if md.get("general.type") != "mmproj":
                continue
            if not str(md.get("clip.projector_type") or "").startswith("qwen3vl"):
                continue
            proj_dim = md.get("clip.vision.projection_dim")
            if hidden_size is not None and proj_dim is not None and int(proj_dim) != int(hidden_size):
                continue
            return cand
    return None


def _gguf_token_embd_bytes(path: Path) -> int:
    """Return raw byte size of `token_embd.weight` from GGUF header (0 if absent)."""
    try:
        with open(path, "rb", buffering=1 << 18) as stream:
            if stream.read(4) != b"GGUF" or struct.unpack("<I", stream.read(4))[0] not in (2, 3):
                return 0
            ntensors, nkv = struct.unpack("<QQ", stream.read(16))

            def read_u64():
                return struct.unpack("<Q", stream.read(8))[0]

            for _ in range(nkv):
                stream.seek(read_u64(), 1)
                kind = struct.unpack("<I", stream.read(4))[0]
                if kind == 8:
                    stream.seek(read_u64(), 1)
                elif kind == 9:
                    item, length = struct.unpack("<IQ", stream.read(12))
                    if item == 8:
                        for _ in range(length):
                            stream.seek(read_u64(), 1)
                    elif item in _GGUF_SCALARS:
                        stream.seek(length * struct.calcsize("<" + _GGUF_SCALARS[item]), 1)
                    else:
                        return 0
                elif kind in _GGUF_SCALARS:
                    stream.seek(struct.calcsize("<" + _GGUF_SCALARS[kind]), 1)
                else:
                    return 0
            for _ in range(ntensors):
                name = stream.read(read_u64()).decode("utf-8", "replace")
                ndims = struct.unpack("<I", stream.read(4))[0]
                dims = struct.unpack(f"<{ndims}Q", stream.read(8 * ndims))
                qtype_id, _rel = struct.unpack("<IQ", stream.read(12))
                if name == "token_embd.weight":
                    # BF16=30, F16=1 -> 2 bytes/elem; F32=0 -> 4 bytes/elem
                    elem_bytes = 2 if qtype_id in (1, 30) else (4 if qtype_id == 0 else 0)
                    if elem_bytes:
                        n = 1
                        for d in dims:
                            n *= int(d)
                        return n * elem_bytes
                    return 0
    except (OSError, struct.error, ValueError):
        return 0
    return 0


def _gguf_vram_weight_bytes(
    model_path: Path,
    arch: str | None,
    *,
    hidden_size: int | None = None,
    language_model_only: bool = False,
) -> int:
    total = 0
    for shard in _gguf_shards(model_path):
        if not shard.is_file():
            continue
        if arch in ("qwen4exp", "deepseek41") and _is_host_engram_only_shard(shard):
            continue
        shard_bytes = shard.stat().st_size
        if arch == "deepseek41":
            # DeepSeek-V4.1 pins original BF16 token_embd.weight on CPU (excluded from GPU VRAM).
            shard_bytes = max(0, shard_bytes - _gguf_token_embd_bytes(shard))
        total += shard_bytes
    if arch == "qwen4exp" and not language_model_only:
        mmproj = _find_qwen4_mmproj(model_path, hidden_size=hidden_size)
        if mmproj is not None and mmproj.is_file():
            total += mmproj.stat().st_size
    return total


def _first_int(metadata: dict, key: str, default: int = 0) -> int:
    value = metadata.get(key)
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return int(value[0]) if value else default
    return int(value)


def _flag_value(forwarded: list[str], name: str) -> str | None:
    prefix = name + "="
    for i, item in enumerate(forwarded):
        if item == name and i + 1 < len(forwarded):
            return forwarded[i + 1]
        if item.startswith(prefix):
            return item[len(prefix):]
    return None


def _has_flag(forwarded: list[str], name: str) -> bool:
    prefix = name + "="
    return any(item == name or item.startswith(prefix) for item in forwarded)


def _consensus_streams(forwarded: list[str]) -> int:
    """Return requested --consensus stream count from forwarded flags (0 if disabled)."""
    for i, item in enumerate(forwarded):
        if item == "--consensus":
            if i + 1 < len(forwarded) and forwarded[i + 1].isdigit():
                return int(forwarded[i + 1])
            return 5
        if item.startswith("--consensus="):
            raw = item.split("=", 1)[1]
            if raw.isdigit():
                return int(raw)
    return 0


def _align_up(value: int, step: int) -> int:
    return ((value + step - 1) // step) * step


def _align_down(value: int, step: int) -> int:
    return (value // step) * step


def _estimate_kv_bytes(path: Path, max_model_len: int, *, has_dspark: bool = False) -> tuple[int, int] | None:
    """Estimate (minimum, target) BF16 KV cache bytes for max_model_len from GGUF header metadata."""
    md = _read_gguf_kv_header(path)
    arch = md.get("general.architecture")
    if not arch:
        return None
    fixed = (384 if has_dspark else 256) * _MIB
    if arch in ("inkling2_loop", "inkling2"):
        hkv = _first_int(md, f"{arch}.attention.head_count_kv", 4)
        hd = _first_int(md, f"{arch}.attention.key_length", 128)
        pattern = md.get(f"{arch}.attention.sliding_window_pattern")
        if arch == "inkling2_loop":
            n_phys = _first_int(md, f"{arch}.block_count", 24)
            start = _first_int(md, f"{arch}.loop.start", 0)
            end = _first_int(md, f"{arch}.loop.end", 0)
            passes = _first_int(md, f"{arch}.loop.count", 1)
            if 0 <= start < end <= n_phys and passes >= 1:
                visits = list(range(start)) + list(range(start, end)) * passes + list(range(end, n_phys))
            else:
                visits = list(range(n_phys))
            if isinstance(pattern, list) and len(pattern) >= n_phys:
                n_full = sum(1 for v in visits if not bool(pattern[v]))
            else:
                n_full = max(1, len(visits) // 4)
        else:
            n_logical = _first_int(md, f"{arch}.block_count", 48)
            if isinstance(pattern, list) and len(pattern) == n_logical:
                n_full = sum(1 for x in pattern if not bool(x))
            else:
                n_full = max(1, n_logical // 4)
        # Inkling's vLLM hybrid KV pool unifies full-attention, SWA and short-conv pages (~1.35x full-attn KV;
        # ~1.65x with --dspark due to the drafter's 3-layer KV cache and extended speculative conv state).
        hybrid_mult = 1.65 if has_dspark else 1.35
        per_token = int(n_full * 2 * hkv * hd * 2 * hybrid_mult)
    elif arch == "qwen35":
        n_layers = _first_int(md, "qwen35.block_count", 0)
        interval = max(_first_int(md, "qwen35.full_attention_interval", 4), 1)
        n_full = max(1, n_layers // interval) if n_layers else 0
        hkv = _first_int(md, "qwen35.attention.head_count_kv", 4)
        hd = _first_int(md, "qwen35.attention.key_length", 256)
        per_token = int(n_full * 2 * hkv * hd * 2 * 1.35)
    elif arch == "qwen4exp":
        n_blocks = _first_int(md, "qwen4exp.block_count", 41)
        nextn = _first_int(md, "qwen4exp.nextn_predict_layers", 0)
        n_layers = max(1, n_blocks - nextn)
        rec = md.get("qwen4exp.attention.recurrent_layers")
        if isinstance(rec, list) and len(rec) >= n_layers:
            n_qsa = sum(1 for x in rec[:n_layers] if not bool(x))
        else:
            interval = max(_first_int(md, "qwen4exp.full_attention_interval", 4), 1)
            n_qsa = max(1, n_layers // interval)
        n_qsa += max(0, nextn)
        hkv = _first_int(md, "qwen4exp.attention.head_count_kv", 2)
        hd = _first_int(md, "qwen4exp.attention.key_length", 256)
        idx_hkv = _first_int(md, "qwen4exp.attention.indexer.head_count_kv", 1)
        idx_hd = _first_int(md, "qwen4exp.attention.indexer.key_length", 128)
        ratios = md.get("qwen4exp.attention.compress_ratios")
        ratio = next((int(r) for r in ratios if int(r) > 0), 4) if isinstance(ratios, list) else 4
        # Main BF16/FP16 KV + QSA raw/compressed indexer key caches + hybrid GDN/PLE pool overhead.
        per_layer = 2 * hkv * hd * 2 + idx_hkv * idx_hd * 2 * (1.0 + 1.0 / max(ratio, 1))
        per_token = int(n_qsa * per_layer * 1.35)
        fixed = max(fixed, 384 * _MIB)
    elif arch == "lfm3":
        hkv_raw = md.get("lfm3.attention.head_count_kv")
        if isinstance(hkv_raw, list) and hkv_raw:
            n_full = sum(1 for v in hkv_raw if int(v) > 0)
            hkv = max(int(v) for v in hkv_raw)
        else:
            n_full = max(1, _first_int(md, "lfm3.block_count", 0) // 3)
            hkv = _first_int(md, "lfm3.attention.head_count_kv", 8)
        hd = _first_int(md, "lfm3.attention.key_length", 64)
        per_token = int(n_full * 2 * hkv * hd * 2 * 1.35)
    elif arch == "nanbeige":
        n_phys = _first_int(md, "nanbeige.block_count", 22)
        n_loops = max(1, _first_int(md, "nanbeige.num_loops", 1))
        n_layers = n_phys * n_loops
        hkv = _first_int(md, "nanbeige.attention.head_count_kv", 8)
        hd = _first_int(md, "nanbeige.attention.key_length", 128)
        per_token = int(n_layers * 2 * hkv * hd * 2 * 1.05)
    elif arch == "deepseek41":
        # CSA2 shared compressed KV cache: only kv_source_layers allocate long-context compressed
        # KV + indexer K rows (`(head_dim + index_head_dim) * 2` bytes / ratio); raw sliding window
        # is bounded by `window_size` tokens.
        hd = _first_int(md, "deepseek41.attention.key_length", 512)
        idx_hd = _first_int(md, "deepseek41.attention.indexer.key_length", 128)
        kv_srcs = md.get("deepseek41.attention.kv_source_layers")
        ratios = md.get("deepseek41.attention.compress_ratios")
        if isinstance(kv_srcs, list) and kv_srcs and isinstance(ratios, list):
            comp_bytes_per_tok = sum(
                (hd + idx_hd) * 2.0 / max(int(ratios[int(il)]), 1)
                for il in kv_srcs
                if 0 <= int(il) < len(ratios)
            )
        else:
            comp_bytes_per_tok = 4 * (hd + idx_hd) * 2.0 / 2.0
        per_token = max(1, int(comp_bytes_per_tok * 1.25))
        fixed = max(fixed, 512 * _MIB)
    else:
        n_layers = _first_int(md, f"{arch}.block_count", 0)
        hkv = _first_int(md, f"{arch}.attention.head_count_kv", 0)
        hd = _first_int(md, f"{arch}.attention.key_length", 0)
        per_token = int(n_layers * 2 * hkv * hd * 2 * 1.15)
    if per_token <= 0:
        return None
    min_kv = _align_up(max_model_len * per_token + fixed, 64 * _MIB)
    target_kv = _align_up(int(min_kv * 1.20), 64 * _MIB)
    return min_kv, target_kv


def _is_engram_tensor_name(name: str) -> bool:
    return "ple_embedding" in name or "ngram_embedding" in name or ".engram." in name


def _safetensors_vram_weight_bytes(model_dir: Path) -> int:
    """Sum on-GPU weight bytes in a Humming/safetensors directory, excluding CPU-offloaded Engram tables."""
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        return 0
    index_path = model_dir / "model.safetensors.index.json"
    engram_only_shards: set[str] = set()
    if index_path.is_file():
        try:
            wmap = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            by_shard: dict[str, list[str]] = {}
            for k, fname in wmap.items():
                by_shard.setdefault(str(fname), []).append(str(k))
            for fname, keys in by_shard.items():
                if keys and all(_is_engram_tensor_name(k) for k in keys):
                    engram_only_shards.add(fname)
        except (OSError, ValueError):
            pass

    total = 0
    for shard in shards:
        if shard.name in engram_only_shards:
            continue
        parsed = False
        try:
            fsize = shard.stat().st_size
            with open(shard, "rb") as stream:
                raw_len = stream.read(8)
                if len(raw_len) == 8:
                    hdr_len = struct.unpack("<Q", raw_len)[0]
                    if 2 <= hdr_len <= min(fsize - 8, 64 * _MIB):
                        hdr = json.loads(stream.read(hdr_len).decode("utf-8"))
                        if isinstance(hdr, dict):
                            shard_bytes = 0
                            for k, meta in hdr.items():
                                if k == "__metadata__" or not isinstance(meta, dict):
                                    continue
                                if _is_engram_tensor_name(k):
                                    continue
                                offs = meta.get("data_offsets")
                                if isinstance(offs, list) and len(offs) == 2:
                                    shard_bytes += max(0, int(offs[1]) - int(offs[0]))
                            total += shard_bytes
                            parsed = True
        except (OSError, ValueError, struct.error):
            pass
        if not parsed:
            try:
                total += shard.stat().st_size
            except OSError:
                pass
    return total


def _estimate_humming_kv_bytes(model_dir: Path, max_model_len: int) -> tuple[tuple[int, int] | None, str | None]:
    """Estimate (minimum, target) BF16 KV cache bytes and arch from a Humming checkpoint's config.json."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None, None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    qcfg = cfg.get("quantization_config") or {}
    if qcfg.get("quant_method") != "humming":
        return None, None

    tc = cfg.get("text_config") or cfg
    model_type = str(cfg.get("model_type") or tc.get("model_type") or "").lower()
    archs = [str(a) for a in (cfg.get("architectures") or [])]
    if "qwen4_exp" in model_type or any("Qwen4Exp" in a for a in archs):
        arch = "qwen4exp"
    elif "qwen3_5" in model_type or "qwen35" in model_type:
        arch = "qwen35"
    else:
        arch = model_type or "humming"

    n_layers = int(tc.get("num_hidden_layers", 0) or 0)
    hkv = int(tc.get("num_key_value_heads", 0) or 0)
    hd = int(tc.get("head_dim", 0) or 0)
    if n_layers <= 0 or hkv <= 0 or hd <= 0:
        return None, arch

    fixed = 256 * _MIB
    if arch == "qwen4exp":
        layer_types = tc.get("layer_types")
        if isinstance(layer_types, list) and len(layer_types) >= n_layers:
            n_qsa = sum(1 for lt in layer_types[:n_layers] if str(lt) == "full_attention")
        else:
            interval = max(int(tc.get("full_attention_interval", 4) or 4), 1)
            n_qsa = max(1, n_layers // interval)
        # Count MTP layer only if safetensors actually include MTP weights.
        nextn = int(tc.get("num_nextn_predict_layers", 0) or cfg.get("num_nextn_predict_layers", 0) or 0)
        index_path = model_dir / "model.safetensors.index.json"
        if nextn > 0 and index_path.is_file():
            try:
                wmap = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
                if not any(".mtp." in k or k.startswith("mtp.") for k in wmap):
                    nextn = 0
            except (OSError, ValueError):
                nextn = 0
        n_qsa += max(0, nextn)
        idx_hkv = int(tc.get("indexer_n_kv_heads", 1) or 1)
        idx_hd = int(tc.get("indexer_head_dim", 128) or 128)
        ratios = tc.get("compress_ratios")
        ratio = next((int(r) for r in ratios if int(r) > 0), 4) if isinstance(ratios, list) else 4
        per_layer = 2 * hkv * hd * 2 + idx_hkv * idx_hd * 2 * (1.0 + 1.0 / max(ratio, 1))
        per_token = int(n_qsa * per_layer * 1.35)
        fixed = max(fixed, 384 * _MIB)
    elif arch == "qwen35":
        interval = max(int(tc.get("full_attention_interval", 4) or 4), 1)
        n_full = max(1, n_layers // interval)
        per_token = int(n_full * 2 * hkv * hd * 2 * 1.35)
    else:
        per_token = int(n_layers * 2 * hkv * hd * 2 * 1.15)
    if per_token <= 0:
        return None, arch
    min_kv = _align_up(max_model_len * per_token + fixed, 64 * _MIB)
    target_kv = _align_up(int(min_kv * 1.20), 64 * _MIB)
    return (min_kv, target_kv), arch


def _auto_kv_cache_bytes(model: str, max_model_len: int, gpu: dict | None, stages: int,
                         forwarded: list[str], base_kv: int) -> tuple[int, bool]:
    """Automatically size KV cache from available GPU VRAM by default across GGUF and Humming checkpoints.

    Scales UP on large GPUs (e.g. 24/32/48/96 GiB) so available VRAM is used for concurrency and
    prefix caching, and scales DOWN safely on tight or partially-occupied GPUs (using live
    `free_memory_MiB` when reported) so startup avoids OOM. Honors `--cpu-fit` and explicit
    `--gpu-memory-utilization`.
    """
    if _has_flag(forwarded, "--cpu-fit"):
        return base_kv, False
    model_path = Path(model)
    estimate: tuple[int, int] | None = None
    arch: str | None = None
    raw_weights = 0
    if model_path.is_file():
        md = _read_gguf_kv_header(model_path)
        arch = md.get("general.architecture")
        estimate = _estimate_kv_bytes(model_path, max_model_len, has_dspark=_has_flag(forwarded, "--dspark"))
        extra_raw = _flag_value(forwarded, "--extra-vllm-args") or ""
        lm_only = _has_flag(forwarded, "--language-model-only") or "--language-model-only" in extra_raw
        hidden_size = _first_int(md, "qwen4exp.embedding_length", 0) or None
        raw_weights = _gguf_vram_weight_bytes(
            model_path, arch, hidden_size=hidden_size, language_model_only=lm_only
        )
    elif model_path.is_dir() and (model_path / "config.json").is_file():
        estimate, arch = _estimate_humming_kv_bytes(model_path, max_model_len)
        raw_weights = _safetensors_vram_weight_bytes(model_path)
    else:
        return base_kv, False

    kv_dtype = (_flag_value(forwarded, "--kv-cache-dtype") or "auto").lower()
    compressed = kv_dtype not in ("auto", "bfloat16", "bf16", "float16", "fp16", "half")

    if gpu is not None and gpu.get("total_memory_MiB") is not None:
        total_per_gpu = gpu["total_memory_MiB"] * _MIB
        free_mib = gpu.get("free_memory_MiB")
        effective_per_gpu = min(total_per_gpu, free_mib * _MIB) if free_mib is not None else total_per_gpu
        util_raw = _flag_value(forwarded, "--gpu-memory-utilization")
        if util_raw is not None:
            try:
                util = float(util_raw)
                if 0.0 < util <= 1.0:
                    effective_per_gpu = min(effective_per_gpu, int(total_per_gpu * util))
            except ValueError:
                pass
        budget_bytes = effective_per_gpu * stages

        # Qwen4-Exp automatically offloads routed MoE experts to CPU RAM on tight-VRAM GPUs (<10 GiB),
        # leaving ~3.42 GiB of resident non-expert weights in VRAM; reserve >=1.1 GiB scratch so
        # exact FP16 KV auto-sizes cleanly to ~1.0 GiB (~40k tokens) on 6 GB RTX 2060 & GTX 1660S.
        if arch == "qwen4exp" and budget_bytes < 10 * _GIB and raw_weights > int(3.0 * _GIB):
            raw_weights = int(3.5 * _GIB)
            overhead = int(1.1 * _GIB) * stages
        elif effective_per_gpu <= 16 * _GIB:
            overhead = int(1.8 * _GIB) * stages
        else:
            overhead = max(int(3.0 * _GIB), int(effective_per_gpu * 0.08)) * stages

        drafter_bytes = (600 * _MIB if _has_flag(forwarded, "--dspark") else 0) + (
            1600 * _MIB if _has_flag(forwarded, "--dspine") else 0
        )
        available_kv = _align_down(budget_bytes - int(raw_weights * 1.08) - drafter_bytes - overhead, 64 * _MIB)

        if not compressed and estimate is not None:
            min_kv, _target_kv = estimate
            if available_kv < min_kv:
                raise ValueError(
                    f"Requested --max-model-len {max_model_len} needs about {min_kv / _GIB:.2f} GiB of KV cache, "
                    f"but only {max(available_kv, 0) / _GIB:.2f} GiB is estimated available after loading "
                    f"{model_path.name} ({raw_weights / _GIB:.1f} GiB) on "
                    f"{budget_bytes / _GIB:.1f} GiB available VRAM. Lower --max-model-len, pass an explicit "
                    f"--kv-cache-memory-bytes, or use --cpu-fit."
                )

        if available_kv <= 0:
            if compressed:
                chosen = min(base_kv, 512 * _MIB)
                return chosen, chosen != base_kv
            return base_kv, False

        chosen = max(256 * _MIB, _align_down(available_kv // stages, 64 * _MIB))
        return chosen, chosen != base_kv

    # Unified-memory or dry-run targets without reported total VRAM (e.g. DGX Spark GB10):
    if estimate is None:
        return base_kv, False
    _min_kv, target_kv = estimate
    if target_kv <= base_kv:
        return base_kv, False
    chosen = max(base_kv, _align_up(target_kv // stages, 64 * _MIB))
    return chosen, chosen != base_kv


def payload_root():
    return Path(__file__).resolve().parent / "_runtime"


def checkout_source():
    stamp = payload_root() / "checkout-source.sha256"
    return stamp.read_text().strip() if stamp.is_file() else None


def query_gpu(device="0"):
    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap,memory.total,memory.free,name", "--format=csv,noheader,nounits", "-i", device],
        capture_output=True, text=True, check=True,
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Missing CUDA device inventory")
    parsed_rows = []
    has_free = True
    for line in lines:
        parts4 = line.split(",", 3)
        if len(parts4) == 4 and ("N/A" in parts4[2] or parts4[2].strip().isdigit()):
            parsed_rows.append((parts4[0].strip(), parts4[1].strip(), parts4[2].strip(), parts4[3].strip()))
        else:
            has_free = False
            parts3 = line.split(",", 2)
            if len(parts3) != 3:
                raise ValueError("Missing CUDA device inventory")
            parsed_rows.append((parts3[0].strip(), parts3[1].strip(), None, parts3[2].strip()))
    capabilities = {row[0] for row in parsed_rows}
    if len(capabilities) != 1:
        raise ValueError("Select GPUs with the same compute capability for a shared runtime")
    capability = capabilities.pop()
    total_mem = (
        None if any("N/A" in row[1] for row in parsed_rows)
        else min(int(row[1]) for row in parsed_rows)
    )
    result = {
        "compute_capability": capability,
        "total_memory_MiB": total_mem,
        "name": ", ".join(row[3] for row in parsed_rows),
    }
    if has_free:
        result["free_memory_MiB"] = (
            None if any(row[2] is None or "N/A" in row[2] for row in parsed_rows)
            else min(int(row[2]) for row in parsed_rows)
        )
    return result


def parser():
    result = argparse.ArgumentParser(prog="kaillm", description="Batched inference for GGUF and kaiPTQ models.")
    source = checkout_source()
    version = "kaiLLM " + __version__
    if source:
        version += " (checkout " + source[:12] + ")"
    result.add_argument("--version", action="version", version=version)
    commands = result.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Inspect installation and GPU availability without loading a model")
    doctor.add_argument("--device", default="0")
    serve = commands.add_parser("serve", help="Start an OpenAI-compatible server for a GGUF or Humming checkpoint")
    serve.add_argument("model", help="Local GGUF/Humming checkpoint or Hugging Face owner/repository:filename.gguf")
    serve.add_argument("--filename", help="GGUF filename when model is a Hugging Face repository")
    serve.add_argument("--revision", default="main", help="Hugging Face model revision")
    serve.add_argument("--ple", metavar="ENGRAM_FILE",
                       help="External Qwen4 PLE/Engram table (local .gguf/.gguf_file or "
                            "Hugging Face owner/repository:path/to/engram.gguf_file)")
    serve.add_argument("--tokenizer", help="Tokenizer override. By default it follows the GGUF: "
                       "LiquidAI/LFM3-1.7B for LFM3, the GGUF's own tokenizer for Qwen3.5/Qwen3.8/Qwen4")
    serve.add_argument("--plan", choices=("exact", "balanced", "fast", "speed", "max-speed", "ultra"), default=None,
                       help="Serving speed/fidelity preset: exact (BF16/FP16 activations, default), "
                            "balanced (near-lossless universal INT8 activation quant), "
                            "fast/speed (peak 8-bit throughput for the target GPU), "
                            "max-speed/ultra (fast + --trust-me-bro 1)")
    serve.add_argument("--activation-quant", "--act", dest="activation_quant",
                       choices=("none", "off", "auto", "i8", "int8", "i8_row", "i8_hybrid", "fp8", "fp8_row",
                                "i8_moe", "fp8_moe", "i8_all", "fp8_all"),
                       default=None,
                       help="Enable dynamic 8-bit activation quantization across Dondon, Chimachima, and Dokidoki "
                            "(overrides --plan; e.g. --act auto, --act i8, --act fp8, --act none)")
    serve.add_argument("--loop-breaker", dest="loop_breaker", default=None,
                       help="Zero-overhead reasoning hesitation loop-breaker via lm_head output bias "
                            "(off, hmm3, mild, strong, hmm3:<lam>, or ids:<id1,id2,...>:<lam>)")
    serve.add_argument("--max-num-seqs", type=int, default=8)
    serve.add_argument("--max-model-len", type=int, default=8192)
    serve.add_argument("--kv-cache-memory-bytes", type=int,
                       help="Explicit KV cache size in bytes (default: automatically sized from available GPU VRAM)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--served-model-name", default="kaillm")
    serve.add_argument("--device", help="Comma-separated CUDA device IDs or UUIDs")
    serve.add_argument("--cuda-home", help="CUDA toolkit directory. The isolated toolkit is used by default.")
    serve.add_argument("--pipeline-parallel-size", type=int, default=1,
                       help="Number of GPUs to use for successive model layers")
    serve.add_argument("--tensor-parallel-size", type=int, default=1,
                       help="Number of GPUs to shard model weights across")
    serve.add_argument("--dry-run", action="store_true", help="Prepare a command without starting the runtime")
    serve.add_argument("--compute-capability", choices=("7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0", "12.1"), help=argparse.SUPPRESS)
    return result


def prepare_serve(args, forwarded):
    if any(value <= 0 for value in (args.max_num_seqs, args.max_model_len, args.port)) or args.port > 65535:
        raise ValueError("Sequence capacity, context length and port must be positive")
    if args.compute_capability and not args.dry_run:
        raise ValueError("--compute-capability is available only with --dry-run")
    stages = args.pipeline_parallel_size
    tp_size = getattr(args, "tensor_parallel_size", 1)
    if stages < 1 or tp_size < 1:
        raise ValueError("Pipeline and tensor parallel sizes must be positive")
    world_size = stages * tp_size
    if args.device is not None:
        device = args.device
    elif world_size == 1:
        device = "0"
    else:
        available = os.environ.get("CUDA_VISIBLE_DEVICES")
        ids = available.split(",") if available is not None else list(map(str, range(world_size)))
        device = ",".join(ids[:world_size])
    selected = [value.strip() for value in device.split(",") if value.strip()]
    if len(set(selected)) < world_size:
        raise ValueError("Select at least one distinct CUDA device per parallel worker")
    gpu = None if args.compute_capability else query_gpu(device)
    capability = args.compute_capability or gpu["compute_capability"]
    if capability not in ("7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0", "12.1"):
        raise ValueError("Supported CUDA compute capabilities are 7.5, 8.0, 8.6, 8.9, 9.0, 10.0, 12.0 and 12.1")
    # DSpine adds a 1.5 GB drafter. On GPUs with 16 GB or less, a 1 GiB KV cache (8,192 tokens for one sequence) and
    # 512-token prefill chunks keep the server within the GPU's memory: beyond it, decoding gets about 4x slower.
    small_dspine = any(a == "--dspine" or a.startswith("--dspine=") for a in forwarded) and (
        gpu["total_memory_MiB"] is not None and gpu["total_memory_MiB"] <= 16 * 1024 if gpu else capability in ("7.5", "8.6"))
    kv = args.kv_cache_memory_bytes
    if kv is not None and kv <= 0:
        raise ValueError("KV reservation must be positive")
    root = payload_root()
    launcher = root / "deployment/serve.py"
    if not launcher.is_file():
        hint = "powershell -ExecutionPolicy Bypass -File install.ps1" if IS_WINDOWS else "bash install.sh"
        raise RuntimeError(f"The runtime payload is missing. Run `{hint}` from the kaiLLM source or release archive.")
    model = resolve_model(args.model, filename=args.filename, revision=args.revision, dry_run=args.dry_run)
    ple = (
        resolve_ple(args.ple, revision=args.revision, dry_run=args.dry_run)
        if getattr(args, "ple", None) is not None
        else None
    )
    auto_sized_kv = False
    if kv is None:
        base_kv = 2**30 if small_dspine else (2 if capability in ("7.5", "8.6") else 4) * 2**30
        if small_dspine:
            kv = base_kv
        else:
            kv, auto_sized_kv = _auto_kv_cache_bytes(model, args.max_model_len, gpu, world_size, forwarded, base_kv)
    if auto_sized_kv and not args.dry_run:
        avail_note = ""
        if gpu is not None and gpu.get("total_memory_MiB") is not None:
            eff_mib = min(gpu["total_memory_MiB"], gpu["free_memory_MiB"]) if gpu.get("free_memory_MiB") is not None else gpu["total_memory_MiB"]
            avail_note = f" from {eff_mib * _MIB * world_size / _GIB:.1f} GiB available VRAM"
        print(f"kaiLLM: auto-sized --kv-cache-memory-bytes to {kv / _GIB:.2f} GiB{avail_note} "
              f"(max-model-len {args.max_model_len})", file=sys.stderr)
    effective_max_num_seqs = max(args.max_num_seqs, _consensus_streams(forwarded))
    command = [sys.executable, str(launcher), model,
               "--max-num-seqs", str(effective_max_num_seqs),
               "--max-model-len", str(args.max_model_len),
               "--kv-cache-memory-bytes", str(kv),
               "--host", args.host, "--port", str(args.port),
               "--served-model-name", args.served_model_name,
               "--device", device, *forwarded]
    if getattr(args, "plan", None) is not None and not _has_flag(forwarded, "--plan"):
        command.extend(["--plan", args.plan])
    if getattr(args, "activation_quant", None) is not None and not (
        _has_flag(forwarded, "--activation-quant") or _has_flag(forwarded, "--act")
    ):
        command.extend(["--activation-quant", args.activation_quant])
    if getattr(args, "loop_breaker", None) is not None and not _has_flag(forwarded, "--loop-breaker"):
        command.extend(["--loop-breaker", args.loop_breaker])
    if ple is not None:
        command.extend(["--ple", ple])
    if stages > 1:
        command += ["--pipeline-parallel-size", str(stages)]
    if tp_size > 1:
        command += ["--tensor-parallel-size", str(tp_size)]
    cuda_home = getattr(args, "cuda_home", None)
    if cuda_home is not None:
        command.extend(["--cuda-home", cuda_home])
    if args.tokenizer is not None:
        command[3:3] = ["--tokenizer", args.tokenizer]
    if small_dspine and not any(a == "--max-num-batched-tokens" or a.startswith("--max-num-batched-tokens=")
                                for a in forwarded):
        command.extend(["--max-num-batched-tokens", "512"])
    elif (
        gpu is not None
        and gpu["total_memory_MiB"] is not None
        and gpu["total_memory_MiB"] * _MIB * stages <= 8 * _GIB
        and Path(model).is_file()
        and _read_gguf_kv_header(Path(model)).get("general.architecture") == "qwen4exp"
        and not any(a == "--max-num-batched-tokens" or a.startswith("--max-num-batched-tokens=") for a in forwarded)
    ):
        command.extend(["--max-num-batched-tokens", "1024"])
    if args.dry_run:
        command.extend(["--dry-run", "--compute-capability", capability])
    environment = dict(os.environ)
    environment.setdefault("OMP_NUM_THREADS", "8")
    if ple is not None:
        environment["KAILLM_QWEN4_PLE"] = ple
        if Path(model).is_file() and _read_gguf_kv_header(Path(model)).get("general.architecture") == "deepseek41":
            environment["KAILLM_DEEPSEEK41_ENGRAM"] = ple
    assets = root / "runtime-native-cache/native-assets.json"
    if assets.is_file():
        environment["KAILLM_NATIVE_ASSETS"] = str(assets)
    compiler = check_host_compiler(environment, cuda_home=cuda_home)
    if compiler is not None:
        environment.update(compiler["environment"])
        if not args.dry_run and compiler["status"] != "explicit":
            print("kaiLLM: " + compiler["message"], file=sys.stderr)
    return command, environment


def main(argv=None):
    arguments = parser()
    args, forwarded = arguments.parse_known_args(argv)
    try:
        if args.command == "doctor":
            if forwarded:
                arguments.error("Unrecognized doctor arguments: " + " ".join(forwarded))
            status = {"kaiLLM": __version__, "Python": sys.version.split()[0],
                      "runtime_payload": str(payload_root()),
                      "runtime_payload_present": (payload_root() / "deployment/serve.py").is_file()}
            source = checkout_source()
            if source:
                status["checkout_source"] = source
            try:
                status["GPU"] = query_gpu(args.device)
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                status["GPU_error"] = str(error)
            if "GPU" in status:
                from .gguf_extension import status as extension_status

                extension = extension_status(status["GPU"]["compute_capability"])
                if extension is not None:
                    status["GGUF_CUDA_extension"] = extension
            compiler = check_host_compiler(os.environ)
            if compiler is not None:
                status["CUDA_host_compiler"] = compiler
            print(json.dumps(status, indent=2))
            return 0 if status["runtime_payload_present"] and "GPU" in status else 1
        command, environment = prepare_serve(args, forwarded)
        return exec_or_run(command, environment)
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
        arguments.exit(2, "kaillm: " + str(error) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
