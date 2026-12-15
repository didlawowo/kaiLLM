# SPDX-License-Identifier: Apache-2.0
"""Qwen4-VL: GGUF `mmproj` projectors for `qwen4exp` checkpoints.

kaiLLM builds metadata for a `qwen4exp` GGUF as a text-only model by default,
while the runtime carries `Qwen4ExpForConditionalGeneration` (a Qwen3-VL vision
tower). When an untouched llama.cpp `mmproj-*.gguf` sits beside the shards (or
at the parent repository root), this module reads the projector metadata, writes
the `vision_config` and `preprocessor_config.json` needed by the multimodal
config, and maps projector tensors (`v.*`, `mm.*`) onto the tower parameter
names (`visual.*`).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)

# `clip.projector_type` prefixes handled by this module (llama.cpp naming).
QWEN3VL_PROJECTOR_PREFIXES = ("qwen3vl",)

MMPROJ_ENV = "KAILLM_QWEN4_MMPROJ"
_MMPROJ_DISABLED = frozenset({"0", "false", "no", "off", "none"})
_MMPROJ_PATTERN = "*mmproj*.gguf"

# Fused patch embedding: llama.cpp stores the two temporal slices separately,
# while the vision tower holds one `Conv3d(kernel=(temporal, patch, patch))` weight.
PATCH_EMBED_PROJ = "visual.patch_embed.proj.weight"
PATCH_EMBED_SLICES = (
    "visual.patch_embed.proj.weight.t0",
    "visual.patch_embed.proj.weight.t1",
)

# GGUF tensor prefix -> tower parameter prefix.
_VISION_LAYER_SUFFIXES = {
    "ln1.": "norm1.",
    "ln2.": "norm2.",
    "attn_qkv.": "attn.qkv.",
    "attn_out.": "attn.proj.",
    "ffn_up.": "mlp.linear_fc1.",
    "ffn_down.": "mlp.linear_fc2.",
}

_VISION_TOP_LEVEL = {
    "v.patch_embd.bias": "visual.patch_embed.proj.bias",
    "v.patch_embd.weight": PATCH_EMBED_SLICES[0],
    "v.position_embd.weight": "visual.pos_embed.weight",
    "v.post_ln.weight": "visual.merger.norm.weight",
    "v.post_ln.bias": "visual.merger.norm.bias",
    "mm.0.weight": "visual.merger.linear_fc1.weight",
    "mm.0.bias": "visual.merger.linear_fc1.bias",
    "mm.2.weight": "visual.merger.linear_fc2.weight",
    "mm.2.bias": "visual.merger.linear_fc2.bias",
}

_VISION_TOKEN_NAMES = {
    "image_token_id": "<|image_pad|>",
    "video_token_id": "<|video_pad|>",
    "vision_start_token_id": "<|vision_start|>",
    "vision_end_token_id": "<|vision_end|>",
}


def _matches_qwen4_mmproj(candidate: Path, hidden_size: int | None) -> bool:
    """Return True if *candidate* is a compatible Qwen3-VL GGUF projector."""
    from .qwen4_metadata import read_gguf_header_full

    try:
        metadata, _, _ = read_gguf_header_full(candidate)
    except (OSError, ValueError) as exc:
        logger.warning("Unreadable projector %s: %s", candidate, exc)
        return False
    if metadata.get("general.type") != "mmproj":
        return False
    projector = str(metadata.get("clip.projector_type") or "")
    if not projector.startswith(QWEN3VL_PROJECTOR_PREFIXES):
        logger.info(
            "Ignoring projector %s: projector_type %r is not a Qwen3-VL merger",
            candidate,
            projector,
        )
        return False
    if hidden_size is not None:
        proj_dim = metadata.get("clip.vision.projection_dim")
        if proj_dim is not None and int(proj_dim) != int(hidden_size):
            logger.info(
                "Ignoring projector %s: projection_dim=%s does not match text hidden_size=%s",
                candidate,
                proj_dim,
                hidden_size,
            )
            return False
    return True


def detect_mmproj(
    model_path: str | Path,
    *,
    hidden_size: int | None = None,
) -> Path | None:
    """Return the Qwen3-VL projector shipped with *model_path*, if any.

    kaiPTQ and Qwen4 GGUF repositories keep shards in a per-quantization folder
    with the projector at the repository root, so the parent directory is
    searched too. The projector metadata decides whether it is a compatible
    Qwen3-VL-style projector; anything else is left to the text path.

    Set ``KAILLM_QWEN4_MMPROJ=0`` (or ``none``/``off``) to disable auto-discovery,
    or pass an explicit path to a projector ``.gguf`` file.
    """
    override = os.environ.get(MMPROJ_ENV, "").strip()
    if override:
        if override.lower() in _MMPROJ_DISABLED:
            return None
        explicit = Path(override).expanduser()
        if not explicit.is_file():
            raise FileNotFoundError(f"{MMPROJ_ENV} file not found: {explicit}")
        if not _matches_qwen4_mmproj(explicit, hidden_size):
            raise ValueError(
                f"{MMPROJ_ENV} is not a compatible Qwen3-VL mmproj projector: {explicit}"
            )
        return explicit

    path = Path(model_path)
    if not path.is_file():
        return None

    seen_dirs: set[Path] = set()
    for directory in (path.parent, path.parent.parent):
        resolved_dir = directory.resolve()
        if resolved_dir in seen_dirs:
            continue
        seen_dirs.add(resolved_dir)
        for candidate in sorted(directory.glob(_MMPROJ_PATTERN)):
            if not candidate.is_file():
                continue
            if _matches_qwen4_mmproj(candidate, hidden_size):
                return candidate
    return None


def _require(metadata: dict, key: str) -> int:
    value = metadata.get(key)
    if value is None:
        raise ValueError(f"Projector metadata is missing {key}")
    return int(value)


def deepstack_indexes(metadata: dict) -> list[int]:
    """Return the tower layers whose merger output is kept (deepstack)."""
    flags = metadata.get("clip.vision.is_deepstack_layers") or ()
    return [index for index, flag in enumerate(flags) if bool(flag)]


def vision_config_dict(metadata: dict, tensor_names: set[str]) -> dict:
    """Build the `vision_config` of a `Qwen4ExpConfig` from projector metadata."""
    deepstack = deepstack_indexes(metadata)
    if deepstack:
        # The projector would also carry `v.deepstack.*` mergers; no checkpoint
        # seen so far has them, and loading one without its mergers would serve
        # a tower whose deepstack path is silently empty.
        raise NotImplementedError(
            "Projector declares deepstack layers "
            f"{deepstack}; this build maps single-merger projectors only"
        )
    patch_size = _require(metadata, "clip.vision.patch_size")
    image_size = _require(metadata, "clip.vision.image_size")
    temporal_patch_size = 2 if "v.patch_embd.weight.1" in tensor_names else 1
    return {
        "model_type": "qwen4_exp_vision",
        "depth": _require(metadata, "clip.vision.block_count"),
        "hidden_size": _require(metadata, "clip.vision.embedding_length"),
        "intermediate_size": _require(metadata, "clip.vision.feed_forward_length"),
        "num_heads": _require(metadata, "clip.vision.attention.head_count"),
        "in_channels": 3,
        "initializer_range": 0.02,
        "patch_size": patch_size,
        "spatial_merge_size": _require(metadata, "clip.vision.spatial_merge_size"),
        "temporal_patch_size": temporal_patch_size,
        "out_hidden_size": _require(metadata, "clip.vision.projection_dim"),
        # Qwen3-VL interpolates positions at runtime; the table is the square
        # grid the projector was trained on.
        "num_position_embeddings": (image_size // patch_size) ** 2,
        "hidden_act": "gelu_pytorch_tanh",
        # Transformers' Qwen4ExpVisionConfig does not set a default, while the
        # Qwen4 vision tower reads `config.vision_config.deepstack_visual_indexes`.
        "deepstack_visual_indexes": [],
    }


def preprocessor_config_dict(metadata: dict, tensor_names: set[str]) -> dict:
    """Image pipeline of the Qwen3-VL tower, as `preprocessor_config.json`."""
    patch_size = _require(metadata, "clip.vision.patch_size")
    return {
        "processor_class": "Qwen3VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessor",
        "do_resize": True,
        "resample": 3,
        "do_rescale": True,
        "rescale_factor": 1 / 255,
        "do_normalize": True,
        "image_mean": list(metadata.get("clip.vision.image_mean") or [0.5, 0.5, 0.5]),
        "image_std": list(metadata.get("clip.vision.image_std") or [0.5, 0.5, 0.5]),
        "patch_size": patch_size,
        "temporal_patch_size": 2 if "v.patch_embd.weight.1" in tensor_names else 1,
        "merge_size": _require(metadata, "clip.vision.spatial_merge_size"),
        # Resolution range of the Qwen3-VL card (min 65,536 px, max 16,777,216).
        "size": {"shortest_edge": 65536, "longest_edge": 16777216},
        "min_pixels": 65536,
        "max_pixels": 16777216,
    }


def vision_token_ids(metadata: dict) -> dict:
    """Vision special-token ids, read from the text GGUF tokenizer when present."""
    tokens = metadata.get("tokenizer.ggml.tokens")
    if not tokens:
        return {}
    positions = {token: index for index, token in enumerate(tokens)}
    return {
        key: positions[token]
        for key, token in _VISION_TOKEN_NAMES.items()
        if token in positions
    }


def name_map(metadata: dict, tensor_names: set[str]) -> dict[str, str]:
    """GGUF projector tensor -> tower parameter name, for tensors that exist."""
    depth = _require(metadata, "clip.vision.block_count")
    mapping = {source: target for source, target in _VISION_TOP_LEVEL.items()}
    if "v.patch_embd.weight.1" in tensor_names:
        mapping["v.patch_embd.weight.1"] = PATCH_EMBED_SLICES[1]
    for layer in range(depth):
        for suffix, target_suffix in _VISION_LAYER_SUFFIXES.items():
            for parameter in ("weight", "bias"):
                source = f"v.blk.{layer}.{suffix}{parameter}"
                mapping[source] = f"visual.blocks.{layer}.{target_suffix}{parameter}"
    return {source: target for source, target in mapping.items() if source in tensor_names}


def fuse_patch_embed(slices: dict[str, object]):
    """Stack the two temporal patch-embedding slices into one Conv3d weight.

    llama.cpp stores the temporal kernel as two 2-D convolutions
    (`v.patch_embd.weight` and `v.patch_embd.weight.1`, each `[hidden, 3, p, p]`);
    the tower holds a single `Conv3d` weight `[hidden, 3, temporal, p, p]`.
    """
    first = slices.get(PATCH_EMBED_SLICES[0])
    second = slices.get(PATCH_EMBED_SLICES[1])
    if first is None:
        return None
    if second is None:
        return first.unsqueeze(2)  # type: ignore[union-attr]
    import torch

    return torch.stack([first, second], dim=2)  # type: ignore[arg-type]
