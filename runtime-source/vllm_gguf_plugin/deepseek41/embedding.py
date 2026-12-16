# SPDX-License-Identifier: Apache-2.0
"""CPU-pinned original BF16 `token_embd.weight` for DeepSeek-V4.1 (`deepseek41`).

DeepSeek-V4.1-Flash-1214 keeps the original untouched BF16 `token_embd.weight`
(`(129280, 5120)`, `1,323,827,200 B = 1.3238 GB`) pinned in host RAM rather than
occupying GPU VRAM (equivalent to `llama.cpp`'s `-ot token_embd.weight=CPU`).
- On CUDA: exposes a zero-copy UVA host alias when supported (`host_alias_any`),
  or gathers rows on CPU and transfers only the active token rows (`0` bytes GPU VRAM).
- On CPU (offline tests / CPU-only hosts): gathers directly from contiguous CPU BF16
  storage without ever touching CUDA.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

TOKEN_EMBD_NAME = "token_embd.weight"


def is_cpu_pinned_token_embd(
    gguf_name: str,
    ggml_type_name: str | None = None,
    *,
    require_bf16: bool = True,
) -> bool:
    """Return True if *gguf_name* is the CPU-pinned BF16 token embedding."""
    if gguf_name != TOKEN_EMBD_NAME:
        return False
    if require_bf16 and ggml_type_name is not None and ggml_type_name != "BF16":
        raise ValueError(
            f"DeepSeek-V4.1 requires untouched BF16 {TOKEN_EMBD_NAME} on CPU, got {ggml_type_name!r}"
        )
    return True


class CPUPinnedBF16Embedding(nn.Module):
    """Untied input token embedding kept strictly in CPU RAM (0 bytes GPU VRAM)."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        pin_memory: bool = True,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self._pin_requested = bool(pin_memory)
        self._use_pin = bool(pin_memory and torch.cuda.is_available())
        backing = torch.empty(
            (self.num_embeddings, self.embedding_dim),
            dtype=torch.bfloat16,
            device="cpu",
            pin_memory=self._use_pin,
        )
        self.register_buffer("host_weight", backing, persistent=True)
        self._uva_alias: torch.Tensor | None = None

    @property
    def placement(self) -> str:
        return "cpu_pinned"

    @property
    def gpu_vram_bytes(self) -> int:
        return 0

    @property
    def host_bytes(self) -> int:
        return int(self.host_weight.numel() * self.host_weight.element_size())

    @property
    def has_uva(self) -> bool:
        return self._uva_alias is not None

    def load_bf16_weight(self, weight: torch.Tensor, *, strict_bf16: bool = True) -> None:
        """Load BF16 embedding weights into CPU storage (refuses non-BF16 when strict)."""
        if strict_bf16 and weight.dtype != torch.bfloat16:
            raise ValueError(
                f"CPUPinnedBF16Embedding requires untouched torch.bfloat16 weight, got {weight.dtype}"
            )
        w_cpu = weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        if tuple(w_cpu.shape) != (self.num_embeddings, self.embedding_dim):
            raise ValueError(
                f"token_embd.weight shape {tuple(w_cpu.shape)} != {(self.num_embeddings, self.embedding_dim)}"
            )
        self.host_weight.copy_(w_cpu)

    def maybe_register_uva(self) -> bool:
        """Optionally expose pinned CPU BF16 rows via CUDA UVA (0 bytes VRAM)."""
        if self._uva_alias is not None:
            return True
        if not torch.cuda.is_available():
            return False
        try:
            from ..inkling.expert_offload import host_alias_any

            alias, backing = host_alias_any(
                self.host_weight, already_pinned=self.host_weight.is_pinned()
            )
            self.host_weight = backing
            self._uva_alias = alias
            return True
        except Exception:
            return False

    def forward(self, input_ids: torch.Tensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        target_dtype = out_dtype or torch.bfloat16
        if self._uva_alias is not None and input_ids.is_cuda:
            out = F.embedding(input_ids, self._uva_alias)
            return out if out.dtype == target_dtype else out.to(target_dtype)
        ids_cpu = input_ids.to(device="cpu", dtype=torch.long)
        out_cpu = F.embedding(ids_cpu, self.host_weight)
        if input_ids.is_cuda:
            if out_cpu.device.type == "cpu" and self._use_pin:
                out_dev = out_cpu.pin_memory().to(input_ids.device, non_blocking=True)
            else:
                out_dev = out_cpu.to(input_ids.device)
            return out_dev if out_dev.dtype == target_dtype else out_dev.to(target_dtype)
        return out_cpu if out_cpu.dtype == target_dtype else out_cpu.to(target_dtype)


def install_deepseek41_cpu_embedding(
    model: nn.Module,
    *,
    num_embeddings: int | None = None,
    embedding_dim: int | None = None,
) -> CPUPinnedBF16Embedding | None:
    """Replace `model.model.embed_tokens` with a zero-VRAM CPU-pinned BF16 embedding."""
    inner = getattr(model, "model", None)
    if inner is None:
        return None
    existing = getattr(inner, "embed_tokens", None)
    if isinstance(existing, CPUPinnedBF16Embedding):
        return existing
    if num_embeddings is None or embedding_dim is None:
        cfg = getattr(model, "config", None)
        if cfg is not None and hasattr(cfg, "get_text_config"):
            cfg = cfg.get_text_config()
        if num_embeddings is None and cfg is not None:
            num_embeddings = int(getattr(cfg, "vocab_size"))
        if embedding_dim is None and cfg is not None:
            embedding_dim = int(getattr(cfg, "hidden_size"))
    if num_embeddings is None or embedding_dim is None:
        raise ValueError("Cannot infer (vocab_size, hidden_size) for CPUPinnedBF16Embedding")
    cpu_emb = CPUPinnedBF16Embedding(num_embeddings, embedding_dim)
    if existing is not None and hasattr(existing, "weight") and isinstance(existing.weight, torch.Tensor):
        if tuple(existing.weight.shape) == (num_embeddings, embedding_dim) and existing.weight.dtype == torch.bfloat16:
            cpu_emb.load_bf16_weight(existing.weight)
    inner.embed_tokens = cpu_emb
    return cpu_emb
