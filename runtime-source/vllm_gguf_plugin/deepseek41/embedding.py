# SPDX-License-Identifier: Apache-2.0
"""CPU-pinned original BF16 `token_embd.weight` for DeepSeek-V4.1 (`deepseek41`).

DeepSeek-V4.1-Flash-1214 keeps the original untouched BF16 `token_embd.weight`
(`(129280, 5120)`, `1,323,827,200 B = 1.3238 GB`) pinned in host RAM rather than
occupying GPU VRAM (equivalent to `llama.cpp`'s `-ot token_embd.weight=CPU`).
- Exposes a CPU-pinned `nn.Parameter` named `weight` with a custom `weight_loader`
  so vLLM's `DeepseekV4Model.load_weights` loads `embed_tokens.weight` directly
  into CPU BF16 memory without ever touching GPU VRAM.
- Immediately registers a zero-copy CUDA UVA alias (`maybe_register_uva()`) after
  loading `token_embd.weight` (before CUDA graph capture starts!), so `forward()`
  runs `F.embedding(input_ids, self._uva_alias)` inside FULL / PIECEWISE CUDA
  graphs with 0 host syncs and 0 bytes VRAM.
- If UVA is unavailable on a CUDA host, falls back cleanly through an
  `@eager_break_during_capture` CPU gather path and marks `requires_eager_break=True`
  so runtime patches downgrade `FULL*` cudagraph modes cleanly instead of blocking
  inside graph capture.
- On CPU (offline tests / CPU-only hosts): gathers directly from contiguous CPU BF16
  storage without ever touching CUDA.
"""

from __future__ import annotations

import logging
import torch
import torch.nn.functional as F
from torch import nn

from ..qwen4.engram import _eager_break

logger = logging.getLogger(__name__)

TOKEN_EMBD_NAME = "token_embd.weight"


def _unwrap_language_model(model: nn.Module) -> nn.Module:
    """Return the text backbone (`DeepseekV41LLMForCausalLM`) whether wrapped by VL or not."""
    return getattr(model, "language_model", model)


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


def _try_uva_view_from_pinned_cpu(
    tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return `(uva_alias, cpu_backing)` with strict zero-copy pointer parity.

    Tries vLLM's `get_accelerator_view_from_cpu_tensor` first, then kaiLLM's
    `host_alias_any`. Rejects any detached copy whose backing buffer is not CPU BF16
    or whose UVA alias does not point to the exact backing address.
    """
    if not torch.cuda.is_available():
        return None
    if tensor.is_pinned():
        try:
            from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

            alias = get_accelerator_view_from_cpu_tensor(tensor)
            return alias, tensor
        except Exception:
            pass
    try:
        from ..inkling.expert_offload import host_alias_any

        alias, backing = host_alias_any(tensor, already_pinned=tensor.is_pinned())
        return alias, backing
    except Exception:
        return None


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
        self.weight = nn.Parameter(backing, requires_grad=False)
        self.weight.weight_loader = self._weight_loader  # type: ignore[attr-defined]
        self._uva_alias: torch.Tensor | None = None
        self._uva_alias_ptr: int | None = None
        self._uva_registration_attempted: bool = False
        self._uva_hook = _try_uva_view_from_pinned_cpu

    @property
    def host_weight(self) -> torch.Tensor:
        """Backwards-compatible alias for the CPU BF16 backing tensor."""
        return self.weight.data

    @property
    def placement(self) -> str:
        return "cpu_pinned"

    @property
    def gpu_vram_bytes(self) -> int:
        if self.weight.device.type != "cpu":
            return int(self.weight.numel() * self.weight.element_size())
        return 0

    @property
    def host_bytes(self) -> int:
        return int(self.weight.numel() * self.weight.element_size())

    @property
    def has_uva(self) -> bool:
        return self._uva_alias is not None

    @property
    def requires_eager_break(self) -> bool:
        """True when running on CUDA without UVA (CPU gather needs eager break outside capture)."""
        return bool(torch.cuda.is_available() and not self.has_uva)

    def _apply(self, fn, recurse: bool = True):
        """Keep `self.weight` strictly on CPU BF16 even if the parent model calls `.to(cuda)`."""
        del fn, recurse
        return self

    def _weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        if param is not self.weight:
            raise RuntimeError("CPUPinnedBF16Embedding._weight_loader called with foreign parameter")
        self.load_bf16_weight(loaded_weight, strict_bf16=True)

    def assert_cpu_bf16_placement(self) -> None:
        """Fail-closed check that `token_embd.weight` lives strictly in CPU BF16 (0 B VRAM)."""
        if self.weight.device.type != "cpu":
            raise AssertionError(
                f"CPUPinnedBF16Embedding weight must remain on CPU, found {self.weight.device}"
            )
        if self.weight.dtype != torch.bfloat16:
            raise AssertionError(
                f"CPUPinnedBF16Embedding weight must remain torch.bfloat16, found {self.weight.dtype}"
            )
        if tuple(self.weight.shape) != (self.num_embeddings, self.embedding_dim):
            raise AssertionError(
                f"CPUPinnedBF16Embedding shape {tuple(self.weight.shape)} != "
                f"{(self.num_embeddings, self.embedding_dim)}"
            )
        if self.gpu_vram_bytes != 0:
            raise AssertionError(
                f"CPUPinnedBF16Embedding must consume 0 B GPU VRAM, got {self.gpu_vram_bytes}"
            )

    def load_bf16_weight(self, weight: torch.Tensor, *, strict_bf16: bool = True) -> None:
        """Load BF16 embedding weights into CPU storage and immediately wire UVA before capture."""
        if strict_bf16 and weight.dtype != torch.bfloat16:
            raise ValueError(
                f"CPUPinnedBF16Embedding requires untouched torch.bfloat16 weight, got {weight.dtype}"
            )
        w_cpu = weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        if tuple(w_cpu.shape) != (self.num_embeddings, self.embedding_dim):
            raise ValueError(
                f"token_embd.weight shape {tuple(w_cpu.shape)} != {(self.num_embeddings, self.embedding_dim)}"
            )
        self.weight.data.copy_(w_cpu)
        self.assert_cpu_bf16_placement()
        # Wire zero-copy UVA right after load (before any CUDA graph capture starts!).
        self.maybe_register_uva()

    def maybe_register_uva(self) -> bool:
        """Expose pinned CPU BF16 rows via strict zero-copy CUDA UVA (0 bytes VRAM).

        Enforces `alias.data_ptr() == self.weight.data.data_ptr()` so `load_bf16_weight()`
        can never write into a detached buffer while `_uva_alias` reads stale memory.
        """
        self._uva_registration_attempted = True
        cur_ptr = int(self.weight.data.data_ptr())
        if (
            self._uva_alias is not None
            and self._uva_alias_ptr == cur_ptr
            and int(self._uva_alias.data_ptr()) == cur_ptr
        ):
            return True
        try:
            res = self._uva_hook(self.weight.data)
        except Exception as exc:
            logger.warning(
                "DeepSeek-V4.1 CPU-pinned BF16 token_embd UVA registration failed (%s); "
                "falling back to eager-break CPU gather.",
                exc,
            )
            self._uva_alias = None
            self._uva_alias_ptr = None
            return False
        if res is None:
            self._uva_alias = None
            self._uva_alias_ptr = None
            return False
        if isinstance(res, tuple) and len(res) == 2:
            alias, backing = res
        else:
            alias, backing = res, self.weight.data

        if (
            not isinstance(alias, torch.Tensor)
            or not isinstance(backing, torch.Tensor)
            or backing.device.type != "cpu"
            or backing.dtype != torch.bfloat16
            or tuple(backing.shape) != (self.num_embeddings, self.embedding_dim)
            or tuple(alias.shape) != (self.num_embeddings, self.embedding_dim)
            or alias.dtype != torch.bfloat16
            or int(alias.data_ptr()) != int(backing.data_ptr())
        ):
            logger.warning(
                "DeepSeek-V4.1 CPU-pinned BF16 token_embd rejected non-zero-copy UVA alias "
                "(alias_ptr=%s, backing_ptr=%s); falling back to eager-break CPU gather.",
                getattr(alias, "data_ptr", lambda: None)(),
                getattr(backing, "data_ptr", lambda: None)(),
            )
            self._uva_alias = None
            self._uva_alias_ptr = None
            return False

        if int(backing.data_ptr()) != cur_ptr:
            # Re-bind `self.weight.data` to the pinned CPU backing so subsequent in-place
            # `load_bf16_weight()` updates are immediately visible through `self._uva_alias`.
            self.weight.data = backing
            cur_ptr = int(self.weight.data.data_ptr())

        self._uva_alias = alias
        self._uva_alias_ptr = cur_ptr
        self.assert_cpu_bf16_placement()
        return True

    @_eager_break
    def _cpu_gather_fallback(
        self, input_ids: torch.Tensor, target_dtype: torch.dtype
    ) -> torch.Tensor:
        """Non-capturing eager-break fallback when CUDA UVA is unavailable."""
        if input_ids.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "CPUPinnedBF16Embedding cannot run CPU gather inside CUDA graph capture "
                "(UVA unavailable and eager break inactive; downgrade cudagraph_mode to PIECEWISE/NONE)"
            )
        ids_cpu = input_ids.to(device="cpu", dtype=torch.long)
        out_cpu = F.embedding(ids_cpu, self.weight.data)
        if input_ids.is_cuda:
            if out_cpu.device.type == "cpu" and self._use_pin:
                out_dev = out_cpu.pin_memory().to(input_ids.device, non_blocking=True)
            else:
                out_dev = out_cpu.to(input_ids.device)
            return out_dev if out_dev.dtype == target_dtype else out_dev.to(target_dtype)
        return out_cpu if out_cpu.dtype == target_dtype else out_cpu.to(target_dtype)

    def forward(
        self, input_ids: torch.Tensor, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        target_dtype = out_dtype or torch.bfloat16
        if self._uva_alias is not None and (input_ids.is_cuda or self._uva_alias.device == input_ids.device):
            out = F.embedding(input_ids, self._uva_alias)
            return out if out.dtype == target_dtype else out.to(target_dtype)
        return self._cpu_gather_fallback(input_ids, target_dtype)


def install_deepseek41_cpu_embedding(
    model: nn.Module,
    *,
    num_embeddings: int | None = None,
    embedding_dim: int | None = None,
    strict: bool = True,
) -> CPUPinnedBF16Embedding | None:
    """Replace `embed_tokens` on unwrapped/VL-wrapped DeepSeek-V4.1 with CPU-pinned BF16 storage.

    Returns `None` ONLY on non-first pipeline-parallel ranks where `embed_tokens` is a
    `PPMissingLayer`. Fails closed with `RuntimeError` when `strict=True` and the text
    backbone or `embed_tokens` cannot be located.
    """
    lm = _unwrap_language_model(model)
    inner = getattr(lm, "model", None)
    if inner is None:
        if strict:
            raise RuntimeError(
                f"Cannot install CPU-pinned BF16 token_embd.weight: {type(model).__name__} "
                f"(unwrapped {type(lm).__name__}) has no `.model` backbone"
            )
        return None
    existing = getattr(inner, "embed_tokens", None)
    if existing is not None and type(existing).__name__ == "PPMissingLayer":
        return None
    if existing is None and strict:
        raise RuntimeError(
            f"Cannot install CPU-pinned BF16 token_embd.weight: "
            f"{type(inner).__name__} has no `.embed_tokens` module"
        )
    if isinstance(existing, CPUPinnedBF16Embedding):
        existing.assert_cpu_bf16_placement()
        return existing

    if num_embeddings is None or embedding_dim is None:
        cfg = getattr(lm, "config", None) or getattr(model, "config", None)
        if cfg is not None and hasattr(cfg, "get_text_config"):
            cfg = cfg.get_text_config()
        if num_embeddings is None and cfg is not None:
            num_embeddings = int(getattr(cfg, "vocab_size"))
        if embedding_dim is None and cfg is not None:
            embedding_dim = int(getattr(cfg, "hidden_size"))
    if num_embeddings is None or embedding_dim is None:
        raise ValueError("Cannot infer (vocab_size, hidden_size) for CPUPinnedBF16Embedding")

    cpu_emb = CPUPinnedBF16Embedding(num_embeddings, embedding_dim)
    if (
        existing is not None
        and hasattr(existing, "weight")
        and isinstance(existing.weight, torch.Tensor)
        and not existing.weight.is_meta
    ):
        if (
            tuple(existing.weight.shape) == (num_embeddings, embedding_dim)
            and existing.weight.dtype == torch.bfloat16
        ):
            cpu_emb.load_bf16_weight(existing.weight)
    inner.embed_tokens = cpu_emb
    cpu_emb.assert_cpu_bf16_placement()
    return cpu_emb
