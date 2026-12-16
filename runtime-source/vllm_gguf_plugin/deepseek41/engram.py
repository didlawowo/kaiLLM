# SPDX-License-Identifier: Apache-2.0
"""Host-RAM concatenated Engram table & n-gram hashing for DeepSeek-V4.1 (`deepseek41`).

Matches `deepseek-ai/DeepSeek-V4.1-Flash` (`inference/engram.py`) and
`llama-cpp-ds41/src/models/deepseek41.cpp`:
  - Single concatenated `per_layer_token_embd.weight` (`IQ4_NL`, `Q8_0`, `BF16`, etc.)
    holding all Engram layers back-to-back in ascending layer order (layers 1 & 14 in
    1017/1214: `[256, 384006168 + 384016682]` = `[256, 768022850]`, ~110.6 GB in IQ4_NL),
    memory-mapped in host RAM with 0 bytes GPU VRAM.
  - Per-layer rolling XOR hash over compressed token IDs (`engram.token_map`) with
    per-layer odd int64 multipliers (`ple.layer_multipliers`), prime bucket moduli
    (`ple.head_vocab_sizes`), and absolute row offsets (`ple.head_offsets`).
  - Exact `engram_gate` math (`deepseek41.cpp:540-575`):
    `sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))` where
    `dot = sum(rmsnorm(x) * rmsnorm(key) * engram_gate) / sqrt(n_embd)`.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Sequence

import gguf
import numpy as np
import torch

from ..qwen4.engram import dequantize_engram_rows

ENGRAM_TABLE_NAME = "per_layer_token_embd.weight"
DSV41_ENGRAM_DEAD = -1
_PLAIN_DTYPES = frozenset(("F32", "F16", "BF16", "F8_E4M3"))


@dataclass(frozen=True)
class Deepseek41EngramHashLayout:
    """Concatenated multi-layer Engram hash layout & slicing metadata."""

    layer_ids: tuple[int, ...]
    ngram_size: int
    heads_per_ngram: int
    head_dim: int
    multipliers: tuple[int, ...]       # flat [n_layers * ngram_size]
    head_offsets: tuple[int, ...]      # flat [n_layers * n_cols], absolute rows into concatenated table
    head_vocab_sizes: tuple[int, ...]  # flat [n_layers * n_cols] (primes)
    pad_token_id: int
    token_map: tuple[int, ...]         # raw token id -> compressed id

    @property
    def n_modules(self) -> int:
        return len(self.layer_ids)

    @property
    def n_cols(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def total_rows(self) -> int:
        if not self.head_offsets:
            return 0
        return max(o + s for o, s in zip(self.head_offsets, self.head_vocab_sizes))

    @classmethod
    def from_config(cls, config, token_map: Sequence[int] | None = None) -> "Deepseek41EngramHashLayout | None":
        layer_ids = tuple(int(x) for x in (getattr(config, "engram_layer_ids", None) or ()))
        if not layer_ids:
            return None
        tmap = (
            token_map
            if token_map is not None
            else getattr(config, "deepseek41_engram_token_map", None)
            or getattr(config, "engram_token_map", None)
            or ()
        )
        return cls(
            layer_ids=layer_ids,
            ngram_size=int(getattr(config, "engram_max_ngram_size", 4)),
            heads_per_ngram=int(getattr(config, "engram_n_heads", 8)),
            head_dim=int(getattr(config, "engram_head_dim", 256)),
            multipliers=tuple(int(x) for x in getattr(config, "engram_layer_multipliers")),
            head_offsets=tuple(int(x) for x in getattr(config, "engram_head_offsets")),
            head_vocab_sizes=tuple(int(x) for x in getattr(config, "engram_head_vocab_sizes")),
            pad_token_id=int(getattr(config, "engram_pad_token_id", 2)),
            token_map=tuple(int(x) for x in tmap),
        )

    def module_index(self, layer_id: int) -> int:
        try:
            return self.layer_ids.index(int(layer_id))
        except ValueError as exc:
            raise ValueError(f"Layer {layer_id} is not an Engram layer (active: {self.layer_ids})") from exc

    def layer_slice_bounds(self, layer_id: int) -> tuple[int, int]:
        """Return `(start_row, end_row)` in the concatenated `per_layer_token_embd.weight` for `layer_id`."""
        e = self.module_index(layer_id)
        c0 = e * self.n_cols
        c1 = c0 + self.n_cols
        offs = self.head_offsets[c0:c1]
        sizes = self.head_vocab_sizes[c0:c1]
        return min(offs), max(o + s for o, s in zip(offs, sizes))

    def layer_num_rows(self, layer_id: int) -> int:
        start, end = self.layer_slice_bounds(layer_id)
        return end - start

    def hash_sequence(
        self,
        layer_id: int,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        token_mask: Sequence[bool] | torch.Tensor | None = None,
        start_pos: int = 0,
        prev_tokens: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Compute exact absolute row IDs `[L, n_cols]` (int64) into concatenated `per_layer_token_embd.weight`.

        Exact parity with `upstream/inference/engram.py:NgramHashState.forward` and
        `llama-cpp-ds41/src/models/deepseek41.cpp:engram_hash`.
        """
        e = self.module_index(layer_id)
        n_gram = self.ngram_size
        n_head = self.heads_per_ngram
        n_cols = self.n_cols
        mult = self.multipliers[e * n_gram : (e + 1) * n_gram]
        primes = self.head_vocab_sizes[e * n_cols : (e + 1) * n_cols]
        offs = self.head_offsets[e * n_cols : (e + 1) * n_cols]
        tmap = self.token_map
        if not tmap:
            raise ValueError("Deepseek41EngramHashLayout requires non-empty token_map to hash tokens")
        pad = tmap[self.pad_token_id]

        ids_list = [int(t) for t in (token_ids.tolist() if isinstance(token_ids, torch.Tensor) else token_ids)]
        mask_list = (
            None
            if token_mask is None
            else [bool(m) for m in (token_mask.tolist() if isinstance(token_mask, torch.Tensor) else token_mask)]
        )
        if mask_list is not None and len(mask_list) != len(ids_list):
            raise ValueError(f"token_mask length {len(mask_list)} != token_ids length {len(ids_list)}")

        def _cid(tok: int) -> int:
            return DSV41_ENGRAM_DEAD if (tok < 0 or tok >= len(tmap)) else tmap[tok]

        hist: list[int] = []
        if prev_tokens is not None:
            hist = [_cid(int(t)) for t in prev_tokens]
        cur_comp = [
            DSV41_ENGRAM_DEAD if (mask_list is not None and not mask_list[i]) else _cid(tok)
            for i, tok in enumerate(ids_list)
        ]
        stream = hist + cur_comp
        hist_len = len(hist)

        out = torch.empty((len(ids_list), n_cols), dtype=torch.int64)
        mask64 = (1 << 64) - 1
        for i in range(len(ids_list)):
            pos = start_pos + i
            stream_idx = hist_len + i
            toks = [0] * n_gram
            blocked = False
            for s in range(n_gram):
                if pos - s < 0 or stream_idx - s < 0:
                    c = DSV41_ENGRAM_DEAD
                else:
                    c = stream[stream_idx - s]
                blocked = blocked or (c == DSV41_ENGRAM_DEAD)
                toks[s] = pad if blocked else c
            # Unsigned 64-bit arithmetic matches llama.cpp `uint64_t` and Python int64 non-overflowing mults.
            rolling = (toks[0] * mult[0]) & mask64
            for o in range(1, n_gram):
                rolling ^= (toks[o] * mult[o]) & mask64
                for h in range(n_head):
                    col = (o - 1) * n_head + h
                    out[i, col] = (rolling % primes[col]) + offs[col]
        return out


class Deepseek41HostEngramTable:
    """Zero-VRAM host-RAM mmap for concatenated `per_layer_token_embd.weight`."""

    def __init__(
        self,
        path: str,
        offset: int,
        nbytes: int,
        ggml_type: str,
        rows: int,
        dim: int,
    ) -> None:
        self.path = str(path)
        self.offset = int(offset)
        self.nbytes = int(nbytes)
        self.type = str(ggml_type)
        self.rows = int(rows)
        self.dim = int(dim)
        if self.rows < 1 or self.nbytes <= 0 or self.nbytes % self.rows != 0:
            raise ValueError(
                f"Invalid DeepSeek-V4.1 Engram packed row layout: rows={rows}, nbytes={nbytes}"
            )
        self.row_bytes = self.nbytes // self.rows
        if self.type not in _PLAIN_DTYPES and self.type not in gguf.GGMLQuantizationType.__members__:
            raise ValueError(f"Unsupported DeepSeek-V4.1 Engram table type: {self.type!r}")
        raw = np.memmap(
            self.path,
            dtype=np.uint8,
            mode="r",
            offset=self.offset,
            shape=(self.nbytes,),
        )
        self._mmap = raw
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.packed = torch.from_numpy(raw).view(self.rows, self.row_bytes)

    @property
    def placement(self) -> str:
        return "host_engram"

    @property
    def gpu_vram_bytes(self) -> int:
        return 0

    @classmethod
    def from_config(cls, config) -> "Deepseek41HostEngramTable | None":
        info = getattr(config, "deepseek41_engram_table", None)
        if info is None and hasattr(config, "get_text_config"):
            info = getattr(config.get_text_config(), "deepseek41_engram_table", None)
        if not info:
            return None
        if isinstance(info, cls):
            return info
        return cls(**info)

    def gather(
        self,
        row_ids: torch.Tensor,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Gather and dequantize arbitrary-shaped `row_ids` -> `(*row_ids.shape, dim)` in `dtype`."""
        target_device = row_ids.device if device is None else torch.device(device)
        out_shape = (*row_ids.shape, self.dim)
        if row_ids.numel() == 0:
            return torch.empty(out_shape, dtype=dtype, device=target_device)
        flat_cpu = row_ids.reshape(-1).to(device="cpu", dtype=torch.long)
        if int(flat_cpu.min().item()) < 0 or int(flat_cpu.max().item()) >= self.rows:
            raise IndexError(
                f"DeepSeek-V4.1 Engram row id out of range [0, {self.rows}): "
                f"min={int(flat_cpu.min().item())}, max={int(flat_cpu.max().item())}"
            )
        picked_cpu = self.packed.index_select(0, flat_cpu)
        if target_device.type == "cuda":
            picked_dev = picked_cpu.to(target_device)
            out = dequantize_engram_rows(picked_dev, self.type, self.dim, dtype)
        else:
            out = dequantize_engram_rows(picked_cpu, self.type, self.dim, dtype).to(target_device)
        return out.reshape(out_shape)

    def gather_layer_embeddings(
        self,
        layout: Deepseek41EngramHashLayout,
        layer_id: int,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        token_mask: Sequence[bool] | torch.Tensor | None = None,
        start_pos: int = 0,
        prev_tokens: Sequence[int] | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Hash `token_ids` for `layer_id` and gather `[L, n_cols * head_dim]` from host table."""
        row_ids = layout.hash_sequence(
            layer_id,
            token_ids,
            token_mask=token_mask,
            start_pos=start_pos,
            prev_tokens=prev_tokens,
        )
        rows = self.gather(row_ids, device=device, dtype=dtype)  # [L, n_cols, head_dim]
        return rows.reshape(rows.shape[0], layout.n_cols * self.dim)


def _rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def compute_engram_gate_output(
    x: torch.Tensor,
    rows: torch.Tensor,
    engram_kv_weight: torch.Tensor,
    engram_gate_weight: torch.Tensor,
    *,
    rms_norm_eps: float = 1e-20,
    keep: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact DeepSeek-V4.1 Engram gating (`deepseek41.cpp:540-575`).

    Args:
        x: `[T, hc_mult, n_embd]` residual streams.
        rows: `[T, n_cols * engram_head_dim]` gathered Engram rows.
        engram_kv_weight: `[(hc_mult + 1) * n_embd, n_cols * engram_head_dim]`.
        engram_gate_weight: `[hc_mult, n_embd]` (= folded `q_weight * k_weight` in F32).
        keep: optional `[T, 1, 1]` float mask (0 for image tokens, 1 for text tokens).
    Returns:
        `[T, hc_mult, n_embd]` updated residual streams.
    """
    T, hc, D = x.shape
    kv = rows.float() @ engram_kv_weight.float().t()  # [T, (hc + 1) * D]
    key = kv[:, : hc * D].reshape(T, hc, D)
    value = kv[:, hc * D :].reshape(T, 1, D)
    dot = (_rms_norm(x, rms_norm_eps) * _rms_norm(key, rms_norm_eps) * engram_gate_weight.float().unsqueeze(0)).sum(
        dim=-1, keepdim=True
    ) / math.sqrt(float(D))
    mag = torch.sqrt(dot.abs().clamp_min(1e-6))
    # copysign(mag, dot) with sign(0) == +1 matching llama.cpp `deepseek41.cpp:567`
    sign = torch.where(dot < 0, -1.0, 1.0)
    gate = torch.sigmoid(mag * sign)
    if keep is not None:
        gate = gate * keep.float()
    return (x.float() + value * gate).to(x.dtype)
