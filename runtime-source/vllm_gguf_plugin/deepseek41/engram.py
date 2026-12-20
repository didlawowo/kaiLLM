# SPDX-License-Identifier: Apache-2.0
"""Host-RAM concatenated Engram table & n-gram hashing for DeepSeek-V4.1 (`deepseek41`).

Matches `deepseek-ai/DeepSeek-V4.1-Flash` (`inference/engram.py`),
`llama-cpp-ds41/src/models/deepseek41.cpp`, and vLLM `0.34.0`'s
`vllm.models.deepseek_v41.common.engram`:
  - Single concatenated `per_layer_token_embd.weight` (`IQ4_NL`, `Q8_0`, `BF16`, etc.)
    holding all Engram layers back-to-back in ascending layer order (layers 1 & 14 in
    1017/1214: `[256, 384006168 + 384016682]` = `[256, 768022850]`, ~110.6 GB in IQ4_NL),
    memory-mapped in host RAM with 0 bytes GPU VRAM (shared OS page cache across all
    TP worker processes!).
  - `Deepseek41GGUFHostEngramEmbedding` drop-in replacement for vLLM's
    `ParallelEngramEmbedding`, implementing exact TP head-sharded `lookup(indices, out)`
    with per-layer row offset into the concatenated sidecar GGUF.
  - Per-layer rolling XOR hash over compressed token IDs (`engram.token_map`) with
    per-layer odd int64 multipliers (`ple.layer_multipliers`), prime bucket moduli
    (`ple.head_vocab_sizes`), and absolute row offsets (`ple.head_offsets`).
  - Exact `engram_gate` math (`deepseek41.cpp:540-575`):
    `sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))` where
    `dot = sum(rmsnorm(x) * rmsnorm(key) * engram_gate) / sqrt(n_embd)`.
"""

from __future__ import annotations

import math
import os
import warnings
import weakref
from dataclasses import dataclass
from typing import Sequence

import gguf
import numpy as np
import torch
from torch import nn

from ..qwen4.engram import _eager_break, _is_pin_memory_available, dequantize_engram_rows

ENGRAM_TABLE_NAME = "per_layer_token_embd.weight"
DSV41_ENGRAM_DEAD = -1
_PLAIN_DTYPES = frozenset(("F32", "F16", "BF16", "F8_E4M3"))
_HOST_TABLE_CACHE: weakref.WeakValueDictionary[tuple[str, int, int, str, int, int], "Deepseek41HostEngramTable"] = (
    weakref.WeakValueDictionary()
)


def _resolve_tp_rank_size(
    tp_rank: int | None = None, tp_size: int | None = None
) -> tuple[int, int]:
    if tp_rank is not None and tp_size is not None:
        return int(tp_rank), int(tp_size)
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        r = get_tensor_model_parallel_rank() if tp_rank is None else int(tp_rank)
        s = get_tensor_model_parallel_world_size() if tp_size is None else int(tp_size)
        return int(r), max(1, int(s))
    except Exception:
        return int(tp_rank or 0), max(1, int(tp_size or 1))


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
        raw_mult = getattr(config, "engram_layer_multipliers", None)
        raw_offs = getattr(config, "engram_head_offsets", None)
        raw_sizes = getattr(config, "engram_head_vocab_sizes", None)
        if raw_mult is None or raw_offs is None or raw_sizes is None:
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
            multipliers=tuple(int(x) for x in raw_mult),
            head_offsets=tuple(int(x) for x in raw_offs),
            head_vocab_sizes=tuple(int(x) for x in raw_sizes),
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

    def layer_head_sizes(self, layer_id: int) -> tuple[int, ...]:
        """Return the prime bucket sizes (`n_cols` entries) for `layer_id`."""
        e = self.module_index(layer_id)
        c0 = e * self.n_cols
        c1 = c0 + self.n_cols
        return tuple(int(x) for x in self.head_vocab_sizes[c0:c1])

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
        key = (
            os.path.abspath(str(info["path"])),
            int(info["offset"]),
            int(info["nbytes"]),
            str(info["ggml_type"]),
            int(info["rows"]),
            int(info["dim"]),
        )
        cached = _HOST_TABLE_CACHE.get(key)
        if cached is not None:
            return cached
        table = cls(**info)
        _HOST_TABLE_CACHE[key] = table
        return table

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
            if _is_pin_memory_available():
                picked_dev = picked_cpu.pin_memory().to(target_device, non_blocking=True)
            else:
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


class Deepseek41GGUFHostEngramEmbedding(nn.Module):
    """Drop-in replacement for vLLM's `ParallelEngramEmbedding` backed by host-mmap GGUF.

    - Consumes 0 bytes GPU VRAM and 0 bytes duplicated per-rank pinned FP8 host RAM
      (shares the read-only OS page cache of the `IQ4_NL` sidecar GGUF across all ranks).
    - Implements the exact `ParallelEngramEmbedding` contract used by vLLM `0.34.0`'s
      `Engram` module (`num_embeddings`, `dim`, `n_hash_cols`, `part_n_hash_cols`,
      `head_start`, `vocab_start_idx`, `vocab_end_idx`, `tp_size`, `dp_size=1`,
      `cpu_offload`, `lookup(indices, out, background=...)`, `forward(indices)`,
      `collapse_huge_pages()`).
    - Adds `layer_row_offset` to vLLM's layer-local hash IDs so layer 1 indexes
      `[0, N_1)` and layer 14 indexes `[N_1, N_1 + N_14)` in the concatenated table.
    """

    def __init__(
        self,
        table: Deepseek41HostEngramTable,
        *,
        num_embeddings: int,
        dim: int,
        head_sizes: Sequence[int],
        layer_row_offset: int,
        layer_id: int | None = None,
        tp_rank: int | None = None,
        tp_size: int | None = None,
        cpu_offload: bool | None = None,
    ) -> None:
        super().__init__()
        if int(dim) != table.dim:
            raise ValueError(
                f"Engram head_dim mismatch: layer expects {dim}, host GGUF table has {table.dim}"
            )
        sizes = tuple(int(s) for s in head_sizes)
        if not sizes or any(s <= 0 for s in sizes):
            raise ValueError(f"Invalid Engram head_sizes: {sizes!r}")
        total_layer_rows = sum(sizes)
        if total_layer_rows > int(num_embeddings):
            raise ValueError(
                f"Engram head_sizes sum {total_layer_rows} exceeds num_embeddings {num_embeddings}"
            )
        offset = int(layer_row_offset)
        if offset < 0 or offset + total_layer_rows > table.rows:
            raise ValueError(
                f"Engram layer slice [{offset}, {offset + total_layer_rows}) exceeds "
                f"host table rows {table.rows}"
            )

        r, s = _resolve_tp_rank_size(tp_rank, tp_size)
        if not 0 <= r < s:
            raise ValueError(f"Invalid Engram TP rank {r} for tp_size {s}")

        self.table = table
        self.layer_id = layer_id
        self.layer_row_offset = offset
        self.num_embeddings = int(num_embeddings)
        self.dim = int(dim)
        self.head_sizes = sizes
        self.n_hash_cols = len(sizes)
        self.tp_rank = r
        self.tp_size = s
        self.dp_size = 1
        self.dp_shared_memory = False
        self.use_thp = False
        self.peer_rows = 0
        self.cpu_offload = bool(torch.cuda.is_available()) if cpu_offload is None else bool(cpu_offload)
        self.part_n_hash_cols = (self.n_hash_cols + s - 1) // s
        if (s - 1) * self.part_n_hash_cols >= self.n_hash_cols:
            raise ValueError(
                f"Engram sharding leaves ranks without hash heads: "
                f"{self.n_hash_cols} heads over tp_size={s}"
            )
        self.head_start = r * self.part_n_hash_cols
        self.head_end = min(self.head_start + self.part_n_hash_cols, self.n_hash_cols)
        self.vocab_start_idx = sum(sizes[: self.head_start])
        self.vocab_end_idx = sum(sizes[: self.head_end])
        self.part_num_embeddings = self.vocab_end_idx - self.vocab_start_idx

    @property
    def placement(self) -> str:
        return "host_engram"

    @property
    def gpu_vram_bytes(self) -> int:
        return 0

    def collapse_huge_pages(self) -> None:
        """Read-only GGUF mmap uses OS page cache directly; no anonymous THP collapse needed."""
        return

    @_eager_break
    def lookup(
        self,
        indices: torch.Tensor,
        out: torch.Tensor,
        background: bool = False,
    ) -> None:
        """Look up this TP rank's hash heads into `out [num_tokens, part_n_hash_cols, dim]`."""
        del background
        num_tokens = int(indices.shape[0])
        if num_tokens == 0:
            return
        local_cols = self.head_end - self.head_start
        local_ids = indices[:, self.head_start : self.head_end].to(torch.int64) + self.layer_row_offset
        rows = self.table.gather(local_ids, device=out.device, dtype=out.dtype)
        out[:num_tokens, :local_cols].copy_(rows, non_blocking=out.is_cuda)
        if local_cols < self.part_n_hash_cols:
            out[:num_tokens, local_cols:].zero_()

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """`indices: [num_tokens, n_hash_cols]` -> `[num_tokens, n_hash_cols, dim]` BF16."""
        out = torch.empty(
            (indices.shape[0], self.part_n_hash_cols, self.dim),
            dtype=torch.bfloat16,
            device=indices.device,
        )
        self.lookup(indices, out)
        if self.tp_size > 1:
            from vllm.distributed import tensor_model_parallel_all_gather

            out = tensor_model_parallel_all_gather(out, dim=1)
        return out[:, : self.n_hash_cols]


def _resolve_layer_engram_layout(
    cfg,
    engram_layers: tuple[int, ...],
    layer_id: int,
    layer_hash_index: int,
) -> tuple[int, int, tuple[int, ...]]:
    """Return `(layer_row_offset, layer_num_embeddings, head_sizes)` for `layer_id`."""
    layout = getattr(cfg, "deepseek41_engram_layout", None)
    if layout is None:
        layout = Deepseek41EngramHashLayout.from_config(cfg)
    if layout is not None:
        start, end = layout.layer_slice_bounds(layer_id)
        head_sizes = layout.layer_head_sizes(layer_id)
        return start, end - start, head_sizes

    num_embs = tuple(int(x) for x in (getattr(cfg, "engram_num_embeddings", None) or ()))
    raw_sizes = getattr(cfg, "engram_head_vocab_sizes", None)
    ngram_size = int(getattr(cfg, "engram_max_ngram_size", 4))
    n_heads = int(getattr(cfg, "engram_n_heads", 8))
    n_cols = (ngram_size - 1) * n_heads
    if raw_sizes and len(raw_sizes) >= (layer_hash_index + 1) * n_cols:
        c0 = layer_hash_index * n_cols
        head_sizes = tuple(int(x) for x in raw_sizes[c0 : c0 + n_cols])
        raw_offs = getattr(cfg, "engram_head_offsets", None)
        if raw_offs and len(raw_offs) >= (layer_hash_index + 1) * n_cols:
            offset = min(int(x) for x in raw_offs[c0 : c0 + n_cols])
        else:
            offset = sum(int(x) for x in raw_sizes[:c0])
        return offset, sum(head_sizes), head_sizes

    # Fallback: regenerate primes deterministically from engram_vocab_size (matches vLLM EngramLayout).
    vocab_base = int(getattr(cfg, "engram_vocab_size", 0) or 0)
    if vocab_base <= 0 or layer_hash_index >= len(num_embs):
        raise ValueError(
            f"Cannot resolve DeepSeek-V4.1 Engram slice for layer {layer_id} (missing layout metadata)"
        )
    from ..deepseek41_metadata import _is_prime

    seen: set[int] = set()
    per_layer_sizes: list[tuple[int, ...]] = []
    for _ in engram_layers:
        layer_primes: list[int] = []
        for _ in range(ngram_size - 1):
            cur = vocab_base - 1
            for _ in range(n_heads):
                cur += 1
                while not _is_prime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                layer_primes.append(cur)
        per_layer_sizes.append(tuple(layer_primes))
    offset = sum(num_embs[:layer_hash_index])
    return offset, num_embs[layer_hash_index], per_layer_sizes[layer_hash_index]


def install_deepseek41_host_engram(
    model: nn.Module,
    config=None,
    *,
    tp_rank: int | None = None,
    tp_size: int | None = None,
    strict: bool = True,
) -> dict[int, Deepseek41GGUFHostEngramEmbedding]:
    """Attach or verify the host-RAM `IQ4_NL` Engram table on every owned Engram layer (e.g. 1, 14)."""
    lm = getattr(model, "language_model", model)
    cfg = config if config is not None else (getattr(lm, "config", None) or getattr(model, "config", None))
    if cfg is not None and hasattr(cfg, "get_text_config"):
        cfg = cfg.get_text_config()
    table = Deepseek41HostEngramTable.from_config(cfg) if cfg is not None else None
    if table is None:
        return {}
    engram_layers = tuple(int(x) for x in (getattr(cfg, "engram_layer_ids", None) or ()))
    if not engram_layers:
        return {}
    inner = getattr(lm, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if layers is None:
        if strict:
            raise RuntimeError(
                f"Cannot attach host Engram table: {type(model).__name__} has no `.model.layers`"
            )
        return {}

    attached: dict[int, Deepseek41GGUFHostEngramEmbedding] = {}
    for layer_hash_index, lid in enumerate(engram_layers):
        if lid >= len(layers):
            if strict:
                raise RuntimeError(f"Engram layer_id {lid} >= model layers ({len(layers)})")
            continue
        layer = layers[lid]
        if type(layer).__name__ == "PPMissingLayer":
            continue
        engram_mod = getattr(layer, "engram", None)
        if engram_mod is None:
            if strict:
                raise RuntimeError(f"DeepSeek-V4.1 layer {lid} is missing `.engram` module")
            continue

        expected_offset, expected_num_emb, head_sizes = _resolve_layer_engram_layout(
            cfg, engram_layers, lid, layer_hash_index
        )
        existing = getattr(engram_mod, "embed_tokens", None)
        if isinstance(existing, Deepseek41GGUFHostEngramEmbedding):
            if os.path.abspath(existing.table.path) != os.path.abspath(table.path):
                raise AssertionError(
                    f"Layer {lid} Engram attached wrong table path: {existing.table.path} != {table.path}"
                )
            if existing.layer_row_offset != expected_offset:
                raise AssertionError(
                    f"Layer {lid} Engram row offset mismatch: {existing.layer_row_offset} != {expected_offset}"
                )
            if existing.gpu_vram_bytes != 0:
                raise AssertionError(
                    f"Layer {lid} Engram must consume 0 B GPU VRAM, got {existing.gpu_vram_bytes}"
                )
            attached[lid] = existing
            continue

        host_emb = Deepseek41GGUFHostEngramEmbedding(
            table,
            num_embeddings=expected_num_emb,
            dim=int(getattr(cfg, "engram_head_dim", table.dim)),
            head_sizes=head_sizes,
            layer_row_offset=expected_offset,
            layer_id=lid,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        engram_mod.embed_tokens = host_emb
        staged = getattr(engram_mod, "staged_rows", None)
        if isinstance(staged, torch.Tensor):
            want_shape = (staged.shape[0], host_emb.part_n_hash_cols, host_emb.dim)
            if tuple(staged.shape) != want_shape:
                engram_mod.staged_rows = torch.empty(
                    want_shape, dtype=staged.dtype, device=staged.device
                )
        attached[lid] = host_emb
    return attached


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
