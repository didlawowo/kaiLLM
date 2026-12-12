# SPDX-License-Identifier: Apache-2.0
"""Zero-VRAM host-mmap PLE / Engram n-gram embedding table for Qwen4-Exp GGUFs.

Qwen4-35B-A3B stores `per_layer_token_embd.weight` (`[128, 160003584]`, 11.52 GB in
IQ4_NL, 40.96 GB in BF16) as shard-2 of the GGUF. Stock `Qwen4ExpNGramEmbedding`
allocates a full 40.96 GB BF16 buffer in VRAM or pinned host RAM before loading.

This module memory-maps the packed GGUF tensor directly from disk with 0 MiB VRAM:
- UVA-pinned mode (`KAILLM_QWEN4_ENGRAM_PIN=1`, or `auto` when free host RAM covers
  the packed table + 4 GiB headroom): tries zero-copy `cudaHostRegister(MAPPED|READONLY)`
  on the read-only mmap first and falls back to pinned host RAM (`cudaHostAlloc` +
  chunked `readinto` + `POSIX_FADV_DONTNEED`) + CUDA UVA when the driver rejects
  file-backed mmap registration, so lookups execute directly on GPU inside
  unbroken CUDA graphs (`supports_prefetch=False`, ~1.15-4 KiB/token over PCIe).
- Demand-paged CPU mmap mode (`KAILLM_QWEN4_ENGRAM_PIN=0`, or `auto` on tight-RAM
  hosts): gathers only the `16 * T` active rows per step on CPU from OS page cache /
  SSD and transfers + dequantizes on a side CUDA stream with `@eager_break_during_capture`.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import sys
import threading
import time
import warnings
import weakref

import gguf
import numpy as np
import torch
from torch import nn

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)

_PLAIN_DTYPES: dict[str, torch.dtype] = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
}

# Exact IQ4_NL non-linear lookup table from llama.cpp / gguf.
_KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
_IQ4NL_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_iq4nl_lut(device: torch.device) -> torch.Tensor:
    lut = _IQ4NL_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(_KVALUES_IQ4NL, dtype=torch.float32, device=device)
        _IQ4NL_LUT_CACHE[device] = lut
    return lut


def _is_pin_memory_available() -> bool:
    try:
        from vllm.utils.platform_utils import is_pin_memory_available
    except ImportError:
        return torch.cuda.is_available()
    return bool(is_pin_memory_available())


from ..native.platform_compat import IS_WINDOWS, host_memory_bytes, load_cudart_handles


def _clear_cuda_last_error(api=None) -> None:
    """Clear any sticky CUDA runtime error left by a failed cudart call."""
    if api is not None:
        fn = getattr(api, "cudaGetLastError", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
    for handle in load_cudart_handles():
        fn = getattr(handle, "cudaGetLastError", None)
        if fn is not None:
            try:
                fn.restype = ctypes.c_int
                fn()
            except Exception:
                pass


def _host_mem_available_bytes() -> int | None:
    return host_memory_bytes()[0]


def _host_mem_total_bytes() -> int | None:
    return host_memory_bytes()[1]
    return None


def _read_cgroup_int(path: str) -> int | None:
    try:
        raw = open(path, "r", encoding="utf-8").read().strip()
        if not raw or raw == "max":
            return None
        val = int(raw)
        # Ignore kernel sentinel "unlimited" (~2^63) values in cgroup v1.
        if val <= 0 or val >= (1 << 60):
            return None
        return val
    except (OSError, ValueError):
        return None


def effective_host_mem_bytes() -> tuple[int | None, int | None]:
    """Return `(effective_total, effective_avail)` clamped by cgroup v2/v1 limits."""
    total = _host_mem_total_bytes()
    avail = _host_mem_available_bytes()
    cg_max = _read_cgroup_int("/sys/fs/cgroup/memory.max")
    cg_cur = _read_cgroup_int("/sys/fs/cgroup/memory.current")
    if cg_max is None:
        cg_max = _read_cgroup_int("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        cg_cur = _read_cgroup_int("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if cg_max is not None:
        total = min(total, cg_max) if total is not None else cg_max
        if cg_cur is not None:
            cg_avail = max(0, cg_max - cg_cur)
            avail = min(avail, cg_avail) if avail is not None else cg_avail
        elif avail is not None:
            avail = min(avail, cg_max)
    return total, avail


def _dequant_iq4_nl_torch(packed: torch.Tensor, dim: int, dtype: torch.dtype) -> torch.Tensor:
    """Exact vectorized IQ4_NL dequantization on CPU or CUDA (18 bytes / 32 elems)."""
    n_rows = packed.shape[0]
    if n_rows == 0:
        return packed.new_empty((0, dim), dtype=dtype)
    if dim % 32 != 0:
        raise ValueError(f"IQ4_NL requires dim divisible by 32, got {dim}")
    n_blocks = dim // 32
    blocks = packed.contiguous().view(n_rows, n_blocks, 18)
    d = blocks[..., :2].contiguous().view(torch.float16).to(torch.float32)  # [R, B, 1]
    qs = blocks[..., 2:]  # [R, B, 16] uint8
    lo = (qs & 0x0F).to(torch.long)
    hi = ((qs >> 4) & 0x0F).to(torch.long)
    nibbles = torch.cat((lo, hi), dim=-1)  # [R, B, 32]
    lut = _get_iq4nl_lut(packed.device)
    vals = lut[nibbles] * d
    return vals.reshape(n_rows, dim).to(dtype)


def _dequant_q8_0_torch(packed: torch.Tensor, dim: int, dtype: torch.dtype) -> torch.Tensor:
    """Exact vectorized Q8_0 dequantization on CPU or CUDA (34 bytes / 32 elems)."""
    n_rows = packed.shape[0]
    if n_rows == 0:
        return packed.new_empty((0, dim), dtype=dtype)
    if dim % 32 != 0:
        raise ValueError(f"Q8_0 requires dim divisible by 32, got {dim}")
    n_blocks = dim // 32
    blocks = packed.contiguous().view(n_rows, n_blocks, 34)
    d = blocks[..., :2].contiguous().view(torch.float16).to(torch.float32)
    qs = blocks[..., 2:].contiguous().view(torch.int8).to(torch.float32)
    return (qs * d).reshape(n_rows, dim).to(dtype)


def _dequant_q5_1_torch(packed: torch.Tensor, dim: int, dtype: torch.dtype) -> torch.Tensor:
    """Exact vectorized Q5_1 dequantization on CPU or CUDA (24 bytes / 32 elems)."""
    n_rows = packed.shape[0]
    if n_rows == 0:
        return packed.new_empty((0, dim), dtype=dtype)
    if dim % 32 != 0:
        raise ValueError(f"Q5_1 requires dim divisible by 32, got {dim}")
    n_blocks = dim // 32
    blocks = packed.contiguous().view(n_rows, n_blocks, 24)
    d = blocks[..., :2].contiguous().view(torch.float16).to(torch.float32)
    m = blocks[..., 2:4].contiguous().view(torch.float16).to(torch.float32)
    qh = blocks[..., 4:8].contiguous().view(torch.int32)  # [R, B, 1]
    qs = blocks[..., 8:]  # [R, B, 16] uint8
    lo = (qs & 0x0F).to(torch.int32)
    hi = ((qs >> 4) & 0x0F).to(torch.int32)
    ql = torch.cat((lo, hi), dim=-1)  # [R, B, 32]
    shifts = torch.arange(32, dtype=torch.int32, device=packed.device)
    high_bits = ((qh >> shifts) & 1) << 4
    vals = (ql | high_bits).to(torch.float32) * d + m
    return vals.reshape(n_rows, dim).to(dtype)


def dequantize_engram_rows(
    packed: torch.Tensor, ggml_type: str, dim: int, dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize `[N, row_bytes]` packed GGUF rows to `[N, dim]` in `dtype`."""
    n_rows = packed.shape[0]
    if n_rows == 0:
        return packed.new_empty((0, dim), dtype=dtype)
    if ggml_type in _PLAIN_DTYPES:
        src_dtype = _PLAIN_DTYPES[ggml_type]
        return packed.contiguous().view(src_dtype).view(n_rows, dim).to(dtype)
    if ggml_type == "IQ4_NL":
        if packed.is_cuda:
            try:
                from .. import ops

                qtype_id = int(gguf.GGMLQuantizationType.IQ4_NL)
                return ops.ggml_dequantize(packed.contiguous(), qtype_id, n_rows, dim, dtype)
            except Exception:
                pass
        return _dequant_iq4_nl_torch(packed, dim, dtype)
    if ggml_type == "Q8_0":
        return _dequant_q8_0_torch(packed, dim, dtype)
    if ggml_type == "Q5_1":
        if packed.is_cuda:
            try:
                from .. import ops

                qtype_id = int(gguf.GGMLQuantizationType.Q5_1)
                return ops.ggml_dequantize(packed.contiguous(), qtype_id, n_rows, dim, dtype)
            except Exception:
                pass
        return _dequant_q5_1_torch(packed, dim, dtype)

    qtype_enum = gguf.GGMLQuantizationType[ggml_type]
    if packed.is_cuda:
        from .. import ops

        return ops.ggml_dequantize(
            packed.contiguous(), int(qtype_enum), n_rows, dim, dtype
        )
    # CPU reference dequant for all remaining GGML quant formats (Q4_0, Q5_1, K-quants, etc.).
    arr = np.ascontiguousarray(packed.detach().cpu().numpy())
    deq = gguf.quants.dequantize(arr, qtype_enum)
    return torch.from_numpy(np.ascontiguousarray(deq)).reshape(n_rows, dim).to(dtype)


def _eager_break_decorator():
    try:
        from vllm.compilation.breakable_cudagraph import eager_break_during_capture

        return eager_break_during_capture
    except ImportError:
        return lambda fn: fn


_eager_break = _eager_break_decorator()


class Qwen4HostEngramTable:
    """Memory-mapped host storage for `per_layer_token_embd.weight` (0 MiB VRAM)."""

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
                f"Invalid Qwen4 Engram packed row layout: rows={rows}, nbytes={nbytes}"
            )
        self.row_bytes = self.nbytes // self.rows
        if self.type not in _PLAIN_DTYPES and self.type not in gguf.GGMLQuantizationType.__members__:
            raise ValueError(f"Unsupported Qwen4 Engram table type: {self.type!r}")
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
        self._uva_packed: torch.Tensor | None = None
        self._pinned_backing: torch.Tensor | None = None
        self._finalizer = None

    @property
    def has_uva(self) -> bool:
        return self._uva_packed is not None

    @classmethod
    def from_config(cls, config) -> "Qwen4HostEngramTable | None":
        info = getattr(config, "qwen4_engram_table", None)
        if info is None:
            text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else None
            info = getattr(text_cfg, "qwen4_engram_table", None) if text_cfg is not None else None
        if not info:
            return None
        if isinstance(info, cls):
            return info
        return cls(**info)

    def maybe_register_uva(self, device: torch.device | None = None) -> bool:
        """Register read-only mmap pages for CUDA UVA if policy & host RAM allow."""
        if self._uva_packed is not None:
            return True
        if device is not None and torch.device(device).type != "cuda":
            return False
        if not torch.cuda.is_available() or not _is_pin_memory_available():
            return False
        policy = os.environ.get("KAILLM_QWEN4_ENGRAM_PIN", "auto").strip().lower()
        if policy in ("0", "false", "no", "off"):
            print(
                f"kaiLLM qwen4 engram: demand-paged CPU mmap {self.type} table "
                f"({self.rows}x{self.dim}, {self.nbytes / (1 << 30):.2f} GiB disk, "
                f"0 MiB VRAM, 0 MiB pinned RAM; KAILLM_QWEN4_ENGRAM_PIN={policy})",
                file=sys.stderr,
                flush=True,
            )
            return False
        if policy == "auto":
            _, avail = effective_host_mem_bytes()
            total_vram = 0
            try:
                _, total_vram = torch.cuda.mem_get_info(device)
            except Exception:
                pass
            # On tight-VRAM GPUs (<10 GiB, e.g. 6 GB RTX 2060 / GTX 1660 Super), CPU-RAM
            # routed expert offload also consumes ~7-10 GiB of host RAM, so require a large
            # RAM margin before UVA-pinning the 10.7 GiB Engram table; otherwise stay on
            # zero-pinned demand-paged CPU mmap so 0B-swap 31 GiB hosts never OOM!
            headroom = (24 if 0 < total_vram < 10 * (1 << 30) else 4) * (1 << 30)
            if avail is not None and avail < self.nbytes + headroom:
                print(
                    f"kaiLLM qwen4 engram: MemAvailable={avail / (1 << 30):.1f} GiB < "
                    f"table {self.nbytes / (1 << 30):.1f} GiB + {headroom // (1 << 30)} GiB; "
                    f"using demand-paged CPU mmap (0 MiB VRAM, 0 MiB pinned RAM)",
                    file=sys.stderr,
                    flush=True,
                )
                return False
        reg_exc: Exception | None = None
        get_uva_view = None
        try:
            from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

            get_uva_view = get_accelerator_view_from_cpu_tensor
            address = self.packed.data_ptr()
            aligned = address - (address % mmap.PAGESIZE)
            length = (
                (address + self.packed.nbytes - aligned + mmap.PAGESIZE - 1)
                // mmap.PAGESIZE
            ) * mmap.PAGESIZE
            api = torch.cuda.cudart()
            # cudaHostRegisterMapped (2) | cudaHostRegisterReadOnly (8)
            ret = api.cudaHostRegister(aligned, length, 2 | 8)
            ret_code = ret.value if hasattr(ret, "value") else int(ret)
            if ret_code != 0:
                _clear_cuda_last_error(api)
                raise RuntimeError(
                    f"cudaHostRegister({length} bytes) failed with {ret}"
                )
            try:
                if not self.packed.is_pinned():
                    raise RuntimeError("CUDA did not mark mapped Engram pages as pinned")
                uva = get_uva_view(self.packed)
            except Exception:
                try:
                    api.cudaHostUnregister(aligned)
                finally:
                    _clear_cuda_last_error(api)
                raise
            self._uva_packed = uva
            finalizer = weakref.finalize(
                self, self._unregister, api, aligned, self.packed
            )
            finalizer.atexit = False
            self._finalizer = finalizer
            print(
                f"kaiLLM qwen4 engram: UVA-pinned {self.type} table "
                f"({self.rows}x{self.dim}, {self.nbytes / (1 << 30):.2f} GiB host, 0 MiB VRAM)",
                file=sys.stderr,
                flush=True,
            )
            return True
        except Exception as exc:
            _clear_cuda_last_error()
            reg_exc = exc

        # Fallback: file-backed read-only mmap registration returns cudaErrorNotSupported
        # on x86_64 PCIe / CUDA 13 drivers. Allocate anonymous pinned host RAM
        # (`cudaHostAlloc` via `device="cpu", pin_memory=True`), stream tensor bytes in
        # chunks while evicting OS file page cache (`POSIX_FADV_DONTNEED`), and map UVA.
        if get_uva_view is not None:
            try:
                return self._load_pinned_uva(get_uva_view, reg_exc=reg_exc)
            except Exception as pin_exc:
                _clear_cuda_last_error()
                reg_exc = RuntimeError(
                    f"mmap UVA failed ({reg_exc}); pinned host RAM UVA fallback failed ({pin_exc})"
                )

        if policy in ("1", "true", "yes", "on"):
            assert reg_exc is not None
            raise reg_exc
        print(
            f"kaiLLM qwen4 engram: UVA pin unavailable ({reg_exc}); falling back to demand-paged CPU mmap",
            file=sys.stderr,
            flush=True,
        )
        return False

    def _load_pinned_uva(self, get_uva_view, reg_exc: Exception | None = None) -> bool:
        """Load the packed table into pinned host RAM and map it via CUDA UVA (0 MiB VRAM)."""
        t0 = time.monotonic()
        if self.nbytes >= (1 << 30):
            reason = f" ({reg_exc})" if reg_exc is not None else ""
            print(
                f"kaiLLM qwen4 engram: mmap cudaHostRegister unavailable{reason}; "
                f"loading {self.nbytes / (1 << 30):.2f} GiB {self.type} table into UVA pinned host RAM...",
                file=sys.stderr,
                flush=True,
            )
        buf: torch.Tensor | None = None
        pinned_view: torch.Tensor | None = None
        try:
            # Explicit device="cpu" is mandatory: model construction runs under
            # `with torch.device("cuda:...")`, where omitting device fails pinning.
            buf = torch.empty(
                self.nbytes, dtype=torch.uint8, device="cpu", pin_memory=True
            )
            chunk_bytes = 128 * (1 << 20)
            with open(self.path, "rb", buffering=0) as f:
                f.seek(self.offset)
                fd = f.fileno()
                view = memoryview(buf.numpy())
                pos = 0
                while pos < self.nbytes:
                    end = min(pos + chunk_bytes, self.nbytes)
                    n = f.readinto(view[pos:end])
                    if not n:
                        raise EOFError(
                            f"Short read on Qwen4 Engram table {self.path}: {pos}/{self.nbytes}"
                        )
                    if hasattr(os, "posix_fadvise"):
                        try:
                            os.posix_fadvise(
                                fd, self.offset + pos, n, os.POSIX_FADV_DONTNEED
                            )
                        except OSError:
                            pass
                    pos += n
            pinned_view = buf.view(self.rows, self.row_bytes)
            uva = get_uva_view(pinned_view)
        except Exception:
            _clear_cuda_last_error()
            del pinned_view
            del buf
            raise
        self._pinned_backing = pinned_view
        self.packed = pinned_view
        self._mmap = None
        self._uva_packed = uva
        elapsed = time.monotonic() - t0
        print(
            f"kaiLLM qwen4 engram: UVA-pinned {self.type} table in pinned host RAM "
            f"({self.rows}x{self.dim}, {self.nbytes / (1 << 30):.2f} GiB host, "
            f"0 MiB VRAM, loaded in {elapsed:.1f}s)",
            file=sys.stderr,
            flush=True,
        )
        return True

    @staticmethod
    def _unregister(api, aligned: int, backing) -> None:
        del backing
        try:
            ret = api.cudaHostUnregister(aligned)
            ret_code = (
                ret.value
                if hasattr(ret, "value")
                else (int(ret) if ret is not None else 0)
            )
            if ret_code != 0:
                _clear_cuda_last_error(api)
        except Exception:
            _clear_cuda_last_error(api)

    def gather(
        self,
        ids: torch.Tensor,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Gather & dequantize arbitrary-shaped `ids` -> `(*ids.shape, dim)` in `dtype`."""
        target_device = ids.device if device is None else torch.device(device)
        out_shape = (*ids.shape, self.dim)
        if ids.numel() == 0:
            return torch.empty(out_shape, dtype=dtype, device=target_device)

        flat_ids = ids.reshape(-1)
        if self._uva_packed is not None and ids.is_cuda and target_device.type == "cuda":
            picked = self._uva_packed.index_select(0, flat_ids.to(torch.long))
            out = dequantize_engram_rows(picked, self.type, self.dim, dtype)
            return out.reshape(out_shape)

        picked_cpu = self.packed.index_select(0, flat_ids.to(device="cpu", dtype=torch.long))
        if target_device.type == "cuda":
            if _is_pin_memory_available():
                picked_dev = picked_cpu.pin_memory().to(target_device, non_blocking=True)
            else:
                picked_dev = picked_cpu.to(target_device)
            out = dequantize_engram_rows(picked_dev, self.type, self.dim, dtype)
        else:
            out = dequantize_engram_rows(picked_cpu, self.type, self.dim, dtype).to(target_device)
        return out.reshape(out_shape)


class Qwen4GGUFHostNGramEmbedding(nn.Module):
    """Drop-in replacement for `Qwen4ExpNGramEmbedding.ngram_embedding` (0 MiB VRAM).

    - When UVA-pinned (`table.has_uva`): `supports_prefetch = False`; lookups execute
      on-device inside CUDA graphs with zero graph breaks.
    - When demand-paged CPU mmap (`not table.has_uva`): `supports_prefetch = True`;
      uses `@eager_break_during_capture` + side-stream async H2D + GPU dequant.
    """

    def __init__(
        self,
        table: Qwen4HostEngramTable,
        *,
        num_ngram_heads: int,
        max_total_tokens: int,
        params_dtype: torch.dtype,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.table = table
        self.org_vocab_size = table.rows
        self.embedding_dim = table.dim
        self._num_ngram_heads = int(num_ngram_heads)
        self._output_dim = self._num_ngram_heads * self.embedding_dim
        self._max_total_tokens = int(max_total_tokens)
        self.params_dtype = params_dtype
        self._target_device = (
            torch.device(device)
            if device is not None
            else (
                torch.device("cuda", torch.cuda.current_device())
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
        )
        # Try UVA registration when on CUDA; falls back cleanly to demand-paged CPU mmap.
        self.table.maybe_register_uva(self._target_device)
        self.supports_prefetch = (
            not self.table.has_uva and self._target_device.type == "cuda"
        )
        # Zero-byte placeholder so upstream logging (`weight.dtype/device/is_pinned()`) succeeds.
        self.weight = nn.Parameter(
            torch.empty(0, dtype=params_dtype, device="cpu"), requires_grad=False
        )
        self._prefetch_alloc_lock = threading.Lock()
        self._prefetch_stream: torch.cuda.Stream | None = None
        self._prefetch_buffer: torch.Tensor | None = None
        self._prefetch_pinned_staging: torch.Tensor | None = None
        self._staging_done_event: torch.cuda.Event | None = None
        self._prefetch_active_tokens: int = 0

    def _ensure_prefetch_buffers(self, device: torch.device) -> None:
        if self._prefetch_buffer is not None:
            return
        with self._prefetch_alloc_lock:
            if self._prefetch_buffer is not None:
                return
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Qwen4 host-mmap Engram prefetch buffers must be allocated before cudagraph capture"
                )
            self._prefetch_stream = torch.cuda.Stream(device=device)
            self._staging_done_event = torch.cuda.Event()
            self._prefetch_buffer = torch.empty(
                (self._max_total_tokens, self._output_dim),
                dtype=self.params_dtype,
                device=device,
            )
            if _is_pin_memory_available():
                self._prefetch_pinned_staging = torch.empty(
                    (self._max_total_tokens * self._num_ngram_heads, self.table.row_bytes),
                    dtype=torch.uint8,
                    device="cpu",
                    pin_memory=True,
                )

    @_eager_break
    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
        """Gather active rows on CPU mmap and launch H2D + dequant on side stream."""
        num_tokens = int(ngram_ids.shape[0])
        self._prefetch_active_tokens = num_tokens
        if num_tokens == 0:
            return
        device = ngram_ids.device if ngram_ids.is_cuda else self._target_device
        self._ensure_prefetch_buffers(device)
        assert self._prefetch_buffer is not None and self._prefetch_stream is not None
        if num_tokens > self._prefetch_buffer.shape[0]:
            raise ValueError(
                f"Qwen4 Engram prefetch buffer holds {self._prefetch_buffer.shape[0]} tokens, "
                f"got {num_tokens}"
            )
        n_rows = num_tokens * self._num_ngram_heads
        flat_cpu = ngram_ids.reshape(-1).to(device="cpu", dtype=torch.long)
        if self._prefetch_pinned_staging is not None:
            if self._staging_done_event is not None:
                self._staging_done_event.synchronize()
            staging = self._prefetch_pinned_staging[:n_rows]
            torch.index_select(self.table.packed, 0, flat_cpu, out=staging)
        else:
            staging = self.table.packed.index_select(0, flat_cpu)
        prefetch_stream = self._prefetch_stream
        prefetch_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(prefetch_stream):
            packed_dev = staging.to(device, non_blocking=staging.is_pinned())
            if self._staging_done_event is not None:
                self._staging_done_event.record(prefetch_stream)
            deq = dequantize_engram_rows(
                packed_dev, self.table.type, self.embedding_dim, self.params_dtype
            )
            self._prefetch_buffer[:num_tokens].copy_(
                deq.reshape(num_tokens, self._output_dim)
            )

    @_eager_break
    def _finalize_prefetch(self, output: torch.Tensor) -> None:
        if output.shape[0] == 0:
            return
        assert self._prefetch_buffer is not None and self._prefetch_stream is not None
        torch.cuda.current_stream().wait_stream(self._prefetch_stream)
        output.copy_(self._prefetch_buffer[: output.shape[0]])

    def finalize_prefetch(self, total_tokens: int) -> torch.Tensor:
        device = (
            self._prefetch_buffer.device
            if self._prefetch_buffer is not None
            else self._target_device
        )
        output = torch.empty(
            (total_tokens, self._output_dim),
            dtype=self.params_dtype,
            device=device,
        )
        self._finalize_prefetch(output)
        return output

    def dequantize(
        self, embeddings: torch.Tensor, output_dtype: torch.dtype
    ) -> torch.Tensor:
        """PLE rows are already dequantized on gather; cast only if dtype differs."""
        return embeddings if embeddings.dtype == output_dtype else embeddings.to(output_dtype)

    def sync_lookup(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        """Synchronous lookup returning `(*ngram_ids.shape, head_dim)` in `params_dtype`."""
        return self.forward(ngram_ids)

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        """Direct lookup returning `(*ngram_ids.shape, head_dim)` in `params_dtype`."""
        device = ngram_ids.device if ngram_ids.is_cuda else self._target_device
        return self.table.gather(ngram_ids, device=device, dtype=self.params_dtype)
