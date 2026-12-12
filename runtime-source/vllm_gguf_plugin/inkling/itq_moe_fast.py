# SPDX-License-Identifier: Apache-2.0
"""Fast Blackwell sm_120 ITQ MoE kernels (128B-coalesced decode_i8 + intra-CTA Split-K GEMV)."""

from __future__ import annotations

import ctypes
from ..native.platform_compat import load_shared_library
import json
from functools import lru_cache
from pathlib import Path

import torch

from ..native.cuda_architecture import bind_library_architecture, device_architecture
from ..quantization.yaqa_cuda import build_cuda_library

SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_itq_moe_fast.cu"
BUILD_CONTRACT = "sm86-inkling-itq-moe-fast-v8-qwen4-i8row"

_LIBRARIES: dict[str, ctypes.CDLL] = {}
_F32_WS: dict[int, torch.Tensor] = {}


@lru_cache(maxsize=4)
def _build(architecture=None):
    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_itq_moe_fast", architecture=architecture)


def library(device: torch.device) -> ctypes.CDLL:
    dev = torch.device(device)
    architecture = device_architecture(torch.cuda.get_device_capability(dev))
    if architecture is None:
        raise RuntimeError("inkling_itq_moe_fast kernels require a supported CUDA architecture")
    identity = _build(architecture)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, architecture)
    if key not in _LIBRARIES:
        lib = load_shared_library(identity["library"])
        p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        lib.itq_decode_i8_all_128b.argtypes = [p, p, p, p, p, p, i, i, i, p]
        lib.itq_decode_i8_all_128b.restype = i
        lib.itq_moe_gemv_sk2.argtypes = [p, p, p, p, p, i, i, p, p, p, p, i, p, i, i, p]
        lib.itq_moe_gemv_sk2.restype = i
        lib.itq_moe_gemv_sk4.argtypes = [p, p, p, p, p, i, i, p, p, p, p, i, p, i, i, p]
        lib.itq_moe_gemv_sk4.restype = i
        lib.itq_moe_gemv_all_fast.argtypes = [p, p, p, p, p, i, i, p, p, p, p, i, p, i, i, i, p]
        lib.itq_moe_gemv_all_fast.restype = i
        lib.itq_moe_gemv_grouped.argtypes = [p, p, p, p, p, p, p, p, i, i, p, p, p, p, i, p, i, i, p]
        lib.itq_moe_gemv_grouped.restype = i
        lib.itq_moe_gemv_grouped_bm8.argtypes = [p, p, p, p, p, p, p, p, i, i, p, p, p, p, i, p, i, i, p]
        lib.itq_moe_gemv_grouped_bm8.restype = i
        lib.itq_moe_hybrid_post_situ_prep.argtypes = [p, p, p, p, p, p, p, p, p, p, p, f, f, i, i, p]
        lib.itq_moe_hybrid_post_situ_prep.restype = i
        lib.itq_moe_hybrid_post_combine.argtypes = [p, p, p, p, p, p, p, p, i, i, p]
        lib.itq_moe_hybrid_post_combine.restype = i
        lib.itq_moe_qwen4_post_swiglu_prep.argtypes = [p, p, p, p, p, p, p, i, i, p]
        lib.itq_moe_qwen4_post_swiglu_prep.restype = i
        lib.itq_moe_qwen4_post_combine.argtypes = [p, p, p, p, p, p, i, i, p]
        lib.itq_moe_qwen4_post_combine.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def get_shared_f32_workspace(device: torch.device, numel: int) -> torch.Tensor:
    """Reusable FP32 workspace for prefill MoE GEMM outputs (saves ~300 MiB VRAM)."""
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    buf = _F32_WS.get(idx)
    if buf is None or buf.numel() < numel:
        buf = torch.empty(numel, dtype=torch.float32, device=dev)
        _F32_WS[idx] = buf
    return buf[:numel]
