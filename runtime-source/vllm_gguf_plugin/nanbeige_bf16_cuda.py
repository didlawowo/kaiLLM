# SPDX-License-Identifier: Apache-2.0
"""Fast CUDA BF16 GEMV, fused QKV, and fused gate_up+SiluAndMul kernels for Nanbeige decode (M <= 8)."""

from __future__ import annotations

import ctypes
from .native.platform_compat import load_shared_library
import json
import os
from functools import lru_cache
from pathlib import Path

import torch

from .native.cuda_architecture import bind_library_architecture, device_architecture
from .quantization.yaqa_cuda import build_cuda_library

SOURCE = Path(__file__).parent / "native/kernels/nanbeige_bf16_cuda.cu"
BUILD_CONTRACT = "nanbeige-bf16-splitk4-qkv-swiglu-pdl-v2"
MAX_GEMV_M = 8

_LIBRARIES: dict[str, ctypes.CDLL] = {}
_DISABLED = os.getenv("KAILLM_NANBEIGE_BF16_GEMV", "1") == "0"


@lru_cache(maxsize=4)
def _build(architecture=None):
    return build_cuda_library(
        SOURCE, BUILD_CONTRACT, "nanbeige_bf16_cuda", architecture=architecture
    )


def available(device: torch.device) -> bool:
    if _DISABLED or device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    if major < 8:
        return False
    return device_architecture(torch.cuda.get_device_capability(device)) is not None


def library(device: torch.device) -> ctypes.CDLL:
    dev = torch.device(device)
    architecture = device_architecture(torch.cuda.get_device_capability(dev))
    if architecture is None:
        raise RuntimeError("nanbeige_bf16_cuda requires a supported CUDA architecture")
    identity = _build(architecture)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, architecture)
    if key not in _LIBRARIES:
        lib = load_shared_library(identity["library"])
        p, i = ctypes.c_void_p, ctypes.c_int
        lib.nanbeige_bf16_gemv.argtypes = [p, p, p, i, i, i, p]
        lib.nanbeige_bf16_gemv.restype = i
        lib.nanbeige_bf16_qkv_split.argtypes = [p, p, p, p, p, p, p, i, i, i, i, i, p]
        lib.nanbeige_bf16_qkv_split.restype = i
        lib.nanbeige_bf16_gate_up_silu_split.argtypes = [p, p, p, p, i, i, i, p]
        lib.nanbeige_bf16_gate_up_silu_split.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def bf16_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute x @ weight.T for contiguous BF16 x [M, K], weight [N, K], 1 <= M <= 8, K % 8 == 0."""
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m, k = x2.shape
    n = weight.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x2.device)
    stream = torch.cuda.current_stream(x2.device).cuda_stream
    rc = library(x2.device).nanbeige_bf16_gemv(
        x2.data_ptr(), weight.data_ptr(), out.data_ptr(), m, n, k, stream
    )
    if rc:
        raise RuntimeError(f"nanbeige_bf16_gemv failed with CUDA error {rc}")
    return out.reshape(*orig_shape, n)


def bf16_qkv_split(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (x @ w_q.T, x @ w_k.T, x @ w_v.T) in a single fused kernel for 1 <= M <= 8."""
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m, k = x2.shape
    nq, nk, nv = w_q.shape[0], w_k.shape[0], w_v.shape[0]
    q = torch.empty((m, nq), dtype=torch.bfloat16, device=x2.device)
    k_out = torch.empty((m, nk), dtype=torch.bfloat16, device=x2.device)
    v_out = torch.empty((m, nv), dtype=torch.bfloat16, device=x2.device)
    stream = torch.cuda.current_stream(x2.device).cuda_stream
    rc = library(x2.device).nanbeige_bf16_qkv_split(
        x2.data_ptr(),
        w_q.data_ptr(),
        w_k.data_ptr(),
        w_v.data_ptr(),
        q.data_ptr(),
        k_out.data_ptr(),
        v_out.data_ptr(),
        m,
        nq,
        nk,
        nv,
        k,
        stream,
    )
    if rc:
        raise RuntimeError(f"nanbeige_bf16_qkv_split failed with CUDA error {rc}")
    return (
        q.reshape(*orig_shape, nq),
        k_out.reshape(*orig_shape, nk),
        v_out.reshape(*orig_shape, nv),
    )


def bf16_gate_up_silu_split(
    x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor
) -> torch.Tensor:
    """Compute silu(x @ w_gate.T) * (x @ w_up.T) in one fused kernel for 1 <= M <= 8."""
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m, k = x2.shape
    inter = w_gate.shape[0]
    out = torch.empty((m, inter), dtype=torch.bfloat16, device=x2.device)
    stream = torch.cuda.current_stream(x2.device).cuda_stream
    rc = library(x2.device).nanbeige_bf16_gate_up_silu_split(
        x2.data_ptr(), w_gate.data_ptr(), w_up.data_ptr(), out.data_ptr(), m, inter, k, stream
    )
    if rc:
        raise RuntimeError(f"nanbeige_bf16_gate_up_silu_split failed with CUDA error {rc}")
    return out.reshape(*orig_shape, inter)
