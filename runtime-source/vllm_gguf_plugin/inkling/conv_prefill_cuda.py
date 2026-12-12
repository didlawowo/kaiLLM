# SPDX-License-Identifier: Apache-2.0
"""Zero-workspace fused CUDA 4-tap conv for prefill & mixed batches (replaces conv_step_batched)."""

from __future__ import annotations

import ctypes
from ..native.platform_compat import load_shared_library
import json
from functools import lru_cache
from pathlib import Path

import torch

from ..native.cuda_architecture import bind_library_architecture, device_architecture
from ..quantization.yaqa_cuda import build_cuda_library

SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_conv_prefill.cu"
BUILD_CONTRACT = "sm86-inkling-conv-prefill-v2"

_LIBRARIES: dict[str, ctypes.CDLL] = {}


@lru_cache(maxsize=4)
def _build(architecture=None):
    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_conv_prefill", architecture=architecture)


def library(device: torch.device) -> ctypes.CDLL:
    dev = torch.device(device)
    architecture = device_architecture(torch.cuda.get_device_capability(dev))
    if architecture is None:
        raise RuntimeError("inkling_conv_prefill requires a supported CUDA architecture")
    identity = _build(architecture)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, architecture)
    if key not in _LIBRARIES:
        lib = load_shared_library(identity["library"])
        p, i, ll = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
        lib.inkling_conv_prefill_fused.argtypes = [
            p, i, i,           # x, x_is_bf16, stride_x
            p,                 # w
            p, i, i,           # dyn, dyn_is_bf16, stride_dyn
            p, i, ll, ll, ll,  # st, st_is_bf16, stride_sb, stride_sc, stride_sk
            p, p, p, p,        # sidx, init, win, new_idx
            p, i, i, i, i, i, p,  # out, T, C, R, offset, CH, stream
        ]
        lib.inkling_conv_prefill_fused.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def _dt_code(dt: torch.dtype) -> int:
    if dt == torch.bfloat16:
        return 1
    if dt == torch.float16:
        return 2
    return 0


def conv_prefill_cuda(
    st: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    offset: int,
    plan: dict,
    T: int,
    dynamic: torch.Tensor | None = None,
    n_heads: int = 1,
    out_dtype=None,
) -> torch.Tensor:
    """Drop-in replacement for conv_step_batched when n_conv == 4, non-extended state, CUDA."""
    C = x.shape[1]
    dev = x.device
    odt = out_dtype or x.dtype
    if T == 0:
        return torch.zeros_like(x, dtype=odt)
    xin = x[:T] if (x.dtype in (torch.bfloat16, torch.float16, torch.float32) and x.stride(-1) == 1) else x[:T].float().contiguous()
    wc = weight if (weight.dtype == torch.float32 and weight.is_contiguous()) else weight.float().contiguous()
    if dynamic is not None:
        dyn = dynamic[:T] if (dynamic.dtype in (torch.bfloat16, torch.float16, torch.float32) and dynamic.stride(-1) == 1) else dynamic[:T].float().contiguous()
    else:
        dyn = None
    sidx = plan["sidx"]
    init = plan["init"]
    win = plan["win"]
    new_idx = plan["new"]
    if not sidx.is_contiguous() or sidx.dtype != torch.int64:
        sidx = sidx.long().contiguous()
    if not init.is_contiguous() or init.dtype not in (torch.bool, torch.uint8):
        init = init.to(torch.uint8).contiguous()
    if not win.is_contiguous() or win.dtype != torch.int64:
        win = win.long().contiguous()
    if not new_idx.is_contiguous() or new_idx.dtype != torch.int64:
        new_idx = new_idx.long().contiguous()

    out_f32 = torch.empty((x.shape[0], C), dtype=torch.float32, device=dev)
    if x.shape[0] > T:
        out_f32[T:].zero_()

    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    code = lib.inkling_conv_prefill_fused(
        xin.data_ptr(), _dt_code(xin.dtype), int(xin.stride(0)),
        wc.data_ptr(),
        dyn.data_ptr() if dyn is not None else None,
        _dt_code(dyn.dtype) if dyn is not None else 0,
        int(dyn.stride(0)) if dyn is not None else 0,
        st.data_ptr(), _dt_code(st.dtype),
        int(st.stride(0)), int(st.stride(1)), int(st.stride(2)),
        sidx.data_ptr(), init.data_ptr(), win.data_ptr(), new_idx.data_ptr(),
        out_f32.data_ptr(), int(T), int(C), int(plan["R"]), int(offset), max(C // max(n_heads, 1), 1), stream,
    )
    if code:
        raise RuntimeError(f"inkling_conv_prefill_fused failed with CUDA error {code}")
    return out_f32 if odt == torch.float32 else out_f32.to(odt)
