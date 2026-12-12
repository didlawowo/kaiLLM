# SPDX-License-Identifier: Apache-2.0
"""Fast Blackwell CUDA kernels for GGML IQ1_S / IQ2_S / IQ3_XXS / IQ4_NL MoE stages."""

from __future__ import annotations

import ctypes
from ..native.platform_compat import load_shared_library
import json
import os
from functools import lru_cache
from pathlib import Path

import torch

from ..native.cuda_architecture import bind_library_architecture, device_architecture
from ..quantization.yaqa_cuda import build_cuda_library
from ..triton.gemm.iq_quant.iq_tables import get_iq_table_tensors

SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_iq_moe.cu"
BUILD_CONTRACT = "sm86-inkling-iq-moe-soa-dot8bf16-v4"
SUPPORTED_TYPES = frozenset((18, 19, 20, 22))
BLOCK_SPEC = {
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    22: (256, 82),   # IQ2_S
}

_LIBRARIES: dict[str, ctypes.CDLL] = {}
_LUTS: dict[int, dict[str, torch.Tensor]] = {}
_SHARED_WORKSPACE: dict[int, torch.Tensor] = {}
_FP8_PRESCALE: dict[int, float] = {}
_I8_ROW_INV_SCALES: dict[int, torch.Tensor] = {}


def get_shared_moe_workspace(device: torch.device, nbytes: int) -> torch.Tensor:
    """Single reusable byte workspace shared across ITQ and IQ MoE prefill stages.

    Large transient buffers (> 200 MiB, e.g. full-E ITQ int8 prefill decode) are allocated
    from PyTorch's caching allocator directly so they are immediately reusable by attention
    and speculative drafters instead of staying pinned across the entire forward pass.
    """
    if nbytes > (200 << 20):
        return torch.empty(nbytes, dtype=torch.uint8, device=device)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _SHARED_WORKSPACE.get(idx)
    if buf is None or buf.numel() < nbytes:
        buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
        _SHARED_WORKSPACE[idx] = buf
    return buf[:nbytes]


@lru_cache(maxsize=4)
def _build(architecture=None):
    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_iq_moe", architecture=architecture)


def library(device: torch.device):
    architecture = device_architecture(torch.cuda.get_device_capability(device))
    if architecture is None:
        raise RuntimeError("inkling_iq_moe kernels require a supported CUDA architecture")
    identity = _build(architecture)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, architecture)
    if key not in _LIBRARIES:
        lib = load_shared_library(identity["library"])
        p, i = ctypes.c_void_p, ctypes.c_int
        lib.iq_repack.argtypes = [p, p, i, i, i, i, p]
        lib.iq_repack.restype = i
        lib.iq_moe_gemv.argtypes = [p, p, p, p, p, p, i, i, i, i, i, p]
        lib.iq_moe_gemv.restype = i
        lib.iq_moe_prefill_fused.argtypes = [p, p, p, p, p, p, p, p, p, p, p, p, i, i, i, i, i, i, p]
        lib.iq_moe_prefill_fused.restype = i
        lib.iq_dequant_kn_bf16.argtypes = [p, p, p, p, i, i, i, i, i, p]
        lib.iq_dequant_kn_bf16.restype = i
        lib.iq_prefill_sort_gather.argtypes = [p, p, i, i, i, i, p, p, p, p, p, p, p, p]
        lib.iq_prefill_sort_gather.restype = i
        lib.iq_prefill_scatter.argtypes = [p, p, p, i, i, i, p]
        lib.iq_prefill_scatter.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def _check(code: int, what: str) -> None:
    if code:
        raise RuntimeError(f"inkling_iq_moe {what} failed with CUDA error {code}")


def get_packed_luts(device: torch.device) -> dict[str, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _LUTS.get(idx)
    if cached is not None:
        return cached
    tables = get_iq_table_tensors(device)
    g1 = tables["iq1s_grid"].reshape(2048, 8).to(torch.int32)
    shifts = (torch.arange(8, device=device, dtype=torch.int32) * 2).unsqueeze(0)
    iq1s_u16 = (g1 << shifts).sum(dim=1).to(torch.uint16).contiguous()
    iq2s_u8 = tables["iq2s_grid"].reshape(1024, 8).to(torch.uint8).contiguous()
    iq3xxs_u8 = tables["iq3xxs_grid"].reshape(256, 4).to(torch.uint8).contiguous()
    ksigns_u8 = tables["ksigns_iq2xs"].reshape(128).to(torch.uint8).contiguous()
    cached = {
        "iq1s_u16": iq1s_u16,
        "iq2s_u8": iq2s_u8,
        "iq3xxs_u8": iq3xxs_u8,
        "ksigns_u8": ksigns_u8,
    }
    _LUTS[idx] = cached
    return cached


def _lut_ptrs(ggml_type: int, device: torch.device) -> tuple[int, int]:
    luts = get_packed_luts(device)
    if ggml_type == 19:
        return luts["iq1s_u16"].data_ptr(), 0
    if ggml_type == 22:
        return luts["iq2s_u8"].data_ptr(), 0
    if ggml_type == 18:
        return luts["iq3xxs_u8"].data_ptr(), luts["ksigns_u8"].data_ptr()
    return 0, 0


def can_pack(ggml_type: int, data: torch.Tensor, rows: int, cols: int) -> bool:
    if ggml_type not in SUPPORTED_TYPES or not data.is_cuda or data.dtype != torch.uint8:
        return False
    qk, bbytes = BLOCK_SPEC[ggml_type]
    return (
        data.is_contiguous()
        and data.shape[0] <= 128
        and rows % 32 == 0
        and cols % qk == 0
        and data.shape[1] == rows
        and data.shape[2] == (cols // qk) * bbytes
    )


def repack(data: torch.Tensor, ggml_type: int, rows: int, cols: int) -> torch.Tensor:
    """Prepare IQ expert bytes for Blackwell CUDA MoE (zero-copy raw GGUF by default; KAILLM_IQ_MOE_SOA=1 for SoA)."""
    if os.environ.get("KAILLM_IQ_MOE_SOA", "0") != "1":
        return data.contiguous()
    E = data.shape[0]
    packed = torch.empty(data.numel(), dtype=torch.uint8, device=data.device)
    lib = library(data.device)
    stream = torch.cuda.current_stream(data.device).cuda_stream
    _check(lib.iq_repack(data.data_ptr(), packed.data_ptr(), ggml_type, E, rows, cols, stream), "repack")
    get_packed_luts(data.device)
    return packed


def dequant_expert_bf16(packed: torch.Tensor, ggml_type: int, e: int, rows: int, cols: int) -> torch.Tensor:
    """Dequantize one expert to [rows, cols] BF16 (used if ExpertStage.dense() is called)."""
    if packed.ndim == 3:
        from .. import ops
        return ops.ggml_dequantize(packed[e].contiguous(), ggml_type, rows, cols, torch.bfloat16)
    dev = packed.device
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    lut1, lut2 = _lut_ptrs(ggml_type, dev)
    w_kn = torch.empty((1, cols, rows), dtype=torch.bfloat16, device=dev)
    _check(
        lib.iq_dequant_kn_bf16(packed.data_ptr(), lut1, lut2, w_kn.data_ptr(), ggml_type, e, 1, rows, cols, stream),
        "dequant_expert",
    )
    return w_kn[0].t().contiguous()


def run_iq_moe(
    x: torch.Tensor,
    packed: torch.Tensor,
    ids: torch.Tensor,
    ggml_type: int,
    E: int,
    rows: int,
    cols: int,
    shared: bool,
) -> torch.Tensor:
    """Dispatch decode (CUDA GEMV) or prefill (L2-chunked TC grouped GEMM)."""
    if packed.ndim == 3:
        from .iq_cuda import compute_fp8_prescale, compute_i8_row_scales, run_iq_moe_cuda
        from . import blackwell
        prescale = None
        i8_row_inv = None
        if ids.numel() >= 2048 and blackwell.trust_me_bro_level() >= 1:
            if blackwell.is_ampere(x.device):
                if os.environ.get("KAILLM_T2_I8_MOE", "1") != "0":
                    i8_row_inv = _I8_ROW_INV_SCALES.get(id(packed))
                    if i8_row_inv is None:
                        i8_row_inv = _I8_ROW_INV_SCALES[id(packed)] = compute_i8_row_scales(
                            packed, ggml_type, rows, cols
                        )
            elif (
                os.environ.get("KAILLM_T2_FP8_MOE", "1") != "0"
                and os.environ.get("KAILLM_T2_FP8_WSCALE") is None
            ):
                prescale = _FP8_PRESCALE.get(id(packed))
                if prescale is None:
                    prescale = _FP8_PRESCALE[id(packed)] = compute_fp8_prescale(packed, ggml_type, rows, cols)
        return run_iq_moe_cuda(
            x, packed, ids, ggml_type, rows, cols, shared,
            fp8_prescale=prescale, i8_row_inv_scale=i8_row_inv,
        )
    dev = x.device
    T, k = ids.shape
    R = T * k
    act_div = k if shared else 1
    xin = x if (x.dtype == torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
    ids32 = ids.reshape(-1).to(torch.int32).contiguous()
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    lut1, lut2 = _lut_ptrs(ggml_type, dev)

    # Decode & small-batch path (<= 64 tokens, R <= 512 routed rows; CUDA-graph safe, zero host sync)
    if R <= 512:
        out = torch.empty((R, rows), dtype=torch.bfloat16, device=dev)
        _check(
            lib.iq_moe_gemv(
                xin.data_ptr(), packed.data_ptr(), lut1, lut2,
                ids32.data_ptr(), out.data_ptr(),
                ggml_type, R, rows, cols, act_div, stream,
            ),
            "gemv",
        )
        return out

    max_tiles = (R + 15) // 16 + E
    offs = torch.empty(E, dtype=torch.int32, device=dev)
    perm = torch.empty(R, dtype=torch.int32, device=dev)
    tile_exp = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    tile_start = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    tile_len = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    d_num_tiles = torch.empty(1, dtype=torch.int32, device=dev)
    out = torch.empty((R, rows), dtype=torch.bfloat16, device=dev)

    # Prefill for ALL 4 SoA IQ types (18, 19, 20, 22): L2-resident chunked BF16 dequant + torch._grouped_mm TC
    # (~10x faster than scalar iq_moe_prefill_fused on Blackwell, bounded ~85-170 MB shared workspace).
    if os.environ.get("KAILLM_IQ_MOE_SCALAR_PREFILL") == "1" and ggml_type in (18, 19, 22):
        _check(
            lib.iq_moe_prefill_fused(
                xin.data_ptr(), packed.data_ptr(), lut1, lut2,
                ids32.data_ptr(), offs.data_ptr(), perm.data_ptr(),
                tile_exp.data_ptr(), tile_start.data_ptr(), tile_len.data_ptr(), d_num_tiles.data_ptr(),
                out.data_ptr(), ggml_type, R, E, rows, cols, act_div, stream,
            ),
            "prefill_fused",
        )
        return out

    x_sorted = torch.empty((R, cols), dtype=torch.bfloat16, device=dev)
    _check(
        lib.iq_prefill_sort_gather(
            xin.data_ptr(), ids32.data_ptr(), R, E, cols, act_div,
            offs.data_ptr(), perm.data_ptr(), tile_exp.data_ptr(), tile_start.data_ptr(),
            tile_len.data_ptr(), d_num_tiles.data_ptr(), x_sorted.data_ptr(), stream,
        ),
        "prefill_sort_gather",
    )

    from .iq_cuda import default_expert_chunk
    bytes_per_expert = cols * rows * 2
    chunk_e = default_expert_chunk(dev, E)
    ws_u8 = get_shared_moe_workspace(dev, chunk_e * bytes_per_expert)

    if chunk_e >= E:
        w_kn = ws_u8.view(torch.bfloat16).view(E, cols, rows)
        _check(
            lib.iq_dequant_kn_bf16(packed.data_ptr(), lut1, lut2, w_kn.data_ptr(), ggml_type, 0, E, rows, cols, stream),
            "dequant_all",
        )
        y_sorted = torch._grouped_mm(x_sorted, w_kn, offs=offs)
        _check(
            lib.iq_prefill_scatter(y_sorted.data_ptr(), perm.data_ptr(), out.data_ptr(), 0, R, rows, stream),
            "scatter_all",
        )
        return out

    offs_cpu = offs.cpu().tolist()
    prev_end = 0
    for e_start in range(0, E, chunk_e):
        e_cnt = min(chunk_e, E - e_start)
        cur_end = offs_cpu[e_start + e_cnt - 1]
        seg_rows = cur_end - prev_end
        if seg_rows > 0:
            w_kn = ws_u8[: e_cnt * bytes_per_expert].view(torch.bfloat16).view(e_cnt, cols, rows)
            _check(
                lib.iq_dequant_kn_bf16(
                    packed.data_ptr(), lut1, lut2, w_kn.data_ptr(), ggml_type, e_start, e_cnt, rows, cols, stream
                ),
                "dequant_chunk",
            )
            sub_offs = offs[e_start : e_start + e_cnt] - prev_end if prev_end > 0 else offs[e_start : e_start + e_cnt]
            y_sub = torch._grouped_mm(x_sorted[prev_end:cur_end], w_kn, offs=sub_offs)
            _check(
                lib.iq_prefill_scatter(y_sub.data_ptr(), perm.data_ptr(), out.data_ptr(), prev_end, seg_rows, rows, stream),
                "scatter_chunk",
            )
        prev_end = cur_end
    return out
