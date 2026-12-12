# SPDX-License-Identifier: Apache-2.0
"""Custom Blackwell (sm_120 / sm_121) G=3 FlashDecoding, FlashVerify, and Quest CUDA wrapper for Inkling-2-Mini."""

from __future__ import annotations

import ctypes
from ..native.platform_compat import load_shared_library
import json
import os
from functools import lru_cache
from pathlib import Path

import torch

from . import blackwell
from ..native.cuda_architecture import bind_library_architecture, device_architecture
from ..quantization.yaqa_cuda import build_cuda_library

SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_attn_cuda.cu"
BUILD_CONTRACT = "sm86-inkling-attn-cuda-v3"

_LIBRARIES: dict[str, ctypes.CDLL] = {}
_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


@lru_cache(maxsize=4)
def _build(architecture=None):
    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_attn_cuda", architecture=architecture)


def library(device: torch.device) -> ctypes.CDLL:
    dev = torch.device(device)
    architecture = device_architecture(torch.cuda.get_device_capability(dev))
    if architecture is None:
        raise RuntimeError("inkling_attn_cuda requires a supported CUDA architecture")
    identity = _build(architecture)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, architecture)
    if key not in _LIBRARIES:
        lib = load_shared_library(identity["library"])
        p, i, ll, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
        for fn_name in ("inkling_flash_decode_g3", "inkling_flash_decode_g3_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, i,        # Q, q_is_16
                p,           # CACHE
                p, p, p,     # BT, SEQ, QSL
                p, p, i, p,  # REL, SINK, sink_is_16, BIAS
                p, p, p,     # ML, ACC, OUT
                i, i, i,     # requests, page_size, splits
                i, i,        # stride_qt, stride_qh
                ll, ll, ll,  # stride_cb, stride_ch, stride_cn
                i, i, i,     # stride_bt, stride_rel_t, stride_rel_h
                i, i, i,     # stride_sink_t, stride_ot, stride_oh
                f, i, i, p,  # scale, window, E, stream
            ]
            fn.restype = i
        for fn_name in ("inkling_flash_quest_decode_g3", "inkling_flash_quest_decode_g3_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, i,           # Q, q_is_16
                p,              # CACHE
                p, p, p, p,     # BT, SEL_PAGES, SEQ, QSL
                p, p, i, p,     # REL, SINK, sink_is_16, BIAS
                p, p, p,        # ML, ACC, OUT
                i, i, i, i,     # requests, page_size, splits, budget
                i, i,           # stride_qt, stride_qh
                ll, ll, ll,     # stride_cb, stride_ch, stride_cn
                i, i, i,        # stride_bt, stride_sel_r, stride_sel_h
                i, i,           # stride_rel_t, stride_rel_h
                i, i, i,        # stride_sink_t, stride_ot, stride_oh
                f, i, p,        # scale, E, stream
            ]
            fn.restype = i
        for fn_name in ("inkling_flash_verify_g3", "inkling_flash_verify_g3_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, i,                 # Q, q_is_16
                p,                    # CACHE
                p, p, p, p,           # BT, SEL_PAGES, SEQ, QSL
                p, p, i, p,           # REL, SINK, sink_is_16, BIAS
                p, p, p,              # ML, ACC, OUT
                i, i, i, i, i, i,     # requests, max_v, page_size, splits, is_quest, budget
                i, i,                 # stride_qt, stride_qh
                ll, ll, ll,           # stride_cb, stride_ch, stride_cn
                i, i, i,              # stride_bt, stride_sel_r, stride_sel_h
                i, i,                 # stride_rel_t, stride_rel_h
                i, i, i,              # stride_sink_t, stride_ot, stride_oh
                f, i, i, p,           # scale, window, E, stream
            ]
            fn.restype = i
        for fn_name in ("inkling_quest_score_g3", "inkling_quest_score_g3_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, i,           # Q, q_is_16
                p, p,           # KMIN, KMAX
                p, p, p,        # BT, SEQ, QSL
                p,              # SCORES
                i, i, i, i, i,  # requests, max_v, max_pages, sink_p, local_p
                i, i,           # stride_qt, stride_qh
                ll, ll,         # stride_kb, stride_kh
                i, i, i,        # stride_bt, stride_sc_r, stride_sc_h
                p,              # stream
            ]
            fn.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def _get_scratch(device: torch.device, rows_v: int, splits: int):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    need_ml = rows_v * 24 * splits * 2
    need_acc = rows_v * 24 * splits * 128
    cur = _SCRATCH.get(idx)
    if cur is None or cur[0].numel() < need_ml or cur[1].numel() < need_acc:
        cap_rs = max(rows_v * splits, 512)
        ml = torch.empty(cap_rs * 24 * 2, dtype=torch.float32, device=device)
        acc = torch.empty(cap_rs * 24 * 128, dtype=torch.float32, device=device)
        _SCRATCH[idx] = (ml, acc)
        return ml, acc
    return cur


def pick_splits(requests: int, window: int | None, device: torch.device | None = None) -> int:
    """Pick CUDA-graph-safe fixed split count per (requests, window, architecture)."""
    if device is not None and blackwell.is_gb10(device):
        # GB10 (48 SMs, 24 MiB L2, 273 GB/s): avoid wave quantization at B>=32 (S=4 beats S=1 by 11%!)
        # and lower reduce overhead at B=1 global (S=16 beats S=32 by 14% at 57k!).
        if window and window > 0:
            if requests <= 1:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B1", "32"))
            if requests <= 2:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B2", "8"))
            if requests <= 4:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B4", "4"))
            if requests <= 8:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B8", "4"))
            if requests <= 16:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B16", "1"))
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B32", "4"))
        if requests <= 1:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B1", "16"))
        if requests <= 2:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B2", "16"))
        if requests <= 4:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B4", "8"))
        if requests <= 8:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B8", "8"))
        if requests <= 16:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B16", "1"))
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B32", "4"))
    is_amp = device is not None and blackwell.is_ampere(device)
    small_sm = is_amp or (device is not None and blackwell.is_turing(device))
    ampere_3090 = is_amp and blackwell.sm_count(device) >= 80
    ampere_wide = is_amp and blackwell.sm_count(device) >= 48
    if window and window > 0:
        if ampere_3090:
            # RTX 3090 (sm_86, 82 SMs, 6 MiB L2, 936 GB/s GDDR6X): S=4 at B>=16 beats S=1 by +24%-63%!
            if requests <= 1:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B1", "32"))
            if requests <= 2:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B2", "16"))
            if requests <= 4:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B4", "8"))
            if requests <= 8:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B8", "4"))
            if requests <= 16:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B16", "4"))
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B32", "4"))
        if ampere_wide:
            # RTX 3080 (sm_86, 68 SMs, 5 MiB L2, 760 GB/s GDDR6X): warm CUDA-graph measured splits
            if requests <= 1:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B1", "32"))
            if requests <= 2:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B2", "16"))
            if requests <= 4:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B4", "8"))
            if requests <= 8:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B8", "4"))
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B16", "1"))
        if small_sm:
            if requests <= 1:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B1", "16"))
            if requests <= 2:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B2", "8"))
            if requests <= 4:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B4", "8"))
            if requests <= 8:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B8", "4"))
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B16", "1"))
        if requests <= 1:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B1", "32"))
        if requests <= 2:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B2", "32"))
        if requests <= 4:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B4", "16"))
        if requests <= 8:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B8", "8"))
        if requests <= 16:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B16", "4"))
        return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B32", "4"))
    if ampere_3090:
        # RTX 3090 (82 SMs): B4/B8 S=32 (+25-35% @8k), B16 S=16 (+16%), B32 S=4
        if requests <= 1:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B1", "32"))
        if requests <= 2:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B2", "16"))
        if requests <= 4:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B4", "32"))
        if requests <= 8:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B8", "32"))
        if requests <= 16:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B16", "16"))
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B32", "4"))
    if ampere_wide:
        if requests <= 1:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B1", "32"))
        if requests <= 2:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B2", "16"))
        if requests <= 4:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B4", "8"))
        if requests <= 8:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B8", "4"))
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B16", "4"))
    if small_sm:
        if requests <= 1:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B1", "32"))
        if requests <= 2:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B2", "16"))
        if requests <= 4:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B4", "8"))
        if requests <= 8:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B8", "8"))
        if requests <= 16:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B16", "4"))
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B32", "1"))
    if requests <= 1:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B1", "64"))
    if requests <= 2:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B2", "32"))
    if requests <= 4:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B4", "16"))
    if requests <= 8:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B8", "16"))
    if requests <= 16:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B16", "8"))
    return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B32", "8"))


def pick_verify_splits(requests: int, window: int | None, is_quest: bool, budget: int, device: torch.device) -> int:
    small_sm = blackwell.is_gb10(device) or blackwell.is_ampere(device) or blackwell.is_turing(device)
    if is_quest:
        if small_sm:
            if requests <= 1:
                return 4 if budget <= 64 else 8
            if requests <= 4:
                return 4
            return 1
        if requests <= 1:
            return 8 if budget <= 64 else 16
        if requests <= 2:
            return 8
        if requests <= 8:
            return 4
        return 1
    if window and window > 0:
        if blackwell.is_ampere(device) and blackwell.sm_count(device) >= 48:
            # RTX 3080/3090 (68-82 SMs): SWA verify V=6 wins 1.48x-2.5x at B1=16, B2=16, B4=8
            if requests <= 2:
                return 16
            if requests <= 4:
                return 8
            return 4
        if small_sm:
            if requests <= 1:
                return 8
            if requests <= 4:
                return 4
            return 1
        if requests <= 1:
            return 16
        if requests <= 2:
            return 8
        if requests <= 4:
            return 4
        return 1
    if small_sm:
        if requests <= 1:
            return 16
        if requests <= 4:
            return 8
        return 4
    if requests <= 1:
        return 32
    if requests <= 4:
        return 16
    return 8


def flash_decode_g3(
    q: torch.Tensor,
    rel: torch.Tensor,
    sink: torch.Tensor,
    bias: torch.Tensor,
    cache: torch.Tensor,
    md,
    scale: float,
    window: int | None,
    extent: int,
    splits: int | None = None,
) -> torch.Tensor:
    """Fast G=3, D=128, n_rel=16, PAGE=16 BF16-KV FlashDecoding (zero P table, zero bias SGEMM)."""
    T, H, D = q.shape
    dev = q.device
    requests = md.tiles.shape[0]
    win = int(window or 0)
    S = splits if splits is not None else pick_splits(requests, win, dev)

    is_f16 = cache.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    qin = q if (q.dtype in (target_dt, torch.float32) and q.stride(-1) == 1) else q.float().contiguous()
    relin = rel if (rel.dtype == torch.float32 and rel.stride(-1) == 1) else rel.float().contiguous()
    sinkin = sink if (sink.dtype in (target_dt, torch.float32) and sink.stride(-1) == 1) else sink.float().contiguous()
    biasin = bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.float().contiguous()
    out = torch.empty((T, H, D), dtype=torch.float32, device=dev)
    ml, acc = _get_scratch(dev, requests, S)

    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_flash_decode_g3_f16 if is_f16 else lib.inkling_flash_decode_g3
    code = fn(
        qin.data_ptr(), 1 if qin.dtype == target_dt else 0,
        cache.data_ptr(),
        md.block_table.data_ptr(), md.seq_lens.data_ptr(), md.query_start_loc.data_ptr(),
        relin.data_ptr(), sinkin.data_ptr(), 1 if sinkin.dtype == target_dt else 0,
        biasin.data_ptr(),
        ml.data_ptr(), acc.data_ptr(), out.data_ptr(),
        int(requests), int(cache.shape[2]), int(S),
        int(qin.stride(0)), int(qin.stride(1)),
        int(cache.stride(0)), int(cache.stride(1)), int(cache.stride(2)),
        int(md.block_table.stride(0)), int(relin.stride(0)), int(relin.stride(1)),
        int(sinkin.stride(0)), int(out.stride(0)), int(out.stride(1)),
        float(scale), win, int(extent), stream,
    )
    if code:
        raise RuntimeError(f"inkling_flash_decode_g3 failed with CUDA error {code}")
    return out


def quest_score_g3(
    q: torch.Tensor,
    kmin: torch.Tensor,
    kmax: torch.Tensor,
    md,
    requests: int,
    max_v: int,
    sink_p: int,
    local_p: int,
) -> torch.Tensor:
    """Fast CUDA Quest upper-bound page scorer -> [requests, 8, max_pages] float32."""
    dev = q.device
    bt = md.block_table
    max_pages = bt.shape[1]
    is_f16 = kmin.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    qin = q if (q.dtype in (target_dt, torch.float32) and q.stride(-1) == 1) else q.float().contiguous()
    scores = torch.empty((requests, 8, max_pages), dtype=torch.float32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_quest_score_g3_f16 if is_f16 else lib.inkling_quest_score_g3
    code = fn(
        qin.data_ptr(), 1 if qin.dtype == target_dt else 0,
        kmin.data_ptr(), kmax.data_ptr(),
        bt.data_ptr(), md.seq_lens.data_ptr(), md.query_start_loc.data_ptr(),
        scores.data_ptr(),
        int(requests), int(max_v), int(max_pages), int(sink_p), int(local_p),
        int(qin.stride(0)), int(qin.stride(1)),
        int(kmin.stride(0)), int(kmin.stride(1)),
        int(bt.stride(0)), int(scores.stride(0)), int(scores.stride(1)),
        stream,
    )
    if code:
        raise RuntimeError(f"inkling_quest_score_g3 failed with CUDA error {code}")
    return scores


def flash_quest_decode_g3(
    q: torch.Tensor,
    rel: torch.Tensor,
    sink: torch.Tensor,
    bias: torch.Tensor,
    cache: torch.Tensor,
    sel_pages: torch.Tensor,
    md,
    scale: float,
    extent: int,
    budget: int,
    splits: int | None = None,
) -> torch.Tensor:
    """Fast G=3 CUDA Quest sparse decode over selected BF16/FP16 KV pages."""
    T, H, D = q.shape
    dev = q.device
    requests = md.tiles.shape[0]
    S = splits if splits is not None else pick_verify_splits(requests, None, True, budget, dev)

    is_f16 = cache.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    qin = q if (q.dtype in (target_dt, torch.float32) and q.stride(-1) == 1) else q.float().contiguous()
    relin = rel if (rel.dtype == torch.float32 and rel.stride(-1) == 1) else rel.float().contiguous()
    sinkin = sink if (sink.dtype in (target_dt, torch.float32) and sink.stride(-1) == 1) else sink.float().contiguous()
    biasin = bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.float().contiguous()
    sel = sel_pages if (sel_pages.dtype == torch.int32 and sel_pages.is_contiguous()) else sel_pages.to(torch.int32).contiguous()
    out = torch.empty((T, H, D), dtype=torch.float32, device=dev)
    ml, acc = _get_scratch(dev, requests, S)

    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_flash_quest_decode_g3_f16 if is_f16 else lib.inkling_flash_quest_decode_g3
    code = fn(
        qin.data_ptr(), 1 if qin.dtype == target_dt else 0,
        cache.data_ptr(),
        md.block_table.data_ptr(), sel.data_ptr(), md.seq_lens.data_ptr(), md.query_start_loc.data_ptr(),
        relin.data_ptr(), sinkin.data_ptr(), 1 if sinkin.dtype == target_dt else 0,
        biasin.data_ptr(),
        ml.data_ptr(), acc.data_ptr(), out.data_ptr(),
        int(requests), int(cache.shape[2]), int(S), int(budget),
        int(qin.stride(0)), int(qin.stride(1)),
        int(cache.stride(0)), int(cache.stride(1)), int(cache.stride(2)),
        int(md.block_table.stride(0)), int(sel.stride(0)), int(sel.stride(1)),
        int(relin.stride(0)), int(relin.stride(1)),
        int(sinkin.stride(0)), int(out.stride(0)), int(out.stride(1)),
        float(scale), int(extent), stream,
    )
    if code:
        raise RuntimeError(f"inkling_flash_quest_decode_g3 failed with CUDA error {code}")
    return out


def flash_verify_g3(
    q: torch.Tensor,
    rel: torch.Tensor,
    sink: torch.Tensor,
    bias: torch.Tensor,
    cache: torch.Tensor,
    md,
    scale: float,
    window: int | None,
    extent: int,
    verify_width: int,
    sel_pages: torch.Tensor | None = None,
    budget: int = 0,
    splits: int | None = None,
) -> torch.Tensor:
    """Page-in-SMEM Multi-Query (V=2..8) exact OR Quest-sparse BF16/FP16 FlashVerify."""
    T, H, D = q.shape
    dev = q.device
    requests = md.num_reqs
    win = int(window or 0)
    is_quest = sel_pages is not None and budget > 0
    max_v = 4 if verify_width <= 4 else 8
    S = splits if splits is not None else pick_verify_splits(requests, win, is_quest, budget, dev)

    is_f16 = cache.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    qin = q if (q.dtype in (target_dt, torch.float32) and q.stride(-1) == 1) else q.float().contiguous()
    relin = rel if (rel.dtype == torch.float32 and rel.stride(-1) == 1) else rel.float().contiguous()
    sinkin = sink if (sink.dtype in (target_dt, torch.float32) and sink.stride(-1) == 1) else sink.float().contiguous()
    biasin = bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.float().contiguous()
    sel = (
        sel_pages if (sel_pages.dtype == torch.int32 and sel_pages.is_contiguous()) else sel_pages.to(torch.int32).contiguous()
    ) if is_quest else None
    out = torch.empty((T, H, D), dtype=torch.float32, device=dev)
    ml, acc = _get_scratch(dev, requests * max_v, S)

    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_flash_verify_g3_f16 if is_f16 else lib.inkling_flash_verify_g3
    code = fn(
        qin.data_ptr(), 1 if qin.dtype == target_dt else 0,
        cache.data_ptr(),
        md.block_table.data_ptr(), sel.data_ptr() if is_quest else 0,
        md.seq_lens.data_ptr(), md.query_start_loc.data_ptr(),
        relin.data_ptr(), sinkin.data_ptr(), 1 if sinkin.dtype == target_dt else 0,
        biasin.data_ptr(),
        ml.data_ptr(), acc.data_ptr(), out.data_ptr(),
        int(requests), int(max_v), int(cache.shape[2]), int(S), 1 if is_quest else 0, int(budget),
        int(qin.stride(0)), int(qin.stride(1)),
        int(cache.stride(0)), int(cache.stride(1)), int(cache.stride(2)),
        int(md.block_table.stride(0)), int(sel.stride(0)) if is_quest else 0, int(sel.stride(1)) if is_quest else 0,
        int(relin.stride(0)), int(relin.stride(1)),
        int(sinkin.stride(0)), int(out.stride(0)), int(out.stride(1)),
        float(scale), win, int(extent), stream,
    )
    if code:
        raise RuntimeError(f"inkling_flash_verify_g3 failed with CUDA error {code}")
    return out
