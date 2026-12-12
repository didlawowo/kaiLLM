# SPDX-License-Identifier: Apache-2.0
"""High-throughput INT8 (per-128-K) & BF16 Tensor Core grouped GEMM for ITQ MoE prefill on sm_120."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


@triton.jit
def dense_moe_i8_blk128_kernel(
    x_ptr,          # int8 [tokens, K]
    xs_ptr,         # float32 [tokens, K // 128]
    w_ptr,          # int8 [E, N, K]
    ws_ptr,         # float32 [E]
    y_ptr,          # float32 [R, N]
    sorted_ids_ptr, # int32 [num_blocks * BLOCK_M]
    expert_ids_ptr, # int32 [num_blocks]
    num_valid_tokens,
    top_k,
    N,
    K,
    stride_xm,
    stride_xsm,
    stride_we,
    stride_wn,
    stride_ym,
    num_m_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_NK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_n_blocks
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_m_blocks - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    expert = tl.load(expert_ids_ptr + pid_m)
    if expert < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_out = tl.load(sorted_ids_ptr + offs_m)
    token_mask = (offs_out >= 0) & (offs_out < num_valid_tokens)
    offs_tok = tl.where(token_mask, offs_out // top_k, 0)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_tok[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
    xs_base = xs_ptr + offs_tok.to(tl.int64) * stride_xsm
    w_ptrs = w_ptr + expert.to(tl.int64) * stride_we + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_k_iters = tl.cdiv(K, BLOCK_K)
    if EVEN_NK:
        for ki in range(0, n_k_iters):
            x_tile = tl.load(x_ptrs, mask=token_mask[:, None], other=0)
            w_tile = tl.load(w_ptrs)
            part = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.int32)
            xs_k = tl.load(xs_base + ki, mask=token_mask, other=0.0)
            acc += part.to(tl.float32) * xs_k[:, None]
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
    else:
        n_mask = offs_n < N
        for ki in range(0, n_k_iters):
            k_mask = (ki * BLOCK_K + offs_k) < K
            x_tile = tl.load(x_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0)
            w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0)
            part = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.int32)
            xs_k = tl.load(xs_base + ki, mask=token_mask, other=0.0)
            acc += part.to(tl.float32) * xs_k[:, None]
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

    ws = tl.load(ws_ptr + expert)
    out = acc * ws

    y_ptrs = y_ptr + offs_out[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
    if EVEN_NK:
        tl.store(y_ptrs, out, mask=token_mask[:, None])
    else:
        tl.store(y_ptrs, out, mask=token_mask[:, None] & (offs_n[None, :] < N))


@triton.jit
def dense_moe_bf16_kernel(
    x_ptr,          # bf16 [tokens, K]
    w_ptr,          # int8 [E, N, K]
    ws_ptr,         # float32 [E]
    y_ptr,          # float32 [R, N]
    sorted_ids_ptr,
    expert_ids_ptr,
    num_valid_tokens,
    top_k,
    N,
    K,
    stride_xm,
    stride_we,
    stride_wn,
    stride_ym,
    num_m_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_NK: tl.constexpr,
    NO_TC: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_n_blocks
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_m_blocks - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    expert = tl.load(expert_ids_ptr + pid_m)
    if expert < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_out = tl.load(sorted_ids_ptr + offs_m)
    token_mask = (offs_out >= 0) & (offs_out < num_valid_tokens)
    offs_tok = tl.where(token_mask, offs_out // top_k, 0)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_tok[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + expert.to(tl.int64) * stride_we + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if EVEN_NK:
        for _ in range(0, K, BLOCK_K):
            if NO_TC:
                x_tile = tl.load(x_ptrs, mask=token_mask[:, None], other=0.0).to(tl.float32)
                w_tile = tl.load(w_ptrs).to(tl.float32)
                acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, input_precision="ieee")
            else:
                x_tile = tl.load(x_ptrs, mask=token_mask[:, None], other=0.0)
                w_tile = tl.load(w_ptrs).to(x_tile.dtype)
                acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, out_dtype=tl.float32)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
    else:
        n_mask = offs_n < N
        for k0 in range(0, K, BLOCK_K):
            k_mask = (k0 + offs_k) < K
            if NO_TC:
                x_tile = tl.load(x_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
                w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0).to(tl.float32)
                acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, input_precision="ieee")
            else:
                x_tile = tl.load(x_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0.0)
                w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0).to(x_tile.dtype)
                acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, out_dtype=tl.float32)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

    ws = tl.load(ws_ptr + expert)
    out = acc * ws

    y_ptrs = y_ptr + offs_out[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
    if EVEN_NK:
        tl.store(y_ptrs, out, mask=token_mask[:, None])
    else:
        tl.store(y_ptrs, out, mask=token_mask[:, None] & (offs_n[None, :] < N))


def _prep_sorted(sorted_token_ids: torch.Tensor, expert_ids: torch.Tensor, block_m: int):
    num_m_blocks = int(expert_ids.numel())
    need = num_m_blocks * block_m
    if sorted_token_ids.numel() < need:
        pad = torch.full((need - sorted_token_ids.numel(),), -1, dtype=sorted_token_ids.dtype, device=sorted_token_ids.device)
        sorted_token_ids = torch.cat([sorted_token_ids, pad])
    return sorted_token_ids.reshape(-1).contiguous(), expert_ids.reshape(-1).contiguous(), num_m_blocks


def moe_dense_i8_blk128(
    x_i8: torch.Tensor,
    x_scale: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    rows: int,
    top_k: int,
    R: int,
    block_m: int = 64,
    block_n: int = 128,
    num_warps: int = 4,
    num_stages: int = 3,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    K = x_i8.shape[1]
    if out is None:
        out = torch.empty((R, rows), device=x_i8.device, dtype=torch.float32)
    sorted_token_ids, expert_ids, num_m_blocks = _prep_sorted(sorted_token_ids, expert_ids, block_m)
    even_nk = (rows % block_n == 0) and (K % 128 == 0)
    grid = (num_m_blocks * triton.cdiv(rows, block_n),)
    dense_moe_i8_blk128_kernel[grid](
        x_i8, x_scale, w_i8, w_scale, out,
        sorted_token_ids, expert_ids,
        R, top_k, rows, K,
        x_i8.stride(0), x_scale.stride(0), w_i8.stride(0), w_i8.stride(1), out.stride(0),
        num_m_blocks,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=128, GROUP_M=8, EVEN_NK=even_nk,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


def moe_dense_cublas_fp16(
    x_fp16: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    rows: int,
    top_k: int,
    R: int,
    block_m: int = 64,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact cuBLAS FP16->FP32 grouped GEMM for ITQ prefill (zero Triton tl.dot -> safe on no-TC GTX 16xx)."""
    from .moe_triton import cublas_fp16_mm_f32
    dev = x_fp16.device
    if out is None:
        out = torch.empty((R, rows), device=dev, dtype=torch.float32)
    if R == 0:
        return out
    sorted_token_ids, expert_ids, num_m_blocks = _prep_sorted(sorted_token_ids, expert_ids, block_m)
    eids_list = expert_ids.tolist()
    # Merge contiguous block runs per active local expert e >= 0
    runs: list[tuple[int, int, int]] = []
    i = 0
    while i < num_m_blocks:
        e = int(eids_list[i])
        if e < 0:
            i += 1
            continue
        j = i + 1
        while j < num_m_blocks and int(eids_list[j]) == e:
            j += 1
        runs.append((e, i * block_m, j * block_m))
        i = j
    if not runs:
        return out
    ws_list = w_scale.float().tolist()
    max_blk = max(b1 - b0 for _, b0, b1 in runs)
    y_scratch = torch.empty((max_blk, rows), dtype=torch.float32, device=dev)
    xc = x_fp16 if (x_fp16.dtype == torch.float16 and x_fp16.is_contiguous()) else x_fp16.to(torch.float16).contiguous()
    for e, b0, b1 in runs:
        raw_slots = sorted_token_ids[b0:b1]
        slots = raw_slots[(raw_slots >= 0) & (raw_slots < R)].long()
        cnt = int(slots.numel())
        if cnt == 0:
            continue
        x_idx = torch.div(slots, top_k, rounding_mode="floor") if top_k > 1 else slots
        x_e = xc.index_select(0, x_idx)
        w_e = w_i8[e].to(torch.float16)
        y_e = y_scratch[:cnt]
        cublas_fp16_mm_f32(x_e, w_e, y_e, alpha=float(ws_list[e]))
        out.index_copy_(0, slots, y_e)
    return out


def moe_dense_fp16_fast(
    x_fp16: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    rows: int,
    top_k: int,
    R: int,
    block_m: int = 64,
    block_n: int = 128,
    block_k: int | None = None,
    num_warps: int = 4,
    num_stages: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP16 grouped GEMM for ITQ prefill: cuBLAS HMMA on RTX 20xx TC, Triton NO_TC IEEE on GTX 16xx (2.55 TF)."""
    from . import blackwell
    dev = x_fp16.device
    no_tc = not blackwell.has_tensor_cores(dev)
    is_turing = blackwell.is_turing(dev)
    cublas_env = os.environ.get("KAILLM_MOE_CUBLAS")
    if cublas_env == "1" or (is_turing and not no_tc and cublas_env != "0"):
        return moe_dense_cublas_fp16(
            x_fp16, w_i8, w_scale, sorted_token_ids, expert_ids,
            rows, top_k, R, block_m=block_m, out=out,
        )
    if block_k is None:
        block_k = 16 if no_tc else (32 if is_turing else 64)
    if num_stages is None:
        num_stages = 2 if (no_tc or is_turing or (blackwell.is_ampere(dev) and blackwell.sm_count(dev) >= 80)) else 3
    return moe_dense_bf16_fast(
        x_fp16, w_i8, w_scale, sorted_token_ids, expert_ids,
        rows, top_k, R, block_m=block_m, block_n=block_n, block_k=block_k,
        num_warps=num_warps, num_stages=num_stages, out=out,
    )


def moe_dense_bf16_fast(
    x_bf16: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    rows: int,
    top_k: int,
    R: int,
    block_m: int = 64,
    block_n: int = 128,
    block_k: int = 64,
    num_warps: int = 4,
    num_stages: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    from . import blackwell
    dev = x_bf16.device
    no_tc = not blackwell.has_tensor_cores(dev)
    is_turing = blackwell.is_turing(dev)
    cublas_env = os.environ.get("KAILLM_MOE_CUBLAS")
    if (no_tc and cublas_env == "1") or (is_turing and not no_tc and cublas_env != "0"):
        return moe_dense_cublas_fp16(
            x_bf16, w_i8, w_scale, sorted_token_ids, expert_ids,
            rows, top_k, R, block_m=block_m, out=out,
        )
    if no_tc:
        block_k = 16
        num_stages = 2
    K = x_bf16.shape[1]
    if num_stages is None:
        num_stages = 2 if (blackwell.is_ampere(x_bf16.device) and blackwell.sm_count(x_bf16.device) >= 80) else 3
    if out is None:
        out = torch.empty((R, rows), device=x_bf16.device, dtype=torch.float32)
    sorted_token_ids, expert_ids, num_m_blocks = _prep_sorted(sorted_token_ids, expert_ids, block_m)
    even_nk = (rows % block_n == 0) and (K % block_k == 0)
    grid = (num_m_blocks * triton.cdiv(rows, block_n),)
    dense_moe_bf16_kernel[grid](
        x_bf16, w_i8, w_scale, out,
        sorted_token_ids, expert_ids,
        R, top_k, rows, K,
        x_bf16.stride(0), w_i8.stride(0), w_i8.stride(1), out.stride(0),
        num_m_blocks,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=8, EVEN_NK=even_nk,
        NO_TC=no_tc,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


@triton.jit
def dense_moe_fp8_blk128_kernel(
    x_ptr,          # float8_e4m3fn [tokens, K]
    xs_ptr,         # float32 [tokens, K // 128]
    w_ptr,          # int8 [E, N, K] (cast to float8e4nv in-register — exact for [-127, 127]!)
    ws_ptr,         # float32 [E]
    y_ptr,          # float32 [R, N]
    sorted_ids_ptr, # int32 [num_blocks * BLOCK_M]
    expert_ids_ptr, # int32 [num_blocks]
    num_valid_tokens,
    top_k,
    N,
    K,
    stride_xm,
    stride_xsm,
    stride_we,
    stride_wn,
    stride_ym,
    num_m_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_NK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_n_blocks
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_m_blocks - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    expert = tl.load(expert_ids_ptr + pid_m)
    if expert < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_out = tl.load(sorted_ids_ptr + offs_m)
    token_mask = (offs_out >= 0) & (offs_out < num_valid_tokens)
    offs_tok = tl.where(token_mask, offs_out // top_k, 0)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_tok[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
    xs_base = xs_ptr + offs_tok.to(tl.int64) * stride_xsm
    w_ptrs = w_ptr + expert.to(tl.int64) * stride_we + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_k_iters = tl.cdiv(K, BLOCK_K)
    if EVEN_NK:
        for ki in range(0, n_k_iters):
            x_tile = tl.load(x_ptrs, mask=token_mask[:, None], other=0.0)
            w_tile = tl.load(w_ptrs).to(tl.float16).to(tl.float8e4nv)
            part = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
            xs_k = tl.load(xs_base + ki, mask=token_mask, other=0.0)
            acc += part * xs_k[:, None]
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
    else:
        n_mask = offs_n < N
        for ki in range(0, n_k_iters):
            k_mask = (ki * BLOCK_K + offs_k) < K
            x_tile = tl.load(x_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0.0)
            w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0).to(tl.float16).to(tl.float8e4nv)
            part = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
            xs_k = tl.load(xs_base + ki, mask=token_mask, other=0.0)
            acc += part * xs_k[:, None]
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

    ws = tl.load(ws_ptr + expert)
    out = acc * ws

    y_ptrs = y_ptr + offs_out[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
    if EVEN_NK:
        tl.store(y_ptrs, out, mask=token_mask[:, None])
    else:
        tl.store(y_ptrs, out, mask=token_mask[:, None] & (offs_n[None, :] < N))


def moe_dense_fp8_blk128(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    rows: int,
    top_k: int,
    R: int,
    block_m: int = 64,
    block_n: int = 128,
    num_warps: int = 4,
    num_stages: int = 3,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hopper/Blackwell FP8-E4M3 per-128-K Tensor-Core grouped GEMM for Hadamard-rotated ITQ MoE."""
    K = x_fp8.shape[1]
    if out is None:
        out = torch.empty((R, rows), device=x_fp8.device, dtype=torch.float32)
    sorted_token_ids, expert_ids, num_m_blocks = _prep_sorted(sorted_token_ids, expert_ids, block_m)
    even_nk = (rows % block_n == 0) and (K % 128 == 0)
    grid = (num_m_blocks * triton.cdiv(rows, block_n),)
    dense_moe_fp8_blk128_kernel[grid](
        x_fp8, x_scale, w_i8, w_scale, out,
        sorted_token_ids, expert_ids,
        R, top_k, rows, K,
        x_fp8.stride(0), x_scale.stride(0), w_i8.stride(0), w_i8.stride(1), out.stride(0),
        num_m_blocks,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=128, GROUP_M=8, EVEN_NK=even_nk,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


@triton.jit
def dense_moe_i8_row_kernel(
    x_ptr,          # int8 [tokens, K] (already FWHT256-rotated -> outlier-free!)
    xs_ptr,         # float32 [tokens]
    w_ptr,          # int8 [E, N, K]
    ws_ptr,         # float32 [E]
    y_ptr,          # float32 [R, N]
    sorted_ids_ptr, # int32 [num_blocks * BLOCK_M]
    expert_ids_ptr, # int32 [num_blocks]
    num_valid_tokens,
    top_k,
    N,
    K,
    stride_xm,
    stride_we,
    stride_wn,
    stride_ym,
    num_m_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_NK: tl.constexpr,
):
    """Pure INT8xINT8->INT32 inner-loop Tensor Core GEMM (zero per-K rescaling) for FWHT-rotated ITQ MoE."""
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_n_blocks
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_m_blocks - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    expert = tl.load(expert_ids_ptr + pid_m)
    if expert < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_out = tl.load(sorted_ids_ptr + offs_m)
    token_mask = (offs_out >= 0) & (offs_out < num_valid_tokens)
    offs_tok = tl.where(token_mask, offs_out // top_k, 0)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_tok[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + expert.to(tl.int64) * stride_we + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    n_k_iters = tl.cdiv(K, BLOCK_K)
    if EVEN_NK:
        for _ in range(0, n_k_iters):
            x_tile = tl.load(x_ptrs, mask=token_mask[:, None], other=0)
            w_tile = tl.load(w_ptrs)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, out_dtype=tl.int32)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
    else:
        n_mask = offs_n < N
        for ki in range(0, n_k_iters):
            k_mask = (ki * BLOCK_K + offs_k) < K
            x_tile = tl.load(x_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0)
            w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, out_dtype=tl.int32)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

    xs = tl.load(xs_ptr + offs_tok, mask=token_mask, other=0.0)
    ws = tl.load(ws_ptr + expert)
    out = acc.to(tl.float32) * (xs[:, None] * ws)

    y_ptrs = y_ptr + offs_out[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
    if EVEN_NK:
        tl.store(y_ptrs, out, mask=token_mask[:, None])
    else:
        tl.store(y_ptrs, out, mask=token_mask[:, None] & (offs_n[None, :] < N))


def moe_dense_i8_row(
    x_i8: torch.Tensor,
    x_scale: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    rows: int,
    top_k: int,
    R: int,
    block_m: int = 64,
    block_n: int = 128,
    num_warps: int = 4,
    num_stages: int = 3,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ampere/Hopper/Blackwell pure per-row INT8 Tensor-Core grouped GEMM for FWHT-rotated ITQ MoE."""
    K = x_i8.shape[1]
    if out is None:
        out = torch.empty((R, rows), device=x_i8.device, dtype=torch.float32)
    sorted_token_ids, expert_ids, num_m_blocks = _prep_sorted(sorted_token_ids, expert_ids, block_m)
    even_nk = (rows % block_n == 0) and (K % 128 == 0)
    grid = (num_m_blocks * triton.cdiv(rows, block_n),)
    dense_moe_i8_row_kernel[grid](
        x_i8, x_scale, w_i8, w_scale, out,
        sorted_token_ids, expert_ids,
        R, top_k, rows, K,
        x_i8.stride(0), w_i8.stride(0), w_i8.stride(1), out.stride(0),
        num_m_blocks,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=128, GROUP_M=8, EVEN_NK=even_nk,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


@triton.jit
def dense_moe_fp8_row_kernel(
    x_ptr,          # float8_e4m3fn [tokens, K] (already FWHT256-rotated -> outlier-free!)
    xs_ptr,         # float32 [tokens]
    w_ptr,          # int8 [E, N, K]
    ws_ptr,         # float32 [E]
    y_ptr,          # float32 [R, N]
    sorted_ids_ptr, # int32 [num_blocks * BLOCK_M]
    expert_ids_ptr, # int32 [num_blocks]
    num_valid_tokens,
    top_k,
    N,
    K,
    stride_xm,
    stride_we,
    stride_wn,
    stride_ym,
    num_m_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_NK: tl.constexpr,
):
    """Pure FP8xFP8->FP32 inner-loop Tensor Core GEMM (zero per-K rescaling) for FWHT-rotated ITQ MoE."""
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_n_blocks
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_m_blocks - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    expert = tl.load(expert_ids_ptr + pid_m)
    if expert < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_out = tl.load(sorted_ids_ptr + offs_m)
    token_mask = (offs_out >= 0) & (offs_out < num_valid_tokens)
    offs_tok = tl.where(token_mask, offs_out // top_k, 0)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_tok[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + expert.to(tl.int64) * stride_we + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_k_iters = tl.cdiv(K, BLOCK_K)
    if EVEN_NK:
        for _ in range(0, n_k_iters):
            x_tile = tl.load(x_ptrs, mask=token_mask[:, None], other=0.0)
            w_tile = tl.load(w_ptrs).to(tl.float16).to(tl.float8e4nv)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, out_dtype=tl.float32)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
    else:
        n_mask = offs_n < N
        for ki in range(0, n_k_iters):
            k_mask = (ki * BLOCK_K + offs_k) < K
            x_tile = tl.load(x_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0.0)
            w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0).to(tl.float16).to(tl.float8e4nv)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, out_dtype=tl.float32)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

    xs = tl.load(xs_ptr + offs_tok, mask=token_mask, other=0.0)
    ws = tl.load(ws_ptr + expert)
    out = acc * (xs[:, None] * ws)

    y_ptrs = y_ptr + offs_out[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
    if EVEN_NK:
        tl.store(y_ptrs, out, mask=token_mask[:, None])
    else:
        tl.store(y_ptrs, out, mask=token_mask[:, None] & (offs_n[None, :] < N))


def moe_dense_fp8_row(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    rows: int,
    top_k: int,
    R: int,
    block_m: int = 64,
    block_n: int = 128,
    num_warps: int = 4,
    num_stages: int = 3,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hopper/Blackwell pure per-row FP8-E4M3 Tensor-Core grouped GEMM for FWHT-rotated ITQ MoE."""
    K = x_fp8.shape[1]
    if out is None:
        out = torch.empty((R, rows), device=x_fp8.device, dtype=torch.float32)
    sorted_token_ids, expert_ids, num_m_blocks = _prep_sorted(sorted_token_ids, expert_ids, block_m)
    even_nk = (rows % block_n == 0) and (K % 128 == 0)
    grid = (num_m_blocks * triton.cdiv(rows, block_n),)
    dense_moe_fp8_row_kernel[grid](
        x_fp8, x_scale, w_i8, w_scale, out,
        sorted_token_ids, expert_ids,
        R, top_k, rows, K,
        x_fp8.stride(0), w_i8.stride(0), w_i8.stride(1), out.stride(0),
        num_m_blocks,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=128, GROUP_M=8, EVEN_NK=even_nk,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out
