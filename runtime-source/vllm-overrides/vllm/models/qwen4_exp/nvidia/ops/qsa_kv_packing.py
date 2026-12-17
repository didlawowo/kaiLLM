# SPDX-License-Identifier: Apache-2.0
"""Packed main K/V cache for QSA: 4-bit e2m1 values with one fp8-e4m3 scale per 32.

``KAILLM_QWEN4_QSA_KV_PACKING`` picks the layout on top of ``--kv-cache-dtype fp8``
(uint8 storage): ``off`` (default, plain fp8), ``fp4`` (K and V packed) or ``k8v4``
(K stays fp8, V packed). Content of one (token, KV head) cell, D = head_dim:

    off    K fp8 [D]      | V fp8 [D]                                        2 D bytes
    fp4    K e2m1 [D / 2] | V e2m1 [D / 2] | K scales [D / 32] | V [D / 32]  17/16 D
    k8v4   K fp8 [D]      | V e2m1 [D / 2] | V scales [D / 32]               49/32 D

e2m1 magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6; even elements in the low nibble.
The scales sit last so the 4-bit values start right at their K or V base.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from vllm.triton_utils import tl, triton

PACKING_ENV = "KAILLM_QWEN4_QSA_KV_PACKING"
OFF, FP4, K8V4 = "off", "fp4", "k8v4"
SCALE_BLOCK = 32

# Triton reads a module global inside a kernel only when it is constexpr.
_E2M1_MAX = tl.constexpr(6.0)
_FP8_MIN_SUBNORMAL = tl.constexpr(2.0**-9)
_FP8_MAX = tl.constexpr(448.0)
_SCALE_BLOCK = tl.constexpr(SCALE_BLOCK)


def kv_packing_mode() -> str:
    """Requested packing; an unknown value is an error, never a silent fp8."""
    mode = os.environ.get(PACKING_ENV, OFF).strip().lower() or OFF
    if mode not in (OFF, FP4, K8V4):
        raise ValueError(f"{PACKING_ENV}={mode!r}: expected off, fp4 or k8v4")
    return mode


@dataclass(frozen=True)
class PackedKVLayout:
    """Byte offsets inside one (token, KV head) cell; a scale offset is relative
    to its own K or V base, and None means that half is plain fp8."""

    head_dim: int
    content_bytes: int
    value_offset: int
    key_scale_offset: int | None
    value_scale_offset: int | None


def packed_layout(mode: str, head_dim: int) -> PackedKVLayout | None:
    if mode == OFF:
        return None
    if head_dim % SCALE_BLOCK:
        raise ValueError(f"packed QSA K/V needs head_dim divisible by {SCALE_BLOCK}")
    half, scales = head_dim // 2, head_dim // SCALE_BLOCK
    if mode == FP4:
        return PackedKVLayout(
            head_dim, 2 * (half + scales), half, head_dim, half + scales
        )
    if mode == K8V4:
        return PackedKVLayout(
            head_dim, head_dim + half + scales, head_dim, None, half
        )
    raise ValueError(f"unknown QSA K/V packing {mode!r}")


def requested_layout(
    cache_dtype: str, storage_dtype: torch.dtype, head_dim: int
) -> PackedKVLayout | None:
    """Layout of one layer. Packing needs the uint8 storage of --kv-cache-dtype fp8;
    a layer kept in BF16 by --kv-cache-dtype-skip-layers stays BF16."""
    mode = kv_packing_mode()
    if mode != OFF and cache_dtype not in ("fp8", "fp8_e4m3"):
        raise ValueError(f"{PACKING_ENV}={mode} requires --kv-cache-dtype fp8")
    return packed_layout(mode, head_dim) if storage_dtype == torch.uint8 else None


def layout_of_cache(kv_cache: torch.Tensor) -> PackedKVLayout | None:
    """Layout of an allocated cache, read from its content size (head_dim is a
    power of two, so the three uint8 layouts never share a size)."""
    content = kv_cache.shape[-1]
    if kv_cache.dtype != torch.uint8 or content & (content - 1) == 0:
        return None
    for mode, num, den in ((FP4, 17, 16), (K8V4, 49, 32)):
        head_dim, rest = divmod(content * den, num)
        if rest == 0 and head_dim & (head_dim - 1) == 0:
            return packed_layout(mode, head_dim)
    raise ValueError(f"unknown packed QSA K/V content size {content}")


def split_packed(
    kv_cache: torch.Tensor, layout: PackedKVLayout
) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, H, N, C) -> K and V views (B, N, H, ...) starting at their own base."""
    cells = kv_cache.transpose(1, 2)
    return cells, cells[..., layout.value_offset :]


@triton.jit
def _e4m3_byte_to_f32(byte):
    """Positive e4m3 byte to float32: exact, subnormals included."""
    bits = byte.to(tl.int32) << 20
    return bits.to(tl.float32, bitcast=True) * 1.329227995784916e36  # 2**120


@triton.jit
def _e4m3_byte(value):
    """Round a float32 in [0, 448] to the e4m3 byte, nearest even, as torch does."""
    bits = value.to(tl.int32, bitcast=True) - ((127 - 7) << 23)
    normal = (bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20
    # Below 2**-6: the ulp of 2**14 is 2**-9, so the addition rounds at that step.
    subnormal = (value + 16384.0).to(tl.int32, bitcast=True) - 0x46800000
    return tl.where(value < 0.015625, subnormal, normal)


@triton.jit
def _e2m1_code(value):
    magnitude = tl.abs(value)
    code = (
        (magnitude >= 0.25).to(tl.int32)
        + (magnitude >= 0.75).to(tl.int32)
        + (magnitude >= 1.25).to(tl.int32)
        + (magnitude >= 1.75).to(tl.int32)
        + (magnitude >= 2.5).to(tl.int32)
        + (magnitude >= 3.5).to(tl.int32)
        + (magnitude >= 5.0).to(tl.int32)
    )
    return tl.where(value < 0, code | 8, code)


@triton.jit
def _store_packed(row_ptr, cell_ptr, scale_ptr, HEAD_DIM: tl.constexpr):
    """Quantize one BF16 row of HEAD_DIM values into nibbles plus block scales."""
    pairs = tl.arange(0, _SCALE_BLOCK // 2)
    for block in range(HEAD_DIM // _SCALE_BLOCK):
        source = row_ptr + block * _SCALE_BLOCK + 2 * pairs
        low = tl.load(source).to(tl.float32)
        high = tl.load(source + 1).to(tl.float32)
        peak = tl.maximum(tl.max(tl.abs(low), axis=0), tl.max(tl.abs(high), axis=0))
        scale = tl.where(
            peak == 0.0,
            1.0,
            tl.maximum(tl.div_rn(peak, _E2M1_MAX), _FP8_MIN_SUBNORMAL),
        )
        scale_byte = _e4m3_byte(tl.minimum(scale, _FP8_MAX)).to(tl.uint8)
        tl.store(scale_ptr + block, scale_byte)
        scale = _e4m3_byte_to_f32(scale_byte)
        packed = _e2m1_code(tl.div_rn(low, scale)) | (
            _e2m1_code(tl.div_rn(high, scale)) << 4
        )
        tl.store(
            cell_ptr + block * (_SCALE_BLOCK // 2) + pairs, packed.to(tl.uint8)
        )


@triton.jit(do_not_specialize=["num_cache_blocks"])
def _qsa_store_packed_kernel(
    key_ptr,
    value_ptr,
    cache_ptr,
    slot_mapping_ptr,
    inverse_k_scale,
    stride_key_row,
    stride_key_head,
    stride_value_row,
    stride_value_head,
    stride_cache_block,
    stride_cache_token,
    stride_cache_head,
    num_cache_blocks,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    VALUE_OFFSET: tl.constexpr,
    KEY_SCALE_OFFSET: tl.constexpr,
    VALUE_SCALE_OFFSET: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
    block = slot // PAGE_SIZE
    if slot < 0 or block >= num_cache_blocks:
        return
    cell_ptr = (
        cache_ptr
        + block * stride_cache_block
        + (slot % PAGE_SIZE) * stride_cache_token
        + head * stride_cache_head
    )
    key_row = key_ptr + row * stride_key_row + head * stride_key_head
    if KEY_SCALE_OFFSET >= 0:
        _store_packed(key_row, cell_ptr, cell_ptr + KEY_SCALE_OFFSET, HEAD_DIM)
    else:
        dims = tl.arange(0, HEAD_DIM)
        key = tl.load(key_row + dims).to(tl.float32) * inverse_k_scale
        code = _e4m3_byte(tl.minimum(tl.abs(key), _FP8_MAX))
        tl.store(cell_ptr + dims, tl.where(key < 0, code | 0x80, code).to(tl.uint8))
    value_cell = cell_ptr + VALUE_OFFSET
    _store_packed(
        value_ptr + row * stride_value_row + head * stride_value_head,
        value_cell,
        value_cell + VALUE_SCALE_OFFSET,
        HEAD_DIM,
    )


def store_packed_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    layout: PackedKVLayout,
    k_scale: float = 1.0,
) -> None:
    """Write BF16 K/V rows (tokens, KV heads, D) at ``slot_mapping``; rows past the
    mapping are padding and negative slots are skipped."""
    num_rows = slot_mapping.shape[0]
    if not num_rows:
        return
    cells = kv_cache.transpose(1, 2)
    assert key.dtype == value.dtype == torch.bfloat16
    assert kv_cache.dtype == torch.uint8 and cells.shape[3] == layout.content_bytes
    assert key.shape[0] >= num_rows and value.shape[0] >= num_rows
    assert key.shape[1:] == value.shape[1:] == (cells.shape[2], layout.head_dim)
    assert key.stride(2) == value.stride(2) == cells.stride(3) == 1
    assert slot_mapping.stride(0) == 1
    key_scale_offset = layout.key_scale_offset
    _qsa_store_packed_kernel[(num_rows, cells.shape[2])](
        key,
        value,
        cells,
        slot_mapping,
        1.0 / k_scale,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        cells.stride(0),
        cells.stride(1),
        cells.stride(2),
        cells.shape[0],
        PAGE_SIZE=cells.shape[1],
        HEAD_DIM=layout.head_dim,
        VALUE_OFFSET=layout.value_offset,
        KEY_SCALE_OFFSET=-1 if key_scale_offset is None else key_scale_offset,
        VALUE_SCALE_OFFSET=layout.value_scale_offset,
        num_warps=4 if key_scale_offset is None else 1,
    )


def warmup_store_packed_kv(kv_cache: torch.Tensor, layout: PackedKVLayout) -> None:
    """Compile the writer for this cache before the first request needs it."""
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        TritonWarmupTensor,
        triton_scalar_specialization_rep,
    )

    cells = kv_cache.transpose(1, 2)
    num_rows, num_heads, head_dim = 16, cells.shape[2], layout.head_dim
    rows = TritonWarmupTensor(torch.bfloat16, shape=(num_rows, num_heads, head_dim))
    key_scale_offset = layout.key_scale_offset
    _qsa_store_packed_kernel.warmup(
        rows,
        rows,
        TritonWarmupTensor(
            torch.uint8, shape=tuple(cells.shape), strides=tuple(cells.stride())
        ),
        TritonWarmupTensor(torch.int64, shape=(num_rows,)),
        1.0,
        num_heads * head_dim,
        head_dim,
        num_heads * head_dim,
        head_dim,
        cells.stride(0),
        cells.stride(1),
        cells.stride(2),
        triton_scalar_specialization_rep(cells.shape[0]),
        PAGE_SIZE=cells.shape[1],
        HEAD_DIM=head_dim,
        VALUE_OFFSET=layout.value_offset,
        KEY_SCALE_OFFSET=-1 if key_scale_offset is None else key_scale_offset,
        VALUE_SCALE_OFFSET=layout.value_scale_offset,
        num_warps=4 if key_scale_offset is None else 1,
        grid=(num_rows, num_heads),
    )


@triton.jit
def load_packed_tile(
    base_ptr,
    cell_offsets,
    valid,
    SCALE_OFFSET: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Dequantized FP16 tile (BLOCK_N, HEAD_DIM) of the cells at ``cell_offsets``.

    A nibble placed at fp16 bits 15 and 11..9 is its e2m1 value times 2**-14
    (subnormals included), so one exact FP16 product decodes it. Value times
    scale has at most 6 significant bits: the FP16 result is exact too.
    """
    bytes_ = tl.arange(0, HEAD_DIM // 2)
    packed = tl.load(
        base_ptr + cell_offsets[:, None] + bytes_[None, :],
        mask=valid[:, None],
        other=0,
    ).to(tl.uint16)
    low = ((packed & 0x07) << 9) | ((packed & 0x08) << 12)
    high = ((packed & 0x70) << 5) | ((packed & 0x80) << 8)
    tile = tl.reshape(tl.join(low, high), (BLOCK_N, HEAD_DIM))
    tile = tile.to(tl.uint16).to(tl.float16, bitcast=True) * 16384.0
    blocks = tl.arange(0, HEAD_DIM // _SCALE_BLOCK)
    scales = tl.load(
        base_ptr + SCALE_OFFSET + cell_offsets[:, None] + blocks[None, :],
        mask=valid[:, None],
        other=0,
    )
    scales = _e4m3_byte_to_f32(scales).to(tl.float16)
    scales = tl.broadcast_to(
        scales[:, :, None], (BLOCK_N, HEAD_DIM // _SCALE_BLOCK, _SCALE_BLOCK)
    )
    return tile * tl.reshape(scales, (BLOCK_N, HEAD_DIM))


__all__ = [
    "FP4",
    "K8V4",
    "OFF",
    "PACKING_ENV",
    "PackedKVLayout",
    "kv_packing_mode",
    "layout_of_cache",
    "load_packed_tile",
    "packed_layout",
    "requested_layout",
    "split_packed",
    "store_packed_kv",
    "warmup_store_packed_kv",
]
