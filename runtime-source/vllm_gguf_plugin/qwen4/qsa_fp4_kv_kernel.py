"""Noyaux Triton pour le cache KV 4 bits e2m1 de Qwen4-Exp.

Ces noyaux sont écrits pour sm86. Comme dans le modèle `_maybe_dequant` du
dépôt, le cache est manipulé comme des octets bruts (`uint8`) et les nibbles
e2m1 sont dépaquetés dans le noyau. Triton n'expose pas de pointeur fp8 sous
sm86, donc les échelles fp8-e4m3 sont également stockées en octets bruts.

Forme attendue :
- packed : (..., 2, têtes, tête_dim // 2), dtype uint8
- scales : (..., 2, têtes, tête_dim // 32), dtype uint8 contenant des octets
  fp8-e4m3
- kv_bf16 : (..., 2, têtes, tête_dim), dtype bfloat16
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


BLOCK_SIZE = 32
E2M1_MAX = 6.0
FP8_E4M3_MIN_SUBNORMAL = 2.0 ** -9
FP8_E4M3_MAX = 448.0


@triton.jit
def _decode_e2m1_abs_code_to_f16(abs_code: tl.tensor) -> tl.tensor:
    """Décode un code absolu e2m1 en float16."""
    value = tl.where(abs_code == 0, 0.0,
            tl.where(abs_code == 1, 0.5,
            tl.where(abs_code == 2, 1.0,
            tl.where(abs_code == 3, 1.5,
            tl.where(abs_code == 4, 2.0,
            tl.where(abs_code == 5, 3.0,
            tl.where(abs_code == 6, 4.0, 6.0)))))))
    return value.to(tl.float16)


@triton.jit
def _decode_e2m1_nibbles_to_f16(packed: tl.tensor):
    """Décode deux nibbles e2m1 contenus dans un octet en deux float16."""
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F

    sign_low = (low & 0x08) != 0
    sign_high = (high & 0x08) != 0

    abs_low = low & 0x07
    abs_high = high & 0x07

    val_low = _decode_e2m1_abs_code_to_f16(abs_low)
    val_high = _decode_e2m1_abs_code_to_f16(abs_high)

    val_low = tl.where(sign_low, -val_low, val_low)
    val_high = tl.where(sign_high, -val_high, val_high)

    return val_low, val_high


@triton.jit
def _decode_fp8_e4m3_byte(scale_byte: tl.tensor) -> tl.tensor:
    """Décode un octet fp8-e4m3 en float32.

    Format E4M3, biais 7, sans inf. Ce décodage est suffisant pour les
    échelles positives produites par `store`.
    """
    sign = (scale_byte & 0x80) != 0
    exponent = (scale_byte >> 3) & 0x0F
    mantissa = scale_byte & 0x07

    exponent_f = exponent.to(tl.float32)
    mantissa_f = mantissa.to(tl.float32)

    normal = exponent != 0
    normal_value = (1.0 + mantissa_f / 8.0) * tl.exp2(exponent_f - 7.0)
    subnormal_value = (mantissa_f / 8.0) * tl.exp2(-6.0)

    value = tl.where(normal, normal_value, subnormal_value)
    return tl.where(sign, -value, value)


@triton.jit
def _encode_fp8_e4m3_byte(value: tl.tensor) -> tl.tensor:
    """Encode une échelle positive en octet fp8-e4m3.

    L'encodage est volontairement simple : clamp à 448, recherche de
    l'exposant par log2, puis construction des bits E4M3. Il n'est pas censé
    remplacer une instruction hardware fp8, mais reste compatible sm86.

    Toute valeur strictement positive est forcée à l'octet minimal non nul pour
    éviter une incohérence entre `store` et `load_dequant`.
    """
    value = tl.maximum(value, 0.0)
    value = tl.minimum(value, FP8_E4M3_MAX)

    is_zero = value == 0.0
    safe_value = tl.where(is_zero, 1.0, value)

    exponent = tl.floor(tl.log2(safe_value)).to(tl.int32)
    exponent = tl.maximum(exponent, -9)
    exponent = tl.minimum(exponent, 8)

    normal = exponent >= -6
    biased_exponent = exponent + 7
    biased_exponent = tl.where(normal, biased_exponent, 0)

    if normal:
        mantissa = tl.floor(
            (safe_value / tl.exp2(exponent.to(tl.float32)) - 1.0) * 8.0
        ).to(tl.int32)
    else:
        mantissa = tl.floor(safe_value * 512.0).to(tl.int32)

    mantissa = tl.maximum(mantissa, 0)
    mantissa = tl.minimum(mantissa, 7)

    byte = (biased_exponent << 3) | mantissa
    byte = tl.where((value > 0.0) & (byte == 0), 1, byte)
    return tl.where(is_zero, 0, byte).to(tl.uint8)


@triton.jit
def _encode_e2m1(value: tl.tensor) -> tl.tensor:
    """Encode une valeur flottante en nibble e2m1."""
    sign = value < 0
    abs_value = tl.abs(value)
    abs_value = tl.minimum(abs_value, E2M1_MAX)

    code = tl.zeros_like(abs_value, dtype=tl.int32)
    code = tl.where(abs_value >= 0.25, 1, code)
    code = tl.where(abs_value >= 0.75, 2, code)
    code = tl.where(abs_value >= 1.25, 3, code)
    code = tl.where(abs_value >= 1.75, 4, code)
    code = tl.where(abs_value >= 2.5, 5, code)
    code = tl.where(abs_value >= 3.5, 6, code)
    code = tl.where(abs_value >= 5.0, 7, code)

    code = tl.where(sign, code | 0x08, code)
    return code.to(tl.uint8)


@triton.jit
def store(
    kv_ptr,
    packed_ptr,
    scales_ptr,
    num_tokens,
    num_heads,
    head_dim,
    BLOCK: tl.constexpr,
):
    """Quantifie K/V en e2m1 et écrit les échelles fp8-e4m3.

    Les pointeurs sont des uint8 pour packed/scales, et bf16 pour kv_ptr.
    """
    token = tl.program_id(0)
    kv = tl.program_id(1)
    head = tl.program_id(2)

    if token >= num_tokens or kv >= 2 or head >= num_heads:
        return

    half_head_dim = head_dim // 2
    num_blocks = head_dim // BLOCK

    kv_base = (
        token * 2 * num_heads * head_dim
        + kv * num_heads * head_dim
        + head * head_dim
    )
    packed_base = (
        token * 2 * num_heads * half_head_dim
        + kv * num_heads * half_head_dim
        + head * half_head_dim
    )
    scales_base = (
        token * 2 * num_heads * num_blocks
        + kv * num_heads * num_blocks
    )

    byte_offs = tl.arange(0, BLOCK // 2)

    for block in range(num_blocks):
        low_src = kv_base + block * BLOCK + 2 * byte_offs
        high_src = low_src + 1

        low = tl.load(kv_ptr + low_src).to(tl.float32)
        high = tl.load(kv_ptr + high_src).to(tl.float32)

        amax = tl.maximum(
            tl.max(tl.abs(low), axis=0),
            tl.max(tl.abs(high), axis=0),
        )

        scale = tl.where(
            amax == 0.0,
            1.0,
            tl.maximum(amax / E2M1_MAX, FP8_E4M3_MIN_SUBNORMAL),
        )
        scale = tl.minimum(scale, FP8_E4M3_MAX)

        scale_byte = _encode_fp8_e4m3_byte(scale)
        tl.store(scales_ptr + scales_base + block, scale_byte)

        scale_f = _decode_fp8_e4m3_byte(scale_byte)
        scale_f = tl.where(
            scale_f == 0.0,
            FP8_E4M3_MIN_SUBNORMAL,
            scale_f,
        )

        low_code = _encode_e2m1(low / scale_f)
        high_code = _encode_e2m1(high / scale_f)

        packed = (
            low_code.to(tl.int32)
            | (high_code.to(tl.int32) << 4)
        ).to(tl.uint8)

        tl.store(
            packed_ptr + packed_base + block * (BLOCK // 2) + byte_offs,
            packed,
        )


@triton.jit
def load_dequant(
    packed_ptr,
    scales_ptr,
    out_ptr,
    num_tokens,
    num_heads,
    head_dim,
    BLOCK: tl.constexpr,
):
    """Dépaquette les nibbles e2m1 et applique l'échelle fp8-e4m3.

    Sortie en float16, comme attendu par le chemin QSA.
    """
    token = tl.program_id(0)
    kv = tl.program_id(1)
    head = tl.program_id(2)

    if token >= num_tokens or kv >= 2 or head >= num_heads:
        return

    half_head_dim = head_dim // 2
    num_blocks = head_dim // BLOCK

    packed_base = (
        token * 2 * num_heads * half_head_dim
        + kv * num_heads * half_head_dim
        + head * half_head_dim
    )
    scales_base = (
        token * 2 * num_heads * num_blocks
        + kv * num_heads * num_blocks
    )
    out_base = (
        token * 2 * num_heads * head_dim
        + kv * num_heads * head_dim
        + head * head_dim
    )

    byte_offs = tl.arange(0, BLOCK // 2)

    for block in range(num_blocks):
        packed = tl.load(
            packed_ptr + packed_base + block * (BLOCK // 2) + byte_offs
        )
        scale_byte = tl.load(scales_ptr + scales_base + block)
        scale = _decode_fp8_e4m3_byte(scale_byte).to(tl.float16)

        low, high = _decode_e2m1_nibbles_to_f16(packed)

        low = low * scale
        high = high * scale

        out_low = out_base + block * BLOCK + 2 * byte_offs
        out_high = out_low + 1

        tl.store(out_ptr + out_low, low)
        tl.store(out_ptr + out_high, high)


def store_reference_compatible(
    kv_bf16: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
) -> None:
    """Lance le noyau `store` sur un GPU CUDA.

    Cette fonction n'est pas exécutée par les tests CPU ; elle sert de point
    d'entrée stable pour le script de parité GPU.
    """
    if kv_bf16.device.type != "cuda":
        raise ValueError(
            "store_reference_compatible attend un tenseur CUDA ; "
            "déplacer kv_bf16 sur GPU avant d'appeler le noyau"
        )

    num_tokens = int(kv_bf16.shape[0])
    num_heads = int(kv_bf16.shape[-2])
    head_dim = int(kv_bf16.shape[-1])

    grid = (num_tokens, 2, num_heads)
    store[grid](
        kv_bf16,
        packed,
        scales,
        num_tokens,
        num_heads,
        head_dim,
        BLOCK=BLOCK_SIZE,
    )


def load_dequant_reference_compatible(
    packed: torch.Tensor,
    scales: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Lance le noyau `load_dequant` sur un GPU CUDA."""
    if packed.device.type != "cuda":
        raise ValueError(
            "load_dequant_reference_compatible attend un cache packé CUDA ; "
            "déplacer packed et scales sur GPU avant d'appeler le noyau"
        )

    num_tokens = int(packed.shape[0])
    num_heads = int(packed.shape[-2])
    head_dim = int(packed.shape[-1]) * 2

    grid = (num_tokens, 2, num_heads)
    load_dequant[grid](
        packed,
        scales,
        out,
        num_tokens,
        num_heads,
        head_dim,
        BLOCK=BLOCK_SIZE,
    )
>>>>>>> REMPLACE
