"""Cache KV 4 bits e2m1 pour l'attention QSA de Qwen4-Exp.

Ce module est une référence hôte CPU, sans dépendance à vLLM ni au GPU.

Format décrit :
- K et V sont empilés dans un tenseur de forme (..., 2, têtes, tête_dim),
  où la dimension -3 vaut 2 pour distinguer K et V.
- Chaque valeur K/V est encodée en e2m1 4 bits.
- Deux valeurs e2m1 tiennent dans un octet : nibble bas pour l'élément pair,
  nibble haut pour l'élément impair.
- Une échelle fp8-e4m3 est stockée par bloc de 32 éléments le long de la
  dernière dimension, pour chaque K/V et chaque tête. Le découpage en blocs
  est identique pour toutes les têtes.

La borne d'erreur annoncée est volontairement prudente : avec une échelle de
bloc choisie comme max(abs(bloc)) / 6, l'erreur absolue d'un bloc ne dépasse
pas l'échelle de bloc, soit 1/6 du maximum absolu du bloc avant arrondi de
l'échelle. L'arrondi fp8 de l'échelle et l'arrondi e2m1 peuvent augmenter
légèrement cette erreur sur des blocs dégénérés ; la borne 0.25 laisse une
marge suffisante pour la validation CPU.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch


BLOCK_SIZE = 32
E2M1_MAX = 6.0
MAX_RELATIVE_ERROR = 0.25
GIB = 1024 * 1024 * 1024

# Table e2m1 standard : signe 1 bit, exposant 2 bits, mantisse 1 bit.
# Les valeurs absolues sont 0, 1/2, 1, 3/2, 2, 3, 4, 6.
E2M1_ABS_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_DECODER = torch.tensor(E2M1_ABS_VALUES, dtype=torch.float32)

# Seuils d'arrondi au plus proche pour la partie positive de e2m1.
# Chaque seuil est le milieu entre deux valeurs consécutives de
# E2M1_ABS_VALUES.
E2M1_UPPER_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

# Le dépôt utilise torch.float8_e4m3fn pour les caches fp8. On garde un repli
# float32 uniquement pour permettre l'import dans un environnement torch très
# ancien ; le format décrit reste fp8-e4m3 quand le dtype est disponible.
SCALE_DTYPE = getattr(torch, "float8_e4m3fn", torch.float32)

# Plus petit sous-normal positif du format fp8-e4m3. Cette constante vient du
# format décrit, pas d'un calcul de test.
FP8_E4M3_MIN_SUBNORMAL = 2.0 ** -9
FP8_E4M3_MAX = 448.0


def _check_head_dim(head_dim: int) -> None:
    if head_dim % BLOCK_SIZE != 0:
        raise ValueError(
            "la dernière dimension doit être un multiple de 32 ; "
            "tronquer ou compléter la dimension head_dim pour respecter "
            "le découpage par blocs"
        )


def _check_kv_shape(kv_bf16: torch.Tensor) -> Tuple[int, int]:
    if kv_bf16.ndim < 3:
        raise ValueError(
            "forme attendue (..., 2, têtes, tête_dim) ; "
            "empiler K et V sur la dimension -3 avant pack"
        )
    if kv_bf16.shape[-3] != 2:
        raise ValueError(
            "la dimension -3 doit valoir 2 pour K et V ; "
            "empiler K et V sur la dimension -3 avant pack"
        )

    head_dim = int(kv_bf16.shape[-1])
    _check_head_dim(head_dim)
    num_heads = int(kv_bf16.shape[-2])
    return num_heads, head_dim


def _check_dtype(kv_bf16: torch.Tensor) -> None:
    if kv_bf16.dtype != torch.bfloat16:
        raise ValueError(
            "dtype attendu torch.bfloat16 ; "
            "convertir le tenseur kv_bf16 en torch.bfloat16 avant pack"
        )


def _encode_e2m1(values: torch.Tensor) -> torch.Tensor:
    """Encode des flottants en nibbles e2m1.

    Les nibbles sont des uint8 : bit 3 signe, bits 0..2 valeur absolue.
    """
    sign = values < 0
    abs_values = torch.abs(values)
    abs_values = torch.clamp(abs_values, min=0.0, max=E2M1_MAX)

    code = torch.zeros_like(abs_values, dtype=torch.uint8)
    for threshold, code_value in zip(E2M1_UPPER_THRESHOLDS, range(1, 8)):
        replacement = torch.tensor(
            code_value,
            dtype=torch.uint8,
            device=values.device,
        )
        code = torch.where(abs_values >= threshold, replacement, code)

    code = torch.where(sign, code | 0x08, code)
    return code


def _decode_e2m1(nibbles: torch.Tensor) -> torch.Tensor:
    """Décode des nibbles e2m1 en float32."""
    sign = (nibbles & 0x08) != 0
    abs_code = nibbles & 0x07
    values = E2M1_DECODER.to(
        device=nibbles.device,
        dtype=torch.float32,
    )[abs_code.long()]
    return torch.where(sign, -values, values)


def _expand_scales(scales: torch.Tensor) -> torch.Tensor:
    """Répète chaque échelle sur BLOCK_SIZE éléments."""
    return scales.repeat_interleave(BLOCK_SIZE, dim=-1)


def pack(kv_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantifie un cache KV bf16 en e2m1 + échelles fp8-e4m3.

    Entrée :
        kv_bf16 : torch.Tensor, dtype torch.bfloat16,
                  forme (..., 2, têtes, tête_dim), tête_dim multiple de 32.

    Sortie :
        packed : torch.Tensor uint8, forme (..., 2, têtes, tête_dim // 2)
        scales : torch.Tensor dtype SCALE_DTYPE,
                 forme (..., 2, têtes, tête_dim // 32)
    """
    _check_dtype(kv_bf16)
    _check_kv_shape(kv_bf16)

    if kv_bf16.device.type != "cpu":
        raise ValueError(
            "pack est une référence hôte CPU ; "
            "déplacer kv_bf16 sur CPU avant d'appeler pack"
        )

    values = kv_bf16.to(torch.float32)
    head_dim = values.shape[-1]
    num_blocks = head_dim // BLOCK_SIZE

    # max(abs()) par bloc de 32 le long de la dernière dimension.
    blocked = values.reshape(values.shape[:-1] + (num_blocks, BLOCK_SIZE))
    amax = torch.max(torch.abs(blocked), dim=-1).values

    # Une échelle nulle rendrait la déquantification impossible. Pour un bloc
    # non nul, on borne l'échelle au plus petit sous-normal fp8-e4m3 afin que
    # l'octet stocké reste décodable par la référence et par le noyau.
    min_scale = torch.tensor(
        FP8_E4M3_MIN_SUBNORMAL,
        dtype=torch.float32,
        device=values.device,
    )
    scale = torch.where(
        amax == 0,
        torch.ones_like(amax),
        torch.maximum(amax / E2M1_MAX, min_scale),
    )
    scale = torch.clamp(scale, min=0.0, max=FP8_E4M3_MAX)

    # Les échelles sont stockées en fp8-e4m3. Si le dtype fp8 n'est pas
    # disponible dans cette version de torch, le repli float32 conserve la
    # sémantique de la référence hôte.
    scales = scale.to(SCALE_DTYPE)

    # Sécurité contre un arrondi fp8 qui produirait zéro pour un bloc non nul.
    if SCALE_DTYPE is not torch.float32:
        min_scale_storage = torch.tensor(
            FP8_E4M3_MIN_SUBNORMAL,
            dtype=SCALE_DTYPE,
            device=values.device,
        )
        scales = torch.where(
            (scale > 0) & (scales == 0),
            min_scale_storage,
            scales,
        )

    scale_for_quant = scales.to(torch.float32)
    scale_for_quant = torch.where(
        scale_for_quant == 0,
        min_scale,
        scale_for_quant,
    )
    scale_for_quant = scale_for_quant.repeat_interleave(BLOCK_SIZE, dim=-1)

    normalized = values / scale_for_quant
    nibbles = _encode_e2m1(normalized)

    low = nibbles[..., 0::2]
    high = nibbles[..., 1::2]
    packed = low | (high << 4)

    return packed.to(torch.uint8), scales


def unpack(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Déquantifie un cache KV e2m1 + échelles fp8-e4m3 en bf16.

    Entrées :
        packed : torch.Tensor uint8, forme (..., 2, têtes, tête_dim // 2)
        scales : torch.Tensor dtype SCALE_DTYPE,
                 forme (..., 2, têtes, tête_dim // 32)

    Sortie :
        torch.Tensor dtype torch.bfloat16, forme (..., 2, têtes, tête_dim)
    """
    if packed.dtype != torch.uint8:
        raise ValueError(
            "dtype attendu torch.uint8 pour packed ; "
            "convertir le cache packé en torch.uint8 avant unpack"
        )
    if packed.ndim < 3:
        raise ValueError(
            "forme attendue (..., 2, têtes, tête_dim // 2) ; "
            "vérifier la forme du cache packé"
        )
    if packed.shape[-3] != 2:
        raise ValueError(
            "la dimension -3 doit valoir 2 pour K et V ; "
            "vérifier la forme du cache packé"
        )

    half_head_dim = int(packed.shape[-1])
    head_dim = half_head_dim * 2
    _check_head_dim(head_dim)

    if scales.ndim != packed.ndim:
        raise ValueError(
            "forme des échelles incompatible avec packed ; "
            "les échelles doivent avoir la même forme que packed sauf la "
            "dernière dimension divisée par 32"
        )
    if scales.shape[:-1] != packed.shape[:-1]:
        raise ValueError(
            "forme des échelles incompatible avec packed ; "
            "les échelles doivent avoir la même forme que packed sauf la "
            "dernière dimension divisée par 32"
        )
    if scales.shape[-1] != head_dim // BLOCK_SIZE:
        raise ValueError(
            "nombre d'échelles incohérent ; "
            "il doit y avoir une échelle fp8-e4m3 par bloc de 32 éléments"
        )

    if packed.device.type != "cpu":
        raise ValueError(
            "unpack est une référence hôte CPU ; "
            "déplacer packed et scales sur CPU avant d'appeler unpack"
        )

    low = packed & 0x0F
    high = (packed >> 4) & 0x0F

    nibbles = torch.empty(
        packed.shape[:-1] + (head_dim,),
        dtype=torch.uint8,
        device=packed.device,
    )
    nibbles[..., 0::2] = low
    nibbles[..., 1::2] = high

    values = _decode_e2m1(nibbles)
    scale = scales.to(torch.float32)
    scale = _expand_scales(scale)

    reconstructed = values * scale
    return reconstructed.to(torch.bfloat16)


def bytes_per_token(num_heads: int, head_dim: int) -> int:
    """Retourne le nombre d'octets de cache KV pour un jeton.

    Données :
        K et V, 4 bits par valeur, deux valeurs par octet :
        2 * num_heads * head_dim / 2 = num_heads * head_dim octets.

    Échelles :
        une échelle fp8-e4m3 par bloc de 32 éléments, par K/V et par tête :
        2 * num_heads * (head_dim // 32) octets.
    """
    if num_heads <= 0:
        raise ValueError(
            "num_heads doit être strictement positif ; "
            "vérifier le nombre de têtes KV du modèle"
        )
    _check_head_dim(head_dim)

    data_bytes = num_heads * head_dim
    scale_bytes = 2 * num_heads * (head_dim // BLOCK_SIZE)
    return data_bytes + scale_bytes


def tokens_in_gib(num_heads: int, head_dim: int, gib: float = 1.0) -> int:
    """Retourne le nombre de jetons tenant dans une capacité en GiB."""
    if gib <= 0:
        raise ValueError(
            "gib doit être strictement positif ; "
            "passer une capacité positive en GiB"
        )

    bpt = bytes_per_token(num_heads, head_dim)
    if bpt <= 0:
        raise ValueError(
            "le nombre d'octets par jeton doit être strictement positif ; "
            "vérifier num_heads et head_dim"
        )

    capacity_bytes = int(math.floor(gib * GIB))
    return capacity_bytes // bpt


def _blockwise_relative_errors(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
) -> torch.Tensor:
    """Retourne l'erreur relative moyenne par bloc, dénominateur = max(abs(bloc)).

    Les blocs nuls sont ignorés pour éviter une division par zéro.
    """
    if original.shape != reconstructed.shape:
        raise ValueError(
            "formes incompatibles ; "
            "original et reconstructed doivent avoir la même forme"
        )

    original = original.to(torch.float32)
    reconstructed = reconstructed.to(torch.float32)

    if original.shape[-1] % BLOCK_SIZE != 0:
        raise ValueError(
            "la dernière dimension doit être un multiple de 32 ; "
            "tronquer ou compléter la dimension head_dim"
        )

    num_blocks = original.shape[-1] // BLOCK_SIZE
    blocked_original = original.reshape(
        original.shape[:-1] + (num_blocks, BLOCK_SIZE)
    )
    blocked_reconstructed = reconstructed.reshape(
        reconstructed.shape[:-1] + (num_blocks, BLOCK_SIZE)
    )

    amax = torch.max(torch.abs(blocked_original), dim=-1).values
    abs_error = torch.abs(blocked_original - blocked_reconstructed)
    mean_abs_error = torch.mean(abs_error, dim=-1)

    valid = amax > 0
    if not torch.any(valid):
        return torch.empty(0, dtype=torch.float32, device=original.device)

    return mean_abs_error[valid] / amax[valid]


def relative_error_mean(original: torch.Tensor,
                        reconstructed: torch.Tensor) -> float:
    """Erreur relative moyenne par bloc, dénominateur = max(abs(bloc)).

    Les blocs nuls sont ignorés pour éviter une division par zéro.
    """
    errors = _blockwise_relative_errors(original, reconstructed)
    if errors.numel() == 0:
        return 0.0
    return float(torch.mean(errors).item())


def relative_error_max(original: torch.Tensor,
                       reconstructed: torch.Tensor) -> float:
    """Erreur relative maximale par bloc, dénominateur = max(abs(bloc)).

    Les blocs nuls sont ignorés pour éviter une division par zéro.
    """
    errors = _blockwise_relative_errors(original, reconstructed)
    if errors.numel() == 0:
        return 0.0
    return float(torch.max(errors).item())
>>>>>>> REMPLACE
