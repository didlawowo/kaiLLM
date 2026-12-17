from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vllm_gguf_plugin.qwen4 import qsa_fp4_kv


def _make_kv(
    num_tokens: int = 2,
    num_heads: int = 3,
    head_dim: int = 64,
    seed: int = 0,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randn(
        (num_tokens, 2, num_heads, head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    )


def test_roundtrip_relative_error_respects_module_bound() -> None:
    kv = _make_kv(num_tokens=4, num_heads=5, head_dim=64, seed=1234)

    packed, scales = qsa_fp4_kv.pack(kv)
    reconstructed = qsa_fp4_kv.unpack(packed, scales)

    assert reconstructed.shape == kv.shape
    assert reconstructed.dtype == torch.bfloat16

    error = qsa_fp4_kv.relative_error_max(kv, reconstructed)
    assert 0.0 <= error <= qsa_fp4_kv.MAX_RELATIVE_ERROR


def test_exact_e2m1_values_roundtrip_exactly() -> None:
    # Valeurs exactement représentables en e2m1 standard :
    # 0, 1/2, 1, 3/2, 2, 3, 4, 6, avec leurs opposés.
    values = [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]

    # Deux répétitions pour remplir un bloc de 32 éléments.
    block = values * 2
    kv = torch.tensor(
        block,
        dtype=torch.bfloat16,
    ).reshape(1, 1, 1, qsa_fp4_kv.BLOCK_SIZE)

    # Dupliquer K et V pour respecter la dimension -3 = 2.
    kv = kv.repeat(1, 2, 1, 1)

    packed, scales = qsa_fp4_kv.pack(kv)
    reconstructed = qsa_fp4_kv.unpack(packed, scales)

    assert reconstructed.shape == kv.shape
    assert torch.equal(reconstructed, kv)


def test_bytes_per_token_matches_pack_output_sizes() -> None:
    num_heads = 7
    head_dim = 96

    kv = torch.zeros(
        (1, 2, num_heads, head_dim),
        dtype=torch.bfloat16,
    )

    packed, scales = qsa_fp4_kv.pack(kv)

    # Dans le format décrit, chaque échelle occupe un octet fp8-e4m3.
    # `scales.numel()` compte donc le nombre d'octets d'échelle, même si le
    # dtype Python de repli est float32 dans une version ancienne de torch.
    format_bytes = packed.numel() + scales.numel()

    assert qsa_fp4_kv.bytes_per_token(num_heads, head_dim) == format_bytes


def test_bytes_per_token_matches_described_format_for_one_block() -> None:
    # Format décrit, sans calcul de test :
    # - une tête, 32 éléments K et 32 éléments V = 64 valeurs 4 bits = 32 octets ;
    # - une échelle K et une échelle V = 2 octets.
    assert qsa_fp4_kv.bytes_per_token(1, qsa_fp4_kv.BLOCK_SIZE) == 34


def test_tokens_in_gib_is_exact_floor_capacity() -> None:
    num_heads = 4
    head_dim = 64
    gib = 1.0

    bytes_per_token = qsa_fp4_kv.bytes_per_token(num_heads, head_dim)
    tokens = qsa_fp4_kv.tokens_in_gib(num_heads, head_dim, gib=gib)

    capacity_bytes = gib * qsa_fp4_kv.GIB

    assert tokens > 0
    assert tokens * bytes_per_token <= capacity_bytes
    assert (tokens + 1) * bytes_per_token > capacity_bytes


def test_tokens_in_gib_decreases_when_cache_grows() -> None:
    head_dim = 64

    small_heads = qsa_fp4_kv.tokens_in_gib(2, head_dim, gib=1.0)
    large_heads = qsa_fp4_kv.tokens_in_gib(4, head_dim, gib=1.0)

    assert small_heads > large_heads

    small_dim = qsa_fp4_kv.tokens_in_gib(2, 64, gib=1.0)
    large_dim = qsa_fp4_kv.tokens_in_gib(2, 128, gib=1.0)

    assert small_dim > large_dim


def test_pack_refuses_head_dim_not_multiple_of_block() -> None:
    kv = torch.zeros(
        (1, 2, 1, qsa_fp4_kv.BLOCK_SIZE - 1),
        dtype=torch.bfloat16,
    )

    with pytest.raises(ValueError) as exc_info:
        qsa_fp4_kv.pack(kv)

    message = str(exc_info.value)
    assert "multiple de 32" in message


def test_pack_refuses_unexpected_dtype() -> None:
    kv = torch.zeros(
        (1, 2, 1, qsa_fp4_kv.BLOCK_SIZE),
        dtype=torch.float32,
    )

    with pytest.raises(ValueError) as exc_info:
        qsa_fp4_kv.pack(kv)

    message = str(exc_info.value)
    assert "torch.bfloat16" in message


def test_unpack_refuses_inconsistent_scale_count() -> None:
    kv = torch.zeros(
        (1, 2, 1, qsa_fp4_kv.BLOCK_SIZE),
        dtype=torch.bfloat16,
    )

    packed, scales = qsa_fp4_kv.pack(kv)
    bad_scales = scales[..., :0]

    with pytest.raises(ValueError) as exc_info:
        qsa_fp4_kv.unpack(packed, bad_scales)

    message = str(exc_info.value)
    assert "échelle fp8-e4m3 par bloc de 32 éléments" in message


def test_unpack_refuses_non_cpu_packed() -> None:
    kv = torch.zeros(
        (1, 2, 1, qsa_fp4_kv.BLOCK_SIZE),
        dtype=torch.bfloat16,
    )

    packed, scales = qsa_fp4_kv.pack(kv)

    with pytest.raises(ValueError) as exc_info:
        qsa_fp4_kv.unpack(packed.to("meta"), scales)

    message = str(exc_info.value)
    assert "CPU" in message


def test_one_large_element_error_is_not_averaged_out() -> None:
    # Un seul élément faux sur 32 : une moyenne par bloc le cacherait.
    kv = torch.ones((1, 2, 1, qsa_fp4_kv.BLOCK_SIZE), dtype=torch.bfloat16)
    wrong = kv.clone()
    wrong[0, 0, 0, 0] = 0.0

    assert qsa_fp4_kv.relative_error_max(kv, wrong) == 1.0
