"""Script de parité GPU pour le cache KV 4 bits e2m1 de Qwen4-Exp.

Ce script n'est pas exécuté par pytest. Il nécessite une carte sm86.

Il génère des tuiles bf16 aléatoires, lance les noyaux Triton `store` puis
`load_dequant`, compare la sortie GPU à la référence hôte CPU, affiche
l'erreur maximale et sort en erreur si la borne du module est dépassée.
"""

from __future__ import annotations

import sys

import torch

from vllm_gguf_plugin.qwen4 import qsa_fp4_kv
from vllm_gguf_plugin.qwen4 import qsa_fp4_kv_kernel


def _make_kv_bf16(
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randn(
        (num_tokens, 2, num_heads, head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    )


def _max_relative_error(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
) -> float:
    return qsa_fp4_kv.relative_error_max(original, reconstructed)


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA indisponible : script de parité GPU ignoré.")
        return 0

    num_tokens = 8
    num_heads = 4
    head_dim = 64
    seed = 20260910

    kv_cpu = _make_kv_bf16(
        num_tokens=num_tokens,
        num_heads=num_heads,
        head_dim=head_dim,
        seed=seed,
    )

    reference_packed, reference_scales = qsa_fp4_kv.pack(kv_cpu)
    reference_reconstructed = qsa_fp4_kv.unpack(
        reference_packed,
        reference_scales,
    )

    kv_gpu = kv_cpu.cuda()

    half_head_dim = head_dim // 2
    num_blocks = head_dim // qsa_fp4_kv.BLOCK_SIZE

    packed_gpu = torch.empty(
        (num_tokens, 2, num_heads, half_head_dim),
        dtype=torch.uint8,
        device="cuda",
    )
    scales_gpu = torch.empty(
        (num_tokens, 2, num_heads, num_blocks),
        dtype=torch.uint8,
        device="cuda",
    )
    reconstructed_gpu = torch.empty(
        (num_tokens, 2, num_heads, head_dim),
        dtype=torch.float16,
        device="cuda",
    )

    qsa_fp4_kv_kernel.store_reference_compatible(
        kv_gpu,
        packed_gpu,
        scales_gpu,
    )
    qsa_fp4_kv_kernel.load_dequant_reference_compatible(
        packed_gpu,
        scales_gpu,
        reconstructed_gpu,
    )

    reconstructed_gpu_cpu = reconstructed_gpu.to(torch.bfloat16).cpu()

    error = _max_relative_error(kv_cpu, reconstructed_gpu_cpu)

    print(
        "parité GPU cache KV e2m1 : "
        f"erreur relative maximale = {error:.6f}, "
        f"borne = {qsa_fp4_kv.MAX_RELATIVE_ERROR:.6f}"
    )

    if error > qsa_fp4_kv.MAX_RELATIVE_ERROR:
        print("échec : erreur au-delà de la borne annoncée")
        return 1

    # Contrôle supplémentaire : la référence hôte doit elle-même respecter la
    # borne. Cela évite de valider un noyau GPU contre une référence fausse.
    reference_error = _max_relative_error(kv_cpu, reference_reconstructed)
    print(
        "référence hôte : "
        f"erreur relative maximale = {reference_error:.6f}"
    )

    if reference_error > qsa_fp4_kv.MAX_RELATIVE_ERROR:
        print("échec : la référence hôte dépasse la borne annoncée")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
>>>>>>> REMPLACE
