# SPDX-License-Identifier: Apache-2.0
"""Parité du cache KV 4 bits (e2m1, échelle fp8-e4m3 par bloc de 32) entre la carte et l'hôte.

Aux dimensions de Qwen4-35B-A3B (2 têtes KV, 256 valeurs), pour plusieurs amplitudes (échelle
fp8 normale, sous-normale, écrêtée) et des blocs nuls, le noyau ``store`` doit produire les
mêmes octets que ``qsa_fp4_kv.pack`` (données et échelles), et ``load_dequant`` les mêmes
valeurs que ``unpack``. Toute différence est un échec, comme l'absence de carte.

À lancer sur une carte libre, jamais sur une carte qui sert :

    CUDA_VISIBLE_DEVICES=<carte libre> $PY tests/gpu/check_qwen4_fp4_kv.py [--tokens 4096]
"""

from __future__ import annotations

import argparse
import sys

import torch

from vllm_gguf_plugin.qwen4 import qsa_fp4_kv, qsa_fp4_kv_kernel

SCALES = (1e-3, 3e-2, 1.0, 37.0, 900.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=256)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("échec : aucune carte CUDA")
        return 1

    failed = False
    shape = (args.tokens, 2, args.kv_heads, args.head_dim)
    for seed, amplitude in enumerate(SCALES):
        generator = torch.Generator().manual_seed(seed)
        kv = (torch.randn(shape, generator=generator) * amplitude).to(torch.bfloat16)
        kv[0] = 0.0
        ref_packed, ref_scales = qsa_fp4_kv.pack(kv)
        ref_out = qsa_fp4_kv.unpack(ref_packed, ref_scales)

        packed = torch.zeros(ref_packed.shape, dtype=torch.uint8, device="cuda")
        scales = torch.zeros(ref_scales.shape, dtype=torch.uint8, device="cuda")
        out = torch.zeros(shape, dtype=torch.float16, device="cuda")
        qsa_fp4_kv_kernel.store_reference_compatible(kv.cuda(), packed, scales)
        qsa_fp4_kv_kernel.load_dequant_reference_compatible(packed, scales, out)

        bad_scales = int((scales.cpu() != ref_scales.view(torch.uint8)).sum())
        bad_packed = int((packed.cpu() != ref_packed).sum())
        bad_values = int((out.to(torch.bfloat16).cpu() != ref_out).sum())
        ok = not (bad_scales or bad_packed or bad_values)
        failed |= not ok
        print(
            f"amplitude {amplitude:g} : {'ok' if ok else 'ÉCHEC'} "
            f"(échelles différentes {bad_scales}/{ref_scales.numel()}, "
            f"octets {bad_packed}/{ref_packed.numel()}, valeurs {bad_values}/{kv.numel()}, "
            f"erreur hôte max {qsa_fp4_kv.relative_error_max(kv, ref_out):.4f})"
        )
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
