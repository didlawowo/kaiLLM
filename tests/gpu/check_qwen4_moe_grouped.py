# SPDX-License-Identifier: Apache-2.0
"""Expert-grouped ITQ GEMV vs the current dispatch at Qwen4-35B-A3B shapes (KAILLM_QWEN4_MOE_GROUPED).

Synthetic ITQ stages (E=256, gate_up 1024x2048 with act_div=8, down 2048x512), random int8 activations.
For every route pattern (identical, disjoint, unbalanced, random) and token count T (R = 8 T routes,
T not aligned on the tile size included) it compares ``_qwen4_itq_gemv`` (sk2/sk4/all_fast) with
``_qwen4_itq_gemv_grouped`` BM=4 and BM=8, then times the three with CUDA events.

Pass: every row equal within rel max 1e-3 of the current dispatch (bit-identical is reported).
The timing says whether the grouped kernel wins; ``routes/expert`` says why (it only saves weight
reads when routes share an expert).

Run on an idle sm86 card only (never on a GPU that serves production):

    CUDA_VISIBLE_DEVICES=<idle card> $PY tests/gpu/check_qwen4_moe_grouped.py [--iters 100] [--v4-only]
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(HERE), str(ROOT / "runtime-source"), str(ROOT / "runtime-source" / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)

TOP_K = 8
E = 256
SHAPES = (("gate_up", 1024, 2048, TOP_K), ("down", 2048, 512, 1))
TOKENS = (5, 6, 7, 8, 13, 16, 25, 31)
FORMATS_MIXED = [(4, 5), (2, 4), (4, 8), (2, 8), (4, 4), (2, 3), (4, 12), (2, 6), (4, 6), (2, 5), (4, 9), (2, 7)]
FORMATS_V4 = [(4, 4), (4, 5), (4, 6), (4, 8)]


def route_ids(pattern: str, T: int, gen: torch.Generator) -> torch.Tensor:
    if pattern == "identical":
        row = torch.randperm(E, generator=gen)[:TOP_K]
        return row.repeat(T, 1)
    if pattern == "disjoint":
        return torch.arange(T * TOP_K).remainder(E).reshape(T, TOP_K)
    if pattern == "unbalanced":
        rows = []
        for _ in range(T):
            rest = torch.randperm(E - 1, generator=gen)[: TOP_K - 1] + 1
            rows.append(torch.cat([torch.zeros(1, dtype=torch.long), rest]))
        return torch.stack(rows)
    return torch.stack([torch.randperm(E, generator=gen)[:TOP_K] for _ in range(T)])


def time_us(fn, iters: int) -> float:
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 1000.0)
    return statistics.median(samples)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--v4-only", action="store_true", help="V4 formats only (not V2-heavy, like the served stages)")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("no CUDA device")
        return 2
    from test_inkling_itq_moe import make_tensor
    from vllm_gguf_plugin.inkling.itq_moe import ITQExpertStage
    from vllm_gguf_plugin.qwen4 import moe
    from vllm_gguf_plugin.qwen4 import moe_grouped as mg

    if getattr(moe, "_kaillm_moe_grouped_patched", False):
        print("the grouped hook is installed in this process: unset KAILLM_QWEN4_MOE_GROUPED")
        return 2
    dev = torch.device("cuda")
    print(f"device {torch.cuda.get_device_name(dev)} sm{''.join(map(str, torch.cuda.get_device_capability(dev)))}")
    gen_np = np.random.default_rng(3)
    gen = torch.Generator().manual_seed(3)
    base = FORMATS_V4 if args.v4_only else FORMATS_MIXED
    formats = [base[i % len(base)] for i in range(E)]
    stream = torch.cuda.current_stream(dev).cuda_stream
    ok = True
    for name, m, n, act_div in SHAPES:
        desc, comps = make_tensor(E, m, n, formats, gen_np)
        st = ITQExpertStage(desc, comps, "cuda")
        for T in TOKENS:
            R = T * TOP_K
            rows_act = T if act_div > 1 else R
            xq = torch.randint(-2**31, 2**31 - 1, (rows_act * n // 4,), dtype=torch.int32, device=dev)
            xs = (torch.rand(rows_act * n // 32, device=dev) * 0.02 + 1e-3).float()
            for pattern in ("identical", "disjoint", "unbalanced", "random"):
                ids32 = route_ids(pattern, T, gen).reshape(-1).to(torch.int32).to(dev)
                share = mg.route_sharing(ids32.tolist(), E)

                def ref():
                    return moe._qwen4_itq_gemv(st, xq, xs, rows_act, ids32, R, act_div, dev, stream)

                def g4():
                    return moe._qwen4_itq_gemv_grouped(st, xq, xs, rows_act, ids32, R, act_div, dev, stream, 4)

                def g8():
                    return moe._qwen4_itq_gemv_grouped(st, xq, xs, rows_act, ids32, R, act_div, dev, stream, 8)

                y_ref = ref()
                line = [f"{name:7s} T={T:2d} R={R:3d} {pattern:10s} routes/expert {share['routes_per_expert']:.2f}"]
                for label, fn in (("bm4", g4), ("bm8", g8)):
                    y = fn()
                    torch.cuda.synchronize()
                    rel = float((y - y_ref).abs().max() / y_ref.abs().max().clamp_min(1e-30))
                    same = torch.equal(y, y_ref)
                    good = rel < 1e-3 and bool(torch.isfinite(y).all())
                    ok &= good
                    line.append(f"{label} {'identical' if same else f'rel {rel:.1e}'}{'' if good else ' FAIL'}")
                t_ref, t4, t8 = (time_us(f, args.iters) for f in (ref, g4, g8))
                line.append(f"us current {t_ref:.1f} bm4 {t4:.1f} ({t_ref / t4:.2f}x) bm8 {t8:.1f} ({t_ref / t8:.2f}x)")
                print(" | ".join(line), flush=True)
        st = None  # release the stage before the next shape
        torch.cuda.empty_cache()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
