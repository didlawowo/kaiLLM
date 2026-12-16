# SPDX-License-Identifier: Apache-2.0
"""Expert offload (KAILLM_QWEN4_MOE_OFFLOAD): parity and cold-read cost at Qwen4-35B-A3B shapes.

Synthetic ITQ stages (E=256, gate_up 1024x2048 act_div=8, down 2048x512). For each stage it runs
``_qwen4_itq_gemv`` on decode-sized route sets, splits the stage with ``moe_offload.split_stage``
(half the experts hot in VRAM, half cold in pinned host memory read over UVA), runs again and
compares. The kernel and the data are unchanged, only the addresses move: the rows must be
bit-identical. It then times routes that hit only hot experts against routes that hit only
cold ones: the gap is the PCIe cost of a cold expert, per stage call.

Needs ~1 GiB VRAM and ~300 MiB pinned host memory. Run on an idle sm86 card only (never on a
GPU that serves production):

    CUDA_VISIBLE_DEVICES=<idle card> $PY tests/gpu/check_qwen4_moe_offload.py [--iters 100]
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
TOKENS = (1, 2, 4)
FORMATS_V4 = [(4, 4), (4, 5), (4, 6), (4, 8)]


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
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("no CUDA device")
        return 2
    from test_inkling_itq_moe import make_tensor
    from vllm_gguf_plugin.inkling.itq_moe import ITQExpertStage
    from vllm_gguf_plugin.qwen4 import moe
    from vllm_gguf_plugin.qwen4 import moe_offload as mo

    dev = torch.device("cuda")
    print(f"device {torch.cuda.get_device_name(dev)} sm{''.join(map(str, torch.cuda.get_device_capability(dev)))}")
    gen_np = np.random.default_rng(5)
    gen = torch.Generator().manual_seed(5)
    formats = [FORMATS_V4[i % len(FORMATS_V4)] for i in range(E)]
    stream = torch.cuda.current_stream(dev).cuda_stream
    hot = list(range(0, E, 2))
    cold = list(range(1, E, 2))
    settings = mo.OffloadSettings(mode=mo.ON)
    ok = True
    for name, m, n, act_div in SHAPES:
        desc, comps = make_tensor(E, m, n, formats, gen_np)
        st = ITQExpertStage(desc, comps, "cuda")
        cases = []
        for T in TOKENS:
            R = T * TOP_K
            rows_act = T if act_div > 1 else R
            xq = torch.randint(-2**31, 2**31 - 1, (rows_act * n // 4,), dtype=torch.int32, device=dev)
            xs = (torch.rand(rows_act * n // 32, device=dev) * 0.02 + 1e-3).float()
            for label, pool in (("mixed", list(range(E))), ("hot", hot), ("cold", cold)):
                pick = torch.tensor(pool)[torch.stack([torch.randperm(len(pool), generator=gen)[:TOP_K]
                                                       for _ in range(T)])]
                ids32 = pick.reshape(-1).to(torch.int32).to(dev)
                cases.append((T, label, R, rows_act, xq, xs, ids32))

        def run(case):
            _T, _label, R, rows_act, xq, xs, ids32 = case
            return moe._qwen4_itq_gemv(st, xq, xs, rows_act, ids32, R, act_div, dev, stream)

        before = [run(c).clone() for c in cases]
        vram_before = torch.cuda.memory_allocated(dev)
        freed = mo.split_stage(st, hot, settings)
        torch.cuda.empty_cache()
        print(f"{name}: freed {freed / mo.MIB:.1f} MiB (allocated {vram_before / mo.MIB:.0f} -> "
              f"{torch.cuda.memory_allocated(dev) / mo.MIB:.0f} MiB)")
        if freed <= 0:
            print(f"{name}: nothing moved FAIL")
            ok = False
            continue
        times = {}
        for case, y_ref in zip(cases, before):
            T, label = case[0], case[1]
            y = run(case)
            torch.cuda.synchronize()
            same = torch.equal(y, y_ref)
            ok &= same
            times[(T, label)] = time_us(lambda c=case: run(c), args.iters)
            print(f"{name:7s} T={T} {label:5s} {'identical' if same else 'DIFFERENT FAIL'} "
                  f"{times[(T, label)]:.1f} us", flush=True)
        for T in TOKENS:
            print(f"{name:7s} T={T} cold/hot {times[(T, 'cold')] / times[(T, 'hot')]:.1f}x "
                  f"(+{times[(T, 'cold')] - times[(T, 'hot')]:.1f} us for {T * TOP_K} cold routes)")
        st = None  # release the stage before the next shape
        torch.cuda.empty_cache()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
