# SPDX-License-Identifier: Apache-2.0
"""Sweep of the QSA sparse attention tiles on sm86, written as a KAILLM_QWEN4_QSA_TILES_FILE table.

Needs the vLLM image that serves Qwen4 (``vllm.models.qwen4_exp``). It first prints the
signature and source of upstream ``ops.qsa._select_config`` (the keys of its result are what
the table can set), then, for each scenario (rows x selected tokens x context), times
``qsa_sparse_paged_attention`` with the upstream tiles and with every candidate
(BLOCK_N x num_warps x splits, limited to the keys the upstream result carries), checks each
output against the upstream one, and keeps a candidate only when it is at least ``--min-gain``
faster. ``--write`` saves the kept entries: each one matches the exact scalar arguments
``_select_config`` received, so any other call keeps the upstream tiles; scenarios with the same
arguments share an entry, kept only when never slower in any of them. ``--phases decode,prefill``
also sweeps ``use_prefill_config=True``.

The attention shapes are options: check them against the model's config.json
(``--q-heads``, ``--kv-heads``, ``--head-dim``) and the served page size and selection width.

Run on an idle sm86 card only (never on a GPU that serves production):

    CUDA_VISIBLE_DEVICES=<idle card> $PY tests/gpu/check_qwen4_qsa_tiles_sm86.py --inspect
    CUDA_VISIBLE_DEVICES=<idle card> $PY tests/gpu/check_qwen4_qsa_tiles_sm86.py --kv fp8 --write /tmp/qsa-tiles-sm86.json
"""

from __future__ import annotations

import argparse
import inspect
import itertools
import json
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT / "runtime-source"), str(ROOT / "runtime-source" / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)


def ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x]


def time_us(fn, iters: int) -> float:
    for _ in range(5):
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


def tile_keys(result) -> dict[str, str]:
    """Upstream key names for block_n / warps / splits, found by name in the result."""
    from vllm_gguf_plugin.qwen4 import qsa_tiles_sm86 as qt

    found = {}
    for key in qt.result_keys(result) or ():
        low = key.lower()
        if "block_n" in low and "block_n" not in found:
            found["block_n"] = key
        elif "warp" in low and "warps" not in found:
            found["warps"] = key
        elif "split" in low and "splits" not in found:
            found["splits"] = key
    return found


def build_inputs(args, rows: int, ctx: int, width: int, dev):
    page = args.page_size
    pages_per_req = (ctx + page - 1) // page
    num_pages = pages_per_req * rows + 1
    cache_shape = (num_pages, page, args.kv_heads, args.head_dim)
    if args.kv == "fp8":
        k = (torch.randn(cache_shape, device=dev) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
        v = (torch.randn(cache_shape, device=dev) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
        k_scale = v_scale = 1.0
    else:
        k = torch.randn(cache_shape, device=dev, dtype=torch.bfloat16)
        v = torch.randn(cache_shape, device=dev, dtype=torch.bfloat16)
        k_scale = v_scale = None
    q = torch.randn(rows, args.q_heads, args.head_dim, device=dev, dtype=torch.bfloat16)
    gate = torch.randn_like(q)
    block_table = (torch.randperm(num_pages - 1, device=dev)[: rows * pages_per_req] + 1).to(torch.int32)
    block_table = block_table.reshape(rows, pages_per_req)
    token_to_req = torch.arange(rows, device=dev, dtype=torch.int32)
    valid = min(width, ctx)
    idx = torch.full((rows, width + 1), -1, device=dev, dtype=torch.int32)
    for r in range(rows):
        idx[r, :valid] = torch.randperm(ctx, device=dev)[:valid].sort().values.to(torch.int32)
    idx[:, width] = valid
    return (q, k, v, idx, block_table, token_to_req), {"k_scale": k_scale, "v_scale": v_scale, "output_gate": gate}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inspect", action="store_true", help="print _select_config and stop")
    ap.add_argument("--kv", choices=("bf16", "fp8"), default="fp8")
    ap.add_argument("--q-heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=256)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--rows", type=ints, default=[1, 2, 4, 8], help="query rows per call (sessions x tokens)")
    ap.add_argument("--width", type=ints, default=[2048], help="selected tokens per row (selection width)")
    ap.add_argument("--ctx", type=ints, default=[16384, 65536], help="context tokens per row")
    ap.add_argument("--phases", type=lambda t: [x == "prefill" for x in t.split(",") if x], default=[False],
                    help="decode,prefill: value of use_prefill_config (default decode)")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--min-gain", type=float, default=1.05, help="keep a candidate only this much faster")
    ap.add_argument("--write", help="tile file for KAILLM_QWEN4_QSA_TILES_FILE")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("no CUDA device")
        return 2
    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
    from vllm_gguf_plugin.qwen4 import qsa_tiles_sm86 as qt

    if getattr(qsa_ops, "_kaillm_qsa_tiles_patched", False):
        print("the tile hook is installed in this process: unset KAILLM_QWEN4_QSA_TILES")
        return 2
    dev = torch.device("cuda")
    cap = torch.cuda.get_device_capability(dev)
    name = torch.cuda.get_device_name(dev)
    print(f"device {name} sm{cap[0]}{cap[1]}")
    orig = getattr(qsa_ops, "_select_config", None)
    if orig is None:
        print("this vLLM has no ops.qsa._select_config: nothing to tune")
        return 2
    sig = inspect.signature(orig)
    print(f"_select_config{sig}")
    if args.inspect:
        try:
            print(inspect.getsource(orig))
        except (OSError, TypeError):
            print("(source unavailable)")
        print(f"qsa_sparse_paged_attention{inspect.signature(qsa_ops.qsa_sparse_paged_attention)}")
        return 0

    holders = [m for n, m in list(sys.modules.items())
               if m is not None and n.startswith("vllm.models.qwen4_exp") and getattr(m, "_select_config", None) is orig]
    seen: list = []

    def recording(*a, **kw):
        result = orig(*a, **kw)
        bound = sig.bind(*a, **kw)
        bound.apply_defaults()
        seen.append((qt.scalar_arguments(bound.arguments), result))
        return result

    def install(fn):
        for m in holders:
            m._select_config = fn

    attn = qsa_ops.qsa_sparse_paged_attention
    groups: dict[str, dict] = {}
    ok = True
    try:
        for prefill, rows, width, ctx in itertools.product(args.phases, args.rows, args.width, args.ctx):
            pos, kw = build_inputs(args, rows, ctx, width, dev)

            def run(pos=pos, kw=kw, prefill=prefill):
                return attn(*pos, prefill, **kw)

            label = f"{'prefill' if prefill else 'decode'} rows={rows} width={width} ctx={ctx}"
            seen.clear()
            install(recording)
            try:
                y_ref = run().clone()
            except TypeError as exc:
                print(f"qsa_sparse_paged_attention call refused ({exc}); see --inspect")
                return 2
            finally:
                install(orig)
            if not seen:
                print(f"{label}: _select_config not called on this path, skipped")
                continue
            bound, base = seen[-1]
            keys = tile_keys(base)
            t_base = time_us(run, args.iters)
            print(f"{label}: upstream {base} {t_base:.1f} us, tunable {keys}", flush=True)
            choices = {
                "block_n": qt.BLOCK_N_CANDIDATES, "warps": qt.NUM_WARPS_CANDIDATES, "splits": qt.SPLIT_CANDIDATES,
            }
            axes = [(keys[k], choices[k]) for k in ("block_n", "warps", "splits") if k in keys]
            times = {}
            for combo in itertools.product(*(vals for _, vals in axes)):
                cand = {key: val for (key, _), val in zip(axes, combo)}
                tiles = qt.apply_overrides(base, cand)
                install(lambda *a, _t=tiles, **k: (orig(*a, **k), _t)[1])
                try:
                    y = run()
                    torch.cuda.synchronize()
                    rel = float((y.float() - y_ref.float()).abs().max() / y_ref.float().abs().max().clamp_min(1e-30))
                    if not (rel < 2e-2 and bool(torch.isfinite(y).all())):
                        print(f"  {cand} rel {rel:.1e} FAIL")
                        ok = False
                        continue
                    t = time_us(run, args.iters)
                except Exception as exc:  # noqa: BLE001 - an invalid tile is skipped, not fatal
                    print(f"  {cand} refused ({type(exc).__name__}: {str(exc)[:80]})")
                    continue
                finally:
                    install(orig)
                print(f"  {cand} {t:.1f} us ({t_base / t:.2f}x) rel {rel:.1e}", flush=True)
                times[tuple(sorted(cand.items()))] = t
            if not bound:
                print(f"{label}: no scalar argument to match on, upstream kept")
                continue
            group = groups.setdefault(json.dumps(bound, sort_keys=True), {"match": bound, "scenarios": []})
            group["scenarios"].append({"t_base": t_base, "times": times, "label": label})
    finally:
        install(orig)
    # Scenarios _select_config cannot tell apart share one entry: keep tiles only if they win in all of them.
    kept = []
    for group in groups.values():
        labels = ", ".join(sc["label"] for sc in group["scenarios"])
        tiles = qt.choose_group_tiles(group["scenarios"], args.min_gain)
        if tiles is None:
            print(f"match {group['match']}: upstream kept ({labels})")
        else:
            kept.append({"match": group["match"], "set": tiles})
            print(f"match {group['match']}: keep {tiles} ({labels})")
    if args.write:
        Path(args.write).write_text(json.dumps(qt.table_json(kept, name, cap), indent=1) + "\n")
        print(f"wrote {len(kept)} entries to {args.write}")
    print("PASS" if ok else "FAIL (a candidate changed the output: never keep it)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
