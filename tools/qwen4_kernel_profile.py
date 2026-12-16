#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarise a torch profiler trace of a Qwen4 server by GPU kernel and by family.

The vLLM server writes one Chrome trace (``*.pt.trace.json``, optionally gzipped) per
``/start_profile`` -> ``/stop_profile`` window when it runs with ``--profiler-config``
(see ``docs/qwen4-sm86-profiling.md``). This tool reads the GPU kernel events of that
trace (``ph == "X"`` and ``cat == "kernel"``) and prints:

- the kernel families (QSA attention, QSA indexer, QSA prepare, top-k, linear attention,
  GGUF/MoE, dense GEMM, ...) with total time, calls and share of the GPU kernel time;
- the heaviest kernels by name.

``--json PATH`` writes the same figures for a report. Standard library only, so it runs
on the Mac against a trace copied from the pod; it never needs a GPU.

Limits: kernel names alone do not tell the MTP draft from the target model (both run the
same kernels), nor decode from prefill when one window holds both. Capture one phase per
window (a short prompt for decode, a 16k prompt for prefill) and read the families.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

# First match wins: QSA names come before the generic GEMM / attention patterns.
# QSA Triton names read in vllm/models/qwen4_exp/nvidia/ops/{qsa,qsa_indexer,qsa_prepare,hc}.py
# of the vendored release (r13).
FAMILIES: tuple[tuple[str, str], ...] = (
    ("qsa_attention", r"_qsa_sparse_paged|_qsa_merge_splitk|qsa_sparse"),
    ("qsa_indexer", r"_qsa_mqa_paged|_expand_qsa_indices"),
    ("qsa_prepare", r"_qsa_prepare|qk_norm_rope|reshape_and_cache|_store_qsa_rows"),
    ("qsa_compress", r"_compress_qsa_groups"),
    ("indexer_topk", r"persistent_topk|cooperative_topk"),
    ("hc", r"_hc_|_grouped_gemma_rmsnorm"),
    (
        "linear_attention",
        r"gated_delta|delta_rule|causal_conv1d|fused_recurrent|chunk_fwd",
    ),
    ("gguf_moe", r"gguf|ggml|mmvq|mmq|moewq|moe|iq\d|q\d_k|q8_0|itq|humming|dequant"),
    ("dense_gemm", r"gemm|gemv|cutlass|xmma|cublas|ampere_|sm80_|sm86_|_scaled_mm"),
    ("flash_attention", r"flash"),
    ("sampling_routing", r"sampl|softmax|argmax|top_p|topk"),
    ("norm_activation", r"rms_?norm|layer_?norm|silu|swiglu|act_and_mul|gelu"),
    ("memory", r"copy|memcpy|memset|fill|cat_|index|gather|scatter"),
)
_FAMILY_RE = tuple(
    (name, re.compile(pattern, re.IGNORECASE)) for name, pattern in FAMILIES
)
OTHER = "other"


@dataclass
class Bucket:
    """Total time, number of launches and share of the GPU kernel time."""

    name: str
    total_us: float = 0.0
    calls: int = 0
    share: float = 0.0
    family: str = ""

    @property
    def mean_us(self) -> float:
        return self.total_us / self.calls if self.calls else 0.0


@dataclass
class Summary:
    total_us: float
    kernels: int
    span_us: float = 0.0
    families: list[Bucket] = field(default_factory=list)
    top: list[Bucket] = field(default_factory=list)


def family_of(kernel_name: str) -> str:
    """Family of a kernel name; ``other`` when no pattern matches."""
    for family, pattern in _FAMILY_RE:
        if pattern.search(kernel_name):
            return family
    return OTHER


def load_events(path: Path) -> list[dict]:
    """Events of a Chrome trace: ``{"traceEvents": [...]}`` or a bare list, gzipped or not."""
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    data = json.loads(raw)
    events = data.get("traceEvents", []) if isinstance(data, dict) else data
    if not isinstance(events, list):
        raise TypeError(f"{path}: no traceEvents list")
    return events


def kernel_events(events: Iterable[dict]) -> Iterable[tuple[str, float, float]]:
    """(name, start, duration) in µs of every complete GPU kernel event."""
    for event in events:
        if not isinstance(event, dict):
            continue
        if event.get("ph") != "X" or event.get("cat") != "kernel":
            continue
        try:
            duration = float(event.get("dur", 0.0))
            start = float(event.get("ts", 0.0))
        except (TypeError, ValueError):
            continue
        if duration < 0:
            continue
        yield str(event.get("name", "?")), start, duration


def summarise(events: Iterable[dict], top: int = 25) -> Summary:
    """Aggregate kernel events by family and by name, sorted by total time."""
    by_name: dict[str, Bucket] = {}
    first, last = float("inf"), float("-inf")
    for name, start, duration in kernel_events(events):
        first, last = min(first, start), max(last, start + duration)
        bucket = by_name.get(name)
        if bucket is None:
            bucket = by_name[name] = Bucket(name=name, family=family_of(name))
        bucket.total_us += duration
        bucket.calls += 1
    total = sum(b.total_us for b in by_name.values())
    by_family: dict[str, Bucket] = {}
    for bucket in by_name.values():
        fam = by_family.setdefault(
            bucket.family, Bucket(name=bucket.family, family=bucket.family)
        )
        fam.total_us += bucket.total_us
        fam.calls += bucket.calls
    for bucket in (*by_name.values(), *by_family.values()):
        bucket.share = bucket.total_us / total if total else 0.0

    def order(b: Bucket) -> tuple[float, str]:
        return (-b.total_us, b.name)

    return Summary(
        total_us=total,
        kernels=sum(b.calls for b in by_name.values()),
        span_us=last - first if by_name else 0.0,
        families=sorted(by_family.values(), key=order),
        top=sorted(by_name.values(), key=order)[: max(top, 0)],
    )


def render(summary: Summary) -> str:
    """Plain-text tables, milliseconds and percent of the GPU kernel time."""
    busy = summary.total_us / summary.span_us if summary.span_us else 0.0
    lines = [
        f"GPU kernel time: {summary.total_us / 1000:.2f} ms over {summary.kernels} launches",
        (
            f"first kernel start to last kernel end: {summary.span_us / 1000:.2f} ms "
            f"(kernel time / span: {busy:.0%}; low = launch, CPU or sync gaps, not kernels)"
        ),
        "",
        f"{'family':<20} {'ms':>10} {'share':>7} {'calls':>8}",
    ]
    for b in summary.families:
        lines.append(
            f"{b.name:<20} {b.total_us / 1000:>10.2f} {b.share:>7.1%} {b.calls:>8}"
        )
    lines += [
        "",
        f"{'kernel':<60} {'family':<18} {'ms':>9} {'share':>7} {'calls':>7} {'mean µs':>8}",
    ]
    for b in summary.top:
        name = b.name if len(b.name) <= 60 else b.name[:57] + "..."
        lines.append(
            f"{name:<60} {b.family:<18} {b.total_us / 1000:>9.2f} {b.share:>7.1%} "
            f"{b.calls:>7} {b.mean_us:>8.1f}"
        )
    return "\n".join(lines)


def to_json(summary: Summary) -> dict:
    def row(b: Bucket) -> dict:
        return asdict(b) | {"mean_us": b.mean_us}

    return {
        "total_us": summary.total_us,
        "kernels": summary.kernels,
        "span_us": summary.span_us,
        "families": [row(b) for b in summary.families],
        "top": [row(b) for b in summary.top],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarise a torch profiler trace by kernel."
    )
    parser.add_argument(
        "trace", type=Path, help="*.pt.trace.json or *.pt.trace.json.gz"
    )
    parser.add_argument("--top", type=int, default=25, help="kernels listed by name")
    parser.add_argument("--json", type=Path, help="also write the summary as JSON here")
    args = parser.parse_args(argv)
    try:
        summary = summarise(load_events(args.trace), top=args.top)
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if summary.kernels == 0:
        print(
            "error: no GPU kernel event (cat == 'kernel') in this trace",
            file=sys.stderr,
        )
        return 1
    print(render(summary))
    if args.json:
        args.json.write_text(json.dumps(to_json(summary), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
