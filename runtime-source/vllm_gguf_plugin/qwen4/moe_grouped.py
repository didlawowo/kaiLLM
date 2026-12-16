# SPDX-License-Identifier: Apache-2.0
"""Expert-grouped ITQ MoE GEMV for small decode batches on sm86 (RTX 3090).

The Qwen4-Exp experts served by kaiLLM are ITQ (``itq-moe``), not GGUF ``moe_vec``.
Between 33 and 255 routes (decode with several slots and MTP verification) the
dispatcher of ``qwen4/moe.py`` runs ``itq_moe_gemv_all_fast``: one GEMV per route,
so the weight tile of an expert is read once per route that picked it. The
grouped kernels that already exist (``itq_moe_gemv_grouped``, BM=4, and
``itq_moe_gemv_grouped_bm8``) read each weight tile once and apply it to up to
BM routes of the same expert. Upstream only uses them for V2-heavy stages at
R >= 256.

This module holds the pure rules (importable without torch, tested on CPU):
the mode, the device gate, the route range and the reference grouping that
mirrors ``sort_and_build_tiles_small``. The hook lives in ``runtime_patches``.

Nothing here changes the quantization, the routing, the order of the outputs
(each route writes its own row) or the accumulator type: the kernels are the
plugin's own, only the choice between them moves.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

logger = logging.getLogger(__name__)

MODE_ENV = "KAILLM_QWEN4_MOE_GROUPED"
MIN_R_ENV = "KAILLM_QWEN4_MOE_GROUPED_MIN_R"
MAX_R_ENV = "KAILLM_QWEN4_MOE_GROUPED_MAX_R"
BM8_MIN_R_ENV = "KAILLM_QWEN4_MOE_GROUPED_BM8_MIN_R"

OFF = "off"
AUTO = "auto"
ON = "on"
MODES = (OFF, AUTO, ON)

# The dispatcher keeps sk4/sk2 up to 32 routes and the upstream bm8 path from 256.
DEFAULT_MIN_R = 33
DEFAULT_MAX_R = 255
# Below this, a tile of 8 is rarely full (8 routes per token over 256 experts).
DEFAULT_BM8_MIN_R = 128
# ``sort_and_build_tiles_small`` sorts in one block of 256 threads.
MAX_EXPERTS = 256

SM86 = (8, 6)

KERNEL_BM4 = "grouped"
KERNEL_BM8 = "grouped_bm8"


def parse_mode(environ: Mapping[str, str]) -> str:
    """Return the mode of ``KAILLM_QWEN4_MOE_GROUPED``; an unknown value means off."""
    raw = environ.get(MODE_ENV, OFF)
    value = str(raw).strip().lower() or OFF
    if value in ("0", "false", "no"):
        value = OFF
    elif value in ("1", "true", "yes"):
        value = ON
    if value not in MODES:
        logger.warning("%s=%r is not one of %s: grouped MoE stays off", MODE_ENV, raw, "|".join(MODES))
        return OFF
    return value


def device_enabled(mode: str, capability: tuple[int, int] | None) -> bool:
    """``auto`` only acts on sm86; ``on`` acts on any card; ``off`` never."""
    if mode == ON:
        return True
    if mode == AUTO:
        return capability is not None and tuple(capability) == SM86
    return False


def _int_env(environ: Mapping[str, str], name: str, default: int) -> int:
    raw = environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = int(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not an integer") from exc
    if value < 1:
        raise ValueError(f"{name}={raw!r} must be >= 1")
    return value


@dataclass(frozen=True)
class GroupedConfig:
    min_r: int = DEFAULT_MIN_R
    max_r: int = DEFAULT_MAX_R
    bm8_min_r: int = DEFAULT_BM8_MIN_R

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> GroupedConfig:
        cfg = cls(
            min_r=_int_env(environ, MIN_R_ENV, DEFAULT_MIN_R),
            max_r=_int_env(environ, MAX_R_ENV, DEFAULT_MAX_R),
            bm8_min_r=_int_env(environ, BM8_MIN_R_ENV, DEFAULT_BM8_MIN_R),
        )
        if cfg.min_r > cfg.max_r:
            raise ValueError(f"{MIN_R_ENV}={cfg.min_r} is above {MAX_R_ENV}={cfg.max_r}")
        return cfg


def select_kernel(R: int, E: int, m: int, n: int, cfg: GroupedConfig) -> str | None:
    """Grouped kernel for this call, or None to keep the current dispatch.

    Depends only on shapes and settings, never on the content of the routes, so the
    choice is the same at CUDA graph capture and at replay.
    """
    if R < cfg.min_r or R > cfg.max_r:
        return None
    if E < 1 or E > MAX_EXPERTS:
        return None
    # Launcher requirements of the grouped kernels (they return cudaErrorInvalidValue otherwise).
    if m % 16 or n % 32 or m < 16 or n < 32:
        return None
    return KERNEL_BM8 if R >= cfg.bm8_min_r else KERNEL_BM4


def bm_of(kernel: str) -> int:
    if kernel == KERNEL_BM4:
        return 4
    if kernel == KERNEL_BM8:
        return 8
    raise ValueError(f"unknown grouped kernel {kernel!r}")


def max_tiles(R: int, E: int, bm: int) -> int:
    """Size of the tile table allocated by ``build_grouped_tiles_small``."""
    return min(R, (R + bm - 1) // bm + E)


def reference_tiles(
    ids: Sequence[int], E: int, bm: int
) -> tuple[list[int], list[tuple[int, int, int]]]:
    """CPU mirror of ``sort_and_build_tiles_small``.

    Returns ``perm`` (route indices sorted by expert; routes with an id outside
    ``[0, E)`` are left out, as on the GPU) and the tiles ``(row0, row_end, expert)``
    in expert order. On the GPU the order of routes inside one expert comes from an
    atomic counter and may differ; outputs do not depend on it since every route
    writes its own row of ``y``.
    """
    if bm < 1:
        raise ValueError("bm must be >= 1")
    if E < 1 or E > MAX_EXPERTS:
        raise ValueError(f"E={E} outside [1, {MAX_EXPERTS}]")
    buckets: list[list[int]] = [[] for _ in range(E)]
    for i, e in enumerate(ids):
        e = int(e)
        if 0 <= e < E:
            buckets[e].append(i)
    perm: list[int] = []
    tiles: list[tuple[int, int, int]] = []
    for e, rows in enumerate(buckets):
        start = len(perm)
        perm.extend(rows)
        for r0 in range(start, start + len(rows), bm):
            tiles.append((r0, min(r0 + bm, start + len(rows)), e))
    return perm, tiles


def route_sharing(ids: Sequence[int], E: int) -> dict[str, float]:
    """How many routes share an expert: the grouped kernel only wins when it is above 1."""
    counts: dict[int, int] = {}
    for e in ids:
        e = int(e)
        if 0 <= e < E:
            counts[e] = counts.get(e, 0) + 1
    routes = sum(counts.values())
    experts = len(counts)
    return {
        "routes": float(routes),
        "experts": float(experts),
        "routes_per_expert": (routes / experts) if experts else 0.0,
        "max_routes_per_expert": float(max(counts.values())) if counts else 0.0,
    }


def describe(mode: str, cfg: GroupedConfig) -> str:
    return (
        f"{MODE_ENV}={mode}: routes {cfg.min_r}..{cfg.max_r} use the expert-grouped ITQ GEMV "
        f"(BM=8 from {cfg.bm8_min_r}, BM=4 below)"
    )
