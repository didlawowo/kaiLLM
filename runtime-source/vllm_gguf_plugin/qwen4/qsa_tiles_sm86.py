# SPDX-License-Identifier: Apache-2.0
"""Measured QSA attention tiles for sm86 (KAILLM_QWEN4_QSA_TILES), applied on top of ``_select_config``.

Upstream ``vllm.models.qwen4_exp.nvidia.ops.qsa._select_config`` has tile tables for sm_120 and
sm_90; every other card takes the default table ("tuned on GB300"), and the sm_80 fp8 override
is unmeasured on sm_86. This module never guesses tiles: it applies the entries of a JSON file
written by ``tests/gpu/check_qwen4_qsa_tiles_sm86.py`` from a sweep on the card, and only when
the call matches an entry exactly. With no file, or a call no entry matches, upstream decides.

File (``KAILLM_QWEN4_QSA_TILES_FILE``)::

    {"version": 1, "device": "NVIDIA GeForce RTX 3090", "capability": [8, 6],
     "entries": [{"match": {"<argument of _select_config>": <value>, ...},
                  "set": {"<key of its result>": <int>, ...}}]}

``match`` compares the bound arguments of ``_select_config`` by ``str()`` (dtypes and booleans
included); every listed argument must be equal. ``set`` only replaces keys the upstream result
already has: a result of an unknown shape, or a key it does not carry, leaves the call to
upstream (logged once). Pure Python, importable without torch.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any

logger = logging.getLogger(__name__)

MODE_ENV = "KAILLM_QWEN4_QSA_TILES"
FILE_ENV = "KAILLM_QWEN4_QSA_TILES_FILE"
OFF, AUTO, ON = "off", "auto", "on"
VERSION = 1
TARGET_CAPABILITY = (8, 6)

# Sweep candidates for the GPU script (BLOCK_N, num_warps, splits); the upstream key names are
# read from its result, never assumed here.
BLOCK_N_CANDIDATES = (16, 32, 64, 128)
NUM_WARPS_CANDIDATES = (2, 4, 8)
SPLIT_CANDIDATES = (1, 2, 4, 8)


def parse_mode(environ: Mapping[str, str]) -> str:
    raw = environ.get(MODE_ENV, OFF).strip().lower()
    aliases = {"0": OFF, "false": OFF, "no": OFF, "1": ON, "true": ON, "yes": ON}
    mode = aliases.get(raw, raw)
    if mode not in (OFF, AUTO, ON):
        logger.warning("%s=%r unknown (off|auto|on): staying off", MODE_ENV, raw)
        return OFF
    return mode


def device_enabled(mode: str, capability: tuple[int, int] | None) -> bool:
    if mode == ON:
        return True
    return mode == AUTO and capability is not None and tuple(capability) == TARGET_CAPABILITY


def _check_entry(i: int, entry: Any) -> dict:
    if not isinstance(entry, Mapping):
        raise ValueError(f"entry {i}: not an object")
    match, overrides = entry.get("match"), entry.get("set")
    if not isinstance(match, Mapping) or not match:
        raise ValueError(f"entry {i}: 'match' must be a non-empty object")
    if not isinstance(overrides, Mapping) or not overrides:
        raise ValueError(f"entry {i}: 'set' must be a non-empty object")
    for k, v in overrides.items():
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            raise ValueError(f"entry {i}: set[{k!r}] must be a positive integer")
    return {"match": {str(k): v for k, v in match.items()}, "set": {str(k): int(v) for k, v in overrides.items()}}


def parse_table(data: Any) -> list[dict]:
    if not isinstance(data, Mapping) or data.get("version") != VERSION:
        raise ValueError(f"tile file: version {VERSION} expected")
    entries = data.get("entries")
    if not isinstance(entries, list):
        raise ValueError("tile file: 'entries' must be a list")
    return [_check_entry(i, e) for i, e in enumerate(entries)]


def load_table(path: str | os.PathLike) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return parse_table(json.load(fh))


def table_json(entries: Sequence[Mapping], device: str, capability: Sequence[int]) -> dict:
    return {"version": VERSION, "device": device, "capability": list(capability),
            "entries": [_check_entry(i, e) for i, e in enumerate(entries)]}


def _same(a: Any, b: Any) -> bool:
    return str(a) == str(b)


def match_entry(bound: Mapping[str, Any], entries: Sequence[Mapping]) -> dict | None:
    """First entry whose every ``match`` argument equals the bound call (by ``str``)."""
    for entry in entries:
        if all(name in bound and _same(bound[name], value) for name, value in entry["match"].items()):
            return entry
    return None


def result_keys(result: Any) -> tuple[str, ...] | None:
    """Keys an override can replace: dict keys or namedtuple fields; ``None`` for other shapes."""
    if isinstance(result, Mapping):
        return tuple(str(k) for k in result)
    fields = getattr(type(result), "_fields", None)
    if isinstance(result, tuple) and fields:
        return tuple(fields)
    return None


def apply_overrides(result: Any, overrides: Mapping[str, int]) -> Any:
    """Copy of ``result`` with ``overrides``; raises ``KeyError``/``TypeError`` when it cannot apply."""
    keys = result_keys(result)
    if keys is None:
        raise TypeError(f"unsupported _select_config result {type(result).__name__}")
    missing = [k for k in overrides if k not in keys]
    if missing:
        raise KeyError(f"keys {missing} not in the upstream result {list(keys)}")
    if isinstance(result, Mapping):
        out = dict(result)
        out.update(overrides)
        return type(result)(out) if type(result) is not dict else out
    return result._replace(**overrides)


def scalar_arguments(bound: Mapping[str, Any]) -> dict:
    """Bound arguments usable in ``match``: scalars, strings and dtypes, never tensors."""
    out = {}
    for name, value in bound.items():
        if isinstance(value, (bool, int, float, str)) or value is None:
            out[name] = value
        elif type(value).__name__ == "dtype":
            out[name] = str(value)
    return out


def choose_group_tiles(scenarios: Sequence[Mapping], min_gain: float) -> dict | None:
    """Tiles for every scenario that shares one ``match``, or ``None`` to keep upstream.

    ``scenarios``: ``[{"t_base": us, "times": {tuple(sorted(candidate.items())): us}}]``. A candidate
    is kept only when it ran (and matched the output) in every scenario, is never slower than
    upstream in any of them, and is ``min_gain`` faster over their total; the fastest total wins.
    """
    if not scenarios:
        return None
    common = set(scenarios[0]["times"])
    for sc in scenarios[1:]:
        common &= set(sc["times"])
    base_total = sum(sc["t_base"] for sc in scenarios)
    best = None
    for cand in sorted(common):
        if any(sc["times"][cand] > sc["t_base"] for sc in scenarios):
            continue
        total = sum(sc["times"][cand] for sc in scenarios)
        if total > 0 and base_total / total >= min_gain and (best is None or total < best[0]):
            best = (total, cand)
    return None if best is None else dict(best[1])
