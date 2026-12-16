# SPDX-License-Identifier: Apache-2.0
"""Qwen4-Exp routed-expert cache between VRAM and pinned host memory (KAILLM_QWEN4_MOE_OFFLOAD).

Two independent pieces, both off by default:

1. **Activation profile** (``KAILLM_QWEN4_MOE_PROFILE_OUT=<file>``): per layer and per expert,
   how many routes picked it, counted on the GPU (``index_add_`` into a preallocated
   ``[2, L, E]`` tensor, decode and prefill apart, capturable in a CUDA graph). A side thread
   copies it to pinned memory on its own stream (no synchronising call, so it never breaks a
   graph capture) and writes the JSON file, periodically and at exit.

2. **Hot/cold placement** (``KAILLM_QWEN4_MOE_OFFLOAD=auto|on`` + ``KAILLM_QWEN4_MOE_PROFILE_IN``):
   after the ITQ stages are loaded, the experts that carry the last ``1 - coverage`` of a
   layer's routes move to pinned host memory, read in place over PCIe through their UVA
   alias. The hot experts are packed into a smaller VRAM buffer. Only ``words`` and the
   per-expert word offsets (``woff``, ``word_off_host``, int64, relative to ``words``)
   change: every kernel computes ``words + woff[e]``, so a cold expert's pointer lands in
   host memory and no kernel changes. The placement is static, hence CUDA graph safe.

The GGUF weights and their quantization are untouched; the bytes of every expert are copied
as they are. Memory is checked before every allocation (host: MemAvailable and the cgroup
limit, minus a reserve; VRAM: free memory before each stage), and any failure leaves the
stage as it was.

This module's rules are pure (no torch at import) and tested on CPU; the torch parts are
imported inside the functions that need them.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

MODE_ENV = "KAILLM_QWEN4_MOE_OFFLOAD"
PROFILE_OUT_ENV = "KAILLM_QWEN4_MOE_PROFILE_OUT"
PROFILE_IN_ENV = "KAILLM_QWEN4_MOE_PROFILE_IN"
PROFILE_EVERY_ENV = "KAILLM_QWEN4_MOE_PROFILE_EVERY_S"
COVERAGE_ENV = "KAILLM_QWEN4_MOE_HOT_COVERAGE"
PREFILL_WEIGHT_ENV = "KAILLM_QWEN4_MOE_PREFILL_WEIGHT"
HOST_RESERVE_ENV = "KAILLM_QWEN4_MOE_HOST_RESERVE_GIB"
VRAM_MARGIN_ENV = "KAILLM_QWEN4_MOE_VRAM_MARGIN_MIB"
MIN_ROUTES_ENV = "KAILLM_QWEN4_MOE_MIN_ROUTES"

OFF = "off"
AUTO = "auto"
ON = "on"
MODES = (OFF, AUTO, ON)

PROFILE_VERSION = 1
DECODE = 0
PREFILL = 1
PHASES = ("decode", "prefill")

GIB = 1 << 30
MIB = 1 << 20


def parse_mode(environ: Mapping[str, str]) -> str:
    raw = environ.get(MODE_ENV, OFF)
    value = str(raw).strip().lower() or OFF
    if value in ("0", "false", "no"):
        value = OFF
    elif value in ("1", "true", "yes"):
        value = ON
    if value not in MODES:
        logger.warning("%s=%r is not one of %s: expert offload stays off", MODE_ENV, raw, "|".join(MODES))
        return OFF
    return value


def _float_env(environ: Mapping[str, str], name: str, default: float, lo: float, hi: float) -> float:
    raw = environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = float(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not a number") from exc
    if not lo <= value <= hi:
        raise ValueError(f"{name}={raw!r} outside [{lo}, {hi}]")
    return value


@dataclass(frozen=True)
class OffloadSettings:
    mode: str = OFF
    profile_out: str | None = None
    profile_in: str | None = None
    profile_every_s: float = 600.0
    coverage: float = 0.95
    prefill_weight: float = 0.0
    host_reserve_bytes: int = 8 * GIB
    vram_margin_bytes: int = 256 * MIB
    min_routes: int = 1000

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> OffloadSettings:
        out = (environ.get(PROFILE_OUT_ENV) or "").strip() or None
        inp = (environ.get(PROFILE_IN_ENV) or "").strip() or None
        return cls(
            mode=parse_mode(environ),
            profile_out=out,
            profile_in=inp,
            profile_every_s=_float_env(environ, PROFILE_EVERY_ENV, 600.0, 300.0, 86400.0),
            coverage=_float_env(environ, COVERAGE_ENV, 0.95, 0.5, 1.0),
            prefill_weight=_float_env(environ, PREFILL_WEIGHT_ENV, 0.0, 0.0, 1.0),
            host_reserve_bytes=int(_float_env(environ, HOST_RESERVE_ENV, 8.0, 0.0, 1024.0) * GIB),
            vram_margin_bytes=int(_float_env(environ, VRAM_MARGIN_ENV, 256.0, 0.0, 65536.0) * MIB),
            min_routes=int(_float_env(environ, MIN_ROUTES_ENV, 1000.0, 1.0, 1e12)),
        )

    @property
    def active(self) -> bool:
        return self.mode != OFF or self.profile_out is not None


# ----------------------------------------------------------------------------- profile file


def profile_key(num_layers: int) -> str:
    """Profiles are keyed by the layer count, so the target and an MTP draft never mix."""
    return f"L{int(num_layers)}"


def profile_to_json(counts: Mapping[str, Sequence[Sequence[Sequence[int]]]], E: int) -> dict:
    return {
        "version": PROFILE_VERSION,
        "experts": int(E),
        "phases": list(PHASES),
        "models": {k: [[[int(c) for c in row] for row in phase] for phase in v] for k, v in counts.items()},
    }


def save_profile(path: str | os.PathLike, counts: Mapping, E: int) -> None:
    """Atomic write (tmp file + rename) of a profile; a few hundred kB at most."""
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(profile_to_json(counts, E), separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, p)


def load_profile(path: str | os.PathLike, num_layers: int, E: int) -> list[list[list[int]]]:
    """``[phase][layer][expert]`` counts for this model, or ValueError with the reason."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != PROFILE_VERSION:
        raise ValueError(f"profile version {data.get('version')!r}, expected {PROFILE_VERSION}")
    if int(data.get("experts", -1)) != E:
        raise ValueError(f"profile has {data.get('experts')} experts, the model {E}")
    key = profile_key(num_layers)
    model = data.get("models", {}).get(key)
    if model is None:
        raise ValueError(f"profile has no section {key} (sections: {sorted(data.get('models', {}))})")
    if len(model) != len(PHASES) or any(len(phase) != num_layers for phase in model):
        raise ValueError(f"profile section {key} is not [{len(PHASES)}][{num_layers}][{E}]")
    for phase in model:
        for row in phase:
            if len(row) != E or any(int(c) < 0 for c in row):
                raise ValueError(f"profile section {key} has a row that is not {E} counts >= 0")
    return [[[int(c) for c in row] for row in phase] for phase in model]


# ----------------------------------------------------------------------------- placement


def layer_scores(profile: Sequence[Sequence[Sequence[int]]], layer: int, prefill_weight: float) -> list[float]:
    dec = profile[DECODE][layer]
    pre = profile[PREFILL][layer]
    return [float(d) + prefill_weight * float(p) for d, p in zip(dec, pre)]


def hot_experts(scores: Sequence[float], coverage: float, min_routes: float) -> list[int]:
    """Smallest set of most-used experts carrying ``coverage`` of the routes of one layer.

    A layer with fewer than ``min_routes`` counted routes keeps every expert hot: too
    little evidence to move anything. Ties keep the lower expert id first (deterministic).
    """
    E = len(scores)
    total = sum(scores)
    if total < min_routes or coverage >= 1.0:
        return list(range(E))
    order = sorted(range(E), key=lambda e: (-scores[e], e))
    hot: list[int] = []
    acc = 0.0
    for e in order:
        if acc >= coverage * total:
            break
        hot.append(e)
        acc += scores[e]
    return sorted(hot)


@dataclass(frozen=True)
class SplitLayout:
    """Where every expert of one stage goes: ``(expert, src_word, words, dst_word)``."""

    hot: tuple[tuple[int, int, int, int], ...]
    cold: tuple[tuple[int, int, int, int], ...]
    hot_words: int
    cold_words: int


def expert_ranges(starts: Sequence[int], total_words: int) -> list[tuple[int, int]]:
    """``(start, end)`` word range of each expert; offsets must be increasing and in bounds."""
    ranges = []
    for e, s in enumerate(starts):
        end = starts[e + 1] if e + 1 < len(starts) else total_words
        if s < 0 or end < s or end > total_words:
            raise ValueError(f"expert {e}: word range [{s}, {end}) is not inside [0, {total_words})")
        ranges.append((int(s), int(end)))
    return ranges


def split_layout(starts: Sequence[int], total_words: int, hot: Sequence[int]) -> SplitLayout:
    hot_set = set(hot)
    hot_out, cold_out = [], []
    hpos = cpos = 0
    for e, (s, end) in enumerate(expert_ranges(starts, total_words)):
        n = end - s
        if e in hot_set:
            hot_out.append((e, s, n, hpos))
            hpos += n
        else:
            cold_out.append((e, s, n, cpos))
            cpos += n
    return SplitLayout(tuple(hot_out), tuple(cold_out), hpos, cpos)


def offsets_after_split(layout: SplitLayout, hot_ptr: int, cold_ptr: int) -> list[int]:
    """New int64 word offsets relative to the hot buffer (``words`` after the split).

    A cold expert's offset is ``(cold_ptr - hot_ptr) / 4 + position``, possibly negative:
    the kernels add it to ``words`` in a flat UVA address space.
    """
    if hot_ptr % 4 or cold_ptr % 4:
        raise ValueError("buffers must be 4-byte aligned")
    n = len(layout.hot) + len(layout.cold)
    offs = [0] * n
    delta = (cold_ptr - hot_ptr) // 4
    for e, _s, _n, dst in layout.hot:
        offs[e] = dst
    for e, _s, _n, dst in layout.cold:
        offs[e] = delta + dst
    return offs


# ----------------------------------------------------------------------------- memory checks


def read_cgroup_headroom(root: str = "/sys/fs/cgroup") -> int | None:
    """Bytes left under the container's memory limit (cgroup v2, then v1), None if unlimited/unknown."""
    candidates = (
        ("memory.max", "memory.current"),
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
    )
    for limit_name, usage_name in candidates:
        try:
            limit_raw = Path(root, limit_name).read_text(encoding="utf-8").strip()
            usage_raw = Path(root, usage_name).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if limit_raw == "max":
            return None
        try:
            limit, usage = int(limit_raw), int(usage_raw)
        except ValueError:
            continue
        if limit >= (1 << 60):  # v1 "unlimited"
            return None
        return max(0, limit - usage)
    return None


def host_room(mem_available: int, cgroup_headroom: int | None) -> int:
    room = max(0, int(mem_available))
    if cgroup_headroom is not None:
        room = min(room, int(cgroup_headroom)) if room else int(cgroup_headroom)
    return room


def host_fits(cold_bytes: int, room: int, reserve: int) -> bool:
    return cold_bytes + reserve <= room


def vram_fits(hot_bytes: int, free_vram: int, margin: int) -> bool:
    return hot_bytes + margin <= free_vram


def decode_tokens(profile, layer: int, top_k: int) -> float:
    """Decode tokens seen by one layer (each token routes to ``top_k`` experts)."""
    return sum(profile[DECODE][layer]) / max(1, top_k)


# ----------------------------------------------------------------------------- torch side


def split_stage(st, hot: Sequence[int], settings: OffloadSettings) -> int:
    """Move the cold experts of one ``ITQExpertStage`` to pinned host memory.

    Returns the VRAM bytes freed (0 when nothing moved). On any failure the stage keeps
    its buffers: the new ones are only swapped in once every copy is done.
    """
    import torch

    from ..inkling.expert_offload import host_alias_any

    if st.words.device.type != "cuda":
        return 0
    if hasattr(st, "_kaillm_host_experts") or hasattr(st, "_cpu_words") or hasattr(st, "word_end_host"):
        return 0  # already split, or already placed by the Inkling offload: never move it twice
    total = int(st.words.numel())
    layout = split_layout(st.word_off_host, total, hot)
    if not layout.cold or layout.cold_words == 0:
        return 0
    hot_bytes, cold_bytes = 4 * layout.hot_words, 4 * layout.cold_words
    free_vram, _ = torch.cuda.mem_get_info(st.words.device)
    if not vram_fits(hot_bytes, free_vram, settings.vram_margin_bytes):
        logger.warning(
            "Qwen4 expert offload: stage skipped, %d MiB hot buffer vs %d MiB free VRAM",
            hot_bytes // MIB, free_vram // MIB,
        )
        return 0
    words = st.words
    host = torch.empty(layout.cold_words, dtype=torch.int32, device="cpu", pin_memory=True)
    for _e, src, n, dst in layout.cold:
        if n:
            host[dst:dst + n].copy_(words[src:src + n])
    alias, _ = host_alias_any(host, already_pinned=True)
    hot_buf = torch.empty(max(1, layout.hot_words), dtype=torch.int32, device=words.device)
    for _e, src, n, dst in layout.hot:
        if n:
            hot_buf[dst:dst + n].copy_(words[src:src + n])
    offs = offsets_after_split(layout, hot_buf.data_ptr(), alias.data_ptr())
    woff = torch.tensor(offs, dtype=torch.int64, device=words.device)
    torch.cuda.synchronize(words.device)
    st.words = hot_buf
    st.woff = woff
    st.word_off_host = offs
    st._kaillm_host_experts = (alias, host)
    st._kaillm_cold_experts = tuple(e for e, *_ in layout.cold)
    del words
    return cold_bytes


def plan_placement(stages_by_layer, profile, settings: OffloadSettings, top_k: int):
    """``(plans, cold_bytes, pcie_bytes_per_decode_token)`` for stages ``[layer] -> [stage...]``.

    Pure arithmetic on ``word_off_host`` and ``words.numel()``: no allocation.
    """
    plans = []
    cold_total = 0
    pcie = 0.0
    for layer, stages in enumerate(stages_by_layer):
        if not stages:
            continue
        scores = layer_scores(profile, layer, settings.prefill_weight)
        hot = hot_experts(scores, settings.coverage, settings.min_routes)
        tokens = decode_tokens(profile, layer, top_k)
        for st in stages:
            layout = split_layout(st.word_off_host, int(st.words.numel()), hot)
            cold_total += 4 * layout.cold_words
            if tokens > 0:
                pcie += sum(profile[DECODE][layer][e] * 4 * n for e, _s, n, _d in layout.cold) / tokens
            plans.append((layer, st, hot))
    return plans, cold_total, pcie


def apply_placement(stages_by_layer, profile, settings: OffloadSettings, mem_available: int,
                    cgroup_headroom: int | None, top_k: int) -> dict:
    """Split every stage per the profile; returns a summary for the log."""
    plans, cold_total, pcie = plan_placement(stages_by_layer, profile, settings, top_k)
    room = host_room(mem_available, cgroup_headroom)
    summary: dict = {"planned_cold_bytes": cold_total, "host_room_bytes": room, "freed_bytes": 0, "stages": 0,
               "pcie_bytes_per_decode_token": pcie}
    if cold_total == 0:
        return summary
    if not host_fits(cold_total, room, settings.host_reserve_bytes):
        summary["refused"] = "host memory"
        return summary
    import torch

    for _layer, st, hot in plans:
        try:
            freed = split_stage(st, hot, settings)
        except Exception:  # noqa: BLE001 - the stage keeps its VRAM copy
            logger.exception("Qwen4 expert offload: split failed, remaining stages stay in VRAM")
            summary["error"] = "split failed"
            break
        if freed:
            summary["freed_bytes"] += freed
            summary["stages"] += 1
    torch.cuda.empty_cache()
    return summary


class ActivationProfiler:
    """GPU route counters ``[2, L, E]`` saved to a JSON file by a background thread.

    One extra bin per row takes the routes the kernels skip (negative ids, pruned experts):
    no out-of-range ``index_add_`` and no boolean mask, so ``count`` never synchronises.
    """

    def __init__(self, key: str, num_layers: int, E: int, device, path: str, every_s: float):
        import threading

        import torch

        self.key, self.L, self.E, self.path, self.every_s = key, num_layers, E, path, every_s
        self.counts = torch.zeros((len(PHASES), num_layers, E + 1), dtype=torch.int64, device=device)
        self._pinned = torch.empty_like(self.counts, device="cpu").pin_memory()
        self._stream = torch.cuda.Stream(device=device)
        self._event = torch.cuda.Event()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="kaillm-moe-profile", daemon=True)
        self._thread.start()

    def count(self, layer: int, phase: int, ids) -> None:
        import torch

        flat = ids.reshape(-1).to(torch.int64)
        flat = torch.where((flat >= 0) & (flat < self.E), flat, torch.full_like(flat, self.E))
        self.counts[phase, layer].index_add_(0, flat, torch.ones_like(flat))

    def snapshot(self, timeout_s: float = 5.0) -> list | None:
        """Copy the counters on a side stream into pinned memory; poll, never synchronise."""
        import time

        import torch

        with self._lock:
            with torch.cuda.stream(self._stream):
                self._pinned.copy_(self.counts, non_blocking=True)
                self._event.record(self._stream)
            deadline = time.monotonic() + timeout_s
            while not self._event.query():
                if time.monotonic() > deadline:
                    return None
                time.sleep(0.01)
            return [[row[: self.E] for row in phase] for phase in self._pinned.tolist()]

    def save(self) -> bool:
        data = self.snapshot()
        if data is None:
            return False
        save_profile(self.path, {self.key: data}, self.E)
        return True

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            try:
                self.save()
            except Exception:  # noqa: BLE001 - a profile must never stop serving
                logger.exception("Qwen4 expert profile: snapshot failed")

    def close(self) -> None:
        self._stop.set()
        try:
            self.save()
        except Exception:  # noqa: BLE001
            logger.exception("Qwen4 expert profile: final snapshot failed")
