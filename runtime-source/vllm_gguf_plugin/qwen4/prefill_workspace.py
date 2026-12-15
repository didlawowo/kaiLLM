# SPDX-License-Identifier: Apache-2.0
"""Keep the QSA prefill indexer alive when its logits workspace no longer fits in VRAM.

Why the engine died (r11, 3090 with vision, Engram table and the MTP draft)
--------------------------------------------------------------------------
``qsa_select_paged_prefill`` (release archive, ``ops/qsa_indexer.py``) always allocates
its worst-case logits workspace, ``VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`` (512 MiB by
default), on every prefill, "to avoid memory fragmentation". With the MTP draft
loaded the card had 469 MiB free plus 531 MiB reserved but unused by PyTorch, so the
first real request raised ``torch.OutOfMemoryError`` and killed the engine.

The workspace size only decides how many query rows are scored per chunk: a smaller
budget gives the same block selection in more chunks (and a 2048-token prefill at
64k context needs about 128 MiB, so one chunk anyway). Shrinking it is lossless.

``KAILLM_QWEN4_PREFILL_WORKSPACE`` chooses what happens on an OOM:

- ``auto`` (default): the first call is the stock call. On an OOM, free PyTorch's
  unused reserve (``torch.cuda.empty_cache()``) and retry once, then halve the budget
  down to ``KAILLM_QWEN4_PREFILL_WORKSPACE_MIN_MIB`` (default 64). A budget that had to
  be lowered stays lowered for the next prefills, so a full card pays the exception
  once, not on every request. Each recovery is counted and logged as a WARNING.
- ``strict``: the stock call, an OOM kills the engine (behaviour before r12).
- ``off``: every prefill uses the minimum budget from the start.

An OOM during a CUDA graph capture is never retried. The same module sets
``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` for the server process unless the
container already sets an allocator configuration (``set_default_allocator_conf``).

This module has no vLLM import so the rules can be tested on CPU.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from typing import Any

logger = logging.getLogger(__name__)

PREFILL_WORKSPACE_ENV = "KAILLM_QWEN4_PREFILL_WORKSPACE"
PREFILL_WORKSPACE_MIN_ENV = "KAILLM_QWEN4_PREFILL_WORKSPACE_MIN_MIB"
DEFAULT_MIN_MIB = 64
# Stock logits workspace of `qsa_select_paged_prefill` when the release exposes no
# `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`; 512 MiB is the value of the pinned release.
DEFAULT_STOCK_MIB = 512

AUTO = "auto"
STRICT = "strict"
SMALL = "off"
_MODES = (AUTO, STRICT, SMALL)

# Allocator variables read by PyTorch (and by vLLM's alloc_conf helpers), first match wins.
ALLOC_CONF_ENV_VARS = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")
DEFAULT_ALLOC_CONF = "expandable_segments:True"


def prefill_workspace_mode(environ: Mapping[str, str] | None = None) -> str:
    """Return the validated ``KAILLM_QWEN4_PREFILL_WORKSPACE`` value (``auto`` if unset)."""
    env = os.environ if environ is None else environ
    value = env.get(PREFILL_WORKSPACE_ENV, AUTO).strip().lower() or AUTO
    if value not in _MODES:
        raise ValueError(f"{PREFILL_WORKSPACE_ENV}={value!r}: expected one of {', '.join(_MODES)}")
    return value


def minimum_budget_mib(environ: Mapping[str, str] | None = None) -> int:
    """Return the smallest logits budget the fallback may use, in MiB (at least 1)."""
    env = os.environ if environ is None else environ
    raw = env.get(PREFILL_WORKSPACE_MIN_ENV, str(DEFAULT_MIN_MIB))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{PREFILL_WORKSPACE_MIN_ENV} must be an integer number of MiB") from exc
    return max(1, value)


def stock_budget_mib(envs, fallback_mib: int = DEFAULT_STOCK_MIB) -> int:
    """Stock logits budget read from the release's `vllm.envs`, or ``fallback_mib``.

    The release exposes ``VLLM_SPARSE_INDEXER_MAX_LOGITS_MB``. A later release that renames or
    drops it must not stop the server from starting: this is a fallback path, not a hard
    dependency. Nothing here imports vLLM, so ``envs`` can be any object with attributes.
    """
    raw = getattr(envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", None)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return fallback_mib


_recovery_hook: Callable[[int | None, str], None] | None = None


def set_recovery_hook(hook: Callable[[int | None, str], None] | None) -> None:
    """Register what to do on each recovery (metrics, for instance); ``None`` removes it."""
    global _recovery_hook
    _recovery_hook = hook


def fallback_budgets_mib(start_mib: int, min_mib: int) -> Iterator[int]:
    """Halve ``start_mib`` down to ``min_mib``; the last budget tried is always ``min_mib``."""
    budget = start_mib // 2
    while budget > min_mib:
        yield budget
        budget //= 2
    yield min_mib


class PrefillWorkspaceGuard:
    """Run the prefill indexer, retrying with a smaller logits workspace after a CUDA OOM.

    ``call(budget_mib)`` runs the indexer once; ``None`` means the stock budget. The
    caller supplies how to free the allocator reserve, which exceptions are OOMs and
    whether a CUDA graph is being captured, so the policy runs on CPU in tests.
    """

    def __init__(
        self,
        mode: str,
        default_mib: int,
        min_mib: int,
        *,
        empty_cache: Callable[[], None],
        oom_types: tuple[type[BaseException], ...],
        capturing: Callable[[], bool] = lambda: False,
    ) -> None:
        if mode not in _MODES:
            raise ValueError(f"{PREFILL_WORKSPACE_ENV}={mode!r}: expected one of {', '.join(_MODES)}")
        self.mode = mode
        self.default_mib = max(1, int(default_mib))
        self.min_mib = max(1, min(int(min_mib), self.default_mib))
        self.budget_mib: int | None = self.min_mib if mode == SMALL else None
        self.recoveries = 0
        self._empty_cache = empty_cache
        self._oom_types = oom_types
        self._capturing = capturing

    def _attempt(self, call: Callable[[int | None], Any], budget_mib: int | None):
        """Return (True, result) or (False, oom); any other error propagates."""
        try:
            return True, call(budget_mib)
        except self._oom_types as exc:
            if self._capturing():
                raise
            # Keep only the exception: the traceback holds the failed call's frames.
            return False, exc.with_traceback(None)

    def run(self, call: Callable[[int | None], Any]):
        if self.mode == STRICT:
            return call(None)
        if self.budget_mib is not None:
            ok, result = self._attempt(call, self.budget_mib)
            if ok:
                return result
            failed_mib = self.budget_mib
        else:
            ok, result = self._attempt(call, None)
            if ok:
                return result
            # Out of the except block: free the reserve PyTorch keeps, retry the stock budget.
            self._empty_cache()
            ok, result = self._attempt(call, None)
            if ok:
                self._recovered(None, "after freeing the PyTorch reserve")
                return result
            failed_mib = self.default_mib
        last_oom = result
        if failed_mib <= self.min_mib:
            raise last_oom
        for budget_mib in fallback_budgets_mib(failed_mib, self.min_mib):
            self._empty_cache()
            ok, result = self._attempt(call, budget_mib)
            if ok:
                self.budget_mib = budget_mib
                self._recovered(budget_mib, "with a smaller logits workspace")
                return result
            last_oom = result
        raise last_oom

    def _recovered(self, budget_mib: int | None, how: str) -> None:
        self.recoveries += 1
        logger.warning(
            "QSA prefill workspace: CUDA out of memory at %d MiB, recovered %s (budget=%s MiB, "
            "recoveries=%d). The card is too full for the stock workspace; %s=strict restores "
            "the old behaviour.",
            self.default_mib,
            how,
            self.default_mib if budget_mib is None else budget_mib,
            self.recoveries,
            PREFILL_WORKSPACE_ENV,
        )
        if _recovery_hook is not None:
            try:
                _recovery_hook(self.budget_mib, how)
            except Exception:  # noqa: BLE001 - a metric must never break a prefill
                logger.exception("QSA prefill workspace: recovery hook failed")


def set_default_allocator_conf(environment: MutableMapping[str, str]) -> bool:
    """Set ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` unless one is already given.

    A value already present, even empty, is the user's choice and is kept: an empty
    ``PYTORCH_CUDA_ALLOC_CONF`` or ``expandable_segments:False`` turns this off without
    a new image. Returns True when the default was added.
    """
    if any(name in environment for name in ALLOC_CONF_ENV_VARS):
        return False
    environment["PYTORCH_CUDA_ALLOC_CONF"] = DEFAULT_ALLOC_CONF
    return True
