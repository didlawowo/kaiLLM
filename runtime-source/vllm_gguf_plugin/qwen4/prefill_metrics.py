# SPDX-License-Identifier: Apache-2.0
"""Prometheus metrics of the QSA prefill workspace fallback (see `prefill_workspace`).

vLLM v1 serves `/metrics` from the API server and collects the engine process' registry through
`PROMETHEUS_MULTIPROC_DIR` (`vllm/v1/metrics/prometheus.py`). Creating the counters in the engine
process is therefore enough for them to appear in `/metrics`.

Two series:

- ``kaillm_qwen4_prefill_workspace_recoveries_total{kind}`` — one per recovery,
  ``kind=retry`` when freeing PyTorch's reserve was enough, ``kind=smaller`` when a smaller
  logits workspace was used;
- ``kaillm_qwen4_prefill_workspace_budget_mib`` — the budget in MiB in use after the last
  recovery. It only moves when the fallback fires: the stock budget is not re-read here.

Without ``prometheus_client`` (CPU test environments) the module is inert and returns False.
A metric must never break a prefill: the hook is wrapped in `prefill_workspace`.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

RECOVERIES_METRIC = "kaillm_qwen4_prefill_workspace_recoveries_total"
BUDGET_METRIC = "kaillm_qwen4_prefill_workspace_budget_mib"

_INSTALLED = False


def install() -> bool:
    """Register the metrics and the recovery hook. False when prometheus_client is absent."""
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        from prometheus_client import Counter, Gauge
    except ImportError:
        logger.debug("prometheus_client absent: QSA prefill workspace metrics disabled")
        return False

    from . import prefill_workspace as pw

    recoveries = Counter(
        RECOVERIES_METRIC,
        "QSA prefill workspace recoveries after a CUDA out of memory",
        ["kind"],
    )
    budget = Gauge(
        BUDGET_METRIC,
        "QSA prefill logits workspace budget in MiB after the last recovery",
    )

    def hook(budget_mib: int | None, how: str) -> None:
        recoveries.labels("retry" if budget_mib is None else "smaller").inc()
        if budget_mib is not None:
            budget.set(budget_mib)

    pw.set_recovery_hook(hook)
    _INSTALLED = True
    logger.info("Qwen4 QSA prefill workspace: metrics %s and %s registered",
                RECOVERIES_METRIC, BUDGET_METRIC)
    return True
