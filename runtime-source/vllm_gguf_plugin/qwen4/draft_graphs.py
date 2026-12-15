# SPDX-License-Identifier: Apache-2.0
"""Where the Qwen4-Exp MTP draft keeps its experts, and which draft CUDA graphs are captured.

Why MTP failed to capture (r10, 3090 with vision and the pinned Engram table)
-----------------------------------------------------------------------------
The draft is loaded after the target. By then the target, the vision tower and the
Engram staging have taken most of the VRAM, so the automatic GGUF expert offload
(``weights_adapter.qwen4._maybe_plan_cpu_expert_offload``) sends the draft's routed
experts to host RAM. Those experts run through ``_apply_cpu_offloaded_gguf_moe``, which
copies the active expert ids to the CPU (``unique_e.to("cpu")``) and waits on staging
events. Inside a FULL graph capture that host sync is refused
(``CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`` from ``cuStreamSynchronize``); the draft prefill
is simply the first draft graph to be captured. The fallback that would make it
eager (``_downgrade_cudagraph_mode_for_eager_breaks``) only looks at the target's
parameters, never at the draft's. Under PIECEWISE + breakable graphs the same function is
an eager break inside the speculator's own capture, which nests captures in the allocator.

Fix, in two parts:

1. the draft experts stay in VRAM when they fit (``mtp_keeps_experts_in_vram``): one MoE
   layer, a few hundred MiB taken from the KV pool instead of a PCIe trip per draft token;
2. if they are on the host anyway, the draft runs eager instead of crashing the capture,
   while the target keeps its decode graphs (``draft_graph_policy``).

``KAILLM_QWEN4_DRAFT_GRAPHS`` overrides the policy without a new image:
``auto`` (default), ``all`` (stock vLLM: capture draft prefill and decode),
``decode`` (draft prefill eager, draft decode captured), ``none`` (draft fully eager).
``KAILLM_QWEN4_MTP_EXPERT_OFFLOAD=1`` restores the previous draft expert placement.

This module has no vLLM import so the rules can be tested on CPU.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

DRAFT_GRAPHS_ENV = "KAILLM_QWEN4_DRAFT_GRAPHS"
MTP_EXPERT_OFFLOAD_ENV = "KAILLM_QWEN4_MTP_EXPERT_OFFLOAD"
MTP_EXPERT_MARGIN_ENV = "KAILLM_QWEN4_MTP_EXPERT_MARGIN_MIB"
DEFAULT_MTP_EXPERT_MARGIN_MIB = 512

# What each draft CUDA graph manager may capture.
CAPTURE_ALL = "all"
PREFILL_EAGER = "decode"
DRAFT_EAGER = "none"
_POLICIES = ("auto", CAPTURE_ALL, PREFILL_EAGER, DRAFT_EAGER)

_ON = ("1", "true", "yes", "on")


def mtp_keeps_experts_in_vram(
    free_bytes: int, expert_bytes: int, environ: Mapping[str, str] | None = None
) -> bool:
    """True when the MTP draft's routed experts should stay on the GPU.

    They stay unless ``KAILLM_QWEN4_MTP_EXPERT_OFFLOAD`` asks for the old placement, or
    the free VRAM cannot hold them plus a margin (default 512 MiB) for the load itself.
    """
    env = os.environ if environ is None else environ
    if env.get(MTP_EXPERT_OFFLOAD_ENV, "auto").strip().lower() in _ON:
        return False
    try:
        margin_mib = int(env.get(MTP_EXPERT_MARGIN_ENV, DEFAULT_MTP_EXPERT_MARGIN_MIB))
    except ValueError as exc:
        raise ValueError(f"{MTP_EXPERT_MARGIN_ENV} must be an integer number of MiB") from exc
    return free_bytes >= expert_bytes + max(0, margin_mib) * (1 << 20)


def draft_graph_policy(
    has_host_experts: bool, environ: Mapping[str, str] | None = None
) -> tuple[str, str]:
    """Return (policy, reason) for the draft CUDA graphs.

    ``auto`` keeps vLLM's capture unless the draft has host-RAM experts, whose host
    sync cannot be captured: then the whole draft runs eager.
    """
    env = os.environ if environ is None else environ
    value = env.get(DRAFT_GRAPHS_ENV, "auto").strip().lower() or "auto"
    if value not in _POLICIES:
        raise ValueError(
            f"{DRAFT_GRAPHS_ENV}={value!r}: expected one of {', '.join(_POLICIES)}"
        )
    if value != "auto":
        return value, f"{DRAFT_GRAPHS_ENV}={value}"
    if has_host_experts:
        return DRAFT_EAGER, "MTP draft experts are in host RAM (host sync cannot be captured)"
    return CAPTURE_ALL, "draft experts on the GPU"


def module_has_host_experts(model) -> bool:
    """True when a routed-expert weight of ``model`` lives in host RAM."""
    for name, param in model.named_parameters():
        if getattr(param, "_kaillm_cpu_offload", False):
            return True
        if name.endswith(("w13_qweight", "w2_qweight")) and param.device.type == "cpu":
            return True
    return False
