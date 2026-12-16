# SPDX-License-Identifier: Apache-2.0
"""Qwen4-Exp KV parking in host memory and KV-cache dtype checks (CPU only, no vLLM import).

Parking: vLLM's native KV offloading (``--kv-offloading-size GIB --kv-offloading-backend native``,
OffloadingConnector) copies the blocks of a finished prompt to pinned host memory and loads them back
on a prefix-cache hit, so a conversation evicted from the GPU resumes without recomputing its context.
On Qwen4-Exp it covers every group the model registers except one:

* QSA main KV (FullAttentionSpec) and the compressed-key cache (MLAAttentionSpec): offloaded;
* GDN and PLE short-conv states (MambaSpec): offloaded in vLLM's ``align`` mamba cache mode, which
  vLLM selects when prefix caching is on (one state per retained block boundary);
* the QSA key ring (CircularBufferSpec, ``prefix_cacheable=False``): never offloaded nor matched.
  Cache hits land on block boundaries, multiples of the compression ratio, where the ring holds no
  open group; the request refills it from there, as with plain prefix caching.

Hence parking needs prefix caching, and this module refuses it otherwise. The offload connector is
unverified on hybrid models when ``VLLM_USE_SIMPLE_KV_OFFLOAD`` swaps in SimpleCPUOffloadConnector, so
that combination is refused too.

KV-cache dtype: the QSA attention runs its own kernels and only accepts a BF16 or FP8-e4m3 main KV
cache (compatible-vllm ``models/qwen4_exp/nvidia/qsa.py``: NotImplementedError for any other
``cache_dtype``, and for a ``kv_cache_scheme``). TurboQuant and the other packed dtypes would need new
QSA kernels; they are refused here, before vLLM starts, with a pointer to fp8.

Budget: ``host_budget`` sizes the parking store for N conversations of C tokens and checks the
container limit (Engram table + engine + parking + margin). The per-token size defaults to the
measured BF16 figure (24,576 bytes: 20,480 for the 10 QSA layers' K and V, the rest for the indexer
and the compressed cache); in fp8 only the main K/V halves, the rest is kept at its BF16 size.
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)

GIB = 1 << 30

QSA_KV_CACHE_DTYPES = ("auto", "bfloat16", "fp8", "fp8_e4m3")
FP8_KV_CACHE_DTYPES = ("fp8", "fp8_e4m3")

# Qwen4-35B-A3B (Qwen4-Exp): 40 layers, one full-attention (QSA) layer in four.
FULL_ATTENTION_LAYERS = 10
KV_HEADS = 2
HEAD_DIM = 256
MAIN_KV_BYTES_PER_TOKEN_LAYER_BF16 = 2 * KV_HEADS * HEAD_DIM * 2       # K and V, 2 bytes each
MEASURED_BF16_BYTES_PER_TOKEN = 24_576                                  # 5 GiB for 218,453 tokens
EXTRA_BYTES_PER_TOKEN = MEASURED_BF16_BYTES_PER_TOKEN - FULL_ATTENTION_LAYERS * MAIN_KV_BYTES_PER_TOKEN_LAYER_BF16

# GDN state per conversation: 30 linear layers, conv state (8192 x 3) + recurrent state (32 x 128 x 128),
# counted in fp32 (upper bound), two retained checkpoints per parked conversation.
LINEAR_LAYERS = 30
GDN_STATE_ELEMENTS = 8192 * 3 + 32 * 128 * 128
GDN_STATE_BYTES = LINEAR_LAYERS * GDN_STATE_ELEMENTS * 4
GDN_STATES_PER_CONVERSATION = 2

DEFAULT_ENGRAM_GIB = 10.7
DEFAULT_ENGINE_GIB = 4.0
DEFAULT_MARGIN_GIB = 1.0
DEFAULT_LIMIT_GIB = 26.0

OFFLOAD_SIZE_FLAG = "--kv-offloading-size"
OFFLOAD_BACKEND_FLAG = "--kv-offloading-backend"


def check_kv_cache_dtype(dtype: str | None) -> str:
    """Return the dtype if the QSA attention can use it; refuse TurboQuant and the other packed dtypes."""
    value = (dtype or "auto").lower()
    if value not in QSA_KV_CACHE_DTYPES:
        logger.error("qwen4exp kv cache dtype refused", extra={"kv_cache_dtype": value})
        raise ValueError(
            f"Qwen4-Exp QSA attention supports only a BF16 or FP8-e4m3 KV cache, not {value!r}: "
            "TurboQuant and packed caches would need new QSA kernels. Use --kv-cache-dtype fp8 "
            "to halve the main KV cache (see docs/qwen4-kv-parking.md)."
        )
    return value


def kv_bytes_per_token(dtype: str = "auto", bf16_layers: int = 0) -> int:
    """Bytes of KV cache per token: main K/V scale with the dtype, the indexer/compressed part does not.

    ``bf16_layers`` counts the full-attention layers kept in BF16 by --kv-cache-dtype-skip-layers.
    """
    value = check_kv_cache_dtype(dtype)
    if not 0 <= bf16_layers <= FULL_ATTENTION_LAYERS:
        raise ValueError(f"bf16_layers must be between 0 and {FULL_ATTENTION_LAYERS}")
    if value in FP8_KV_CACHE_DTYPES:
        fp8_layers = FULL_ATTENTION_LAYERS - bf16_layers
        main = (fp8_layers * MAIN_KV_BYTES_PER_TOKEN_LAYER_BF16 // 2
                + bf16_layers * MAIN_KV_BYTES_PER_TOKEN_LAYER_BF16)
    else:
        main = FULL_ATTENTION_LAYERS * MAIN_KV_BYTES_PER_TOKEN_LAYER_BF16
    return main + EXTRA_BYTES_PER_TOKEN


@dataclass(frozen=True)
class HostBudget:
    conversations: int
    context_tokens: int
    bytes_per_token: int
    parking_gib: float          # value for --kv-offloading-size (rounded up to 0.5 GiB)
    gdn_gib: float
    total_gib: float            # Engram + engine + parking + one conversation in flight + margin
    limit_gib: float

    @property
    def fits(self) -> bool:
        return self.total_gib <= self.limit_gib


def host_budget(
    conversations: int = 4,
    context_tokens: int = 65_536,
    dtype: str = "auto",
    bf16_layers: int = 0,
    bytes_per_token: int | None = None,
    engram_gib: float = DEFAULT_ENGRAM_GIB,
    engine_gib: float = DEFAULT_ENGINE_GIB,
    margin_gib: float = DEFAULT_MARGIN_GIB,
    limit_gib: float = DEFAULT_LIMIT_GIB,
) -> HostBudget:
    """Host memory for parking every conversation at once (worst case: none of them on the GPU)."""
    if conversations < 1 or context_tokens < 1:
        raise ValueError("conversations and context_tokens must be positive")
    per_token = bytes_per_token if bytes_per_token is not None else kv_bytes_per_token(dtype, bf16_layers)
    conversation_bytes = context_tokens * per_token
    gdn_bytes = conversations * GDN_STATES_PER_CONVERSATION * GDN_STATE_BYTES
    parking = math.ceil(2 * (conversations * conversation_bytes + gdn_bytes) / GIB) / 2
    total = engram_gib + engine_gib + parking + conversation_bytes / GIB + margin_gib
    budget = HostBudget(conversations, context_tokens, per_token, parking,
                        round(gdn_bytes / GIB, 3), round(total, 2), limit_gib)
    logger.debug("qwen4exp host budget", extra={"budget": budget})
    return budget


def require_budget(budget: HostBudget) -> HostBudget:
    if not budget.fits:
        logger.error("qwen4exp parking budget over the container limit", extra={"budget": budget})
        raise ValueError(
            f"Parking {budget.conversations} x {budget.context_tokens} tokens needs about "
            f"{budget.total_gib} GiB of host memory, over the {budget.limit_gib} GiB container limit: "
            "use --kv-cache-dtype fp8, fewer conversations or a shorter context."
        )
    return budget


def container_memory_limit_gib(path: str | None = None) -> float | None:
    """Container memory limit (cgroup v2 memory.max), or None when unreadable or unbounded."""
    candidates = [path] if path else ["/sys/fs/cgroup/memory.max",
                                      "/sys/fs/cgroup/memory/memory.limit_in_bytes"]
    for candidate in candidates:
        try:
            raw = open(candidate, encoding="ascii", errors="replace").read().strip()
        except OSError:
            continue
        if raw == "max":
            return None
        try:
            value = int(raw)
        except ValueError:
            continue
        if value > 0 and value < (1 << 60):
            return round(value / GIB, 2)
    return None


def _bf16_skip_layers(args) -> int:
    """Couches d'attention gardees en BF16 par --kv-cache-dtype-skip-layers (seuls les indices comptent)."""
    raw = getattr(args, "kv_cache_dtype_skip_layers", None)
    if not raw:
        return 0
    return sum(1 for item in str(raw).split(",") if item.strip().isdigit())


def check_parking_size(size_gib: float, limit_gib: float | None = None,
                       in_flight_tokens: int = 65_536, dtype: str = "auto",
                       bf16_layers: int = 0) -> float:
    """Refuse a parking size that cannot fit in the container next to the Engram table and engine.

    Goes through `require_budget()` (the same guard as the documented budget table): the conversation
    in flight is counted with the dtype actually served -- in fp8 it costs ~42 % less than in BF16,
    and counting it as BF16 would refuse a legitimate fp8 parking.
    """
    limit = limit_gib if limit_gib is not None else (container_memory_limit_gib() or DEFAULT_LIMIT_GIB)
    per_token = kv_bytes_per_token(dtype, bf16_layers)
    in_flight_gib = in_flight_tokens * per_token / GIB
    total = DEFAULT_ENGRAM_GIB + DEFAULT_ENGINE_GIB + float(size_gib) + in_flight_gib + DEFAULT_MARGIN_GIB
    budget = HostBudget(
        conversations=1,
        context_tokens=in_flight_tokens,
        bytes_per_token=per_token,
        parking_gib=float(size_gib),
        gdn_gib=round(GDN_STATES_PER_CONVERSATION * GDN_STATE_BYTES / GIB, 3),
        total_gib=round(total, 2),
        limit_gib=limit,
    )
    require_budget(budget)
    return budget.total_gib


def parking_arguments(size_gib: float) -> list[str]:
    """vLLM arguments that turn on native KV offloading to pinned host memory."""
    if not size_gib > 0:
        raise ValueError("--kv-parking-gib must be positive")
    return [OFFLOAD_SIZE_FLAG, f"{size_gib:g}", OFFLOAD_BACKEND_FLAG, "native"]


def _forwarded_value(forwarded: list[str], flag: str) -> str | None:
    for index, item in enumerate(forwarded):
        if item == flag:
            return forwarded[index + 1] if index + 1 < len(forwarded) else ""
        if item.startswith(flag + "="):
            return item.split("=", 1)[1]
    return None


def plan(args, forwarded: list[str], prefix_caching: bool, environ=None,
         limit_gib: float | None = None) -> list[str]:
    """Checks for a qwen4exp command; returns the vLLM arguments to append (parking), possibly none.

    Parking comes from --kv-parking-gib or from a raw --kv-offloading-size in --extra-vllm-args; both
    go through the same checks, including the container memory budget.
    """
    environ = os.environ if environ is None else environ
    check_kv_cache_dtype(getattr(args, "kv_cache_dtype", "auto"))
    # A raw --kv-cache-dtype in --extra-vllm-args is appended after the plugin's own flag and would
    # win in vLLM: run it through the same QSA check.
    forwarded_dtype = _forwarded_value(forwarded, "--kv-cache-dtype")
    if forwarded_dtype is not None:
        if not forwarded_dtype:
            raise ValueError("--kv-cache-dtype in --extra-vllm-args needs a value")
        check_kv_cache_dtype(forwarded_dtype)
    requested = getattr(args, "kv_parking_gib", None)
    raw = _forwarded_value(forwarded, OFFLOAD_SIZE_FLAG)
    if requested is None and raw is None:
        return []
    if requested is not None and raw is not None:
        raise ValueError(f"Use either --kv-parking-gib or {OFFLOAD_SIZE_FLAG} in --extra-vllm-args")
    if raw is not None:
        if not raw:
            raise ValueError(f"{OFFLOAD_SIZE_FLAG} in --extra-vllm-args needs a positive size in GiB")
        try:
            raw_size = float(raw)
        except ValueError as exc:
            raise ValueError(f"{OFFLOAD_SIZE_FLAG} needs a number of GiB, not {raw!r}") from exc
        if not raw_size > 0:
            raise ValueError(f"{OFFLOAD_SIZE_FLAG} must be positive, not {raw!r}")
    if not prefix_caching:
        raise ValueError(
            "Qwen4-Exp KV parking reloads blocks on a prefix-cache hit and keeps GDN states only in "
            "vLLM's align mamba mode: add --enable-prefix-caching"
        )
    if environ.get("VLLM_USE_SIMPLE_KV_OFFLOAD", "0").strip().lower() not in ("", "0", "false", "no", "off"):
        raise ValueError("VLLM_USE_SIMPLE_KV_OFFLOAD is not verified on Qwen4-Exp hybrid groups: unset it")
    backend = _forwarded_value(forwarded, OFFLOAD_BACKEND_FLAG)
    if backend not in (None, "native"):
        raise ValueError(f"Qwen4-Exp KV parking is verified with {OFFLOAD_BACKEND_FLAG} native only")
    size = float(requested) if requested is not None else raw_size
    check_parking_size(size, limit_gib=limit_gib,
                       dtype=getattr(args, "kv_cache_dtype", "auto"),
                       bf16_layers=_bf16_skip_layers(args))
    if raw is not None:
        logger.info("qwen4exp kv parking from extra vLLM args",
                    extra={"size_gib": raw_size, "outcome": "success"})
        return [] if backend else [OFFLOAD_BACKEND_FLAG, "native"]
    assert requested is not None
    command = parking_arguments(float(requested))
    logger.info("qwen4exp kv parking enabled", extra={"size_gib": requested, "outcome": "success"})
    return command
