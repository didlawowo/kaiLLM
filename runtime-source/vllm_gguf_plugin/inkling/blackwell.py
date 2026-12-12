# SPDX-License-Identifier: Apache-2.0
"""The one switch of Inkling 2 Mini's Blackwell kernels: CUDA MoE kernels for all 21 GGML quant types,
the fast ITQ expert kernels (128B-coalesced decode, split-K GEMV, int8 prefill, fused epilogues), the fused
CUDA glue / attention kernels, the zero-workspace convolutions and the lighter profile run.

KAILLM_INKLING_BLACKWELL_FAST:
  auto (default)  on for Ampere sm_86 (RTX 3080 / 3090 / 3060) and Blackwell sm_120 (RTX 5090 / 5080 / PRO 6000)
                  and sm_121 (DGX Spark GB10); every other GPU runs main's paths;
  1               on for every GPU the native builds support (sm_86 / sm_120 / sm_121);
  0               off everywhere.
The per-path switches (KAILLM_INKLING_FUSED_MIX, KAILLM_INKLING_FAST_IQ_MOE, ...) still turn one path off while this
switch is on.  Code that checks enabled() takes main's code when it returns False.

Off as well, for every step of the process (singleton decode included), while a row-stable DSpark verifier mode is
enabled: the chimachima XS verifier (KAILLM_INKLING_CHIMA_XS_ROW_STABLE_DS5=1, RTX 5090) or a DGX Spark DSpark5 row
mode (KAILLM_SPARK_DSPARK5_ROW_* / MIXTURE_FMA4 / CHIMACHIMA_*=1).  Their verification rows reproduce main's singleton
arithmetic, so singleton decode must keep it.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

import torch

ENV = "KAILLM_INKLING_BLACKWELL_FAST"
TARGET = (12, 0)
TARGETS = frozenset(((7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), (12, 1)))
# Turing sm_75 GPUs based on TU116 / TU117 lack Tensor Cores (any mma.sync / wmma PTX traps with illegal instruction).
_NO_TC_TURING_RE = re.compile(
    r"\b(?:GTX\s*16\d\d|T[456]00|T550|T1000|T1200|T2000|MX[45]50|30HX)\b",
    re.IGNORECASE,
)
# row-stable DSpark verifier modes (inkling/chima_verifier.py, inkling/spark_verify_router.py, glue.py, inkling2_loop.py,
# triton_attention.py): any of them set to "1" keeps main's arithmetic everywhere
VERIFIER_ENVS = (
    "KAILLM_INKLING_CHIMA_XS_ROW_STABLE_DS5",
    "KAILLM_SPARK_DSPARK5_ROW_ROUTER", "KAILLM_SPARK_DSPARK5_ROW_POST", "KAILLM_SPARK_DSPARK5_ROW_ATTN_RMS",
    "KAILLM_SPARK_DSPARK5_ROW_EMBEDDING", "KAILLM_SPARK_DSPARK5_ROW_FULL_ROUTER", "KAILLM_SPARK_DSPARK5_ROW_MIXTURE",
    "KAILLM_SPARK_DSPARK5_ROW_SINK", "KAILLM_SPARK_DSPARK5_ROW_DYNAMIC_CONV", "KAILLM_SPARK_DSPARK5_ROW_BIAS",
    "KAILLM_SPARK_DSPARK5_MIXTURE_FMA4", "KAILLM_SPARK_DSPARK5_CHIMACHIMA_XS", "KAILLM_SPARK_DSPARK5_CHIMACHIMA_S",
)


@lru_cache(maxsize=None)
def _capability(index: int):
    try:
        return tuple(torch.cuda.get_device_capability(index))
    except Exception:  # no usable CUDA device (CPU tests, mocks)
        return None


@lru_cache(maxsize=None)
def _device_props(index: int):
    try:
        p = torch.cuda.get_device_properties(index)
        return (
            int(getattr(p, "multi_processor_count", 0)),
            int(getattr(p, "L2_cache_size", 0)),
            int(getattr(p, "total_memory", 0)),
        )
    except Exception:
        return (0, 0, 0)


def _device_index(t) -> int | None:
    device = getattr(t, "device", t)
    if getattr(device, "type", None) != "cuda":
        return None
    index = getattr(device, "index", None)
    if index is None:
        try:
            index = torch.cuda.current_device()
        except Exception:
            return None
    return int(index)


def sm_count(t) -> int:
    idx = _device_index(t)
    return 0 if idx is None else _device_props(idx)[0]


def l2_cache_bytes(t) -> int:
    idx = _device_index(t)
    return 0 if idx is None else _device_props(idx)[1]


def total_memory_bytes(t) -> int:
    idx = _device_index(t)
    return 0 if idx is None else _device_props(idx)[2]


@lru_cache(maxsize=None)
def _device_name(index: int) -> str:
    try:
        return str(torch.cuda.get_device_name(index))
    except Exception:
        return ""


def is_turing(t) -> bool:
    """True on Turing sm_75 GPUs (RTX 20xx TU10x with Tensor Cores; GTX 16xx TU11x without Tensor Cores)."""
    idx = _device_index(t)
    if idx is None:
        return False
    return _capability(idx) == (7, 5)


def has_tensor_cores(t) -> bool:
    """True if the CUDA device executes mma.sync/wmma Tensor Core instructions.

    False on Turing TU116/TU117 GPUs (GTX 1650/1660/1660 Super/1660 Ti, Quadro T400-T2000, MX450/MX550),
    where sm_75 lacks Tensor Core hardware and any MMA PTX traps with an illegal instruction.
    Override with KAILLM_HAS_TENSOR_CORES=0|1 for testing.
    """
    env = os.environ.get("KAILLM_HAS_TENSOR_CORES")
    if env is not None:
        v = env.strip().lower()
        if v in ("0", "false", "no", "off"):
            return False
        if v in ("1", "true", "yes", "on"):
            return True
    idx = _device_index(t)
    if idx is None:
        return False
    cap = _capability(idx)
    if cap is None:
        return False
    if cap >= (8, 0):
        return True
    if cap == (7, 5):
        name = _device_name(idx)
        return not bool(_NO_TC_TURING_RE.search(name))
    return cap >= (7, 0)


def is_ampere(t) -> bool:
    """True on Ampere sm_80/sm_86 GPUs (e.g. A100, RTX 3080, RTX 3090)."""
    idx = _device_index(t)
    if idx is None:
        return False
    cap = _capability(idx)
    return cap in ((8, 0), (8, 6))


def is_gb10(t) -> bool:
    """True on DGX Spark / GB10 (sm_121: 48 SMs, 24 MiB L2, ~273 GB/s unified memory)."""
    idx = _device_index(t)
    if idx is None:
        return False
    cap = _capability(idx)
    return cap == (12, 1)


def trust_me_bro_level() -> int:
    """Return active --trust-me-bro approximation level: 0 (exact), 1 (balanced), 2 (aggressive), 3 (wild)."""
    raw = os.environ.get("KAILLM_TRUST_ME_BRO", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return 0
    if raw in ("true", "yes", "on"):
        return 1
    try:
        val = int(raw)
    except ValueError:
        return 0
    if val <= 0:
        return 0
    return min(val, 3)


def verifier_rows() -> bool:
    """A row-stable DSpark verifier mode is enabled for this process."""
    return any(os.environ.get(name) == "1" for name in VERIFIER_ENVS)


def enabled(t) -> bool:
    """True when the Blackwell paths run for a tensor (or torch.device) t."""
    idx = _device_index(t)
    if idx is None:
        return False
    mode = os.environ.get(ENV, "auto").strip().lower()
    if mode == "0" or verifier_rows():
        return False
    capability = _capability(idx)
    if capability is None:
        return False
    if mode == "1":
        from ..native.cuda_architecture import SUPPORTED
        return capability in SUPPORTED
    return capability in TARGETS
