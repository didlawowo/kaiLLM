# SPDX-License-Identifier: Apache-2.0
"""Fused QSA prepare on sm_86 with an FP8 main K/V cache (opt-in).

Why the fused prepare is off on an RTX 3090
-------------------------------------------
``Qwen4ExpQSAAttention`` fuses, in one Triton launch per QSA layer, the indexer Q norm/RoPE,
the K compression and raw-state ring, the main QK-norm/RoPE, the gate copy and the main K/V
cache write (``qsa_prepare``). The release turns it off when the cache is FP8 below sm_89,
because Triton cannot emit an ``fp8e4nv`` pointer there. The layer then takes the unfused
path: a dozen small launches per layer, all eager (``_run_qsa`` is an eager break of the
CUDA graphs), on every decode step.

``qsa_prepare_sm86_kernel.py`` is the same kernel with the FP8 cache passed as its ``uint8``
storage and the E4M3FN bytes computed with integer arithmetic (``_encode_e4m3``).

``KAILLM_QWEN4_QSA_PREPARE_CUDA`` chooses the path:

- ``off`` (default, and when unset or invalid): release behaviour, nothing is patched;
- ``auto``: on a device of compute capability exactly 8.6, with an FP8 main cache, a BF16
  model and both release fusions on, the layer uses the sm_86 kernel once a one-time GPU
  self-test of the encoder has matched PyTorch's FP8 cast. Anything else keeps the release
  path, with the reason logged once.

If the sm_86 launch raises (compilation, resources), the error is logged once and every
following call runs the release kernel on a BF16 scratch cache, then writes the FP8 bytes
with PyTorch. The layer flag is never flipped after construction: ``torch.compile`` has
already traced ``forward`` with it.

The rules below import neither vLLM nor Triton, so they are tested on CPU.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)

QSA_PREPARE_ENV = "KAILLM_QWEN4_QSA_PREPARE_CUDA"
AUTO = "auto"
OFF = "off"
_MODES = (AUTO, OFF)
SM86 = (8, 6)
E4M3_MAX = 448.0


def prepare_mode(environ: Mapping[str, str] | None = None) -> str:
    """Return ``auto`` or ``off``; unset, empty or unknown values give ``off``."""
    env = os.environ if environ is None else environ
    value = env.get(QSA_PREPARE_ENV, OFF).strip().lower() or OFF
    if value not in _MODES:
        logger.warning(
            "%s=%r is not one of %s: the release QSA prepare is kept",
            QSA_PREPARE_ENV,
            value,
            ", ".join(_MODES),
        )
        return OFF
    return value


def route_decision(
    mode: str,
    capability: tuple[int, int] | None,
    *,
    kv_cache_is_uint8: bool,
    model_is_bf16: bool,
    fused_qk_norm_rope_gate: bool,
    fused_pre_indexer: bool,
    already_fused: bool,
) -> tuple[bool, str]:
    """Decide whether a QSA layer takes the sm_86 kernel, and say why not."""
    if mode != AUTO:
        return False, f"{QSA_PREPARE_ENV}={mode}"
    if already_fused:
        return False, "the release fused prepare is already on"
    if capability != SM86:
        return False, f"compute capability {capability} is not 8.6"
    if not kv_cache_is_uint8:
        return False, "main K/V cache is not FP8"
    if not model_is_bf16:
        return False, "model dtype is not bfloat16"
    if not fused_qk_norm_rope_gate:
        return False, "fused QK-norm/RoPE/gate is off"
    if not fused_pre_indexer:
        return False, "fused pre-indexer is off"
    return True, "sm_86 FP8 cache"


def encode_e4m3_reference(x: np.ndarray) -> np.ndarray:
    """NumPy mirror of the kernel's ``_encode_e4m3``: FP32 -> E4M3FN byte.

    Round half to even, saturate to +-448, NaN -> 0x7F with the sign bit kept.
    """
    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32).astype(np.int64)
    sign = (bits >> 24) & 0x80
    is_nan = np.isnan(x)
    with np.errstate(invalid="ignore"):
        a = np.minimum(np.abs(x), np.float32(E4M3_MAX)).astype(np.float32)
    abits = a.view(np.uint32).astype(np.int64)
    exp32 = abits >> 23
    rounded = abits + 0x7FFFF + ((abits >> 20) & 1)
    normal = (rounded >> 20) - 960
    mant = (abits & 0x7FFFFF) | 0x800000
    shift = np.clip(141 - exp32, 1, 25)
    q = mant >> shift
    rem = mant - (q << shift)
    half = np.left_shift(1, shift - 1)
    q = q + ((rem > half) | ((rem == half) & ((q & 1) == 1))).astype(np.int64)
    code = np.where(exp32 < 121, q, normal)
    code = np.where(is_nan, 0x7F, code)
    return (code | sign).astype(np.uint8)


def torch_e4m3_bytes(x: torch.Tensor) -> torch.Tensor:
    """PyTorch's FP8 cast with saturation, as the release cache write stores it."""
    return x.float().clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)


def selftest_inputs(device: torch.device | str = "cpu") -> torch.Tensor:
    """Every BF16 value, plus FP32 values on and around E4M3 rounding ties."""
    every_bf16 = torch.arange(-(1 << 15), 1 << 15, dtype=torch.int32).to(torch.int16)
    values = every_bf16.view(torch.bfloat16).float()
    # Midpoints between consecutive E4M3 codes and one FP32 ulp either side.
    codes = torch.arange(0, 0x7F, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    mids = (codes[:-1] + codes[1:]) / 2
    ulp_bits = mids.view(torch.int32)
    ties = torch.cat([mids, (ulp_bits + 1).view(torch.float32), (ulp_bits - 1).view(torch.float32)])
    extra = torch.tensor([0.0, -0.0, 464.0, -464.0, 480.0, 1e30, float("inf"), -float("inf")])
    out = torch.cat([values, ties, -ties, extra])
    return out.to(device)


def bytes_match(got: torch.Tensor, x: torch.Tensor) -> tuple[bool, int]:
    """Compare encoder bytes with PyTorch's cast; NaN inputs must give a NaN code."""
    want = torch_e4m3_bytes(x)
    nan = torch.isnan(x)
    finite_bad = (got != want) & ~nan
    nan_bad = nan & ((got & 0x7F) != 0x7F)
    bad = int((finite_bad | nan_bad).sum().item())
    return bad == 0, bad


def write_fp8_rows(
    cache_u8: torch.Tensor,
    rows: torch.Tensor,
    slots: torch.Tensor,
    k_scale: float,
    v_scale: float,
) -> None:
    """Write BF16 ``[K | V]`` rows into an FP8 cache viewed as ``uint8``, without host sync.

    ``cache_u8`` is ``(blocks, page, kv_heads, 2 * head_dim)``, ``rows`` is
    ``(tokens, kv_heads, 2 * head_dim)``; a negative slot is skipped. Skipped tokens add a
    zero delta to slot 0 with ``accumulate=True`` (uint8 wraps), so a real write to slot 0 in
    the same call still lands exactly and no ``nonzero`` (host sync) is needed.
    """
    if rows.shape[0] == 0:
        return
    page = cache_u8.shape[1]
    head_dim = cache_u8.shape[-1] // 2
    values = rows.float()
    values = torch.cat([values[..., :head_dim] / k_scale, values[..., head_dim:] / v_scale], -1)
    codes = torch_e4m3_bytes(values)
    valid = slots >= 0
    safe = torch.where(valid, slots, torch.zeros_like(slots)).long()
    blocks = safe // page
    offsets = safe % page
    old = cache_u8[blocks, offsets]
    delta = torch.where(valid.view(-1, 1, 1), codes - old, torch.zeros_like(old))
    cache_u8.index_put_((blocks, offsets), delta, accumulate=True)


def prepare_on_bf16_scratch(
    release_prepare: Callable[..., Any], args: tuple, kwargs: dict[str, Any]
) -> Any:
    """Run the release kernel on a BF16 scratch cache, then store the FP8 bytes in PyTorch."""
    cache = kwargs["main_kv_cache"]
    qkv = kwargs["main_qkv"]
    slots = kwargs["main_slot_mapping"]
    num_tokens = qkv.shape[0]
    if num_tokens == 0:
        return release_prepare(*args, **kwargs)
    heads, width = cache.shape[2], cache.shape[3]
    scratch = qkv.new_empty((num_tokens, 1, heads, width))
    rows = torch.arange(num_tokens, device=slots.device, dtype=slots.dtype)
    scratch_slots = torch.where(slots >= 0, rows, torch.full_like(rows, -1))
    outputs = release_prepare(
        *args,
        **{
            **kwargs,
            "main_kv_cache": scratch,
            "main_slot_mapping": scratch_slots,
            "main_k_scale": 1.0,
            "main_v_scale": 1.0,
        },
    )
    write_fp8_rows(
        cache.view(torch.uint8),
        scratch[:, 0],
        slots,
        float(kwargs["main_k_scale"]),
        float(kwargs["main_v_scale"]),
    )
    return outputs


def _load_kernel() -> Callable[..., Any]:
    from .qsa_prepare_sm86_kernel import qsa_prepare_sm86

    return qsa_prepare_sm86


def _run_selftest(device: torch.device) -> bool:
    """Encode the self-test values on the GPU and compare with PyTorch's cast."""
    try:
        from .qsa_prepare_sm86_kernel import encode_e4m3

        x = selftest_inputs(device)
        got = encode_e4m3(x)
        ok, bad = bytes_match(got, x)
    except Exception:
        logger.exception("Qwen4 QSA prepare sm86: encoder self-test failed to run")
        return False
    if not ok:
        logger.error(
            "Qwen4 QSA prepare sm86: encoder self-test mismatched %d of %d values", bad, x.numel()
        )
        return False
    logger.info(
        "Qwen4 QSA prepare sm86: encoder self-test passed on %d values (outcome=success)",
        x.numel(),
    )
    return True


@dataclass
class Sm86PrepareRoute:
    """Process-wide state of the sm_86 prepare: enabled layers, self-test, kernel health."""

    mode: str = OFF
    enabled_layers: int = 0
    kernel_broken: bool = False
    kernel_used: bool = False
    load_kernel: Callable[[], Callable[..., Any]] = _load_kernel
    run_selftest: Callable[[torch.device], bool] = _run_selftest
    _selftest: dict[str, bool] = field(default_factory=dict)
    _reasons_logged: set[str] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def selftest_passed(self, device: torch.device) -> bool:
        key = str(device)
        with self._lock:
            if key not in self._selftest:
                self._selftest[key] = self.run_selftest(device)
            return self._selftest[key]

    def log_skip_once(self, reason: str) -> None:
        if reason not in self._reasons_logged:
            self._reasons_logged.add(reason)
            logger.info("Qwen4 QSA prepare sm86: release path kept (%s)", reason)

    def maybe_enable(self, layer: Any, capability: tuple[int, int] | None, device: Any) -> bool:
        """Turn the fused prepare on for ``layer`` when the sm_86 route applies."""
        if getattr(layer, "kv_packed_layout", None) is not None:
            if self.mode == AUTO:
                self.log_skip_once("packed K/V cache: the fused writer only stores plain fp8")
            return False
        indexer = getattr(layer, "indexer", None)
        wanted, reason = route_decision(
            self.mode,
            capability,
            kv_cache_is_uint8=getattr(layer, "kv_cache_torch_dtype", None) == torch.uint8,
            model_is_bf16=getattr(indexer, "indexer_dtype", torch.bfloat16) == torch.bfloat16,
            fused_qk_norm_rope_gate=bool(getattr(layer, "use_fused_qk_norm_rope_gate", False)),
            fused_pre_indexer=bool(getattr(indexer, "use_fused_pre_indexer", False)),
            already_fused=bool(getattr(layer, "use_fused_qsa_prepare", False)),
        )
        if not wanted:
            if self.mode == AUTO:
                self.log_skip_once(reason)
            return False
        if not self.selftest_passed(torch.device(device)):
            self.log_skip_once("encoder self-test failed")
            return False
        layer.use_fused_qsa_prepare = True
        self.enabled_layers += 1
        if self.enabled_layers == 1:
            logger.info("Qwen4 QSA prepare sm86: fused prepare enabled on the FP8 cache")
        return True

    def dispatch(self, release_prepare: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
        """Replacement for the indexer's ``qsa_prepare``."""
        cache = kwargs.get("main_kv_cache")
        if (
            self.enabled_layers == 0
            or cache is None
            or cache.dtype not in (torch.float8_e4m3fn, torch.uint8)
        ):
            return release_prepare(*args, **kwargs)
        if not self.kernel_broken:
            try:
                kernel = self.load_kernel()
                outputs = kernel(*args, **{**kwargs, "main_kv_cache": cache.view(torch.uint8)})
            except Exception:
                # A Python exception means nothing was launched: fall back for good.
                self.kernel_broken = True
                logger.exception(
                    "Qwen4 QSA prepare sm86: kernel failed, release kernel on a BF16 scratch "
                    "cache from now on"
                )
            else:
                if not self.kernel_used:
                    self.kernel_used = True
                    logger.info("Qwen4 QSA prepare sm86: first kernel launch (outcome=success)")
                return outputs
        return prepare_on_bf16_scratch(release_prepare, args, kwargs)


__all__ = [
    "AUTO",
    "OFF",
    "QSA_PREPARE_ENV",
    "SM86",
    "Sm86PrepareRoute",
    "bytes_match",
    "encode_e4m3_reference",
    "prepare_mode",
    "prepare_on_bf16_scratch",
    "route_decision",
    "selftest_inputs",
    "torch_e4m3_bytes",
    "write_fp8_rows",
]
