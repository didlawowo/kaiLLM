# SPDX-License-Identifier: Apache-2.0
"""Zero-overhead reasoning loop-breaker (`--loop-breaker`) via `lm_head` output bias.

Empirical Track C validation on Qwen4-35B-A3B (both Dondon and Chimachima) showed
that penalizing strictly the 3 pure-hesitation `"Hmm"` tokens (`["Hmm", " Hmm", " hmm"]`,
Qwen4 token IDs `[77264, 85152, 84485]`) by `-2.0` logits eliminates degenerative
hesitation loops (`-83%` to `-91%` `"Hmm"` frequency, `-22%` to `-53%` median tokens,
`-44%` to `-63%` truncation rate) while *improving* reasoning accuracy (`+4.2` to
`+8.3 pp` on quantization-sensitive GPQA/LCB subsets), without suppressing legitimate
self-verification tokens such as `"Wait"`, `"Check"`, or `"Verify"`.

Because the penalty is materialized once as an `lm_head` bias buffer (`_kaillm_output_bias`)
and consumed by vLLM's fused `LogitsProcessor(..., embedding_bias=bias)` in both
`Qwen4ExpForCausalLM.compute_logits` and `Qwen4ExpMTP.compute_logits`, it incurs
zero decoding latency overhead, stays 100% CUDA-graph compatible, maintains exact
draft/target distribution alignment under MTP speculation, and works on any unmodified
checkpoint (BF16, Humming/Dokidoki, suisui, Dondon, Chimachima, or third-party GGUFs).
"""
from __future__ import annotations

import os
from typing import Iterable

# Verified Qwen4-35B-A3B BPE token IDs for ["Hmm", " Hmm", " hmm"] (vocab_size=248320).
QWEN4_HMM3_TOKEN_IDS: tuple[int, ...] = (77264, 85152, 84485)
DEFAULT_HMM3_LAMBDA: float = 2.0
MAX_LOOP_BREAKER_LAMBDA: float = 10.0

_PRESETS: dict[str, tuple[str, float]] = {
    "auto": ("hmm3", 2.0),
    "default": ("hmm3", 2.0),
    "hmm3": ("hmm3", 2.0),
    "mild": ("hmm3", 1.5),
    "strong": ("hmm3", 2.5),
}


def parse_loop_breaker(spec: str | None) -> dict | None:
    """Parse `--loop-breaker` / `KAILLM_LOOP_BREAKER` into a normalized descriptor.

    Accepted values:
      - `None`, `""`, `"off"`, `"none"`, `"0"` -> `None` (disabled; preserves baked GGUF bias)
      - `"hmm3"`, `"auto"`, `"default"` -> `hmm3` with `lam=2.0`
      - `"mild"` -> `hmm3` with `lam=1.5`
      - `"strong"` -> `hmm3` with `lam=2.5`
      - `"hmm3:<lam>"` -> `hmm3` with custom `0 < lam <= 10.0` (e.g. `"hmm3:1.75"`)
      - `"ids:<id1,id2,...>:<lam>"` -> custom token IDs with penalty `0 < lam <= 10.0`
    """
    if spec is None:
        return None
    raw = str(spec).strip()
    if not raw or raw.lower() in ("off", "none", "0", "false", "disabled"):
        return None

    low = raw.lower()
    if low in _PRESETS:
        mode, lam = _PRESETS[low]
        return {
            "mode": mode,
            "lam": lam,
            "token_ids": QWEN4_HMM3_TOKEN_IDS,
            "normalized": f"{mode}:{lam:g}",
        }

    if low.startswith("hmm3:"):
        lam_s = raw.split(":", 1)[1].strip()
        try:
            lam = float(lam_s)
        except ValueError as exc:
            raise ValueError(f"Invalid --loop-breaker lambda in {raw!r}: expected float") from exc
        if not (0.0 < lam <= MAX_LOOP_BREAKER_LAMBDA):
            raise ValueError(
                f"Invalid --loop-breaker lambda {lam} in {raw!r}: must be in (0, {MAX_LOOP_BREAKER_LAMBDA}]"
            )
        return {
            "mode": "hmm3",
            "lam": lam,
            "token_ids": QWEN4_HMM3_TOKEN_IDS,
            "normalized": f"hmm3:{lam:g}",
        }

    if low.startswith("ids:"):
        parts = raw.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(
                f"Invalid --loop-breaker custom IDs spec {raw!r}: expected ids:<id1,id2,...>[:<lam>]"
            )
        id_tokens = [p.strip() for p in parts[1].split(",") if p.strip()]
        if not id_tokens:
            raise ValueError(f"Invalid --loop-breaker spec {raw!r}: at least one token ID is required")
        try:
            ids = tuple(sorted({int(tok) for tok in id_tokens}))
        except ValueError as exc:
            raise ValueError(f"Invalid token ID in --loop-breaker spec {raw!r}") from exc
        if any(tid < 0 for tid in ids):
            raise ValueError(f"Token IDs must be non-negative in --loop-breaker spec {raw!r}")
        if len(parts) == 3:
            try:
                lam = float(parts[2].strip())
            except ValueError as exc:
                raise ValueError(f"Invalid lambda in --loop-breaker spec {raw!r}") from exc
        else:
            lam = DEFAULT_HMM3_LAMBDA
        if not (0.0 < lam <= MAX_LOOP_BREAKER_LAMBDA):
            raise ValueError(
                f"Invalid --loop-breaker lambda {lam} in {raw!r}: must be in (0, {MAX_LOOP_BREAKER_LAMBDA}]"
            )
        id_str = ",".join(str(tid) for tid in ids)
        return {
            "mode": "ids",
            "lam": lam,
            "token_ids": ids,
            "normalized": f"ids:{id_str}:{lam:g}",
        }

    raise ValueError(
        f"Unsupported --loop-breaker value {raw!r}. "
        "Use off, hmm3, mild, strong, hmm3:<lam>, or ids:<id1,id2,...>:<lam>."
    )


def resolve_loop_breaker(spec: str | None, *, family: dict | None = None) -> dict:
    """Resolve CLI `--loop-breaker` into environment variables for `serve.py`."""
    parsed = parse_loop_breaker(spec)
    if parsed is None:
        return {"resolved": "off", "environment": {}}
    arch = (family or {}).get("architecture")
    if parsed["mode"] == "hmm3" and arch not in (None, "qwen4exp"):
        raise ValueError(
            f"--loop-breaker {parsed['normalized']} uses Qwen4 token IDs and is only supported "
            f"for Qwen4 checkpoints (got architecture={arch!r}); use ids:<id1,id2,...>:<lam> for other models"
        )
    return {
        "resolved": parsed["normalized"],
        "environment": {"KAILLM_LOOP_BREAKER": parsed["normalized"]},
    }


def apply_loop_breaker_to_bias(
    existing_bias,
    *,
    num_embeddings_per_partition: int,
    vocab_start_index: int = 0,
    vocab_end_index: int | None = None,
    spec: str | None = None,
    device=None,
    dtype=None,
):
    """Build or update an `lm_head` local-partition bias tensor with loop-breaker penalties.

    Idempotent with checkpoints that already carry a baked `output.bias`: for each targeted
    token ID, the resulting bias is `min(existing_bias[local_idx], -lam)` rather than
    double-subtracting `-lam` on top of an already-baked `-lam`.
    """
    import torch

    env_spec = os.getenv("KAILLM_LOOP_BREAKER", "") if spec is None else spec
    parsed = parse_loop_breaker(env_spec)
    if parsed is None:
        return existing_bias, None

    if vocab_end_index is None:
        vocab_end_index = vocab_start_index + int(num_embeddings_per_partition)

    token_ids: Iterable[int] = parsed["token_ids"]
    lam = float(parsed["lam"])
    local_indices = [
        tid - vocab_start_index
        for tid in token_ids
        if vocab_start_index <= tid < vocab_end_index and (tid - vocab_start_index) < num_embeddings_per_partition
    ]

    if existing_bias is None:
        if dtype is None:
            dtype = torch.bfloat16
        bias = torch.zeros(int(num_embeddings_per_partition), device=device, dtype=dtype)
        merged = False
    else:
        bias = existing_bias.clone()
        if device is not None and bias.device != device:
            bias = bias.to(device=device)
        if dtype is not None and bias.dtype != dtype:
            bias = bias.to(dtype=dtype)
        merged = True

    penalty = -lam
    for lidx in local_indices:
        cur = float(bias[lidx].item())
        if cur > penalty:
            bias[lidx] = penalty

    info = {
        "normalized": parsed["normalized"],
        "lam": lam,
        "applied_local_tokens": len(local_indices),
        "merged_with_baked": merged,
    }
    return bias.contiguous(), info
