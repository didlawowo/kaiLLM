# SPDX-License-Identifier: Apache-2.0
"""Single-pass batched multi-stream consensus serving (`--consensus`) for kaiLLM.

When enabled (`kaillm serve <model> --consensus [K]`), wraps vLLM's OpenAI
`/v1/chat/completions` and `/v1/completions` entrypoints to launch K parallel
streams with diverse sampling parameters in a single continuous-batch pass
(amortizing MoE weight reads and sharing prompt KV via prefix caching), score
them reward-free with DeepConf localized confidence + Self-Certainty + CISC
within-question normalization, optionally early-abort looping/straggler streams
once a clean consensus quorum forms, and return the best coherent trajectory:

  - Structured outputs (MCQ / boxed math / tool calls): DeepConf + CISC
    confidence-weighted voting returning the highest-confidence supporting trace.
  - Open-ended outputs (coding / prose / general chat): Confidence-weighted
    Minimum Bayes Risk (chrF++/n-gram F1) + DeepConf + AST/loop guard.

Compatible with exact & lossy (`--trust-me-bro 2/3`) `--dspark` speculative
decoding (automatically suppresses `min_p`, which vLLM spec decode rejects).
Zero-overhead no-op when `KAILLM_CONSENSUS_STREAMS` is unset or < 2.
"""
from __future__ import annotations

import ast
import asyncio
from collections import Counter, defaultdict, deque
import copy
from dataclasses import dataclass
from functools import wraps
import json
import logging
import math
import os
from pathlib import Path
import re
import statistics
import time
from types import SimpleNamespace
from typing import Any
import uuid
import zlib

logger = logging.getLogger("vllm.gguf.consensus")

VALID_STRATEGIES = (
    "auto",
    "deepconf",
    "self_certainty",
    "borda",
    "mbr",
    "majority",
    "logprob",
    "bon",
)
VALID_PORTFOLIOS = (
    "diverse",
    "diverse_greedy_anchor",
    "identical_t06",
    "temp_only",
)


@dataclass(frozen=True)
class ConsensusConfig:
    streams: int = 0
    strategy: str = "auto"
    portfolio: str = "diverse"
    anchor_temp: float | None = None
    early_stop: bool = True
    top_logprobs: int = 20
    spec_active: bool = False
    stream_internal: bool = True
    straggler_mult: float = 5.0
    live_loop_abort: bool = True

    @classmethod
    def from_env(cls) -> "ConsensusConfig":
        raw_k = os.environ.get("KAILLM_CONSENSUS_STREAMS", "0").strip()
        try:
            k = int(raw_k) if raw_k else 0
        except ValueError:
            k = 0
        strategy = os.environ.get("KAILLM_CONSENSUS_STRATEGY", "auto").strip().lower()
        if strategy not in VALID_STRATEGIES:
            strategy = "auto"
        portfolio = os.environ.get("KAILLM_CONSENSUS_PORTFOLIO", "diverse").strip().lower()
        if portfolio not in VALID_PORTFOLIOS:
            portfolio = "diverse"
        raw_anchor = os.environ.get("KAILLM_CONSENSUS_ANCHOR_TEMP", "").strip()
        anchor_temp: float | None = None
        if raw_anchor:
            try:
                anchor_temp = float(raw_anchor)
            except ValueError:
                anchor_temp = None
        early_stop = os.environ.get("KAILLM_CONSENSUS_EARLY_STOP", "1").strip().lower() not in (
            "0", "false", "no", "off",
        )
        try:
            top_lp = max(0, min(20, int(os.environ.get("KAILLM_CONSENSUS_TOP_LOGPROBS", "20"))))
        except ValueError:
            top_lp = 20
        spec_active = os.environ.get("KAILLM_CONSENSUS_SPEC_ACTIVE", "0").strip().lower() in (
            "1", "true", "yes", "on",
        )
        stream_internal = os.environ.get("KAILLM_CONSENSUS_STREAM_INTERNAL", "1").strip().lower() not in (
            "0", "false", "no", "off",
        )
        try:
            straggler_mult = max(2.0, float(os.environ.get("KAILLM_CONSENSUS_STRAGGLER_MULT", "5.0")))
        except ValueError:
            straggler_mult = 5.0
        live_loop_abort = os.environ.get("KAILLM_CONSENSUS_LIVE_LOOP_ABORT", "1").strip().lower() not in (
            "0", "false", "no", "off",
        )
        return cls(
            streams=k,
            strategy=strategy,
            portfolio=portfolio,
            anchor_temp=anchor_temp,
            early_stop=early_stop,
            top_logprobs=top_lp,
            spec_active=spec_active,
            stream_internal=stream_internal,
            straggler_mult=straggler_mult,
            live_loop_abort=live_loop_abort,
        )


def build_portfolio(
    k: int,
    *,
    mode: str = "diverse",
    base_temp: float = 1.0,
    base_top_p: float = 1.0,
    anchor_temp: float | None = None,
    spec_active: bool = False,
    base_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Build K diverse per-stream sampling configs centered on the caller/model regime.

    Defaults to centering smoothly around `(base_temp=1.0, base_top_p=1.0)` with `top_k=0`
    and `min_p=0.0` (exact Inkling-2-Mini official regime, 100% spec-decode safe):
      - K=5 at T=1.0, top_p=1.0:
          #0 anchor       : T=0.90, top_p=0.950, top_k=0, pp=0.00
          #1 conservative : T=0.95, top_p=0.975, top_k=0, pp=0.00
          #2 canonical    : T=1.00, top_p=1.000, top_k=0, pp=0.00
          #3 explorer     : T=1.05, top_p=1.000, top_k=0, pp=0.03
          #4 high_div     : T=1.10, top_p=1.000, top_k=0, pp=0.06
    """
    if k < 1:
        raise ValueError("Consensus stream count must be >= 1")

    center_t = float(base_temp) if (base_temp is not None and float(base_temp) > 0.0) else 1.0
    center_p = float(base_top_p) if (base_top_p is not None and 0.0 < float(base_top_p) <= 1.0) else 1.0

    def _finalize(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, cfg in enumerate(raw[:k]):
            item = dict(cfg)
            if spec_active:
                # vLLM V1 speculative decoding rejects min_p > 0 with HTTP 400.
                item["min_p"] = 0.0
            if base_seed is not None:
                item["seed"] = int(base_seed) + idx
            out.append(item)
        return out

    if mode == "identical_t06":
        return _finalize([
            {"role": f"t06_{i}", "temperature": 0.6, "top_p": 0.95, "top_k": 0, "presence_penalty": 0.0, "min_p": 0.0}
            for i in range(k)
        ])

    if anchor_temp is not None and mode != "diverse_greedy_anchor":
        t_lo = round(max(0.0, float(anchor_temp)), 3)
        t_hi = round(min(1.30, max(center_t + 0.10, t_lo + 0.20)), 3)
    else:
        span = min(0.10, 0.25 * center_t)
        t_lo = round(max(0.10, center_t - span), 3)
        t_hi = round(min(1.30, center_t + span), 3)

    if mode == "temp_only":
        temps = [round(center_t, 3)] if k == 1 else [
            round(t_lo + (t_hi - t_lo) * i / (k - 1), 3) for i in range(k)
        ]
        return _finalize([
            {"role": f"temp_{t}", "temperature": t, "top_p": center_p, "top_k": 0, "presence_penalty": 0.0, "min_p": 0.0}
            for t in temps
        ])

    if k == 1:
        t_single = 0.0 if mode == "diverse_greedy_anchor" else round(center_t, 3)
        return _finalize([{
            "role": "anchor" if mode == "diverse_greedy_anchor" else "canonical",
            "temperature": t_single,
            "top_p": 1.0 if t_single == 0.0 else center_p,
            "top_k": 0,
            "presence_penalty": 0.0,
            "min_p": 0.0,
        }])

    p_lo = round(max(0.85, center_p - 0.05), 3)

    if mode == "diverse_greedy_anchor":
        out = [{
            "role": "anchor",
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "presence_penalty": 0.0,
            "min_p": 0.0,
        }]
        n_samp = k - 1
        for j in range(n_samp):
            frac = 0.5 if n_samp == 1 else j / (n_samp - 1)
            temp = round(t_lo + (t_hi - t_lo) * frac, 3)
            top_p = round(p_lo + (center_p - p_lo) * min(1.0, frac * 2.0), 3)
            pres = 0.0 if frac <= 0.5 else round(0.06 * ((frac - 0.5) / 0.5), 3)
            out.append({
                "role": f"div_{j + 1}",
                "temperature": temp,
                "top_p": top_p,
                "top_k": 0,
                "presence_penalty": pres,
                "min_p": 0.0,
            })
        return _finalize(out)

    roles_5 = ("anchor", "conservative", "canonical", "explorer", "high_div")
    out = []
    for i in range(k):
        frac = i / (k - 1)
        temp = round(t_lo + (t_hi - t_lo) * frac, 3)
        top_p = round(p_lo + (center_p - p_lo) * min(1.0, frac * 2.0), 3)
        pres = 0.0 if frac <= 0.5 else round(0.06 * ((frac - 0.5) / 0.5), 3)
        role = roles_5[i] if k == 5 else f"div_{i}"
        out.append({
            "role": role,
            "temperature": temp,
            "top_p": top_p,
            "top_k": 0,
            "presence_penalty": pres,
            "min_p": 0.0,
        })
    return _finalize(out)


# ---------------------------------------------------------------------------
# Confidence Scoring (DeepConf + Self-Certainty) & Structural/Loop Guards
# ---------------------------------------------------------------------------

def _sliding_window_means(values: list[float], window: int) -> list[float]:
    n = len(values)
    if n == 0:
        return []
    w = max(1, min(window, n))
    csum = [0.0] * (n + 1)
    for i, v in enumerate(values):
        csum[i + 1] = csum[i] + v
    return [(csum[i + w] - csum[i]) / w for i in range(n - w + 1)]


def compute_confidence_metrics(
    token_logprobs: list[float],
    topk_logprobs: list[list[float]],
    *,
    lp_floor: float = -30.0,
    window_max: int = 256,
) -> dict[str, Any]:
    """Compute DeepConf (LGC, bottom-10%, tail) & Self-Certainty from raw top-k logprobs.

    Token confidence: C_t = -(1/k) * sum_{j=1..k} max(log P_raw^(j), lp_floor).
    Higher C_t = sharper distribution (higher certainty). Automatically degrades
    to sliding-window chosen-token logprobs if top-k alternatives are unavailable.
    """
    n_tok = max(len(token_logprobs), len(topk_logprobs))
    if n_tok == 0:
        return {
            "num_tokens": 0,
            "has_topk": False,
            "self_certainty": 0.0,
            "lgc": 0.0,
            "bottom10": 0.0,
            "tail_conf": 0.0,
            "mean_tok_lp": -10.0,
            "deepconf_composite": 0.0,
        }

    clean_tok = [max(float(lp), lp_floor) for lp in token_logprobs if lp is not None and math.isfinite(lp)]
    if clean_tok:
        w_tok = min(window_max, max(32, len(clean_tok) // 4))
        tok_wins = _sliding_window_means(clean_tok, w_tok)
        mean_tok_lp = sum(clean_tok) / len(clean_tok)
        lgc_tok_lp = min(tok_wins) if tok_wins else mean_tok_lp
        tail_n = min(window_max, len(clean_tok))
        tail_tok_lp = sum(clean_tok[-tail_n:]) / tail_n
    else:
        mean_tok_lp = lgc_tok_lp = tail_tok_lp = -10.0

    c_seq: list[float] = []
    for step_lps in topk_logprobs:
        valid = [max(float(v), lp_floor) for v in step_lps if v is not None and math.isfinite(v)]
        if len(valid) >= 2:
            c_seq.append(-sum(valid) / len(valid))

    has_topk = len(c_seq) >= max(4, int(0.5 * n_tok))
    if has_topk:
        w = min(window_max, max(32, len(c_seq) // 4))
        wins = _sliding_window_means(c_seq, w)
        sc = sum(c_seq) / len(c_seq)
        lgc = min(wins) if wins else sc
        wins_sorted = sorted(wins) if wins else [sc]
        b10_n = max(1, math.ceil(0.10 * len(wins_sorted)))
        bottom10 = sum(wins_sorted[:b10_n]) / b10_n
        tail_n = min(window_max, len(c_seq))
        tail_conf = sum(c_seq[-tail_n:]) / tail_n
        composite = 0.45 * bottom10 + 0.35 * tail_conf + 0.20 * sc
    else:
        sc = mean_tok_lp
        lgc = lgc_tok_lp
        bottom10 = lgc_tok_lp
        tail_conf = tail_tok_lp
        composite = 0.45 * lgc_tok_lp + 0.35 * tail_tok_lp + 0.20 * mean_tok_lp

    return {
        "num_tokens": n_tok,
        "has_topk": has_topk,
        "self_certainty": sc,
        "lgc": lgc,
        "bottom10": bottom10,
        "tail_conf": tail_conf,
        "mean_tok_lp": mean_tok_lp,
        "deepconf_composite": composite,
    }


def _extract_choice_logprobs(choice: Any) -> tuple[list[float], list[list[float]]]:
    """Extract (chosen_lps, per_step_topk_lps) from a vLLM response choice object or dict."""
    lp = choice.get("logprobs") if isinstance(choice, dict) else getattr(choice, "logprobs", None)
    if lp is None:
        return [], []
    # ChatCompletionLogProbs(content=[ChatCompletionLogProbsContent(...)])
    content = lp.get("content") if isinstance(lp, dict) else getattr(lp, "content", None)
    if isinstance(content, list):
        tok_lps: list[float] = []
        topk_lps: list[list[float]] = []
        for step in content:
            val = step.get("logprob") if isinstance(step, dict) else getattr(step, "logprob", None)
            if val is not None:
                tok_lps.append(float(val))
            tops = step.get("top_logprobs") if isinstance(step, dict) else getattr(step, "top_logprobs", None)
            if tops:
                step_vals = []
                for t in tops:
                    tv = t.get("logprob") if isinstance(t, dict) else getattr(t, "logprob", None)
                    if tv is not None:
                        step_vals.append(float(tv))
                if step_vals:
                    topk_lps.append(step_vals)
            elif val is not None:
                topk_lps.append([float(val)])
        return tok_lps, topk_lps

    # Legacy Completion LogProbs(token_logprobs=[...], top_logprobs=[{tok: lp}])
    token_lps = lp.get("token_logprobs") if isinstance(lp, dict) else getattr(lp, "token_logprobs", None)
    if isinstance(token_lps, list):
        tok_lps = [float(x) for x in token_lps if x is not None]
        raw_top = lp.get("top_logprobs") if isinstance(lp, dict) else getattr(lp, "top_logprobs", None)
        topk_lps = []
        for entry in raw_top or []:
            if isinstance(entry, dict):
                vals = [float(v) for v in entry.values() if v is not None]
                if vals:
                    topk_lps.append(vals)
        return tok_lps, topk_lps
    return [], []


class _StreamingConfidenceAccumulator:
    """O(1)-memory incremental DeepConf + Self-Certainty accumulator for 262k+ token streams.

    Bit-exact with `compute_confidence_metrics` for all N <= 1024, and bit-exact on
    `self_certainty`, `tail_conf`, `lgc`, and `mean_tok_lp` at any length (with <0.025
    histogram resolution on `bottom10` for N > 1024) in ~10 KB constant RAM.
    """

    _HIST_BINS = 600
    _HIST_MAX = 30.0

    def __init__(self, *, lp_floor: float = -30.0, window_max: int = 256):
        self.lp_floor = float(lp_floor)
        self.window_max = int(window_max)
        self.switch_len = max(128, 4 * self.window_max)
        self.n_tok = 0

        self._tok_buf: list[float] | None = []
        self._tok_count = 0
        self._tok_sum = 0.0
        self._tok_win: deque[float] = deque()
        self._tok_win_sum = 0.0
        self._tok_min_win = math.inf

        self._c_buf: list[float] | None = []
        self._c_count = 0
        self._c_sum = 0.0
        self._c_win: deque[float] = deque()
        self._c_win_sum = 0.0
        self._c_min_win = math.inf
        self._c_hist: list[int] | None = None
        self._c_win_total = 0

    def _hist_bin(self, val: float) -> int:
        if val <= 0.0:
            return 0
        idx = int(val * (self._HIST_BINS / self._HIST_MAX))
        return self._HIST_BINS - 1 if idx >= self._HIST_BINS else idx

    def _push_tok(self, v: float) -> None:
        self._tok_count += 1
        self._tok_sum += v
        if self._tok_buf is not None:
            self._tok_buf.append(v)
            if len(self._tok_buf) > self.switch_len:
                wins = _sliding_window_means(self._tok_buf, self.window_max)
                self._tok_min_win = min(wins) if wins else v
                self._tok_win = deque(self._tok_buf[-self.window_max:])
                self._tok_win_sum = sum(self._tok_win)
                self._tok_buf = None
        else:
            evicted = self._tok_win.popleft()
            self._tok_win.append(v)
            self._tok_win_sum += v - evicted
            if (self._tok_count & 4095) == 0:
                self._tok_win_sum = sum(self._tok_win)
            wmean = self._tok_win_sum / self.window_max
            if wmean < self._tok_min_win:
                self._tok_min_win = wmean

    def _push_c(self, c_val: float) -> None:
        self._c_count += 1
        self._c_sum += c_val
        if self._c_buf is not None:
            self._c_buf.append(c_val)
            if len(self._c_buf) > self.switch_len:
                wins = _sliding_window_means(self._c_buf, self.window_max)
                hist = [0] * self._HIST_BINS
                for wm in wins:
                    hist[self._hist_bin(wm)] += 1
                self._c_hist = hist
                self._c_win_total = len(wins)
                self._c_min_win = min(wins) if wins else c_val
                self._c_win = deque(self._c_buf[-self.window_max:])
                self._c_win_sum = sum(self._c_win)
                self._c_buf = None
        else:
            evicted = self._c_win.popleft()
            self._c_win.append(c_val)
            self._c_win_sum += c_val - evicted
            if (self._c_count & 4095) == 0:
                self._c_win_sum = sum(self._c_win)
            wmean = self._c_win_sum / self.window_max
            if wmean < self._c_min_win:
                self._c_min_win = wmean
            if self._c_hist is not None:
                self._c_hist[self._hist_bin(wmean)] += 1
                self._c_win_total += 1

    def add_step(self, tok_lp: float | None, topk_vals: list[float] | None) -> None:
        has_tok = tok_lp is not None and math.isfinite(tok_lp)
        valid_top = (
            [max(float(v), self.lp_floor) for v in topk_vals if v is not None and math.isfinite(v)]
            if topk_vals else []
        )
        if not has_tok and not valid_top:
            return
        self.n_tok += 1
        if has_tok:
            self._push_tok(max(float(tok_lp), self.lp_floor))
        if len(valid_top) >= 2:
            self._push_c(-sum(valid_top) / len(valid_top))

    def feed_choice_logprobs(self, lp: Any) -> None:
        if not lp:
            return
        content = lp.get("content") if isinstance(lp, dict) else getattr(lp, "content", None)
        if isinstance(content, list):
            for step in content:
                val = step.get("logprob") if isinstance(step, dict) else getattr(step, "logprob", None)
                tops = step.get("top_logprobs") if isinstance(step, dict) else getattr(step, "top_logprobs", None)
                top_vals: list[float] = []
                if tops:
                    for t in tops:
                        tv = t.get("logprob") if isinstance(t, dict) else getattr(t, "logprob", None)
                        if tv is not None:
                            top_vals.append(float(tv))
                elif val is not None:
                    top_vals.append(float(val))
                self.add_step(float(val) if val is not None else None, top_vals)
            return

        token_lps = lp.get("token_logprobs") if isinstance(lp, dict) else getattr(lp, "token_logprobs", None)
        if isinstance(token_lps, list):
            raw_top = (lp.get("top_logprobs") if isinstance(lp, dict) else getattr(lp, "top_logprobs", None)) or []
            for idx, val in enumerate(token_lps):
                top_vals = []
                if idx < len(raw_top) and isinstance(raw_top[idx], dict):
                    top_vals = [float(v) for v in raw_top[idx].values() if v is not None]
                self.add_step(float(val) if val is not None else None, top_vals)

    def finalize(self) -> dict[str, Any]:
        if self.n_tok == 0:
            return {
                "num_tokens": 0,
                "has_topk": False,
                "self_certainty": 0.0,
                "lgc": 0.0,
                "bottom10": 0.0,
                "tail_conf": 0.0,
                "mean_tok_lp": -10.0,
                "deepconf_composite": 0.0,
            }

        if self._tok_count == 0:
            mean_tok_lp = lgc_tok_lp = tail_tok_lp = -10.0
        elif self._tok_buf is not None:
            w_tok = min(self.window_max, max(32, len(self._tok_buf) // 4))
            tok_wins = _sliding_window_means(self._tok_buf, w_tok)
            mean_tok_lp = self._tok_sum / self._tok_count
            lgc_tok_lp = min(tok_wins) if tok_wins else mean_tok_lp
            tail_n = min(self.window_max, len(self._tok_buf))
            tail_tok_lp = sum(self._tok_buf[-tail_n:]) / tail_n
        else:
            mean_tok_lp = self._tok_sum / self._tok_count
            lgc_tok_lp = self._tok_min_win
            tail_tok_lp = sum(self._tok_win) / len(self._tok_win)

        has_topk = self._c_count >= max(4, int(0.5 * self.n_tok))
        if has_topk:
            if self._c_buf is not None:
                w = min(self.window_max, max(32, len(self._c_buf) // 4))
                wins = _sliding_window_means(self._c_buf, w)
                sc = self._c_sum / self._c_count
                lgc = min(wins) if wins else sc
                wins_sorted = sorted(wins) if wins else [sc]
                b10_n = max(1, math.ceil(0.10 * len(wins_sorted)))
                bottom10 = sum(wins_sorted[:b10_n]) / b10_n
                tail_n = min(self.window_max, len(self._c_buf))
                tail_conf = sum(self._c_buf[-tail_n:]) / tail_n
            else:
                sc = self._c_sum / self._c_count
                lgc = self._c_min_win
                tail_conf = sum(self._c_win) / len(self._c_win)
                b10_n = max(1, math.ceil(0.10 * max(self._c_win_total, 1)))
                bin_w = self._HIST_MAX / self._HIST_BINS
                rem = b10_n
                b_sum = 0.0
                for b_idx, cnt in enumerate(self._c_hist or ()):
                    if cnt <= 0:
                        continue
                    take = cnt if cnt < rem else rem
                    b_sum += take * ((b_idx + 0.5) * bin_w)
                    rem -= take
                    if rem <= 0:
                        break
                bottom10 = max(lgc, b_sum / b10_n) if rem < b10_n else lgc
            composite = 0.45 * bottom10 + 0.35 * tail_conf + 0.20 * sc
        else:
            sc = mean_tok_lp
            lgc = lgc_tok_lp
            bottom10 = lgc_tok_lp
            tail_conf = tail_tok_lp
            composite = 0.45 * lgc_tok_lp + 0.35 * tail_tok_lp + 0.20 * mean_tok_lp

        return {
            "num_tokens": self.n_tok,
            "has_topk": has_topk,
            "self_certainty": sc,
            "lgc": lgc,
            "bottom10": bottom10,
            "tail_conf": tail_conf,
            "mean_tok_lp": mean_tok_lp,
            "deepconf_composite": composite,
        }


class _LiveLoopDetector:
    """Ultra-conservative online detector for unmistakable catastrophic verbatim loops only.

    Tracks a 32,000-char rolling buffer checked every 3,000 chars using ONLY pure verbatim /
    compressibility collapse signals (NO digit-masking, ZERO false kills verified across
    272 real 262k Inkling-2-Mini derivations up to 168k tokens):
      1. Catastrophic character-level flood: trailing 8,000 chars with 32-char uniqueness < 0.15
      2. Catastrophic compressibility collapse: trailing 16,000 chars with zlib ratio < 0.06
      3. Short-window verbatim collapse: trailing 600 words with uniq4 < 0.12 or max16 >= 20
      4. Long-period verbatim collapse: trailing 3,000 words with any exact 48-word span >= 10x
    """

    def __init__(self, *, check_interval_chars: int = 3000, window_chars: int = 32000):
        self._check_interval = check_interval_chars
        self._window_chars = window_chars
        self._buf = ""
        self._since_check = 0

    def feed(self, piece: str) -> bool:
        if not piece:
            return False
        self._buf += piece
        self._since_check += len(piece)
        if len(self._buf) > self._window_chars:
            self._buf = self._buf[-self._window_chars:]
        if self._since_check < self._check_interval:
            return False
        self._since_check = 0
        # 0. Catastrophic character-level flood / compressibility collapse
        if len(self._buf) >= 8000:
            tail_c = self._buf[-8000:]
            chunks32 = [tail_c[i : i + 32] for i in range(0, len(tail_c) - 32, 16)]
            if chunks32 and (len(set(chunks32)) / len(chunks32)) < 0.15:
                return True
        if len(self._buf) >= 16000:
            tail_z = self._buf[-16000:].encode("utf-8", errors="ignore")
            if tail_z and (len(zlib.compress(tail_z, level=6)) / len(tail_z)) < 0.06:
                return True
        words = re.findall(r"\S+", self._buf)
        if len(words) < 400:
            return False
        # 1. Short-window catastrophic verbatim collapse (trailing 600 words)
        tail600 = words[-600:]
        g4 = [tuple(tail600[i : i + 4]) for i in range(len(tail600) - 3)]
        g16 = [tuple(tail600[i : i + 16]) for i in range(len(tail600) - 15)]
        uniq4 = len(set(g4)) / max(len(g4), 1)
        max16 = Counter(g16).most_common(1)[0][1] if g16 else 1
        if (uniq4 < 0.12) or (max16 >= 20):
            return True
        # 2. Long-period catastrophic verbatim collapse (trailing 3,000 words: exact 48-word span >= 10x)
        if len(words) >= 600:
            tail3000 = words[-3000:]
            g48 = [tuple(tail3000[i : i + 48]) for i in range(len(tail3000) - 47)]
            if g48 and Counter(g48).most_common(1)[0][1] >= 10:
                return True
        return False


def _split_reasoning_and_content(content: str, reasoning: str | None = None) -> tuple[str, str]:
    if reasoning:
        return reasoning, content or ""
    raw = content or ""
    if "<|content_text|>" in raw:
        before, after = raw.rsplit("<|content_text|>", 1)
        for tok in ("<|end_message|>", "<|content_model_end_sampling|>", "<|message_model|>"):
            after = after.replace(tok, "")
        for tok in ("<|message_model|>", "<|content_thinking|>", "<|end_message|>"):
            before = before.replace(tok, "")
        if after.strip():
            return before.strip(), after.strip()
    for sep in ("</think>", "<|end_thought|>"):
        if sep in raw:
            parts = raw.rsplit(sep, 1)
            if parts[1].strip():
                return parts[0].strip(), parts[1].strip()
    return "", raw


def is_repetition_loop(text: str) -> bool:
    words = re.findall(r"\S+", text or "")
    if len(words) < 24:
        return False
    # Check the trailing 600 words so legitimate long derivations (4k-168k tokens)
    # repeating a formula/premise across sections do not false-positive as loops.
    tail = words[-600:]
    g4 = [tuple(tail[i : i + 4]) for i in range(len(tail) - 3)]
    g16 = [tuple(tail[i : i + 16]) for i in range(len(tail) - 15)]
    uniq4 = len(set(g4)) / max(len(g4), 1)
    max16 = Counter(g16).most_common(1)[0][1] if g16 else 1
    return (uniq4 < 0.25) or (max16 >= 10)


class _DocstringStripper(ast.NodeTransformer):
    """Strip module/class/function docstrings so AST unparse compares pure executable code."""

    def _strip_body(self, body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
            and len(body) > 1
        ):
            body = body[1:]
        return [self.visit(stmt) for stmt in body]

    def visit_Module(self, node: ast.Module) -> ast.Module:
        node.body = self._strip_body(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.body = self._strip_body(node.body)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        node.body = self._strip_body(node.body)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        node.body = self._strip_body(node.body)
        return node


def _is_stub_body(body: list[ast.stmt]) -> bool:
    """Return True if a function body is just a stub (`pass`, `...`, or `raise NotImplementedError`)."""
    stmts = body
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]
    if not stmts:
        return True
    if len(stmts) == 1:
        s = stmts[0]
        if isinstance(s, ast.Pass):
            return True
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis:
            return True
        if isinstance(s, ast.Raise):
            exc = s.exc
            if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                return True
            if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == "NotImplementedError":
                return True
    return False


def _ast_skeleton_tokens(tree: ast.AST, max_tokens: int = 1200) -> list[str]:
    """Identifier-anonymized DFS AST skeleton so identical algorithms with renamed vars cluster."""
    tokens: list[str] = []

    def _walk(node: ast.AST) -> None:
        if len(tokens) >= max_tokens:
            return
        name = type(node).__name__
        if isinstance(node, ast.BinOp):
            tokens.append(f"BinOp:{type(node.op).__name__}")
        elif isinstance(node, ast.UnaryOp):
            tokens.append(f"UnaryOp:{type(node.op).__name__}")
        elif isinstance(node, ast.BoolOp):
            tokens.append(f"BoolOp:{type(node.op).__name__}")
        elif isinstance(node, ast.Compare):
            ops = ",".join(type(o).__name__ for o in node.ops)
            tokens.append(f"Cmp:{ops}")
        elif isinstance(node, ast.AugAssign):
            tokens.append(f"Aug:{type(node.op).__name__}")
        elif isinstance(node, ast.Constant):
            tokens.append(f"Const:{type(node.value).__name__}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                tokens.append(f"Call:.{node.func.attr}")
            elif isinstance(node.func, ast.Name) and node.func.id in (
                "len", "range", "sum", "min", "max", "sorted", "enumerate", "zip",
                "int", "float", "str", "list", "dict", "set", "tuple", "abs", "pow",
                "print", "input", "map", "any", "all", "bisect", "heappush", "heappop",
            ):
                tokens.append(f"Call:{node.func.id}")
            else:
                tokens.append("Call:fn")
        elif name not in ("Load", "Store", "Del", "Name", "arg", "alias"):
            tokens.append(name)
        for child in ast.iter_child_nodes(node):
            _walk(child)
            if len(tokens) >= max_tokens:
                return

    _walk(tree)
    return tokens


def _strip_comments_and_blanks(code: str) -> str:
    lines = []
    for raw in (code or "").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        lines.append(s)
    return "\n".join(lines)


def analyze_python_code(text: str) -> dict[str, Any]:
    """Extract & statically analyze Python code from a response (100% pure single-pass, zero test leakage).

    Handles multiple fenced blocks cleanly: prefers a complete valid AST block (or
    concatenated non-overlapping helper+solution blocks), strips comments/docstrings/blanks
    via `ast.unparse`, extracts an identifier-anonymized AST skeleton for algorithm-level
    MBR clustering, and detects incomplete stub implementations.
    """
    raw = text or ""
    # Prefer explicitly tagged python blocks; fall back to untagged fenced blocks
    py_blocks = [
        b.strip()
        for b in re.findall(r"```(?:python|py)\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
        if b.strip()
    ]
    all_blocks = py_blocks or [
        b.strip()
        for b in re.findall(r"```\s*\n(.*?)```", raw, flags=re.DOTALL)
        if b.strip()
    ]
    if not all_blocks:
        if "```python" in raw.lower() or "```py\n" in raw.lower():
            return {"has_code": True, "ast_ok": False, "has_stub": False, "code": "", "norm_code": "", "skeleton": []}
        stripped = raw.strip()
        if re.match(r"^(?:import |from |def |class )", stripped):
            all_blocks = [stripped]
        else:
            return {"has_code": False, "ast_ok": False, "has_stub": False, "code": "", "norm_code": "", "skeleton": []}

    parsed: list[tuple[int, str, ast.AST, set[str]]] = []
    for idx, blk in enumerate(all_blocks):
        try:
            tree = ast.parse(blk)
            defs = {
                n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            parsed.append((idx, blk, tree, defs))
        except SyntaxError:
            continue

    if not parsed:
        raw_code = max(all_blocks, key=len)
        return {
            "has_code": True,
            "ast_ok": False,
            "has_stub": False,
            "code": raw_code,
            "norm_code": _strip_comments_and_blanks(raw_code),
            "skeleton": [],
        }

    chosen_code = parsed[-1][1]
    chosen_tree = parsed[-1][2]
    if len(parsed) > 1:
        # If multiple blocks define disjoint functions/classes (helper + solution), try concatenating
        all_def_lists = [d for _, _, _, d in parsed]
        flat_defs = [x for d in all_def_lists for x in d]
        if flat_defs and len(flat_defs) == len(set(flat_defs)):
            joined = "\n\n".join(blk for _, blk, _, _ in parsed)
            try:
                chosen_tree = ast.parse(joined)
                chosen_code = joined
            except SyntaxError:
                pass
        else:
            # Prefer the last substantial block defining a function/class, else longest valid block
            def_blocks = [p for p in parsed if p[3]]
            best = max(def_blocks, key=lambda p: (len(p[1]) >= 40, p[0], len(p[1]))) if def_blocks else max(parsed, key=lambda p: len(p[1]))
            chosen_code, chosen_tree = best[1], best[2]

    has_stub = any(
        _is_stub_body(n.body)
        for n in ast.walk(chosen_tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    skel = _ast_skeleton_tokens(chosen_tree)
    try:
        stripped = _DocstringStripper().visit(ast.parse(chosen_code))
        norm_code = ast.unparse(stripped)
    except Exception:
        norm_code = _strip_comments_and_blanks(chosen_code)

    return {
        "has_code": True,
        "ast_ok": True,
        "has_stub": has_stub,
        "code": chosen_code,
        "norm_code": norm_code,
        "skeleton": skel,
    }


def check_python_code(text: str) -> tuple[bool, bool]:
    info = analyze_python_code(text)
    return bool(info["has_code"]), bool(info["ast_ok"])


def code_similarity(info_a: dict[str, Any], info_b: dict[str, Any]) -> float:
    """Algorithm-aware code similarity: 0.65 * normalized-code chrF++ + 0.35 * AST-skeleton n-gram F1."""
    na = info_a.get("norm_code") or ""
    nb = info_b.get("norm_code") or ""
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    text_sim = chrf_word_similarity(na, nb)
    sa = info_a.get("skeleton") or []
    sb = info_b.get("skeleton") or []
    if len(sa) >= 3 and len(sb) >= 3:
        ast_sim = sum(
            _f1_overlap(_ngram_counter(sa, n), _ngram_counter(sb, n)) for n in (2, 3, 4)
        ) / 3.0
        return 0.65 * text_sim + 0.35 * ast_sim
    return text_sim


# ---------------------------------------------------------------------------
# Structured Answer Extraction (MCQ, Boxed Math, Tool Calls) & MBR Similarity
# ---------------------------------------------------------------------------

def _extract_boxed(text: str) -> str | None:
    if not text:
        return None
    idx = text.rfind("\\boxed{")
    prefix_len = 7
    if idx == -1:
        idx = text.rfind("\\fbox{")
        prefix_len = 6
    if idx == -1:
        return None
    i = idx + prefix_len
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def _canonicalize_answer(expr: str) -> str:
    s = expr.strip().strip("$").strip()
    s = re.sub(r"\\left|\\right|\\!|\\,|\\;|\\:|\\quad|\\qquad", "", s)
    # Strip trailing unit wrappers like `550 \text{ gallons}` when preceded by a pure number/fraction
    s = re.sub(
        r"^([+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+|\\d?t?frac\{?[^{}\s]+\}?\{?[^{}\s]+\}?))\s*\\(?:text|mathrm)\{[^}]*\}\s*$",
        r"\1",
        s,
    )
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # Expand LaTeX shorthand \frac14, \frac{1}4, \frac1{4}, \sqrt2
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{([^{}]+)\}", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    s = s.replace("^\\circ", "").replace("^{\\circ}", "")
    s = s.replace(" ", "").rstrip(".")
    # Strip leading variable membership prefix (e.g. `x\in[-2,7]` -> `[-2,7]`)
    s = re.sub(r"^[a-zA-Z]\\in(?=[(\[\{])", "", s)
    # Canonicalize simple pure numeric values (e.g., "0.50" == "0.5", "1,000" == "1000")
    plain = s.replace(",", "")
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", plain):
        try:
            f = float(plain)
            return str(int(f)) if f.is_integer() else f"{f:.10g}"
        except ValueError:
            pass
    # Simple integer fraction \frac{a}{b} -> canonical reduced fraction
    m_frac = re.fullmatch(r"\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}", s)
    if m_frac:
        num, den = int(m_frac.group(1)), int(m_frac.group(2))
        if den != 0:
            g = math.gcd(abs(num), abs(den))
            num //= g
            den //= g
            if den < 0:
                num, den = -num, -den
            return str(num) if den == 1 else f"{num}/{den}"
    return s.upper() if re.fullmatch(r"[A-Ja-j]", s) else s


def extract_structured_answer(
    content: str,
    reasoning: str = "",
    tool_calls: list[Any] | None = None,
) -> tuple[str | None, str]:
    """Return (canonical_answer, kind) where kind in {'tool', 'boxed', 'mcq', 'none'}."""
    if tool_calls:
        sig = []
        for tc in tool_calls:
            fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
            if fn is None:
                continue
            name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", "")
            raw_args = fn.get("arguments") if isinstance(fn, dict) else getattr(fn, "arguments", "")
            try:
                norm_args = json.dumps(json.loads(raw_args), sort_keys=True, separators=(",", ":"))
            except Exception:
                norm_args = str(raw_args).strip()
            sig.append((str(name), norm_args))
        if sig:
            return json.dumps(sig, separators=(",", ":")), "tool"

    # If final visible content contains a fenced code block (LiveCodeBench / SciCode / coding),
    # do NOT scrape incidental \boxed{...} or ANSWER: mentions out of the reasoning trace!
    sources = (content,) if "```" in (content or "") else (content, reasoning)

    # 1. Explicit LaTeX \boxed{...} (prefer final content, fallback to reasoning)
    for src in sources:
        boxed = _extract_boxed(src)
        if boxed:
            return _canonicalize_answer(boxed), "boxed"

    # 2. Explicit ANSWER: X / Final Answer: X (MCQ letter or short scalar)
    for src in sources:
        if not src:
            continue
        m_mcq = re.findall(r"(?i)ANSWER\s*[:=]\s*\*?\*?\(?([A-J])\)?\*?\*?(?:\b|$)", src)
        if m_mcq:
            return m_mcq[-1].upper(), "mcq"
        m_fin = re.findall(r"(?i)(?:final|correct)\s+answer\s*(?:is|:)\s*\*?\*?\(?([A-J])\)?\*?\*?(?:\b|$)", src)
        if m_fin:
            return m_fin[-1].upper(), "mcq"
        m_num = re.findall(r"(?i)ANSWER\s*[:=]\s*\*?\*?\$?([+-]?\d[\d,\.]*(?:/\d+)?)\$?\*?\*?(?:\s|$|\.)", src)
        if m_num:
            return _canonicalize_answer(m_num[-1]), "boxed"

    return None, "none"


def _ngram_counter(seq: str | list[str], n: int) -> Counter:
    if len(seq) < n:
        return Counter()
    if isinstance(seq, str):
        return Counter(seq[i : i + n] for i in range(len(seq) - n + 1))
    return Counter(tuple(seq[i : i + n]) for i in range(len(seq) - n + 1))


def _f1_overlap(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    inter = sum((a & b).values())
    if inter == 0:
        return 0.0
    return (2.0 * inter) / (sum(a.values()) + sum(b.values()))


def chrf_word_similarity(text_a: str, text_b: str) -> float:
    sa = re.sub(r"\s+", " ", (text_a or "").strip())
    sb = re.sub(r"\s+", " ", (text_b or "").strip())
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    sa_s = sa[:4000]
    sb_s = sb[:4000]
    wa = sa_s.lower().split()
    wb = sb_s.lower().split()
    scores = [
        _f1_overlap(_ngram_counter(sa_s, n), _ngram_counter(sb_s, n)) for n in (3, 4, 5)
    ] + [
        _f1_overlap(_ngram_counter(wa, n), _ngram_counter(wb, n)) for n in (1, 2, 3)
    ]
    return sum(scores) / len(scores)


# ---------------------------------------------------------------------------
# Candidate Representation & Consensus Selector
# ---------------------------------------------------------------------------

@dataclass
class ConsensusCandidate:
    index: int
    role: str
    response: Any
    content: str
    reasoning: str
    finish_reason: str | None
    conf: dict[str, Any]
    answer: str | None
    answer_kind: str
    looping: bool
    has_code: bool
    ast_ok: bool
    elapsed_s: float


def _z_softmax_weights(scores: list[float], alpha: float = 1.0, std_floor: float = 0.5) -> list[float]:
    if not scores:
        return []
    if len(scores) == 1:
        return [1.0]
    mean = sum(scores) / len(scores)
    var = sum((x - mean) ** 2 for x in scores) / len(scores)
    std = max(math.sqrt(var), std_floor)
    zs = [max(-4.0, min(4.0, alpha * (x - mean) / std)) for x in scores]
    m = max(zs)
    return [math.exp(z - m) for z in zs]


def _bounded_confidence_weights(
    scores: list[float],
    *,
    beta: float = 0.30,
    std_floor: float = 0.5,
) -> list[float]:
    """Bounded within-question confidence weights in [1 - beta, 1 + beta].

    Prevents a single overconfident stream (<= 1.30) from overruling two clean
    agreeing streams (>= 1.40), while decisively breaking ties by confidence.
    """
    if not scores:
        return []
    if len(scores) == 1:
        return [1.0]
    mean = sum(scores) / len(scores)
    var = sum((x - mean) ** 2 for x in scores) / len(scores)
    std = max(math.sqrt(var), std_floor)
    return [1.0 + beta * math.tanh((x - mean) / std) for x in scores]


def _has_final_output(cand: ConsensusCandidate) -> bool:
    return bool((cand.content or "").strip()) or cand.answer_kind == "tool"


def _is_clean_candidate(cand: ConsensusCandidate) -> bool:
    return (
        cand.finish_reason in ("stop", "tool_calls")
        and _has_final_output(cand)
        and not cand.looping
    )


def _clean_multiplier(cand: ConsensusCandidate) -> float:
    if cand.looping:
        return 0.05
    if cand.finish_reason not in ("stop", "tool_calls"):
        return 0.10
    if not _has_final_output(cand):
        return 0.15
    return 1.0


def _weighted_vote(
    cands: list[ConsensusCandidate],
    weights: list[float],
    tie_scores: list[float],
    *,
    top_eta: float = 1.0,
) -> int:
    n = len(cands)

    def _trace_rank(i: int) -> tuple:
        return (
            cands[i].finish_reason in ("stop", "tool_calls"),
            _has_final_output(cands[i]),
            not cands[i].looping,
            tie_scores[i],
        )

    valid = [i for i in range(n) if cands[i].answer is not None]
    if not valid:
        return max(range(n), key=_trace_rank)
    clean_valid = [i for i in valid if _is_clean_candidate(cands[i])]
    pool = clean_valid if clean_valid else valid
    if top_eta < 1.0 and len(pool) >= 4:
        keep = max(2, math.ceil(top_eta * len(pool)))
        pool = sorted(pool, key=lambda i: tie_scores[i], reverse=True)[:keep]

    ans_weight: dict[str, float] = defaultdict(float)
    ans_members: dict[str, list[int]] = defaultdict(list)
    for idx in pool:
        ans = cands[idx].answer
        if ans is None:
            continue
        ans_weight[ans] += weights[idx]
        ans_members[ans].append(idx)

    if not ans_weight:
        return max(pool, key=_trace_rank)

    win_ans = max(
        ans_weight.keys(),
        key=lambda a: (round(ans_weight[a], 9), max(tie_scores[i] for i in ans_members[a])),
    )
    return max(ans_members[win_ans], key=_trace_rank)


def _mbr_select(cands: list[ConsensusCandidate], alpha: float = 1.0) -> int:
    n = len(cands)
    if n == 1:
        return 0
    clean_idxs = [i for i in range(n) if _is_clean_candidate(cands[i])]
    any_code = any(c.has_code for c in cands)
    code_infos = [analyze_python_code(c.content) if any_code else None for c in cands]
    has_stubs = [bool(ci and ci["has_stub"]) for ci in code_infos]
    if len(clean_idxs) == 1 and (not any_code or (cands[clean_idxs[0]].ast_ok and not has_stubs[clean_idxs[0]])):
        return clean_idxs[0]

    sc_vals = [float(c.conf.get("self_certainty", c.conf["deepconf_composite"])) for c in cands]
    tail_vals = [float(c.conf.get("tail_conf", s)) for c, s in zip(cands, sc_vals)]
    confs = [0.60 * s + 0.40 * t for s, t in zip(sc_vals, tail_vals)]
    bw = _bounded_confidence_weights(confs, beta=0.30)

    def _code_weight_mult(i: int) -> float:
        if not any_code:
            return 1.0
        if not cands[i].ast_ok or has_stubs[i]:
            return 0.15
        return 1.0

    w = [bw[i] * _clean_multiplier(cands[i]) * _code_weight_mult(i) for i in range(n)]
    texts = [c.content or c.reasoning for c in cands]

    mbr_raw = []
    for i in range(n):
        num = 0.0
        den = 0.0
        for j in range(n):
            if i == j:
                continue
            if any_code and code_infos[i] and code_infos[j] and code_infos[i]["norm_code"] and code_infos[j]["norm_code"]:
                sim = code_similarity(code_infos[i], code_infos[j])
            else:
                sim = chrf_word_similarity(texts[i], texts[j])
            num += w[j] * sim
            den += w[j]
        mbr_raw.append(num / den if den > 1e-9 else 0.0)

    def _minmax(vals: list[float]) -> list[float]:
        lo, hi = min(vals), max(vals)
        return [0.5] * len(vals) if hi - lo < 1e-8 else [(v - lo) / (hi - lo) for v in vals]

    mbr_n = _minmax(mbr_raw)
    conf_n = _minmax(confs)
    scores = []
    for i, c in enumerate(cands):
        sc = 0.55 * mbr_n[i] + 0.45 * conf_n[i]
        if any_code:
            sc += 0.30 if (c.ast_ok and not has_stubs[i]) else -0.45
            if has_stubs[i]:
                sc -= 0.35
        if c.looping:
            sc -= 0.50
        if c.finish_reason not in ("stop", "tool_calls"):
            sc -= 0.40
        if not _has_final_output(c):
            sc -= 0.35
        scores.append(sc)

    if any_code:
        clean_ast = [i for i in clean_idxs if cands[i].ast_ok and not has_stubs[i]]
        if clean_ast:
            pool = clean_ast
        else:
            any_ast = [i for i in range(n) if cands[i].ast_ok and not has_stubs[i] and not cands[i].looping]
            pool = any_ast or clean_idxs or list(range(n))
    else:
        pool = clean_idxs if clean_idxs else list(range(n))
    return max(
        pool,
        key=lambda i: (
            cands[i].finish_reason in ("stop", "tool_calls"),
            _has_final_output(cands[i]),
            not cands[i].looping,
            (cands[i].ast_ok and not has_stubs[i]) if any_code else True,
            scores[i],
        ),
    )


def select_winner(cands: list[ConsensusCandidate], strategy: str = "auto") -> int:
    """Select the winning candidate index from completed consensus streams."""
    if not cands:
        raise ValueError("Cannot select consensus from empty candidate list")
    if len(cands) == 1:
        return 0

    n = len(cands)
    clean_m = [_clean_multiplier(c) for c in cands]
    dc_vals = [float(c.conf["deepconf_composite"]) for c in cands]
    sc_vals = [float(c.conf["self_certainty"]) for c in cands]
    tail_vals = [float(c.conf.get("tail_conf", c.conf["self_certainty"])) for c in cands]
    sc_tail_vals = [0.60 * s + 0.40 * t for s, t in zip(sc_vals, tail_vals)]
    lp_vals = [float(c.conf["mean_tok_lp"]) for c in cands]
    auto_eta = 1.0 if n <= 6 else 0.75

    if strategy == "majority":
        return _weighted_vote(cands, [1.0 * m for m in clean_m], [float(-i) for i in range(n)])
    if strategy == "logprob":
        w = [bw * m for bw, m in zip(_bounded_confidence_weights(lp_vals, beta=0.30, std_floor=0.15), clean_m)]
        return _weighted_vote(cands, w, lp_vals)
    if strategy == "self_certainty":
        w = [bw * m for bw, m in zip(_bounded_confidence_weights(sc_vals, beta=0.30), clean_m)]
        return _weighted_vote(cands, w, sc_vals)
    if strategy == "borda":
        order = sorted(range(n), key=lambda i: sc_vals[i])
        bw = [0.0] * n
        for r0, idx in enumerate(order):
            bw[idx] = float(r0 + 1) * clean_m[idx]
        return _weighted_vote(cands, bw, sc_vals)
    if strategy == "bon":
        return max(
            range(n),
            key=lambda i: (
                cands[i].finish_reason in ("stop", "tool_calls"),
                _has_final_output(cands[i]),
                not cands[i].looping,
                dc_vals[i],
            ),
        )
    if strategy == "mbr":
        return _mbr_select(cands)
    if strategy == "deepconf":
        w = [bw * m for bw, m in zip(_bounded_confidence_weights(dc_vals, beta=0.30), clean_m)]
        return _weighted_vote(cands, w, dc_vals, top_eta=1.0)

    # Default "auto":
    #   1. Tool calls -> confidence-weighted vote over canonical tool-call signatures.
    #   2. Coding responses (majority of streams emit code blocks) -> code-normalized +
    #      AST-skeleton MBR + DeepConf + strict AST/stub/loop guard (prevents incidental
    #      \boxed{...} formulas inside scientific coding derivations from hijacking routing).
    #   3. Structured MCQ / boxed math -> Bounded Self-Certainty + DeepConf Tail vote.
    #   4. Open-ended prose -> Confidence-Weighted chrF++ MBR.
    has_tools = any(c.answer_kind == "tool" for c in cands)
    if has_tools:
        w = [bw * m for bw, m in zip(_bounded_confidence_weights(sc_tail_vals, beta=0.30), clean_m)]
        return _weighted_vote(cands, w, sc_tail_vals, top_eta=1.0)
    clean_cands = [c for c in cands if _is_clean_candidate(c)]
    clean_code_count = sum(1 for c in clean_cands if c.has_code)
    code_count = sum(1 for c in cands if c.has_code)
    if (clean_cands and clean_code_count >= max(1, (len(clean_cands) + 1) // 2)) or (
        code_count >= max(1, (n + 1) // 2)
    ):
        return _mbr_select(cands)
    structured = sum(1 for c in cands if c.answer is not None)
    if structured >= 1:
        w = [bw * m for bw, m in zip(_bounded_confidence_weights(sc_tail_vals, beta=0.30), clean_m)]
        return _weighted_vote(cands, w, sc_tail_vals, top_eta=1.0)
    return _mbr_select(cands)


# ---------------------------------------------------------------------------
# Zero-Execution Long-Artifact Selection (Static Hygiene + DeepConf-v2 + Framing)
# ---------------------------------------------------------------------------

def _deepconf_v2_score(cand: ConsensusCandidate) -> float:
    """DeepConf-v2 score emphasizing bottom10_conf (catches local collapses) + tail_conf."""
    conf = getattr(cand, "conf", None) or {}
    sc = float(conf.get("self_certainty", conf.get("deepconf_composite", 0.0)))
    tail = float(conf.get("tail_conf", sc))
    b10 = float(conf.get("bottom10_conf", conf.get("min_win_conf", sc)))
    return 0.45 * b10 + 0.35 * tail + 0.20 * sc


def _get_message_tool_calls(cand: ConsensusCandidate) -> list[Any]:
    try:
        ch = cand.response.choices[0]
        msg = getattr(ch, "message", None)
        tcs = getattr(msg, "tool_calls", None)
        return list(tcs) if tcs else []
    except Exception:
        return []


def _extract_tool_artifact(cand: ConsensusCandidate) -> dict[str, Any] | None:
    """Detect whether a candidate emits a long generative file-write / code-edit tool call."""
    tcs = _get_message_tool_calls(cand)
    if not tcs:
        return None
    best_name = ""
    best_path = ""
    best_payload = ""
    total_arg_chars = 0
    for tc in tcs:
        fn = getattr(tc, "function", None)
        if fn is None and isinstance(tc, dict):
            fn = tc.get("function")
        if fn is None:
            continue
        name = str(getattr(fn, "name", None) or (fn.get("name") if isinstance(fn, dict) else "") or "")
        raw_args = getattr(fn, "arguments", None) if not isinstance(fn, dict) else fn.get("arguments")
        if isinstance(raw_args, dict):
            args_dict = raw_args
            args_str = json.dumps(raw_args, ensure_ascii=False)
        else:
            args_str = str(raw_args or "")
            try:
                args_dict = json.loads(args_str) if args_str.strip().startswith("{") else {}
            except Exception:
                args_dict = {}
        total_arg_chars += len(args_str)
        cand_path = ""
        cand_payload = ""
        if isinstance(args_dict, dict):
            for pk in ("path", "file_path", "filename", "target_file", "TargetFile", "Path"):
                if isinstance(args_dict.get(pk), str) and args_dict[pk].strip():
                    cand_path = args_dict[pk].strip()
                    break
            for v in args_dict.values():
                if isinstance(v, str) and len(v) > len(cand_payload):
                    cand_payload = v
        elif len(args_str) > len(cand_payload):
            cand_payload = args_str
        if len(cand_payload) > len(best_payload):
            best_payload = cand_payload
            best_name = name
            best_path = cand_path
    if not best_payload and total_arg_chars == 0:
        return None
    return {
        "tool_name": best_name,
        "path": best_path,
        "payload": best_payload,
        "payload_chars": len(best_payload),
        "total_arg_chars": total_arg_chars,
        "num_calls": len(tcs),
    }


def _check_artifact_integrity(payload: str, path: str = "") -> tuple[bool, list[str]]:
    """Domain-agnostic static integrity check for long written code / HTML / JSON files."""
    issues: list[str] = []
    txt = (payload or "").strip()
    if len(txt) < 120:
        issues.append("very_short_payload")
    low = txt.lower()
    ext = Path(path).suffix.lower() if path else ""
    is_html = ext in (".html", ".htm") or "<html" in low[:600] or "<!doctype html" in low[:600]
    if is_html:
        if "<html" in low and "</html>" not in low:
            issues.append("unclosed_html")
        n_open_script = len(re.findall(r"<script\b", low))
        n_close_script = len(re.findall(r"</script>", low))
        if n_open_script > 0 and n_close_script < n_open_script:
            issues.append("unclosed_script")
        if "<body" in low and "</body>" not in low:
            issues.append("unclosed_body")
    if ext == ".json":
        try:
            json.loads(txt)
        except Exception:
            issues.append("invalid_json")
    if ext == ".py":
        try:
            compile(txt, path or "<artifact>", "exec")
        except SyntaxError:
            issues.append("python_syntax_error")
    if txt.endswith(("...", "// TODO", "# TODO", "/* TODO")):
        issues.append("trailing_todo_or_ellipsis")
    return (len(issues) == 0), issues


def _camera_framing_note(payload: str) -> str:
    """Inspect Three.js camera.position.set(x,y,z) to flag overly close/clipped framing."""
    m = re.search(r"camera\.position\.set\(\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*\)", payload or "")
    if not m:
        return "cam=unknown"
    try:
        x, y, z = float(m.group(1)), float(m.group(2)), float(m.group(3))
        dist = (x * x + y * y + z * z) ** 0.5
        return f"cam=({x:.0f},{y:.0f},{z:.0f}) dist={dist:.0f}" + (" [WARN:very_close]" if dist < 24 else "")
    except Exception:
        return "cam=unknown"


def _check_artifact_hygiene(payload: str, path: str, user_spec: str = "") -> tuple[int, list[str], str]:
    """Return (penalty_score, hazards, cam_note) using purely static checks (zero execution)."""
    ok_base, issues = _check_artifact_integrity(payload, path)
    hazards = list(issues)
    penalty = 0 if ok_base else 10
    cam_note = _camera_framing_note(payload)

    pl = path.lower()
    is_html = pl.endswith((".html", ".htm")) or "<html" in payload[:1200].lower()
    if is_html:
        low = payload.lower()
        if re.search(r"three@0\.1[0-4]\d", low) and "three/addons/" in low:
            penalty += 5
            hazards.append("legacy_three_addons_mismatch")
        wants_3d = any(k in user_spec.lower() for k in ("voxel", "three.js", "threejs", "webgl", "3d"))
        if wants_3d:
            has_three = ("three" in low) and ("webglrenderer" in low or "perspectivecamera" in low)
            if not has_three:
                penalty += 6
                hazards.append("missing_threejs_renderer")
            has_canvas_tag = "<canvas" in low
            appends_renderer = bool(re.search(r"appendchild\s*\([^)]*domelement", low))
            uses_existing_canvas = bool(re.search(r"canvas\s*:", low))
            if has_canvas_tag and appends_renderer and not uses_existing_canvas:
                penalty += 4
                hazards.append("duplicate_canvas_risk")
            if "instancedmesh" in low:
                has_color_setup = any(k in low for k in ("setcolorat", "instancecolor", "vertexcolors", "color:"))
                if not has_color_setup:
                    penalty += 3
                    hazards.append("instanced_mesh_no_colors")
        if "[WARN:very_close]" in cam_note:
            penalty += 1
            hazards.append("camera_too_close")
    return penalty, hazards, cam_note


def _is_long_generative_tool_batch(cands: list[ConsensusCandidate], threshold_chars: int = 1500) -> bool:
    """True when candidates emit long generative file-write tool payloads without exact majority."""
    arts = [_extract_tool_artifact(c) for c in cands]
    long_arts = [a for a in arts if a is not None and a["payload_chars"] >= threshold_chars]
    if not long_arts:
        return False
    sigs = [c.answer for c in cands if c.answer_kind == "tool" and c.answer is not None]
    if sigs:
        _, top_cnt = Counter(sigs).most_common(1)[0]
        if top_cnt >= (len(cands) // 2) + 1:
            return False
    return len(long_arts) >= max(1, (len(cands) + 1) // 3)


def _stringify_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            elif hasattr(item, "text") and isinstance(getattr(item, "text"), str):
                parts.append(getattr(item, "text"))
        return "\n".join(parts)
    return str(content or "")


def _extract_user_spec_from_request(request: Any, max_chars: int = 8000) -> str:
    msgs = getattr(request, "messages", None)
    if msgs:
        user_texts: list[str] = []
        for m in msgs:
            role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
            if role == "user":
                c = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
                t = _stringify_message_content(c).strip()
                if t:
                    user_texts.append(t)
        if user_texts:
            spec = user_texts[0] if len(user_texts) == 1 else f"[Initial Task]\n{user_texts[0]}\n\n[Latest Instruction]\n{user_texts[-1]}"
            return spec[:max_chars]
    prompt = getattr(request, "prompt", None)
    return prompt[:max_chars] if isinstance(prompt, str) else ""


def _truncate_artifact_for_judge(payload: str, max_chars: int = 38000) -> str:
    if len(payload) <= max_chars:
        return payload
    head = int(max_chars * 0.50)
    tail = int(max_chars * 0.35)
    mid_budget = max_chars - head - tail
    mid_start = max(head, (len(payload) - mid_budget) // 2)
    return (
        payload[:head]
        + f"\n\n/* ... [{mid_start - head} chars omitted] ... */\n\n"
        + payload[mid_start : mid_start + mid_budget]
        + f"\n\n/* ... [{len(payload) - tail - (mid_start + mid_budget)} chars omitted] ... */\n\n"
        + payload[-tail:]
    )


def _artifact_structural_summary(art: dict[str, Any]) -> str:
    txt = art["payload"]
    lines = txt.count("\n") + 1
    funcs = len(re.findall(r"\b(?:function\s+\w+|const\s+\w+\s*=\s*\(|def\s+\w+\s*\()", txt))
    return f"tool={art['tool_name']}, path={art['path'] or '(n/a)'}, chars={len(txt):,}, lines={lines:,}, defs~={funcs}"


def _extract_judge_choice(text: str, num_choices: int) -> int | None:
    if not text:
        return None
    boxed = re.findall(r"\\boxed\{\s*(?:Candidate\s*)?#?(\d+)\s*\}", text, flags=re.IGNORECASE)
    if boxed:
        v = int(boxed[-1])
        if 1 <= v <= num_choices:
            return v - 1
    for pat in (
        r"(?:FINAL\s+)?WINNER\s*[:=]\s*(?:Candidate\s*)?#?(\d+)",
        r"(?:BEST|SELECTED|CHOSEN)\s+CANDIDATE\s*[:=]\s*#?(\d+)",
        r"CANDIDATE\s+#?(\d+)\s+(?:IS\s+THE\s+WINNER|WINS|IS\s+BETTER|IS\s+BEST)",
    ):
        ms = re.findall(pat, text, flags=re.IGNORECASE)
        if ms:
            v = int(ms[-1])
            if 1 <= v <= num_choices:
                return v - 1
    tail_lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()][-2:]
    for ln in reversed(tail_lines):
        m = re.search(r"\b(\d+)\b", ln)
        if m:
            v = int(m.group(1))
            if 1 <= v <= num_choices:
                return v - 1
    return None


def _build_judge_request(
    orig_request: Any,
    messages: list[dict[str, Any]],
    *,
    judge_id: str,
    max_tokens: int = 2048,
    reasoning_effort: str = "low",
) -> Any:
    updates: dict[str, Any] = {
        "messages": messages,
        "stream": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
    }
    for attr, val in (
        ("max_completion_tokens", max_tokens),
        ("request_id", judge_id),
        ("stream_options", None),
        ("top_k", 0),
        ("min_p", 0.0),
        ("presence_penalty", 0.0),
        ("frequency_penalty", 0.0),
        ("logprobs", False),
        ("top_logprobs", None),
        ("tools", None),
        ("tool_choice", None),
        ("n", 1),
        ("seed", 0),
    ):
        if hasattr(orig_request, attr):
            updates[attr] = val
    if hasattr(orig_request, "chat_template_kwargs"):
        orig_ctk = getattr(orig_request, "chat_template_kwargs", None)
        ctk = dict(orig_ctk) if isinstance(orig_ctk, dict) else {}
        ctk["reasoning_effort"] = "low" if reasoning_effort == "medium" else reasoning_effort
        ctk["preserve_thinking"] = False
        updates["chat_template_kwargs"] = ctk
    if hasattr(orig_request, "model_copy"):
        return orig_request.model_copy(update=updates)
    cloned = copy.copy(orig_request)
    for k, v in updates.items():
        setattr(cloned, k, v)
    return cloned


async def _run_artifact_judge_call(
    serving_self: Any,
    original_fn: Any,
    orig_request: Any,
    raw_request: Any,
    messages: list[dict[str, Any]],
    *,
    tag: str = "art",
    max_tokens: int = 2048,
    reasoning_effort: str = "low",
    timeout_s: float = 600.0,
) -> tuple[str, str, int]:
    base_req_id = str(getattr(orig_request, "request_id", None) or uuid.uuid4().hex[:12])
    judge_req = _build_judge_request(
        orig_request,
        messages,
        judge_id=f"{base_req_id}-judge-{tag}",
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
    )
    judge_raw = _SubStreamRawRequest(raw_request, f"-judge-{tag}") if raw_request is not None else None
    if judge_raw is not None:
        try:
            hdrs = {k.lower(): v for k, v in judge_raw.headers.items()}
            hdrs["x-kaillm-consensus"] = "0"
            hdrs["x-kaillm-consensus-bypass"] = "1"
            judge_raw._headers = _CIHeaders(list(hdrs.items()))
        except Exception:
            pass
    res = await asyncio.wait_for(original_fn(serving_self, judge_req, judge_raw), timeout=timeout_s)
    choices = getattr(res, "choices", None)
    if not choices:
        return "", "", 0
    msg = getattr(choices[0], "message", None)
    if msg is None:
        return "", "", 0
    content = str(getattr(msg, "content", None) or "")
    reasoning = str(getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or "")
    usage = getattr(res, "usage", None)
    ct = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
    return content, reasoning, ct


async def _select_long_artifact_winner(
    serving_self: Any,
    original_fn: Any,
    orig_request: Any,
    raw_request: Any,
    cands: list[ConsensusCandidate],
    *,
    is_chat: bool,
    enable_judge: bool = True,
) -> tuple[int, dict[str, Any]]:
    """Zero-execution artifact selector: static hygiene + DeepConf-v2 gate + framing-aware judge."""
    user_spec = _extract_user_spec_from_request(orig_request, max_chars=8000)
    t0 = time.monotonic()

    raw_entries: list[tuple[int, dict[str, Any], int, list[str], float, bool, str]] = []
    seen_payloads: set[str] = set()
    for i, cand in enumerate(cands):
        art = _extract_tool_artifact(cand)
        if art is None or art["payload_chars"] < 1500:
            continue
        norm_p = art["payload"].strip()
        if norm_p in seen_payloads:
            continue
        seen_payloads.add(norm_p)
        pen, hyg_issues, cam_note = _check_artifact_hygiene(art["payload"], art.get("path", ""), user_spec)
        dc = _deepconf_v2_score(cand)
        raw_entries.append((i, art, pen, hyg_issues, dc, _is_clean_candidate(cand), cam_note))

    if not raw_entries:
        return select_winner(cands, strategy="auto"), {"selector": "artifact_empty_fallback"}

    clean_entries = [e for e in raw_entries if e[5]]
    base_pool = clean_entries if clean_entries else raw_entries
    min_pen = min(e[2] for e in base_pool)
    hygiene_pool = [e for e in base_pool if e[2] <= min_pen + 1]
    if len(hygiene_pool) == 1:
        return hygiene_pool[0][0], {"selector": "artifact_hygiene_unique", "min_pen": min_pen}

    hygiene_pool.sort(key=lambda e: (e[2], -e[4]))
    best_dc = max(e[4] for e in hygiene_pool)
    if len(hygiene_pool) == 2:
        if abs(hygiene_pool[0][4] - hygiene_pool[1][4]) > 1.2 and hygiene_pool[0][2] == hygiene_pool[1][2]:
            best_i = max(hygiene_pool, key=lambda e: e[4])[0]
            return best_i, {"selector": "artifact_reliability_gate_n2", "min_pen": min_pen}
        top_entries = hygiene_pool
    else:
        keep_n = min(4, max(2, math.ceil(0.60 * len(hygiene_pool))))
        gated = [e for e in hygiene_pool[:keep_n] if (best_dc - e[4]) <= 0.9]
        top_entries = gated if len(gated) >= 2 else hygiene_pool[:2]

    if enable_judge and is_chat:
        try:
            per_cand = min(38000, max(16000, 128000 // len(top_entries)))
            blocks = []
            for slot, (_idx, art, _pen, issues, dc, _cl, cam_note) in enumerate(top_entries, 1):
                summ = _artifact_structural_summary(art)
                hz = f", hazards={issues}" if issues else ", hazards=none"
                code_ex = _truncate_artifact_for_judge(art["payload"], max_chars=per_cand)
                blocks.append(
                    f"=== Candidate {slot} ({summ}; {cam_note}{hz}; conf={dc:.2f}) ===\n"
                    f"```html\n{code_ex}\n```"
                )
            prompt = (
                "You are an expert senior graphics & software engineer reviewing candidate implementations.\n"
                "All candidates below already passed reliability screening. Pick the SINGLE best working candidate.\n\n"
                f"=== TASK SPECIFICATION ===\n{user_spec}\n\n"
                + "\n\n".join(blocks)
                + "\n\nStrict Evaluation Rubric (in priority order):\n"
                "1. RUNTIME RELIABILITY FIRST: Verify valid imports/CDN versions, valid WebGLRenderer/camera/"
                "lighting/render loop, proper colors/materials (setColorAt / MeshStandardMaterial colors, NOT monochrome gray), "
                "and zero missing variables or broken geometry.\n"
                "2. HERO CAMERA FRAMING: Strongly prefer a WIDE 3/4 establishing hero camera (`camera.position` far enough back "
                "to frame the ENTIRE scene cleanly without clipping into walls or cutting off key structures).\n"
                "3. ANTI-VERBOSITY & VISUAL RICHNESS: Prefer clean, solid, visually rich landmarks, color contrast, and complete "
                "interactive controls over risky fragile shaders or bloated boilerplate.\n"
                "4. Be concise (under 250 words).\n"
                f"5. End with your winner inside \\boxed{{k}} where k is an integer from 1 to {len(top_entries)}."
            )
            content, reasoning, jt = await _run_artifact_judge_call(
                serving_self, original_fn, orig_request, raw_request,
                [{"role": "user", "content": prompt}],
                tag="art", max_tokens=2048, reasoning_effort="low", timeout_s=600.0,
            )
            choice = _extract_judge_choice(content, len(top_entries))
            if choice is None and reasoning:
                choice = _extract_judge_choice(reasoning[-1200:], len(top_entries))
            if choice is not None:
                return top_entries[choice][0], {
                    "selector": "genselect_artifact",
                    "min_pen": min_pen,
                    "survivors": len(top_entries),
                    "picked_slot": choice + 1,
                    "judge_tokens": jt,
                    "judge_s": round(time.monotonic() - t0, 2),
                }
        except Exception as exc:
            logger.warning("Consensus artifact judge failed (%s); falling back to hygiene+DeepConf", exc)

    return top_entries[0][0], {
        "selector": "artifact_hygiene_deepconf",
        "min_pen": min_pen,
        "survivors": len(top_entries),
    }


# ---------------------------------------------------------------------------
# Candidate Extraction from vLLM OpenAI Responses + Logprob Cleanup
# ---------------------------------------------------------------------------

def _build_candidate_from_response(
    index: int,
    role: str,
    response: Any,
    elapsed_s: float,
    *,
    is_chat: bool,
) -> ConsensusCandidate | None:
    choices = getattr(response, "choices", None)
    if not choices:
        return None
    choice = choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    tool_calls = None
    if is_chat:
        msg = getattr(choice, "message", None)
        raw_content = (getattr(msg, "content", None) or "") if msg is not None else ""
        raw_reasoning = (
            getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
        ) if msg is not None else None
        tool_calls = getattr(msg, "tool_calls", None) if msg is not None else None
        reasoning, content = _split_reasoning_and_content(raw_content, raw_reasoning)
    else:
        raw_text = getattr(choice, "text", None) or ""
        reasoning, content = _split_reasoning_and_content(raw_text, None)

    tok_lps, topk_lps = _extract_choice_logprobs(choice)
    conf = compute_confidence_metrics(tok_lps, topk_lps)
    full_text = f"{reasoning}\n{content}".strip() if reasoning else content
    looping = is_repetition_loop(full_text)
    has_code, ast_ok = check_python_code(content)
    answer, kind = extract_structured_answer(content, reasoning, tool_calls)
    return ConsensusCandidate(
        index=index,
        role=role,
        response=response,
        content=content,
        reasoning=reasoning,
        finish_reason=finish_reason,
        conf=conf,
        answer=answer,
        answer_kind=kind,
        looping=looping,
        has_code=has_code,
        ast_ok=ast_ok,
        elapsed_s=elapsed_s,
    )


def _restore_requested_logprobs(response: Any, orig_request: Any, *, is_chat: bool) -> Any:
    """Trim or clear internal consensus logprobs so the returned response matches client request."""
    choices = getattr(response, "choices", None)
    if not choices:
        return response
    ch = choices[0]
    if is_chat:
        if not getattr(orig_request, "logprobs", False):
            ch.logprobs = None
        else:
            want = int(getattr(orig_request, "top_logprobs", 0) or 0)
            lp = getattr(ch, "logprobs", None)
            if lp is not None and getattr(lp, "content", None):
                for step in lp.content:
                    if getattr(step, "top_logprobs", None) is not None:
                        step.top_logprobs = step.top_logprobs[:want]
    else:
        want_lp = getattr(orig_request, "logprobs", None)
        if want_lp is None:
            ch.logprobs = None
        else:
            lp = getattr(ch, "logprobs", None)
            if lp is not None and getattr(lp, "top_logprobs", None):
                k = int(want_lp)
                lp.top_logprobs = [
                    dict(sorted(d.items(), key=lambda kv: kv[1], reverse=True)[:k])
                    if isinstance(d, dict) else d
                    for d in lp.top_logprobs
                ]
    return response


# ---------------------------------------------------------------------------
# Concurrent Single-Pass Batch Runner with Online Quorum & Straggler Abort
# ---------------------------------------------------------------------------

def _should_bypass(request: Any, raw_request: Any, cfg: ConsensusConfig, *, is_chat: bool) -> bool:
    if cfg.streams < 2:
        return True
    if (getattr(request, "n", 1) or 1) != 1:
        return True
    if getattr(request, "use_beam_search", False):
        return True
    if getattr(request, "best_of", None) not in (None, 1):
        return True
    if getattr(request, "echo", False) or getattr(request, "prompt_logprobs", None) is not None:
        return True
    if getattr(request, "logprob_token_ids", None):
        return True
    max_toks = getattr(request, "max_completion_tokens", None)
    if max_toks is None:
        max_toks = getattr(request, "max_tokens", None)
    if max_toks is not None and int(max_toks) <= 1:
        return True
    # Per-request opt-out via HTTP header `X-KaiLLM-Consensus: false|0`
    if raw_request is not None:
        hdrs = getattr(raw_request, "headers", None)
        if hdrs is not None:
            hdr_val = hdrs.get("x-kaillm-consensus")
            if hdr_val is not None and str(hdr_val).strip().lower() in ("0", "false", "no", "off"):
                return True
    # Per-request opt-out via `vllm_xargs={"consensus": 0}` or Pydantic `model_extra`
    for mapping in (getattr(request, "vllm_xargs", None), getattr(request, "model_extra", None)):
        if isinstance(mapping, dict) and "consensus" in mapping:
            val = mapping["consensus"]
            if val is False or str(val).strip().lower() in ("0", "false", "no", "off"):
                return True
    return False


def _request_override_config(request: Any, raw_request: Any, base: ConsensusConfig) -> ConsensusConfig:
    """Allow optional per-request tuning via `vllm_xargs` or headers without touching core protocol."""
    k = base.streams
    strategy = base.strategy
    early_stop = base.early_stop
    portfolio = base.portfolio

    xargs = getattr(request, "vllm_xargs", None)
    if isinstance(xargs, dict):
        if "consensus_streams" in xargs:
            try:
                k = max(2, int(xargs["consensus_streams"]))
            except (TypeError, ValueError):
                pass
        if "consensus_strategy" in xargs and str(xargs["consensus_strategy"]).lower() in VALID_STRATEGIES:
            strategy = str(xargs["consensus_strategy"]).lower()
        if "consensus_portfolio" in xargs and str(xargs["consensus_portfolio"]).lower() in VALID_PORTFOLIOS:
            portfolio = str(xargs["consensus_portfolio"]).lower()
        if "consensus_early_stop" in xargs:
            early_stop = str(xargs["consensus_early_stop"]).lower() not in ("0", "false", "no", "off")

    if raw_request is not None and getattr(raw_request, "headers", None) is not None:
        hdrs = raw_request.headers
        if hdrs.get("x-kaillm-consensus-strategy", "").lower() in VALID_STRATEGIES:
            strategy = hdrs["x-kaillm-consensus-strategy"].lower()
        if hdrs.get("x-kaillm-consensus-streams"):
            try:
                k = max(2, int(hdrs["x-kaillm-consensus-streams"]))
            except ValueError:
                pass
    return ConsensusConfig(
        streams=k,
        strategy=strategy,
        portfolio=portfolio,
        anchor_temp=base.anchor_temp,
        early_stop=early_stop,
        top_logprobs=base.top_logprobs,
        spec_active=base.spec_active,
        stream_internal=base.stream_internal,
        straggler_mult=base.straggler_mult,
        live_loop_abort=base.live_loop_abort,
    )


class _CIHeaders:
    """Case-insensitive read-only header mapping compatible with Starlette Headers."""

    def __init__(self, pairs: list[tuple[str, str]]):
        self._items = pairs
        self._lower = {k.lower(): v for k, v in pairs}

    def get(self, key: str, default: Any = None) -> Any:
        return self._lower.get(key.lower(), default)

    def __getitem__(self, key: str) -> str:
        return self._lower[key.lower()]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key.lower() in self._lower

    def items(self):
        return self._items

    def keys(self):
        return [k for k, _ in self._items]

    def values(self):
        return [v for _, v in self._items]

    def __iter__(self):
        return iter(self._lower)

    def __len__(self) -> int:
        return len(self._lower)


class _SubStreamRawRequest:
    """Thin proxy around Starlette/FastAPI Request giving each stream a distinct X-Request-Id."""

    def __init__(self, raw_request: Any, suffix: str):
        self._raw = raw_request
        hdrs = getattr(raw_request, "headers", None)
        if hdrs is not None and any(str(k).lower() == "x-request-id" for k in hdrs.keys()):
            pairs = [
                (k, f"{v}{suffix}" if str(k).lower() == "x-request-id" else v)
                for k, v in hdrs.items()
            ]
            self._headers: Any = _CIHeaders(pairs)
        else:
            self._headers = hdrs

    @property
    def headers(self) -> Any:
        return self._headers

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


def _make_stream_options_include_usage() -> Any:
    try:
        from vllm.entrypoints.generate.base.protocol import StreamOptions
        return StreamOptions(include_usage=True, continuous_usage_stats=True)
    except Exception:
        return SimpleNamespace(include_usage=True, continuous_usage_stats=True)


def _can_use_internal_streaming(
    request: Any,
    *,
    is_chat: bool,
    req_top_lp: int,
    cfg: ConsensusConfig,
) -> bool:
    """Use O(1)-memory internal SSE streaming when caller doesn't need raw per-token logprobs."""
    if not cfg.stream_internal or req_top_lp <= 0:
        return False
    if is_chat:
        if getattr(request, "logprobs", False):
            return False
        if getattr(request, "tools", None):
            return False
    else:
        if getattr(request, "logprobs", None) is not None:
            return False
    if (
        getattr(request, "return_token_ids", None)
        or getattr(request, "return_weight_versions", False)
        or getattr(request, "return_prompt_text", False)
        or getattr(request, "return_routed_experts", False)
    ):
        return False
    return True


def _clone_stream_request(
    orig_request: Any,
    stream_cfg: dict[str, Any],
    *,
    stream_idx: int,
    base_req_id: str,
    is_chat: bool,
    top_logprobs: int,
    spec_active: bool,
    stream_internal: bool = False,
) -> Any:
    updates: dict[str, Any] = {
        "stream": bool(stream_internal),
        "temperature": float(stream_cfg["temperature"]),
    }
    if hasattr(orig_request, "request_id"):
        updates["request_id"] = f"{base_req_id}-c{stream_idx}"
    if is_chat or hasattr(orig_request, "stream_options"):
        updates["stream_options"] = (
            _make_stream_options_include_usage() if stream_internal else None
        )
    if stream_cfg["temperature"] > 0.0:
        updates["top_p"] = float(stream_cfg["top_p"])
        if hasattr(orig_request, "top_k"):
            orig_tk = getattr(orig_request, "top_k", None)
            if int(stream_cfg["top_k"]) > 0:
                updates["top_k"] = int(stream_cfg["top_k"])
            elif orig_tk is not None and int(orig_tk) > 0:
                updates["top_k"] = int(orig_tk)
            else:
                updates["top_k"] = 0
        if hasattr(orig_request, "presence_penalty"):
            # Preserve caller's higher presence_penalty if explicitly set
            base_pp = getattr(orig_request, "presence_penalty", None) or 0.0
            updates["presence_penalty"] = max(float(base_pp), float(stream_cfg["presence_penalty"]))
        if hasattr(orig_request, "min_p"):
            if spec_active:
                updates["min_p"] = 0.0
            else:
                cfg_mp = float(stream_cfg.get("min_p", 0.0))
                orig_mp = getattr(orig_request, "min_p", None)
                updates["min_p"] = cfg_mp if cfg_mp > 0.0 else (float(orig_mp) if orig_mp is not None else 0.0)
    else:
        # Greedy anchor: neutral sampling modifiers
        updates["top_p"] = 1.0
        if hasattr(orig_request, "top_k"):
            updates["top_k"] = 0
        if hasattr(orig_request, "min_p"):
            updates["min_p"] = 0.0

    if stream_cfg.get("seed") is not None and hasattr(orig_request, "seed"):
        updates["seed"] = int(stream_cfg["seed"])

    if top_logprobs > 0:
        if is_chat:
            updates["logprobs"] = True
            updates["top_logprobs"] = max(int(getattr(orig_request, "top_logprobs", 0) or 0), top_logprobs)
        else:
            orig_lp = getattr(orig_request, "logprobs", None) or 0
            updates["logprobs"] = max(int(orig_lp), top_logprobs)

    if hasattr(orig_request, "model_copy"):
        return orig_request.model_copy(update=updates)
    # Fallback for test doubles / SimpleNamespace
    import copy
    cloned = copy.copy(orig_request)
    for k, v in updates.items():
        setattr(cloned, k, v)
    return cloned


def _reconstruct_stream_response(
    *,
    is_chat: bool,
    resp_id: str,
    created: int,
    model_name: str,
    raw_content: str,
    raw_reasoning: str | None,
    finish_reason: str | None,
    stop_reason: Any,
    usage_dict: dict[str, Any] | None,
    fallback_comp_tokens: int,
    system_fingerprint: str | None = None,
    service_tier: str | None = None,
) -> Any:
    """Reconstruct a native vLLM ChatCompletionResponse / CompletionResponse without logprobs."""
    if is_chat:
        try:
            from vllm.entrypoints.openai.chat_completion.protocol import (
                ChatCompletionResponse,
                ChatCompletionResponseChoice,
                ChatMessage,
            )
            from vllm.entrypoints.serve.engine.protocol import UsageInfo

            if isinstance(usage_dict, dict):
                try:
                    usage_obj = UsageInfo.model_validate(usage_dict)
                except Exception:
                    usage_obj = UsageInfo(
                        prompt_tokens=int(usage_dict.get("prompt_tokens") or 0),
                        completion_tokens=int(usage_dict.get("completion_tokens") or fallback_comp_tokens),
                        total_tokens=int(usage_dict.get("total_tokens") or fallback_comp_tokens),
                    )
            else:
                usage_obj = UsageInfo(
                    prompt_tokens=0,
                    completion_tokens=fallback_comp_tokens,
                    total_tokens=fallback_comp_tokens,
                )
            msg = ChatMessage(
                role="assistant",
                content=raw_content,
                reasoning=raw_reasoning,
            )
            ch = ChatCompletionResponseChoice(
                index=0,
                message=msg,
                logprobs=None,
                finish_reason=finish_reason,
                stop_reason=stop_reason,
            )
            return ChatCompletionResponse(
                id=resp_id,
                created=created,
                model=model_name,
                choices=[ch],
                usage=usage_obj,
                system_fingerprint=system_fingerprint,
                service_tier=service_tier,
            )
        except Exception:
            usage_ns = (
                SimpleNamespace(**usage_dict)
                if isinstance(usage_dict, dict)
                else SimpleNamespace(
                    prompt_tokens=0,
                    completion_tokens=fallback_comp_tokens,
                    total_tokens=fallback_comp_tokens,
                )
            )
            msg_ns = SimpleNamespace(
                role="assistant",
                content=raw_content,
                reasoning=raw_reasoning,
                tool_calls=[],
            )
            ch_ns = SimpleNamespace(
                index=0,
                message=msg_ns,
                logprobs=None,
                finish_reason=finish_reason,
                stop_reason=stop_reason,
            )
            return SimpleNamespace(
                id=resp_id,
                object="chat.completion",
                created=created,
                model=model_name,
                choices=[ch_ns],
                usage=usage_ns,
                system_fingerprint=system_fingerprint,
                service_tier=service_tier,
            )

    try:
        from vllm.entrypoints.openai.completion.protocol import (
            CompletionResponse,
            CompletionResponseChoice,
        )
        from vllm.entrypoints.serve.engine.protocol import UsageInfo

        if isinstance(usage_dict, dict):
            try:
                usage_obj = UsageInfo.model_validate(usage_dict)
            except Exception:
                usage_obj = UsageInfo(
                    prompt_tokens=int(usage_dict.get("prompt_tokens") or 0),
                    completion_tokens=int(usage_dict.get("completion_tokens") or fallback_comp_tokens),
                    total_tokens=int(usage_dict.get("total_tokens") or fallback_comp_tokens),
                )
        else:
            usage_obj = UsageInfo(
                prompt_tokens=0,
                completion_tokens=fallback_comp_tokens,
                total_tokens=fallback_comp_tokens,
            )
        ch = CompletionResponseChoice(
            index=0,
            text=raw_content,
            logprobs=None,
            finish_reason=finish_reason,
            stop_reason=stop_reason,
        )
        return CompletionResponse(
            id=resp_id,
            created=created,
            model=model_name,
            choices=[ch],
            usage=usage_obj,
        )
    except Exception:
        usage_ns = (
            SimpleNamespace(**usage_dict)
            if isinstance(usage_dict, dict)
            else SimpleNamespace(
                prompt_tokens=0,
                completion_tokens=fallback_comp_tokens,
                total_tokens=fallback_comp_tokens,
            )
        )
        ch_ns = SimpleNamespace(
            index=0,
            text=raw_content,
            logprobs=None,
            finish_reason=finish_reason,
            stop_reason=stop_reason,
        )
        return SimpleNamespace(
            id=resp_id,
            object="text_completion",
            created=created,
            model=model_name,
            choices=[ch_ns],
            usage=usage_ns,
        )


async def _consume_sse_stream_to_candidate(
    stream_gen: Any,
    *,
    index: int,
    role: str,
    default_id: str,
    default_model: str,
    t_start: float,
    is_chat: bool,
    live_loop_abort: bool,
) -> tuple[ConsensusCandidate | None, Any]:
    """Drain an internal vLLM SSE async generator with O(1) logprobs RAM and live loop abort."""
    acc = _StreamingConfidenceAccumulator()
    loop_det = _LiveLoopDetector() if live_loop_abort else None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    resp_id = default_id
    created = int(time.time())
    model_name = default_model
    system_fingerprint: str | None = None
    service_tier: str | None = None
    finish_reason: str | None = None
    stop_reason: Any = None
    usage_dict: dict[str, Any] | None = None
    saw_data = False
    live_aborted = False
    error_obj: Any = None

    try:
        async for raw_chunk in stream_gen:
            if isinstance(raw_chunk, (bytes, bytearray)):
                chunk_str = raw_chunk.decode("utf-8", errors="replace")
            else:
                chunk_str = str(raw_chunk)
            for line in chunk_str.splitlines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    obj = json.loads(payload)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                if ("error" in obj or obj.get("object") == "error") and not obj.get("choices"):
                    error_obj = obj
                    break
                saw_data = True
                if obj.get("id"):
                    resp_id = str(obj["id"])
                if obj.get("created") is not None:
                    try:
                        created = int(obj["created"])
                    except (TypeError, ValueError):
                        pass
                if obj.get("model"):
                    model_name = str(obj["model"])
                if obj.get("system_fingerprint") is not None:
                    system_fingerprint = obj["system_fingerprint"]
                if obj.get("service_tier") is not None:
                    service_tier = obj["service_tier"]
                if isinstance(obj.get("usage"), dict):
                    usage_dict = obj["usage"]

                for ch in obj.get("choices") or ():
                    if not isinstance(ch, dict):
                        continue
                    lp = ch.get("logprobs")
                    if lp:
                        acc.feed_choice_logprobs(lp)
                    if is_chat:
                        delta = ch.get("delta") or {}
                        c_piece = delta.get("content")
                        if c_piece:
                            content_parts.append(c_piece)
                            if loop_det is not None and loop_det.feed(c_piece):
                                live_aborted = True
                        r_piece = delta.get("reasoning")
                        if r_piece is None:
                            r_piece = delta.get("reasoning_content")
                        if r_piece:
                            reasoning_parts.append(r_piece)
                            if loop_det is not None and loop_det.feed(r_piece):
                                live_aborted = True
                    else:
                        t_piece = ch.get("text")
                        if t_piece:
                            content_parts.append(t_piece)
                            if loop_det is not None and loop_det.feed(t_piece):
                                live_aborted = True
                    if ch.get("finish_reason") is not None:
                        finish_reason = ch["finish_reason"]
                    if ch.get("stop_reason") is not None:
                        stop_reason = ch["stop_reason"]
                if live_aborted or error_obj is not None:
                    break
            if live_aborted or error_obj is not None:
                break
    finally:
        aclose = getattr(stream_gen, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception:
                pass

    if error_obj is not None and not content_parts and not reasoning_parts:
        return None, error_obj
    if not saw_data:
        return None, RuntimeError("Empty consensus internal stream")

    if live_aborted:
        finish_reason = "length"
        logger.info("Consensus live loop guard aborted runaway stream #%d(%s) at %d tokens", index, role, acc.n_tok)

    raw_content = "".join(content_parts)
    raw_reasoning = "".join(reasoning_parts) or None
    reasoning, content = _split_reasoning_and_content(raw_content, raw_reasoning)
    resp = _reconstruct_stream_response(
        is_chat=is_chat,
        resp_id=resp_id,
        created=created,
        model_name=model_name,
        raw_content=raw_content,
        raw_reasoning=raw_reasoning,
        finish_reason=finish_reason,
        stop_reason=stop_reason,
        usage_dict=usage_dict,
        fallback_comp_tokens=acc.n_tok,
        system_fingerprint=system_fingerprint,
        service_tier=service_tier,
    )
    conf = acc.finalize()
    full_text = f"{reasoning}\n{content}".strip() if reasoning else content
    looping = live_aborted or is_repetition_loop(full_text)
    has_code, ast_ok = check_python_code(content)
    answer, kind = extract_structured_answer(content, reasoning, None)
    cand = ConsensusCandidate(
        index=index,
        role=role,
        response=resp,
        content=content,
        reasoning=reasoning,
        finish_reason=finish_reason,
        conf=conf,
        answer=answer,
        answer_kind=kind,
        looping=looping,
        has_code=has_code,
        ast_ok=ast_ok,
        elapsed_s=time.monotonic() - t_start,
    )
    return cand, None


async def _execute_sub_stream(
    serving_self: Any,
    original_fn: Any,
    sub_req: Any,
    sub_raw: Any,
    *,
    index: int,
    role: str,
    default_id: str,
    default_model: str,
    t_start: float,
    is_chat: bool,
    live_loop_abort: bool,
) -> tuple[ConsensusCandidate | None, Any]:
    res = await original_fn(serving_self, sub_req, sub_raw)
    if hasattr(res, "__aiter__"):
        return await _consume_sse_stream_to_candidate(
            res,
            index=index,
            role=role,
            default_id=default_id,
            default_model=default_model,
            t_start=t_start,
            is_chat=is_chat,
            live_loop_abort=live_loop_abort,
        )
    cand = _build_candidate_from_response(
        index, role, res, time.monotonic() - t_start, is_chat=is_chat,
    )
    if cand is None:
        return None, res
    return cand, None


async def _run_consensus_batch(
    serving_self: Any,
    original_fn: Any,
    request: Any,
    raw_request: Any,
    cfg: ConsensusConfig,
    *,
    is_chat: bool,
) -> tuple[Any, dict[str, Any]]:
    """Launch K diverse streams concurrently, apply online early-stop, and return (winner_resp, stats)."""
    t_start = time.monotonic()
    # Clamp top_logprobs against server model_config.max_logprobs if present
    max_lp = 20
    mc = getattr(serving_self, "model_config", None)
    if mc is not None and getattr(mc, "max_logprobs", None) is not None:
        max_lp = int(mc.max_logprobs)
    req_top_lp = min(cfg.top_logprobs, max_lp) if max_lp > 0 else 0

    # Also auto-detect speculative decoding from engine_client if env var wasn't set
    spec_active = cfg.spec_active
    if not spec_active:
        ec = getattr(serving_self, "engine_client", None)
        vc = getattr(ec, "vllm_config", None)
        if vc is not None and getattr(vc, "speculative_config", None) is not None:
            spec_active = True

    use_stream_internal = _can_use_internal_streaming(
        request, is_chat=is_chat, req_top_lp=req_top_lp, cfg=cfg,
    )

    base_seed = getattr(request, "seed", None)
    default_sp = getattr(serving_self, "default_sampling_params", None)
    def_t = default_sp.get("temperature") if isinstance(default_sp, dict) else getattr(default_sp, "temperature", None)
    def_p = default_sp.get("top_p") if isinstance(default_sp, dict) else getattr(default_sp, "top_p", None)
    req_t = getattr(request, "temperature", None)
    req_p = getattr(request, "top_p", None)
    if req_t is not None and float(req_t) > 0.0:
        base_temp = float(req_t)
    elif def_t is not None and float(def_t) > 0.0:
        base_temp = float(def_t)
    else:
        base_temp = 1.0
    if req_p is not None and 0.0 < float(req_p) <= 1.0:
        base_top_p = float(req_p)
    elif def_p is not None and 0.0 < float(def_p) <= 1.0:
        base_top_p = float(def_p)
    else:
        base_top_p = 1.0

    portfolio = build_portfolio(
        cfg.streams,
        mode=cfg.portfolio,
        base_temp=base_temp,
        base_top_p=base_top_p,
        anchor_temp=cfg.anchor_temp,
        spec_active=spec_active,
        base_seed=base_seed,
    )

    base_req_id = getattr(request, "request_id", None) or uuid.uuid4().hex[:16]
    default_model = str(getattr(request, "model", None) or "kaillm")
    id_prefix = "chatcmpl" if is_chat else "cmpl"
    tasks: dict[asyncio.Task, tuple[int, dict[str, Any]]] = {}
    for i, scfg in enumerate(portfolio):
        sub_req = _clone_stream_request(
            request,
            scfg,
            stream_idx=i,
            base_req_id=str(base_req_id),
            is_chat=is_chat,
            top_logprobs=req_top_lp,
            spec_active=spec_active,
            stream_internal=use_stream_internal,
        )
        sub_raw = _SubStreamRawRequest(raw_request, f"-c{i}") if raw_request is not None else None
        task = asyncio.create_task(
            _execute_sub_stream(
                serving_self,
                original_fn,
                sub_req,
                sub_raw,
                index=i,
                role=scfg["role"],
                default_id=f"{id_prefix}-{base_req_id}-c{i}",
                default_model=default_model,
                t_start=t_start,
                is_chat=is_chat,
                live_loop_abort=cfg.live_loop_abort,
            )
        )
        tasks[task] = (i, scfg)

    pending: set[asyncio.Task] = set(tasks.keys())
    candidates: list[ConsensusCandidate] = []
    errors: list[Any] = []
    quorum = (cfg.streams // 2) + 1
    straggler_min = max(2, math.ceil(cfg.streams / 2))
    early_stop_reason = "full_batch"
    straggler_deadline: float | None = None

    try:
        while pending:
            timeout: float | None = None
            if straggler_deadline is not None:
                timeout = max(0.0, straggler_deadline - time.monotonic())
            done, pending = await asyncio.wait(
                pending, timeout=timeout, return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                # Straggler deadline expired — cancel runaway remaining streams
                early_stop_reason = "straggler_cutoff"
                break

            for t in done:
                try:
                    cand, err = t.result()
                except asyncio.CancelledError:
                    continue
                except Exception as exc:
                    errors.append(exc)
                    continue
                if cand is None:
                    errors.append(err)
                else:
                    candidates.append(cand)

            if not pending or not cfg.early_stop:
                continue

            clean = [c for c in candidates if _is_clean_candidate(c)]
            if not clean:
                continue
            any_long_tool = any(
                (a is not None and a["payload_chars"] >= 1500)
                for a in (_extract_tool_artifact(c) for c in clean)
            )
            ans_counts = Counter(c.answer for c in clean if c.answer is not None)
            # 1. Unanimous-or-supermajority quorum early-stop on structured answers
            #    (skip for long generative file-write tool calls whose hashes rarely match).
            if len(clean) >= quorum and ans_counts and not any_long_tool:
                top_ans, top_count = ans_counts.most_common(1)[0]
                dissent = sum(cnt for a, cnt in ans_counts.items() if a != top_ans)
                super_quorum = min(cfg.streams, quorum + 1)
                if (top_count >= quorum and dissent == 0) or top_count >= super_quorum:
                    early_stop_reason = "quorum_consensus"
                    break

            # 2. Straggler cutoff timer:
            #    - At N=2, never prematurely straggler-kill stream #2 while it is thinking
            #      (_LiveLoopDetector already aborts true runaway repetition loops).
            #    - On structured answers (MCQ/math/short tool): only arm once clean streams
            #      hold a strict majority quorum or an uncatchable lead.
            #    - On open-ended / coding / long-artifact prompts: wait for >= 75% (min 3)
            #      clean streams before arming a generous timer.
            if cfg.streams > 2 and straggler_deadline is None:
                should_arm = False
                if ans_counts and not any_long_tool:
                    top_two = ans_counts.most_common(2)
                    top_count = top_two[0][1]
                    second_count = top_two[1][1] if len(top_two) > 1 else 0
                    if top_count >= quorum or top_count > second_count + len(pending):
                        should_arm = True
                elif any_long_tool or not ans_counts:
                    need_clean = max(3, math.ceil(0.75 * cfg.streams))
                    if len(clean) >= need_clean:
                        should_arm = True
                if should_arm:
                    med_s = statistics.median(c.elapsed_s for c in clean)
                    if any_long_tool or not ans_counts:
                        extra_s = min(600.0, max(300.0, 1.0 * med_s + 120.0))
                        straggler_deadline = time.monotonic() + extra_s
                    else:
                        floor_s = 180.0 if len(clean) < straggler_min else 90.0
                        pad_s = 60.0 if len(clean) < straggler_min else 45.0
                        straggler_deadline = t_start + max(cfg.straggler_mult * med_s + pad_s, floor_s)
    finally:
        if pending:
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    if not candidates:
        if errors:
            first = errors[0]
            if isinstance(first, BaseException):
                raise first
            return first, {"error": True}
        raise RuntimeError("Consensus batch produced no candidate outputs")

    # Sort deterministically by original stream index before selection
    candidates.sort(key=lambda c: c.index)
    selector_meta: dict[str, Any] = {}
    if cfg.strategy == "auto" and _is_long_generative_tool_batch(candidates):
        enable_judge = os.environ.get("KAILLM_CONSENSUS_ARTIFACT_JUDGE", "1").strip().lower() not in (
            "0", "false", "no", "off",
        )
        win_pos, selector_meta = await _select_long_artifact_winner(
            serving_self,
            original_fn,
            request,
            raw_request,
            candidates,
            is_chat=is_chat,
            enable_judge=enable_judge,
        )
    else:
        win_pos = select_winner(candidates, strategy=cfg.strategy)
    winner = candidates[win_pos]
    resp = _restore_requested_logprobs(winner.response, request, is_chat=is_chat)
    suffix = f"-c{winner.index}"
    resp_id = getattr(resp, "id", None)
    if isinstance(resp_id, str) and resp_id.endswith(suffix):
        try:
            resp.id = resp_id[: -len(suffix)]
        except Exception:
            pass
    stats = {
        "streams_launched": cfg.streams,
        "streams_completed": len(candidates),
        "winner_index": winner.index,
        "winner_role": winner.role,
        "winner_answer": winner.answer,
        "early_stop": early_stop_reason,
        "wall_s": round(time.monotonic() - t_start, 3),
    }
    logger.info(
        "Consensus [%s/%s] k=%d T=%.2f..%.2f done=%d win=#%d(%s) ans=%r early=%s wall=%.2fs",
        cfg.strategy, cfg.portfolio, cfg.streams,
        min(s["temperature"] for s in portfolio), max(s["temperature"] for s in portfolio),
        len(candidates), winner.index, winner.role, winner.answer, early_stop_reason, stats["wall_s"],
    )
    return resp, stats


# ---------------------------------------------------------------------------
# SSE Streaming Adapter for `stream=True` Requests
# ---------------------------------------------------------------------------

async def _stream_chat_from_consensus(
    serving_self: Any,
    original_fn: Any,
    request: Any,
    raw_request: Any,
    cfg: ConsensusConfig,
):
    from vllm.entrypoints.generate.base.protocol import (
        DeltaFunctionCall,
        DeltaMessage,
        DeltaToolCall,
    )
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionResponseStreamChoice,
        ChatCompletionStreamResponse,
    )

    batch_task = asyncio.create_task(
        _run_consensus_batch(serving_self, original_fn, request, raw_request, cfg, is_chat=True)
    )
    try:
        while not batch_task.done():
            done, _ = await asyncio.wait({batch_task}, timeout=5.0)
            if not done:
                yield ": kaillm-consensus-running\n\n"
        resp, _stats = batch_task.result()
    finally:
        if not batch_task.done():
            batch_task.cancel()
            await asyncio.gather(batch_task, return_exceptions=True)

    # If the engine returned an ErrorResponse, forward it as SSE error payload
    if not hasattr(resp, "choices") or not resp.choices:
        payload = resp.model_dump_json() if hasattr(resp, "model_dump_json") else json.dumps({"error": str(resp)})
        yield f"data: {payload}\n\n"
        yield "data: [DONE]\n\n"
        return

    ch = resp.choices[0]
    msg = ch.message
    base = dict(id=resp.id, created=resp.created, model=resp.model)

    def _emit(delta: Any, finish_reason: str | None = None, stop_reason: Any = None, logprobs: Any = None) -> str:
        chunk = ChatCompletionStreamResponse(
            **base,
            object="chat.completion.chunk",
            choices=[
                ChatCompletionResponseStreamChoice(
                    index=0,
                    delta=delta,
                    logprobs=logprobs,
                    finish_reason=finish_reason,
                    stop_reason=stop_reason,
                )
            ],
        )
        return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

    yield _emit(DeltaMessage(role="assistant", content=""))
    reasoning = getattr(msg, "reasoning", None)
    if reasoning:
        yield _emit(DeltaMessage(reasoning=reasoning))
    content = getattr(msg, "content", None)
    if content:
        yield _emit(DeltaMessage(content=content), logprobs=getattr(ch, "logprobs", None))
    tool_calls = getattr(msg, "tool_calls", None) or []
    if tool_calls:
        delta_tcs = [
            DeltaToolCall(
                index=idx,
                id=tc.id,
                type=tc.type,
                function=DeltaFunctionCall(name=tc.function.name, arguments=tc.function.arguments),
            )
            for idx, tc in enumerate(tool_calls)
        ]
        yield _emit(DeltaMessage(tool_calls=delta_tcs))
    yield _emit(DeltaMessage(), finish_reason=ch.finish_reason, stop_reason=getattr(ch, "stop_reason", None))

    stream_opts = getattr(request, "stream_options", None)
    if stream_opts is not None and getattr(stream_opts, "include_usage", False):
        usage_chunk = ChatCompletionStreamResponse(
            **base, object="chat.completion.chunk", choices=[], usage=resp.usage,
        )
        yield f"data: {usage_chunk.model_dump_json(exclude_none=True)}\n\n"
    yield "data: [DONE]\n\n"


async def _stream_completion_from_consensus(
    serving_self: Any,
    original_fn: Any,
    request: Any,
    raw_request: Any,
    cfg: ConsensusConfig,
):
    from vllm.entrypoints.openai.completion.protocol import (
        CompletionResponseStreamChoice,
        CompletionStreamResponse,
    )

    batch_task = asyncio.create_task(
        _run_consensus_batch(serving_self, original_fn, request, raw_request, cfg, is_chat=False)
    )
    try:
        while not batch_task.done():
            done, _ = await asyncio.wait({batch_task}, timeout=5.0)
            if not done:
                yield ": kaillm-consensus-running\n\n"
        resp, _stats = batch_task.result()
    finally:
        if not batch_task.done():
            batch_task.cancel()
            await asyncio.gather(batch_task, return_exceptions=True)

    if not hasattr(resp, "choices") or not resp.choices:
        payload = resp.model_dump_json() if hasattr(resp, "model_dump_json") else json.dumps({"error": str(resp)})
        yield f"data: {payload}\n\n"
        yield "data: [DONE]\n\n"
        return

    ch = resp.choices[0]
    chunk = CompletionStreamResponse(
        id=resp.id,
        created=resp.created,
        model=resp.model,
        choices=[
            CompletionResponseStreamChoice(
                index=0,
                text=ch.text,
                logprobs=getattr(ch, "logprobs", None),
                finish_reason=ch.finish_reason,
                stop_reason=getattr(ch, "stop_reason", None),
            )
        ],
    )
    yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
    stream_opts = getattr(request, "stream_options", None)
    if stream_opts is not None and getattr(stream_opts, "include_usage", False):
        usage_chunk = CompletionStreamResponse(
            id=resp.id, created=resp.created, model=resp.model, choices=[], usage=resp.usage,
        )
        yield f"data: {usage_chunk.model_dump_json(exclude_none=True)}\n\n"
    yield "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# Plugin Entrypoint Hook (Zero-Overhead No-Op Unless `--consensus` Active)
# ---------------------------------------------------------------------------

def wrap_chat_serving_cls(cls: type) -> None:
    if getattr(cls.create_chat_completion, "_kaillm_consensus_wrapped", False):
        return
    original = cls.create_chat_completion

    @wraps(original)
    async def create_chat_completion(self, request, raw_request=None):
        cfg = ConsensusConfig.from_env()
        if _should_bypass(request, raw_request, cfg, is_chat=True):
            return await original(self, request, raw_request)
        eff = _request_override_config(request, raw_request, cfg)
        if getattr(request, "stream", False):
            return _stream_chat_from_consensus(self, original, request, raw_request, eff)
        resp, _stats = await _run_consensus_batch(self, original, request, raw_request, eff, is_chat=True)
        return resp

    create_chat_completion._kaillm_consensus_wrapped = True
    cls.create_chat_completion = create_chat_completion


def wrap_completion_serving_cls(cls: type) -> None:
    if getattr(cls.create_completion, "_kaillm_consensus_wrapped", False):
        return
    original = cls.create_completion

    @wraps(original)
    async def create_completion(self, request, raw_request=None):
        cfg = ConsensusConfig.from_env()
        # Only run consensus on single-prompt completion requests (not prompt arrays)
        prompt = getattr(request, "prompt", None)
        is_multi_prompt = isinstance(prompt, list) and bool(prompt) and (
            all(isinstance(x, str) for x in prompt) or all(isinstance(x, list) for x in prompt)
        )
        if is_multi_prompt or _should_bypass(request, raw_request, cfg, is_chat=False):
            return await original(self, request, raw_request)
        eff = _request_override_config(request, raw_request, cfg)
        if getattr(request, "stream", False):
            return _stream_completion_from_consensus(self, original, request, raw_request, eff)
        resp, _stats = await _run_consensus_batch(self, original, request, raw_request, eff, is_chat=False)
        return resp

    create_completion._kaillm_consensus_wrapped = True
    cls.create_completion = create_completion


def install_consensus_hook() -> None:
    """Install consensus wrappers on vLLM's OpenAI serving classes when `--consensus` is active."""
    cfg = ConsensusConfig.from_env()
    if cfg.streams < 2:
        return
    try:
        from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
        wrap_chat_serving_cls(OpenAIServingChat)
    except Exception as exc:
        logger.warning("Could not install chat consensus hook: %s", exc)
    try:
        from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
        wrap_completion_serving_cls(OpenAIServingCompletion)
    except Exception as exc:
        logger.warning("Could not install completion consensus hook: %s", exc)
    logger.info(
        "kaiLLM --consensus mode active: streams=%d strategy=%s portfolio=%s early_stop=%s top_logprobs=%d spec=%s",
        cfg.streams, cfg.strategy, cfg.portfolio, cfg.early_stop, cfg.top_logprobs, cfg.spec_active,
    )
