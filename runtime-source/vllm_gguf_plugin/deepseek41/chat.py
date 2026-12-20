# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 chat template rendering & OpenAI request parameter validation.

Guards two critical DS4.1-Flash-1214 serving invariants:
  1. Numeric `reasoning_effort` (`50`, `75`, or any integer in `[1, 100]`) MUST be
     preserved as an exact Python `int` without rewriting to strings (`"medium"`,
     `"high"`, `"xhigh"` all map to `75` in DeepSeek-V4.1's `chat_template.jinja`!).
  2. Long-context / 262K-output budget (`max_tokens=262144` with
     `max_model_len >= 327680`) must pass through without silent clipping.
"""

from __future__ import annotations

import json
from typing import Any

from jinja2 import StrictUndefined
from jinja2.sandbox import ImmutableSandboxedEnvironment

DEFAULT_MAX_TOKENS = 262144
MIN_MAX_MODEL_LEN = 327680
VALID_STRING_EFFORTS = frozenset(("none", "minimal", "low", "medium", "high", "xhigh", "max"))


def normalize_deepseek41_reasoning_effort(value: Any) -> int | str | None:
    """Validate `reasoning_effort` while preserving numeric ints `[1, 100]` verbatim.

    Explicitly rejects `bool` (Python subclass of `int`) and never rewrites integers
    like `50` or `75` into string labels.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("reasoning_effort must be an int in [1, 100] or a valid effort string, not bool")
    if isinstance(value, int):
        if not (1 <= value <= 100):
            raise ValueError(f"Numeric reasoning_effort must be in [1, 100], got {value}")
        return value
    if isinstance(value, str):
        if value not in VALID_STRING_EFFORTS:
            raise ValueError(
                f"Invalid reasoning_effort {value!r}; expected int in [1, 100] or one of {sorted(VALID_STRING_EFFORTS)}"
            )
        return value
    raise ValueError(f"Unsupported reasoning_effort type: {type(value).__name__}")


def validate_deepseek41_generation_limits(
    *,
    max_tokens: int | None,
    max_model_len: int,
    prompt_tokens: int = 0,
    min_max_model_len: int = MIN_MAX_MODEL_LEN,
) -> dict[str, int]:
    """Verify `max_tokens` and `max_model_len` fit without silent clipping."""
    if max_model_len < min_max_model_len:
        raise ValueError(
            f"DeepSeek-V4.1 serving requires max_model_len >= {min_max_model_len}, got {max_model_len}"
        )
    effective_max_tokens = DEFAULT_MAX_TOKENS if max_tokens is None else int(max_tokens)
    if effective_max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {effective_max_tokens}")
    if prompt_tokens < 0:
        raise ValueError(f"prompt_tokens must be >= 0, got {prompt_tokens}")
    if prompt_tokens + effective_max_tokens > max_model_len:
        raise ValueError(
            f"prompt_tokens ({prompt_tokens}) + max_tokens ({effective_max_tokens}) "
            f"exceeds max_model_len ({max_model_len}); refusing silent clipping"
        )
    return {
        "max_tokens": effective_max_tokens,
        "max_model_len": int(max_model_len),
        "headroom_tokens": int(max_model_len) - effective_max_tokens,
    }


def _raise_exception(message: str) -> None:
    raise ValueError(message)


def render_deepseek41_chat_prompt(
    template_source: str,
    messages: list[dict[str, Any]],
    *,
    reasoning_effort: int | str | None = 50,
    add_generation_prompt: bool = True,
    thinking_mode: str | None = None,
    enable_thinking: bool | None = None,
    drop_thinking: bool = True,
    tools: list[dict[str, Any]] | None = None,
) -> str:
    """Render DeepSeek-V4.1's `chat_template.jinja` preserving numeric `reasoning_effort`."""
    effort = normalize_deepseek41_reasoning_effort(reasoning_effort)
    env = ImmutableSandboxedEnvironment(trim_blocks=False, lstrip_blocks=False, undefined=StrictUndefined)
    env.globals["raise_exception"] = _raise_exception
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
    tmpl = env.from_string(template_source)
    ctx: dict[str, Any] = {
        "messages": messages,
        "add_generation_prompt": add_generation_prompt,
        "drop_thinking": drop_thinking,
        "tools": tools,
    }
    if effort is not None:
        ctx["reasoning_effort"] = effort
    if thinking_mode is not None:
        ctx["thinking_mode"] = thinking_mode
    if enable_thinking is not None:
        ctx["enable_thinking"] = enable_thinking
    return tmpl.render(**ctx)
