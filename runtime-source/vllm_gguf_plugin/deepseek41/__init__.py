# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 (`deepseek41`) runtime components for kaiLLM GGUF / ITQ-MoE serving."""

from .chat import (
    DEFAULT_MAX_TOKENS,
    MIN_MAX_MODEL_LEN,
    normalize_deepseek41_reasoning_effort,
    render_deepseek41_chat_prompt,
    validate_deepseek41_generation_limits,
)
from .dspark import (
    DSPARK_REQUIRED_ROOT_TENSORS,
    parse_deepseek41_dspark_gguf,
    validate_deepseek41_dspark_config,
)
from .embedding import (
    CPUPinnedBF16Embedding,
    TOKEN_EMBD_NAME,
    install_deepseek41_cpu_embedding,
    is_cpu_pinned_token_embd,
)
from .engram import (
    ENGRAM_TABLE_NAME,
    Deepseek41EngramHashLayout,
    Deepseek41HostEngramTable,
    compute_engram_gate_output,
)
from .moe import (
    Deepseek41MoERouter,
    Deepseek41RoutedExperts,
    clamped_swiglu,
    load_deepseek41_itq_and_comp,
    load_deepseek41_itq_stages_from_gguf,
)

__all__ = [
    "CPUPinnedBF16Embedding",
    "DEFAULT_MAX_TOKENS",
    "DSPARK_REQUIRED_ROOT_TENSORS",
    "Deepseek41EngramHashLayout",
    "Deepseek41HostEngramTable",
    "Deepseek41MoERouter",
    "Deepseek41RoutedExperts",
    "ENGRAM_TABLE_NAME",
    "MIN_MAX_MODEL_LEN",
    "TOKEN_EMBD_NAME",
    "clamped_swiglu",
    "compute_engram_gate_output",
    "install_deepseek41_cpu_embedding",
    "is_cpu_pinned_token_embd",
    "load_deepseek41_itq_and_comp",
    "load_deepseek41_itq_stages_from_gguf",
    "normalize_deepseek41_reasoning_effort",
    "parse_deepseek41_dspark_gguf",
    "render_deepseek41_chat_prompt",
    "validate_deepseek41_dspark_config",
    "validate_deepseek41_generation_limits",
]
