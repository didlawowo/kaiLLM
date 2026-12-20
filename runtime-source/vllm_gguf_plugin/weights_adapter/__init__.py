# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib import import_module

from .base import BaseGGUFWeightsAdapter


def get_weights_adapter(config) -> BaseGGUFWeightsAdapter:
    """Return the adapter for *config*, falling back to the default."""
    from .default import GGUFWeightsAdapter
    from .deepseek41 import Deepseek41GGUFAdapter
    from .gemma3 import Gemma3GGUFAdapter
    from .hy4 import Hy4GGUFAdapter
    from .inkling import InklingGGUFAdapter
    from .lfm3 import Lfm3GGUFAdapter
    from .nanbeige import NanbeigeGGUFAdapter
    from .qwen35 import Qwen35GGUFAdapter
    from .qwen4 import Qwen4GGUFAdapter

    for cls in (Deepseek41GGUFAdapter, Qwen4GGUFAdapter, Qwen35GGUFAdapter, Lfm3GGUFAdapter, NanbeigeGGUFAdapter, Hy4GGUFAdapter, InklingGGUFAdapter, Gemma3GGUFAdapter):
        if cls.matches(config):
            return cls(config)
    return GGUFWeightsAdapter(config)


def __getattr__(name):
    modules = {
        "GGUFWeightsAdapter": ".default",
        "Deepseek41GGUFAdapter": ".deepseek41",
        "Gemma3GGUFAdapter": ".gemma3",
        "NanbeigeGGUFAdapter": ".nanbeige",
        "Qwen35GGUFAdapter": ".qwen35",
        "Qwen4GGUFAdapter": ".qwen4",
        "DiffusionGGUFAdapter": ".diffusion",
        "Flux2KleinDiffusionGGUFAdapter": ".diffusion",
        "QwenImageDiffusionGGUFAdapter": ".diffusion",
        "ZImageDiffusionGGUFAdapter": ".diffusion",
        "get_diffusion_gguf_adapter": ".diffusion",
    }
    if name not in modules:
        raise AttributeError(name)
    return getattr(import_module(modules[name], __name__), name)


__all__ = [
    "BaseGGUFWeightsAdapter",
    "Deepseek41GGUFAdapter",
    "DiffusionGGUFAdapter",
    "Flux2KleinDiffusionGGUFAdapter",
    "GGUFWeightsAdapter",
    "Gemma3GGUFAdapter",
    "NanbeigeGGUFAdapter",
    "QwenImageDiffusionGGUFAdapter",
    "Qwen35GGUFAdapter",
    "Qwen4GGUFAdapter",
    "ZImageDiffusionGGUFAdapter",
    "get_diffusion_gguf_adapter",
    "get_weights_adapter",
]
