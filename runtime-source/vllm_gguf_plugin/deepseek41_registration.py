# SPDX-License-Identifier: Apache-2.0
"""Register the DeepSeek-V4.1 (`deepseek41`) config and model with kaiLLM's vLLM."""

from __future__ import annotations

MODEL_MODULE = "vllm.model_executor.models.deepseek_v41"


def register_deepseek41(register_model: bool = True) -> bool:
    from transformers import AutoConfig

    try:
        from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
    except ModuleNotFoundError as error:
        if error.name not in (
            "vllm",
            "vllm.transformers_utils",
            "vllm.transformers_utils.configs",
            "vllm.transformers_utils.configs.deepseek_v41",
        ):
            raise
        return False
    AutoConfig.register("deepseek_v41", DeepseekV41Config, exist_ok=True)
    AutoConfig.register("deepseek_v41_text", DeepseekV41Config, exist_ok=True)
    if register_model:
        import importlib.util

        try:
            from vllm.model_executor.models import ModelRegistry
        except ModuleNotFoundError:
            return True

        if (
            importlib.util.find_spec(MODEL_MODULE) is not None
            and "DeepseekV41ForCausalLM" not in ModelRegistry.get_supported_archs()
        ):
            ModelRegistry.register_model("DeepseekV41ForCausalLM", f"{MODEL_MODULE}:DeepseekV41ForCausalLM")
    return True
