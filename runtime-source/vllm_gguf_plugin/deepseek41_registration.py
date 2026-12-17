# SPDX-License-Identifier: Apache-2.0
"""Register the DeepSeek-V4.1 (`deepseek41`) config, text/VL models, and runtime hooks with vLLM."""

from __future__ import annotations

MODEL_MODULE = "vllm.model_executor.models.deepseek_v41"
VLLM_DS41_PACKAGE = "vllm.models.deepseek_v41"


def _resolve_llm_model_spec() -> str | None:
    import importlib.util

    use_rocm = False
    try:
        from vllm.platforms import current_platform

        use_rocm = bool(current_platform.is_rocm())
    except Exception:
        use_rocm = False

    candidates = (
        [f"{VLLM_DS41_PACKAGE}.amd.model", f"{VLLM_DS41_PACKAGE}.nvidia.model", MODEL_MODULE]
        if use_rocm
        else [f"{VLLM_DS41_PACKAGE}.nvidia.model", f"{VLLM_DS41_PACKAGE}.amd.model", MODEL_MODULE]
    )
    for mod in candidates:
        try:
            if importlib.util.find_spec(mod) is not None:
                return f"{mod}:DeepseekV41LLMForCausalLM"
        except (ImportError, ModuleNotFoundError, ValueError):
            continue
    return None


def register_deepseek41(register_model: bool = True) -> bool:
    from transformers import AutoConfig

    try:
        from vllm.transformers_utils.configs import deepseek_v41 as _ds41_cfg_mod
    except ModuleNotFoundError as error:
        if error.name not in (
            "vllm",
            "vllm.transformers_utils",
            "vllm.transformers_utils.configs",
            "vllm.transformers_utils.configs.deepseek_v41",
        ):
            raise
        return False
    DeepseekV41Config = _ds41_cfg_mod.DeepseekV41Config
    DeepseekV41TextConfig = getattr(_ds41_cfg_mod, "DeepseekV41TextConfig", None)
    if DeepseekV41TextConfig is None or getattr(DeepseekV41TextConfig, "model_type", None) != "deepseek_v41_text":
        # Stock vLLM 0.34.0 only defines DeepseekV41Config (model_type="deepseek_v41");
        # Transformers AutoConfig.register requires a distinct subclass matching "deepseek_v41_text".
        class _DeepseekV41TextConfig(DeepseekV41Config):
            model_type = "deepseek_v41_text"

        _DeepseekV41TextConfig.__name__ = "DeepseekV41TextConfig"
        _DeepseekV41TextConfig.__qualname__ = "DeepseekV41TextConfig"
        DeepseekV41TextConfig = _DeepseekV41TextConfig
        setattr(_ds41_cfg_mod, "DeepseekV41TextConfig", DeepseekV41TextConfig)

    AutoConfig.register("deepseek_v41", DeepseekV41Config, exist_ok=True)
    AutoConfig.register("deepseek_v41_text", DeepseekV41TextConfig, exist_ok=True)
    if register_model:
        import importlib.util

        try:
            from vllm.model_executor.models import ModelRegistry
        except ModuleNotFoundError:
            return True

        supported = ModelRegistry.get_supported_archs()
        if "DeepseekV41ForCausalLM" not in supported:
            if importlib.util.find_spec(VLLM_DS41_PACKAGE) is not None:
                ModelRegistry.register_model(
                    "DeepseekV41ForCausalLM", f"{VLLM_DS41_PACKAGE}:DeepseekV41ForCausalLM"
                )
            elif importlib.util.find_spec(MODEL_MODULE) is not None:
                ModelRegistry.register_model(
                    "DeepseekV41ForCausalLM", f"{MODEL_MODULE}:DeepseekV41ForCausalLM"
                )
        if "DeepseekV41LLMForCausalLM" not in supported:
            llm_spec = _resolve_llm_model_spec()
            if llm_spec is not None:
                ModelRegistry.register_model("DeepseekV41LLMForCausalLM", llm_spec)
        from .deepseek41.runtime_patches import install as install_deepseek41_runtime_patches

        install_deepseek41_runtime_patches()
    return True
