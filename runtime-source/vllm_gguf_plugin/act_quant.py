# SPDX-License-Identifier: Apache-2.0
"""Unified activation quantization policy & Humming overlay staging for kaiLLM.

Covers all three Qwen4 quantization families across Ampere (sm_80/sm_86),
Ada (sm_89), Hopper (sm_90), and Blackwell (sm_100/sm_120/sm_121):

  * Dondon / GGUF MoE (`itq=False`, `format="gguf"`):
      - `auto` / `i8_row`   -> `KAILLM_ACT_QUANT_MOE=i8_row`     (universal sm_80+)
      - `i8_hybrid`         -> `KAILLM_ACT_QUANT_MOE=i8_hybrid`  (universal sm_80+)
      - `fp8_row`           -> `KAILLM_ACT_QUANT_MOE=fp8_row`    (sm_89+; auto-degrades to `i8_row` on Ampere)
  * Chimachima / kaiPTQ ITQ (`itq=True`, `format="gguf"`):
      - `auto` / `i8_row`   -> `KAILLM_ITQ_PREFILL_MODE=int8_row` (universal sm_80+, fused CUDA FWHT+SwiGLU+i8)
      - `fp8_row`           -> `KAILLM_ITQ_PREFILL_MODE=fp8_row`  (sm_89+; auto-degrades to `int8_row` on Ampere)
  * Dokidoki / Humming safetensors (`format="humming"`):
      - `auto` / `i8_moe`   -> Humming MoE-only `int8` `dynamic_token` (`allow_fallback=False`)
      - `fp8_moe`           -> Humming MoE-only `float8e4m3` `dynamic_token` (sm_89+; degrades to `i8_moe` on Ampere)
      - `i8_all`            -> Humming all-layers `int8` `dynamic_token` (`allow_fallback=False`)
      - `fp8_all`           -> Humming all-layers `float8e4m3` `dynamic_token` (sm_89+; degrades to `i8_all` on Ampere)
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

ACTIVATION_QUANT_MODES = (
    "none",
    "off",
    "auto",
    "i8",
    "int8",
    "i8_row",
    "i8_hybrid",
    "fp8",
    "fp8_row",
    "i8_moe",
    "fp8_moe",
    "i8_all",
    "fp8_all",
)

SERVING_PLANS = (
    "exact",
    "balanced",
    "fast",
    "speed",
    "max-speed",
    "ultra",
)

_ACT_ALIASES = {
    "off": "none",
    "i8": "i8_row",
    "int8": "i8_row",
    "fp8": "fp8_row",
}

_PLAN_ALIASES = {
    "speed": "fast",
    "ultra": "max-speed",
}

SUPPORTED_COMPUTE_CAPABILITIES = (
    "7.5",
    "8.0",
    "8.6",
    "8.9",
    "9.0",
    "10.0",
    "12.0",
    "12.1",
)

_FP8_MODES = frozenset({"fp8_row", "fp8_moe", "fp8_all"})
_FP8_TO_I8_FALLBACK = {
    "fp8_row": "i8_row",
    "fp8_moe": "i8_moe",
    "fp8_all": "i8_all",
}
_BITS_RE = re.compile(r"(\d+)$")


def parse_capability(capability: str | None) -> tuple[int, int]:
    """Parse a CUDA compute capability string like '8.6' or '12.0'."""
    if not capability:
        return (0, 0)
    parts = str(capability).strip().split(".")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Invalid CUDA compute capability: {capability!r}")
    return (int(parts[0]), int(parts[1]))


def supports_fp8(capability: str | None) -> bool:
    """Return True if the target GPU has native FP8 E4M3 Tensor Cores (Ada sm_89+)."""
    return parse_capability(capability) >= (8, 9)


def supports_int8_tensorcore(capability: str | None) -> bool:
    """Return True if the target GPU supports INT8 Tensor Core MMA (Turing sm_75+)."""
    return parse_capability(capability) >= (7, 5)


def inspect_humming_dir(path: Path) -> dict[str, Any] | None:
    """Inspect a local Humming safetensors checkpoint directory (e.g. Dokidoki).

    Returns a `serving_defaults`-compatible family dictionary if `path` is a
    directory containing a Humming `config.json`, otherwise None.
    """
    if not path.is_dir():
        return None
    cfg_path = path / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    qcfg = cfg.get("quantization_config") or {}
    if qcfg.get("quant_method") != "humming":
        return None

    text_cfg = cfg.get("text_config") or cfg
    model_type = str(cfg.get("model_type") or text_cfg.get("model_type") or "").lower()
    archs = [str(a) for a in (cfg.get("architectures") or [])]
    if "qwen4_exp" in model_type or any("Qwen4Exp" in a for a in archs):
        arch = "qwen4exp"
    elif "qwen3_5" in model_type or "qwen35" in model_type:
        arch = "qwen35"
    else:
        arch = model_type or "humming"

    mtp_layers = int(text_cfg.get("num_nextn_predict_layers", 0) or cfg.get("num_nextn_predict_layers", 0) or 0)
    # Check whether safetensors actually include MTP weights before enabling MTP speculation.
    index_path = path / "model.safetensors.index.json"
    has_mtp_weights = False
    has_engram_weights = False
    if index_path.is_file():
        try:
            wmap = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            has_mtp_weights = any(".mtp." in k or k.startswith("mtp.") for k in wmap)
            has_engram_weights = any("ple_embedding" in k or "ngram_embedding" in k for k in wmap)
        except (OSError, ValueError):
            pass
    effective_mtp = mtp_layers if has_mtp_weights else 0
    has_tokenizer = any((path / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json", "tiktoken.model"))
    return {
        "architecture": arch,
        "format": "humming",
        "humming": True,
        "mtp_layers": effective_mtp,
        "speculation": "mtp" if effective_mtp else "none",
        "tokenizer": str(path) if has_tokenizer else None,
        "environment": {},
        "itq": False,
        "cudagraph_mode": os.getenv("KAILLM_QWEN4_CUDAGRAPH_MODE", "FULL_DECODE_ONLY"),
        "language_model_only": arch == "qwen4exp" and any("ConditionalGeneration" in a for a in archs),
        "has_engram": has_engram_weights,
    }


def _weight_bits(weight_dtype: str | None) -> int | None:
    if not weight_dtype:
        return None
    m = _BITS_RE.search(str(weight_dtype))
    return int(m.group(1)) if m else None


def patch_humming_config(
    cfg: dict[str, Any],
    *,
    a_dtype: str,
    scope: str = "moe_only",
    hybrid_dense_group: bool = True,
) -> dict[str, Any]:
    """Patch a Humming `config.json` dict for explicit 8-bit activation quantization.

    Supports both `config_groups` and native Humming top-level + `dynamic` schemas
    (used by Dokidoki 20 GB / 24 GB). Critically sets `allow_fallback=False` and
    `input_scale_dtype='float32'` so vLLM's `check_and_fallback_input_schema` does not
    silently revert group-quantized weights back to WNA16.

    When `scope='all'` and `hybrid_dense_group=True` (default), dense `uint8 (gs=128)`
    layers use `dynamic_group (gs=128, float32)` while MoE `uint4/uint5` layers use
    `dynamic_token (float32)` — eliminating 90-94% of dense KL degradation while
    delivering peak end-to-end speedup (+9.05% PP8k on Dokidoki 24 GB) across sm_80+.
    """
    if a_dtype not in ("int8", "float8e4m3"):
        raise ValueError(f"Unsupported Humming activation dtype: {a_dtype!r}")
    if scope not in ("moe_only", "all", "dense_only"):
        raise ValueError(f"Unsupported Humming activation quant scope: {scope!r}")

    out = copy.deepcopy(cfg)
    qcfg = out.setdefault("quantization_config", {})
    groups = qcfg.get("config_groups") or {}

    def _is_moe_group(gname: str, g: dict[str, Any]) -> bool:
        gl = gname.lower()
        if "moe" in gl or "expert" in gl:
            return True
        targets = " ".join(str(t) for t in (g.get("targets") or ()))
        return "experts" in targets or "mlp.experts" in targets

    if groups:
        for gname, grp in groups.items():
            if not isinstance(grp, dict):
                continue
            is_moe = _is_moe_group(gname, grp)
            if scope == "moe_only" and not is_moe:
                continue
            if scope == "dense_only" and is_moe:
                continue

            w_dtype = str(grp.get("weight_dtype") or "")
            w_bits = _weight_bits(w_dtype)
            eff_a = a_dtype
            if eff_a == "float8e4m3" and w_bits is not None and w_bits <= 5 and w_dtype.startswith("uint"):
                eff_a = "int8"

            use_grp = hybrid_dense_group and (not is_moe) and int(grp.get("group_size", 0) or 0) > 0
            grp["input_dtype"] = eff_a
            grp["input_quant_mode"] = "dynamic_group" if use_grp else "dynamic_token"
            if use_grp:
                grp["input_scale_group_size"] = int(grp["group_size"])
            grp["input_scale_dtype"] = "float32"
            grp["allow_fallback"] = False
        return out

    # Native Humming top-level + `dynamic` schema (Dokidoki 20 GB / 24 GB)
    base_gs = int(qcfg.get("weight_scale_group_size", 128) or 128)
    base_b = str(qcfg.get("b_dtype", "uint8"))

    def _apply_native(d: dict[str, Any], *, is_moe: bool) -> None:
        b_dt = str(d.get("b_dtype", base_b))
        eff_a = a_dtype
        if eff_a == "float8e4m3" and b_dt in ("uint6", "uint7", "uint8", "int8"):
            eff_a = "int8"
        gs = int(d.get("weight_scale_group_size", base_gs) or base_gs)
        use_grp = hybrid_dense_group and (not is_moe) and gs > 0
        d["a_dtype"] = eff_a
        d["input_quant_mode"] = "dynamic_group" if use_grp else "dynamic_token"
        d["input_scale_group_size"] = gs if use_grp else 0
        d["input_scale_dtype"] = "float32"
        d["allow_fallback"] = False

    def _clear_native(d: dict[str, Any]) -> None:
        for k in ("a_dtype", "input_quant_mode", "input_scale_group_size", "input_scale_dtype"):
            d.pop(k, None)

    if scope in ("all", "dense_only"):
        _apply_native(qcfg, is_moe=False)
    else:
        _clear_native(qcfg)

    dyn = qcfg.get("dynamic") or {}
    for pat, ov in dyn.items():
        if not isinstance(ov, dict) or not str(pat).startswith("+:"):
            continue
        is_moe = "experts" in str(pat)
        if scope == "all":
            _apply_native(ov, is_moe=is_moe)
        elif scope == "moe_only":
            if is_moe:
                _apply_native(ov, is_moe=True)
            else:
                _clear_native(ov)
        elif scope == "dense_only":
            if is_moe:
                ov["input_quant_mode"] = "none"
                ov.pop("a_dtype", None)
                ov.pop("input_scale_group_size", None)
            else:
                _apply_native(ov, is_moe=False)

    return out


def stage_humming_actquant_overlay(
    base_dir: Path,
    *,
    a_dtype: str,
    scope: str,
    cache_root: Path | None = None,
    dry_run: bool = False,
) -> Path:
    """Create (or reuse) a zero-copy symlink overlay directory with patched Humming config.json."""
    base_dir = Path(base_dir).resolve()
    cfg_path = base_dir / "config.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    patched = patch_humming_config(raw_cfg, a_dtype=a_dtype, scope=scope)
    patched_text = json.dumps(patched, indent=2, sort_keys=True) + "\n"

    key_src = f"{base_dir}|{a_dtype}|{scope}|{patched_text}".encode("utf-8")
    digest = hashlib.sha256(key_src).hexdigest()[:12]
    root = cache_root or (Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "kaillm/humming-actquant")
    stage_dir = root / f"{base_dir.name}-{a_dtype}-{scope}-{digest}"
    if dry_run:
        return stage_dir

    stage_dir.mkdir(parents=True, exist_ok=True)
    for entry in base_dir.iterdir():
        if entry.name == "config.json":
            continue
        dst = stage_dir / entry.name
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink() and dst.resolve() == entry.resolve():
                continue
            dst.unlink()
        dst.symlink_to(entry)
    dst_cfg = stage_dir / "config.json"
    if not dst_cfg.is_file() or dst_cfg.read_text(encoding="utf-8") != patched_text:
        dst_cfg.write_text(patched_text, encoding="utf-8")
    return stage_dir


def resolve_serving_plan(
    plan: str | None,
    *,
    activation_quant: str | None = None,
    family: dict[str, Any],
    capability: str | None,
    model_path: str | Path | None = None,
    cache_root: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Resolve high-level `--plan` (`exact | balanced | fast | max-speed`) and optional `--act` override.

    - `exact`: exact BF16/FP16 activations (`activation_quant='none'`), zero approximation.
    - `balanced`: near-lossless universal sm_80+ INT8 sweet spot (Dondon fused `i8_row` `MIN_R=384`,
      Chimachima `int8_row` `e_chunk=256`, Dokidoki hybrid `dynamic_group(128)` dense + `dynamic_token` MoE).
    - `fast` / `speed`: peak 8-bit throughput for the target GPU (`MIN_R=256` on Blackwell Dondon for
      +11.4% B=64 decode; `fp8_row` on Hopper/Ada Dondon; `fp8_all` hybrid on sm_89+ Dokidoki; safe INT8 on Ampere).
    - `max-speed` / `ultra`: `--plan fast` plus `--trust-me-bro 1` (opt-in approximate attention/MoE speedups).

    An explicit `--act` / `--activation-quant` always overrides the plan's activation mode.
    """
    raw_plan = (plan or "").strip().lower()
    if raw_plan and raw_plan not in SERVING_PLANS:
        allowed = ", ".join(SERVING_PLANS)
        raise ValueError(f"Unsupported --plan {plan!r}; expected one of: {allowed}")
    canon_plan = _PLAN_ALIASES.get(raw_plan, raw_plan) if raw_plan else None

    is_humming = family.get("format") == "humming" or bool(family.get("humming"))
    is_itq = bool(family.get("itq"))
    cap_t = parse_capability(capability) if capability else (0, 0)

    extra_env: dict[str, str] = {}
    trust_me_bro_default = 0
    plan_act = "none"

    if canon_plan == "exact":
        plan_act = "none"
    elif canon_plan == "balanced":
        plan_act = "auto"
    elif canon_plan in ("fast", "max-speed"):
        if is_humming:
            plan_act = "i8_moe"
        elif is_itq:
            plan_act = "i8_row"
            if not capability or cap_t >= (9, 0):
                extra_env["KAILLM_ITQ_PREFILL_E_CHUNK"] = "128"
        else:
            # Dondon / standard GGUF MoE: on Blackwell sm_120+, fused i8_row + prenorm FP8 +
            # lossless u4_fp8/FP8-MoE MTP peaks at +17–29% PP8k, +7–8% 64k B1 MTP, +30–34% B32 MTP;
            # on Hopper/Ada (8.9-9.0), fp8_row with MIN_R=384 peaks highest without regressing decode.
            if capability and (8, 9) <= cap_t < (10, 0):
                plan_act = "fp8_row"
            else:
                plan_act = "i8_row"
            if capability and cap_t >= (12, 0):
                extra_env["KAILLM_ACT_QUANT_MOE_MIN_R"] = "256"
        if canon_plan == "max-speed":
            trust_me_bro_default = 1

    eff_act_req = activation_quant if activation_quant is not None else plan_act
    info = resolve_activation_quant(
        eff_act_req,
        family=family,
        capability=capability,
        model_path=model_path,
        cache_root=cache_root,
        dry_run=dry_run,
    )
    if extra_env and info["resolved"] != "none" and activation_quant is None:
        info["environment"].update(extra_env)
    info["plan"] = canon_plan or ("custom" if activation_quant not in (None, "none", "off") else "exact")
    info["trust_me_bro_default"] = trust_me_bro_default
    return info


def resolve_activation_quant(
    mode: str | None,
    *,
    family: dict[str, Any],
    capability: str | None,
    model_path: str | Path | None = None,
    cache_root: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Resolve `--activation-quant` / `--act` into runtime environment variables or Humming overlay.

    Returns a dictionary:
      {
        "requested": str,
        "resolved": str,
        "environment": dict[str, str],
        "model_override": str | None,
        "fallback_reason": str | None,
      }
    """
    req_raw = (mode or "none").strip().lower()
    if req_raw not in ACTIVATION_QUANT_MODES:
        allowed = ", ".join(ACTIVATION_QUANT_MODES)
        raise ValueError(f"Unsupported --activation-quant/--act mode {mode!r}; expected one of: {allowed}")
    req = _ACT_ALIASES.get(req_raw, req_raw)

    result: dict[str, Any] = {
        "requested": req_raw,
        "resolved": "none",
        "environment": {},
        "model_override": None,
        "fallback_reason": None,
    }
    if req == "none":
        return result

    if capability and not supports_int8_tensorcore(capability):
        raise ValueError(f"Activation quantization requires CUDA compute capability >= 7.5 (got {capability})")

    eff = req
    if eff in _FP8_MODES and capability and not supports_fp8(capability):
        eff = _FP8_TO_I8_FALLBACK[eff]
        result["fallback_reason"] = (
            f"Compute capability {capability} lacks native FP8 E4M3 Tensor Cores; "
            f"falling back from {req_raw!r} to {eff!r}"
        )

    is_humming = family.get("format") == "humming" or bool(family.get("humming"))
    is_itq = bool(family.get("itq"))
    has_fp8 = (not capability) or supports_fp8(capability)

    if is_humming:
        # MoE-only dynamic_token INT8 (`i8_moe`) avoids the ~3% B1/B8 dense-group overhead
        # while beating dense+MoE hybrid on both PP8k and B32 under exact BF16 KV.
        humming_map = {
            "auto": ("int8", "moe_only", "i8_moe"),
            "i8_row": ("int8", "moe_only", "i8_moe"),
            "i8_hybrid": ("int8", "all", "i8_all"),
            "i8_moe": ("int8", "moe_only", "i8_moe"),
            "i8_all": ("int8", "all", "i8_all"),
            "fp8_row": ("float8e4m3", "moe_only", "fp8_moe"),
            "fp8_moe": ("float8e4m3", "moe_only", "fp8_moe"),
            "fp8_all": ("float8e4m3", "all", "fp8_all"),
        }
        a_dtype, scope, resolved_name = humming_map[eff]
        result["resolved"] = resolved_name
        if model_path is not None and Path(model_path).is_dir():
            overlay = stage_humming_actquant_overlay(
                Path(model_path),
                a_dtype=a_dtype,
                scope=scope,
                cache_root=cache_root,
                dry_run=dry_run,
            )
            result["model_override"] = str(overlay)
        return result

    # Shared Round 3.5 GGUF/ITQ accelerations (strictly exact BF16 KV):
    #   - Smooth post-RMSNorm FP8 dense (`prenorm`, M>=256, sm_89+): 4.4x less KL than all-dense FP8.
    #   - Lossless MTP draft quantization (`u4_fp8` on sm_89+, `u4` on Ampere; + FP8/INT8 MTP MoE):
    #     0.0000 KL via exact target verification, freeing ~1.9 GB BF16 draft weights.
    if has_fp8:
        result["environment"]["KAILLM_ACT_QUANT_DENSE_FP8"] = "prenorm"
        result["environment"]["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "256"
        result["environment"]["KAILLM_ACT_QUANT_MTP"] = "u4_fp8"
    else:
        result["environment"]["KAILLM_ACT_QUANT_MTP"] = "u4"
    result["environment"]["KAILLM_ACT_QUANT_MTP_MOE"] = "1"

    if is_itq:
        # Chimachima / kaiPTQ ITQ trellis checkpoints (built-in FWHT256):
        # `int8_row` fuses FWHT256 + SwiGLU + FWHT256 + per-row INT8 quantization in CUDA.
        # Raising DECODE_ROWS to 1536 keeps B=32 MTP K=3 (R=1024) on fused ITQ GEMV (+53.8% B32 MTP!).
        if eff in ("fp8_row", "fp8_moe", "fp8_all"):
            result["resolved"] = "fp8_row"
            result["environment"]["KAILLM_ITQ_PREFILL_MODE"] = "fp8_row"
        else:
            result["resolved"] = "int8_row"
            result["environment"]["KAILLM_ITQ_PREFILL_MODE"] = "int8_row"
        result["environment"]["KAILLM_ITQ_MOE_DECODE_ROWS"] = "1536"
        if capability and parse_capability(capability) >= (9, 0):
            result["environment"]["KAILLM_ITQ_PREFILL_E_CHUNK"] = "128"
        return result

    # Standard GGUF MoE (Dondon, Unsloth, suisui, etc.) — Wave 2b zero-staging fused MoE pair!
    if eff in ("fp8_row", "fp8_moe", "fp8_all"):
        result["resolved"] = "fp8_row"
        result["environment"]["KAILLM_ACT_QUANT_MOE"] = "fp8_row"
    elif eff == "i8_hybrid":
        result["resolved"] = "i8_hybrid"
        result["environment"]["KAILLM_ACT_QUANT_MOE"] = "i8_hybrid"
    else:
        result["resolved"] = "i8_row"
        result["environment"]["KAILLM_ACT_QUANT_MOE"] = "i8_row"
    result["environment"]["KAILLM_ACT_QUANT_MOE_FUSED_PAIR"] = "1"
    result["environment"]["KAILLM_ACT_QUANT_MOE_MIN_R"] = "384"
    return result
