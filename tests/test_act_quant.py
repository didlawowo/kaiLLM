# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Track B unified activation quantization & native Dokidoki serving."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kaillm.models import resolve_model
from vllm_gguf_plugin import act_quant, loop_breaker, serve, serving_defaults


def _make_mock_dokidoki_dir(root: Path, *, with_mtp: bool = False) -> Path:
    d = root / "serving-dokidoki-24GB"
    d.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "text_config": {
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_nextn_predict_layers": 1 if with_mtp else 0,
        },
        "quantization_config": {
            "quant_method": "humming",
            "config_groups": {
                "dense_w8": {
                    "targets": ["Linear"],
                    "weight_dtype": "int8",
                    "group_size": 128,
                },
                "moe_w4_sym": {
                    "targets": ["re:.*mlp\\.experts\\..*"],
                    "weight_dtype": "int4",
                    "group_size": 64,
                },
                "moe_w5_unsigned": {
                    "targets": ["re:.*mlp\\.experts\\.down.*"],
                    "weight_dtype": "uint5",
                    "group_size": 64,
                },
            },
        },
    }
    (d / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (d / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (d / "model-00001-of-00001.safetensors").write_bytes(b"mock-safetensors")
    wmap = {"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight": "model-00001-of-00001.safetensors"}
    if with_mtp:
        wmap["mtp.layers.0.self_attn.q_proj.weight"] = "model-00001-of-00001.safetensors"
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
    return d


class ActQuantTests(unittest.TestCase):
    def test_capability_fp8_and_int8_support(self):
        for cap in ("7.5", "8.0", "8.6"):
            self.assertTrue(act_quant.supports_int8_tensorcore(cap))
            self.assertFalse(act_quant.supports_fp8(cap))
        for cap in ("8.9", "9.0", "10.0", "12.0", "12.1"):
            self.assertTrue(act_quant.supports_int8_tensorcore(cap))
            self.assertTrue(act_quant.supports_fp8(cap))

    def test_dondon_gguf_dispatch_across_architectures(self):
        family = {"architecture": "qwen4exp", "format": "gguf", "humming": False, "itq": False}
        # Auto selects universal i8_row + fused MoE pair (MIN_R=384) + lossless MTP quant;
        # Hopper/Blackwell (sm_89+) also enable prenorm FP8 dense (M>=256) and u4_fp8 MTP,
        # while Ampere (sm_80/86) cleanly uses u4 MTP and skips FP8 dense.
        for cap in ("8.0", "8.6"):
            res = act_quant.resolve_activation_quant("auto", family=family, capability=cap)
            self.assertEqual(res["resolved"], "i8_row")
            self.assertEqual(
                res["environment"],
                {
                    "KAILLM_ACT_QUANT_MOE": "i8_row",
                    "KAILLM_ACT_QUANT_MOE_FUSED_PAIR": "1",
                    "KAILLM_ACT_QUANT_MOE_MIN_R": "384",
                    "KAILLM_ACT_QUANT_MTP": "u4",
                    "KAILLM_ACT_QUANT_MTP_MOE": "1",
                },
            )
            self.assertIsNone(res["fallback_reason"])
        for cap in ("9.0", "12.0"):
            res = act_quant.resolve_activation_quant("auto", family=family, capability=cap)
            self.assertEqual(res["resolved"], "i8_row")
            self.assertEqual(
                res["environment"],
                {
                    "KAILLM_ACT_QUANT_MOE": "i8_row",
                    "KAILLM_ACT_QUANT_MOE_FUSED_PAIR": "1",
                    "KAILLM_ACT_QUANT_MOE_MIN_R": "384",
                    "KAILLM_ACT_QUANT_DENSE_FP8": "prenorm",
                    "KAILLM_ACT_QUANT_DENSE_FP8_MIN_M": "256",
                    "KAILLM_ACT_QUANT_MTP": "u4_fp8",
                    "KAILLM_ACT_QUANT_MTP_MOE": "1",
                },
            )
            self.assertIsNone(res["fallback_reason"])

        # fp8_row succeeds on Hopper/Blackwell, safely degrades to i8_row on Ampere
        hopper = act_quant.resolve_activation_quant("fp8_row", family=family, capability="9.0")
        self.assertEqual(hopper["resolved"], "fp8_row")
        self.assertEqual(hopper["environment"]["KAILLM_ACT_QUANT_MOE"], "fp8_row")
        self.assertEqual(hopper["environment"]["KAILLM_ACT_QUANT_MOE_FUSED_PAIR"], "1")
        self.assertEqual(hopper["environment"]["KAILLM_ACT_QUANT_DENSE_FP8"], "prenorm")
        self.assertIsNone(hopper["fallback_reason"])

        ampere = act_quant.resolve_activation_quant("fp8_row", family=family, capability="8.6")
        self.assertEqual(ampere["resolved"], "i8_row")
        self.assertEqual(ampere["environment"]["KAILLM_ACT_QUANT_MOE"], "i8_row")
        self.assertNotIn("KAILLM_ACT_QUANT_DENSE_FP8", ampere["environment"])
        self.assertIn("8.6", ampere["fallback_reason"])

    def test_chimachima_itq_dispatch(self):
        family = {"architecture": "qwen4exp", "format": "gguf", "humming": False, "itq": True}
        auto_sm86 = act_quant.resolve_activation_quant("auto", family=family, capability="8.6")
        self.assertEqual(auto_sm86["resolved"], "int8_row")
        self.assertEqual(
            auto_sm86["environment"],
            {
                "KAILLM_ITQ_PREFILL_MODE": "int8_row",
                "KAILLM_ITQ_MOE_DECODE_ROWS": "1536",
                "KAILLM_ACT_QUANT_MTP": "u4",
                "KAILLM_ACT_QUANT_MTP_MOE": "1",
            },
        )

        fp8_sm80 = act_quant.resolve_activation_quant("fp8_row", family=family, capability="8.0")
        self.assertEqual(fp8_sm80["resolved"], "int8_row")
        self.assertEqual(fp8_sm80["environment"]["KAILLM_ITQ_PREFILL_MODE"], "int8_row")
        self.assertEqual(fp8_sm80["environment"]["KAILLM_ITQ_MOE_DECODE_ROWS"], "1536")
        self.assertIsNotNone(fp8_sm80["fallback_reason"])

        fp8_sm120 = act_quant.resolve_activation_quant("fp8_row", family=family, capability="12.0")
        self.assertEqual(fp8_sm120["resolved"], "fp8_row")
        self.assertEqual(
            fp8_sm120["environment"],
            {
                "KAILLM_ITQ_PREFILL_MODE": "fp8_row",
                "KAILLM_ITQ_PREFILL_E_CHUNK": "128",
                "KAILLM_ITQ_MOE_DECODE_ROWS": "1536",
                "KAILLM_ACT_QUANT_DENSE_FP8": "prenorm",
                "KAILLM_ACT_QUANT_DENSE_FP8_MIN_M": "256",
                "KAILLM_ACT_QUANT_MTP": "u4_fp8",
                "KAILLM_ACT_QUANT_MTP_MOE": "1",
            },
        )

    def test_dokidoki_inspection_config_patching_and_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doki = _make_mock_dokidoki_dir(root, with_mtp=True)

            # kaillm.models.resolve_model accepts Humming checkpoint directories
            self.assertEqual(resolve_model(str(doki)), str(doki.resolve()))

            # serving_defaults.inspect identifies Dokidoki as Qwen4Exp Humming with Engram & MTP
            fam = serving_defaults.inspect(str(doki))
            self.assertEqual(fam["format"], "humming")
            self.assertEqual(fam["architecture"], "qwen4exp")
            self.assertTrue(fam["humming"])
            self.assertTrue(fam["has_engram"])
            self.assertTrue(fam["language_model_only"])
            self.assertEqual(fam["mtp_layers"], 1)
            self.assertEqual(fam["speculation"], "mtp")

            # Patching config for fp8_moe: leaves dense_w8 untouched, sets allow_fallback=False,
            # keeps signed int4 on float8e4m3, and guards unsigned uint5 -> int8!
            cfg = json.loads((doki / "config.json").read_text())
            patched = act_quant.patch_humming_config(cfg, a_dtype="float8e4m3", scope="moe_only")
            groups = patched["quantization_config"]["config_groups"]
            self.assertNotIn("input_dtype", groups["dense_w8"])
            self.assertEqual(groups["moe_w4_sym"]["input_dtype"], "float8e4m3")
            self.assertEqual(groups["moe_w4_sym"]["input_quant_mode"], "dynamic_token")
            self.assertEqual(groups["moe_w4_sym"]["input_scale_dtype"], "float32")
            self.assertFalse(groups["moe_w4_sym"]["allow_fallback"])
            self.assertEqual(groups["moe_w5_unsigned"]["input_dtype"], "int8")
            self.assertFalse(groups["moe_w5_unsigned"]["allow_fallback"])

            # Stage zero-copy symlink overlay
            cache_dir = root / "cache"
            res = act_quant.resolve_activation_quant(
                "i8_moe", family=fam, capability="12.0", model_path=doki, cache_root=cache_dir, dry_run=False
            )
            self.assertEqual(res["resolved"], "i8_moe")
            overlay = Path(res["model_override"])
            self.assertTrue(overlay.is_dir())
            self.assertTrue((overlay / "model-00001-of-00001.safetensors").is_symlink())
            ov_cfg = json.loads((overlay / "config.json").read_text())
            self.assertEqual(ov_cfg["quantization_config"]["config_groups"]["moe_w4_sym"]["input_dtype"], "int8")
            self.assertFalse(ov_cfg["quantization_config"]["config_groups"]["moe_w4_sym"]["allow_fallback"])

    def test_serve_prepare_command_for_dokidoki_and_gguf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doki = _make_mock_dokidoki_dir(root, with_mtp=False)
            fam = serving_defaults.inspect(str(doki))
            p = serve.parser()
            args = p.parse_args([
                str(doki),
                "--kv-cache-memory-bytes", "4294967296",
                "--activation-quant", "fp8_moe",
                "--compute-capability", "8.6",
                "--dry-run",
            ])
            selected = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm86"}, "conditional_adapter": None}
            prepared = serve.prepare_command(args, selected, family=fam)
            cmd = prepared["command"]
            self.assertIn("--quantization", cmd)
            self.assertEqual(cmd[cmd.index("--quantization") + 1], "humming")
            self.assertEqual(cmd[cmd.index("--load-format") + 1], "auto")
            self.assertIn("--language-model-only", cmd)
            self.assertIn("--engram-config", cmd)
            self.assertEqual(prepared["model_format"], "humming")
            # Ampere 8.6 safely fell back from fp8_moe -> i8_moe!
            self.assertEqual(prepared["activation_quant"], "i8_moe")
            self.assertIn("humming-actquant", cmd[cmd.index("serve") + 1])

    def test_walsh_hadamard_matrix_exact_orthogonality(self):
        import numpy as np
        from vllm_gguf_plugin.quantization.gguf_repack import _orthonormal_hadamard

        H = _orthonormal_hadamard(64)
        eye = np.eye(64, dtype=np.float32)
        self.assertLess(float(np.abs(H @ H.T - eye).max()), 1e-6)
        self.assertLess(float(np.abs(H - H.T).max()), 1e-6)

    def test_qwen4_optional_output_bias_support(self):
        src_wa = (RUNTIME / "vllm_gguf_plugin/weights_adapter/qwen4.py").read_text(encoding="utf-8")
        src_rp = (RUNTIME / "vllm_gguf_plugin/qwen4/runtime_patches.py").read_text(encoding="utf-8")
        self.assertIn('"output.bias"', src_wa)
        self.assertIn('"lm_head.bias"', src_wa)
        self.assertIn("_kaillm_output_bias", src_rp)
        self.assertIn("embedding_bias=bias", src_rp)

    def test_native_humming_dynamic_hybrid_dense_group(self):
        cfg = {
            "quantization_config": {
                "quant_method": "humming",
                "b_dtype": "uint8",
                "bs_dtype": "bfloat16",
                "weight_scale_group_size": 128,
                "has_zero_point": False,
                "dynamic": {
                    "+:.*layers\\.0\\.mlp\\.experts\\..*": {"b_dtype": "uint4", "weight_scale_group_size": 64},
                    "+:.*layers\\.1\\.mlp\\.experts\\..*": {"b_dtype": "uint5", "weight_scale_group_size": 128},
                },
            }
        }
        patched = act_quant.patch_humming_config(cfg, a_dtype="int8", scope="all", hybrid_dense_group=True)
        q = patched["quantization_config"]
        # Dense uint8 uses dynamic_group (gs=128, float32) — eliminates 90-94% KL degradation!
        self.assertEqual(q["a_dtype"], "int8")
        self.assertEqual(q["input_quant_mode"], "dynamic_group")
        self.assertEqual(q["input_scale_group_size"], 128)
        self.assertEqual(q["input_scale_dtype"], "float32")
        self.assertFalse(q["allow_fallback"])
        # MoE experts use dynamic_token (gs=0, float32)
        for ov in q["dynamic"].values():
            self.assertEqual(ov["a_dtype"], "int8")
            self.assertEqual(ov["input_quant_mode"], "dynamic_token")
            self.assertEqual(ov["input_scale_group_size"], 0)
            self.assertEqual(ov["input_scale_dtype"], "float32")
            self.assertFalse(ov["allow_fallback"])

    def test_serving_plans_and_short_act_aliases(self):
        dondon = {"architecture": "qwen4exp", "format": "gguf", "humming": False, "itq": False}
        chima = {"architecture": "qwen4exp", "format": "gguf", "humming": False, "itq": True}
        doki = {"architecture": "qwen4exp", "format": "humming", "humming": True, "itq": False}

        # exact -> BF16 activations (no activation quant)
        ex = act_quant.resolve_serving_plan("exact", family=dondon, capability="12.0")
        self.assertEqual(ex["plan"], "exact")
        self.assertEqual(ex["resolved"], "none")
        self.assertEqual(ex["environment"], {})
        self.assertEqual(ex["trust_me_bro_default"], 0)

        # balanced -> universal sm_80+ near-lossless INT8 across all 3 families
        bal_d = act_quant.resolve_serving_plan("balanced", family=dondon, capability="12.0")
        self.assertEqual(bal_d["plan"], "balanced")
        self.assertEqual(bal_d["resolved"], "i8_row")
        self.assertEqual(bal_d["environment"]["KAILLM_ACT_QUANT_MOE_FUSED_PAIR"], "1")
        self.assertEqual(bal_d["environment"]["KAILLM_ACT_QUANT_MOE_MIN_R"], "384")

        bal_c = act_quant.resolve_serving_plan("balanced", family=chima, capability="12.0")
        self.assertEqual(bal_c["resolved"], "int8_row")
        self.assertEqual(bal_c["environment"]["KAILLM_ITQ_PREFILL_E_CHUNK"], "128")
        self.assertEqual(bal_c["environment"]["KAILLM_ITQ_MOE_DECODE_ROWS"], "1536")

        bal_k = act_quant.resolve_serving_plan("balanced", family=doki, capability="12.0")
        self.assertEqual(bal_k["resolved"], "i8_moe")

        # fast / speed -> Blackwell Dondon MIN_R=256; Hopper Dondon fp8_row; Ampere Dondon i8_row
        fast_sm120 = act_quant.resolve_serving_plan("speed", family=dondon, capability="12.0")
        self.assertEqual(fast_sm120["plan"], "fast")
        self.assertEqual(fast_sm120["resolved"], "i8_row")
        self.assertEqual(fast_sm120["environment"]["KAILLM_ACT_QUANT_MOE_MIN_R"], "256")

        fast_sm90 = act_quant.resolve_serving_plan("fast", family=dondon, capability="9.0")
        self.assertEqual(fast_sm90["resolved"], "fp8_row")
        self.assertEqual(fast_sm90["environment"]["KAILLM_ACT_QUANT_MOE_MIN_R"], "384")

        fast_sm86 = act_quant.resolve_serving_plan("fast", family=dondon, capability="8.6")
        self.assertEqual(fast_sm86["resolved"], "i8_row")
        self.assertEqual(fast_sm86["environment"]["KAILLM_ACT_QUANT_MOE_MIN_R"], "384")
        self.assertIsNone(fast_sm86["fallback_reason"])

        # max-speed / ultra enables trust_me_bro_default=1
        ultra = act_quant.resolve_serving_plan("ultra", family=dondon, capability="12.0")
        self.assertEqual(ultra["plan"], "max-speed")
        self.assertEqual(ultra["trust_me_bro_default"], 1)

        # Explicit --act always overrides --plan (including short aliases i8 / fp8 / off)
        ov_off = act_quant.resolve_serving_plan("fast", activation_quant="off", family=dondon, capability="12.0")
        self.assertEqual(ov_off["resolved"], "none")
        self.assertEqual(ov_off["environment"], {})

        ov_fp8 = act_quant.resolve_serving_plan("balanced", activation_quant="fp8", family=dondon, capability="12.0")
        self.assertEqual(ov_fp8["resolved"], "fp8_row")

        ov_i8 = act_quant.resolve_serving_plan("exact", activation_quant="i8", family=chima, capability="8.6")
        self.assertEqual(ov_i8["resolved"], "int8_row")

        # serve.py accepts --plan and --act and omits --kv-cache-memory-bytes cleanly when auto-profiling
        p = serve.parser()
        args = p.parse_args(["model.gguf", "--plan", "max-speed", "--compute-capability", "12.0", "--dry-run"])
        selected = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm120"}, "conditional_adapter": None}
        prep = serve.prepare_command(args, selected, family=dondon)
        self.assertEqual(prep["plan"], "max-speed")
        self.assertEqual(prep["activation_quant"], "i8_row")
        self.assertEqual(prep["environment"]["KAILLM_TRUST_ME_BRO"], "1")
        self.assertNotIn("--kv-cache-memory-bytes", prep["command"])
        self.assertEqual(prep["command"][prep["command"].index("--gpu-memory-utilization") + 1], "0.85")

        args_act = p.parse_args(["model.gguf", "--act", "i8", "--compute-capability", "9.0", "--dry-run"])
        prep_act = serve.prepare_command(args_act, selected, family=dondon)
        self.assertEqual(prep_act["activation_quant"], "i8_row")
        self.assertEqual(prep_act["plan"], "custom")

    def test_loop_breaker_parsing_serve_and_tp_bias(self):
        dondon = {"architecture": "qwen4exp", "format": "gguf", "humming": False, "itq": False}
        doki = {"architecture": "qwen4exp", "format": "humming", "humming": True, "itq": False}
        lfm3 = {"architecture": "lfm3", "format": "gguf", "humming": False, "itq": False}

        # Off / disabled
        for spec in (None, "", "off", "none", "0"):
            self.assertIsNone(loop_breaker.parse_loop_breaker(spec))
            self.assertEqual(loop_breaker.resolve_loop_breaker(spec, family=dondon), {"resolved": "off", "environment": {}})

        # Presets and custom lambdas
        for spec, expected in (
            ("hmm3", "hmm3:2"),
            ("auto", "hmm3:2"),
            ("mild", "hmm3:1.5"),
            ("strong", "hmm3:2.5"),
            ("hmm3:1.75", "hmm3:1.75"),
        ):
            res = loop_breaker.resolve_loop_breaker(spec, family=doki)
            self.assertEqual(res["resolved"], expected)
            self.assertEqual(res["environment"], {"KAILLM_LOOP_BREAKER": expected})

        # Custom IDs work on any architecture; hmm3 rejects non-Qwen4 architectures
        custom = loop_breaker.resolve_loop_breaker("ids:10,20,10:1.5", family=lfm3)
        self.assertEqual(custom["resolved"], "ids:10,20:1.5")
        with self.assertRaises(ValueError):
            loop_breaker.resolve_loop_breaker("hmm3", family=lfm3)
        for bad in ("hmm3:0", "hmm3:-1", "hmm3:99", "bogus", "ids::2.0"):
            with self.assertRaises(ValueError):
                loop_breaker.parse_loop_breaker(bad)

        # serve.py dry-run wires KAILLM_LOOP_BREAKER cleanly
        p = serve.parser()
        selected = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm120"}, "conditional_adapter": None}
        args = p.parse_args(["model.gguf", "--loop-breaker", "hmm3:2.0", "--compute-capability", "12.0", "--dry-run"])
        prep = serve.prepare_command(args, selected, family=dondon)
        self.assertEqual(prep["loop_breaker"], "hmm3:2")
        self.assertEqual(prep["environment"]["KAILLM_LOOP_BREAKER"], "hmm3:2")

        # Tensor creation, TP partitioning, and idempotency with baked output.bias
        try:
            import torch
        except ImportError:
            return
        # TP=2 partition 0: [0, 124160) contains all 3 Qwen4 hmm3 IDs (77264, 84485, 85152)
        b0, info0 = loop_breaker.apply_loop_breaker_to_bias(
            None,
            num_embeddings_per_partition=124160,
            vocab_start_index=0,
            vocab_end_index=124160,
            spec="hmm3:2.0",
            dtype=torch.float32,
        )
        self.assertEqual(info0["applied_local_tokens"], 3)
        self.assertFalse(info0["merged_with_baked"])
        for tid in loop_breaker.QWEN4_HMM3_TOKEN_IDS:
            self.assertAlmostEqual(float(b0[tid].item()), -2.0, places=5)
        self.assertEqual(int((b0 != 0).sum().item()), 3)

        # Idempotent merge: applying hmm3:2.0 on already-baked -2.0 does NOT double to -4.0
        b0_again, info_again = loop_breaker.apply_loop_breaker_to_bias(
            b0,
            num_embeddings_per_partition=124160,
            vocab_start_index=0,
            vocab_end_index=124160,
            spec="hmm3:2.0",
            dtype=torch.float32,
        )
        self.assertTrue(info_again["merged_with_baked"])
        for tid in loop_breaker.QWEN4_HMM3_TOKEN_IDS:
            self.assertAlmostEqual(float(b0_again[tid].item()), -2.0, places=5)

        # TP=2 partition 1: [124160, 248320) contains 0 hmm3 IDs
        b1, info1 = loop_breaker.apply_loop_breaker_to_bias(
            None,
            num_embeddings_per_partition=124160,
            vocab_start_index=124160,
            vocab_end_index=248320,
            spec="hmm3:2.0",
            dtype=torch.float32,
        )
        self.assertEqual(info1["applied_local_tokens"], 0)
        self.assertEqual(int((b1 != 0).sum().item()), 0)


if __name__ == "__main__":
    unittest.main()
