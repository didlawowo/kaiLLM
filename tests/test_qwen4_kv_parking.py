# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Qwen4-Exp KV parking and KV-cache dtype checks (no GPU, no vLLM)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(ROOT), str(RUNTIME)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vllm_gguf_plugin import serve as gguf_serve  # noqa: E402
from vllm_gguf_plugin.qwen4 import kv_parking  # noqa: E402

QWEN4 = {"architecture": "qwen4exp", "speculation": "none", "cudagraph_mode": "FULL_DECODE_ONLY"}
SELECTED = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm86"}, "conditional_adapter": None}


def _prepare(*extra, family=QWEN4):
    args = gguf_serve.parser().parse_args(
        ["model.gguf", "--kv-cache-memory-bytes", str(5 << 30), "--max-model-len", "65536", *extra]
    )
    return gguf_serve.prepare_command(args, SELECTED, family=family)["command"]


class BudgetTests(unittest.TestCase):
    def test_bf16_matches_measured_size(self):
        self.assertEqual(kv_parking.kv_bytes_per_token("auto"), 24_576)
        self.assertEqual(kv_parking.kv_bytes_per_token("bfloat16"), 24_576)

    def test_fp8_halves_main_kv_only(self):
        self.assertEqual(kv_parking.kv_bytes_per_token("fp8"), 10_240 + 4_096)
        # each layer kept in BF16 by --kv-cache-dtype-skip-layers adds back 1 KiB per token
        self.assertEqual(kv_parking.kv_bytes_per_token("fp8_e4m3", bf16_layers=2), 10_240 + 2_048 + 4_096)
        with self.assertRaises(ValueError):
            kv_parking.kv_bytes_per_token("fp8", bf16_layers=11)

    def test_four_64k_conversations_fit_26_gib(self):
        bf16 = kv_parking.require_budget(kv_parking.host_budget())
        self.assertEqual(bf16.parking_gib, 6.5)          # 6 GiB of KV + GDN states, rounded up
        self.assertTrue(bf16.fits)
        self.assertLess(bf16.total_gib, 26)
        fp8 = kv_parking.host_budget(dtype="fp8")
        self.assertLess(fp8.parking_gib, bf16.parking_gib)
        self.assertLess(fp8.total_gib, bf16.total_gib)

    def test_budget_over_limit_is_refused(self):
        budget = kv_parking.host_budget(conversations=4, context_tokens=131_072)
        self.assertFalse(budget.fits)
        with self.assertRaisesRegex(ValueError, "over the 26.0 GiB container limit"):
            kv_parking.require_budget(budget)


class DtypeTests(unittest.TestCase):
    def test_turboquant_refused_with_fp8_hint(self):
        for dtype in ("turboquant_k8v4", "turboquant_4bit_nc", "fp8_e5m2", "int8"):
            with self.assertRaisesRegex(ValueError, "--kv-cache-dtype fp8"):
                _prepare("--kv-cache-dtype", dtype)

    def test_fp8_and_skip_layers_forwarded(self):
        cmd = _prepare("--kv-cache-dtype", "fp8", "--kv-cache-dtype-skip-layers", "3,7")
        self.assertEqual(cmd[cmd.index("--kv-cache-dtype") + 1], "fp8")
        i = cmd.index("--kv-cache-dtype-skip-layers")
        self.assertEqual(cmd[i + 1:i + 3], ["3", "7"])

    def test_other_families_keep_turboquant(self):
        cmd = _prepare("--kv-cache-dtype", "turboquant_k8v4", family={"speculation": "none"})
        self.assertEqual(cmd[cmd.index("--kv-cache-dtype") + 1], "turboquant_k8v4")


class ParkingCommandTests(unittest.TestCase):
    def test_off_by_default(self):
        cmd = _prepare("--enable-prefix-caching")
        self.assertNotIn("--kv-offloading-size", cmd)

    def test_parking_flags(self):
        cmd = _prepare("--enable-prefix-caching", "--kv-parking-gib", "6.5")
        i = cmd.index("--kv-offloading-size")
        self.assertEqual(cmd[i:i + 4], ["--kv-offloading-size", "6.5", "--kv-offloading-backend", "native"])

    def test_parking_needs_prefix_caching(self):
        with self.assertRaisesRegex(ValueError, "--enable-prefix-caching"):
            _prepare("--kv-parking-gib", "6")
        with self.assertRaisesRegex(ValueError, "--enable-prefix-caching"):
            _prepare("--extra-vllm-args", json.dumps(["--kv-offloading-size", "6"]))

    def test_raw_offload_args_get_the_same_checks(self):
        cmd = _prepare("--enable-prefix-caching", "--extra-vllm-args", json.dumps(["--kv-offloading-size=6"]))
        self.assertEqual(cmd.count("--kv-offloading-backend"), 1)
        with self.assertRaisesRegex(ValueError, "native only"):
            _prepare("--enable-prefix-caching", "--extra-vllm-args",
                     json.dumps(["--kv-offloading-size", "6", "--kv-offloading-backend", "lmcache"]))
        with self.assertRaisesRegex(ValueError, "either"):
            _prepare("--enable-prefix-caching", "--kv-parking-gib", "6",
                     "--extra-vllm-args", json.dumps(["--kv-offloading-size", "6"]))

    def test_simple_offload_refused(self):
        args = gguf_serve.parser().parse_args(["m.gguf", "--kv-cache-memory-bytes", "1", "--kv-parking-gib", "6"])
        for value in ("1", "true", "TRUE", "yes"):
            with self.assertRaisesRegex(ValueError, "VLLM_USE_SIMPLE_KV_OFFLOAD"):
                kv_parking.plan(args, [], True, environ={"VLLM_USE_SIMPLE_KV_OFFLOAD": value})
        # false in any case is accepted (vLLM reads it as false)
        self.assertTrue(kv_parking.plan(args, [], True, environ={"VLLM_USE_SIMPLE_KV_OFFLOAD": "FALSE"}, limit_gib=26.0))

    def test_oversized_parking_is_refused_at_start(self):
        with self.assertRaisesRegex(ValueError, "container limit"):
            kv_parking.plan(
                gguf_serve.parser().parse_args(["m.gguf", "--kv-cache-memory-bytes", "1", "--kv-parking-gib", "40"]),
                [], True, environ={}, limit_gib=26.0,
            )
        with self.assertRaisesRegex(ValueError, "container limit"):
            kv_parking.plan(
                gguf_serve.parser().parse_args(["m.gguf", "--kv-cache-memory-bytes", "1"]),
                ["--kv-offloading-size", "40"], True, environ={}, limit_gib=26.0,
            )
        # 6.5 GiB fits in the 26 GiB container
        self.assertEqual(
            kv_parking.plan(
                gguf_serve.parser().parse_args(["m.gguf", "--kv-cache-memory-bytes", "1", "--kv-parking-gib", "6.5"]),
                [], True, environ={}, limit_gib=26.0,
            ),
            ["--kv-offloading-size", "6.5", "--kv-offloading-backend", "native"],
        )

    def test_forwarded_kv_cache_dtype_cannot_bypass_the_refusal(self):
        with self.assertRaisesRegex(ValueError, "--kv-cache-dtype fp8"):
            _prepare("--extra-vllm-args", json.dumps(["--kv-cache-dtype", "turboquant_k8v4"]))
        with self.assertRaisesRegex(ValueError, "--kv-cache-dtype fp8"):
            _prepare("--extra-vllm-args", json.dumps(["--kv-cache-dtype=turboquant_4bit_nc"]))
        # fp8 forwarded is accepted
        cmd = _prepare("--extra-vllm-args", json.dumps(["--kv-cache-dtype", "fp8"]))
        self.assertIn("--kv-cache-dtype", cmd)

    def test_forwarded_offload_size_without_value_is_refused(self):
        for raw in (["--kv-offloading-size"], ["--kv-offloading-size", "abc"], ["--kv-offloading-size", "0"]):
            with self.assertRaises(ValueError):
                _prepare("--enable-prefix-caching", "--extra-vllm-args", json.dumps(raw))
        # an empty list is simply no parking
        cmd = _prepare("--enable-prefix-caching", "--extra-vllm-args", json.dumps([]))
        self.assertNotIn("--kv-offloading-size", cmd)

    def test_non_positive_size_and_other_families_refused(self):
        with self.assertRaises(ValueError):
            _prepare("--enable-prefix-caching", "--kv-parking-gib", "0")
        with self.assertRaisesRegex(ValueError, "only available for Qwen4-Exp"):
            _prepare("--enable-prefix-caching", "--kv-parking-gib", "6", family={"speculation": "none"})


    def test_parallel_parking_garde_l_allocateur_par_defaut(self):
        """R1 : --kv-parking-gib compte comme connecteur KV (pas d'expandable_segments)."""
        args = gguf_serve.parser().parse_args(
            ["model.gguf", "--kv-cache-memory-bytes", str(5 << 30), "--max-model-len", "65536",
             "--enable-prefix-caching", "--kv-parking-gib", "6.5"]
        )
        prep = gguf_serve.prepare_command(args, SELECTED, family=QWEN4)
        self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", prep["environment"])
        # et le parking est bien passe a vLLM
        self.assertIn("--kv-offloading-size", prep["command"])

    def test_budget_parking_compte_le_dtype_servi(self):
        """Q1 : la conversation en vol compte en fp8 (plus petite) dans le garde-fou."""
        # 8 GiB de parking : en BF16 le total depasse 26 GiB (10.7 + 4 + 8 + 1.5 + 1 = 25.2, non : ca passe).
        # On choisit 10 GiB : BF16 -> 10.7 + 4 + 10 + 1.5 + 1 = 27.2 > 26 ; fp8 -> 26.6 > 26 encore.
        # 9 GiB : BF16 -> 26.2 > 26 (refuse), fp8 -> 25.6 <= 26 (accepte).
        with self.assertRaisesRegex(ValueError, "container limit"):
            kv_parking.check_parking_size(9.0, limit_gib=26.0, dtype="auto")
        total = kv_parking.check_parking_size(9.0, limit_gib=26.0, dtype="fp8")
        self.assertLessEqual(total, 26.0)
        # et le chemin reel (plan) transmet le dtype du CLI
        args = gguf_serve.parser().parse_args(
            ["m.gguf", "--kv-cache-memory-bytes", "1", "--kv-cache-dtype", "fp8",
             "--kv-parking-gib", "9"]
        )
        self.assertTrue(kv_parking.plan(args, [], True, environ={}, limit_gib=26.0))

    def test_cgroup_illisible_retombe_sur_la_valeur_par_defaut(self):
        """R2 : un fichier cgroup avec des octets non ASCII ne casse pas le demarrage."""
        import tempfile
        with tempfile.NamedTemporaryFile("wb", delete=False) as fh:
            fh.write(b"\xff\xfe pas un nombre")
            nom = fh.name
        try:
            self.assertIsNone(kv_parking.container_memory_limit_gib(nom))
        finally:
            Path(nom).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
