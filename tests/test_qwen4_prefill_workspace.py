# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for QSA prefill workspace OOM recovery, metrics, and CLI guards."""

from __future__ import annotations

import logging
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runtime-source"))

from vllm_gguf_plugin.qwen4 import prefill_workspace as pw  # noqa: E402


class FakeOOM(Exception):
    """Local exception simulating a CUDA out-of-memory error."""


class TestPrefillWorkspace(unittest.TestCase):
    def test_auto_succeeds_on_first_try(self):
        budgets = []
        empty_cache_calls = 0

        def call(budget_mib):
            budgets.append(budget_mib)
            return "ok"

        def empty_cache():
            nonlocal empty_cache_calls
            empty_cache_calls += 1

        guard = pw.PrefillWorkspaceGuard(
            pw.AUTO,
            512,
            64,
            empty_cache=empty_cache,
            oom_types=(FakeOOM,),
        )

        result = guard.run(call)

        self.assertEqual(result, "ok")
        self.assertEqual(budgets, [None])
        self.assertEqual(empty_cache_calls, 0)
        self.assertEqual(guard.recoveries, 0)
        self.assertIsNone(guard.budget_mib)

    def test_auto_oom_recovers_after_empty_cache_same_budget(self):
        events = []

        def call(budget_mib):
            events.append(("call", budget_mib))
            if len(events) == 1:
                raise FakeOOM
            return "ok"

        def empty_cache():
            events.append(("empty", None))

        guard = pw.PrefillWorkspaceGuard(
            pw.AUTO,
            512,
            64,
            empty_cache=empty_cache,
            oom_types=(FakeOOM,),
        )

        with self.assertLogs(pw.logger, level=logging.WARNING) as logs:
            result = guard.run(call)

        self.assertEqual(result, "ok")
        self.assertEqual(
            events,
            [
                ("call", None),
                ("empty", None),
                ("call", None),
            ],
        )
        self.assertEqual(guard.recoveries, 1)
        self.assertIsNone(guard.budget_mib)
        self.assertTrue(any("recoveries=1" in m for m in logs.output))

    def test_auto_halves_down_to_128_mib(self):
        budgets = []

        def call(budget_mib):
            budgets.append(budget_mib)
            if budget_mib is None or budget_mib == 256:
                raise FakeOOM
            return "ok"

        guard = pw.PrefillWorkspaceGuard(
            pw.AUTO,
            512,
            64,
            empty_cache=lambda: None,
            oom_types=(FakeOOM,),
        )

        result = guard.run(call)

        self.assertEqual(result, "ok")
        self.assertEqual(budgets, [None, None, 256, 128])
        self.assertEqual(guard.budget_mib, 128)
        self.assertEqual(guard.recoveries, 1)

    def test_lowered_budget_is_sticky(self):
        budgets = []

        def call(budget_mib):
            budgets.append(budget_mib)
            if budget_mib is None or budget_mib == 256:
                raise FakeOOM
            return "ok"

        guard = pw.PrefillWorkspaceGuard(
            pw.AUTO,
            512,
            64,
            empty_cache=lambda: None,
            oom_types=(FakeOOM,),
        )

        guard.run(call)
        budgets.clear()
        guard.run(call)

        self.assertEqual(budgets, [128])
        self.assertEqual(guard.budget_mib, 128)
        self.assertEqual(guard.recoveries, 1)

    def test_all_fail_down_to_floor_64_mib(self):
        budgets = []

        def call(budget_mib):
            budgets.append(budget_mib)
            raise FakeOOM

        guard = pw.PrefillWorkspaceGuard(
            pw.AUTO,
            512,
            64,
            empty_cache=lambda: None,
            oom_types=(FakeOOM,),
        )

        with self.assertRaises(FakeOOM):
            guard.run(call)

        self.assertEqual(budgets[-1], 64)

    def test_non_oom_propagates_without_retry(self):
        budgets = []
        empty_cache_calls = 0

        def call(budget_mib):
            budgets.append(budget_mib)
            raise ValueError("non-OOM error")

        def empty_cache():
            nonlocal empty_cache_calls
            empty_cache_calls += 1

        guard = pw.PrefillWorkspaceGuard(
            pw.AUTO,
            512,
            64,
            empty_cache=empty_cache,
            oom_types=(FakeOOM,),
        )

        with self.assertRaises(ValueError):
            guard.run(call)

        self.assertEqual(budgets, [None])
        self.assertEqual(empty_cache_calls, 0)
        self.assertEqual(guard.recoveries, 0)

    def test_oom_during_cuda_graph_capture_is_never_retried(self):
        budgets = []
        empty_cache_calls = 0

        def call(budget_mib):
            budgets.append(budget_mib)
            raise FakeOOM

        def empty_cache():
            nonlocal empty_cache_calls
            empty_cache_calls += 1

        guard = pw.PrefillWorkspaceGuard(
            pw.AUTO,
            512,
            64,
            empty_cache=empty_cache,
            oom_types=(FakeOOM,),
            capturing=lambda: True,
        )

        with self.assertRaises(FakeOOM):
            guard.run(call)

        self.assertEqual(budgets, [None])
        self.assertEqual(empty_cache_calls, 0)
        self.assertEqual(guard.recoveries, 0)

    def test_strict_mode_propagates_oom_on_first_call(self):
        budgets = []
        empty_cache_calls = 0

        def call(budget_mib):
            budgets.append(budget_mib)
            raise FakeOOM

        def empty_cache():
            nonlocal empty_cache_calls
            empty_cache_calls += 1

        guard = pw.PrefillWorkspaceGuard(
            pw.STRICT,
            512,
            64,
            empty_cache=empty_cache,
            oom_types=(FakeOOM,),
        )

        with self.assertRaises(FakeOOM):
            guard.run(call)

        self.assertEqual(budgets, [None])
        self.assertEqual(empty_cache_calls, 0)
        self.assertEqual(guard.recoveries, 0)

    def test_off_mode_uses_minimum_budget_immediately(self):
        budgets = []
        empty_cache_calls = 0

        def call(budget_mib):
            budgets.append(budget_mib)
            return "ok"

        def empty_cache():
            nonlocal empty_cache_calls
            empty_cache_calls += 1

        guard = pw.PrefillWorkspaceGuard(
            pw.SMALL,
            512,
            64,
            empty_cache=empty_cache,
            oom_types=(FakeOOM,),
        )

        result = guard.run(call)

        self.assertEqual(result, "ok")
        self.assertEqual(budgets, [pw.DEFAULT_MIN_MIB])
        self.assertEqual(guard.budget_mib, pw.DEFAULT_MIN_MIB)
        self.assertEqual(guard.recoveries, 0)
        self.assertEqual(empty_cache_calls, 0)

    def test_mode_normalizes_and_rejects_unknown(self):
        self.assertEqual(pw.prefill_workspace_mode({}), pw.AUTO)
        self.assertEqual(
            pw.prefill_workspace_mode({pw.PREFILL_WORKSPACE_ENV: " STRICT "}),
            pw.STRICT,
        )
        self.assertEqual(
            pw.prefill_workspace_mode({pw.PREFILL_WORKSPACE_ENV: "off"}),
            pw.SMALL,
        )
        with self.assertRaises(ValueError) as cm:
            pw.prefill_workspace_mode({pw.PREFILL_WORKSPACE_ENV: "piecewise"})
        self.assertIn(pw.PREFILL_WORKSPACE_ENV, str(cm.exception))

    def test_minimum_budget_mib_default_and_validation(self):
        self.assertEqual(pw.minimum_budget_mib({}), pw.DEFAULT_MIN_MIB)
        self.assertEqual(
            pw.minimum_budget_mib({pw.PREFILL_WORKSPACE_MIN_ENV: "16"}),
            16,
        )
        self.assertEqual(
            pw.minimum_budget_mib({pw.PREFILL_WORKSPACE_MIN_ENV: "0"}),
            1,
        )
        with self.assertRaises(ValueError):
            pw.minimum_budget_mib({pw.PREFILL_WORKSPACE_MIN_ENV: "abc"})

    def test_fallback_budgets_mib(self):
        self.assertEqual(list(pw.fallback_budgets_mib(512, 64)), [256, 128, 64])
        self.assertEqual(list(pw.fallback_budgets_mib(100, 64)), [64])

    def test_set_default_allocator_conf(self):
        env = {}
        self.assertTrue(pw.set_default_allocator_conf(env))
        self.assertEqual(env, {pw.ALLOC_CONF_ENV_VARS[1]: pw.DEFAULT_ALLOC_CONF})

        env = {pw.ALLOC_CONF_ENV_VARS[1]: ""}
        self.assertFalse(pw.set_default_allocator_conf(env))
        self.assertEqual(env, {pw.ALLOC_CONF_ENV_VARS[1]: ""})

        env = {pw.ALLOC_CONF_ENV_VARS[0]: "expandable_segments:False"}
        self.assertFalse(pw.set_default_allocator_conf(env))
        self.assertEqual(
            env, {pw.ALLOC_CONF_ENV_VARS[0]: "expandable_segments:False"}
        )

    def test_constructor_rejects_unknown_mode(self):
        with self.assertRaises(ValueError) as cm:
            pw.PrefillWorkspaceGuard(
                "piecewise",
                512,
                64,
                empty_cache=lambda: None,
                oom_types=(FakeOOM,),
            )
        self.assertIn(pw.PREFILL_WORKSPACE_ENV, str(cm.exception))

    def test_stock_budget_fallback_when_attr_missing(self):
        self.assertEqual(pw.stock_budget_mib(SimpleNamespace()), pw.DEFAULT_STOCK_MIB)
        present = SimpleNamespace(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=768)
        self.assertEqual(pw.stock_budget_mib(present), 768)
        bad = SimpleNamespace(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="lots")
        self.assertEqual(pw.stock_budget_mib(bad), pw.DEFAULT_STOCK_MIB)

    def test_recovery_hook_called_once_per_recovery(self):
        seen = []

        def hook(budget_mib, how):
            seen.append((budget_mib, how))

        pw.set_recovery_hook(hook)
        try:
            guard = pw.PrefillWorkspaceGuard(
                pw.AUTO,
                512,
                64,
                empty_cache=lambda: None,
                oom_types=(FakeOOM,),
            )

            def call(budget_mib):
                if budget_mib is None or budget_mib > 128:
                    raise FakeOOM("full")
                return "ok"

            self.assertEqual(guard.run(call), "ok")
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0][0], 128)
        finally:
            pw.set_recovery_hook(None)

    def test_failing_recovery_hook_never_breaks_prefill(self):
        def hook(budget_mib, how):
            raise RuntimeError("metrics unavailable")

        pw.set_recovery_hook(hook)
        try:
            guard = pw.PrefillWorkspaceGuard(
                pw.AUTO,
                512,
                64,
                empty_cache=lambda: None,
                oom_types=(FakeOOM,),
            )

            def call(budget_mib):
                if budget_mib is None:
                    raise FakeOOM("full")
                return "ok"

            self.assertEqual(guard.run(call), "ok")
            self.assertEqual(guard.recoveries, 1)
        finally:
            pw.set_recovery_hook(None)

    def test_sticky_budget_cascades_down_if_memorized_budget_ooms(self):
        guard = pw.PrefillWorkspaceGuard(
            pw.AUTO,
            512,
            64,
            empty_cache=lambda: None,
            oom_types=(FakeOOM,),
        )
        first_seen = []

        def first_call(budget_mib):
            first_seen.append(budget_mib)
            if budget_mib is None or budget_mib > 128:
                raise FakeOOM("full")
            return "ok"

        self.assertEqual(guard.run(first_call), "ok")
        self.assertEqual(guard.budget_mib, 128)
        self.assertEqual(first_seen, [None, None, 256, 128])

        second_seen = []

        def second_call(budget_mib):
            second_seen.append(budget_mib)
            if budget_mib is None or budget_mib > 64:
                raise FakeOOM("full")
            return "ok"

        with self.assertLogs(pw.logger, level=logging.WARNING) as logs:
            self.assertEqual(guard.run(second_call), "ok")
        self.assertEqual(guard.budget_mib, 64)
        self.assertEqual(second_seen, [128, 64])
        # Logs actual failed budget (128 MiB -> 64 MiB), not stale 512 MiB.
        self.assertTrue(any("at 128 MiB" in m and "budget=64 MiB" in m for m in logs.output))

    def test_metrics_install_is_idempotent(self):
        from vllm_gguf_plugin.qwen4 import prefill_metrics

        first = prefill_metrics.install()
        self.assertEqual(prefill_metrics.install(), first)
        self.assertEqual(
            prefill_metrics.RECOVERIES_METRIC,
            "kaillm_qwen4_prefill_workspace_recoveries_total",
        )

    def test_logits_budget_envs_proxy(self):
        from vllm_gguf_plugin.qwen4.runtime_patches import _LogitsBudgetEnvs

        base = SimpleNamespace(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512, OTHER="keep")
        proxy = _LogitsBudgetEnvs(base, 128)
        self.assertEqual(proxy.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB, 128)
        self.assertEqual(proxy.OTHER, "keep")
        self.assertEqual(base.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB, 512)

    def test_runtime_patch_select_prefill_safe_oom_and_capture_guard(self):
        import types
        import torch
        from vllm_gguf_plugin.qwen4 import runtime_patches as rp

        seen_budgets: list[int] = []
        capturing_flag = [False]
        oom_exc = getattr(torch, "OutOfMemoryError", RuntimeError)
        idx_ops = types.ModuleType("vllm.models.qwen4_exp.nvidia.ops.qsa_indexer")
        idx_ops.envs = SimpleNamespace(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512)

        def fake_select_prefill(q, *args, **kwargs):
            cur = idx_ops.envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB
            seen_budgets.append(cur)
            if cur > 128:
                raise oom_exc("simulated 512 MiB workspace OOM")
            return f"ok-{cur}"

        idx_ops.qsa_select_paged_prefill = fake_select_prefill
        idx_ops.qsa_select_paged_decode = lambda *a, **kw: None
        idx_ops.warmup_qsa_mqa_paged_decode = lambda *a, **kw: None

        qsa_ops = types.ModuleType("vllm.models.qwen4_exp.nvidia.ops.qsa")
        qsa_ops.warmup_qsa_sparse_paged_attention = lambda *a, **kw: None

        cache_mod = types.ModuleType("vllm.models.qwen4_exp.common.qsa_cache")
        cache_mod.QSAStateBackend = SimpleNamespace(supported_dtypes=[], supported_kv_cache_dtypes=[])

        idx_mod = types.ModuleType("vllm.models.qwen4_exp.nvidia.indexer_qsa")
        idx_mod.QSAIndexer = type("QSAIndexer", (), {"__init__": lambda self, *a, **kw: None, "forward": lambda self, *a, **kw: None})

        qsa_mod = types.ModuleType("vllm.models.qwen4_exp.nvidia.qsa")
        qsa_mod.Qwen4ExpQSAFlashAttentionBackend = SimpleNamespace(supported_dtypes=[], supported_kv_cache_dtypes=[])
        qsa_mod.Qwen4ExpQSAFlashAttentionImpl = type("Impl", (), {"__init__": lambda self, *a, **kw: None, "forward_qsa": lambda self, *a, **kw: None})
        qsa_mod.Qwen4ExpQSAMetadataBuilder = type("Builder", (), {"__init__": lambda self, *a, **kw: None})
        qsa_mod.Qwen4ExpQSAAttention = type("Attn", (), {"__init__": lambda self, *a, **kw: None})
        qsa_mod.is_flash_attn_varlen_func_available = lambda: True
        qsa_mod.QKVParallelLinear = object
        qsa_mod.QSAIndexer = idx_mod.QSAIndexer

        stub_mods = {
            "vllm.models.qwen4_exp.common": types.ModuleType("vllm.models.qwen4_exp.common"),
            "vllm.models.qwen4_exp.common.qsa_cache": cache_mod,
            "vllm.models.qwen4_exp.nvidia": types.ModuleType("vllm.models.qwen4_exp.nvidia"),
            "vllm.models.qwen4_exp.nvidia.indexer_qsa": idx_mod,
            "vllm.models.qwen4_exp.nvidia.qsa": qsa_mod,
            "vllm.models.qwen4_exp.nvidia.ops": types.ModuleType("vllm.models.qwen4_exp.nvidia.ops"),
            "vllm.models.qwen4_exp.nvidia.ops.qsa": qsa_ops,
            "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer": idx_ops,
        }
        stub_mods["vllm.models.qwen4_exp.common"].qsa_cache = cache_mod
        stub_mods["vllm.models.qwen4_exp.nvidia"].indexer_qsa = idx_mod
        stub_mods["vllm.models.qwen4_exp.nvidia"].qsa = qsa_mod
        stub_mods["vllm.models.qwen4_exp.nvidia.ops"].qsa = qsa_ops
        stub_mods["vllm.models.qwen4_exp.nvidia.ops"].qsa_indexer = idx_ops

        q_bf16 = torch.zeros((4, 4, 16), dtype=torch.bfloat16)
        with patch.dict(sys.modules, stub_mods), \
             patch.dict(os.environ, {pw.PREFILL_WORKSPACE_ENV: "auto", pw.PREFILL_WORKSPACE_MIN_ENV: "64"}, clear=False), \
             patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "is_current_stream_capturing", side_effect=lambda: capturing_flag[0]), \
             patch.object(torch.cuda, "empty_cache") as empty_cache_mock:
            rp._patch_qsa_sm75()
            # During CUDA graph capture, OOM must propagate immediately with zero retries.
            capturing_flag[0] = True
            with self.assertRaises(oom_exc):
                idx_ops.qsa_select_paged_prefill(q_bf16)
            self.assertEqual(seen_budgets, [512])
            empty_cache_mock.assert_not_called()

            # Outside capture, frees PyTorch reserve, retries 512, halves 256 -> 128 and succeeds.
            seen_budgets.clear()
            capturing_flag[0] = False
            res = idx_ops.qsa_select_paged_prefill(q_bf16)
            self.assertEqual(res, "ok-128")
            self.assertEqual(seen_budgets, [512, 512, 256, 128])
            self.assertEqual(idx_ops.envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB, 512)
            self.assertGreaterEqual(empty_cache_mock.call_count, 3)

            # Subsequent call stays sticky at 128 MiB with 1 call.
            seen_budgets.clear()
            res2 = idx_ops.qsa_select_paged_prefill(q_bf16)
            self.assertEqual(res2, "ok-128")
            self.assertEqual(seen_budgets, [128])
            self.assertEqual(idx_ops.envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB, 512)

    def test_serve_prepare_command_validates_env_and_guards_allocator(self):
        from vllm_gguf_plugin import serve

        selected = {
            "environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm86"},
            "conditional_adapter": False,
        }
        family = {"architecture": "qwen4exp", "speculation": "none"}

        # Invalid KAILLM_QWEN4_PREFILL_WORKSPACE fails early at CLI time.
        args = serve.parser().parse_args(["model.gguf"])
        with patch.dict(os.environ, {pw.PREFILL_WORKSPACE_ENV: "invalid"}):
            with self.assertRaises(ValueError):
                serve.prepare_command(args, selected, family=family)

        # Linux without KV connector sets expandable_segments:True by default.
        with patch.object(serve, "IS_WINDOWS", False), patch.dict(os.environ, {}, clear=False):
            os.environ.pop(pw.PREFILL_WORKSPACE_ENV, None)
            os.environ.pop(pw.PREFILL_WORKSPACE_MIN_ENV, None)
            prep = serve.prepare_command(args, selected, family=family)
            self.assertEqual(
                prep["environment"].get("PYTORCH_CUDA_ALLOC_CONF"),
                pw.DEFAULT_ALLOC_CONF,
            )

        # With --kv-offloading-size, expandable_segments is NOT added. Le parking du depot
        # (kaiLLM#1/#2) prend ce drapeau pour une demande de parking et exige alors le cache de
        # prefixes : on le passe, sinon plan() refuse le demarrage (comportement voulu).
        args_offload = serve.parser().parse_args(
            ["model.gguf", "--enable-prefix-caching",
             "--extra-vllm-args", '["--kv-offloading-size","8"]']
        )
        with patch.object(serve, "IS_WINDOWS", False):
            prep_off = serve.prepare_command(args_offload, selected, family=family)
            self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", prep_off["environment"])

        # On Windows, expandable_segments is NOT added.
        with patch.object(serve, "IS_WINDOWS", True):
            prep_win = serve.prepare_command(args, selected, family=family)
            self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", prep_win["environment"])

        # User-specified empty PYTORCH_CUDA_ALLOC_CONF is preserved.
        selected_user = {
            "environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm86", "PYTORCH_CUDA_ALLOC_CONF": ""},
            "conditional_adapter": False,
        }
        with patch.object(serve, "IS_WINDOWS", False):
            prep_user = serve.prepare_command(args, selected_user, family=family)
            self.assertEqual(prep_user["environment"]["PYTORCH_CUDA_ALLOC_CONF"], "")


if __name__ == "__main__":
    unittest.main()
