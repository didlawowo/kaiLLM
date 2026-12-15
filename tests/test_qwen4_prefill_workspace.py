# SPDX-License-Identifier: Apache-2.0
"""Tests de `prefill_workspace` sans dépendance à torch, numpy ou vLLM."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runtime-source"))

from vllm_gguf_plugin.qwen4 import prefill_workspace as pw


class FakeOOM(Exception):
    """Exception locale simulant une erreur de mémoire CUDA."""


class TestPrefillWorkspace(unittest.TestCase):
    def test_mode_auto_passe_du_premier_coup(self):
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

    def test_mode_auto_oom_puis_succes_avec_meme_budget(self):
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

    def test_mode_auto_repli_jusqua_128_mib(self):
        budgets = []

        def call(budget_mib):
            budgets.append(budget_mib)
            if budget_mib is None or budget_mib == 256:
                raise FakeOOM
            return "ok"

        def empty_cache():
            pass

        guard = pw.PrefillWorkspaceGuard(
            pw.AUTO,
            512,
            64,
            empty_cache=empty_cache,
            oom_types=(FakeOOM,),
        )

        result = guard.run(call)

        self.assertEqual(result, "ok")
        self.assertEqual(budgets, [None, None, 256, 128])
        self.assertEqual(guard.budget_mib, 128)
        self.assertEqual(guard.recoveries, 1)

    def test_repli_collant_apres_128_mib(self):
        budgets = []

        def call(budget_mib):
            budgets.append(budget_mib)
            if budget_mib is None or budget_mib == 256:
                raise FakeOOM
            return "ok"

        def empty_cache():
            pass

        guard = pw.PrefillWorkspaceGuard(
            pw.AUTO,
            512,
            64,
            empty_cache=empty_cache,
            oom_types=(FakeOOM,),
        )

        guard.run(call)
        budgets.clear()

        guard.run(call)

        self.assertEqual(budgets, [128])
        self.assertEqual(guard.budget_mib, 128)
        self.assertEqual(guard.recoveries, 1)

    def test_tout_echoue_jusqua_minimum_64_mib(self):
        budgets = []

        def call(budget_mib):
            budgets.append(budget_mib)
            raise FakeOOM

        def empty_cache():
            pass

        guard = pw.PrefillWorkspaceGuard(
            pw.AUTO,
            512,
            64,
            empty_cache=empty_cache,
            oom_types=(FakeOOM,),
        )

        with self.assertRaises(FakeOOM):
            guard.run(call)

        self.assertEqual(budgets[-1], 64)

    def test_exception_non_oom_se_propage_sans_reessai(self):
        budgets = []
        empty_cache_calls = 0

        def call(budget_mib):
            budgets.append(budget_mib)
            raise ValueError("erreur non OOM")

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

    def test_oom_pendant_capture_de_graphe_n_est_pas_reprise(self):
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

    def test_mode_strict_propage_oom_apres_un_seul_appel(self):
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

    def test_mode_off_utilise_directement_le_minimum(self):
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

    def test_prefill_workspace_mode_normalise_et_refuse_inconnu(self):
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

    def test_minimum_budget_mib_defaut_et_refus(self):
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
        self.assertEqual(
            list(pw.fallback_budgets_mib(512, 64)),
            [256, 128, 64],
        )
        self.assertEqual(
            list(pw.fallback_budgets_mib(100, 64)),
            [64],
        )

    def test_set_default_allocator_conf(self):
        env = {}
        self.assertTrue(pw.set_default_allocator_conf(env))
        self.assertEqual(
            env,
            {pw.ALLOC_CONF_ENV_VARS[1]: pw.DEFAULT_ALLOC_CONF},
        )

        env = {pw.ALLOC_CONF_ENV_VARS[1]: ""}
        self.assertFalse(pw.set_default_allocator_conf(env))
        self.assertEqual(env, {pw.ALLOC_CONF_ENV_VARS[1]: ""})

        env = {pw.ALLOC_CONF_ENV_VARS[0]: "expandable_segments:False"}
        self.assertFalse(pw.set_default_allocator_conf(env))
        self.assertEqual(env, {pw.ALLOC_CONF_ENV_VARS[0]: "expandable_segments:False"})

    def test_constructeur_refuse_mode_inconnu(self):
        with self.assertRaises(ValueError) as cm:
            pw.PrefillWorkspaceGuard(
                "piecewise",
                512,
                64,
                empty_cache=lambda: None,
                oom_types=(FakeOOM,),
            )

        self.assertIn(pw.PREFILL_WORKSPACE_ENV, str(cm.exception))

    def test_budget_stock_absent_prend_la_valeur_de_repli(self):
        from types import SimpleNamespace

        # Une release qui renomme la variable ne doit pas empecher le serveur de demarrer.
        self.assertEqual(pw.stock_budget_mib(SimpleNamespace()), pw.DEFAULT_STOCK_MIB)

        present = SimpleNamespace(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=768)
        self.assertEqual(pw.stock_budget_mib(present), 768)

        illisible = SimpleNamespace(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="beaucoup")
        self.assertEqual(pw.stock_budget_mib(illisible), pw.DEFAULT_STOCK_MIB)

    def test_hook_de_repli_appele_une_fois_par_repli(self):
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
                    raise FakeOOM("plein")
                return "ok"

            self.assertEqual(guard.run(call), "ok")
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0][0], 128)
        finally:
            pw.set_recovery_hook(None)

    def test_hook_en_erreur_ne_casse_pas_le_prefill(self):
        def hook(budget_mib, how):
            raise RuntimeError("metrique indisponible")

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
                    raise FakeOOM("plein")
                return "ok"

            self.assertEqual(guard.run(call), "ok")
            self.assertEqual(guard.recoveries, 1)
        finally:
            pw.set_recovery_hook(None)

    def test_hook_absent_ne_change_rien(self):
        pw.set_recovery_hook(None)
        guard = pw.PrefillWorkspaceGuard(
            pw.AUTO,
            512,
            64,
            empty_cache=lambda: None,
            oom_types=(FakeOOM,),
        )

        def call(budget_mib):
            if budget_mib is None:
                raise FakeOOM("plein")
            return "ok"

        self.assertEqual(guard.run(call), "ok")
        self.assertEqual(guard.recoveries, 1)

    def test_repli_collant_redescend_si_le_budget_memorise_echoue(self):
        # Un budget de repli memorise qui echoue encore doit redescendre, pas remonter au stock.
        guard = pw.PrefillWorkspaceGuard(
            pw.AUTO,
            512,
            64,
            empty_cache=lambda: None,
            oom_types=(FakeOOM,),
        )
        premiers = []

        def premier_appel(budget_mib):
            premiers.append(budget_mib)
            if budget_mib is None or budget_mib > 128:
                raise FakeOOM("plein")
            return "ok"

        self.assertEqual(guard.run(premier_appel), "ok")
        self.assertEqual(guard.budget_mib, 128)
        self.assertEqual(premiers, [None, None, 256, 128])

        seconds = []

        def second_appel(budget_mib):
            seconds.append(budget_mib)
            if budget_mib is None or budget_mib > 64:
                raise FakeOOM("plein")
            return "ok"

        self.assertEqual(guard.run(second_appel), "ok")
        self.assertEqual(guard.budget_mib, 64)
        self.assertEqual(seconds, [128, 64])

    def test_install_des_metriques_est_idempotent(self):
        from vllm_gguf_plugin.qwen4 import prefill_metrics

        # Sans prometheus_client (banc CPU) l'installation ne fait rien et rend False ;
        # avec lui, le second appel ne doit pas lever (metrique deja enregistree).
        first = prefill_metrics.install()
        self.assertEqual(prefill_metrics.install(), first)
        self.assertIn(prefill_metrics.RECOVERIES_METRIC, "kaillm_qwen4_prefill_workspace_recoveries_total")


if __name__ == "__main__":
    unittest.main()
