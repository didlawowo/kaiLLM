# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the expert-grouped ITQ MoE GEMV choice on sm86 (KAILLM_QWEN4_MOE_GROUPED)."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(ROOT), str(RUNTIME), str(RUNTIME / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)

import vllm_gguf_plugin.qwen4 as qwen4_pkg  # noqa: E402
from vllm_gguf_plugin.qwen4 import moe_grouped as mg  # noqa: E402
from vllm_gguf_plugin.qwen4 import runtime_patches as rp  # noqa: E402

CFG = mg.GroupedConfig()


class ModeTest(unittest.TestCase):
    def test_default_is_off(self):
        self.assertEqual(mg.parse_mode({}), mg.OFF)

    def test_known_values(self):
        for raw, mode in (("auto", mg.AUTO), ("ON", mg.ON), (" off ", mg.OFF), ("1", mg.ON), ("0", mg.OFF)):
            self.assertEqual(mg.parse_mode({mg.MODE_ENV: raw}), mode)

    def test_unknown_value_stays_off_with_a_warning(self):
        with self.assertLogs(mg.logger, level="WARNING"):
            self.assertEqual(mg.parse_mode({mg.MODE_ENV: "always"}), mg.OFF)

    def test_auto_only_on_sm86(self):
        self.assertTrue(mg.device_enabled(mg.AUTO, (8, 6)))
        for cap in ((8, 0), (8, 9), (12, 0), (7, 5), None):
            self.assertFalse(mg.device_enabled(mg.AUTO, cap))

    def test_on_and_off_ignore_the_card(self):
        self.assertTrue(mg.device_enabled(mg.ON, (12, 0)))
        self.assertFalse(mg.device_enabled(mg.OFF, (8, 6)))


class ConfigTest(unittest.TestCase):
    def test_defaults(self):
        cfg = mg.GroupedConfig.from_env({})
        self.assertEqual((cfg.min_r, cfg.max_r, cfg.bm8_min_r), (33, 255, 128))

    def test_overrides(self):
        env = {mg.MIN_R_ENV: "16", mg.MAX_R_ENV: "512", mg.BM8_MIN_R_ENV: "64"}
        cfg = mg.GroupedConfig.from_env(env)
        self.assertEqual((cfg.min_r, cfg.max_r, cfg.bm8_min_r), (16, 512, 64))

    def test_bad_values_are_refused(self):
        with self.assertRaisesRegex(ValueError, mg.MIN_R_ENV):
            mg.GroupedConfig.from_env({mg.MIN_R_ENV: "lots"})
        with self.assertRaisesRegex(ValueError, mg.MAX_R_ENV):
            mg.GroupedConfig.from_env({mg.MAX_R_ENV: "0"})
        with self.assertRaisesRegex(ValueError, mg.MIN_R_ENV):
            mg.GroupedConfig.from_env({mg.MIN_R_ENV: "300", mg.MAX_R_ENV: "200"})


class SelectKernelTest(unittest.TestCase):
    # Qwen4-35B-A3B: gate_up m=1024 n=2048, down m=2048 n=512, E=256.
    def test_range_bounds(self):
        self.assertIsNone(mg.select_kernel(32, 256, 1024, 2048, CFG))
        self.assertEqual(mg.select_kernel(33, 256, 1024, 2048, CFG), mg.KERNEL_BM4)
        self.assertEqual(mg.select_kernel(127, 256, 2048, 512, CFG), mg.KERNEL_BM4)
        self.assertEqual(mg.select_kernel(128, 256, 2048, 512, CFG), mg.KERNEL_BM8)
        self.assertEqual(mg.select_kernel(255, 256, 2048, 512, CFG), mg.KERNEL_BM8)
        self.assertIsNone(mg.select_kernel(256, 256, 2048, 512, CFG))

    def test_unaligned_shapes_keep_the_current_dispatch(self):
        self.assertIsNone(mg.select_kernel(64, 256, 1000, 2048, CFG))
        self.assertIsNone(mg.select_kernel(64, 256, 1024, 2040, CFG))
        self.assertIsNone(mg.select_kernel(64, 256, 0, 2048, CFG))

    def test_too_many_experts_for_the_one_block_sort(self):
        self.assertIsNone(mg.select_kernel(64, 257, 1024, 2048, CFG))
        self.assertIsNone(mg.select_kernel(64, 0, 1024, 2048, CFG))

    def test_bm_of(self):
        self.assertEqual(mg.bm_of(mg.KERNEL_BM4), 4)
        self.assertEqual(mg.bm_of(mg.KERNEL_BM8), 8)
        with self.assertRaises(ValueError):
            mg.bm_of("bm16")


class ReferenceTilesTest(unittest.TestCase):
    def _check_cover(self, ids, E, bm):
        perm, tiles = mg.reference_tiles(ids, E, bm)
        valid = [i for i, e in enumerate(ids) if 0 <= e < E]
        self.assertEqual(sorted(perm), valid)
        self.assertLessEqual(len(tiles), mg.max_tiles(len(ids), E, bm))
        covered = []
        for r0, r1, e in tiles:
            self.assertTrue(1 <= r1 - r0 <= bm)
            for pos in range(r0, r1):
                self.assertEqual(ids[perm[pos]], e)
                covered.append(pos)
        self.assertEqual(covered, list(range(len(perm))))
        return perm, tiles

    def test_identical_routes_share_tiles(self):
        _perm, tiles = self._check_cover([7] * 10, 256, 4)
        self.assertEqual(tiles, [(0, 4, 7), (4, 8, 7), (8, 10, 7)])

    def test_disjoint_routes_get_one_tile_each(self):
        ids = list(range(40))
        _, tiles = self._check_cover(ids, 256, 8)
        self.assertEqual(len(tiles), 40)

    def test_unbalanced_and_unaligned(self):
        rng = random.Random(0)
        for R in (33, 47, 100, 255):
            ids = [0] * (R // 2) + [rng.randrange(256) for _ in range(R - R // 2)]
            for bm in (4, 8):
                self._check_cover(ids, 256, bm)

    def test_empty_and_invalid_ids_are_left_out(self):
        perm, tiles = self._check_cover([-1, 3, 300, 3, -5], 256, 4)
        self.assertEqual(perm, [1, 3])
        self.assertEqual(tiles, [(0, 2, 3)])

    def test_no_valid_route(self):
        self.assertEqual(mg.reference_tiles([-1, -1], 16, 4), ([], []))

    def test_route_sharing(self):
        stats = mg.route_sharing([1, 1, 1, 2, -1], 4)
        self.assertEqual(stats["experts"], 2.0)
        self.assertEqual(stats["routes_per_expert"], 2.0)
        self.assertEqual(stats["max_routes_per_expert"], 3.0)


class HookTest(unittest.TestCase):
    """The hook against a stand-in for qwen4/moe.py (the real one needs CUDA and Triton)."""

    def setUp(self):
        self.orig_calls = []
        self.grouped_calls = []
        fake = ModuleType("vllm_gguf_plugin.qwen4.moe")

        def fake_orig(st, xq, xs, rows_act, ids32, R, act_div, dev, stream):
            self.orig_calls.append(R)
            return "orig"

        def fake_grouped(st, xq, xs, rows_act, ids32, R, act_div, dev, stream, bm):
            self.grouped_calls.append((R, bm))
            return "grouped"

        fake._qwen4_itq_gemv = fake_orig
        fake._qwen4_itq_gemv_grouped = fake_grouped
        self.moe = fake
        self._patches = [
            patch.dict(sys.modules, {"vllm_gguf_plugin.qwen4.moe": fake}),
            patch.object(qwen4_pkg, "moe", fake, create=True),
        ]
        for p in self._patches:
            p.start()
        self.st = SimpleNamespace(E=256, m=1024, n=2048)

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()

    def _call(self, R):
        return self.moe._qwen4_itq_gemv(self.st, None, None, 1, None, R, 8, "cuda:0", 0)

    def test_off_installs_nothing(self):
        before = self.moe._qwen4_itq_gemv
        self.assertFalse(rp._patch_moe_grouped({}))
        self.assertIs(self.moe._qwen4_itq_gemv, before)
        self.assertFalse(hasattr(self.moe, "_kaillm_moe_grouped_patched"))

    def test_auto_on_sm86_groups_only_the_range(self):
        with patch.object(rp, "_device_capability", return_value=(8, 6)):
            self.assertTrue(rp._patch_moe_grouped({mg.MODE_ENV: "auto"}))
            self.assertEqual([self._call(R) for R in (8, 32, 64, 200, 512)],
                             ["orig", "orig", "grouped", "grouped", "orig"])
        self.assertEqual(self.grouped_calls, [(64, 4), (200, 8)])
        self.assertEqual(self.orig_calls, [8, 32, 512])

    def test_auto_elsewhere_keeps_the_current_dispatch(self):
        with patch.object(rp, "_device_capability", return_value=(12, 0)):
            rp._patch_moe_grouped({mg.MODE_ENV: "auto"})
            self.assertEqual(self._call(64), "orig")
        self.assertEqual(self.grouped_calls, [])

    def test_unaligned_stage_keeps_the_current_dispatch(self):
        self.st = SimpleNamespace(E=256, m=1000, n=2048)
        with patch.object(rp, "_device_capability", return_value=(8, 6)):
            rp._patch_moe_grouped({mg.MODE_ENV: "on"})
            self.assertEqual(self._call(64), "orig")

    def test_install_is_idempotent(self):
        with patch.object(rp, "_device_capability", return_value=(8, 6)):
            rp._patch_moe_grouped({mg.MODE_ENV: "on"})
            wrapped = self.moe._qwen4_itq_gemv
            rp._patch_moe_grouped({mg.MODE_ENV: "on"})
            self.assertIs(self.moe._qwen4_itq_gemv, wrapped)

    def test_failure_falls_back_once_and_logs(self):
        def broken(*args, **kwargs):
            self.grouped_calls.append("broken")
            raise RuntimeError("gemv_grouped failed: 1")

        self.moe._qwen4_itq_gemv_grouped = broken
        with patch.object(rp, "_device_capability", return_value=(8, 6)):
            rp._patch_moe_grouped({mg.MODE_ENV: "on"})
            with self.assertLogs(rp.logger, level="ERROR"):
                self.assertEqual(self._call(64), "orig")
            self.assertEqual(self._call(64), "orig")
        self.assertEqual(self.grouped_calls, ["broken"])
        self.assertEqual(self.orig_calls, [64, 64])

    def test_bad_setting_is_refused_at_install(self):
        with self.assertRaisesRegex(ValueError, mg.MIN_R_ENV):
            rp._patch_moe_grouped({mg.MODE_ENV: "on", mg.MIN_R_ENV: "x"})


if __name__ == "__main__":
    unittest.main()
