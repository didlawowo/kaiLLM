# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the measured sm86 QSA tile overrides (KAILLM_QWEN4_QSA_TILES)."""

from __future__ import annotations

import collections
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(ROOT), str(RUNTIME), str(RUNTIME / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)

from vllm_gguf_plugin.qwen4 import qsa_tiles_sm86 as qt  # noqa: E402
from vllm_gguf_plugin.qwen4 import runtime_patches as rp  # noqa: E402

Tiles = collections.namedtuple("Tiles", "BLOCK_N num_warps NUM_SPLITS")


def entry(match, overrides):
    return {"match": match, "set": overrides}


class ModeTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(qt.parse_mode({}), qt.OFF)
        self.assertEqual(qt.parse_mode({qt.MODE_ENV: "Auto"}), qt.AUTO)
        self.assertEqual(qt.parse_mode({qt.MODE_ENV: "1"}), qt.ON)
        with self.assertLogs(qt.logger, level="WARNING"):
            self.assertEqual(qt.parse_mode({qt.MODE_ENV: "fast"}), qt.OFF)

    def test_device_gate(self):
        self.assertTrue(qt.device_enabled(qt.AUTO, (8, 6)))
        self.assertFalse(qt.device_enabled(qt.AUTO, (8, 9)))
        self.assertFalse(qt.device_enabled(qt.AUTO, None))
        self.assertTrue(qt.device_enabled(qt.ON, (12, 0)))
        self.assertFalse(qt.device_enabled(qt.OFF, (8, 6)))


class TableTest(unittest.TestCase):
    def test_round_trip(self):
        data = qt.table_json([entry({"head_dim": 256, "kv": "fp8"}, {"BLOCK_N": 64})], "RTX 3090", (8, 6))
        self.assertEqual(qt.parse_table(json.loads(json.dumps(data))), data["entries"])

    def test_invalid_files_are_refused(self):
        for bad in ({"version": 2, "entries": []}, {"version": 1}, {"version": 1, "entries": [1]},
                    {"version": 1, "entries": [entry({}, {"BLOCK_N": 64})]},
                    {"version": 1, "entries": [entry({"a": 1}, {})]},
                    {"version": 1, "entries": [entry({"a": 1}, {"BLOCK_N": 0})]},
                    {"version": 1, "entries": [entry({"a": 1}, {"BLOCK_N": True})]},
                    {"version": 1, "entries": [entry({"a": 1}, {"BLOCK_N": "64"})]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                qt.parse_table(bad)

    def test_match_is_exact_and_ordered(self):
        entries = qt.parse_table({"version": 1, "entries": [
            entry({"head_dim": 256, "dtype": "torch.uint8"}, {"BLOCK_N": 64}),
            entry({"head_dim": 256}, {"BLOCK_N": 32}),
        ]})
        self.assertEqual(qt.match_entry({"head_dim": 256, "dtype": "torch.uint8"}, entries)["set"], {"BLOCK_N": 64})
        self.assertEqual(qt.match_entry({"head_dim": 256, "dtype": "torch.bfloat16"}, entries)["set"], {"BLOCK_N": 32})
        self.assertIsNone(qt.match_entry({"head_dim": 128}, entries))
        self.assertIsNone(qt.match_entry({}, entries))


class OverrideTest(unittest.TestCase):
    def test_dict_and_namedtuple(self):
        base = {"BLOCK_N": 128, "num_warps": 4}
        self.assertEqual(qt.apply_overrides(base, {"BLOCK_N": 64}), {"BLOCK_N": 64, "num_warps": 4})
        self.assertEqual(base["BLOCK_N"], 128)
        self.assertEqual(qt.apply_overrides(Tiles(128, 4, 1), {"NUM_SPLITS": 4}), Tiles(128, 4, 4))

    def test_unknown_shapes_and_keys_are_refused(self):
        with self.assertRaises(TypeError):
            qt.apply_overrides((128, 4), {"BLOCK_N": 64})
        with self.assertRaises(KeyError):
            qt.apply_overrides({"BLOCK_N": 128}, {"BLOCK_M": 64})

    def test_scalar_arguments(self):
        class FakeDtype:
            def __str__(self):
                return "torch.uint8"

        FakeDtype.__name__ = "dtype"
        out = qt.scalar_arguments({"n": 3, "flag": True, "kv": FakeDtype(), "q": object(), "s": "x"})
        self.assertEqual(out, {"n": 3, "flag": True, "kv": "torch.uint8", "s": "x"})


class GroupChoiceTest(unittest.TestCase):
    A = (("BLOCK_N", 64),)
    B = (("BLOCK_N", 32),)

    def test_tiles_must_win_or_tie_everywhere(self):
        scenarios = [{"t_base": 100.0, "times": {self.A: 50.0, self.B: 90.0}},
                     {"t_base": 100.0, "times": {self.A: 120.0, self.B: 95.0}}]
        self.assertEqual(qt.choose_group_tiles(scenarios, 1.05), {"BLOCK_N": 32})

    def test_upstream_kept_without_gain_or_missing_runs(self):
        self.assertIsNone(qt.choose_group_tiles([{"t_base": 100.0, "times": {self.A: 99.0}}], 1.05))
        scenarios = [{"t_base": 100.0, "times": {self.A: 50.0}}, {"t_base": 100.0, "times": {self.B: 50.0}}]
        self.assertIsNone(qt.choose_group_tiles(scenarios, 1.05))
        self.assertIsNone(qt.choose_group_tiles([], 1.05))


class HookTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name, "tiles.json")
        self.path.write_text(json.dumps(qt.table_json(
            [entry({"head_dim": 256, "prefill": False}, {"BLOCK_N": 64, "num_warps": 2})], "3090", (8, 6))))
        self.calls = []
        ops = ModuleType("vllm.models.qwen4_exp.nvidia.ops.qsa")

        def _select_config(head_dim, num_rows, prefill=False):
            self.calls.append((head_dim, num_rows, prefill))
            return {"BLOCK_N": 128, "num_warps": 4}

        ops._select_config = _select_config
        self.ops = ops
        self.env = {qt.MODE_ENV: "auto", qt.FILE_ENV: str(self.path)}
        self._patches = [
            patch.object(rp, "_device_capability", return_value=(8, 6)),
            patch.object(rp.torch.cuda, "is_available", return_value=True),
            patch.object(rp.torch.cuda, "current_device", return_value=0),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        self.tmp.cleanup()

    def test_off_and_missing_file_install_nothing(self):
        orig = self.ops._select_config
        self.assertFalse(rp._patch_qsa_tiles_sm86({}, self.ops))
        self.assertFalse(rp._patch_qsa_tiles_sm86({qt.MODE_ENV: "auto"}, self.ops))
        self.path.write_text("{not json")
        with self.assertLogs(rp.logger, level="ERROR"):
            self.assertFalse(rp._patch_qsa_tiles_sm86(self.env, self.ops))
        self.assertIs(self.ops._select_config, orig)

    def test_matching_call_gets_the_measured_tiles(self):
        self.assertTrue(rp._patch_qsa_tiles_sm86(self.env, self.ops))
        self.assertTrue(rp._patch_qsa_tiles_sm86(self.env, self.ops))  # idempotent
        self.assertEqual(self.ops._select_config(256, 7), {"BLOCK_N": 64, "num_warps": 2})
        self.assertEqual(self.ops._select_config(256, 7, prefill=True), {"BLOCK_N": 128, "num_warps": 4})
        self.assertEqual(self.ops._select_config(128, 7), {"BLOCK_N": 128, "num_warps": 4})
        self.assertEqual(len(self.calls), 3)

    def test_other_cards_keep_upstream_in_auto(self):
        with patch.object(rp, "_device_capability", return_value=(8, 9)):
            rp._patch_qsa_tiles_sm86(self.env, self.ops)
            self.assertEqual(self.ops._select_config(256, 7), {"BLOCK_N": 128, "num_warps": 4})

    def test_key_absent_from_upstream_keeps_upstream(self):
        self.path.write_text(json.dumps(qt.table_json(
            [entry({"head_dim": 256}, {"SPLITS": 4})], "3090", (8, 6))))
        rp._patch_qsa_tiles_sm86(self.env, self.ops)
        with self.assertLogs(rp.logger, level="WARNING"):
            self.assertEqual(self.ops._select_config(256, 7), {"BLOCK_N": 128, "num_warps": 4})

    def test_failure_returns_upstream_for_the_process(self):
        rp._patch_qsa_tiles_sm86(self.env, self.ops)
        with patch.object(qt, "match_entry", side_effect=RuntimeError("boom")), \
                self.assertLogs(rp.logger, level="ERROR"):
            self.assertEqual(self.ops._select_config(256, 7), {"BLOCK_N": 128, "num_warps": 4})
        self.assertEqual(self.ops._select_config(256, 7), {"BLOCK_N": 128, "num_warps": 4})

    def test_modules_holding_the_function_are_rebound(self):
        orig = self.ops._select_config
        caller = ModuleType("vllm.models.qwen4_exp.nvidia.qsa_caller")
        caller._select_config = orig
        with patch.dict(sys.modules, {caller.__name__: caller}):
            rp._patch_qsa_tiles_sm86(self.env, self.ops)
        self.assertIs(caller._select_config, self.ops._select_config)
        self.assertIsNot(caller._select_config, orig)


if __name__ == "__main__":
    unittest.main()
