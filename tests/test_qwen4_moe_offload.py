# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the Qwen4 expert activation profile and VRAM/host placement (KAILLM_QWEN4_MOE_OFFLOAD)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(ROOT), str(RUNTIME), str(RUNTIME / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)

import vllm_gguf_plugin.qwen4 as qwen4_pkg  # noqa: E402
from vllm_gguf_plugin.qwen4 import moe_offload as mo  # noqa: E402
from vllm_gguf_plugin.qwen4 import runtime_patches as rp  # noqa: E402

GIB = mo.GIB


def fake_stage(sizes):
    starts, pos = [], 0
    for n in sizes:
        starts.append(pos)
        pos += n
    return SimpleNamespace(word_off_host=starts, words=SimpleNamespace(numel=lambda: pos), E=len(sizes))


class SettingsTest(unittest.TestCase):
    def test_defaults_are_inactive(self):
        s = mo.OffloadSettings.from_env({})
        self.assertEqual(s.mode, mo.OFF)
        self.assertFalse(s.active)
        self.assertEqual((s.coverage, s.prefill_weight, s.host_reserve_bytes), (0.95, 0.0, 8 * GIB))

    def test_profile_out_alone_activates_counting(self):
        s = mo.OffloadSettings.from_env({mo.PROFILE_OUT_ENV: "/tmp/p.json"})
        self.assertTrue(s.active)
        self.assertEqual(s.mode, mo.OFF)

    def test_unknown_mode_stays_off(self):
        with self.assertLogs(mo.logger, level="WARNING"):
            self.assertEqual(mo.parse_mode({mo.MODE_ENV: "maybe"}), mo.OFF)
        self.assertEqual(mo.parse_mode({mo.MODE_ENV: "AUTO"}), mo.AUTO)

    def test_bad_numbers_are_refused(self):
        with self.assertRaisesRegex(ValueError, mo.COVERAGE_ENV):
            mo.OffloadSettings.from_env({mo.COVERAGE_ENV: "0.1"})
        with self.assertRaisesRegex(ValueError, mo.HOST_RESERVE_ENV):
            mo.OffloadSettings.from_env({mo.HOST_RESERVE_ENV: "lots"})


class ProfileFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "profile.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip(self):
        counts = [[[1, 2, 3], [4, 5, 6]], [[0, 0, 1], [1, 0, 0]]]
        mo.save_profile(self.path, {mo.profile_key(2): counts}, 3)
        self.assertEqual(mo.load_profile(self.path, 2, 3), counts)
        self.assertFalse(self.path.with_name("profile.json.tmp").exists())

    def test_mismatches_are_refused(self):
        counts = [[[1, 2, 3]], [[0, 0, 0]]]
        mo.save_profile(self.path, {mo.profile_key(1): counts}, 3)
        with self.assertRaisesRegex(ValueError, "experts"):
            mo.load_profile(self.path, 1, 4)
        with self.assertRaisesRegex(ValueError, "L40"):
            mo.load_profile(self.path, 40, 3)
        data = json.loads(self.path.read_text())
        data["models"]["L1"][0][0] = [1, -2, 3]
        self.path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, ">= 0"):
            mo.load_profile(self.path, 1, 3)
        data["version"] = 99
        self.path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "version"):
            mo.load_profile(self.path, 1, 3)


class HotExpertsTest(unittest.TestCase):
    def test_coverage(self):
        scores = [500, 300, 150, 40, 10, 0]
        self.assertEqual(mo.hot_experts(scores, 0.95, 1), [0, 1, 2])
        self.assertEqual(mo.hot_experts(scores, 0.80, 1), [0, 1])
        self.assertEqual(mo.hot_experts(scores, 1.0, 1), list(range(6)))

    def test_too_few_routes_keeps_everything(self):
        self.assertEqual(mo.hot_experts([5, 0, 0, 0], 0.5, 1000), [0, 1, 2, 3])

    def test_ties_are_deterministic(self):
        self.assertEqual(mo.hot_experts([10, 10, 10, 10], 0.5, 1), [0, 1])

    def test_prefill_weight(self):
        profile = [[[10, 0]], [[0, 100]]]
        self.assertEqual(mo.layer_scores(profile, 0, 0.0), [10.0, 0.0])
        self.assertEqual(mo.layer_scores(profile, 0, 0.5), [10.0, 50.0])


class SplitLayoutTest(unittest.TestCase):
    def test_offsets_point_at_the_same_bytes(self):
        sizes = [5, 0, 7, 3, 9]
        st = fake_stage(sizes)
        W = sum(sizes)
        src = np.arange(1000, 1000 + W, dtype=np.int64)
        hot = [0, 3]
        layout = mo.split_layout(st.word_off_host, W, hot)
        self.assertEqual((layout.hot_words, layout.cold_words), (8, 16))
        # flat "address space" of words: hot buffer at word 100, cold buffer at word 20 (below it)
        space = np.zeros(400, dtype=np.int64)
        hot_base, cold_base = 100, 20
        for _e, s, n, d in layout.hot:
            space[hot_base + d:hot_base + d + n] = src[s:s + n]
        for _e, s, n, d in layout.cold:
            space[cold_base + d:cold_base + d + n] = src[s:s + n]
        offs = mo.offsets_after_split(layout, 4 * hot_base, 4 * cold_base)
        self.assertLess(offs[2], 0)
        ranges = mo.expert_ranges(st.word_off_host, W)
        for e, (s, end) in enumerate(ranges):
            got = space[hot_base + offs[e]:hot_base + offs[e] + (end - s)]
            np.testing.assert_array_equal(got, src[s:end])

    def test_bad_offsets_are_refused(self):
        with self.assertRaises(ValueError):
            mo.expert_ranges([0, 10, 5], 20)
        with self.assertRaises(ValueError):
            mo.expert_ranges([0, 30], 20)
        layout = mo.split_layout([0, 4], 8, [0])
        with self.assertRaisesRegex(ValueError, "aligned"):
            mo.offsets_after_split(layout, 2, 8)


class MemoryTest(unittest.TestCase):
    def _cgroup(self, files):
        tmp = tempfile.TemporaryDirectory()
        for name, value in files.items():
            p = Path(tmp.name, name)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(value)
        return tmp

    def test_cgroup_v2(self):
        with self._cgroup({"memory.max": "1000\n", "memory.current": "400\n"}) as root:
            self.assertEqual(mo.read_cgroup_headroom(root), 600)
        with self._cgroup({"memory.max": "max\n", "memory.current": "400\n"}) as root:
            self.assertIsNone(mo.read_cgroup_headroom(root))

    def test_cgroup_v1_and_missing(self):
        files = {"memory/memory.limit_in_bytes": str(1 << 62), "memory/memory.usage_in_bytes": "5"}
        with self._cgroup(files) as root:
            self.assertIsNone(mo.read_cgroup_headroom(root))
        with self._cgroup({}) as root:
            self.assertIsNone(mo.read_cgroup_headroom(root))

    def test_host_room_takes_the_tighter_limit(self):
        self.assertEqual(mo.host_room(10 * GIB, 4 * GIB), 4 * GIB)
        self.assertEqual(mo.host_room(10 * GIB, None), 10 * GIB)
        self.assertEqual(mo.host_room(0, 3 * GIB), 3 * GIB)
        self.assertEqual(mo.host_room(0, None), 0)

    def test_fits(self):
        self.assertTrue(mo.host_fits(2 * GIB, 10 * GIB, 8 * GIB))
        self.assertFalse(mo.host_fits(3 * GIB, 10 * GIB, 8 * GIB))
        self.assertTrue(mo.vram_fits(100, 400, 300))
        self.assertFalse(mo.vram_fits(101, 400, 300))


class PlanTest(unittest.TestCase):
    def setUp(self):
        # 2 layers, 4 experts of 1000/2000 words (gate_up/down); layer 1 never counted.
        self.stages = [[fake_stage([1000] * 4), fake_stage([2000] * 4)],
                       [fake_stage([1000] * 4), fake_stage([2000] * 4)]]
        self.profile = [[[9000, 900, 90, 10], [0, 0, 0, 0]], [[0] * 4, [0] * 4]]
        self.settings = mo.OffloadSettings(mode=mo.AUTO, coverage=0.95, min_routes=100)

    def test_plan(self):
        plans, cold, pcie = mo.plan_placement(self.stages, self.profile, self.settings, top_k=2)
        self.assertEqual(len(plans), 4)
        self.assertEqual(plans[0][2], [0, 1])
        self.assertEqual(plans[2][2], [0, 1, 2, 3])
        self.assertEqual(cold, 2 * 4 * 3000)
        tokens = 10000 / 2
        self.assertAlmostEqual(pcie, (90 + 10) * 4 * 3000 / tokens)

    def test_refused_without_host_room(self):
        summary = mo.apply_placement(self.stages, self.profile, self.settings, 1 * GIB, None, 2)
        self.assertEqual(summary["refused"], "host memory")
        self.assertEqual(summary["freed_bytes"], 0)

    def test_nothing_to_move(self):
        settings = mo.OffloadSettings(mode=mo.ON, coverage=1.0)
        summary = mo.apply_placement(self.stages, self.profile, settings, 0, None, 2)
        self.assertEqual(summary["planned_cold_bytes"], 0)
        self.assertNotIn("refused", summary)


class ProfilerCountTest(unittest.TestCase):
    def test_skipped_routes_land_in_the_spare_bin(self):
        import torch

        prof = object.__new__(mo.ActivationProfiler)
        prof.E = 4
        prof.counts = torch.zeros((2, 3, 5), dtype=torch.int64)
        prof.count(1, mo.DECODE, torch.tensor([[0, 3], [-1, 3], [7, 2]], dtype=torch.int32))
        self.assertEqual(prof.counts[mo.DECODE, 1].tolist(), [1, 0, 1, 2, 2])
        self.assertEqual(int(prof.counts[mo.PREFILL].sum()), 0)

    def test_profile_period_has_a_floor(self):
        with self.assertRaisesRegex(ValueError, mo.PROFILE_EVERY_ENV):
            mo.OffloadSettings.from_env({mo.PROFILE_EVERY_ENV: "10"})


class HookTest(unittest.TestCase):
    """The hook against a stand-in for qwen4/moe.py (the real one needs CUDA and Triton)."""

    def setUp(self):
        self.loaded = []
        fake = ModuleType("vllm_gguf_plugin.qwen4.moe")

        class Qwen4ITQExperts:
            pass

        def load(model, device):
            self.loaded.append(device)
            return 2, 0

        fake.Qwen4ITQExperts = Qwen4ITQExperts
        fake.load_qwen4_itq_and_comp = load
        fake.run_fused_qwen4_itq_pair = lambda *a: None
        self.moe = fake
        self._patches = [
            patch.dict(sys.modules, {"vllm_gguf_plugin.qwen4.moe": fake}),
            patch.object(qwen4_pkg, "moe", fake, create=True),
        ]
        for p in self._patches:
            p.start()
        ex = Qwen4ITQExperts()
        ex.itq_gate_up, ex.itq_down, ex.top_k = fake_stage([4] * 3), fake_stage([2] * 3), 2
        self.model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(experts=ex))]))

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()

    def test_off_installs_nothing(self):
        before = self.moe.load_qwen4_itq_and_comp
        self.assertFalse(rp._patch_moe_offload({}))
        self.assertIs(self.moe.load_qwen4_itq_and_comp, before)

    def test_on_without_profile_logs_an_error_and_keeps_the_load(self):
        self.assertTrue(rp._patch_moe_offload({mo.MODE_ENV: "on"}))
        with self.assertLogs(rp.logger, level="ERROR") as logs:
            self.assertEqual(self.moe.load_qwen4_itq_and_comp(self.model, "cuda:0"), (2, 0))
        self.assertIn(mo.PROFILE_IN_ENV, "\n".join(logs.output))
        self.assertEqual(self.loaded, ["cuda:0"])

    def test_unusable_profile_keeps_every_expert(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "p.json")
            mo.save_profile(path, {"L7": [[[0] * 3] * 7] * 2}, 3)
            rp._patch_moe_offload({mo.MODE_ENV: "auto", mo.PROFILE_IN_ENV: str(path)})
            with self.assertLogs(rp.logger, level="WARNING") as logs, \
                    patch.object(mo, "apply_placement") as apply:
                self.moe.load_qwen4_itq_and_comp(self.model, "cuda:0")
            apply.assert_not_called()
        self.assertIn("unusable", "\n".join(logs.output))

    def test_valid_profile_reaches_the_placement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "p.json")
            mo.save_profile(path, {"L1": [[[5, 3, 1]], [[0, 0, 0]]]}, 3)
            rp._patch_moe_offload({mo.MODE_ENV: "auto", mo.PROFILE_IN_ENV: str(path)})
            summary = {"planned_cold_bytes": 0, "freed_bytes": 0, "stages": 0, "host_room_bytes": 0,
                       "pcie_bytes_per_decode_token": 0.0}
            with patch.object(mo, "apply_placement", return_value=summary) as apply:
                self.moe.load_qwen4_itq_and_comp(self.model, "cuda:0")
        stages, profile = apply.call_args.args[0], apply.call_args.args[1]
        self.assertEqual(len(stages), 1)
        self.assertEqual(profile, [[[5, 3, 1]], [[0, 0, 0]]])
        self.assertEqual(apply.call_args.args[5], 2)

    def test_placement_failure_never_breaks_the_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "p.json")
            mo.save_profile(path, {"L1": [[[5, 3, 1]], [[0, 0, 0]]]}, 3)
            rp._patch_moe_offload({mo.MODE_ENV: "on", mo.PROFILE_IN_ENV: str(path)})
            with patch.object(mo, "apply_placement", side_effect=RuntimeError("boom")), \
                    self.assertLogs(rp.logger, level="ERROR"):
                self.assertEqual(self.moe.load_qwen4_itq_and_comp(self.model, "cuda:0"), (2, 0))


if __name__ == "__main__":
    unittest.main()
