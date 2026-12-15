# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the Qwen4-Exp MTP draft: expert placement and draft CUDA graph policy."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(ROOT), str(RUNTIME), str(RUNTIME / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)

from vllm_gguf_plugin.qwen4 import draft_graphs as dg  # noqa: E402
from vllm_gguf_plugin.qwen4 import runtime_patches as rp  # noqa: E402

MIB = 1 << 20


class DraftExpertPlacementTest(unittest.TestCase):
    def test_experts_stay_in_vram_when_they_fit(self):
        self.assertTrue(dg.mtp_keeps_experts_in_vram(2048 * MIB, 600 * MIB, {}))

    def test_margin_is_kept_for_the_load(self):
        self.assertFalse(dg.mtp_keeps_experts_in_vram(1000 * MIB, 600 * MIB, {}))
        env = {dg.MTP_EXPERT_MARGIN_ENV: "0"}
        self.assertTrue(dg.mtp_keeps_experts_in_vram(1000 * MIB, 600 * MIB, env))

    def test_old_placement_on_request(self):
        env = {dg.MTP_EXPERT_OFFLOAD_ENV: "1"}
        self.assertFalse(dg.mtp_keeps_experts_in_vram(64 << 30, 600 * MIB, env))

    def test_bad_margin_is_refused(self):
        with self.assertRaisesRegex(ValueError, dg.MTP_EXPERT_MARGIN_ENV):
            dg.mtp_keeps_experts_in_vram(1 << 30, 1, {dg.MTP_EXPERT_MARGIN_ENV: "lots"})


class DraftGraphPolicyTest(unittest.TestCase):
    def test_auto_keeps_graphs_with_gpu_experts(self):
        self.assertEqual(dg.draft_graph_policy(False, {})[0], dg.CAPTURE_ALL)

    def test_auto_goes_eager_with_host_experts(self):
        self.assertEqual(dg.draft_graph_policy(True, {})[0], dg.DRAFT_EAGER)

    def test_explicit_value_wins(self):
        for value in (dg.CAPTURE_ALL, dg.PREFILL_EAGER, dg.DRAFT_EAGER):
            self.assertEqual(
                dg.draft_graph_policy(True, {dg.DRAFT_GRAPHS_ENV: value})[0], value
            )

    def test_unknown_value_is_refused(self):
        with self.assertRaisesRegex(ValueError, dg.DRAFT_GRAPHS_ENV):
            dg.draft_graph_policy(False, {dg.DRAFT_GRAPHS_ENV: "piecewise"})

    def test_host_experts_detected(self):
        layer = torch.nn.Module()
        layer.w13_qweight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.assertTrue(dg.module_has_host_experts(layer))  # CPU tensor
        other = torch.nn.Linear(2, 2)
        self.assertFalse(dg.module_has_host_experts(other))
        other.weight._kaillm_cpu_offload = True
        self.assertTrue(dg.module_has_host_experts(other))


class _Manager:
    def __init__(self, vllm_config, device, mode, *args, **kwargs):
        self.mode = mode


class Qwen4ExpMTP(torch.nn.Module):
    pass


class ApplyDraftGraphPolicyTest(unittest.TestCase):
    def _speculator(self, model):
        return SimpleNamespace(
            model=model,
            vllm_config=None,
            device="cuda:0",
            num_speculative_steps=3,
            prefill_cudagraph_manager=_Manager(None, None, "FULL_DECODE_ONLY"),
            decode_cudagraph_manager=_Manager(None, None, "FULL_DECODE_ONLY"),
        )

    def _apply(self, spec, environ, cudagraph_mode="FULL_DECODE_ONLY"):
        mode = SimpleNamespace(NONE="NONE")
        comp = types.ModuleType("vllm.config.compilation")
        comp.CUDAGraphMode = mode
        cg = types.ModuleType(
            "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.cudagraph_utils"
        )
        cg.SpeculatorCudaGraphManager = _Manager
        modules = {
            "vllm.config.compilation": comp,
            "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.cudagraph_utils": cg,
        }
        with patch.dict(sys.modules, modules), patch.dict(
            "os.environ", environ, clear=False
        ):
            return rp._apply_draft_graph_policy(spec, cudagraph_mode)

    def test_prefill_eager_keeps_decode_graph(self):
        spec = self._speculator(Qwen4ExpMTP())
        policy = self._apply(spec, {dg.DRAFT_GRAPHS_ENV: dg.PREFILL_EAGER})
        self.assertEqual(policy, dg.PREFILL_EAGER)
        self.assertEqual(spec.prefill_cudagraph_manager.mode, "NONE")
        self.assertEqual(spec.decode_cudagraph_manager.mode, "FULL_DECODE_ONLY")

    def test_host_experts_make_the_draft_eager(self):
        draft = Qwen4ExpMTP()
        draft.w13_qweight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        spec = self._speculator(draft)
        self.assertEqual(
            self._apply(spec, {dg.DRAFT_GRAPHS_ENV: "auto"}), dg.DRAFT_EAGER
        )
        self.assertEqual(spec.prefill_cudagraph_manager.mode, "NONE")
        self.assertEqual(spec.decode_cudagraph_manager.mode, "NONE")

    def test_other_drafts_are_untouched(self):
        spec = self._speculator(torch.nn.Linear(2, 2))
        self.assertIsNone(self._apply(spec, {dg.DRAFT_GRAPHS_ENV: dg.DRAFT_EAGER}))
        self.assertEqual(spec.prefill_cudagraph_manager.mode, "FULL_DECODE_ONLY")

    def test_falsy_cudagraph_mode_does_not_overwrite_managers(self):
        spec = self._speculator(Qwen4ExpMTP())
        orig_prefill = spec.prefill_cudagraph_manager
        orig_decode = spec.decode_cudagraph_manager
        policy = self._apply(spec, {dg.DRAFT_GRAPHS_ENV: dg.DRAFT_EAGER}, cudagraph_mode=0)
        self.assertEqual(policy, dg.DRAFT_EAGER)
        self.assertIs(spec.prefill_cudagraph_manager, orig_prefill)
        self.assertIs(spec.decode_cudagraph_manager, orig_decode)


if __name__ == "__main__":
    unittest.main()
