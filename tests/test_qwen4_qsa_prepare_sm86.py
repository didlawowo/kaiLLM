# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the opt-in sm_86 fused QSA prepare: selection, encoder, fallback and hook."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(ROOT), str(RUNTIME), str(RUNTIME / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)

from vllm_gguf_plugin.qwen4 import qsa_prepare_sm86 as sm86  # noqa: E402
from vllm_gguf_plugin.qwen4 import runtime_patches as rp  # noqa: E402

ENV = sm86.QSA_PREPARE_ENV


class ModeTest(unittest.TestCase):
    def test_unset_and_empty_are_off(self):
        self.assertEqual(sm86.prepare_mode({}), "off")
        self.assertEqual(sm86.prepare_mode({ENV: "  "}), "off")

    def test_auto_and_off(self):
        self.assertEqual(sm86.prepare_mode({ENV: " AUTO "}), "auto")
        self.assertEqual(sm86.prepare_mode({ENV: "off"}), "off")

    def test_unknown_value_keeps_release(self):
        with self.assertLogs(sm86.logger.name, level="WARNING"):
            self.assertEqual(sm86.prepare_mode({ENV: "on"}), "off")


class RouteDecisionTest(unittest.TestCase):
    BASE = dict(
        kv_cache_is_uint8=True,
        model_is_bf16=True,
        fused_qk_norm_rope_gate=True,
        fused_pre_indexer=True,
        already_fused=False,
    )

    def decide(self, mode="auto", capability=(8, 6), **over):
        return sm86.route_decision(mode, capability, **{**self.BASE, **over})[0]

    def test_sm86_fp8_bf16_with_release_fusions(self):
        self.assertTrue(self.decide())

    def test_off_never_routes(self):
        self.assertFalse(self.decide(mode="off"))

    def test_other_architectures_keep_release(self):
        for cap in ((7, 5), (8, 0), (8, 9), (9, 0), (12, 0), None):
            self.assertFalse(self.decide(capability=cap), cap)

    def test_each_condition_is_required(self):
        for key in ("kv_cache_is_uint8", "model_is_bf16", "fused_qk_norm_rope_gate", "fused_pre_indexer"):
            self.assertFalse(self.decide(**{key: False}), key)
        self.assertFalse(self.decide(already_fused=True))


class EncoderTest(unittest.TestCase):
    def test_reference_matches_torch_cast_on_every_bf16_and_ties(self):
        x = sm86.selftest_inputs()
        got = torch.from_numpy(sm86.encode_e4m3_reference(x.numpy()))
        ok, bad = sm86.bytes_match(got, x)
        self.assertTrue(ok, f"{bad} mismatches")

    def test_reference_matches_torch_after_scaling(self):
        x = sm86.selftest_inputs()
        x = x[torch.isfinite(x)]
        for scale in (0.5, 3.7, 1 / 448, 17.0):
            y = (x.to(torch.bfloat16).float() / scale).contiguous()
            got = torch.from_numpy(sm86.encode_e4m3_reference(y.numpy()))
            ok, bad = sm86.bytes_match(got, y)
            self.assertTrue(ok, f"scale {scale}: {bad} mismatches")

    def test_saturation_nan_and_signed_zero(self):
        x = np.array([448.0, 449.0, 1e9, -1e9, np.inf, -0.0, np.nan, -np.nan], dtype=np.float32)
        got = sm86.encode_e4m3_reference(x)
        self.assertEqual(got[:6].tolist(), [0x7E, 0x7E, 0x7E, 0xFE, 0x7E, 0x80])
        self.assertEqual(got[6] & 0x7F, 0x7F)
        self.assertEqual(got[7] & 0x7F, 0x7F)


def _scaled_bytes(rows, k_scale, v_scale):
    d = rows.shape[-1] // 2
    v = rows.float()
    return sm86.torch_e4m3_bytes(torch.cat([v[..., :d] / k_scale, v[..., d:] / v_scale], -1))


class WriteRowsTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        # Stored (blocks, kv_heads, page, 2D) like the attention cache, used transposed.
        self.base = torch.randint(0, 256, (3, 2, 4, 8), dtype=torch.uint8, generator=g)
        self.cache = self.base.transpose(1, 2)
        self.rows = (torch.randn(5, 2, 8, generator=g) * 50).to(torch.bfloat16)

    def check(self, slots):
        before = self.cache.clone()
        sm86.write_fp8_rows(self.cache, self.rows, slots, 0.5, 2.0)
        want = _scaled_bytes(self.rows, 0.5, 2.0)
        written = set()
        for i, s in enumerate(slots.tolist()):
            if s >= 0:
                self.assertTrue(torch.equal(self.cache[s // 4, s % 4], want[i]), s)
                written.add(s)
        for s in range(12):
            if s not in written:
                self.assertTrue(torch.equal(self.cache[s // 4, s % 4], before[s // 4, s % 4]), s)

    def test_skipped_tokens_leave_slot_zero_untouched(self):
        self.check(torch.tensor([5, -1, 7, -1, 11]))

    def test_skipped_tokens_do_not_spoil_a_real_slot_zero_write(self):
        self.check(torch.tensor([-1, 0, 3, -1, 9]))

    def test_writes_reach_the_untransposed_storage(self):
        sm86.write_fp8_rows(self.cache, self.rows, torch.tensor([1, -1, -1, -1, -1]), 1.0, 1.0)
        self.assertTrue(torch.equal(self.base[0, :, 1], _scaled_bytes(self.rows, 1.0, 1.0)[0]))


def _fake_release(calls):
    """Release-like launcher: writes K/V rows of ``main_qkv`` at the slots, returns Q and gate."""

    def release(*args, **kw):
        calls.append(kw)
        cache, slots, qkv = kw["main_kv_cache"], kw["main_slot_mapping"], kw["main_qkv"]
        heads, width = cache.shape[2], cache.shape[3]
        page = cache.shape[1]
        for t, s in enumerate(slots.tolist()):
            if s >= 0:
                row = qkv[t, : heads * width].view(heads, width).to(cache.dtype)
                cache[s // page, s % page] = row
        return qkv[:, :4], qkv[:, 4:8]

    return release


def _prepare_kwargs(cache, num_tokens=3, slots=(2, -1, 6)):
    g = torch.Generator().manual_seed(1)
    qkv = (torch.randn(num_tokens, 32, generator=g) * 20).to(torch.bfloat16)
    return dict(
        main_qkv=qkv,
        main_kv_cache=cache,
        main_slot_mapping=torch.tensor(slots[:num_tokens]),
        main_k_scale=0.5,
        main_v_scale=2.0,
    )


class ScratchFallbackTest(unittest.TestCase):
    def test_release_kernel_on_bf16_scratch_then_fp8_bytes(self):
        base = torch.zeros((2, 2, 4, 8), dtype=torch.uint8)
        cache = base.transpose(1, 2).view(torch.float8_e4m3fn)
        kw = _prepare_kwargs(cache)
        calls = []
        q, gate = sm86.prepare_on_bf16_scratch(_fake_release(calls), ("pos",), kw)
        self.assertEqual(len(calls), 1)
        seen = calls[0]
        self.assertEqual(seen["main_kv_cache"].dtype, torch.bfloat16)
        self.assertEqual(seen["main_slot_mapping"].tolist(), [0, -1, 2])
        self.assertEqual((seen["main_k_scale"], seen["main_v_scale"]), (1.0, 1.0))
        self.assertTrue(torch.equal(q, kw["main_qkv"][:, :4]))
        want = _scaled_bytes(kw["main_qkv"][:, :16].view(3, 2, 8), 0.5, 2.0)
        u8 = cache.view(torch.uint8)
        self.assertTrue(torch.equal(u8[0, 2], want[0]))
        self.assertTrue(torch.equal(u8[1, 2], want[2]))
        self.assertEqual(int(u8[0, 0].sum()), 0)

    def test_no_token_goes_straight_to_release(self):
        cache = torch.zeros((2, 4, 2, 8), dtype=torch.uint8).view(torch.float8_e4m3fn)
        calls = []
        sm86.prepare_on_bf16_scratch(_fake_release(calls), (), _prepare_kwargs(cache, 0))
        self.assertIs(calls[0]["main_kv_cache"], cache)


class DispatchTest(unittest.TestCase):
    def setUp(self):
        self.kernel_calls = []
        self.release_calls = []
        self.route = sm86.Sm86PrepareRoute(mode="auto", load_kernel=lambda: self.kernel)
        self.route.enabled_layers = 1

    def kernel(self, *args, **kw):
        self.kernel_calls.append(kw)
        return "kernel"

    def release(self, *args, **kw):
        self.release_calls.append(kw)
        return "release"

    def fp8_cache(self):
        return torch.zeros((2, 4, 2, 8), dtype=torch.uint8).view(torch.float8_e4m3fn)

    def test_fp8_cache_goes_to_the_kernel_as_uint8(self):
        kw = _prepare_kwargs(self.fp8_cache())
        self.assertEqual(self.route.dispatch(self.release, (), kw), "kernel")
        self.assertEqual(self.kernel_calls[0]["main_kv_cache"].dtype, torch.uint8)
        self.assertEqual(self.release_calls, [])

    def test_bf16_cache_and_disabled_route_use_release(self):
        kw = _prepare_kwargs(torch.zeros((2, 4, 2, 8), dtype=torch.bfloat16))
        self.assertEqual(self.route.dispatch(self.release, (), kw), "release")
        self.route.enabled_layers = 0
        self.assertEqual(self.route.dispatch(self.release, (), _prepare_kwargs(self.fp8_cache())), "release")
        self.assertEqual(self.kernel_calls, [])

    def test_kernel_error_falls_back_once_for_good(self):
        def broken(*a, **kw):
            self.kernel_calls.append(kw)
            raise RuntimeError("triton compile failed")

        self.route.load_kernel = lambda: broken
        with self.assertLogs(sm86.logger.name, level="ERROR") as logs:
            for _ in range(3):
                kw = _prepare_kwargs(self.fp8_cache())
                self.route.dispatch(_fake_release(self.release_calls), (), kw)
        self.assertEqual(len(self.kernel_calls), 1)
        self.assertEqual(len(self.release_calls), 3)
        self.assertEqual(len(logs.records), 1)
        self.assertTrue(self.route.kernel_broken)
        self.assertTrue(all(c["main_kv_cache"].dtype == torch.bfloat16 for c in self.release_calls))


def _layer(**over):
    fields = dict(
        kv_cache_torch_dtype=torch.uint8,
        use_fused_qk_norm_rope_gate=True,
        use_fused_qsa_prepare=False,
        indexer=SimpleNamespace(use_fused_pre_indexer=True, indexer_dtype=torch.bfloat16),
    )
    fields.update(over)
    return SimpleNamespace(**fields)


class EnableTest(unittest.TestCase):
    def test_enables_after_one_selftest_per_device(self):
        tests = []
        route = sm86.Sm86PrepareRoute(mode="auto", run_selftest=lambda d: tests.append(d) or True)
        layers = [_layer(), _layer()]
        for layer in layers:
            self.assertTrue(route.maybe_enable(layer, (8, 6), "cuda:0"))
        self.assertTrue(all(layer.use_fused_qsa_prepare for layer in layers))
        self.assertEqual(len(tests), 1)
        self.assertEqual(route.enabled_layers, 2)

    def test_failed_selftest_keeps_release(self):
        route = sm86.Sm86PrepareRoute(mode="auto", run_selftest=lambda d: False)
        layer = _layer()
        self.assertFalse(route.maybe_enable(layer, (8, 6), "cuda:0"))
        self.assertFalse(layer.use_fused_qsa_prepare)
        self.assertEqual(route.enabled_layers, 0)

    def test_other_gpu_is_left_alone_without_selftest(self):
        route = sm86.Sm86PrepareRoute(mode="auto", run_selftest=lambda d: self.fail("no selftest"))
        layer = _layer()
        self.assertFalse(route.maybe_enable(layer, (8, 9), "cuda:0"))
        self.assertFalse(layer.use_fused_qsa_prepare)


def _stub_modules():
    def release_prepare(*a, **kw):
        return "release"

    def attn_init(self, *a, **kw):
        self.kv_cache_torch_dtype = torch.uint8
        self.use_fused_qk_norm_rope_gate = True
        self.use_fused_qsa_prepare = False
        self.indexer = SimpleNamespace(use_fused_pre_indexer=True, indexer_dtype=torch.bfloat16)

    idx_mod = types.ModuleType("vllm.models.qwen4_exp.nvidia.indexer_qsa")
    idx_mod.qsa_prepare = release_prepare
    qsa_mod = types.ModuleType("vllm.models.qwen4_exp.nvidia.qsa")
    qsa_mod.Qwen4ExpQSAAttention = type("Attn", (), {"__init__": attn_init})
    nvidia = types.ModuleType("vllm.models.qwen4_exp.nvidia")
    nvidia.indexer_qsa, nvidia.qsa = idx_mod, qsa_mod
    mods = {
        "vllm.models.qwen4_exp.nvidia": nvidia,
        "vllm.models.qwen4_exp.nvidia.indexer_qsa": idx_mod,
        "vllm.models.qwen4_exp.nvidia.qsa": qsa_mod,
    }
    return mods, idx_mod, qsa_mod, release_prepare, attn_init


class HookTest(unittest.TestCase):
    def test_off_patches_nothing_and_imports_nothing(self):
        mods, idx_mod, qsa_mod, release, init = _stub_modules()
        with patch.dict(sys.modules, mods):
            rp._patch_qsa_prepare_sm86({})
            rp._patch_qsa_prepare_sm86({ENV: "off"})
        self.assertIs(idx_mod.qsa_prepare, release)
        self.assertIs(qsa_mod.Qwen4ExpQSAAttention.__init__, init)
        # Without the vLLM model modules, off must not even try to import them.
        rp._patch_qsa_prepare_sm86({})

    def test_auto_on_sm86_enables_and_routes_idempotently(self):
        mods, idx_mod, qsa_mod, release, init = _stub_modules()
        with patch.dict(sys.modules, mods), patch.object(
            torch.cuda, "is_available", return_value=True
        ), patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)), patch.object(
            torch.cuda, "current_device", return_value=0
        ), patch.object(sm86.Sm86PrepareRoute, "selftest_passed", return_value=True):
            rp._patch_qsa_prepare_sm86({ENV: "auto"})
            wrapped_init, wrapped_prepare = qsa_mod.Qwen4ExpQSAAttention.__init__, idx_mod.qsa_prepare
            rp._patch_qsa_prepare_sm86({ENV: "auto"})
            self.assertIs(qsa_mod.Qwen4ExpQSAAttention.__init__, wrapped_init)
            self.assertIs(idx_mod.qsa_prepare, wrapped_prepare)
            layer = qsa_mod.Qwen4ExpQSAAttention()
            self.assertTrue(layer.use_fused_qsa_prepare)
            route = idx_mod._kaillm_qsa_prepare_sm86
            route.load_kernel = lambda: (lambda *a, **kw: "kernel")
            cache = torch.zeros((2, 4, 2, 8), dtype=torch.uint8).view(torch.float8_e4m3fn)
            self.assertEqual(idx_mod.qsa_prepare(main_kv_cache=cache), "kernel")
            bf16 = torch.zeros((2, 4, 2, 8), dtype=torch.bfloat16)
            self.assertEqual(idx_mod.qsa_prepare(main_kv_cache=bf16), "release")

    def test_auto_on_another_gpu_keeps_release_flag(self):
        mods, idx_mod, qsa_mod, _, _ = _stub_modules()
        with patch.dict(sys.modules, mods), patch.object(
            torch.cuda, "is_available", return_value=True
        ), patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)), patch.object(
            torch.cuda, "current_device", return_value=0
        ):
            rp._patch_qsa_prepare_sm86({ENV: "auto"})
            layer = qsa_mod.Qwen4ExpQSAAttention()
        self.assertFalse(layer.use_fused_qsa_prepare)

    def test_layer_check_error_keeps_release_and_server_up(self):
        mods, idx_mod, qsa_mod, _, _ = _stub_modules()
        with patch.dict(sys.modules, mods), patch.object(
            torch.cuda, "is_available", side_effect=RuntimeError("driver")
        ):
            rp._patch_qsa_prepare_sm86({ENV: "auto"})
            with self.assertLogs(rp.logger.name, level="ERROR"):
                layer = qsa_mod.Qwen4ExpQSAAttention()
        self.assertFalse(layer.use_fused_qsa_prepare)


if __name__ == "__main__":
    unittest.main()
