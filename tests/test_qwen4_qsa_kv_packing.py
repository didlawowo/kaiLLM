# SPDX-License-Identifier: Apache-2.0
"""CPU tests for QSA packed K/V cache layout selection and cache views."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
TESTS = ROOT / "tests"

for path in (
    str(ROOT),
    str(RUNTIME),
    str(RUNTIME / "gguf-reader"),
    str(TESTS),
):
    if path not in sys.path:
        sys.path.insert(0, path)

from vllm_gguf_plugin.qwen4 import qsa_prepare_sm86 as sm86  # noqa: E402

try:
    from tests.test_qwen4_qsa_prepare_sm86 import _layer  # noqa: E402
except ImportError:
    from test_qwen4_qsa_prepare_sm86 import _layer  # noqa: E402


def _identity_jit(*args, **kwargs):
    """Accept both ``@triton.jit`` and ``@triton.jit(...)``."""
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]

    def decorator(func):
        return func

    return decorator


def _load_qsa_kv_packing():
    """Load the module without requiring the real vLLM Triton utilities."""
    module_path = (
        RUNTIME
        / "vllm-overrides"
        / "vllm"
        / "models"
        / "qwen4_exp"
        / "nvidia"
        / "ops"
        / "qsa_kv_packing.py"
    )
    spec = importlib.util.spec_from_file_location("qsa_kv_packing", module_path)
    assert spec is not None and spec.loader is not None

    module = importlib.util.module_from_spec(spec)

    fake_vllm = types.ModuleType("vllm")
    fake_triton_utils = types.ModuleType("vllm.triton_utils")
    fake_triton_utils.tl = MagicMock()
    fake_triton_utils.triton = types.SimpleNamespace(jit=_identity_jit)
    fake_vllm.triton_utils = fake_triton_utils

    with patch.dict(
        sys.modules,
        {
            "vllm": fake_vllm,
            "vllm.triton_utils": fake_triton_utils,
            spec.name: module,
        },
    ):
        spec.loader.exec_module(module)

    return module


@pytest.fixture(scope="module")
def qsa():
    return _load_qsa_kv_packing()


def _intervals(layout, scale_block):
    """Byte intervals inside one packed cell, using the layout's own offsets."""
    half = layout.head_dim // 2
    scales = layout.head_dim // scale_block
    intervals = []

    if layout.key_scale_offset is None:
        intervals.append((0, layout.head_dim, "K"))
    else:
        intervals.append((0, half, "K"))

    intervals.append((layout.value_offset, layout.value_offset + half, "V"))

    if layout.key_scale_offset is not None:
        intervals.append(
            (layout.key_scale_offset, layout.key_scale_offset + scales, "K scales")
        )

    if layout.value_scale_offset is not None:
        start = layout.value_offset + layout.value_scale_offset
        intervals.append((start, start + scales, "V scales"))

    return intervals


def _assert_disjoint_and_covering(layout, scale_block):
    intervals = _intervals(layout, scale_block)

    for start, end, name in intervals:
        assert 0 <= start < end <= layout.content_bytes, name

    ordered = sorted(intervals)
    for (left_start, left_end, left_name), (right_start, right_end, right_name) in zip(
        ordered, ordered[1:]
    ):
        assert left_end <= right_start, (left_name, right_name)

    assert sum(end - start for start, end, _ in intervals) == layout.content_bytes


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, "off"),
        ("", "off"),
        ("   ", "off"),
        (" FP4 ", "fp4"),
        ("K8V4", "k8v4"),
    ],
)
def test_kv_packing_mode_normalizes(monkeypatch, qsa, value, expected):
    if value is None:
        monkeypatch.delenv(qsa.PACKING_ENV, raising=False)
    else:
        monkeypatch.setenv(qsa.PACKING_ENV, value)

    assert qsa.kv_packing_mode() == expected


@pytest.mark.parametrize("value", ["fp8", "1"])
def test_kv_packing_mode_rejects_unknown(monkeypatch, qsa, value):
    monkeypatch.setenv(qsa.PACKING_ENV, value)

    with pytest.raises(ValueError, match=qsa.PACKING_ENV):
        qsa.kv_packing_mode()


def test_packed_layout_off_returns_none(qsa):
    assert qsa.packed_layout(qsa.OFF, 256) is None


def test_packed_layout_fp4_256(qsa):
    got = qsa.packed_layout(qsa.FP4, 256)

    assert got == qsa.PackedKVLayout(
        head_dim=256,
        content_bytes=272,
        value_offset=128,
        key_scale_offset=256,
        value_scale_offset=136,
    )


def test_packed_layout_k8v4_256(qsa):
    got = qsa.packed_layout(qsa.K8V4, 256)

    assert got == qsa.PackedKVLayout(
        head_dim=256,
        content_bytes=392,
        value_offset=256,
        key_scale_offset=None,
        value_scale_offset=128,
    )


def test_packed_layout_fp4_rejects_head_dim_48(qsa):
    with pytest.raises(ValueError, match="divisible by 32"):
        qsa.packed_layout(qsa.FP4, 48)


def test_packed_layout_rejects_unknown_mode(qsa):
    with pytest.raises(ValueError, match="unknown QSA K/V packing"):
        qsa.packed_layout("fp8", 256)


@pytest.mark.parametrize("mode", ["fp4", "k8v4"])
def test_packed_layout_zones_do_not_overlap_and_cover_content(qsa, mode):
    _assert_disjoint_and_covering(qsa.packed_layout(mode, 256), qsa.SCALE_BLOCK)


@pytest.mark.parametrize(
    "cache_dtype, storage_dtype, expected_mode",
    [
        ("fp8", torch.uint8, "fp4"),
        ("fp8_e4m3", torch.uint8, "fp4"),
        ("fp8", torch.bfloat16, None),
    ],
)
def test_requested_layout_fp4(monkeypatch, qsa, cache_dtype, storage_dtype, expected_mode):
    monkeypatch.setenv(qsa.PACKING_ENV, qsa.FP4)

    got = qsa.requested_layout(cache_dtype, storage_dtype, 256)

    if expected_mode is None:
        assert got is None
    else:
        assert got == qsa.packed_layout(expected_mode, 256)


@pytest.mark.parametrize("storage_dtype", [torch.uint8, torch.bfloat16])
def test_requested_layout_fp4_requires_fp8_cache_dtype(monkeypatch, qsa, storage_dtype):
    monkeypatch.setenv(qsa.PACKING_ENV, qsa.FP4)

    with pytest.raises(ValueError, match=r"--kv-cache-dtype fp8"):
        qsa.requested_layout("auto", storage_dtype, 256)


@pytest.mark.parametrize(
    "cache_dtype, storage_dtype",
    [
        ("fp8", torch.uint8),
        ("fp8", torch.bfloat16),
        ("auto", torch.uint8),
    ],
)
def test_requested_layout_without_env_returns_none(monkeypatch, qsa, cache_dtype, storage_dtype):
    monkeypatch.delenv(qsa.PACKING_ENV, raising=False)

    assert qsa.requested_layout(cache_dtype, storage_dtype, 256) is None


@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
@pytest.mark.parametrize("mode", ["fp4", "k8v4"])
def test_layout_of_cache_recognizes_packed_layouts(qsa, head_dim, mode):
    expected = qsa.packed_layout(mode, head_dim)
    cache = torch.empty((3, 2, 16, expected.content_bytes), dtype=torch.uint8)

    assert qsa.layout_of_cache(cache) == expected


@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
def test_layout_of_cache_ignores_plain_fp8(qsa, head_dim):
    cache = torch.empty((3, 2, 16, 2 * head_dim), dtype=torch.uint8)

    assert qsa.layout_of_cache(cache) is None


@pytest.mark.parametrize("content", [128, 272])
def test_layout_of_cache_ignores_bf16(qsa, content):
    cache = torch.empty((3, 2, 16, content), dtype=torch.bfloat16)

    assert qsa.layout_of_cache(cache) is None


def test_layout_of_cache_rejects_unknown_uint8_content(qsa):
    cache = torch.empty((3, 2, 16, 300), dtype=torch.uint8)

    with pytest.raises(ValueError, match="unknown packed QSA K/V content size"):
        qsa.layout_of_cache(cache)


def test_split_packed_views_start_at_bases_and_are_views(qsa):
    layout = qsa.packed_layout(qsa.FP4, 256)
    cache = torch.arange(3 * 2 * 16 * layout.content_bytes).remainder(251).to(torch.uint8)
    cache = cache.view(3, 2, 16, layout.content_bytes)

    key, value = qsa.split_packed(cache, layout)

    assert key.shape == (3, 16, 2, layout.content_bytes)
    assert value.shape == (3, 16, 2, layout.content_bytes - layout.value_offset)

    assert torch.equal(key[2, 5, 1], cache[2, 1, 5])
    assert torch.equal(value[2, 5, 1], cache[2, 1, 5, layout.value_offset :])

    value[0, 0, 0, 0] = 99
    assert cache[0, 0, 0, layout.value_offset] == 99


def test_maybe_enable_refuses_packed_layer_without_selftest(qsa):
    calls = []
    route = sm86.Sm86PrepareRoute(
        mode="auto",
        run_selftest=lambda device: calls.append(device) or True,
    )
    layer = _layer(kv_packed_layout=object())

    assert route.maybe_enable(layer, (8, 6), "cuda:0") is False
    assert layer.use_fused_qsa_prepare is False
    assert calls == []
    assert route.enabled_layers == 0


def test_maybe_enable_accepts_unpacked_layer(qsa):
    calls = []
    route = sm86.Sm86PrepareRoute(
        mode="auto",
        run_selftest=lambda device: calls.append(device) or True,
    )
    layer = _layer(kv_packed_layout=None)

    assert route.maybe_enable(layer, (8, 6), "cuda:0") is True
    assert layer.use_fused_qsa_prepare is True
    assert calls == [torch.device("cuda:0")]
    assert route.enabled_layers == 1
