# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Qwen4-VL (`mmproj-*.gguf`) metadata, vision mapping, and adapter."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gguf
import torch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(ROOT), str(RUNTIME), str(RUNTIME / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)

from kaillm import cli  # noqa: E402
from vllm_gguf_plugin import qwen4_metadata as qm  # noqa: E402
from vllm_gguf_plugin import qwen4_vision as qv  # noqa: E402


def _write_minimal_gguf(
    path: Path,
    kv: dict[str, object],
    tensors: list[tuple[str, tuple[int, ...], gguf.GGMLQuantizationType, bytes]] | None = None,
) -> Path:
    """Write a small valid GGUF v3 file with exact metadata and optional tensor payloads."""
    writer = gguf.GGUFWriter(str(path), arch=str(kv.get("general.architecture", "clip")))
    for k, v in kv.items():
        if k == "general.architecture":
            continue
        if isinstance(v, bool):
            writer.add_bool(k, v)
        elif isinstance(v, int):
            writer.add_uint32(k, v)
        elif isinstance(v, float):
            writer.add_float32(k, v)
        elif isinstance(v, str):
            writer.add_string(k, v)
        elif isinstance(v, list):
            if v and isinstance(v[0], str):
                writer.add_array(k, v)
            elif v and isinstance(v[0], bool):
                writer.add_array(k, v)
            elif v and isinstance(v[0], float):
                writer.add_array(k, v)
            else:
                writer.add_array(k, v)
    import numpy as np

    for name, shape, qtype, raw in tensors or []:
        if qtype == gguf.GGMLQuantizationType.F32:
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        elif qtype == gguf.GGMLQuantizationType.BF16:
            # GGUFWriter doesn't accept bf16 numpy directly; write as F32 when testing header-only.
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        else:
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        writer.add_tensor(name, arr)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _write_mmproj(
    path: Path,
    *,
    projector_type: str = "qwen3vl_merger",
    projection_dim: int = 2048,
    depth: int = 2,
    dual_patch: bool = True,
    deepstack: list[bool] | None = None,
) -> Path:
    kv: dict[str, object] = {
        "general.architecture": "clip",
        "general.type": "mmproj",
        "clip.projector_type": projector_type,
        "clip.vision.block_count": depth,
        "clip.vision.embedding_length": 1152,
        "clip.vision.feed_forward_length": 4304,
        "clip.vision.attention.head_count": 16,
        "clip.vision.image_size": 768,
        "clip.vision.patch_size": 16,
        "clip.vision.spatial_merge_size": 2,
        "clip.vision.projection_dim": projection_dim,
        "clip.vision.image_mean": [0.5, 0.5, 0.5],
        "clip.vision.image_std": [0.5, 0.5, 0.5],
        "clip.vision.is_deepstack_layers": (
            deepstack if deepstack is not None else [False] * depth
        ),
    }
    import numpy as np

    f4 = np.zeros((2, 2), dtype=np.float32).tobytes()
    f2 = np.zeros((2,), dtype=np.float32).tobytes()
    tensors = [
        ("v.patch_embd.weight", (2, 2), gguf.GGMLQuantizationType.F32, f4),
        ("v.patch_embd.bias", (2,), gguf.GGMLQuantizationType.F32, f2),
        ("v.position_embd.weight", (2, 2), gguf.GGMLQuantizationType.F32, f4),
        ("v.post_ln.weight", (2,), gguf.GGMLQuantizationType.F32, f2),
        ("v.post_ln.bias", (2,), gguf.GGMLQuantizationType.F32, f2),
        ("mm.0.weight", (2, 2), gguf.GGMLQuantizationType.F32, f4),
        ("mm.0.bias", (2,), gguf.GGMLQuantizationType.F32, f2),
        ("mm.2.weight", (2, 2), gguf.GGMLQuantizationType.F32, f4),
        ("mm.2.bias", (2,), gguf.GGMLQuantizationType.F32, f2),
    ]
    if dual_patch:
        tensors.append(("v.patch_embd.weight.1", (2, 2), gguf.GGMLQuantizationType.F32, f4))
    for i in range(depth):
        for suffix in ("ln1", "ln2", "attn_qkv", "attn_out", "ffn_up", "ffn_down"):
            tensors.append((f"v.blk.{i}.{suffix}.weight", (2, 2), gguf.GGMLQuantizationType.F32, f4))
            tensors.append((f"v.blk.{i}.{suffix}.bias", (2,), gguf.GGMLQuantizationType.F32, f2))
    return _write_minimal_gguf(path, kv, tensors)


def _write_qwen4_text_gguf(path: Path, *, hidden_size: int = 2048) -> Path:
    tokens = [
        "<|endoftext|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "a",
        "b",
    ]
    token_types = [3, 3, 3, 3, 3, 3, 1, 1]
    kv: dict[str, object] = {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 5,
        "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.embedding_length": hidden_size,
        "qwen4exp.context_length": 4096,
        "qwen4exp.attention.head_count": 16,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen4exp.attention.recurrent_layers": [True, True, True, False],
        "qwen4exp.attention.indexer.head_count": 4,
        "qwen4exp.attention.indexer.head_count_kv": 1,
        "qwen4exp.attention.indexer.key_length": 128,
        "qwen4exp.attention.indexer.top_k": 512,
        "qwen4exp.attention.compress_ratios": [0, 0, 0, 4],
        "qwen4exp.rope.dimension_count": 64,
        "qwen4exp.rope.dimension_sections": [11, 11, 10, 0],
        "qwen4exp.rope.freq_base": 10000000.0,
        "qwen4exp.ssm.conv_kernel": 4,
        "qwen4exp.ssm.state_size": 128,
        "qwen4exp.ssm.group_count": 16,
        "qwen4exp.ssm.time_step_rank": 32,
        "qwen4exp.ssm.inner_size": 4096,
        "qwen4exp.expert_count": 256,
        "qwen4exp.expert_used_count": 8,
        "qwen4exp.expert_feed_forward_length": 512,
        "qwen4exp.expert_shared_feed_forward_length": 512,
        "qwen4exp.hyper_connection.count": 4,
        "qwen4exp.hyper_connection.low_rank": 256,
        "qwen4exp.ple.eos_token_id": 0,
        "tokenizer.ggml.pre": "qwen4",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": token_types,
        "tokenizer.ggml.merges": ["a b"],
        "tokenizer.ggml.eos_token_id": 1,
        "tokenizer.ggml.padding_token_id": 0,
    }
    import numpy as np

    f2 = np.zeros((2,), dtype=np.float32).tobytes()
    tensors = [
        ("token_embd.weight", (2,), gguf.GGMLQuantizationType.F32, f2),
        ("output.weight", (2,), gguf.GGMLQuantizationType.F32, f2),
        ("blk.4.nextn.eh_proj.weight", (2,), gguf.GGMLQuantizationType.F32, f2),
    ]
    return _write_minimal_gguf(path, kv, tensors)


class Qwen4VisionModuleTest(unittest.TestCase):
    def test_detect_mmproj_same_dir_parent_dir_and_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "Q2_K_S"
            sub.mkdir()
            model = _write_qwen4_text_gguf(sub / "model.gguf")
            self.assertIsNone(qv.detect_mmproj(model))

            # Non-Qwen3VL projector (e.g. Gemma3) is ignored.
            _write_mmproj(root / "gemma-mmproj.gguf", projector_type="gemma3")
            self.assertIsNone(qv.detect_mmproj(model, hidden_size=2048))

            # Mismatched projection_dim is rejected when hidden_size is given.
            wrong = _write_mmproj(root / "wrong-mmproj.gguf", projection_dim=4096)
            self.assertEqual(qv.detect_mmproj(model), wrong)
            self.assertIsNone(qv.detect_mmproj(model, hidden_size=2048))

            # Matching projector at parent repo root is discovered.
            right = _write_mmproj(root / "Qwen4-35B-A3B-mmproj-BF16.gguf", projection_dim=2048)
            self.assertEqual(qv.detect_mmproj(model, hidden_size=2048), right)

            # Same-dir projector takes precedence over parent dir.
            local = _write_mmproj(sub / "mmproj-BF16.gguf", projection_dim=2048)
            self.assertEqual(qv.detect_mmproj(model, hidden_size=2048), local)

            # KAILLM_QWEN4_MMPROJ=0 disables auto-detection cleanly.
            with patch.dict(os.environ, {qv.MMPROJ_ENV: "0"}):
                self.assertIsNone(qv.detect_mmproj(model, hidden_size=2048))

            # Explicit path override works and rejects missing file.
            with patch.dict(os.environ, {qv.MMPROJ_ENV: str(right)}):
                self.assertEqual(qv.detect_mmproj(model, hidden_size=2048), right)
            with patch.dict(os.environ, {qv.MMPROJ_ENV: str(root / "missing.gguf")}):
                with self.assertRaises(FileNotFoundError):
                    qv.detect_mmproj(model, hidden_size=2048)

    def test_vision_config_preprocessor_and_name_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            mmproj = _write_mmproj(Path(tmp) / "mmproj-BF16.gguf", depth=2, dual_patch=True)
            md, tensors, _ = qm.read_gguf_header_full(mmproj)
            tnames = {t["name"] for t in tensors}

            vcfg = qv.vision_config_dict(md, tnames)
            self.assertEqual(vcfg["model_type"], "qwen4_exp_vision")
            self.assertEqual(vcfg["depth"], 2)
            self.assertEqual(vcfg["hidden_size"], 1152)
            self.assertEqual(vcfg["intermediate_size"], 4304)
            self.assertEqual(vcfg["num_heads"], 16)
            self.assertEqual(vcfg["out_hidden_size"], 2048)
            self.assertEqual(vcfg["patch_size"], 16)
            self.assertEqual(vcfg["spatial_merge_size"], 2)
            self.assertEqual(vcfg["temporal_patch_size"], 2)
            self.assertEqual(vcfg["num_position_embeddings"], 2304)
            self.assertEqual(vcfg["deepstack_visual_indexes"], [])

            pp = qv.preprocessor_config_dict(md, tnames)
            self.assertEqual(pp["processor_class"], "Qwen3VLProcessor")
            self.assertEqual(pp["temporal_patch_size"], 2)
            self.assertEqual(pp["merge_size"], 2)

            mapping = qv.name_map(md, tnames)
            self.assertEqual(len(mapping), len(tnames))
            self.assertEqual(mapping["v.patch_embd.weight"], qv.PATCH_EMBED_SLICES[0])
            self.assertEqual(mapping["v.patch_embd.weight.1"], qv.PATCH_EMBED_SLICES[1])
            self.assertEqual(mapping["mm.2.weight"], "visual.merger.linear_fc2.weight")
            self.assertEqual(mapping["v.blk.1.ffn_down.bias"], "visual.blocks.1.mlp.linear_fc2.bias")

    def test_deepstack_projector_raises_not_implemented(self):
        with tempfile.TemporaryDirectory() as tmp:
            mmproj = _write_mmproj(Path(tmp) / "mmproj.gguf", depth=2, deepstack=[False, True])
            md, tensors, _ = qm.read_gguf_header_full(mmproj)
            with self.assertRaises(NotImplementedError):
                qv.vision_config_dict(md, {t["name"] for t in tensors})

    def test_fuse_patch_embed_one_and_two_slices(self):
        t0 = torch.ones((4, 3, 16, 16), dtype=torch.float32)
        t1 = torch.full((4, 3, 16, 16), 2.0, dtype=torch.float32)

        fused2 = qv.fuse_patch_embed({qv.PATCH_EMBED_SLICES[0]: t0, qv.PATCH_EMBED_SLICES[1]: t1})
        self.assertEqual(tuple(fused2.shape), (4, 3, 2, 16, 16))
        self.assertTrue(torch.equal(fused2[:, :, 0], t0))
        self.assertTrue(torch.equal(fused2[:, :, 1], t1))

        fused1 = qv.fuse_patch_embed({qv.PATCH_EMBED_SLICES[0]: t0})
        self.assertEqual(tuple(fused1.shape), (4, 3, 1, 16, 16))
        self.assertTrue(torch.equal(fused1[:, :, 0], t0))

        self.assertIsNone(qv.fuse_patch_embed({}))


class Qwen4MetadataAndDraftTwinTest(unittest.TestCase):
    def test_prepare_metadata_multimodal_and_text_only_twin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = _write_qwen4_text_gguf(root / "qwen4.gguf")
            cache = root / "cache"

            # Without mmproj -> text-only config.
            text_dir = Path(qm.prepare_qwen4_metadata(model, cache_dir=cache))
            text_cfg = json.loads((text_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(text_cfg["model_type"], "qwen4_exp_text")
            self.assertEqual(text_cfg["architectures"], ["Qwen4ExpForCausalLM"])
            self.assertNotIn("vision_config", text_cfg)
            self.assertFalse((text_dir / "preprocessor_config.json").exists())
            self.assertEqual(qm.text_only_metadata_dir(text_dir), str(text_dir))

            # Add mmproj -> multimodal config + preprocessor_config.json.
            _write_mmproj(root / "Qwen4-35B-A3B-mmproj-BF16.gguf", depth=2)
            mm_dir = Path(qm.prepare_qwen4_metadata(model, cache_dir=cache))
            self.assertNotEqual(mm_dir, text_dir)
            mm_cfg = json.loads((mm_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(mm_cfg["model_type"], "qwen4_exp")
            self.assertEqual(mm_cfg["architectures"], ["Qwen4ExpForConditionalGeneration"])
            self.assertIn("vision_config", mm_cfg)
            self.assertIn("text_config", mm_cfg)
            self.assertEqual(mm_cfg["image_token_id"], 4)
            self.assertEqual(mm_cfg["video_token_id"], 5)
            self.assertEqual(mm_cfg["vision_start_token_id"], 2)
            self.assertEqual(mm_cfg["vision_end_token_id"], 3)
            self.assertTrue((mm_dir / "preprocessor_config.json").is_file())
            gen_cfg = json.loads((mm_dir / "generation_config.json").read_text(encoding="utf-8"))
            self.assertEqual(gen_cfg["pad_token_id"], 0)

            # vision=False produces text-only metadata even when mmproj is present.
            explicit_text = Path(qm.prepare_qwen4_metadata(model, cache_dir=cache, vision=False))
            et_cfg = json.loads((explicit_text / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(et_cfg["model_type"], "qwen4_exp_text")
            self.assertNotIn("vision_config", et_cfg)

            # Simulate interrupted partial `-text` folder before building twin (commit 63a4f02/c7f3be0).
            twin_path = mm_dir.with_name(mm_dir.name + "-text")
            twin_path.mkdir()
            (twin_path / "stale.tmp").write_text("partial", encoding="utf-8")

            built_twin = Path(qm.text_only_metadata_dir(mm_dir))
            self.assertEqual(built_twin, twin_path)
            self.assertFalse((built_twin / "stale.tmp").exists())
            self.assertFalse((built_twin / "preprocessor_config.json").exists())
            twin_cfg = json.loads((built_twin / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(twin_cfg["model_type"], "qwen4_exp_text")
            self.assertEqual(twin_cfg["architectures"], ["Qwen4ExpForCausalLM"])
            self.assertNotIn("vision_config", twin_cfg)
            # Propagates original GGUF path in complete.json["source"] for e3ba146 MTP perm bridge.
            twin_complete = json.loads((built_twin / "complete.json").read_text(encoding="utf-8"))
            self.assertEqual(twin_complete["source"], str(model.resolve()))
            self.assertEqual(twin_complete["metadata_source"], str(mm_dir))
            self.assertEqual(twin_complete["version"], qm._CACHE_VERSION)
            self.assertTrue(twin_complete["text_only"])

            # Stale version in complete.json triggers clean regeneration.
            (built_twin / "complete.json").write_text(
                json.dumps({"source": "old", "version": 1, "text_only": True}),
                encoding="utf-8",
            )
            rebuilt_twin = Path(qm.text_only_metadata_dir(mm_dir))
            rebuilt_complete = json.loads((rebuilt_twin / "complete.json").read_text(encoding="utf-8"))
            self.assertEqual(rebuilt_complete["version"], qm._CACHE_VERSION)
            self.assertEqual(rebuilt_complete["source"], str(model.resolve()))

    def test_text_only_metadata_dir_handles_missing_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(qm.text_only_metadata_dir(tmp), tmp)


class Qwen4VisionIntegrationGuardsTest(unittest.TestCase):
    def test_cli_auto_kv_counts_qwen4_mmproj_unless_language_model_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = _write_qwen4_text_gguf(root / "qwen4.gguf")
            base_bytes = cli._gguf_vram_weight_bytes(model, "qwen4exp", hidden_size=2048)

            mmproj = _write_mmproj(root / "Qwen4-35B-A3B-mmproj-BF16.gguf", projection_dim=2048)
            mm_size = mmproj.stat().st_size

            with_mm = cli._gguf_vram_weight_bytes(model, "qwen4exp", hidden_size=2048)
            self.assertEqual(with_mm, base_bytes + mm_size)

            lm_only = cli._gguf_vram_weight_bytes(
                model, "qwen4exp", hidden_size=2048, language_model_only=True
            )
            self.assertEqual(lm_only, base_bytes)

            with patch.dict(os.environ, {qv.MMPROJ_ENV: "0"}):
                opted_out = cli._gguf_vram_weight_bytes(model, "qwen4exp", hidden_size=2048)
            self.assertEqual(opted_out, base_bytes)

    def test_gguf_utils_does_not_extract_siglip_for_qwen4(self):
        from vllm_gguf_plugin import gguf_utils

        cfg = SimpleNamespace(
            model_type="qwen4_exp",
            get_text_config=lambda: SimpleNamespace(update=lambda d: None),
        )
        with patch.object(gguf_utils, "extract_vocab_size_from_gguf", return_value=None), \
             patch.object(gguf_utils, "extract_lm_head_from_gguf", return_value=None), \
             patch.object(gguf_utils, "detect_gguf_multimodal") as det, \
             patch.object(gguf_utils, "extract_vision_config_from_gguf") as ext:
            out = gguf_utils.maybe_patch_hf_config_from_gguf("model.gguf", cfg)
        self.assertIs(out, cfg)
        det.assert_not_called()
        ext.assert_not_called()

    def test_prepare_model_unwraps_language_model_and_shares_qsa_topk(self):
        from vllm_gguf_plugin.weights_adapter.qwen4 import Qwen4GGUFAdapter

        class FakeSelfAttn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("topk_indices_buffer", torch.zeros((4, 8), dtype=torch.int32), persistent=False)

        class FakeLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = FakeSelfAttn()

        class FakeTextBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([FakeLayer(), FakeLayer()])

        class FakeCausalLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = FakeTextBackbone()

        class FakeVLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.language_model = FakeCausalLM()
                self.visual = torch.nn.Linear(4, 4, bias=False)

        text_cfg = SimpleNamespace(hc_lowrank=256, hc_count=4)
        hf_cfg = SimpleNamespace(get_text_config=lambda: text_cfg)
        adapter = Qwen4GGUFAdapter(hf_cfg)
        adapter.is_mtp = False
        adapter.mmproj = Path("/tmp/mmproj-BF16.gguf")
        adapter.load_spec = SimpleNamespace(
            weights_source=["/tmp/model.gguf", "/tmp/mmproj-BF16.gguf"]
        )
        vlm = FakeVLM()
        with patch.object(adapter, "_maybe_plan_cpu_expert_offload"):
            adapter.prepare_model(vlm)

        # language_model gets gguf_paths WITHOUT mmproj so causal_load_weights loads ITQ once.
        self.assertEqual(vlm.language_model.gguf_paths, ["/tmp/model.gguf"])
        # Both QSA layers inside language_model share one topk_indices_buffer.
        buf0 = vlm.language_model.model.layers[0].self_attn.topk_indices_buffer
        buf1 = vlm.language_model.model.layers[1].self_attn.topk_indices_buffer
        self.assertIs(buf0, buf1)

    def test_loader_isolates_draft_hf_config_from_multimodal_target(self):
        from copy import copy

        target_hf = SimpleNamespace(architectures=["Qwen4ExpForConditionalGeneration"], vision_config=object())
        target_text = SimpleNamespace(qwen4_has_itq_moe=True)
        draft_hf = SimpleNamespace(architectures=["Qwen4ExpMTP"])
        draft_text = SimpleNamespace(qwen4_has_itq_moe=False)
        target_mc = SimpleNamespace(hf_config=target_hf, hf_text_config=target_text)
        draft_mc = SimpleNamespace(hf_config=draft_hf, hf_text_config=draft_text)
        vllm_cfg = SimpleNamespace(model_config=target_mc)

        # Mirror loader.py isolation logic.
        local_vcfg = vllm_cfg
        if draft_mc is not local_vcfg.model_config:
            local_vcfg = copy(local_vcfg)
            local_vcfg.model_config = copy(local_vcfg.model_config)
            local_vcfg.model_config.hf_config = draft_mc.hf_config
            if hasattr(draft_mc, "hf_text_config"):
                local_vcfg.model_config.hf_text_config = draft_mc.hf_text_config

        self.assertIs(vllm_cfg.model_config.hf_config, target_hf)
        self.assertIs(vllm_cfg.model_config.hf_text_config, target_text)
        self.assertIs(local_vcfg.model_config.hf_config, draft_hf)
        self.assertIs(local_vcfg.model_config.hf_text_config, draft_text)

    def test_prepare_weights_fuses_and_casts_patch_embed_slices(self):
        from vllm_gguf_plugin.weights_adapter import qwen4 as q4_adapter

        adapter = q4_adapter.Qwen4GGUFAdapter(SimpleNamespace(get_text_config=lambda: SimpleNamespace()))
        adapter.load_spec = SimpleNamespace(
            weights_source=["dummy.gguf"],
            gguf_to_hf_name_map={},
            gguf_row_splits=None,
            gguf_row_concats=None,
            gguf_col_splits=None,
        )
        adapter._parameter_dtypes = {qv.PATCH_EMBED_PROJ: torch.bfloat16}
        t0 = torch.ones((4, 3, 2, 2), dtype=torch.float32)
        t1 = torch.full((4, 3, 2, 2), 3.0, dtype=torch.float32)

        # Dual temporal slices (t0 + t1 -> fused Conv3d cast to bf16).
        with patch.object(
            q4_adapter,
            "gguf_quant_weights_iterator_multi",
            return_value=iter([
                (qv.PATCH_EMBED_SLICES[0], t0),
                (qv.PATCH_EMBED_SLICES[1], t1),
            ]),
        ):
            out = list(adapter.prepare_weights(SimpleNamespace(dtype=torch.bfloat16)))
        self.assertEqual(len(out), 1)
        name, tensor = out[0]
        self.assertEqual(name, qv.PATCH_EMBED_PROJ)
        self.assertEqual(tensor.dtype, torch.bfloat16)
        self.assertEqual(tuple(tensor.shape), (4, 3, 2, 2, 2))
        self.assertTrue(torch.equal(tensor[:, :, 0], t0.bfloat16()))
        self.assertTrue(torch.equal(tensor[:, :, 1], t1.bfloat16()))

        # Single temporal slice (flushed after loop, also cast to bf16).
        with patch.object(
            q4_adapter,
            "gguf_quant_weights_iterator_multi",
            return_value=iter([(qv.PATCH_EMBED_SLICES[0], t0)]),
        ):
            out1 = list(adapter.prepare_weights(SimpleNamespace(dtype=torch.bfloat16)))
        self.assertEqual(len(out1), 1)
        self.assertEqual(out1[0][0], qv.PATCH_EMBED_PROJ)
        self.assertEqual(out1[0][1].dtype, torch.bfloat16)
        self.assertEqual(tuple(out1[0][1].shape), (4, 3, 1, 2, 2))

    def test_config_parser_selects_conditional_generation_only_with_vision_config(self):
        from vllm_gguf_plugin.config_parser import GGUFConfigParser

        class FakeConfig:
            def __init__(self, model_type, vision_config=None):
                self.model_type = model_type
                self.vision_config = vision_config
                self.updates = {}
                self._text = SimpleNamespace(model_type="qwen4_exp_text")

            def update(self, d):
                self.updates.update(d)

            def get_text_config(self):
                return self._text

        parser = GGUFConfigParser()
        for has_vision, expected_arch in (
            (True, "Qwen4ExpForConditionalGeneration"),
            (False, "Qwen4ExpForCausalLM"),
        ):
            cfg = FakeConfig("qwen4_exp" if has_vision else "qwen4_exp_text", object() if has_vision else None)
            with patch.object(parser, "_resolve_config_source", return_value="dummy_dir"), \
                 patch("vllm_gguf_plugin.config_parser.HFConfigParser.parse", return_value=({}, cfg)), \
                 patch("vllm_gguf_plugin.config_parser.is_gguf", return_value=False):
                cfg_dict, parsed = parser.parse("dummy_dir", trust_remote_code=False)
            self.assertEqual(cfg_dict["architectures"], [expected_arch])
            self.assertEqual(parsed.updates["architectures"], [expected_arch])


if __name__ == "__main__":
    unittest.main()
