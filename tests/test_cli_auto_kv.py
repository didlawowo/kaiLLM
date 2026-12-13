# SPDX-License-Identifier: Apache-2.0
"""Exercise automatic KV cache sizing for large --max-model-len in kaillm.cli."""

import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

from kaillm import cli


def _gguf_str(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _write_inkling_gguf(path: Path, *, legacy: bool = False, pad_bytes: int = 0) -> None:
    arch = "inkling2" if legacy else "inkling2_loop"
    entries: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _gguf_str(arch)),
        (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", 8)),
        (f"{arch}.attention.key_length", 4, struct.pack("<I", 128)),
    ]
    if legacy:
        pattern = [i % 6 != 5 for i in range(48)]
        entries.extend([
            ("inkling2.block_count", 4, struct.pack("<I", 48)),
            ("inkling2.num_loops", 4, struct.pack("<I", 3)),
            ("inkling2.attention.sliding_window_pattern", 9,
             struct.pack("<IQ", 7, len(pattern)) + struct.pack("<" + "?" * len(pattern), *pattern)),
        ])
    else:
        pattern = [i % 6 != 5 for i in range(24)]
        entries.extend([
            ("inkling2_loop.block_count", 4, struct.pack("<I", 24)),
            ("inkling2_loop.loop.start", 4, struct.pack("<I", 6)),
            ("inkling2_loop.loop.end", 4, struct.pack("<I", 18)),
            ("inkling2_loop.loop.count", 4, struct.pack("<I", 3)),
            ("inkling2_loop.attention.sliding_window_pattern", 9,
             struct.pack("<IQ", 7, len(pattern)) + struct.pack("<" + "?" * len(pattern), *pattern)),
        ])
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)))
    for key, kind, payload in entries:
        buf += _gguf_str(key) + struct.pack("<I", kind) + payload
    path.write_bytes(bytes(buf))
    if pad_bytes > len(buf):
        os.truncate(path, pad_bytes)


class AutoKvCacheSizingTest(unittest.TestCase):
    def _prepare_cmd(self, argv, gpu):
        args, forwarded = cli.parser().parse_known_args(argv)
        payload = Path(__file__).resolve().parents[1] / "runtime-source"
        with mock.patch.object(cli, "payload_root", return_value=payload), \
             mock.patch.object(cli, "query_gpu", return_value=gpu), \
             mock.patch.object(cli, "check_host_compiler", return_value=None):
            command, _ = cli.prepare_serve(args, forwarded)
        return command

    def _prepare(self, argv, gpu):
        command = self._prepare_cmd(argv, gpu)
        return int(command[command.index("--kv-cache-memory-bytes") + 1])

    def test_default_8k_context_auto_scales_to_available_vram(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling.gguf"
            _write_inkling_gguf(model, pad_bytes=8 * 1024**3)
            gpu_12g = {"compute_capability": "12.0", "total_memory_MiB": 12288, "free_memory_MiB": 12000, "name": "RTX 5070 12GB"}
            gpu_3090 = {"compute_capability": "8.6", "total_memory_MiB": 24576, "free_memory_MiB": 24300, "name": "RTX 3090"}
            gpu_5090 = {"compute_capability": "12.0", "total_memory_MiB": 32768, "free_memory_MiB": 32500, "name": "RTX 5090"}
            gpu_96g = {"compute_capability": "12.0", "total_memory_MiB": 98304, "free_memory_MiB": 97500, "name": "RTX PRO 6000"}

            kv_12 = self._prepare(["serve", str(model)], gpu_12g)
            kv_24 = self._prepare(["serve", str(model)], gpu_3090)
            kv_32 = self._prepare(["serve", str(model)], gpu_5090)
            kv_96 = self._prepare(["serve", str(model)], gpu_96g)

            # Scales DOWN safely on 12 GB (instead of hardcoded 4 GiB OOM on sm_120!)
            self.assertGreaterEqual(kv_12, int(1.0 * 2**30))
            self.assertLessEqual(kv_12, int(2.0 * 2**30))
            # Scales UP smoothly with available VRAM on 24/32/96 GB cards!
            self.assertGreater(kv_24, 10 * 2**30)
            self.assertGreater(kv_32, kv_24 + 6 * 2**30)
            self.assertGreater(kv_96, 70 * 2**30)

    def test_free_memory_and_gpu_mem_util_cap_auto_kv(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling.gguf"
            _write_inkling_gguf(model, pad_bytes=8 * 1024**3)
            gpu_busy = {"compute_capability": "8.6", "total_memory_MiB": 24576, "free_memory_MiB": 16384, "name": "RTX 3090"}
            gpu_idle = {"compute_capability": "8.6", "total_memory_MiB": 24576, "free_memory_MiB": 24576, "name": "RTX 3090"}
            kv_busy = self._prepare(["serve", str(model)], gpu_busy)
            kv_idle = self._prepare(["serve", str(model)], gpu_idle)
            self.assertLess(kv_busy, 6 * 2**30)
            self.assertGreater(kv_idle, 11 * 2**30)
            # Explicit --gpu-memory-utilization caps auto-KV budget cleanly
            kv_capped = self._prepare(["serve", str(model), "--gpu-memory-utilization", "0.60"], gpu_idle)
            self.assertLess(kv_capped, 5 * 2**30)

    def test_humming_dokidoki_dir_auto_kv_excludes_engram(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "dokidoki-24gb"
            d.mkdir()
            cfg = {
                "architectures": ["Qwen4ExpForConditionalGeneration"],
                "model_type": "qwen4_exp",
                "text_config": {
                    "num_hidden_layers": 40,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "full_attention_interval": 4,
                    "indexer_head_dim": 128,
                },
                "quantization_config": {"quant_method": "humming"},
            }
            (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            # Write a real safetensors header containing 20 GiB LM weight + 12 GiB CPU-offloaded Engram weight
            hdr = json.dumps({
                "model.layers.0.mlp.experts.weight": {"dtype": "U8", "shape": [1], "data_offsets": [0, 20 * 2**30]},
                "model.layers.1.ple.ple_embedding.ngram_embedding.weight": {
                    "dtype": "BF16", "shape": [1], "data_offsets": [20 * 2**30, 32 * 2**30]
                },
            }).encode("utf-8")
            shard = d / "model-00001-of-00001.safetensors"
            with open(shard, "wb") as f:
                f.write(struct.pack("<Q", len(hdr)))
                f.write(hdr)
            os.truncate(shard, 32 * 2**30 + 8 + len(hdr))
            self.assertEqual(cli._safetensors_vram_weight_bytes(d), 20 * 2**30)
            gpu_32g = {"compute_capability": "12.0", "total_memory_MiB": 32768, "free_memory_MiB": 32500, "name": "RTX 5090"}
            kv = self._prepare(["serve", str(d), "--max-model-len", "32768", "--plan", "balanced"], gpu_32g)
            # 32 GiB - 20*1.08 (=21.6) - 3.0 ≈ 7.1 GiB KV (would have failed if 12 GiB Engram were counted!)
            self.assertGreaterEqual(kv, 6 * 2**30)
            self.assertLessEqual(kv, 8 * 2**30)

    def test_cli_forwards_plan_and_act_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling.gguf"
            _write_inkling_gguf(model, pad_bytes=8 * 1024**3)
            gpu_3090 = {"compute_capability": "8.6", "total_memory_MiB": 24576, "name": "RTX 3090"}
            cmd = self._prepare_cmd(
                ["serve", str(model), "--plan", "balanced", "--act", "i8", "--loop-breaker", "hmm3"],
                gpu_3090,
            )
            self.assertEqual(cmd[cmd.index("--plan") + 1], "balanced")
            self.assertEqual(cmd[cmd.index("--activation-quant") + 1], "i8")
            self.assertEqual(cmd[cmd.index("--loop-breaker") + 1], "hmm3")

    def test_query_gpu_parses_four_column_free_memory(self):
        from types import SimpleNamespace
        resp = SimpleNamespace(stdout="12.0, 97887, 85000, RTX PRO 6000\n")
        with mock.patch.object(cli.subprocess, "run", return_value=resp):
            info = cli.query_gpu("0")
        self.assertEqual(info, {
            "compute_capability": "12.0",
            "total_memory_MiB": 97887,
            "free_memory_MiB": 85000,
            "name": "RTX PRO 6000",
        })

    def test_large_context_auto_sizes_on_24gb_rtx3090(self):
        with tempfile.TemporaryDirectory() as tmp:
            for legacy in (False, True):
                model = Path(tmp) / f"inkling_{legacy}.gguf"
                _write_inkling_gguf(model, legacy=legacy, pad_bytes=11_998_715_360)
                gpu_3090 = {"compute_capability": "8.6", "total_memory_MiB": 24576, "name": "RTX 3090"}
                kv = self._prepare(["serve", str(model), "--max-model-len", "131072"], gpu_3090)
                self.assertGreaterEqual(kv, int(5.8 * 2**30))
                self.assertLessEqual(kv, int(9.5 * 2**30))

    def test_explicit_kv_cache_override_is_always_respected(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling.gguf"
            _write_inkling_gguf(model, pad_bytes=12 * 1024**3)
            gpu_3090 = {"compute_capability": "8.6", "total_memory_MiB": 24576, "name": "RTX 3090"}
            kv = self._prepare(
                ["serve", str(model), "--max-model-len", "131072", "--kv-cache-memory-bytes", "4294967296"],
                gpu_3090,
            )
            self.assertEqual(kv, 4294967296)

    def test_insufficient_vram_raises_actionable_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling_q3km.gguf"
            _write_inkling_gguf(model, pad_bytes=12 * 1024**3)
            gpu_16g = {"compute_capability": "8.6", "total_memory_MiB": 16384, "name": "RTX 4060 Ti 16GB"}
            with self.assertRaisesRegex(ValueError, r"131072.*--kv-cache-memory-bytes.*--cpu-fit"):
                self._prepare(["serve", str(model), "--max-model-len", "131072"], gpu_16g)

    def test_cpu_fit_and_compressed_kv_bypass_vram_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling_q3km.gguf"
            _write_inkling_gguf(model, pad_bytes=12 * 1024**3)
            gpu_16g = {"compute_capability": "8.6", "total_memory_MiB": 16384, "name": "RTX 16GB"}
            self.assertEqual(
                self._prepare(["serve", str(model), "--max-model-len", "131072", "--cpu-fit", "128k"], gpu_16g),
                2 * 2**30,
            )
            kv_tq = self._prepare(
                ["serve", str(model), "--max-model-len", "131072", "--kv-cache-dtype", "turboquant_k8v4"], gpu_16g
            )
            # Compressed KV bypasses the BF16 min_kv rejection and auto-sizes cleanly to fit available VRAM (~1.19 GiB)
            self.assertGreaterEqual(kv_tq, int(1.0 * 2**30))
            self.assertLessEqual(kv_tq, int(1.5 * 2**30))

    def test_dspark_32k_accounts_for_drafter_kv_and_spec_conv(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling.gguf"
            _write_inkling_gguf(model, pad_bytes=11_998_715_360)
            gpu_3090 = {"compute_capability": "8.6", "total_memory_MiB": 24576, "name": "RTX 3090"}
            kv = self._prepare(
                ["serve", str(model), "--dspark", "/tmp/drafter.gguf", "--max-model-len", "32768"],
                gpu_3090,
            )
            self.assertGreaterEqual(kv, int(2.2 * 2**30))

    def test_spark_uma_scales_without_total_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling.gguf"
            _write_inkling_gguf(model, pad_bytes=12 * 1024**3)
            gpu_spark = {"compute_capability": "12.1", "total_memory_MiB": None, "name": "NVIDIA GB10"}
            kv = self._prepare(["serve", str(model), "--max-model-len", "131072"], gpu_spark)
            self.assertGreaterEqual(kv, int(6.5 * 2**30))


if __name__ == "__main__":
    unittest.main()
