# SPDX-License-Identifier: Apache-2.0
"""Unit tests for kaiLLM `--consensus` single-pass multi-stream consensus serving."""

import asyncio
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime-source"))

from kaillm import cli
from vllm_gguf_plugin import consensus, serve, serving_defaults


def _gguf_str(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _write_inkling_gguf(path: Path) -> None:
    entries = [("general.architecture", 8, _gguf_str("inkling2_loop"))]
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)))
    for key, kind, payload in entries:
        buf += _gguf_str(key) + struct.pack("<I", kind) + payload
    path.write_bytes(bytes(buf))


def _make_chat_response(
    req_id: str,
    content: str,
    *,
    reasoning: str | None = None,
    finish_reason: str = "stop",
    topk_per_token: list[list[float]] | None = None,
    tool_calls: list | None = None,
):
    lp_steps = []
    for step_lps in (topk_per_token or [[-0.05, -3.5, -5.0, -7.0]] * 12):
        top = [SimpleNamespace(token=f"t{j}", logprob=v) for j, v in enumerate(step_lps)]
        lp_steps.append(SimpleNamespace(token="t0", logprob=step_lps[0], top_logprobs=top))
    msg = SimpleNamespace(
        role="assistant",
        content=content,
        reasoning=reasoning,
        tool_calls=tool_calls or [],
    )
    ch = SimpleNamespace(
        index=0,
        message=msg,
        logprobs=SimpleNamespace(content=lp_steps),
        finish_reason=finish_reason,
        stop_reason=None,
    )
    return SimpleNamespace(
        id=f"chatcmpl-{req_id}",
        created=1700000000,
        model="kaillm",
        choices=[ch],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=len(lp_steps), total_tokens=20 + len(lp_steps)),
    )


class ConsensusCLITest(unittest.TestCase):
    def _prepare(self, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.gguf"
            _write_inkling_gguf(model)
            argv = serve._normalize_argv([
                str(model), "--kv-cache-memory-bytes", "1048576", "--spec-tokens", "0", *extra,
            ])
            args = serve.parser().parse_args(argv)
            family = serving_defaults.inspect(model)
            target = {"conditional_adapter": None, "environment": {}}
            return serve.prepare_command(args, target, family=family)

    def test_bare_consensus_defaults_and_auto_prefix_cache(self):
        prep = self._prepare("--consensus")
        cmd = prep["command"]
        env = prep["environment"]
        self.assertEqual(prep["consensus_streams"], 5)
        self.assertIn("--enable-prefix-caching", cmd)
        self.assertNotIn("--no-enable-prefix-caching", cmd)
        self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "8")
        self.assertEqual(env["KAILLM_CONSENSUS_STREAMS"], "5")
        self.assertEqual(env["KAILLM_CONSENSUS_STRATEGY"], "auto")
        self.assertEqual(env["KAILLM_CONSENSUS_PORTFOLIO"], "diverse")
        self.assertEqual(env["KAILLM_CONSENSUS_EARLY_STOP"], "1")
        self.assertEqual(env["KAILLM_CONSENSUS_TOP_LOGPROBS"], "20")
        self.assertEqual(env["KAILLM_CONSENSUS_SPEC_ACTIVE"], "0")

    def test_bare_consensus_before_positional_model_does_not_swallow_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.gguf"
            _write_inkling_gguf(model)
            argv = serve._normalize_argv([
                "--consensus", str(model), "--kv-cache-memory-bytes", "1048576", "--spec-tokens", "0",
            ])
            args = serve.parser().parse_args(argv)
            self.assertEqual(args.model, str(model))
            self.assertEqual(args.consensus, 5)

    def test_consensus_auto_bumps_max_num_seqs_and_respects_no_prefix_cache(self):
        prep = self._prepare(
            "--consensus", "12", "--max-num-seqs", "4",
            "--no-enable-prefix-caching", "--consensus-strategy", "deepconf",
            "--no-consensus-early-stop",
        )
        cmd = prep["command"]
        env = prep["environment"]
        self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "12")
        self.assertIn("--no-enable-prefix-caching", cmd)
        self.assertNotIn("--enable-prefix-caching", cmd)
        self.assertEqual(env["KAILLM_CONSENSUS_STREAMS"], "12")
        self.assertEqual(env["KAILLM_CONSENSUS_STRATEGY"], "deepconf")
        self.assertEqual(env["KAILLM_CONSENSUS_EARLY_STOP"], "0")

    def test_consensus_disabled_leaves_env_and_prefix_cache_unchanged(self):
        prep = self._prepare()
        self.assertEqual(prep["consensus_streams"], 0)
        self.assertIn("--no-enable-prefix-caching", prep["command"])
        self.assertNotIn("KAILLM_CONSENSUS_STREAMS", prep["environment"])

    def test_consensus_validation_errors(self):
        with self.assertRaisesRegex(ValueError, "at least 2"):
            self._prepare("--consensus", "1")
        with self.assertRaisesRegex(ValueError, "cannot be combined with --dspine"):
            self._prepare("--consensus", "4", "--dspine", "repo/drafter")
        with self.assertRaisesRegex(ValueError, "between 0 and 20"):
            self._prepare("--consensus", "4", "--consensus-top-logprobs", "25")

    def test_consensus_with_speculative_config_sets_spec_active(self):
        spec = json.dumps({"method": "dflash", "model": "/tmp/d", "num_speculative_tokens": 5})
        prep = self._prepare("--consensus", "5", "--speculative-config", spec)
        self.assertEqual(prep["environment"]["KAILLM_CONSENSUS_SPEC_ACTIVE"], "1")

    def test_cli_prepare_serve_bumps_max_num_seqs_for_large_consensus(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling.gguf"
            _write_inkling_gguf(model)
            args, forwarded = cli.parser().parse_known_args(["serve", str(model), "--consensus", "10"])
            payload = Path(__file__).resolve().parents[1] / "runtime-source"
            gpu = {"compute_capability": "8.6", "total_memory_MiB": 24576, "name": "RTX 3090"}
            with mock.patch.object(cli, "payload_root", return_value=payload), \
                 mock.patch.object(cli, "query_gpu", return_value=gpu), \
                 mock.patch.object(cli, "check_host_compiler", return_value=None):
                command, _ = cli.prepare_serve(args, forwarded)
            self.assertEqual(command[command.index("--max-num-seqs") + 1], "10")
            self.assertIn("--consensus", command)


class ConsensusScoringAndPortfolioTest(unittest.TestCase):
    def test_t10_centered_diverse_portfolio_and_spec_safe_clone(self):
        # Default T=1.0, top_p=1.0 centers symmetrically in the healthy high-entropy regime
        p5 = consensus.build_portfolio(5, mode="diverse", base_temp=1.0, base_top_p=1.0, spec_active=True, base_seed=100)
        self.assertEqual([s["temperature"] for s in p5], [0.9, 0.95, 1.0, 1.05, 1.1])
        self.assertEqual([s["top_p"] for s in p5], [0.95, 0.975, 1.0, 1.0, 1.0])
        self.assertTrue(all(s["top_k"] == 0 for s in p5))
        self.assertEqual([s["presence_penalty"] for s in p5], [0.0, 0.0, 0.0, 0.03, 0.06])
        self.assertTrue(all(s["min_p"] == 0.0 for s in p5))
        self.assertEqual([s["seed"] for s in p5], [100, 101, 102, 103, 104])
        # Stream #2 is the exact official canonical T=1.0, top_p=1.0, top_k=0, pp=0.0 draw
        self.assertEqual(p5[2]["role"], "canonical")

        # K=7 at T=1.0 also centers stream #3 at exact T=1.0, top_p=1.0, top_k=0, pp=0.0
        p7 = consensus.build_portfolio(7, mode="diverse", base_temp=1.0, base_top_p=1.0, spec_active=True)
        self.assertEqual(len(p7), 7)
        self.assertEqual(p7[0]["temperature"], 0.9)
        self.assertEqual(p7[3]["temperature"], 1.0)
        self.assertEqual(p7[3]["top_p"], 1.0)
        self.assertEqual(p7[3]["presence_penalty"], 0.0)
        self.assertEqual(p7[6]["temperature"], 1.1)
        self.assertTrue(all(s["top_k"] == 0 and s["min_p"] == 0.0 for s in p7))

        # Respects caller base_temp (e.g. T=0.6 centers in [0.50, 0.70])
        p_low = consensus.build_portfolio(5, mode="diverse", base_temp=0.6, base_top_p=0.95, spec_active=False)
        self.assertEqual([s["temperature"] for s in p_low], [0.5, 0.55, 0.6, 0.65, 0.7])
        self.assertEqual(p_low[2]["top_p"], 0.95)

        # Spec-active clone suppresses caller min_p > 0 while non-spec clone preserves it
        req = SimpleNamespace(
            request_id="r1", temperature=1.0, top_p=1.0, top_k=0,
            min_p=0.05, presence_penalty=0.0, seed=7, stream=False, stream_options=None,
            logprobs=False, top_logprobs=0,
        )
        c_spec = consensus._clone_stream_request(req, p5[2], stream_idx=2, base_req_id="r1", is_chat=True, top_logprobs=20, spec_active=True)
        c_std = consensus._clone_stream_request(req, p5[2], stream_idx=2, base_req_id="r1", is_chat=True, top_logprobs=20, spec_active=False)
        self.assertEqual(c_spec.min_p, 0.0)
        self.assertEqual(c_std.min_p, 0.05)

    def test_portfolio_sizes_and_modes(self):
        for k in (2, 3, 4, 5, 7, 8):
            for mode in consensus.VALID_PORTFOLIOS:
                p = consensus.build_portfolio(k, mode=mode, spec_active=True)
                self.assertEqual(len(p), k)
                self.assertTrue(all(s["min_p"] == 0.0 for s in p))
                self.assertTrue(all(s["top_k"] == 0 for s in p))

    def test_deepconf_confidence_ordering_and_clamping(self):
        peaked = consensus.compute_confidence_metrics(
            [-0.02] * 20,
            [[-0.02, -4.5, -6.0, -8.0, -9999.0]] * 20,
        )
        uncertain = consensus.compute_confidence_metrics(
            [-1.5] * 20,
            [[-1.5, -1.6, -1.7, -1.8, -1.9]] * 20,
        )
        self.assertGreater(peaked["self_certainty"], uncertain["self_certainty"])
        self.assertGreater(peaked["lgc"], uncertain["lgc"])
        self.assertGreater(peaked["deepconf_composite"], uncertain["deepconf_composite"])
        # Clamping prevents -9999 from creating absurd values (> 30)
        self.assertLess(peaked["self_certainty"], 30.0)

    def test_structured_answer_extraction(self):
        ans, kind = consensus.extract_structured_answer("Step 1...\nANSWER: C", "")
        self.assertEqual((ans, kind), ("C", "mcq"))
        ans, kind = consensus.extract_structured_answer(r"Therefore $\boxed{\frac{1}{2}}$.", "")
        self.assertEqual((ans, kind), ("1/2", "boxed"))
        ans_short, _ = consensus.extract_structured_answer(r"$\boxed{\frac14}$", "")
        self.assertEqual(ans_short, "1/4")
        ans_units, _ = consensus.extract_structured_answer(r"$\boxed{550 \text{ gallons}}$", "")
        self.assertEqual(ans_units, "550")
        ans_in, _ = consensus.extract_structured_answer(r"$\boxed{x \in [-2, 7]}$", "")
        self.assertEqual(ans_in, "[-2,7]")
        tc = SimpleNamespace(function=SimpleNamespace(name="search", arguments='{"b": 2, "a": 1}'))
        ans, kind = consensus.extract_structured_answer("", "", tool_calls=[tc])
        self.assertEqual(kind, "tool")
        self.assertEqual(ans, '[["search","{\\"a\\":1,\\"b\\":2}"]]')
        ans, kind = consensus.extract_structured_answer("Write a haiku about clouds.", "")
        self.assertEqual((ans, kind), (None, "none"))

    def test_open_ended_mbr_rejects_broken_ast_and_loops(self):
        good_code = "```python\ndef add(a, b):\n    return a + b\n```"
        good_code2 = "```python\ndef add(x, y):\n    # sum two numbers\n    return x + y\n```"
        bad_ast = "```python\ndef add(a, b)\n    return a + b\n```"
        loop_txt = ("Wait let me recheck this calculation again. " * 25)
        cands = [
            consensus.ConsensusCandidate(
                0, "anchor", None, bad_ast, "", "stop",
                {"deepconf_composite": 9.0, "self_certainty": 9.0, "lgc": 9.0, "mean_tok_lp": -0.05},
                None, "none", False, True, False, 1.0,
            ),
            consensus.ConsensusCandidate(
                1, "balanced", None, good_code, "", "stop",
                {"deepconf_composite": 6.5, "self_certainty": 6.5, "lgc": 6.5, "mean_tok_lp": -0.1},
                None, "none", False, True, True, 1.1,
            ),
            consensus.ConsensusCandidate(
                2, "explorer", None, good_code2, "", "stop",
                {"deepconf_composite": 6.0, "self_certainty": 6.0, "lgc": 6.0, "mean_tok_lp": -0.15},
                None, "none", False, True, True, 1.2,
            ),
            consensus.ConsensusCandidate(
                3, "high_div", None, loop_txt, "", "length",
                {"deepconf_composite": 12.0, "self_certainty": 12.0, "lgc": 12.0, "mean_tok_lp": -0.01},
                None, "none", True, False, False, 3.0,
            ),
        ]
        win = consensus.select_winner(cands, strategy="auto")
        self.assertIn(win, (1, 2))

    def test_code_mbr_clusters_renamed_algorithms_rejects_stubs_and_ignores_reasoning_boxed(self):
        # Two streams implement the SAME binary search with renamed vars & totally different prose/comments,
        # vs one outlier algorithm with slightly higher confidence and one stub `pass` implementation!
        bs_1 = (
            "Here is an O(log n) binary search implementation with detailed notes:\n"
            "```python\ndef search(nums, target):\n"
            "    # standard binary search\n"
            "    left, right = 0, len(nums) - 1\n"
            "    while left <= right:\n"
            "        mid = (left + right) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        elif nums[mid] < target:\n"
            "            left = mid + 1\n"
            "        else:\n"
            "            right = mid - 1\n"
            "    return -1\n```"
        )
        bs_2 = (
            "```python\ndef search(arr, x):\n"
            "    lo, hi = 0, len(arr) - 1\n"
            "    while lo <= hi:\n"
            "        m = (lo + hi) // 2\n"
            "        if arr[m] == x:\n"
            "            return m\n"
            "        elif arr[m] < x:\n"
            "            lo = m + 1\n"
            "        else:\n"
            "            hi = m - 1\n"
            "    return -1\n```"
        )
        wrong_linear = (
            "Here is an O(log n) binary search implementation with detailed notes:\n"
            "```python\ndef search(nums, target):\n"
            "    return sum(nums) - target\n```"
        )
        stub_impl = "```python\ndef search(nums, target):\n    raise NotImplementedError\n```"

        # Verify code_similarity clusters bs_1 & bs_2 far closer than wrong_linear despite matching prose
        info1 = consensus.analyze_python_code(bs_1)
        info2 = consensus.analyze_python_code(bs_2)
        info_w = consensus.analyze_python_code(wrong_linear)
        info_s = consensus.analyze_python_code(stub_impl)
        self.assertTrue(info1["ast_ok"] and not info1["has_stub"])
        self.assertTrue(info_s["has_stub"])
        self.assertGreater(consensus.code_similarity(info1, info2), consensus.code_similarity(info1, info_w) + 0.25)

        # Even if reasoning contains \boxed{...} (common on SciCode!), coding must route to code MBR!
        ans_scicode, kind_scicode = consensus.extract_structured_answer(bs_1, r"Derived $\boxed{E_0 = 0.5}$.")
        self.assertEqual((ans_scicode, kind_scicode), (None, "none"))

        cands = [
            consensus.ConsensusCandidate(
                0, "anchor", None, stub_impl, "", "stop",
                {"deepconf_composite": 12.0, "self_certainty": 12.0, "tail_conf": 12.0, "lgc": 11.0, "mean_tok_lp": -0.01},
                None, "none", False, True, True, 1.0,
            ),
            consensus.ConsensusCandidate(
                1, "conservative", None, bs_1, r"$\boxed{1}$", "stop",
                {"deepconf_composite": 8.0, "self_certainty": 8.0, "tail_conf": 8.0, "lgc": 7.5, "mean_tok_lp": -0.15},
                None, "none", False, True, True, 1.1,
            ),
            consensus.ConsensusCandidate(
                2, "balanced", None, bs_2, r"$\boxed{2}$", "stop",
                {"deepconf_composite": 8.1, "self_certainty": 8.1, "tail_conf": 8.1, "lgc": 7.6, "mean_tok_lp": -0.14},
                None, "none", False, True, True, 1.2,
            ),
            consensus.ConsensusCandidate(
                3, "explorer", None, wrong_linear, r"$\boxed{3}$", "stop",
                {"deepconf_composite": 8.4, "self_certainty": 8.4, "tail_conf": 8.4, "lgc": 8.0, "mean_tok_lp": -0.12},
                "3", "boxed", False, True, True, 1.3,
            ),
        ]
        win = consensus.select_winner(cands, strategy="auto")
        self.assertIn(win, (1, 2))

    def test_clean_stop_with_content_strictly_outranks_truncated_empty_content(self):
        # 4 truncated streams with empty content (high confidence in thinking) vs 1 clean stop stream
        cands_open = [
            consensus.ConsensusCandidate(
                i, f"s{i}", None, "", "long unfinished thinking " * 20, "length",
                {"deepconf_composite": 11.5, "self_certainty": 11.5, "lgc": 11.5, "mean_tok_lp": -0.02},
                None, "none", False, False, False, 5.0,
            )
            for i in range(4)
        ] + [
            consensus.ConsensusCandidate(
                4, "high_div", None, "Here is the complete answer.", "concise reasoning", "stop",
                {"deepconf_composite": 8.0, "self_certainty": 8.0, "lgc": 8.0, "mean_tok_lp": -0.2},
                None, "none", False, False, False, 2.0,
            )
        ]
        self.assertEqual(consensus.select_winner(cands_open, strategy="auto"), 4)
        self.assertEqual(consensus.select_winner(cands_open, strategy="mbr"), 4)
        self.assertEqual(consensus.select_winner(cands_open, strategy="bon"), 4)

        # Structured vote: 1 clean completed stream answering B beats 3 truncated empty-content thinking streams
        cands_mcq = [
            consensus.ConsensusCandidate(
                i, f"s{i}", None, "", "maybe ANSWER: A ...", "length",
                {"deepconf_composite": 11.0, "self_certainty": 11.0, "lgc": 11.0, "mean_tok_lp": -0.03},
                "A", "mcq", False, False, False, 5.0,
            )
            for i in range(3)
        ] + [
            consensus.ConsensusCandidate(
                3, "balanced", None, "ANSWER: B", "clean reasoning", "stop",
                {"deepconf_composite": 9.0, "self_certainty": 9.0, "lgc": 9.0, "mean_tok_lp": -0.1},
                "B", "mcq", False, False, False, 2.0,
            )
        ]
        self.assertEqual(consensus.select_winner(cands_mcq, strategy="auto"), 3)
        self.assertEqual(consensus.select_winner(cands_mcq, strategy="deepconf"), 3)

    def test_regularized_z_weights_preserve_three_to_two_majority_under_tiny_std(self):
        # Mirrors real GPQA #92: 3 streams vote B, 2 vote C with nearly identical confidence (std < 0.25)
        cands = [
            consensus.ConsensusCandidate(
                0, "anchor", None, "ANSWER: B", "", "stop",
                {"deepconf_composite": 10.52, "self_certainty": 11.35, "tail_conf": 10.75, "lgc": 9.84, "mean_tok_lp": -0.3},
                "B", "mcq", False, False, False, 1.0,
            ),
            consensus.ConsensusCandidate(
                1, "conservative", None, "ANSWER: B", "", "stop",
                {"deepconf_composite": 10.56, "self_certainty": 11.40, "tail_conf": 11.28, "lgc": 9.24, "mean_tok_lp": -0.3},
                "B", "mcq", False, False, False, 1.1,
            ),
            consensus.ConsensusCandidate(
                2, "balanced", None, "ANSWER: B", "", "stop",
                {"deepconf_composite": 10.66, "self_certainty": 10.75, "tail_conf": 12.05, "lgc": 9.29, "mean_tok_lp": -0.3},
                "B", "mcq", False, False, False, 1.2,
            ),
            consensus.ConsensusCandidate(
                3, "explorer", None, "ANSWER: C", "", "stop",
                {"deepconf_composite": 10.86, "self_certainty": 11.01, "tail_conf": 12.22, "lgc": 9.48, "mean_tok_lp": -0.3},
                "C", "mcq", False, False, False, 1.3,
            ),
            consensus.ConsensusCandidate(
                4, "high_div", None, "ANSWER: C", "", "stop",
                {"deepconf_composite": 10.39, "self_certainty": 10.87, "tail_conf": 10.96, "lgc": 9.57, "mean_tok_lp": -0.3},
                "C", "mcq", False, False, False, 1.4,
            ),
        ]
        win_auto = consensus.select_winner(cands, strategy="auto")
        win_dc = consensus.select_winner(cands, strategy="deepconf")
        self.assertEqual(cands[win_auto].answer, "B")
        self.assertEqual(cands[win_dc].answer, "B")

    def test_bounded_confidence_weights_preserve_two_to_one_clean_majority(self):
        # Mirrors Q1_0_XS gpqa_18/gpqa_25: 2 clean agreeing streams MUST NOT be overruled by 1 overconfident stream
        cands = [
            consensus.ConsensusCandidate(
                0, "balanced", None, "ANSWER: A", "", "stop",
                {"deepconf_composite": 12.2, "self_certainty": 11.2, "tail_conf": 13.3, "lgc": 9.5, "mean_tok_lp": -0.2},
                "A", "mcq", False, False, False, 1.0,
            ),
            consensus.ConsensusCandidate(
                1, "explorer", None, "ANSWER: B", "", "stop",
                {"deepconf_composite": 10.6, "self_certainty": 10.4, "tail_conf": 11.7, "lgc": 8.9, "mean_tok_lp": -0.3},
                "B", "mcq", False, False, False, 1.1,
            ),
            consensus.ConsensusCandidate(
                2, "high_div", None, "ANSWER: B", "", "stop",
                {"deepconf_composite": 10.5, "self_certainty": 10.3, "tail_conf": 11.8, "lgc": 8.8, "mean_tok_lp": -0.3},
                "B", "mcq", False, False, False, 1.2,
            ),
        ]
        self.assertEqual(cands[consensus.select_winner(cands, strategy="auto")].answer, "B")
        self.assertEqual(cands[consensus.select_winner(cands, strategy="self_certainty")].answer, "B")
        self.assertEqual(cands[consensus.select_winner(cands, strategy="deepconf")].answer, "B")


class ConsensusAsyncServingTest(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_batch_distinct_ids_early_stop_and_logprob_strip(self):
        seen_calls = []
        cancelled = []

        class FakeChatServing:
            model_config = SimpleNamespace(max_logprobs=20)
            engine_client = SimpleNamespace(vllm_config=SimpleNamespace(speculative_config={"method": "dflash"}))

            async def create_chat_completion(self, request, raw_request=None):
                seen_calls.append({
                    "request_id": request.request_id,
                    "temperature": request.temperature,
                    "min_p": request.min_p,
                    "logprobs": request.logprobs,
                    "top_logprobs": request.top_logprobs,
                    "x_req_id": raw_request.headers.get("X-Request-Id") if raw_request else None,
                })
                # Streams 0, 1, 2 reach quorum "B" quickly; streams 3, 4 stall and must be cancelled!
                if request.request_id.endswith(("-c0", "-c1", "-c2")):
                    await asyncio.sleep(0.01)
                    lps = [[-0.05, -4.0, -6.0]] * 12 if request.request_id.endswith("-c1") else [[-0.4, -2.0, -3.0]] * 12
                    return _make_chat_response(request.request_id, "Reasoning...\nANSWER: B", topk_per_token=lps)
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    cancelled.append(request.request_id)
                    raise
                return _make_chat_response(request.request_id, "ANSWER: D")

        consensus.wrap_chat_serving_cls(FakeChatServing)
        srv = FakeChatServing()
        req = SimpleNamespace(
            request_id="req123",
            temperature=0.6,
            top_p=0.95,
            top_k=0,
            min_p=0.05,
            presence_penalty=0.0,
            seed=42,
            n=1,
            stream=False,
            stream_options=None,
            logprobs=False,
            top_logprobs=0,
            max_tokens=256,
            vllm_xargs=None,
        )
        raw_req = SimpleNamespace(headers={"X-Request-Id": "hdr-abc"})
        env = {
            "KAILLM_CONSENSUS_STREAMS": "5",
            "KAILLM_CONSENSUS_STRATEGY": "auto",
            "KAILLM_CONSENSUS_EARLY_STOP": "1",
            "KAILLM_CONSENSUS_TOP_LOGPROBS": "20",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            resp = await srv.create_chat_completion(req, raw_req)

        # All 5 streams launched with distinct IDs, distinct X-Request-Id headers, and spec-safe min_p=0
        self.assertEqual(len(seen_calls), 5)
        self.assertEqual(len({c["request_id"] for c in seen_calls}), 5)
        self.assertEqual(len({c["x_req_id"] for c in seen_calls}), 5)
        self.assertEqual(len({c["temperature"] for c in seen_calls}), 5)
        self.assertTrue(all(c["min_p"] == 0.0 for c in seen_calls))
        self.assertTrue(all(c["logprobs"] is True and c["top_logprobs"] == 20 for c in seen_calls))
        # Both slow stragglers cancelled by early-stop quorum
        self.assertEqual(len(cancelled), 2)
        # Winner is clean, ID suffix stripped, internal logprobs stripped because client didn't ask
        self.assertIn("ANSWER: B", resp.choices[0].message.content)
        self.assertEqual(resp.id, "chatcmpl-req123")
        self.assertIsNone(resp.choices[0].logprobs)

    async def test_early_stop_waits_on_disputed_three_to_one_split(self):
        completed = []

        class FakeChatServing:
            model_config = SimpleNamespace(max_logprobs=20)

            async def create_chat_completion(self, request, raw_request=None):
                idx = int(request.request_id.rsplit("-c", 1)[1])
                if idx in (0, 1, 2):
                    await asyncio.sleep(0.01)
                    completed.append(idx)
                    return _make_chat_response(request.request_id, "ANSWER: A")
                if idx == 3:
                    # Finishes BEFORE stream 2 so we get a 3-1 disputed split
                    await asyncio.sleep(0.005)
                    completed.append(idx)
                    return _make_chat_response(request.request_id, "ANSWER: B")
                await asyncio.sleep(0.04)
                completed.append(idx)
                return _make_chat_response(request.request_id, "ANSWER: B")

        consensus.wrap_chat_serving_cls(FakeChatServing)
        srv = FakeChatServing()
        req = SimpleNamespace(
            request_id="disp1", temperature=0.6, top_p=0.95, top_k=0, min_p=0.0,
            presence_penalty=0.0, seed=1, n=1, stream=False, stream_options=None,
            logprobs=False, top_logprobs=0, max_tokens=128, vllm_xargs=None,
        )
        with mock.patch.dict(os.environ, {"KAILLM_CONSENSUS_STREAMS": "5", "KAILLM_CONSENSUS_EARLY_STOP": "1"}):
            resp = await srv.create_chat_completion(req, None)
        # All 5 streams must finish on a disputed 3-1 split (no premature cancel of stream 4!)
        self.assertEqual(sorted(completed), [0, 1, 2, 3, 4])
        self.assertIn("ANSWER: A", resp.choices[0].message.content)

    async def test_per_request_opt_out_bypasses_consensus(self):
        calls = 0

        class FakeChatServing:
            async def create_chat_completion(self, request, raw_request=None):
                nonlocal calls
                calls += 1
                return _make_chat_response(request.request_id, "single")

        consensus.wrap_chat_serving_cls(FakeChatServing)
        srv = FakeChatServing()
        env = {"KAILLM_CONSENSUS_STREAMS": "5"}
        with mock.patch.dict(os.environ, env, clear=False):
            # Opt-out via vllm_xargs
            req1 = SimpleNamespace(request_id="r1", n=1, vllm_xargs={"consensus": 0}, max_tokens=64)
            await srv.create_chat_completion(req1, None)
            # Opt-out via HTTP header
            req2 = SimpleNamespace(request_id="r2", n=1, vllm_xargs=None, max_tokens=64)
            raw2 = SimpleNamespace(headers={"x-kaillm-consensus": "false"})
            await srv.create_chat_completion(req2, raw2)
            # Opt-out via n > 1
            req3 = SimpleNamespace(request_id="r3", n=3, vllm_xargs=None, max_tokens=64)
            await srv.create_chat_completion(req3, None)
        self.assertEqual(calls, 3)

    async def test_completion_wrapper_handles_single_prompt_and_skips_prompt_array(self):
        seen = []

        class FakeCompletionServing:
            async def create_completion(self, request, raw_request=None):
                seen.append(request.temperature)
                ch = SimpleNamespace(
                    index=0,
                    text="ANSWER: A",
                    logprobs=SimpleNamespace(token_logprobs=[-0.1] * 5, top_logprobs=[{"a": -0.1, "b": -4.0}] * 5),
                    finish_reason="stop",
                    stop_reason=None,
                )
                return SimpleNamespace(id="cmpl-1", created=1, model="m", choices=[ch], usage=None)

        consensus.wrap_completion_serving_cls(FakeCompletionServing)
        srv = FakeCompletionServing()
        env = {"KAILLM_CONSENSUS_STREAMS": "3", "KAILLM_CONSENSUS_EARLY_STOP": "0"}
        with mock.patch.dict(os.environ, env, clear=False):
            # Single prompt -> runs 3 diverse streams
            req_single = SimpleNamespace(prompt="2+2?", temperature=0.6, top_p=0.95, n=1, logprobs=None, stream=False)
            resp = await srv.create_completion(req_single, None)
            self.assertEqual(len(seen), 3)
            self.assertIsNone(resp.choices[0].logprobs)
            # Prompt array -> bypassed (1 call)
            seen.clear()
            req_arr = SimpleNamespace(prompt=["p1", "p2"], temperature=0.6, top_p=0.95, n=1, logprobs=None, stream=False)
            await srv.create_completion(req_arr, None)
            self.assertEqual(len(seen), 1)

    async def test_streaming_chat_adapter_emits_valid_sse_chunks_and_usage(self):
        import types

        class _FakeModel:
            def __init__(self, **kw):
                self._kw = kw

            def model_dump_json(self, exclude_none=False, exclude_unset=False):
                def _conv(v):
                    if isinstance(v, _FakeModel):
                        return {k: _conv(val) for k, val in v._kw.items() if not (exclude_none and val is None)}
                    if isinstance(v, SimpleNamespace):
                        return vars(v)
                    if isinstance(v, list):
                        return [_conv(x) for x in v]
                    return v
                return json.dumps(_conv(self))

        fake_gen_proto = types.ModuleType("vllm.entrypoints.generate.base.protocol")
        fake_gen_proto.DeltaFunctionCall = _FakeModel
        fake_gen_proto.DeltaMessage = _FakeModel
        fake_gen_proto.DeltaToolCall = _FakeModel

        fake_chat_proto = types.ModuleType("vllm.entrypoints.openai.chat_completion.protocol")
        fake_chat_proto.ChatCompletionResponseStreamChoice = _FakeModel
        fake_chat_proto.ChatCompletionStreamResponse = _FakeModel

        class FakeChatServing:
            async def create_chat_completion(self, request, raw_request=None):
                return _make_chat_response(
                    request.request_id, "ANSWER: C", reasoning="Step 1 -> C",
                )

        consensus.wrap_chat_serving_cls(FakeChatServing)
        srv = FakeChatServing()
        req = SimpleNamespace(
            request_id="s1",
            temperature=0.6,
            top_p=0.95,
            top_k=0,
            min_p=0.0,
            presence_penalty=0.0,
            seed=7,
            n=1,
            stream=True,
            stream_options=SimpleNamespace(include_usage=True),
            logprobs=False,
            top_logprobs=0,
            max_tokens=128,
            vllm_xargs=None,
        )
        fake_mods = {
            "vllm": types.ModuleType("vllm"),
            "vllm.entrypoints": types.ModuleType("vllm.entrypoints"),
            "vllm.entrypoints.generate": types.ModuleType("vllm.entrypoints.generate"),
            "vllm.entrypoints.generate.base": types.ModuleType("vllm.entrypoints.generate.base"),
            "vllm.entrypoints.generate.base.protocol": fake_gen_proto,
            "vllm.entrypoints.openai": types.ModuleType("vllm.entrypoints.openai"),
            "vllm.entrypoints.openai.chat_completion": types.ModuleType("vllm.entrypoints.openai.chat_completion"),
            "vllm.entrypoints.openai.chat_completion.protocol": fake_chat_proto,
        }
        with mock.patch.dict(os.environ, {"KAILLM_CONSENSUS_STREAMS": "3"}, clear=False), \
             mock.patch.dict(sys.modules, fake_mods):
            gen = await srv.create_chat_completion(req, None)
            chunks = [chunk async for chunk in gen]

        self.assertEqual(chunks[-1], "data: [DONE]\n\n")
        payloads = [json.loads(c[len("data: "):]) for c in chunks if c.startswith("data: {")]
        self.assertTrue(all(p["object"] == "chat.completion.chunk" for p in payloads))
        self.assertTrue(all(p["id"] == "chatcmpl-s1" for p in payloads))
        joined_reasoning = "".join(
            ch["delta"].get("reasoning", "") for p in payloads for ch in p["choices"]
        )
        joined_content = "".join(
            ch["delta"].get("content", "") for p in payloads for ch in p["choices"]
        )
        self.assertEqual(joined_reasoning, "Step 1 -> C")
        self.assertEqual(joined_content, "ANSWER: C")
        self.assertTrue(any(p.get("usage", {}).get("completion_tokens", 0) > 0 for p in payloads))

    def test_streaming_confidence_accumulator_matches_batch_short_and_long(self):
        import random
        rng = random.Random(12345)
        for length in (40, 500, 1024, 5000, 12000):
            tok_lps = []
            topk_lps = []
            for t in range(length):
                # Inject a localized confusion island in the middle
                if length // 3 <= t < length // 3 + 300:
                    step = [-1.4 - 0.1 * j for j in range(10)]
                else:
                    base = -0.05 - rng.random() * 0.25
                    step = [base] + [-3.0 - rng.random() * 8.0 for _ in range(9)]
                    if t % 50 == 0:
                        step[-1] = -9999.0
                tok_lps.append(step[0])
                topk_lps.append(step)

            ref = consensus.compute_confidence_metrics(tok_lps, topk_lps)
            acc = consensus._StreamingConfidenceAccumulator()
            for t_lp, tk in zip(tok_lps, topk_lps):
                acc.add_step(t_lp, tk)
            got = acc.finalize()

            self.assertEqual(got["num_tokens"], ref["num_tokens"])
            self.assertEqual(got["has_topk"], ref["has_topk"])
            self.assertAlmostEqual(got["self_certainty"], ref["self_certainty"], places=9)
            self.assertAlmostEqual(got["tail_conf"], ref["tail_conf"], places=9)
            self.assertAlmostEqual(got["lgc"], ref["lgc"], places=9)
            self.assertAlmostEqual(got["mean_tok_lp"], ref["mean_tok_lp"], places=9)
            if length <= 1024:
                self.assertAlmostEqual(got["bottom10"], ref["bottom10"], places=9)
                self.assertAlmostEqual(got["deepconf_composite"], ref["deepconf_composite"], places=9)
            else:
                self.assertLess(abs(got["bottom10"] - ref["bottom10"]), 0.03)
                self.assertLess(abs(got["deepconf_composite"] - ref["deepconf_composite"]), 0.02)

        # Tier-2 fallback (no top-k alternatives) on long sequence
        tok_only = [-0.2 if i < 1500 else -1.8 for i in range(2500)]
        ref2 = consensus.compute_confidence_metrics(tok_only, [[v] for v in tok_only])
        acc2 = consensus._StreamingConfidenceAccumulator()
        for v in tok_only:
            acc2.add_step(v, [v])
        got2 = acc2.finalize()
        self.assertFalse(got2["has_topk"])
        self.assertAlmostEqual(got2["self_certainty"], ref2["self_certainty"], places=9)
        self.assertAlmostEqual(got2["lgc"], ref2["lgc"], places=9)
        self.assertAlmostEqual(got2["tail_conf"], ref2["tail_conf"], places=9)

    def test_live_loop_detector_catches_verbatim_and_flood_loops_and_allows_tables_and_proofs(self):
        # 1. Short verbatim loop
        det_short = consensus._LiveLoopDetector()
        phrase = "Wait let me double check the normalization constant of this integral again. "
        self.assertTrue(any(det_short.feed(phrase) for _ in range(120)))

        # 2. 150-word long-period verbatim loop (evades short 600-word window; >= 10 exact 48-word repeats)
        det_long = consensus._LiveLoopDetector()
        long_block = " ".join(f"unique_word_{j}" for j in range(150)) + " "
        self.assertTrue(any(det_long.feed(long_block) for _ in range(18)))

        # 3a. Regression: coordinate enumerations (gpqa_44) & DNA codon tables (gpqa_28) MUST NOT false-positive!
        det_triples = consensus._LiveLoopDetector()
        triples = [f"({a},{b},{c}):{a*a + b*b + c*c}," for a in range(1, 8) for b in range(a, 12) for c in range(b, 18)]
        for i in range(0, len(triples), 25):
            self.assertFalse(det_triples.feed(" ".join(triples[i : i + 25]) + "\n"))

        det_codons = consensus._LiveLoopDetector()
        bases = "ACGT"
        codons = [f'"{a}{b}{c}" {idx % 4 + 1} ->{idx * 3}' for idx, (a, b, c) in enumerate(
            (x, y, z) for x in bases for y in bases for z in bases
        )]
        for rep in range(4):
            self.assertFalse(det_codons.feed(f"Frame {rep}: " + " ".join(f"{c}+{rep}" for c in codons) + "\n"))

        # 3b. Multi-line RNA/SMILES flood inside the 40..320 word dead zone
        det_flood = consensus._LiveLoopDetector()
        rna_line = "CUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUACUA\n"
        self.assertTrue(any(det_flood.feed(rna_line * 5) for _ in range(25)))

        # 4. Genuine 10k-token diverse derivation (varied lemmas/expressions -> ZERO false positives!)
        import random
        rng = random.Random(2026)
        vocab = [
            "Hamiltonian", "eigenvalue", "manifold", "gradient", "integral", "symmetry",
            "commutator", "potential", "boundary", "residue", "asymptotic", "perturbation",
            "lagrangian", "entropy", "enthalpy", "spectroscopy", "orbital", "catalysis",
            "isomer", "chirality", "conformation", "kinetics", "equilibrium", "stoichiometry",
            "tensor", "covariant", "geodesic", "curvature", "topology", "homotopy",
            "converges", "vanishes", "bounded", "positive", "orthogonal", "unitary",
            "therefore", "substituting", "integrating", "expanding", "factoring", "simplifying",
        ]
        det_proof = consensus._LiveLoopDetector()
        for step in range(400):
            words = [rng.choice(vocab) for _ in range(25)]
            piece = f"Section {step}: " + " ".join(words) + f" = {step * 7 + 3}.\n"
            self.assertFalse(det_proof.feed(piece))

    async def test_internal_sse_streaming_o1_confidence_early_stop_and_live_loop_abort(self):
        closed_streams = []

        class StreamingChatServing:
            model_config = SimpleNamespace(max_logprobs=20)

            async def create_chat_completion(self, request, raw_request=None):
                assert request.stream is True
                assert getattr(request.stream_options, "include_usage", False) is True
                idx = int(request.request_id.rsplit("-c", 1)[1])

                async def _gen():
                    try:
                        # Stream 4 falls into an extreme runaway repetition loop and must be aborted live!
                        if idx == 4:
                            phrase = "Wait let me recheck this integral normalization factor again and again. "
                            for step in range(200):
                                chunk = {
                                    "id": f"chatcmpl-{request.request_id}",
                                    "object": "chat.completion.chunk",
                                    "created": 1700000000,
                                    "model": "kaillm",
                                    "choices": [{
                                        "index": 0,
                                        "delta": {"reasoning": phrase},
                                        "logprobs": {"content": [{"token": "x", "logprob": -0.05, "top_logprobs": [{"token": "x", "logprob": -0.05}, {"token": "y", "logprob": -6.0}]}]},
                                        "finish_reason": None,
                                    }],
                                }
                                yield f"data: {json.dumps(chunk)}\n\n"
                                await asyncio.sleep(0)
                            return

                        # Stream 3 stalls and must be closed by unanimous quorum from 0, 1, 2
                        if idx == 3:
                            for _ in range(50):
                                await asyncio.sleep(0.05)
                                yield ": keepalive\n\n"
                            return

                        # Streams 0, 1, 2 cleanly stream reasoning + content + usage; stream 1 has highest confidence
                        lps = (
                            [{"token": "t", "logprob": -0.02}, {"token": "u", "logprob": -7.0}, {"token": "v", "logprob": -9.0}]
                            if idx == 1
                            else [{"token": "t", "logprob": -0.5}, {"token": "u", "logprob": -1.5}, {"token": "v", "logprob": -2.5}]
                        )
                        for tok_i in range(6):
                            chunk = {
                                "id": f"chatcmpl-{request.request_id}",
                                "object": "chat.completion.chunk",
                                "created": 1700000000,
                                "model": "kaillm",
                                "choices": [{
                                    "index": 0,
                                    "delta": {"reasoning": f"step{tok_i} "},
                                    "logprobs": {"content": [{"token": f"r{tok_i}", "logprob": lps[0]["logprob"], "top_logprobs": lps}]},
                                    "finish_reason": None,
                                }],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                            await asyncio.sleep(0.002)
                        final_chunk = {
                            "id": f"chatcmpl-{request.request_id}",
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": "kaillm",
                            "choices": [{
                                "index": 0,
                                "delta": {"content": f"Stream {idx} final.\nANSWER: C"},
                                "logprobs": {"content": [{"token": "C", "logprob": lps[0]["logprob"], "top_logprobs": lps}]},
                                "finish_reason": "stop",
                            }],
                        }
                        yield f"data: {json.dumps(final_chunk)}\n\n"
                        usage_chunk = {
                            "id": f"chatcmpl-{request.request_id}",
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": "kaillm",
                            "choices": [],
                            "usage": {"prompt_tokens": 15, "completion_tokens": 7, "total_tokens": 22},
                        }
                        yield f"data: {json.dumps(usage_chunk)}\n\n"
                        yield "data: [DONE]\n\n"
                    finally:
                        closed_streams.append(idx)

                return _gen()

        consensus.wrap_chat_serving_cls(StreamingChatServing)
        srv = StreamingChatServing()
        req = SimpleNamespace(
            request_id="o1stream",
            model="kaillm",
            temperature=0.6,
            top_p=0.95,
            top_k=0,
            min_p=0.0,
            presence_penalty=0.0,
            seed=10,
            n=1,
            stream=False,
            stream_options=None,
            logprobs=False,
            top_logprobs=0,
            max_tokens=262144,
            vllm_xargs=None,
        )
        env = {
            "KAILLM_CONSENSUS_STREAMS": "5",
            "KAILLM_CONSENSUS_EARLY_STOP": "1",
            "KAILLM_CONSENSUS_STREAM_INTERNAL": "1",
            "KAILLM_CONSENSUS_LIVE_LOOP_ABORT": "1",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            resp = await srv.create_chat_completion(req, None)

        # Winner must be stream 1 (highest confidence inside unanimous ANSWER: C quorum)
        self.assertEqual(resp.id, "chatcmpl-o1stream")
        self.assertIn("Stream 1 final.", resp.choices[0].message.content)
        self.assertIn("step0", resp.choices[0].message.reasoning)
        self.assertEqual(resp.choices[0].finish_reason, "stop")
        self.assertIsNone(resp.choices[0].logprobs)
        self.assertEqual(resp.usage.completion_tokens, 7)
        # All 5 stream generators (including live-aborted #4 and quorum-cancelled #3) closed cleanly!
        self.assertEqual(sorted(closed_streams), [0, 1, 2, 3, 4])

    async def test_lone_straggler_deadline_arms_when_two_clean_and_one_pending(self):
        # 2 clean streams finish fast, 2 fail/loop, 1 lone straggler remains -> must arm straggler_deadline!
        cancelled = []

        class FakeServing:
            model_config = SimpleNamespace(max_logprobs=20)

            async def create_chat_completion(self, request, raw_request=None):
                idx = int(request.request_id.rsplit("-c", 1)[1])
                if idx in (0, 1):
                    await asyncio.sleep(0.01)
                    return _make_chat_response(request.request_id, "ANSWER: A")
                if idx in (2, 3):
                    await asyncio.sleep(0.015)
                    return _make_chat_response(request.request_id, "", finish_reason="length")
                try:
                    await asyncio.sleep(10.0)
                except asyncio.CancelledError:
                    cancelled.append(idx)
                    raise
                return _make_chat_response(request.request_id, "ANSWER: D")

        consensus.wrap_chat_serving_cls(FakeServing)
        srv = FakeServing()
        req = SimpleNamespace(
            request_id="lone1", model="kaillm", temperature=0.6, top_p=0.95, top_k=0,
            min_p=0.0, presence_penalty=0.0, seed=1, n=1, stream=False, stream_options=None,
            logprobs=False, top_logprobs=0, max_tokens=262144, vllm_xargs=None,
        )
        # Monkey-patch max() floor slightly? Even cleaner: verify deadline triggers by patching time/sleep
        # or verifying the arming branch directly with a tiny patched straggler_deadline check!
        orig_wait = asyncio.wait
        seen_timeouts = []

        async def _spy_wait(fs, *, timeout=None, return_when=asyncio.ALL_COMPLETED):
            if timeout is not None:
                seen_timeouts.append(timeout)
                # Fast-forward the armed lone-straggler timeout so test finishes in 20ms
                return set(), set(fs)
            return await orig_wait(fs, timeout=timeout, return_when=return_when)

        with mock.patch.dict(os.environ, {"KAILLM_CONSENSUS_STREAMS": "5", "KAILLM_CONSENSUS_EARLY_STOP": "1"}), \
             mock.patch.object(consensus.asyncio, "wait", side_effect=_spy_wait):
            resp = await srv.create_chat_completion(req, None)

        self.assertTrue(len(seen_timeouts) >= 1, "Lone straggler deadline must arm when 2 clean + 1 pending")
        self.assertEqual(cancelled, [4])
        self.assertIn("ANSWER: A", resp.choices[0].message.content)

    async def test_disputed_fast_streams_do_not_prematurely_kill_deep_thinkers(self):
        # 3 fast streams disagree (A, B, C) while 2 deep thinkers finish later with D, D ->
        # straggler deadline must NOT arm during disagreement, so deep thinkers win 2-1-1-1!
        seen_temps = []

        class FakeDeepServing:
            model_config = SimpleNamespace(max_logprobs=20)

            async def create_chat_completion(self, request, raw_request=None):
                idx = int(request.request_id.rsplit("-c", 1)[1])
                seen_temps.append((idx, request.temperature, request.top_p, request.top_k))
                if idx == 0:
                    await asyncio.sleep(0.01)
                    return _make_chat_response(request.request_id, "ANSWER: A")
                if idx == 1:
                    await asyncio.sleep(0.012)
                    return _make_chat_response(request.request_id, "ANSWER: B")
                if idx == 2:
                    await asyncio.sleep(0.014)
                    return _make_chat_response(request.request_id, "ANSWER: C")
                await asyncio.sleep(0.05)
                return _make_chat_response(request.request_id, "ANSWER: D")

        consensus.wrap_chat_serving_cls(FakeDeepServing)
        srv = FakeDeepServing()
        req = SimpleNamespace(
            request_id="deep1", model="kaillm", temperature=1.0, top_p=1.0, top_k=0,
            min_p=0.0, presence_penalty=0.0, seed=42, n=1, stream=False, stream_options=None,
            logprobs=False, top_logprobs=0, max_tokens=262144, vllm_xargs=None,
        )
        seen_timeouts = []
        orig_wait = asyncio.wait

        async def _spy_wait(fs, *, timeout=None, return_when=asyncio.ALL_COMPLETED):
            if timeout is not None:
                seen_timeouts.append(timeout)
            return await orig_wait(fs, timeout=timeout, return_when=return_when)

        with mock.patch.dict(os.environ, {"KAILLM_CONSENSUS_STREAMS": "5", "KAILLM_CONSENSUS_EARLY_STOP": "1"}), \
             mock.patch.object(consensus.asyncio, "wait", side_effect=_spy_wait):
            resp = await srv.create_chat_completion(req, None)

        # Must NOT have armed a straggler timeout while fast streams disagreed 1-1-1
        self.assertEqual(seen_timeouts, [])
        self.assertIn("ANSWER: D", resp.choices[0].message.content)
        # Verify server actually centered portfolio around caller T=1.0, top_p=1.0, top_k=0!
        seen_temps.sort()
        self.assertEqual([t for _, t, _, _ in seen_temps], [0.9, 0.95, 1.0, 1.05, 1.1])
        self.assertTrue(all(tk == 0 for _, _, _, tk in seen_temps))

    def test_clean_code_majority_beats_truncated_reasoning_boxed(self):
        # 3 truncated streams have empty content + incidental \boxed{7} in reasoning,
        # while 2 clean streams emit valid Python code -> auto must route to code MBR!
        good_a = "```python\ndef solve(x):\n    return x * x + 1\n```"
        good_b = "```python\ndef solve(n):\n    return n * n + 1\n```"
        cands = [
            consensus.ConsensusCandidate(
                i, f"div_{i}", None, "", r"intermediate \boxed{7}", "length",
                {"deepconf_composite": 12.0, "self_certainty": 12.0, "tail_conf": 12.0, "lgc": 12.0, "mean_tok_lp": -0.02},
                "7", "boxed", False, False, False, 10.0,
            )
            for i in range(3)
        ] + [
            consensus.ConsensusCandidate(
                3, "div_3", None, good_a, "", "stop",
                {"deepconf_composite": 6.0, "self_certainty": 6.0, "tail_conf": 6.0, "lgc": 6.0, "mean_tok_lp": -0.1},
                None, "none", False, True, True, 4.0,
            ),
            consensus.ConsensusCandidate(
                4, "div_4", None, good_b, "", "stop",
                {"deepconf_composite": 5.8, "self_certainty": 5.8, "tail_conf": 5.8, "lgc": 5.8, "mean_tok_lp": -0.1},
                None, "none", False, True, True, 4.2,
            ),
        ]
        win = consensus.select_winner(cands, strategy="auto")
        self.assertIn(win, (3, 4))

    def test_zero_exec_long_artifact_hygiene_and_framing_selector(self):
        good_html = (
            "<!doctype html><html><body><script type='module'>"
            "import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js';"
            "const renderer = new THREE.WebGLRenderer({antialias:true});"
            "document.body.appendChild(renderer.domElement);"
            "const camera = new THREE.PerspectiveCamera(45, 1.5, 0.1, 500);"
            "camera.position.set(42, 28, 48);"
            "const mesh = new THREE.InstancedMesh(geo, mat, 100); mesh.setColorAt(0, col);"
            + ("// voxel geometry detail\n" * 80)
            + "</script></body></html>"
        )
        broken_html = (
            "<!doctype html><html><body><canvas id='c'></canvas><script type='module'>"
            "import * as THREE from 'https://unpkg.com/three@0.145.0/build/three.module.js';"
            "import { OrbitControls } from 'three/addons/controls/OrbitControls.js';"
            "const renderer = new THREE.WebGLRenderer(); document.body.appendChild(renderer.domElement);"
            "camera.position.set(5, 3, 5);"
            + ("// filler\n" * 160)
            + "</script></body></html>"
        )
        pen_good, haz_good, cam_good = consensus._check_artifact_hygiene(
            good_html, "pirate-cove/index.html", "Create a 3D Three.js voxel scene"
        )
        pen_bad, haz_bad, cam_bad = consensus._check_artifact_hygiene(
            broken_html, "pirate-cove/index.html", "Create a 3D Three.js voxel scene"
        )
        self.assertEqual(pen_good, 0)
        self.assertEqual(haz_good, [])
        self.assertNotIn("WARN:very_close", cam_good)
        self.assertGreaterEqual(pen_bad, 10)
        self.assertIn("legacy_three_addons_mismatch", haz_bad)
        self.assertIn("duplicate_canvas_risk", haz_bad)
        self.assertIn("camera_too_close", haz_bad)
        self.assertIn("WARN:very_close", cam_bad)

        def _make_tc_cand(idx: int, html: str, dc: float):
            tc = SimpleNamespace(
                function=SimpleNamespace(
                    name="write",
                    arguments=json.dumps({"path": "pirate-cove/index.html", "content": html}),
                )
            )
            resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[tc]))])
            ans, kind = consensus.extract_structured_answer("", "", tool_calls=[tc])
            return consensus.ConsensusCandidate(
                idx, f"div_{idx}", resp, "", "", "tool_calls",
                {"deepconf_composite": dc, "self_certainty": dc, "tail_conf": dc, "bottom10_conf": dc, "lgc": dc, "mean_tok_lp": -0.1},
                ans, kind, False, False, False, 5.0,
            )

        cands = [_make_tc_cand(0, broken_html, 12.0), _make_tc_cand(1, good_html, 8.0)]
        self.assertTrue(consensus._is_long_generative_tool_batch(cands))
        req = SimpleNamespace(messages=[{"role": "user", "content": "Build a 3D Three.js voxel pirate cove"}])
        win, meta = asyncio.run(
            consensus._select_long_artifact_winner(
                None, None, req, None, cands, is_chat=True, enable_judge=False,
            )
        )
        self.assertEqual(win, 1)
        self.assertEqual(meta["selector"], "artifact_hygiene_unique")

    def test_stream_options_enables_continuous_usage_stats(self):
        opts = consensus._make_stream_options_include_usage()
        self.assertTrue(getattr(opts, "include_usage", False))
        self.assertTrue(getattr(opts, "continuous_usage_stats", False))


if __name__ == "__main__":
    unittest.main()
