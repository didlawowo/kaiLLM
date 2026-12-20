# SPDX-License-Identifier: Apache-2.0
"""Serve GGUF models with the installed hardware catalog and stock vLLM CLI."""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from . import serving_defaults, serving_policy as policy
from .native.platform_compat import IS_WINDOWS, exec_or_run

logger = logging.getLogger(__name__)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def parser():
    result = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    result.add_argument("model", help="GGUF file or supported GGUF reference")
    result.add_argument("--pipeline-parallel-size", type=positive,
                        help="Distribute successive model layers across this many CUDA devices")
    result.add_argument("--tensor-parallel-size", type=positive,
                        help="Shard model weights across this many CUDA devices")
    result.add_argument("--max-num-seqs", type=positive, default=8)
    result.add_argument("--max-num-batched-tokens", type=positive, default=None)
    result.add_argument("--max-model-len", type=positive)
    result.add_argument("--kv-cache-memory-bytes", type=positive, default=None,
                        help="Explicit KV cache size in bytes (default: auto-sized from available GPU VRAM)")
    result.add_argument("--gpu-memory-utilization", type=float, default=None)
    result.add_argument("--maximum-speculative-tokens", type=nonnegative, default=3)
    result.add_argument("--verifier-row-budget", type=positive, default=16)
    result.add_argument("--spec-tokens", type=nonnegative)
    result.add_argument("--lookup-min", type=positive, default=2)
    result.add_argument("--lookup-max", type=positive, default=8)
    result.add_argument("--tokenizer")
    result.add_argument("--hf-config-path")
    result.add_argument("--ple", metavar="ENGRAM_FILE",
                        help="External Qwen4 PLE/Engram table (.gguf or .gguf_file; sets KAILLM_QWEN4_PLE)")
    result.add_argument("--tool-call-parser", help="Select the vLLM chat tool call parser")
    result.add_argument("--enable-auto-tool-choice", action=argparse.BooleanOptionalAction,
                        help="Enable automatic tool choice. Defaults to enabled for the standard LFM3 and Inkling chat templates.")
    result.add_argument("--reasoning-parser",
                        help="Select the vLLM chat reasoning parser (use 'none' to disable family defaults)")
    result.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable vLLM automatic prefix caching (multi-turn KV reuse; vLLM auto-aligns Inkling conv cache; auto-enabled with --consensus)")
    result.add_argument("--served-model-name")
    result.add_argument("--host", default="127.0.0.1")
    result.add_argument("--port", type=positive, default=8000)
    result.add_argument("--device", help="CUDA_VISIBLE_DEVICES selection")
    result.add_argument("--cpu-cache-dir")
    result.add_argument(
        "--cpu-fit", metavar="CONTEXT",
        help="Fit CONTEXT tokens (e.g. 32768, 128k, max) by enabling lossless memory measures one at a time, "
             "including lookup tables in pinned host memory; without it everything stays on the GPU (see cpu_fit.py)",
    )
    result.add_argument(
        "--kv-cache-dtype", default="auto",
        help="KV-cache dtype (vLLM names, e.g. turboquant_k8v4 / turboquant_4bit_nc: changes outputs, opt-in only)",
    )
    result.add_argument(
        "--kv-cache-dtype-skip-layers", metavar="LIST",
        help="comma-separated layer indices or attention types kept at the model dtype (e.g. sliding_window)",
    )
    result.add_argument(
        "--kv-parking-gib", type=float, metavar="GIB",
        help="Qwen4-Exp: park finished prompts' KV blocks and GDN states in GIB of pinned host memory "
             "(vLLM native KV offloading; needs --enable-prefix-caching, see docs/qwen4-kv-parking.md)",
    )
    result.add_argument(
        "--extra-vllm-args", metavar="JSON",
        help='raw vLLM arguments appended to the command, as a JSON list (e.g. ["--reasoning-parser", "qwen3"])',
    )
    result.add_argument(
        "--speculative-config", metavar="JSON",
        help="vLLM speculative config to use instead of the GGUF's default drafts (e.g. a DSpine / dflash drafter)",
    )
    result.add_argument('--dspark', type=Path, metavar='DRAFTER.gguf',
                        help='Use the native Inkling 2 GGUF block drafter. --spec-tokens defaults to 5.')
    result.add_argument(
        "--dspine", metavar="DRAFTER",
        help="DSpine speculative decoding, with --max-num-seqs 1: a local drafter directory, a Hugging Face repository, "
             "or REPOSITORY:FOLDER (e.g. kaitchup/Qwen3.8-27B-chimachima-kaiPTQ:dspine-b16-int4); a drafter in "
             "Tencent's format is converted once to 4-bit layers (dspine/prepare.py); --spec-tokens sets the draft "
             "tokens per step (default 7)",
    )
    result.add_argument(
        "--catalog", type=Path,
        default=Path(__file__).parent / "native/serving-catalog.json",
    )
    result.add_argument(
        "--dry-run", action="store_true",
        help="Print the verified command without starting vLLM",
    )
    result.add_argument(
        "--compute-capability",
        help="Explicit target for a CPU-only dry run, for example 12.0",
    )
    result.add_argument(
        "--trust-me-bro", nargs="?", const=1, default=0, type=int, choices=(1, 2, 3), metavar="LEVEL",
        help="Enable opt-in approximate optimizations (levels 1, 2, 3; bare flag defaults to 1; exact BF16 KV cache only): "
             "1 = balanced (Quest256 BF16 sparse global attention, FP8 prefill MoE, W4A8/W5A8 dense & lm_head, exact spec verify); "
             "2 = aggressive (tighter Quest112, CUDA-fused dynamic MoE expert pruning, W4A8 lm_head, calibrated anti-looping lossy spec); "
             "3 = wild / max speed (Quest64, aggressive MoE expert pruning, W4A8 drafter + wild anti-looping lossy spec)",
    )
    result.add_argument(
        "--consensus", nargs="?", const=5, default=0, type=nonnegative, metavar="N",
        help="Experimental: enable single-pass batched multi-stream consensus serving with N diverse parallel streams "
             "(bare flag defaults to 5; auto-enables prefix caching and bumps --max-num-seqs >= N; "
             "compatible with exact & lossy --dspark speculative decoding)",
    )
    result.add_argument(
        "--consensus-strategy",
        choices=("auto", "deepconf", "self_certainty", "borda", "mbr", "majority", "logprob", "bon"),
        default="auto",
        help="Consensus aggregation strategy across parallel streams (default: auto — DeepConf/CISC vote for structured outputs, confidence-weighted MBR + AST guard for open-ended/code outputs)",
    )
    result.add_argument(
        "--consensus-portfolio",
        choices=("diverse", "diverse_greedy_anchor", "identical_t06", "temp_only"),
        default="diverse",
        help="Per-stream sampling parameter portfolio for --consensus (default: diverse)",
    )
    result.add_argument(
        "--consensus-early-stop", action=argparse.BooleanOptionalAction, default=True,
        help="Early-abort remaining --consensus streams once a clean consensus quorum forms or stragglers lag (default: enabled)",
    )
    result.add_argument(
        "--consensus-top-logprobs", type=nonnegative, default=20, metavar="K",
        help="Top-K raw logprobs collected internally per --consensus stream for DeepConf/Self-Certainty scoring (0..20, default: 20)",
    )
    result.add_argument(
        "--plan",
        choices=("exact", "balanced", "fast", "speed", "max-speed", "ultra"),
        default=None,
        help="High-level speed/fidelity serving preset: "
             "exact = BF16/FP16 activations (default), "
             "balanced = universal sm_80+ 8-bit activation quant (near-zero KL delta, faster prefill & high-batch decode; exact BF16 KV), "
             "fast/speed = peak 8-bit throughput for the target GPU, "
             "max-speed/ultra = fast + --trust-me-bro 1",
    )
    result.add_argument(
        "--activation-quant", "--act",
        dest="activation_quant",
        choices=("none", "off", "auto", "i8", "int8", "i8_row", "i8_hybrid", "fp8", "fp8_row", "i8_moe", "fp8_moe", "i8_all", "fp8_all"),
        default=None,
        help="Enable dynamic 8-bit activation quantization across Dondon, Chimachima, and Dokidoki "
             "(overrides --plan; e.g. --act auto, --act i8, --act fp8, --act none; fp8_* safely falls back to INT8 on Ampere)",
    )
    result.add_argument(
        "--loop-breaker",
        dest="loop_breaker",
        default=None,
        help="Zero-overhead reasoning hesitation loop-breaker applied directly to lm_head output bias "
             "(off, hmm3, mild, strong, hmm3:<lam>, or ids:<id1,id2,...>:<lam>; 100%% CUDA-graph & MTP compatible)",
    )
    return result


def dspine_speculative_config(args):
    """--dspine: vLLM's DFlash method with a DSpine drafter prepared by dspine/prepare.py (not during a dry run)."""
    if getattr(args, "speculative_config", None):
        raise ValueError("Use either --dspine or --speculative-config")
    if args.max_num_seqs != 1:
        raise ValueError("--dspine needs --max-num-seqs 1 in this release")
    tokens = 7 if args.spec_tokens is None else args.spec_tokens
    from .dspine.prepare import resolve

    drafter = resolve(args.dspine, prepare=not getattr(args, "dry_run", False))
    config = drafter / "config.json"
    block = json.loads(config.read_text()).get("block_size", 16) if config.is_file() else 16
    if not 1 <= tokens < block:
        raise ValueError(f"--dspine drafts 1 to {block - 1} tokens per step with this drafter (--spec-tokens)")
    spec = {"method": "dflash", "model": str(drafter), "num_speculative_tokens": tokens,
            "draft_load_config": {"load_format": "auto"}, "quantization": "gptq_marlin"}
    return spec, tokens


def chat_options(args, family, forwarded):
    """Use the built-in tool and reasoning parsers with the standard LFM3 / Inkling chat templates."""
    overrides = {option.split("=", 1)[0] for option in forwarded}
    arch = family.get("architecture")
    lfm3_chat = (arch == "lfm3"
                 and args.tokenizer in (None, serving_defaults.LFM3_TOKENIZER)
                 and "--chat-template" not in overrides)
    inkling_chat = (arch in ("inkling2_loop", "inkling2")
                    and args.tokenizer is None
                    and "--chat-template" not in overrides)
    qwen4_chat = (arch == "qwen4exp"
                  and args.tokenizer is None
                  and "--chat-template" not in overrides)
    nanbeige_chat = (arch == "nanbeige"
                     and args.tokenizer is None
                     and "--chat-template" not in overrides)
    deepseek41_chat = (arch == "deepseek41"
                       and args.tokenizer is None
                       and "--chat-template" not in overrides)
    command = []

    auto_tool_choice = getattr(args, "enable_auto_tool_choice", None)
    tool_parser = getattr(args, "tool_call_parser", None)
    reasoning_parser = getattr(args, "reasoning_parser", None)
    if auto_tool_choice is None and (lfm3_chat or inkling_chat or qwen4_chat or nanbeige_chat or deepseek41_chat):
        auto_tool_choice = True
    if reasoning_parser is None:
        if deepseek41_chat:
            reasoning_parser = "deepseek_v41"
        elif lfm3_chat or qwen4_chat or nanbeige_chat:
            reasoning_parser = "qwen3"
        elif inkling_chat:
            reasoning_parser = "inkling"
    elif reasoning_parser.lower() in ("none", "off"):
        reasoning_parser = None

    # The explicit vLLM escape hatch continues to take precedence.
    tool_switches = {"--enable-auto-tool-choice", "--no-enable-auto-tool-choice"}
    if auto_tool_choice is not None and tool_switches.isdisjoint(overrides):
        command.append("--enable-auto-tool-choice" if auto_tool_choice else "--no-enable-auto-tool-choice")
    tools_enabled = ("--enable-auto-tool-choice" in overrides
                     or auto_tool_choice and "--no-enable-auto-tool-choice" not in overrides)
    if tools_enabled and tool_parser is None:
        if deepseek41_chat:
            tool_parser = "deepseek_v41"
        elif lfm3_chat or qwen4_chat or nanbeige_chat:
            tool_parser = "qwen3_xml"
        elif inkling_chat:
            tool_parser = "inkling"
    if tool_parser is not None and "--tool-call-parser" not in overrides:
        command.extend(["--tool-call-parser", tool_parser])
    if reasoning_parser is not None and "--reasoning-parser" not in overrides:
        command.extend(["--reasoning-parser", reasoning_parser])
    return command


def prepare_command(args, selected, executable=sys.executable, family=None):
    """Build CLI arguments without importing the model runtime.

    ``family`` holds the GGUF serving defaults (serving_defaults.inspect): GGUFs
    with MTP layers default to MTP drafts, LFM3 to the catalog's n-gram drafts,
    other families to no drafts unless --spec-tokens is given.
    """
    gpu_mem_util = args.gpu_memory_utilization
    if gpu_mem_util is None:
        gpu_mem_util = 0.65 if args.kv_cache_memory_bytes is not None else 0.85
    if not 0 < gpu_mem_util <= 1 or args.port > 65535:
        raise ValueError("Require memory utilization in (0,1] and a valid port")
    consensus_streams = int(getattr(args, "consensus", 0) or 0)
    if consensus_streams == 1:
        raise ValueError("--consensus requires at least 2 parallel streams (e.g. --consensus or --consensus 5)")
    if consensus_streams >= 2 and getattr(args, "dspine", None):
        raise ValueError("--consensus cannot be combined with --dspine (--dspine requires --max-num-seqs 1)")
    consensus_top_lp = int(getattr(args, "consensus_top_logprobs", 20))
    if consensus_top_lp > 20:
        raise ValueError("--consensus-top-logprobs must be between 0 and 20")
    max_num_seqs = max(args.max_num_seqs, consensus_streams)
    family = family or {}
    if getattr(args, "max_num_batched_tokens", None) is None:
        args.max_num_batched_tokens = int(family.get("max_num_batched_tokens") or 2048)
    speculation = family.get("speculation", "ngram")
    if getattr(args, 'dspark', None):
        if getattr(args, 'dspine', None) or getattr(args, 'speculative_config', None):
            raise ValueError('Select one speculative decoding method')
        if family.get('architecture') == 'deepseek41':
            from types import SimpleNamespace
            from .deepseek41.dspark import parse_deepseek41_dspark_gguf
            from .deepseek41_metadata import deepseek41_config_dict
            from .qwen4_metadata import read_gguf_header_full

            target_md, target_entries, _ = read_gguf_header_full(args.model)
            target_cfg = SimpleNamespace(
                **deepseek41_config_dict(
                    target_md,
                    {e["name"] for e in target_entries},
                    {e["name"]: e["shape"] for e in target_entries},
                )
            )
            config = parse_deepseek41_dspark_gguf(args.dspark, target_config=target_cfg)
            default_tokens = min(7, int(config['block_size']) - 1)
            tokens = default_tokens if args.spec_tokens is None else args.spec_tokens
            if not 1 <= tokens < int(config['block_size']):
                raise ValueError(
                    f"DeepSeek-V4.1 DSpark requires between 1 and {int(config['block_size']) - 1} draft tokens"
                )
            dspark_path = Path(args.dspark).expanduser()
            resolved_dspark = os.path.abspath(dspark_path) if dspark_path.is_file() else str(args.dspark)
            spec = {
                'method': 'dflash',
                'model': resolved_dspark,
                'num_speculative_tokens': tokens,
                'dspark_architecture': 'deepseek41_dspark',
                'target_layers': list(config['target_layers']),
                'block_size': int(config['block_size']),
                'mask_token_id': int(config['mask_token_id']),
                'hyper_connection_single_pass': True,
            }
            dspark_env = {**family.get('environment', {}), 'KAILLM_DEEPSEEK41_DSPARK': resolved_dspark}
            family = {**family, 'environment': dspark_env}
        elif family.get('architecture') in ('inkling2_loop', 'inkling2'):
            from .inkling.dspark_weights import prepare
            directory, config = prepare(args.dspark, args.model, materialize=not getattr(args, 'dry_run', False))
            tmb_raw = getattr(args, 'trust_me_bro', 0)
            tmb_level = int(tmb_raw) if isinstance(tmb_raw, (bool, int)) else 0
            default_lossy = '1' if tmb_level >= 2 else '0'
            t2_lossy = tmb_level >= 1 and os.getenv('KAILLM_T2_LOSSY_SPEC', default_lossy) == '1'
            default_tokens = min(6 if tmb_level >= 3 else 5, config['block_size'] - 1)
            tokens = default_tokens if args.spec_tokens is None else args.spec_tokens
            if not 1 <= tokens < config['block_size']:
                raise ValueError(f"Inkling DSpark requires between 1 and {config['block_size'] - 1} draft tokens")
            from .inkling import chima_verifier as _cv
            adaptive_v = os.getenv('KAILLM_DSPARK_ADAPTIVE', '0') != '0' and not _cv.enabled()
            draft_sm = 'greedy' if _cv.enabled() else os.getenv('KAILLM_DSPARK_SAMPLE', 'probabilistic')
            spec = {'method': 'dflash', 'model': str(directory), 'num_speculative_tokens': tokens,
                    'attention_backend': 'TRITON_ATTN', 'draft_load_config': {'load_format': 'auto'}, 'kv_cache_dtype': 'auto',
                    'draft_sample_method': draft_sm,
                    'enable_adaptive_verification': adaptive_v}
            rej_method = os.getenv('KAILLM_DSPARK_REJECTION_METHOD', 'block')
            if rej_method and rej_method != 'default' and not t2_lossy:
                spec['rejection_sample_method'] = rej_method
            dspark_cg_mode = 'FULL_DECODE_ONLY' if (adaptive_v and args.max_num_batched_tokens > 512) else 'FULL'
            dspark_env = {**family.get('environment', {}), 'KAILLM_INKLING_FULL_GRAPHS': '1'}
            if adaptive_v:
                dspark_env['VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN'] = os.getenv(
                    'VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN', '32768'
                )
            family = {**family, 'cudagraph_mode': dspark_cg_mode, 'environment': dspark_env}
        else:
            raise ValueError('--dspark requires a fixed-loop Inkling or DeepSeek-V4.1 GGUF target')
    elif getattr(args, "dspine", None):
        spec, tokens = dspine_speculative_config(args)
    elif speculation == "mtp":
        tokens = policy.choose_mtp_tokens(max_num_seqs)
        if args.spec_tokens is not None:
            tokens = args.spec_tokens
        spec = policy.mtp_config(tokens)
    elif speculation == "none" and args.spec_tokens is None:
        tokens, spec = 0, None
    else:
        tokens = policy.choose_speculative_tokens(
            max_num_seqs, args.maximum_speculative_tokens, args.verifier_row_budget
        )
        if args.spec_tokens is not None:
            tokens = args.spec_tokens
        spec = policy.speculative_config(
            tokens, selected["conditional_adapter"], args.lookup_min, args.lookup_max
        )
    if getattr(args, "speculative_config", None):
        spec = json.loads(args.speculative_config)
        tokens = int(spec.get("num_speculative_tokens", tokens))
    captures = policy.capture_family(
        max_num_seqs, tokens, args.max_num_batched_tokens
    )
    if (tokens == 3 and max_num_seqs == 1 and getattr(args, 'dspark', None)
            and selected['environment'].get('VLLM_GGUF_YAQA_CUDA_ARCH') == 'sm121'
            and os.getenv('KAILLM_SPARK_DSPARK5_ROW_ROUTER') == '1'):
        captures = sorted({*captures, 3})
    # families whose attention replays decode batches only (FULL_DECODE_ONLY): prefill and mixed steps run eagerly
    graph_mode = family.get("cudagraph_mode", "FULL_AND_PIECEWISE")
    if os.getenv('KAILLM_BENCHMARK_GRAPH_DIR'):
        if family.get('eager') or graph_mode == 'FULL_DECODE_ONLY' or os.getenv('KAILLM_PREFILL_GRAPHS', '1') == '0':
            raise ValueError('This model configuration does not provide full prefill and decode CUDA graphs')
        graph_mode = 'FULL'
    default_pf_graphs = "0" if (getattr(args, "dspark", None) and args.max_num_batched_tokens > 512) else "1"
    prefill_graphs = os.getenv("KAILLM_PREFILL_GRAPHS", default_pf_graphs) != "0" and graph_mode != "FULL_DECODE_ONLY"
    from .inkling import chima_verifier

    chima_xs_verifier = chima_verifier.enabled()
    if chima_xs_verifier:
        if not (
            getattr(args, "dspark", None) and family.get("architecture") == "inkling2_loop"
            and max_num_seqs == 1 and tokens == 5 and args.max_num_batched_tokens == 512
            and args.max_model_len == 73728 and graph_mode == "FULL" and prefill_graphs
            and getattr(args, "kv_cache_dtype", "auto") in ("auto", "bfloat16")
        ):
            raise ValueError("Chimachima XS row-stable verification requires FULL single-slot DSpark-5, "
                             "a 73,728-token BF16 context and a 512-token prefill chunk")
        captures = [size for size in captures if size <= tokens + 1 or size == args.max_num_batched_tokens]
    if not prefill_graphs:
        # decode / verification graphs only: prefill chunks run eagerly (their graphs hold the largest activation
        # pool; ~1 % of a chunk's time on an RTX 3060), which leaves that memory to the KV cache
        rows = max_num_seqs * (tokens + 1)
        if getattr(args, "dspark", None) and tokens > 0:
            if spec and spec.get("enable_adaptive_verification"):
                captures = sorted({c for c in range(1, min(rows, 8) + 1)} | {c for c in range(8, rows + 1, 2)} | {rows})
            else:
                captures = sorted({c for c in captures if c <= rows} | {q * (tokens + 1) for q in range(1, max_num_seqs + 1)})
        else:
            captures = [c for c in captures if c <= 2 * rows] or [rows]
        if graph_mode == "FULL_DECODE_ONLY" and not (spec and spec.get("enable_adaptive_verification")):
            # decode graphs only: finer sizes (a step runs in the next captured size, padded rows cost MoE reads)
            captures = sorted({c for c in range(1, min(rows, 8) + 1)} | set(range(8, rows + 1, 4)) | {rows})
    graph = {
        "mode": 0, "cudagraph_mode": graph_mode,
        "cudagraph_capture_sizes": captures,
        "max_cudagraph_capture_size": max(captures),
    }
    additional_config = {"cudagraph_specialize_prefill": prefill_graphs}
    if (
        os.getenv("KAILLM_INKLING_ORDINARY_PAIR_ATTENTION") == "1"
        and (family.get("architecture"), max_num_seqs, graph_mode, tokens, spec)
        == ("inkling2_loop", 2, "FULL", 0, None)
        and getattr(args, "kv_cache_dtype", "auto") in ("auto", "bfloat16")
        and os.getenv("KAILLM_INKLING_ATTN", "auto") in ("auto", "triton")
    ):
        additional_config["inkling_ordinary_pair_attention"] = True
    forwarded = [str(x) for x in json.loads(getattr(args, "extra_vllm_args", None) or "[]")]
    overrides = {option.split("=", 1)[0] for option in forwarded}
    epc_flag = getattr(args, "enable_prefix_caching", None)
    default_epc = bool(family.get("enable_prefix_caching", False)) or (consensus_streams >= 2)
    prefix_caching = default_epc if epc_flag is None else bool(epc_flag)
    if "--enable-prefix-caching" in overrides:
        prefix_caching = True
    elif "--no-enable-prefix-caching" in overrides:
        prefix_caching = False
    prefix_flags = []
    if {"--enable-prefix-caching", "--no-enable-prefix-caching"}.isdisjoint(overrides):
        prefix_flags.append("--enable-prefix-caching" if prefix_caching else "--no-enable-prefix-caching")
    parking_flags = []
    if family.get("architecture") == "qwen4exp":
        from .qwen4 import kv_parking

        parking_flags = kv_parking.plan(args, forwarded, prefix_caching)
    elif getattr(args, "kv_parking_gib", None) is not None:
        raise ValueError("--kv-parking-gib is only available for Qwen4-Exp GGUFs")
    is_sm75 = (
        selected.get("environment", {}).get("VLLM_GGUF_YAQA_CUDA_ARCH") == "sm75"
        or getattr(args, "compute_capability", None) == "7.5"
    )
    default_dtype = "float16" if is_sm75 else "bfloat16"
    dtype_flags = () if "--dtype" in overrides else ("--dtype", default_dtype)
    skip_triton_attn = (
        str(getattr(args, "kv_cache_dtype", "auto")).startswith(("turboquant_", "ultraquant_"))
        or family.get("architecture") in ("qwen4exp", "deepseek41")
    )
    from .act_quant import resolve_serving_plan
    from .loop_breaker import resolve_loop_breaker

    cap_hint = getattr(args, "compute_capability", None)
    if not cap_hint:
        arch_env = selected.get("environment", {}).get("VLLM_GGUF_YAQA_CUDA_ARCH", "")
        cap_hint = {
            "sm75": "7.5", "sm80": "8.0", "sm86": "8.6", "sm89": "8.9",
            "sm90": "9.0", "sm100": "10.0", "sm120": "12.0", "sm121": "12.1",
        }.get(arch_env)
    act_quant_info = resolve_serving_plan(
        getattr(args, "plan", None),
        activation_quant=getattr(args, "activation_quant", None),
        family=family,
        capability=cap_hint,
        model_path=args.model,
        dry_run=bool(getattr(args, "dry_run", False)),
    )
    loop_breaker_info = resolve_loop_breaker(
        getattr(args, "loop_breaker", None),
        family=family,
    )
    if act_quant_info.get("fallback_reason") and not getattr(args, "dry_run", False):
        print(f"kaiLLM: {act_quant_info['fallback_reason']}", file=sys.stderr)
    effective_model = act_quant_info["model_override"] or args.model
    is_humming = family.get("format") == "humming" or bool(family.get("humming"))
    format_flags = (
        ("--quantization", "humming", "--load-format", "auto")
        if is_humming
        else ("--quantization", "gguf", "--load-format", "gguf")
    )
    humming_extra_flags = []
    if is_humming:
        if family.get("language_model_only") and "--language-model-only" not in overrides:
            humming_extra_flags.append("--language-model-only")
        if family.get("has_engram") and "--engram-config" not in overrides:
            humming_extra_flags.extend(["--engram-config", json.dumps({"cpu_offload": True, "dp_shared_memory": False})])
        if "--trust-remote-code" not in overrides:
            humming_extra_flags.append("--trust-remote-code")
    command = [
        executable, "-m", "vllm.entrypoints.cli.main", "serve", effective_model,
        "--host", args.host, "--port", str(args.port),
        *format_flags, *dtype_flags, *humming_extra_flags,
        *(() if skip_triton_attn
          else ("--attention-config", json.dumps({"backend": "TRITON_ATTN"}))),   # packed KV: vLLM picks its backend
        "--kv-cache-dtype", getattr(args, "kv_cache_dtype", "auto") or "auto", "--mamba-cache-dtype", "auto",
        "--max-num-seqs", str(max_num_seqs),
        "--max-num-batched-tokens", str(args.max_num_batched_tokens),
        "--async-scheduling", "--long-prefill-token-threshold", "0",
        *prefix_flags,
        *(("--language-model-only",) if (os.getenv("KAILLM_BENCHMARK_GRAPH_DIR") and "--language-model-only" not in humming_extra_flags) else ()),
        *(("--kv-cache-memory-bytes", str(args.kv_cache_memory_bytes))
          if args.kv_cache_memory_bytes is not None else ()),
        "--gpu-memory-utilization", str(gpu_mem_util),
        *(("--enforce-eager",) if family.get("eager") else
          ("--compilation-config", json.dumps(graph),
           "--additional-config", json.dumps(additional_config))),
    ]
    for option, value in (
        ("--max-model-len", args.max_model_len), ("--tokenizer", args.tokenizer),
        ("--hf-config-path", args.hf_config_path),
        ("--pipeline-parallel-size", getattr(args, "pipeline_parallel_size", None)),
        ("--tensor-parallel-size", getattr(args, "tensor_parallel_size", None)),
        ("--served-model-name", args.served_model_name),
    ):
        if value is not None:
            command += [option, str(value)]
    if spec is not None:
        command += ["--speculative-config", json.dumps(spec)]
    if getattr(args, "kv_cache_dtype_skip_layers", None):
        command += ["--kv-cache-dtype-skip-layers", *args.kv_cache_dtype_skip_layers.split(",")]
    command += parking_flags + chat_options(args, family, forwarded) + forwarded
    environment = dict(selected["environment"])
    environment.update(family.get("environment", {}))
    environment.update(act_quant_info["environment"])
    environment.update(loop_breaker_info["environment"])
    if getattr(args, "dspark", None) and chima_xs_verifier:
        environment["KAILLM_HUMMING_DETERMINISTIC"] = "1"
    if chima_xs_verifier:
        environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        environment["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if family.get("architecture") == "qwen4exp":
        # Validate QSA prefill workspace env vars at CLI startup rather than inside the engine.
        from .qwen4.prefill_workspace import (
            minimum_budget_mib,
            prefill_workspace_mode,
            set_default_allocator_conf,
        )

        prefill_workspace_mode()
        minimum_budget_mib()
        # Le parking (--kv-parking-gib) active le connecteur d'offload KV meme s'il n'apparait pas
        # dans --extra-vllm-args : il compte comme connecteur, sans quoi expandable_segments resterait
        # pose alors que les notes le deconseillent avec l'offload KV.
        has_kv_connector = not {
            "--kv-offloading-size",
            "--kv-transfer-config",
            "--kv-offloading-backend",
        }.isdisjoint(overrides) or bool(parking_flags) or getattr(args, "kv_parking_gib", None) is not None
        if has_kv_connector:
            logger.info("qwen4exp with KV connector/offloading: keeping stock PyTorch allocator")
        elif not IS_WINDOWS:
            # Reduce PyTorch reserve fragmentation on tight-VRAM GPUs unless the user
            # already configured PYTORCH_CUDA_ALLOC_CONF / PYTORCH_ALLOC_CONF (even empty).
            set_default_allocator_conf(environment)
    if getattr(args, "dspine", None):
        # The paths of the DSpine measurements, unless set: one GDN state per request with the deferred commit
        # kernel, CUDA split-KV verification attention, and KV groups sized for the drafter's layers.
        environment.setdefault("KAILLM_GDN_SINGLE_SLOT", "1")
        environment.setdefault("KAILLM_VERIFY_ATTN_CUDA", "1")
        environment.setdefault("KAILLM_KV_GROUPS", "auto")
    if args.device is not None:
        environment["CUDA_VISIBLE_DEVICES"] = args.device
    if args.cpu_cache_dir is not None:
        environment["VLLM_GGUF_YAQA_PREFILL_CPU_CACHE_DIR"] = args.cpu_cache_dir
    if getattr(args, "ple", None):
        ple_path = Path(args.ple).expanduser()
        resolved_ple = os.path.abspath(ple_path) if ple_path.is_file() else str(args.ple)
        environment["KAILLM_QWEN4_PLE"] = resolved_ple
        if family.get("architecture") == "deepseek41":
            environment["KAILLM_DEEPSEEK41_ENGRAM"] = resolved_ple
    tmb_raw = getattr(args, "trust_me_bro", 0)
    tmb_level = int(tmb_raw) if isinstance(tmb_raw, (bool, int)) else 0
    if tmb_level == 0 and act_quant_info.get("trust_me_bro_default", 0) > 0:
        tmb_level = int(act_quant_info["trust_me_bro_default"])
    if tmb_level >= 1:
        environment["KAILLM_TRUST_ME_BRO"] = str(min(tmb_level, 3))
    if consensus_streams >= 2:
        environment["KAILLM_CONSENSUS_STREAMS"] = str(consensus_streams)
        environment["KAILLM_CONSENSUS_STRATEGY"] = str(getattr(args, "consensus_strategy", "auto"))
        environment["KAILLM_CONSENSUS_PORTFOLIO"] = str(getattr(args, "consensus_portfolio", "diverse"))
        environment["KAILLM_CONSENSUS_EARLY_STOP"] = "1" if getattr(args, "consensus_early_stop", True) else "0"
        environment["KAILLM_CONSENSUS_TOP_LOGPROBS"] = str(consensus_top_lp)
        environment["KAILLM_CONSENSUS_SPEC_ACTIVE"] = "1" if (spec is not None and tokens > 0) else "0"
    return {
        "command": command, "environment": environment,
        "num_speculative_tokens": tokens, "capture_sizes": captures,
        "speculative_method": spec["method"] if spec else None,
        "model_architecture": family.get("architecture"),
        "model_format": family.get("format", "gguf"),
        "plan": act_quant_info["plan"],
        "activation_quant": act_quant_info["resolved"],
        "loop_breaker": loop_breaker_info["resolved"],
        "consensus_streams": consensus_streams,
    }


def _normalize_argv(argv):
    if argv is None:
        return None
    items = list(argv)
    out = []
    i = 0
    while i < len(items):
        tok = items[i]
        if tok == "--trust-me-bro":
            if i + 1 < len(items) and items[i + 1] in ("1", "2", "3"):
                out.append(f"--trust-me-bro={items[i + 1]}")
                i += 2
            else:
                out.append("--trust-me-bro=1")
                i += 1
        elif tok == "--consensus":
            if i + 1 < len(items) and items[i + 1].isdigit():
                out.append(f"--consensus={items[i + 1]}")
                i += 2
            else:
                out.append("--consensus=5")
                i += 1
        else:
            out.append(tok)
            i += 1
    return out


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(_normalize_argv(sys.argv[1:] if argv is None else argv))
    if args.compute_capability is not None and not args.dry_run:
        arguments.error("--compute-capability is only available with --dry-run")
    if args.device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    try:
        capability = args.compute_capability or policy.discover_capability()
        selected = policy.load_target(
            args.catalog, capability, Path(__file__).parent, os.environ
        )
        core = policy.verify_core_contract(selected["core_contract"], sys.path)
        prepared = prepare_command(args, selected, family=serving_defaults.inspect(args.model))
    except (OSError, ValueError, RuntimeError) as error:
        arguments.error(str(error))
    if args.dry_run:
        visible = {
            key: value for key, value in prepared["environment"].items()
            if os.environ.get(key) != value
        }
        print(json.dumps({
            **prepared, "environment": visible,
            "cleared_environment_keys": sorted(
                set(os.environ) - set(prepared["environment"])
            ),
            "compute_capability": capability,
            "verified_native_assets": selected["verified_native_assets"],
            "core_contract": core, "catalog_scope": selected["catalog_scope"],
            "target_scope": selected["target_scope"], "runtime_started": False,
        }, indent=2))
        return
    raise SystemExit(exec_or_run(prepared["command"], prepared["environment"]))


if __name__ == "__main__":
    main()
