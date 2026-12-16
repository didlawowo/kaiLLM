# Qwen4 on sm86 (RTX 3090): profile before writing a CUDA kernel

Status (16/12/2026): **one kernel written, off by default, not yet run on a GPU.** The served
setting (r13: Qwen4-35B-A3B chimachima Q2_K_S, `--kv-cache-dtype fp8`, MTP K=3, parking 6.5 GiB)
has never been profiled: no trace could be taken on 16/12 (continuous-delivery#3143 still open,
pod not Ready at the time). The first kernel was therefore chosen by reading the code (§3): the
fused QSA prepare on sm86 with an fp8 cache, see [qwen4-sm86-kernel.md](qwen4-sm86-kernel.md).
This page gives the capture protocol, the tool that reads the trace, what the code runs on sm86
today, and the rule that will pick the next kernel once a trace exists.

## 1. Capture a trace

The vLLM server mounts `POST /start_profile` and `POST /stop_profile` when it runs with
`--profiler-config '{"profiler":"torch","torch_profiler_dir":"/home/kaillm/.cache/profiler"}'`
(deployment change: continuous-delivery#3143, not merged on 16/12, so r13 runs without it).

One window per phase, with the server otherwise idle:

1. `curl -s -X POST http://<svc>:8000/start_profile -H 'content-type: application/json' -d '{"max_iterations": 5}'`
2. **one** request: a short prompt with 128 output tokens for decode, or a 16k prompt with a few
   output tokens for prefill;
3. `curl -s -X POST http://<svc>:8000/stop_profile`;
4. copy the `*.pt.trace.json(.gz)` out of the pod cache and read it:
   `python3 tools/qwen4_kernel_profile.py <trace> --json summary.json`.

The profiler only runs inside the window. Never during a benchmark grid: it slows every step.

## 2. Read it: `tools/qwen4_kernel_profile.py`

Standard library only, runs on the Mac. It keeps the GPU kernel events (`ph == "X"`,
`cat == "kernel"`) and prints:

- the families with time, share and calls: `qsa_attention`, `qsa_indexer`, `qsa_prepare`,
  `qsa_compress`, `indexer_topk`, `hc`, `linear_attention`, `gguf_moe`, `dense_gemm`,
  `flash_attention`, `sampling_routing`, `norm_activation`, `memory`, `other`;
- the heaviest kernels by name;
- **kernel time / span**: GPU kernel time over the time from the first kernel start to the last
  kernel end. A low ratio means the GPU waits (launches, CPU work, host syncs, graph breaks):
  no kernel rewrite fixes that.

The QSA family patterns are the Triton function names of `ops/qsa.py`, `ops/qsa_indexer.py`,
`ops/qsa_prepare.py` and `ops/hc.py` (read in the code). Kernel names cannot tell the MTP draft
from the target, nor decode from prefill inside one window: hence one phase per window. The
`gguf_moe`, `dense_gemm` and `linear_attention` patterns are generic; check the `other` line and
the top list before trusting a family share.

## 3. What runs on sm86 with an fp8 cache (read in the code)

- **Attention**: `_qsa_sparse_paged_gqa_splitk_kernel` + `_qsa_merge_splitk_kernel` (Triton).
  Below sm_89 the fp8 cache stays raw `uint8` and the kernel byte-decodes e4m3 itself (no Triton
  fp8 pointer type there); from sm_89 it is viewed as `float8_e4m3fn`.
- **Attention tiles are not tuned for sm86.** `_select_config` (`ops/qsa.py`) has tables for sm_120 and
  sm_90; every other GPU takes the default table, *"tuned on GB300"*. The only Ampere override is
  for sm_80 in fp8 (`BLOCK_N, num_warps = 128, 4`), commented *"unmeasured on sm_86, which keeps
  the table's tiles"*.
- **Fused QSA prepare is off on sm86 in fp8.** `use_fused_qsa_prepare` requires a BF16 cache or
  sm_89 because *"the fused writer receives an fp8 pointer, which Triton cannot lower below
  sm_89"*. The 3090 therefore runs the separate norm/RoPE/gate, indexer prepare and K/V cache
  write kernels.
- **Indexer top-k**: `torch.ops._C.persistent_topk` (CUDA, from vLLM). `cooperative_topk` needs
  sm_90.
- **Indexer**: `_qsa_mqa_paged_uniform_kernel` (decode) and `_qsa_mqa_paged_prefill_kernel`
  (prefill), Triton, BF16.
- GGUF/MoE kernels of the plugin are compiled with `-arch` for the card, no sm86 tuning
  (repeated from the handoff, not re-read here).

## 4. What a kernel can win (computed)

- Weights in VRAM after load: 15.03 GiB (**measured**, r13 boot log, MTP draft included).
- Bytes read per forward pass, assuming the share of active parameters (3B of 35B) applies to
  the bytes: about 1.3 GiB, so 1 to 2 GiB with the dense layers (**computed**).
- At ~936 GB/s that is **1.2 to 2.5 ms per forward pass** as a bandwidth floor (**computed**).
- r10, no MTP, one session, short prompt: 8.7 ms per token, one forward pass per token
  (**measured**). The pass therefore runs at roughly 15 to 30 % of the bandwidth floor.

There is room, but the gap does not say where: slow kernels, or a GPU that waits between small
kernels (every layer launches several; 10 of them are QSA full-attention layers). The kernel time / span ratio of a decode trace
answers that before any CUDA is written.

The 2- and 4-session cells at 16k and 64k (29/42 and 74/109 ms per token, **measured**) start
fresh contexts: each session's 16k-64k prefill (2,000-2,400 tok/s, **measured**) runs while the
others decode, with at most 2,048 scheduled tokens per step (r13 log). Those cells most likely
measure prefill interleaving (**hypothesis**): the lever there is prefill speed, read from a
prefill trace, not decode kernels.

## 5. Picking the kernel from the trace

Read a decode trace (short prompt) and a prefill trace (16k), then:

| Trace shows | Next step | Cost |
|---|---|---|
| decode kernel time / span below ~60 % | no kernel: find the gaps (graph breaks, eager MTP draft prefill, host syncs) | no CUDA |
| `qsa_attention` above ~20 % of decode | sm86 tile table for `_select_config` (`ops/qsa.py`) (sweep `BLOCK_N`, `num_warps`, splits), behind a hook | Python only |
| `qsa_prepare` above ~10 % | fused prepare on sm86: e4m3 encode written as `uint8` (Triton or CUDA), behind `KAILLM_QWEN4_QSA_CUDA=auto\|off` | new kernel |
| `indexer_topk` above ~10 % | block top-k kernel for sm86 | new kernel |
| `gguf_moe` dominant and the pass close to the floor above | nothing to win on sm86: stop and say so | none |
| prefill: `qsa_indexer` / `qsa_attention` dominant | prefill kernel or tiles, measured on TTFT 16k/64k | depends |

Thresholds are starting points, not measured limits. Whatever is chosen keeps the served
behaviour (same options, ladder L1-L15 at 11/15), falls back to Triton when it fails, and is
judged on the grid: short / 16k / 64k at 1, 2 and 4 sessions, 128-token probe, 4 x 60k rotation.
