![kaiLLM banner](docs/images/kaillm-banner.png)

*Engine by [vLLM](https://github.com/vllm-project/vllm) · GGUF fuel by [llama.cpp](https://github.com/ggml-org/llama.cpp) · Duct tape & CUDA kernels by kaiLLM.*

# kaiLLM

kaiLLM is an experimental inference engine for GGUF and kaiPTQ models on
NVIDIA GPUs. It uses vLLM for batching, parts of llama.cpp and ggml for GGUF
inference, and exposes an OpenAI-compatible API.

[Support GPU testing](https://buymeacoffee.com/kaitchup) ·
[The Kaitchup newsletter](https://kaitchup.substack.com/subscribe)

## Updates

- **December 18, 2026 · DeepSeek-V4.1-Flash-1214 (`deepseek41`: Chimachima ITQ-MoE, Dondon, and Unsloth `UD-IQ1_S/M`).**
  Added native serving for `DeepSeek-V4.1-Flash-1214` across kaiPTQ
  `ITQ-MoE` (`chimachima-90gb`), stock 3D-stacked GGML GGUFs (`dondon-120gb`),
  and Unsloth `UD-IQ1_S` / `UD-IQ1_M` checkpoints. Includes rank-local TP4
  expert sharding (`1×` total expert VRAM across GPUs, preserving full
  `moe_intermediate_size=2304` for all `QK_K=256` Blackwell CUDA kernels and
  clamped SwiGLU `10.0`), CPU-pinned BF16 `token_embd` with zero-copy CUDA UVA,
  zero-VRAM host-mmap `IQ4_NL` Engram (`--ple`), SM120 `block_size=64` sparse
  MLA support, numeric `reasoning_effort` (`1–100`), and native `deepseek_v41`
  reasoning and tool-call parsers. On [4× RTX PRO 6000](speed.md#gpu-pro-6000-4),
  `UD-IQ1_S` reaches `71.5 tok/s` at `c=1` up to `725.3 agg tok/s` at `c=64`,
  and achieves `1.82×` higher aggregate generated-token throughput than
  `llama-server` on the same-suite `c=32` `agentic_proxy` workload (`214.5` vs
  `117.8 tok/s`; `1.77×` elapsed wall-time speedup, `162.2 s` vs `287.8 s`,
  `34,788` vs `33,895` gen tokens).

  **Recommended TP4 serving settings** (defaults to `--enable-prefix-caching`
  and `--max-num-batched-tokens 8192` for `deepseek41`):
  ```bash
  kaillm serve /path/to/model-00001-of-00003.gguf \
    --ple /path/to/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
    --tensor-parallel-size 4 \
    --max-model-len 393216 \
    --max-num-seqs 64 \
    --max-num-batched-tokens 8192 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser deepseek_v41 \
    --reasoning-parser deepseek_v41
  ```
  Recommended sampling: `reasoning_effort=50`, `temperature=1.0`, `top_p=1.0`,
  `top_k=-1`, `min_p=0.0` (omit `--ple` for Unsloth GGUFs that bundle
  `per_layer_token_embd.weight` in their final shard).
- **December 14, 2026 · Serving plans (`--plan`), activation quantization (`--act`), unified `--consensus`, and native Windows support.**
  Added `--plan exact|balanced|fast|max-speed`, `--act auto|i8|fp8|none`,
  lossless MTP draft quantization, and automatic free-VRAM KV sizing across
  Dondon, Chimachima, and Dokidoki (exact BF16 KV cache only; up to `+32%`
  prefill and `+55%` batched MTP decode on RTX PRO 6000). Updated `--consensus`
  with a unified zero-execution selector for coding and long HTML artifacts, and
  added experimental native Windows x86-64 support (`install.ps1`).
  [8k/64k benchmarks](speed.md#gpu-pro-6000-1-qwen4-actquant) ·
  [Consensus results](consensus.md) ·
  [Windows guide](docs/windows.md)
- **December 9, 2026 · Nanbeige4.3-3B (`nanbeige` looped transformer) and `--tensor-parallel-size`.**
  Added native serving for [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B)
  (BF16, stock GGML, and kaiPTQ ITQ/`itqvocab`, `262k` context) with custom
  Blackwell BF16 GEMV/QKV/SwiGLU kernels, default `qwen3` reasoning and
  `qwen3_xml` tool parsers, and multi-GPU `--tensor-parallel-size`. On 1× RTX
  5090 (exact BF16 KV), kaiLLM beats `llama-server` across batch sizes on both
  BF16 (`111.5` B=1, up to `3.6×` at B=64) and `Q4_K_M` (`236.3` B=1, up to
  `3.5×` at B=64).
  [RTX 5090](speed.md#nanbeige43-3b) ·
  [Release notes](docs/release-notes.md#december-9-2026)
- **December 6, 2026 · Experimental `--consensus` single-pass parallel decoding.**
  Added opt-in `--consensus [N]` (`N=5` default), an **experimental** feature
  that batches `N` diverse `T=1.0`-centered streams in a single GPU pass and
  selects one answer via confidence-weighted voting or AST-guarded code MBR.
  It has **not been tested with an external standardized harness**; on custom
  in-repo slices (`T=1.0`, exact BF16 KV + `--dspark K=5`), it improves
  combined quantized coding pass@1 (`62.8% → 66.4%`, `22W/14L`), cuts 32k
  truncations by 38%, and stays within noise on GPQA Diamond (`N=75`) at
  `1.6–3.1×` latency.
  [Consensus guide & results](consensus.md) ·
  [Release notes](docs/release-notes.md#december-6-2026)
- **December 5, 2026 · Qwen4-35B-A3B (`chimachima` & `dondon`), `--ple`, native MTP, and Turing `sm_75`.**
  Added full `Qwen4-35B-A3B` (`qwen4exp`) serving across Blackwell (`sm_120`),
  Ampere (`sm_86`), and Turing (`sm_75`, including 6 GB GPUs with pageable CPU
  expert offload) for
  [Chimachima](https://huggingface.co/kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ),
  [Dondon](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF), and
  2-shard Unsloth GGUFs with zero-VRAM host Engram (`--ple`), native MTP
  (`K=3`), and default `qwen3` reasoning/tool parsers. On RTX PRO 6000 (BF16
  KV), Chimachima reaches `230.3 tok/s` B=1 MTP (`239.5` on Dondon), `746.5`
  B=8 MTP, and `20,194 tok/s` prefill; on RTX 3090, `UD-IQ2_XXS` reaches
  `161.1 tok/s` B=1 MTP and `290.2 tok/s` B=4.
  [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-qwen4) ·
  [RTX 3090](speed.md#gpu-3090-1-model-qwen4) ·
  [RTX 2060](speed.md#gpu-2060-1-model-qwen4) ·
  [GTX 1660 SUPER](speed.md#gpu-1660s-1-model-qwen4)
- **December 3, 2026 · RTX 3090 3-track optimizations & Inkling serving UX.**
  Added 82-SM RTX 3090 (`sm_86`) exact BF16 KV kernels (`+45%–54%` B1,
  `+24%–62%` prefill, `<0.1%` 16k PPL), native Ampere INT8 Tensor Core
  (`W8A8`) GGUF MoE prefill under `--trust-me-bro 1|2|3` (up to `5,746 tok/s`
  prefill, `726.6 tok/s` B24, and `192.9 tok/s` over 64k coding tokens with
  `--dspark K=6`). Also added automatic long-context KV sizing, built-in
  `--reasoning-parser inkling` / `--tool-call-parser inkling` defaults, and
  opt-in `--enable-prefix-caching` (`5.5–27×` multi-turn TTFT speedup).
  [Release notes](docs/release-notes.md#december-3-2026) ·
  [RTX 3090](speed.md#gpu-3090-1-inkling-dec3)
- **December 3, 2026 · Cross-architecture Inkling 2 Mini optimizations (RTX 5090, DGX Spark, RTX 3080, RTX 3050).**
  Added Triton Tensor-Core draft attention (`19.4×` faster on RTX 5090),
  inlined ITQ decode with hybrid NVFP4 side-stream overlap, GB10 batch-64 exact
  serving, and automatic Looped-First CPU-RAM expert offloading on 6–10 GB
  Ampere GPUs—all keeping exact BF16 KV. Also extended
  [`--trust-me-bro 1|2|3`](#opt-in-approximate-optimizations---trust-me-bro) with
  a hard 5-gram anti-looping lossy speculation guard.
  [Release notes](docs/release-notes.md#december-3-2026) ·
  [RTX 5090](speed.md#gpu-5090-1-model-inkling) ·
  [DGX Spark](speed.md#gpu-dgx-spark-1-model-inkling) ·
  [RTX 3080](speed.md#gpu-3080-1-model-inkling) ·
  [RTX 3050](speed.md#gpu-3050-1-model-inkling)
- **December 3, 2026 · Inkling 2 Mini Chimachima `Q1_0_XS` (4.7 GB).**
  Added dense low-rank MoE compensator kernels (`kaillm.inkling.comp` v1) for
  [Chimachima](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ)
  `Q1_0_XS`, cutting 16k exact PPL by `-0.77%` prose / `-0.99%` code for
  `32 MiB` VRAM. On a 6 GB RTX 3050 with exact BF16 KV and CPU-RAM offload,
  `Q1_0_XS` keeps `84.8%` of layer visits in VRAM and reaches `25.5 / 26.7 tok/s`
  exact B=1 (`28.2 tok/s` coding with lossless `--dspark K=5`).
  [RTX 3050 results](speed.md#gpu-3050-1-model-inkling)

<details>
<summary>Older updates (December 2, 2026 and earlier)</summary>

- **December 2, 2026 · Available on `main`.** Faster Inkling 2 Mini serving on
  Blackwell with CUDA MoE kernels for 21 formats, fused ITQ and NVFP4 experts,
  and faster dense projections, routing, and attention at higher batch sizes.
  Added [`--trust-me-bro`](#opt-in-approximate-optimizations---trust-me-bro) for
  approximate inference with BF16 KV. [Release notes](docs/release-notes.md#december-2-2026)
- **December 1, 2026 · Available on `main`.** New Inkling 2 Mini expert and
  attention kernels for RTX 5090 and RTX PRO 6000.
  `KAILLM_INKLING_BLACKWELL_FAST=0` disables the Blackwell fast paths.
  [RTX 5090 results](speed.md#gpu-5090-1-model-inkling) ·
  [RTX PRO 6000 results](speed.md#gpu-pro-6000-1-model-inkling)
- **December 1, 2026 · Available on `main`.** Faster Inkling 2 Mini on RTX 30-series
  GPUs with compute capability 8.6. The update adds INT8 prefill kernels, faster
  expert decode, an FP8 KV option, and lower start-up memory. `bash install.sh`
  builds the GGUF CUDA extension. [Inkling on RTX 30-series GPUs](docs/inkling-rtx3060.md) ·
  [RTX 3060 results](speed.md#gpu-3060-1-model-inkling)
- **November 30, 2026 · Available on `main`.** Support for the new Inkling 2 Mini
  files: [Chimachima](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ)
  and [Dondon](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF) `Q2_K_XXS`
  (6.5 GB) and `Q2_K_S` (8 GB). ITQ expert tensors can now keep some experts in
  their original NVFP4 format next to the trellis-coded ones. Chimachima `Q2_K_XXS`
  needs this (119 of its experts stay in NVFP4); the other three files already ran
  on `main`. Inkling's compiled glue kernels now use fixed configurations, so the
  same GPU gives the same results on every run. Also merged: faster IQ2_XXS and
  IQ2_XS dot products in the CUDA GGUF kernels, with bit-identical outputs
  ([#2](https://github.com/the-kaitchup/kaiLLM/pull/2), by ELVISIO119).
- **November 27, 2026 · Available on `main`.** Inkling DSpark and expert-kernel
  improvements on RTX 5090, RTX PRO 6000, and DGX Spark, plus LFM3 tool calling
  and separate reasoning output. The Linux x86-64 installer now uses the
  serving code from `main`. [Release notes](docs/release-notes.md#november-27-2026)
- **0.1.0rc6.** Added 3.5- and 4-bit ITQ tensors for LFM3 Chimachima v2.
  [Release notes](docs/release-notes.md#kaillm-010rc6)
- **0.1.0rc5.** Added Qwen3.8 27B kaiPTQ support on RTX 3060 and DSpine
  speculative decoding. [Release notes](docs/release-notes.md#kaillm-010rc5)
- **0.1.0rc4.** Kept weights in their quantized form in VRAM during serving.
  [Release notes](docs/release-notes.md#kaillm-010rc4)
- **0.1.0rc3.** Added Qwen3.5 and Qwen3.8 GGUF serving with native MTP on
  Blackwell. [Release notes](docs/release-notes.md#kaillm-010rc3)

</details>

## Speed

Check the [GPU benchmark tables](speed.md) for measured performance and
configuration limits on your GPU. The [checkpoint index](speed.md#checkpoint-files)
links to the exact files used.

Batch-one decode highlights (65,536 output tokens per request unless noted):

| GPU | Checkpoint | Input and mode | Decode (tok/s) |
|---|---|---|---:|
| [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-qwen4) | Qwen4-35B-A3B kaiPTQ `IQ2_XXS` | plain (256 tok) / MTP `K=3` (8×512 greedy, BF16 KV, host Engram) | 170.5 / 230.3 |
| [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-qwen4) | Qwen4-35B-A3B kaiPTQ `Q3_K_S` | plain (256 tok) / MTP `K=3` (8×512 greedy, BF16 KV, host Engram) | 167.4 / 216.2 |
| [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-qwen4) | Qwen4-35B-A3B Dondon `IQ2_XXS` | plain (256 tok) / MTP `K=3` (8×512 greedy, BF16 KV, host Engram) | 189.9 / 239.5 |
| [RTX 5090](speed.md#nanbeige43-3b) | Nanbeige4.3-3B `Q4_K_M` | plain HTTP (128 tok, exact BF16 KV) | 236.3 |
| [RTX 5090](speed.md#nanbeige43-3b) | Nanbeige4.3-3B `BF16` | plain HTTP (128 tok, exact BF16 KV) | 111.5 |
| [RTX 5090](speed.md#gpu-5090-1-inkling-dec3) | Inkling 2 Mini kaiPTQ `Q2_K_XS` | 4,096 prose / code tokens, exact, temperature 1.0 | 179.9 / 181.0 |
| [RTX 5090](speed.md#gpu-5090-1-inkling-dec3) | Inkling 2 Mini kaiPTQ `Q2_K_XS` | 4,096 prose / code tokens, `--trust-me-bro 3 --dspark --spec-tokens 6` | 230.2 / 378.2 |
| [RTX 5080](speed.md#gpu-5080-1-inkling-dec2) | Inkling 2 Mini kaiPTQ `Q2_K_XXS` | 4,096 prose tokens, exact, temperature 1.0 | 119.6 |
| [RTX 5080](speed.md#gpu-5080-1-model-lfm) | LFM3 1.7B `QAD-Q4_0` | 8,192 code tokens, plain, greedy | 366.0 |
| [RTX 3090](speed.md#gpu-3090-1-model-qwen4) | Qwen4-35B-A3B Unsloth `UD-IQ2_XXS` | 256 tok greedy, plain / embedded MTP `K=3` (BF16 KV, host Engram) | 131.6 / 161.1 |
| [RTX 3090](speed.md#gpu-3090-1-inkling-dec3) | Inkling 2 Mini kaiPTQ `Q2_K_XXS` | 4,096 prose / code tokens, exact, temperature 1.0 | 99.4 / 99.4 |
| [RTX 3090](speed.md#gpu-3090-1-inkling-dec3) | Inkling 2 Mini kaiPTQ `Q2_K_XS` | 4,096 prose / code tokens, `--trust-me-bro 3 --dspark --spec-tokens 6` | 79.2 / 192.9 |
| [DGX Spark](speed.md#gpu-dgx-spark-1-inkling-dec3) | Inkling 2 Mini kaiPTQ `Q2_K_XXS` | 4,096 prose tokens, exact, temperature 1.0 | 45.4 |
| [DGX Spark](speed.md#gpu-dgx-spark-1-inkling-dec3) | Inkling 2 Mini kaiPTQ `Q2_K_XS` | 4,096 prose tokens, `--trust-me-bro 3 --dspark --spec-tokens 6` | 61.4 |

## Models

I focused mainly on GPU coverage. Speed optimizations are ongoing. If you
have a favorite AI agent, it can help make kaiLLM faster.

The GPU links open the corresponding results in the speed report.

| Model | Checkpoints timed in kaiLLM | GPUs with kaiLLM measurements |
|---|---|---|
| **LFM3 1.7B** | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) (QAD-Q4_0) · [kaitchup/LFM3-1.7B-suisui-GGUF](https://huggingface.co/kaitchup/LFM3-1.7B-suisui-GGUF) (Q4_0_XS) · [kaitchup/LFM3-1.7B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/LFM3-1.7B-chimachima-kaiPTQ) (ITQ 750 MB) | [RTX 3090](speed.md#gpu-3090-1-model-lfm) · [RTX 5070 Ti](speed.md#gpu-5070-ti-1-model-lfm) · [RTX 5080](speed.md#gpu-5080-1-model-lfm) · [RTX 5090](speed.md#gpu-5090-1-model-lfm) · [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-lfm) |
| **DaisyRose 27B** | [kaitchup/DaisyRose-27B-dondon-GGUF](https://huggingface.co/kaitchup/DaisyRose-27B-dondon-GGUF) (IQ2_M) · [kaitchup/DaisyRose-27B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/DaisyRose-27B-chimachima-kaiPTQ) (Q2_K_XS) | [RTX 3090](speed.md#gpu-3090-1-model-daisy) · [RTX 5090](speed.md#gpu-5090-1-model-daisy) · [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-daisy) |
| **Qwen3.8 27B** | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (UD-Q2_K_XL) · [kaitchup/Qwen3.8-27B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen3.8-27B-chimachima-kaiPTQ) (Q2_K_XXS) | [RTX 3090](speed.md#gpu-3090-1-model-qwen) · [RTX 5080](speed.md#gpu-5080-1-model-qwen) · [RTX 5090](speed.md#gpu-5090-1-model-qwen) · [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-qwen) |
| **Inkling 2 Mini** | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (UD-IQ1_M, UD-Q2_K_XL, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_M, UD-Q4_K_XL, UD-Q8_K_XL) · [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) (IQ4_NL) · [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF) (Q2_K_XXS, Q2_K_XS, Q2_K_S, Q3_K_S, Q3_K_M) · [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ) (Q1_0_XS, Q2_K_XXS, Q2_K_XS, Q2_K_S, Q3_K_S, Q3_K_M) | [GTX 1660 SUPER](speed.md#gpu-1660s-1-model-inkling) · [RTX 2060](speed.md#gpu-2060-1-model-inkling) · [RTX 3050](speed.md#gpu-3050-1-model-inkling) · [RTX 3060](speed.md#gpu-3060-1-model-inkling) · [RTX 3080](speed.md#gpu-3080-1-model-inkling) · [RTX 3090](speed.md#gpu-3090-1-model-inkling) · [RTX 5070 Ti](speed.md#gpu-5070-ti-1-model-inkling) · [RTX 5080](speed.md#gpu-5080-1-model-inkling) · [RTX 5090](speed.md#gpu-5090-1-model-inkling) · [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-inkling) · [DGX Spark](speed.md#gpu-dgx-spark-1-model-inkling) |
| **Hy4 Flash** | [Xylolabs/Hy4-flash-GGUF](https://huggingface.co/Xylolabs/Hy4-flash-GGUF) (IQ2_M-E4) | [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-hy4) |
| **Qwen4-35B-A3B** | [kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ) (IQ2_XXS, IQ2_XS, Q2_K_S, Q3_K_S) · [kaitchup/Qwen4-35B-A3B-dondon-GGUF](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) (IQ2_XXS, IQ2_XS, Q2_K_S, Q3_K_S) · [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (UD-IQ1_S, UD-IQ2_XXS, UD-Q2_K_XL, UD-Q4_K_XL, 2-shard) | [GTX 1660 SUPER](speed.md#gpu-1660s-1-model-qwen4) · [RTX 2060](speed.md#gpu-2060-1-model-qwen4) · [RTX 3090](speed.md#gpu-3090-1-model-qwen4) · [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-qwen4) |
| **Nanbeige4.3-3B** | [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) (BF16, Q4_K_M) | [RTX 5090](speed.md#nanbeige43-3b) |

Earlier measurements cover LFM3 on RTX 3060 and A40 and Qwen3.8 Chimachima
on RTX 3060. [Earlier short-context benchmarks](speed.md#earlier-short-context-benchmarks)

kaiLLM supports standard GGUF types such as K-quants and IQ formats, plus
kaiPTQ checkpoints that mix GGUF, YAQA, QTIP, or ITQ tensors in a `.gguf` file.
kaiPTQ checkpoints require a compatible runtime.

## Install

### Linux x86-64

Install Python 3.9 or newer, a C++ compiler, and an NVIDIA driver compatible
with CUDA 13.
Install from `main` to use the current serving code with a checksum-verified
binary and dependency base.

```bash
git clone --branch main https://github.com/the-kaitchup/kaiLLM.git
cd kaiLLM
bash install.sh
~/.local/bin/kaillm doctor
```

**Native Windows (x86-64, experimental):** See [docs/windows.md](docs/windows.md) for prerequisites (CUDA 13 Toolkit, Visual Studio Build Tools, native Windows vLLM wheel) and PowerShell installation via `powershell -ExecutionPolicy Bypass -File .\install.ps1`.

The installer prepares an isolated Python 3.12 environment for the checked-out
source. The first server start may take several minutes to prepare kernels
and CUDA graphs. The launcher lives at `~/.local/bin/kaillm`.
`kaillm --version` also shows the checkout fingerprint alongside the package version.
For GPU-less container or CI builds targeting RTX 30-series or Turing GPUs, set
`KAILLM_CUDA_CAPABILITY=8.6` (or `7.5`) when running `bash install.sh`.

Ordinary Qwen3.5/Qwen3.8 GGUFs use compute capability 12.0 by default.
The Qwen3.8 27B Chimachima Q2_K_XXS also runs on the 12 GB RTX 3060.

### DGX Spark

Fixed-loop Inkling runs on one GB10 with a source build. Use Linux AArch64,
CPython 3.12, a CUDA toolkit with `sm_121` and NVRTC support, and a Python
environment with CUDA-enabled PyTorch and native vLLM built from
`f3871c3cbf8a608f7ee833ec4c2c5277f77bee41`. Run the installer in that environment.

```bash
git clone --branch main https://github.com/the-kaitchup/kaiLLM.git
cd kaiLLM
bash install.sh
~/.local/share/kaillm/spark/bin/kaillm doctor
```

### CUDA host compiler on rolling Linux

The bundled CUDA 13.0 compiler supports GCC through version 15. If a build
reports `unsupported GNU version`, select an installed compatible GCC and G++
pair before starting kaiLLM. [NVIDIA CUDA 13.0 compiler requirements](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-installation-guide-linux/index.html#host-compiler-support-policy)

```bash
export NVCC_CCBIN=/usr/bin/g++-14 CC=/usr/bin/gcc-14
export CXX=/usr/bin/g++-14 CUDAHOSTCXX=/usr/bin/g++-14
kaillm doctor
```

## Serve a model

Pass a Hugging Face repository and GGUF filename or a local path.

```bash
# Hugging Face checkpoint
kaillm serve kaitchup/LFM3-1.7B-suisui-GGUF:LFM3-1.7B-suisui-Q4_0_XS.gguf
# Local checkpoint
kaillm serve /path/to/model.gguf
```

The server defaults to `127.0.0.1:8000`, model name `kaillm`, eight concurrent
sequence slots, and an 8,192-token context. Use `--device`, `--max-num-seqs`,
and `--max-model-len` to select the GPU, concurrency, and context size.
Keep all shards of a split GGUF in the same directory and serve the first
local shard.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kaillm","messages":[{"role":"user","content":"What is 6 + 7?"}],"max_tokens":256}'
```

### Qwen4-35B-A3B and external Engram (`--ple` / `KAILLM_QWEN4_PLE`)

Single-file `Qwen4-35B-A3B` checkpoints (`chimachima` kaiPTQ and `dondon` GGUF)
keep the host-mmap PLE/Engram table (`per_layer_token_embd.weight`, 0 MiB VRAM)
in a separate `.gguf_file` / `.gguf` file. Pass it with `--ple` (local path or
Hugging Face `owner/repo:path/to/engram.gguf_file`) or `KAILLM_QWEN4_PLE`:

```bash
# Chimachima kaiPTQ (ITQ routed experts + BF16 dense MLP compensators) with --ple
kaillm serve kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ:Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S.gguf \
  --ple unsloth/Qwen4-35B-A3B-GGUF:engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file

# Dondon stock GGUF with local Engram via KAILLM_QWEN4_PLE
KAILLM_QWEN4_PLE=/path/to/Qwen4-35B-A3B-engram-BF16.gguf_file \
  kaillm serve /path/to/Qwen4-35B-A3B-dondon-Q3_K_S.gguf
```

Split 2-shard Qwen4 GGUFs (where shard 2 holds the Engram table) work out of
the box without `--ple`, and `--ple` / `KAILLM_QWEN4_PLE` overrides shard 2 if
set. Reasoning (`--reasoning-parser qwen3`) and tool calling
(`--enable-auto-tool-choice --tool-call-parser qwen3_xml`) are enabled by
default for the GGUF's Qwen4 chat template.

### Serving plans and dynamic activation quantization (`--plan`, `--act`)

Pass `--plan exact|balanced|fast|max-speed` (or explicit `--act auto|i8|fp8|none`)
to `kaillm serve` to tune speed vs. exactness across Ampere, Hopper, and
Blackwell GPUs while always keeping an **exact BF16 KV cache** (no KV cache
quantization) and automatic free-VRAM KV sizing:

- **`--plan exact` (default):** Untouched BF16/FP16 activations across all layers.
- **`--plan balanced`:** Universal `sm_80+` near-lossless 8-bit sweet spot —
  fused `i8_row` MoE (Dondon), `int8_row` + `DECODE_ROWS=1536` (Chimachima),
  MoE-only `i8_moe` (Dokidoki), smooth post-RMSNorm `prenorm` FP8 dense on
  `sm_89+` (`+0.0009` `voxel` KL delta), and lossless MTP draft quantization
  (`0.0000 KL`, freeing `~1.9 GB` BF16 MTP weights). On RTX PRO 6000 (`8k/64k`,
  exact BF16 KV), delivers `+16%–32%` `PP8k`, `+6%–11%` `8k`/`64k` B=1 MTP
  decode, and `+30%–55%` `8k` B=32 MTP decode.
- **`--plan fast` (`--plan speed`):** Peak 8-bit throughput per GPU architecture
  (`MIN_R=256` on Blackwell Dondon, `fp8_row` on Hopper/Ada, safe INT8 fallback
  on Ampere).
- **`--plan max-speed` (`--plan ultra`):** `--plan fast` plus `--trust-me-bro 1`.

```bash
# Balanced 8-bit activation quant + lossless MTP quant (exact BF16 KV, auto KV sizing)
kaillm serve /path/to/Qwen4-35B-A3B-dondon-Q3_K_S.gguf --ple /path/to/engram.gguf_file --plan balanced
```
See the [verified 8k/64k plain & MTP tables](speed.md#gpu-pro-6000-1-qwen4-actquant).

### Speculative decoding

| Target | Drafter | Default |
|---|---|---|
| LFM3 | Built-in n-gram | Draft length depends on configured concurrency |
| GGUF with a native MTP head | Built-in MTP | Four draft tokens through eight concurrent slots, off above eight |
| Qwen3.8 27B | Optional DSpine | Seven draft tokens with one sequence |
| Inkling 2 Mini on a qualified build | Optional DSpark | Five draft tokens |

Set `--spec-tokens 0` to disable automatic n-gram or MTP drafting. Plain
serving uses no `--dspine` or `--dspark` flag. For an explicit drafter,
`--spec-tokens` controls the number of draft tokens.

With DSpine on GPUs with 16 GB or less, the launcher defaults to a 1 GiB KV
cache and 512-token prefill chunks.

```bash
kaillm serve kaitchup/Qwen3.8-27B-chimachima-kaiPTQ:Qwen3.8-27B-chimachima-Q2_K_XXS.gguf --max-num-seqs 1 \
  --dspine kaitchup/Qwen3.8-27B-chimachima-kaiPTQ:dspine-b16-int4
```

```bash
kaillm serve /path/to/Inkling.gguf --max-num-seqs 1 --dspark /path/to/drafter.gguf
```

### Exact CPU-RAM expert offloading (low-VRAM GPUs)

On low-VRAM discrete GPUs where an Inkling 2 Mini checkpoint plus its exact BF16
KV cache exceeds VRAM (for example, 6 GB RTX 3050 or large checkpoints on 10 GB
RTX 3080), kaiLLM automatically enables Looped-First CPU-RAM expert offloading
(`KAILLM_EXPERT_OFFLOAD=auto`) while keeping an exact BF16 KV cache. After
repacking dense Humming weights and measuring live free VRAM, kaiLLM keeps
Inkling's 3×-visited looped core (`L6..17`, 75% of MoE visits) in VRAM first,
splits the boundary layer at per-expert granularity, and runs offloaded experts
via a persistent AVX2+FMA+F16C CUDA-Graph HostNode engine during decode and
fused double-buffered async PCIe DMA during prefill. Setting
`KAILLM_HOST_EMBEDDING=1` moves untied `embed_tokens` (190–926 MiB) to pinned
zero-copy host memory to free an extra VRAM layer. Unified-memory systems such
as DGX Spark skip automatic CPU offloading unless explicitly forced.
[RTX 3050 results](speed.md#gpu-3050-1-model-inkling) ·
[RTX 3080 results](speed.md#gpu-3080-1-model-inkling)

### Opt-in approximate optimizations (`--trust-me-bro`)

Pass `--trust-me-bro [1|2|3]` (bare `--trust-me-bro` defaults to `1`) to
`kaillm serve` on Inkling 2 Mini checkpoints on Blackwell and Ampere (RTX 3090)
GPUs to enable opt-in approximate speedups while always keeping an exact BF16
KV cache:

- **Level 1 (`--trust-me-bro` or `--trust-me-bro 1`, balanced):** CUDA-fused
  Quest256 BF16 sparse global attention, auto-scaled FP8 prefill MoE on Blackwell
  (native INT8 Tensor Core `W8A8` GGUF prefill MoE on Ampere `sm_86`), W4A8/W5A8
  INT8 dense and untied `lm_head` projections, and exact speculative
  verification under `--dspark` (`KAILLM_T2_LOSSY_SPEC=0` by default). Preserves
  100% 57k exact-copy prose recall on RTX 5090 with `+0.96%` prose / `+0.05%`
  coding PPL delta.
- **Level 2 (`--trust-me-bro 2`, aggressive):** Tighter Quest112 sparse global
  attention, CUDA-fused pass-aware MoE top-k (`5` inner loop / `6` outer), W4A8
  `lm_head`, and calibrated anti-looping lossy `--dspark` verification (`K=5`,
  `draft_temp_scale=0.75`).
- **Level 3 (`--trust-me-bro 3`, max speed):** Quest64 sparse global attention,
  pass-aware MoE top-k (`4` inner loop / `5` outer), W4A8 drafter linears, and
  wild anti-looping lossy `--dspark` verification (default `K=6`,
  `draft_temp_scale=0.55`).

Without `--trust-me-bro`, all approximate paths stay off and exact serving
behavior is unchanged (`< 0.1%` 16k PPL delta verified across all four GPUs).

#### Anti-looping lossy speculative decoding (`KAILLM_T2_LOSSY_SPEC=1`)

Enabled by default at `--trust-me-bro 2` and `3` under `--dspark` (and opt-in
at level `1` via `KAILLM_T2_LOSSY_SPEC=1`), Triton-fused relaxed speculative
verification combines ratio boost (`KAILLM_T2_SPEC_BETA`), confidence-gated
log-probability gaps (`KAILLM_T2_SPEC_MAX_GAP`, `KAILLM_T2_SPEC_TIGHT_GAP`,
`KAILLM_T2_SPEC_CONF_THR`), greedy logit tolerance (`KAILLM_T2_SPEC_GREEDY_GAP`),
and a CUDA-graph-safe 128-token rolling history ring buffer with exact
bigram/trigram fallback and hard 5-gram loop-breaking (`lossy_ban_tok`). When
lossy mode is off, the rejection sampler takes the exact unmodified path with
zero overhead.

**Speed & quality impact:** On RTX 5090 (`Chimachima Q2_K_XS`), `--trust-me-bro 3 --dspark --spec-tokens 6`
reaches **235.5 / 456.2 tok/s** on sampled prose (B1 / B4), **442.4 / 792.8 tok/s**
on sampled coding (B1 / B4; **531.1 tok/s** B1 at L2 `K=5`), and **230.2 / 378.2 tok/s**
over full 65,536-token prose / coding generations (`rep8_late=0.0` on prose,
`0/8` loops and `4/4` valid Python AST on 768-token evals, `3/3` 57k code
needle). On DGX Spark, L3 `K=6` reaches **60.2 / 135.7 tok/s** prose and
**187.7 / 215.9 tok/s** coding (`61.4 tok/s`, `rep8_late=0.0` over 65,536
tokens). Trade-offs: outputs shift toward the drafter's distribution, and 57k
exact-copy prose recall moves from `100%` (Exact / L1) to `76.6%` (L2) and
`58.4%` (L3).
[RTX 5090 results](speed.md#gpu-5090-1-inkling-dec3) ·
[DGX Spark results](speed.md#gpu-dgx-spark-1-inkling-dec3) ·
[RTX 5080 results](speed.md#gpu-5080-1-inkling-dec2)

### Experimental: single-pass consensus decoding (`--consensus`)

Pass `--consensus [N]` (default `N=5`) to `kaillm serve` to fan out each
`/v1/chat/completions` request into `N` diverse parallel streams in a single
batched GPU pass (sharing prompt prefill and working alongside `--dspark`/MTP),
returning one selected answer via a unified zero-execution selector (confidence-weighted
voting for structured/MC outputs, AST-guarded code MBR for coding, and static
HTML/WebGL hygiene + framing selection for long HTML artifacts). On Qwen4-35B-A3B
LiveCodeBench `v6` (`175` problems, zero execution), `--consensus` lifts BF16
`76.57% → 85.14%` (`+8.57 pp` at `N=8`) and 8 GB `dondon` `54.29% → 60.57%`
(`+6.29 pp` already at `N=2`), with `6/6` clean 3D Voxel HTML scenes. See
**[consensus.md](consensus.md)** for full details, flags, and caveats.

```bash
kaillm serve /path/to/Qwen4-35B-A3B-dondon-IQ2_XXS.gguf \
  --ple /path/to/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --consensus 2
```

### Inkling chat parsers, auto-KV sizing, and prefix caching

- **Automatic KV sizing for long context:** For default `--max-model-len <= 8192`,
  `kaillm serve` keeps the existing 2 GiB (`sm_86`) / 4 GiB (`sm_120`/`sm_121`)
  KV reservation. When `--max-model-len > 8192` is requested without an explicit
  `--kv-cache-memory-bytes`, the launcher reads the GGUF header and scales the
  BF16 KV reservation automatically to fit the requested context within available
  VRAM (for example, `6.88 GiB` for 131k on `Q3_K_M` on an RTX 3090, or raising
  an actionable error before engine startup if VRAM is insufficient).
- **Default reasoning & tool parsing:** With the GGUF's standard Inkling chat
  template, `kaillm serve` enables `--reasoning-parser inkling` and
  `--enable-auto-tool-choice --tool-call-parser inkling` automatically, cleanly
  separating `reasoning` / `reasoning_content`, visible `content`, and structured
  `tool_calls` in both streaming and non-streaming `/v1/chat/completions`
  responses. Pass `--reasoning-parser none`, `--no-enable-auto-tool-choice`, or
  custom parser flags to override.
- **Multi-turn prefix caching & CPU KV offload:** Pass `--enable-prefix-caching`
  to enable vLLM automatic prefix caching (vLLM aligns Inkling's short-conv
  cache automatically), cutting multi-turn 8k TTFT by `5.5–7.3×` and 16k
  shared-prefix TTFT by `25–27×` in both plain and `--dspark` serving. For
  multi-session host-RAM KV caching, vLLM's CPU offloading also works with
  `--enable-prefix-caching --extra-vllm-args '["--kv-offloading-size","8"]'`
  (ensure `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is unset).

### LFM3 tools and reasoning

The current source accepts function schemas in `tools` and returns structured
`tool_calls` with the standard LFM3 chat template. Thinking is returned
separately from final content in both streaming and complete responses. Read
`reasoning` or `reasoning_content`. Set
`chat_template_kwargs.enable_thinking=false` for direct answers or
`include_reasoning=false` to omit thinking from the response. Disable automatic
tool choice with `--no-enable-auto-tool-choice`. For custom templates, select
matching parsers via `--tool-call-parser` and `--reasoning-parser`.
[Release notes](docs/release-notes.md#november-27-2026)

## License and acknowledgments

kaiLLM uses Apache-2.0. Third-party components retain their own licenses.
[License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

Thanks to the vLLM, llama.cpp/ggml, PyTorch, Humming, and model-author communities.
