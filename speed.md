# kaiLLM prefill and decode speed

Prefill and decode are aggregate tokens/s across the batch. Historical comparison tables use 8,192 input and 65,536 output tokens per request unless their section states a different workload.

[Prose source (Moby-Dick)](https://raw.githubusercontent.com/GITenberg/Moby-Dick--Or-The-Whale_2701/bdf1948e6cd00963730971e5624e764a35f238c3/2701-0.txt) · [Code source (CPython)](https://raw.githubusercontent.com/python/cpython/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Lib/ast.py) · [Benchmark code](benchmarks/long_context/) · [Checkpoints](#checkpoint-files) · [Timing data](benchmarks/long_context/results.jsonl) · [Availability](#availability)

[1 × GTX 1660 SUPER](#gpu-1660s-1) · [1 × RTX 2060](#gpu-2060-1) · [1 × RTX 3050](#gpu-3050-1) · [1 × RTX 3060](#gpu-3060-1) · [1 × RTX 3080](#gpu-3080-1) · [1 × RTX 3090](#gpu-3090-1) · [4 × RTX 3090](#gpu-3090-4) · [1 × RTX 5070 Ti](#gpu-5070-ti-1) · [1 × RTX 5080](#gpu-5080-1) · [4 × RTX 5080](#gpu-5080-4) · [1 × RTX 5090](#gpu-5090-1) · [2 × RTX 5090](#gpu-5090-2) · [1 × RTX PRO 6000](#gpu-pro-6000-1) · [4 × RTX PRO 6000](#gpu-pro-6000-4) · [1 × DGX Spark](#gpu-dgx-spark-1)

Red marks a kaiLLM rate when llama.cpp was more than 10% faster on the matched workload (**not optimized**). A dash indicates a missing measurement. † marks output that differed from a plain run on the same engine with the same sampler.

**Archived greedy** selects the highest-probability token at each step (temperature 0). **Model-recommended** samples using the model publisher’s settings. Sampling can change the generated text and can affect draft acceptance and decode speed.

<a id="gpu-1660s-1"></a>

## 1 × GTX 1660 SUPER

<a id="gpu-1660s-1-model-qwen4"></a>

### Qwen4-35B-A3B

#### Exact FP16 with pageable CPU-RAM expert offloading (December 5)

Exact FP16 (`--dtype float16`, no Tensor Cores on `sm_75` GTX 1660 SUPER 6 GB, 5.63 GiB usable VRAM, 31 GiB host RAM) serving the 2-shard `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_XXS`) checkpoint with `--max-model-len 20480`, `--max-num-seqs 2`, `--spec-tokens 0`, eager execution, and `1.0 GiB` FP16 KV cache (`39,321` KV tokens, `1.92×` concurrency at 20k). All `40/40` routed MoE expert layers (`8.67 GiB`) stay in pageable host RAM and the `IQ4_NL` Engram table (`10.73 GiB`) stays in demand-paged CPU mmap (`0 MiB` VRAM, `0 MiB` pinned RAM).

| Checkpoint | Mode | 4,430-tok Prefill (tok/s) | B1 Decode (tok/s) | Long-Reasoning Decode¹ | Model Load / Peak VRAM |
|---|---|---:|---:|---:|---:|
| [Unsloth `UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (2-shard) | Exact FP16, 40/40 CPU offload, greedy | 126.8 (trial 1: 129.1) | 3.86 (128 tok, TTFT 2.03 s) | 4.55 tok/s | 3.34 GiB / 5,343 MiB |

¹ Mean decode throughput over 3 greedy GPQA Diamond reasoning prompts (`--max-model-len 20480`).

<a id="gpu-1660s-1-model-inkling"></a>

### Inkling 2 Mini

#### Exact Turing `sm_75` (TU116, no Tensor Cores) with CPU-RAM expert offloading (December 4)

Strictly **exact decoding only** (no `--trust-me-bro`) with an **exact FP16 KV cache** (`--dtype float16`, zero BF16 or FP8 KV) on a 6 GB GTX 1660 SUPER (`sm_75`, TU116, 22 SMs, no Tensor Cores, 6,144 MiB GDDR6). Automatic Turing `sm_75` FP16 dispatch, CUDA-core `NO_TC` GEMM/dequant fallbacks (zero illegal `mma.sync`/`wmma` Tensor Core ops across all 21 GGML quant formats + ITQ), Looped-First CPU-RAM expert offloading, and untied pinned-host `embed_tokens` run `Q1_0_XS` through `Q2_K_XXS` up to **57,344-token** FP16 context and **8k B=4** with zero OOMs.

**Track 1 exact — 8,192-token prompts (Prose / Coding, aggregate tok/s, exact FP16 KV)**

| Checkpoint (Disk Size) | Settings | Prefill (P / C) | 8k B1 Sampled (P / C) | 8k B1 Greedy (P / C) | 8k B4¹ (P / C) | 32k / 57k B1¹ (P / C) | VRAM Visits / Peak |
|---|---|---:|---:|---:|---:|---:|---|
| [kaiPTQ `Q1_0_XS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ) (4.7 GB) | `mbt=1024`, max-dec | 154.3 / 155.4 | **31.98 / 32.73** | **31.93 / 32.81** | **35.02 / 36.26** | 32k: **23.51 / 24.00**<br>57k: **20.35 / 21.80** | 89.3% (42.8/48) · 5,643 MiB |
| kaiPTQ `Q1_0_XS` (4.7 GB) | `mbt=2048`, max-pf | **159.5 / 158.3** | 31.10 / 31.76 | 30.46 / 31.67 | — | — | 85.3% (40.9/48) · 5,681 MiB |
| [kaiPTQ `Q2_K_XXS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) (6.1 GB) | `mbt=1024`, max-dec | 153.3 / 154.0 | **26.35 / 28.02** | **26.62 / 27.78** | — | — | 77.7% (37.3/48) · 5,715 MiB |
| [Dondon `Q2_K_XXS`](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) (6.1 GB) | `mbt=1024`, max-dec | 136.6 / 134.8 | **24.83 / 24.86** | **25.21 / 25.17** | **21.95 / 21.84** | 32k: **15.30 / 15.15**<br>57k: **14.44 / 13.77** | 80.4% (38.6/48) · 5,605 MiB |
| Dondon `Q2_K_XXS` (6.1 GB) | `mbt=2048`, max-pf | **142.6 / 139.9** | 24.59 / 23.60 | 23.88 / 24.35 | — | — | 77.1% (37.0/48) · 5,665 MiB |

¹ Zero-queuing 8k B=4 + 32k runs allocate `50,890` exact FP16 KV tokens (`kaiPTQ Q1_0_XS`: `58.0%` VRAM visits, peak `5,501 MiB`; `Dondon Q2_K_XXS`: `49.0%`, peak `5,439 MiB`). The 57k runs allocate `63,182` exact FP16 KV tokens (`kaiPTQ Q1_0_XS`: `52.1%`, peak `5,449 MiB`; `Dondon Q2_K_XXS`: `43.8%`, peak `5,389 MiB`).

**Track 3 lossless `--dspark --spec-tokens 5` (8,192-token prompts, exact FP16 KV)**

| Checkpoint | Prefill (P / C) | Prose B1 s / g (`ml`) | Code B1 s / g (`ml`) | VRAM Visits / Peak |
|---|---:|---:|---:|---|
| kaiPTQ `Q1_0_XS` + `--dspark K=5` | 181.9 / 181.3 | 3.81 (`1.65`) / 5.31 (`2.31`) | 6.87 (`3.07`) / **10.57** (`4.68`) | 64.1% (30.8/48) · 5,567 MiB |
| Dondon `Q2_K_XXS` + `--dspark K=5` | 153.1 / 152.8 | 2.76 (`1.53`) / 2.98 (`1.65`) | **8.76** (`4.92`) / **8.70** (`4.92`) | 53.5% (25.7/48) · 5,513 MiB |

**Exactness & quality (`8×2k` = 16,376 pos/domain exact PPL):** `kaiPTQ Q1_0_XS` `7.95975 / 2.14324` (`0/8` loops, `uniq4 = 0.747–1.000`, `max16_rep <= 2`, `4/4` Python AST), `kaiPTQ Q2_K_XXS` `7.33731 / 2.06531`, and `Dondon Q2_K_XXS` `7.82093 / 2.10199` (`2/4` Python AST) — all matching Ampere reference PPL within `<0.1%`, with `21/21` GGML quant formats passing exactness checks on TU116 (`has_tc=False`).

<a id="gpu-2060-1"></a>

## 1 × RTX 2060

<a id="gpu-2060-1-model-qwen4"></a>

### Qwen4-35B-A3B

#### Exact FP16 with pageable CPU-RAM expert offloading (December 5)

Exact FP16 (`--dtype float16`, Turing `sm_75` with Tensor Cores, RTX 2060 6 GB, 5.62 GiB usable VRAM, 31 GiB host RAM) serving the 2-shard `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_XXS`) checkpoint with `--max-model-len 20480`, `--max-num-seqs 2`, `--spec-tokens 0`, eager execution, and `1.0 GiB` FP16 KV cache (`39,321` KV tokens, `1.92×` concurrency at 20k). All `40/40` routed MoE expert layers (`8.67 GiB`) stay in pageable host RAM and the `IQ4_NL` Engram table (`10.73 GiB`) stays in demand-paged CPU mmap (`0 MiB` VRAM, `0 MiB` pinned RAM).

| Checkpoint | Mode | 4,430-tok Prefill (tok/s) | B1 Decode (tok/s) | Long-Reasoning Decode¹ | Model Load / Peak VRAM |
|---|---|---:|---:|---:|---:|
| [Unsloth `UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (2-shard) | Exact FP16, 40/40 CPU offload, greedy | 170.7 (trial 1: 166.4) | 4.58 (128 tok, TTFT 1.82 s) | 4.00 tok/s | 3.34 GiB / 5,338 MiB |

¹ Mean decode throughput over 4 greedy GPQA Diamond reasoning prompts (`--max-model-len 20480`).

<a id="gpu-2060-1-model-inkling"></a>

### Inkling 2 Mini

#### Exact Turing `sm_75` (TU106, Tensor Cores) with CPU-RAM expert offloading (December 4)

Strictly **exact decoding only** (no `--trust-me-bro`) with an **exact FP16 KV cache** (`--dtype float16`, zero BF16 or FP8 KV) on a 6 GB RTX 2060 (`sm_75`, TU106, 30 SMs, FP16/INT8 Tensor Cores, 6,144 MiB GDDR6). Automatic Turing FP16 dispatch, Looped-First CPU-RAM expert offloading, and untied pinned-host `embed_tokens` run `Q1_0_XS` through `Q2_K_XXS` up to **57,344-token** FP16 context and **8k B=4** with zero OOMs.

**Track 1 exact — 8,192-token prompts (Prose / Coding, aggregate tok/s, exact FP16 KV)**

| Checkpoint (Disk Size) | Settings | Prefill (P / C) | 8k B1 Sampled (P / C) | 8k B1 Greedy (P / C) | 8k B4¹ (P / C) | 32k / 57k B1¹ (P / C) | VRAM Visits / Peak |
|---|---|---:|---:|---:|---:|---:|---|
| [kaiPTQ `Q1_0_XS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ) (4.7 GB) | `mbt=1024`, max-dec | 183.3 / 181.9 | **34.80 / 35.85** | **34.88 / 34.40** | **31.97 / 32.50** | 32k: **20.80 / 21.52**<br>57k: **17.58 / 18.67** | 88.9% (42.7/48) · 5,500 MiB |
| kaiPTQ `Q1_0_XS` (4.7 GB) | `mbt=2048`, max-pf | **199.0 / 195.0** | 32.29 / 33.45 | 32.22 / 31.76 | — | — | 84.9% (40.8/48) · 5,660 MiB |
| [kaiPTQ `Q2_K_XXS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) (6.1 GB) | `mbt=1024`, max-dec | 183.0 / 175.9 | **25.28 / 27.34** | **25.13 / 27.46** | — | — | 77.4% (37.2/48) · 5,450 MiB |
| [Dondon `Q2_K_XXS`](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) (6.1 GB) | `mbt=1024`, max-dec | 198.4 / 186.6 | **25.90 / 26.03** | **26.00 / 26.11** | **19.77 / 19.15** | 32k: **14.34 / 13.53**<br>57k: **13.18 / 13.37** | 80.1% (38.4/48) · 5,560 MiB |
| Dondon `Q2_K_XXS` (6.1 GB) | `mbt=2048`, max-pf | **218.9 / 213.1** | 24.63 / 24.55 | 24.67 / 24.59 | — | — | 76.8% (36.9/48) · 5,660 MiB |

¹ Zero-queuing 8k B=4 + 32k runs allocate `50,890` exact FP16 KV tokens (`kaiPTQ Q1_0_XS`: `56.2%` VRAM visits, peak `5,476 MiB`; `Dondon Q2_K_XXS`: `48.2%`, peak `5,434 MiB`). The 57k runs allocate `63,182` exact FP16 KV tokens (`kaiPTQ Q1_0_XS`: `51.2%`, peak `5,482 MiB`; `Dondon Q2_K_XXS`: `43.6%`, peak `5,426 MiB`).

**Track 3 lossless `--dspark --spec-tokens 5` (8,192-token prompts, exact FP16 KV)**

| Checkpoint | Prefill (P / C) | Prose B1 s / g (`ml`) | Code B1 s / g (`ml`) | VRAM Visits / Peak |
|---|---:|---:|---:|---|
| kaiPTQ `Q1_0_XS` + `--dspark K=5` | 164.8 / 166.5 | 4.87 (`1.66`) / 6.05 (`2.05`) | **13.43** (`4.54`) / **14.20** (`4.78`) | 62.5% (30.0/48) · 5,580 MiB |
| Dondon `Q2_K_XXS` + `--dspark K=5` | 214.0 / 210.6 | 3.25 (`1.60`) / 3.33 (`1.63`) | **9.93** (`4.92`) / **9.51** (`4.78`) | 52.7% (25.3/48) · 5,562 MiB |

**Exactness & quality (`8×2k` = 16,376 pos/domain exact PPL):** `kaiPTQ Q1_0_XS` `7.95983 / 2.14168` (`0/8` loops, `uniq4 = 0.795–1.000`, `max16_rep <= 2`, `3/4` AST / `2/2` greedy AST), `kaiPTQ Q2_K_XXS` `7.33404 / 2.06392`, and `Dondon Q2_K_XXS` `7.81161 / 2.10097` (`4/4` Python AST) — all with zero degradation (`< +0.1%` PPL delta vs Ampere reference), with `21/21` GGML quant formats passing exactness checks on TU106 (`has_tc=True`).

<a id="gpu-3050-1"></a>

## 1 × RTX 3050

<a id="gpu-3050-1-model-inkling"></a>

### Inkling 2 Mini

#### Exact decoding with CPU-RAM expert offloading (December 3)

Strictly **exact decoding only** (no `--trust-me-bro`) with an **exact BF16 KV cache** on a 6 GB RTX 3050 (5.69–5.71 GiB usable VRAM). On stock `main` (`1b8e1f3`), **0 of 5** checkpoints booted (all OOM, including `--cpu-fit 8k`). Automatic Looped-First CPU-RAM expert offloading (`inkling/expert_offload.py`), untied pinned-host `embed_tokens` (`KAILLM_HOST_EMBEDDING=1`), the persistent AVX2+FMA+F16C CUDA-Graph HostNode engine with 30 ms adaptive spin-then-sleep (`inkling_offload_cuda.cu`), and fused double-buffered async PCIe DMA prefill unlock all seven checkpoints—from 4.7 GB `Q1_0_XS` up to 15.8 GB `UD-Q4_K_M`—and up to 57,344-token BF16 context with zero OOMs and zero KV queuing.

**Track 1 exact — 8,192-token prompts (Prose / Coding, aggregate tok/s, exact BF16 KV)**

| Checkpoint (Disk Size) | Settings | Prefill (P / C) | 8k B1 Sampled (P / C) | 8k B1 Greedy (P / C) | 8k B4¹ (P / C) | 32k / 57k B1 (P / C) | VRAM Visits / Peak |
|---|---|---:|---:|---:|---:|---:|---|
| [kaiPTQ `Q1_0_XS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ) (4.7 GB)² | `mbt=1024`, max-dec | 486.5 / 484.0 | **25.52 / 26.66** | **25.36 / 26.50** | **23.24 / 23.77** | 32k: **13.71 / 14.02**<br>57k: **11.68 / 12.38** | 84.8% (40.7/48) · 5,567 MiB |
| kaiPTQ `Q1_0_XS` (4.7 GB)² | `mbt=2048`, max-pf | **503.9 / 502.4** | 23.33 / 23.97 | 23.56 / 24.00 | — | — | 79.6% (38.2/48) · 5,671 MiB |
| [kaiPTQ `Q2_K_XXS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) (6.1 GB) | `mbt=1024`, max-dec | 408.3 / 406.9 | **17.63 / 19.56** | **17.63 / 19.59** | **15.11 / 16.06** | 32k: **9.54 / 9.98**<br>57k: **8.19 / 9.25** | 75.0% (36/48) · 5,727 MiB |
| kaiPTQ `Q2_K_XXS` (6.1 GB) | `mbt=2048`, max-pf | **463.9 / 457.6** | 15.26 / 16.88 | 15.24 / 16.90 | — | — | 67.8% (32.5/48) · 5,793 MiB |
| [Dondon `Q2_K_XXS`](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) (6.1 GB) | `mbt=1024`, max-dec | 283.7 / 275.6 | **14.17 / 13.10** | **14.20 / 13.30** | **8.59 / 8.31** | 32k: **5.84 / 6.41** | 75.5% (36.2/48) · 5,443 MiB |
| Dondon `Q2_K_XXS` (6.1 GB) | `mbt=2048`, max-pf | **330.4 / 323.9** | 11.95 / 12.02 | 11.96 / 11.95 | — | — | 68.4% (32.8/48) · 5,647 MiB |
| [kaiPTQ `Q2_K_XS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (7.5 GB) | `mbt=2048` | **356.7 / 354.6** | 8.30 / 8.74 | 8.37 / 8.69 | — | — | 60.0% (28.8/48) · 5,775 MiB |
| [Unsloth `UD-IQ1_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (7.5 GB) | `mbt=2048` | **307.5 / 299.7** | 8.07 / 8.17 | 9.12 / 8.45 | — | — | 57.0% (27.4/48) · 5,751 MiB |
| [Unsloth `UD-Q2_K_XL`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (8.6 GB) | `mbt=2048` | **291.5 / 286.4** | 7.20 / 7.19 | 7.19 / 7.73 | — | — | 50.4% (24.2/48) · 5,735 MiB |
| [Unsloth `UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (15.8 GB) | `mbt=2048` | **198.1 / 197.3** | 6.43 / 6.24 | **7.75 / 7.74** | **8.97 / 10.25** | 32k: **6.67 / 4.36** | 25.8% (12.4/48) · 5,701 MiB |

¹ Zero-queuing B=4 + 32k runs allocate `50,890` exact BF16 KV tokens (`Running: 4, Waiting: 0`, peak KV `85.9%–87.3%`). The 57k runs allocate `63,182` exact BF16 KV tokens (`max_kv = 78.4%`, peak `5,555–5,655 MiB`). Strategy ablation on 15.8 GB `UD-Q4_K_M` (8k B1 decode): zero-copy PCIe `0.96` → DMA+LRU `1.78` → CPU sequential `4.69` → CPU Looped-First `5.92` → final adaptive-spin v3 `7.75 tok/s` (**8.07×** over zero-copy).

² `kaiPTQ Q1_0_XS` (with `kaillm.inkling.comp` v1 dense MoE compensators) was measured on an RTX 3050 6 GB (`5.71 GiB` usable VRAM) host with Ryzen 7 3700X (8C/16T), 64 GB DDR4, and PCIe Gen4 x8, whereas the `Q2_K_XXS`–`UD-Q4_K_M` rows were measured on an RTX 3050 6 GB (`5.69 GiB` usable) host with Xeon E3-1240 v6 (4C/8T), 30 GB DDR4, and PCIe Gen3 x4 (~2.83 GB/s). To separate model size from host speed, `kaiPTQ Q2_K_XXS` was also timed on the same Ryzen 7 3700X host (`mbt=1024`: `477.4 / 476.5` prefill, `19.19s·19.22g / 21.10s·21.13g` B1, 16k PPL `7.34538 / 2.06354`; `mbt=2048`: `490.2 / 491.5` warm prefill, `16.95s·16.97g / 18.53s·17.91g` B1): shrinking experts `-27.2%` (`-53.7%` host-offloaded bytes) gives a pure **`+33.0% / +26.4%`** (`mbt=1024`) and **`+37.6% / +29.4%`** (`mbt=2048`) same-host decode speedup. (`mbt=2048` prefill shows warm steady-state rates after first-request Triton JIT compile.)

**Track 3 lossless `--dspark --spec-tokens 5` (8,192-token prompts, exact BF16 KV)**

| Checkpoint | Prefill (P / C) | Prose B1 s / g (`ml`) | Code B1 s / g (`ml`) | Peak VRAM |
|---|---:|---:|---:|---:|
| kaiPTQ `Q1_0_XS` + `--dspark K=5`² | 461.5 / 457.0 | 9.69 (`1.63`) / 12.08 (`2.05`) | **28.22** (`4.57`) / **27.39** (`4.54`) | 5,565 MiB |
| kaiPTQ `Q2_K_XXS` + `--dspark K=5` | 304.6 / 306.4 | 5.59 (`1.59`) / 6.34 (`1.80`) | 13.44 (`3.53`) / **19.12** (`5.08`) | 5,745 MiB |
| Dondon `Q2_K_XXS` + `--dspark K=5` | 252.8 / 246.3 | 3.01 (`1.68`) / 3.52 (`1.90`) | 8.40 (`4.57`) / 9.06 (`4.92`) | 5,475 MiB |

**Exactness & quality (16,376 pos/domain `8×2k` exact PPL):** `kaiPTQ Q1_0_XS` `7.96130 / 2.14132` (with `kaillm.inkling.comp` v1 compensators active; disabling via `KAILLM_INKLING_COMP_DISABLE=1` degrades PPL to `8.02333 / 2.16275` (`+0.78% / +1.00%`) while saving only `32 MiB` VRAM and `~2.4–3.1%` decode time), `kaiPTQ Q2_K_XXS` `7.34534 / 2.06498` (`+0.065% / +0.088%` vs RTX 3080 stock; same-host Ryzen check `7.34538 / 2.06354`), `Dondon Q2_K_XXS` `7.82166 / 2.10052` (`-0.035% / -0.057%`), and 15.8 GB `UD-Q4_K_M` `6.99177 / 1.98955` (`+0.025% / +0.073%` vs RTX 5090 stock). `kaiPTQ Q1_0_XS`, `kaiPTQ Q2_K_XXS`, and `UD-Q4_K_M` all passed `0/8` loops (`uniq4_ratio = 0.786–1.000`, `max16_rep <= 2`) and `2/2` greedy Python AST.

<a id="gpu-3060-1"></a>

## 1 × RTX 3060

The RTX 3060 runs use 512- and 2,048-token prompts from held-out text for prefill, and 512 output tokens per stream for decode (chat prompts, thinking on, temperature 1.0). kaiLLM main installed with `bash install.sh`, which builds the GGUF CUDA extension on this GPU; llama.cpp b12870 with its f16 KV cache.

<a id="gpu-3060-1-model-inkling"></a>

### Inkling 2 Mini

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) (Q2_K_XXS)

| Cell | kaiLLM | llama.cpp | kaiLLM settings |
|---|---:|---:|---|
| Prefill, 512-token prompt | 737.9 | 649 | BF16 KV · 2,048-token prefill chunks |
| Prefill, 2,048-token prompt | 995.0 | 674 | BF16 KV · 2,048-token prefill chunks |
| Decode, batch 1 | 58.3 | 52.1 | BF16 KV |
| Decode, batch 8 | 145.8 | 102.1 | BF16 KV |
| Decode, batch 16 | 165.5 | 105.4 | BF16 KV |

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) (Q2_K_S)

| Cell | kaiLLM | llama.cpp | kaiLLM settings |
|---|---:|---:|---|
| Prefill, 512-token prompt | 641.4 | 686 | FP8 KV · 1,024-token prefill chunks |
| Prefill, 2,048-token prompt | 728.6 | 692 | FP8 KV · 1,024-token prefill chunks |
| Decode, batch 1 | 55.1 | 47.0 | FP8 KV |
| Decode, batch 4 | 105.7 | 82.2 | FP8 KV |
| Decode, batch 8 | 127.4 | 91.0 | FP8 KV |
| 76,000-token prompt: prefill / decode | 413 / 35.6 | 458 / 32.7 | FP8 KV (llama.cpp q8_0) |

#### [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) (Q2_K_XXS)

| Cell | kaiLLM | llama.cpp | kaiLLM settings |
|---|---:|---:|---|
| Prefill, 512-token prompt | 521 | Unsupported GGUF | BF16 KV |
| Prefill, 2,048-token prompt | 663 | Unsupported GGUF | BF16 KV |
| Decode, batch 1 | 48.8 | Unsupported GGUF | BF16 KV |
| Decode, batch 8 | 124 | Unsupported GGUF | BF16 KV |

The 76,000-token cell and the Chimachima rows were measured on the same code before it reached main.

<a id="gpu-3080-1"></a>

## 1 × RTX 3080

<a id="gpu-3080-1-model-inkling"></a>

### Inkling 2 Mini

#### Ampere `sm_86` exact kernels (December 3)

Strictly **exact decoding only** (no `--trust-me-bro`) with an **exact BF16 KV cache** on a 10 GB RTX 3080 (`sm_86`, 9.64 GiB usable GDDR6X, 68 SMs, 5 MiB L2). Enabling `sm_86` fast kernels (`attn_cuda.py`, `iq_cuda.py`, `itq_moe.py`), 85 MiB L2/VRAM-chunked prefill workspaces (`bf16` ITQ prefill), `params.clear()` VRAM recovery, and `KAILLM_HOST_EMBEDDING=1` keeps 6.1–7.5 GB checkpoints 100% GPU-resident while unlocking true concurrent 8k B=4, 57k BF16 context, 8.6 GB `UD-Q2_K_XL`, and lossless `--dspark K=5` (all OOM on stock `1b8e1f3`).

**Track 1 exact — stock `1b8e1f3` vs December 3 (8,192-token & 57,344-token prompts, Prose / Coding tok/s, exact BF16 KV)**

| Checkpoint (Size) | Build & Placement | Prefill (P / C) | 8k B1 (P / C) | 8k B2 / B4 (P / C) | 57k B1 (P / C) | KV Toks / Peak |
|---|---|---:|---:|---:|---:|---:|
| [kaiPTQ `Q2_K_XXS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) (6.1 GB) | Stock `1b8e1f3` (100% GPU) | 858.9 / 861.5 | 65.8 / 67.0 | OOM / queued¹ | OOM | 28,043 / 9,827 MiB |
| **kaiPTQ `Q2_K_XXS`** (6.1 GB) | **Dec 3 exact (100% GPU + host emb)** | **1,714.8 / 1,679.3** | **100.3 / 101.9** | **B4: 210.9 / 215.0** | **82.7 / 83.8** | 60,806 / 9,779 MiB |
| [Dondon `Q2_K_XXS`](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) (6.1 GB) | Stock `1b8e1f3` (100% GPU) | 1,427.3 / 1,394.2 | 82.0 / 82.4 | B4: 193.5 / 194.7 | 70.1 / 70.1 | 61,164 / 9,715 MiB |
| **Dondon `Q2_K_XXS`** (6.1 GB) | **Dec 3 exact (100% GPU + host emb)** | **1,691.3 / 1,570.5** | **107.7 / 107.3** | **B4: 195.4 / 194.8** | **87.3 / 87.1** | 58,418 / 9,811 MiB |
| [kaiPTQ `Q2_K_XS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (7.5 GB) | Dec 3 exact (100% GPU; stock OOM) | **1,998.5 / 1,977.4** | **105.3 / 106.1** | **B2: 151.0 / 153.5** | — | 23,291 / 9,857 MiB |
| [Dondon `Q2_K_XS`](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (7.5 GB) | Dec 3 exact (100% GPU + host emb) | 1,439.7 / 1,681.9 | 101.0 / 101.0 | — | — | 13,022 / 9,655 MiB |
| [Unsloth `UD-IQ1_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (7.5 GB) | Stock `1b8e1f3` (100% GPU) | 1,412.3 / 1,408.3 | 79.5 / 78.8 | OOM | — | 9,511 MiB |
| **Unsloth `UD-IQ1_M`** (7.5 GB) | **Dec 3 exact (100% GPU + host emb)** | **1,566.8 / 1,497.3** | **100.9 / 100.8** | — | — | 12,295 / 9,555 MiB |
| [Unsloth `UD-Q2_K_XL`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (8.6 GB) | Dec 3 exact (96.2% VRAM; stock OOM) | 392.9 / 432.6 | 56.8 / 66.8 | — | — | 18,027 / 9,639 MiB |

¹ Stock `1b8e1f3` `kaiPTQ Q2_K_XXS` only fit `28,043` BF16 KV tokens (`< 33,792` needed for 4×8k; larger KV OOM'd), queuing the 4th stream. Every December 3 run verified `Running: B, Waiting: 0` (`max_kv = 59.4%–87.0%`).

**Track 3 lossless `--dspark --spec-tokens 5` (stock `1b8e1f3` OOM; exact BF16 KV)**

| Checkpoint | Placement | Prefill (P / C) | Prose B1 s / g (`ml`) | Prose B2 s / g (`ml`) | Code B1 s / g (`ml`) | Code B2 s / g (`ml`) | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| **kaiPTQ `Q2_K_XXS` + `--dspark K=5`** | 100% GPU (`20,878` KV) | 1,462–1,602 | 59.6 (`1.64`) / 71.6 (`1.98`) | 85.9 (`1.77`) / 106.6 (`2.15`) | **156.1** (`4.28`) / **209.0** (`5.63`) | 151.4 (`3.24`) / **261.1** (`5.19`) | 9,725 MiB |
| kaiPTQ `Q2_K_XS` + `--dspark K=5` | 96.6% VRAM (`10,535` KV) | 1,386–1,701 | 23.5 (`1.67`) / 30.8 (`2.22`) | — | 47.3 (`3.40`) / 78.8 (`5.51`) | — | 9,773 MiB |

**Exactness & quality (16,376 pos/domain `8×2k` exact PPL vs `KAILLM_INKLING_BLACKWELL_FAST=0`):** `kaiPTQ Q2_K_XXS` Prose `+0.030%` (`7.34060 → 7.34282`) / Coding `+0.094%` (`2.06316 → 2.06510`); `Dondon Q2_K_XXS` Prose `-0.020%` (`7.82441 → 7.82281`) / Coding `-0.030%` (`2.10172 → 2.10110`). At 57k context, `kaiPTQ Q2_K_XXS` achieved `2/3` code needle recall, `0/8` loops (`uniq4_ratio = 0.842–1.000`, `max16_rep <= 2`), and `2/2` greedy Python AST.

<a id="gpu-3090-1"></a>

## 1 × RTX 3090

<a id="gpu-3090-1-model-lfm"></a>

### LFM3 1.7B

#### [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) (QAD-Q4_0)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 20898.7 | 5336.8 | 291.2 | 206.5 | Unrecorded | Archived greedy |
| 1 | plain | code | 20911.8 | 4079.5 | 288.6 | 207.5 | Unrecorded | Archived greedy |
| 2 | plain | prose | 20955.9 | 5207.6 | 525.8 | 222.8 | Unrecorded | Archived greedy |
| 2 | plain | code | 20767.6 | 3652.8 | 522.8 | 224.7 | Unrecorded | Archived greedy |
| 8 | ngram1 | prose | 21460.3 | — | 1681.2 | — | Unrecorded | Archived greedy |
| 8 | ngram1 | code | 21190.4 | — | 1609.2 | — | Unrecorded | Archived greedy |

#### [kaitchup/LFM3-1.7B-suisui-GGUF](https://huggingface.co/kaitchup/LFM3-1.7B-suisui-GGUF/tree/6fcfa6348c8399bd436b7ccd8a0c5e6c9dfe765b) (Q4_0_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 4 | ngram3 | prose | 21307.1 | 5134.6 | 2297.3 | 388.8 | Unrecorded | Archived greedy |
| 4 | ngram3 | code | 21027.1 | 4077.3 | 2136.5 | 288.0 | Unrecorded | Archived greedy |
| 16 | plain | prose | — | 5903.8 | — | 279.8 | Unrecorded | Archived greedy |
| 16 | plain | code | — | 5616.1 | — | 280.8 | Unrecorded | Archived greedy |

<a id="gpu-3090-1-model-daisy"></a>

### DaisyRose 27B

#### [kaitchup/DaisyRose-27B-dondon-GGUF](https://huggingface.co/kaitchup/DaisyRose-27B-dondon-GGUF/tree/3592e073925dbdbc65a340fca851fc01b8d2c409) (IQ2_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 1365.9 | 1293.1 | 41.2 | 33.1 | Unrecorded | Archived greedy |
| 1 | plain | code | 1354.6 | 1294.3 | 41.3 | 33.2 | Unrecorded | Archived greedy |
| 1 | mtp5 | prose | 1340.2 | 1075.4 | 104.2† | 102.0† | Unrecorded | Archived greedy |
| 1 | mtp5 | code | 1333.5 | 1013.4 | 112.7† | 101.3† | Unrecorded | Archived greedy |

<a id="gpu-3090-1-model-qwen"></a>

### Qwen3.8 27B

#### [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9) (UD-Q2_K_XL)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 1487.3 | 1418.1 | 43.6 | 34.5 | Unrecorded | Archived greedy |
| 1 | plain | code | 1466.1 | — | 43.6 | — | Unrecorded | Archived greedy |

#### [kaitchup/Qwen3.8-27B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen3.8-27B-chimachima-kaiPTQ/tree/aa5396581a0d09201312c0262dcfa2d0e1871eba) (Q2_K_XXS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 2322.2 | Unsupported GGUF | 47.9 | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | plain | code | 2284.3 | Unsupported GGUF | 47.9 | Unsupported GGUF | Unrecorded | Archived greedy |

<a id="gpu-3090-1-model-inkling"></a>

### Inkling 2 Mini

<a id="gpu-3090-1-inkling-dec3"></a>

#### RTX 3090 exact, native Ampere INT8 TC `--trust-me-bro 1|2|3`, and DSpark kernels (December 3)

![Inkling 2 Mini RTX 3090 exact throughput](docs/images/rtx3090-exact-throughput.png)

Prose and Coding at `--max-model-len 73728` with an **exact BF16 KV cache** across every track and `--trust-me-bro` level (`1`, `2`, `3`) on a 24 GB RTX 3090 (`sm_86`, 82 SMs, 6 MiB L2, 936 GB/s, 23.56 GiB usable VRAM). Key Ampere `sm_86` 24 GB optimizations: 82-SM attention split schedules, hybrid `_C_gguf.ggml_moe_a8_vec` (`dp4a`) + `iq_cuda` decode dispatch, concurrent hybrid ITQ+NVFP4 side-stream (`KAILLM_ITQ_HYBRID_STREAM=1`), 24 GB shared prefill workspaces (`ec=64/128` ITQ, `ec=32/64` GGUF), Triton BF16 Tensor-Core DSpark verification attention (`1.7–5.2×` faster in CUDA graphs), and **native Ampere `sm_86` INT8 Tensor Core (`W8A8`) GGUF MoE prefill** across all 22 GGML formats under `--trust-me-bro` (`1.95–2.60×` faster prefill MoE on `sm_86`). Decode rates are aggregate tokens/s across the batch (zero KV-exhaustion queuing, 0 OOMs).

**Track 1 exact & Track 2 (`--trust-me-bro 1|2|3`) — 8,192-token & 57,344-token prompts (Prose / Coding tok/s)**

| Checkpoint | Mode | Prefill (P / C) | 8k B1 (P / C) | 8k B4 (P / C) | 8k B8 / B16 (P / C) | 8k B24¹ (P / C) | 57k B1 (P / C) | 57k B2 / B4 (P / C) | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [kaiPTQ `Q2_K_XXS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) | Stock `97b3fdc` exact | 2,288 / 2,320 | 72.3 / 72.9 | 166.0 / 171.9 | B16: 303.9 / 311.9 | — | 63.7 / 65.5 | B4: 131.2 / 133.9 | 23,224 MiB |
| **kaiPTQ `Q2_K_XXS`** | **Dec 3 exact** | **3,714 / 3,712** | **110.1 / 111.4** | **224.6 / 230.3** | **B16: 416.6 / 416.8** | — | **91.0 / 92.1** | **B4: 165.8 / 167.5** | 22,414 MiB |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro 1` | 5,265 / 5,292 | 120.4 / 122.0 | 245.3 / 253.6 | B16: 445.8 / 449.1 | — | 119.4 / 121.9 | — | 22,676 MiB |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro 2` | 5,353 / 5,387 | 133.1 / 134.8 | 301.0 / 312.0 | B16: 516.4 / 530.5 | — | 132.6 / 134.6 | — | 22,630 MiB |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro 3` | 5,563 / 5,595 | 137.9 / 139.5 | 328.1 / 339.1 | B16: 546.2 / 568.7 | **719.0 / 726.6** | 136.6 / 139.8 | **B4: 332.8 / 340.3** | 23,416 MiB |
| [kaiPTQ `Q2_K_XS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) | Dec 3 exact | 3,745 / 3,762 | 114.8 / 116.2 | 226.9 / 232.9 | B16: 405.9 / 407.8 | — | 94.2 / 94.9 | B2: 128.3 / 130.1 | 22,028 MiB |
| [Dondon `Q2_K_XXS`](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) | Stock `97b3fdc` exact | 2,783 / 2,791 | 87.5 / 87.2 | 194.3 / 194.0 | B16: 345.3 / 342.0 | — | 75.7 / 75.5 | B4: 148.7 / 147.6 | 22,174 MiB |
| **Dondon `Q2_K_XXS`** | **Dec 3 exact** | **3,420 / 3,435** | **126.5 / 126.3** | **245.9 / 247.3** | **B16: 361.8 / 360.4** | — | **101.7 / 102.1** | **B4: 177.8 / 177.8** | 21,934 MiB |
| Dondon `Q2_K_XXS` | `--trust-me-bro 3` (INT8 TC) | **5,746 / 5,708** | **155.7 / 156.1** | **361.8 / 364.5** | **B16: 574.7 / 573.8** | 650.4 / 645.3 | **155.9 / 156.0** | **B4: 366.6 / 365.7** | 22,972 MiB |
| [Unsloth `UD-Q2_K_XL`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (8.6 GB) | Dec 3 exact | 3,412 / 3,433 | 114.4 / 114.4 | 215.7 / 216.7 | B16: 318.0 / 315.8 | — | 94.1 / 94.6 | B2: 126.0 / 125.6 | 21,552 MiB |
| [Unsloth `UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (16 GB) | Stock `97b3fdc` exact | 1,717 / 1,717 | 63.1 / 63.0 | 111.3 / 111.0 | B8: 137.0 / 136.7 | — | 56.5 / 56.5 | — | 22,584 MiB |
| **Unsloth `UD-Q4_K_M`** (16 GB) | **Dec 3 exact** | **2,717 / 2,729** | **97.4 / 97.3** | **160.8 / 161.9** | **B8: 201.5 / 198.3** | — | **82.8 / 82.9** | — | 22,710 MiB |
| Unsloth `UD-Q4_K_M` (16 GB) | `--trust-me-bro 3` (INT8 TC) | **4,659 / 4,563** | **135.7 / 130.4** | **259.6 / 259.2** | **B8: 309.7 / 309.0** | — | **132.8 / 135.0** | — | 22,374 MiB |

¹ On 24 GB RTX 3090 with exact BF16 KV (`13.22 GiB` reservation, `266,282` KV tokens), maximum zero-queuing 8k concurrency for 6.1 GB checkpoints is `B24` (`Running: 24, Waiting: 0, 75.1%` KV usage); 16 GB `UD-Q4_K_M` caps cleanly at `B8` (`5.00 GiB` KV, `121,398` tokens).

**Track 3 lossless `--dspark` & Track 2+3 anti-looping lossy spec (Prose / Coding, sampled `s` / greedy `g`)**

| Checkpoint | Mode | Prefill (P / C) | Prose B1 s / g | Prose B4 s / g | Prose 57k s / g | Code B1 s / g | Code B4 s / g | Code 57k s / g | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| kaiPTQ `Q2_K_XS` | Stock `97b3fdc` `--dspark K=5` | 2,175 / 2,180 | 60.8 / 77.3 | 102.9 / 139.3 | 53.3 / 69.1 | 156.3 / 184.9 | 179.5 / 273.1 | 123.3 / 132.7 | 23,162 MiB |
| **kaiPTQ `Q2_K_XS`** | **Dec 3 lossless `--dspark K=5`** | **3,702 / 3,709** | **66.4** / 68.4 | **146.6 / 186.2** | **64.3 / 77.9** | **163.3 / 201.1** | **275.0 / 352.9** | **144.5 / 139.4** | 22,316 MiB |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro 2 --dspark K=5` | 5,363 / 5,363 | 96.1 / 85.6 | 201.2 / 196.4 | 96.5 / 87.1 | **250.2** / 230.0 | 359.9 / 342.3 | **164.8** / 119.2 | 21,922 MiB |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro 3 --dspark K=6` | 5,572 / 5,560 | **117.2** / 96.6 | **251.5** / 193.8 | **100.7** / 88.2 | 247.1 / **235.2** | **416.0 / 386.6** | 154.2 / **149.8** | 21,896 MiB |
| Unsloth `UD-Q4_K_M` | Stock `97b3fdc` `--dspark K=5` | 1,715 / 1,710 | 34.3 / 40.6 | 90.8 / 125.6 | 36.0 / 42.0 | 74.1 / 106.7 | 156.4 / 193.4 | 67.2 / 83.3 | 23,080 MiB |
| **Unsloth `UD-Q4_K_M`** | **Dec 3 lossless `--dspark K=5`** | **2,700 / 2,706** | **48.6 / 55.3** | **93.8** / 114.1 | **43.4 / 57.1** | **136.6 / 155.1** | 148.5 / **219.9** | **90.6 / 108.2** | 22,894 MiB |
| Unsloth `UD-Q4_K_M` | `--trust-me-bro 2 --dspark K=5` | 4,451 / 4,408 | 74.1 / 66.8 | 133.3 / 123.8 | 69.3 / 71.7 | 140.4 / 154.0 | 230.1 / 212.3 | 140.8 / 116.6 | 22,334 MiB |
| Unsloth `UD-Q4_K_M` | `--trust-me-bro 3 --dspark K=6` | 4,601 / 4,542 | **80.9** / 57.4 | **157.3 / 128.9** | **84.8 / 77.5** | **175.2 / 186.3** | **293.4 / 286.9** | **163.1 / 123.0** | 22,266 MiB |

**Full 65,536-token generation (4,096-token prompts, temperature 1.0, `ignore_eos`, exact BF16 KV, 0 OOM)**

| Checkpoint | Mode | Prose B1 (tok/s) | Prose `rep8_late` | Code B1 (tok/s) | Code `rep8_late` | Spec `mean_len` (P / C) | Peak VRAM |
|---|---|---:|---:|---:|---:|---|---:|
| kaiPTQ `Q2_K_XXS` | Exact default | **99.4** | 0.923 | 99.4 | 0.000 | — | 19,628 MiB |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro 3 --dspark --spec-tokens 6` | 79.2 | 0.173 | **192.9** | 0.586 | 1.56 / 3.86 | 21,734 MiB |

**Exactness & quality:** 16,376 pos/domain (`8×2k`) exact PPL vs stock `main` (`97b3fdc`): `kaiPTQ Q2_K_XXS` Prose `+0.090%` (`7.33872 → 7.34534`) / Coding `-0.058%` (`2.06569 → 2.06449`); `Dondon Q2_K_XXS` Prose `-0.052%` (`7.82457 → 7.82054`) / Coding `+0.056%` (`2.10010 → 2.10128`); `Unsloth UD-Q4_K_M` Prose `-0.004%` (`6.99105 → 6.99076`) / Coding `-0.050%` (`1.98816 → 1.98716`). Decode quality (`768`-token evals + 57k code needle): `kaiPTQ Q2_K_XXS` Exact `0/8` loops (`uniq4 = 0.941–1.000` sampled, `0.687–1.000` overall) and `4/4` Python AST; `kaiPTQ Q2_K_XS` L2 `K=5` `0/4` sampled loops, `4/4` AST, `2/3` 57k code needle; L3 `K=6` `0/4` sampled loops, `2/2` sampled AST (`3/4` total), `3/3` 57k code needle; `Dondon Q2_K_XXS` L3 `0/4` sampled loops, `4/4` AST, `2/3` 57k code needle; `UD-Q4_K_M` L3 `0/4` sampled loops, `3/4` AST.

**131k context (`kaiPTQ Q3_K_M`, 12 GB), concurrency, prefix caching & chunked-prefill TPOT tradeoff**

Booted via `kaillm serve Inkling-2-Mini-chimachima-kaiPTQ-Q3_K_M.gguf --max-model-len 131072` **without** `--kv-cache-memory-bytes` (auto-sized to `6.88 GiB` BF16 KV → `188,258` KV tokens, `1.44×` concurrency at 131k, `19,702 MiB` boot / `21,030 MiB` peak) with default `--reasoning-parser inkling` and `--tool-call-parser inkling`.

| Mode (`kaiPTQ Q3_K_M`, 131k ctx) | Short B1 (tok/s) | Short B2 | Short B4 | Short B8 | Short B16 | 16k Prefill (P / C) | 16k Decode (P / C) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact (`bt=2048`) | 112.4 (`8.9 ms` p50) | 155.8 | 209.6 | 254.2 | 389.3 | 2,955 / 2,971 | 105.4 / 105.3 |
| `--trust-me-bro 3` (`bt=2048`) | **135.7** (`7.4 ms` p50) | **207.9** | **296.6** | **381.6** | **448.5** | **4,225 / 4,224** | **136.7 / 136.9** |

- **Chunked-prefill `--max-num-batched-tokens` decode latency tradeoff** (active B1 decode stream, `8.9 ms` baseline p50 ITL, interrupted by **2 concurrent 16,384-token prefills**):
  - `bt=512`: during-prefill decode ITL `p50=302.0 ms / p95=309.6 ms / max=434.3 ms` (`3.8 tok/s`), combined `2×16k` prefill `1,659.8 tok/s`
  - `bt=2048` (default): `p50=663.0 ms / p95=705.3 ms / max=714.3 ms` (`2.3 tok/s`), combined `2×16k` prefill `2,891.2 tok/s`
  - `bt=4096`: `p50=280.7 ms / p95=1,203.0 ms / max=1,210.1 ms` (`1.9 tok/s`), combined `2×16k` prefill `3,387.0 tok/s`
- **Multi-turn prefix caching (`--enable-prefix-caching`) & CPU KV offload (`--kv-offloading-size 8`)**:
  - Exact (`131k`): 8k multi-turn TTFT `2.734s → 0.497s → 0.465s` (**5.50×–5.88×** speedup); 16k shared-prefix branching `5.664s → 2.913s → 0.210s` (**27.02×**).
  - `--dspark K=5` (`32k`, auto-KV `2.50 GiB`): 8k multi-turn `3.306s → 0.454s` (**7.28×**); 16k branching `2.924s → 0.114s` (**25.70×**).
  - `--enable-prefix-caching --extra-vllm-args '["--kv-offloading-size","8"]'` (with `PYTORCH_CUDA_ALLOC_CONF` unset): boots cleanly at `14,526 MiB`, 8k multi-turn `2.928s → 0.484s → 0.462s` (**6.05×–6.33×**), 16k branching `5.653s → 0.217s` (**26.09×**).

#### [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q2_K_XL)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | — | 889.1 | — | 50.1 | llama.cpp default (ub 512) | Archived greedy |

#### [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af) (IQ4_NL)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 1884.3 | 812.2 | $\color{red}{39.8}$ | 49.6 | kaiLLM Default (prefill eager, decode graphs, eager head) · `3815707a` · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 1866.1 | 812.2 | 51.5 | 49.6 | kaiLLM Default (prefill eager, decode graphs, eager head) · `e7ebc58f` · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain (earlier kaiLLM · Humming unrecorded · [Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | $\color{red}{159.2}$ | 812.2 | $\color{red}{24.1}$ | 49.6 | kaiLLM Unrecorded · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 1840.8 | 811.2 | $\color{red}{39.7}$ | 49.8 | kaiLLM Default (prefill eager, decode graphs, eager head) · `3815707a` · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 1834.2 | 811.2 | 51.6 | 49.8 | kaiLLM Default (prefill eager, decode graphs, eager head) · `e7ebc58f` · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain (earlier kaiLLM · Humming unrecorded · [Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | $\color{red}{158.8}$ | 811.2 | $\color{red}{24.1}$ | 49.8 | kaiLLM Unrecorded · llama.cpp default (ub 256) | Archived greedy |
| 1 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | — | 622.6 | — | 61.5 | llama.cpp default (ub 128) | Archived greedy |
| 1 | dspark5 (deterministic kaiLLM · Inkling PR) | prose | 161.5 | — | 25.5 | — | Eager | Archived greedy |
| 1 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | — | 640.8 | — | 86.2 | llama.cpp default (ub 128) | Archived greedy |
| 1 | dspark5 (deterministic kaiLLM · Inkling PR) | code | 161.3 | — | 35.0 | — | Eager | Archived greedy |

#### [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q2_K_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 1177.3 | Unsupported GGUF | 44.3 | Unsupported GGUF | Full graphs | Archived greedy |
| 1 | plain | code | 1173.0 | Unsupported GGUF | 44.3 | Unsupported GGUF | Full graphs | Archived greedy |
| 1 | plain (deterministic kaiLLM 5b14819) | code | 1277.9 | Unsupported GGUF | 43.4 | Unsupported GGUF | Full graphs | Model-recommended |
| 1 | dspark3 | prose | 935.2 | Unsupported GGUF | 20.9 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 1 | dspark3 | code | 923.6 | Unsupported GGUF | 55.3 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 5b14819) | prose | 933.9 | Unsupported GGUF | 21.6 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 5b14819) | code | 920.9 | Unsupported GGUF | 51.8† | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 2 | plain | code | 1280.5 | Unsupported GGUF | 44.5 | Unsupported GGUF | Full graphs · `86ac55c5` | Model-recommended |
| 2 | plain | code | 1280.3 | Unsupported GGUF | 28.3 | Unsupported GGUF | Full graphs · `c6f22a6f` | Model-recommended |
| 4 | plain | code | 942.6 | Unsupported GGUF | 51.1 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |

#### [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q3_K_S)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 1640.1 | Unsupported GGUF | 46.6 | Unsupported GGUF | Full graphs | Archived greedy |
| 1 | plain | code | 1630.0 | Unsupported GGUF | 46.7 | Unsupported GGUF | Full graphs | Archived greedy |
| 1 | plain (deterministic kaiLLM 7b9466d) | code | 1747.2 | Unsupported GGUF | 46.6 | Unsupported GGUF | Full graphs | Model-recommended |
| 1 | dspark3 | prose | 1181.9 | Unsupported GGUF | 26.2 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 1 | dspark3 | code | 1162.0 | Unsupported GGUF | 52.1 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 7b9466d) | prose | 1181.4 | Unsupported GGUF | 17.9 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 7b9466d) | code | 1163.5 | Unsupported GGUF | 46.5† | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 2 | plain | code | 1751.6 | Unsupported GGUF | 46.4 | Unsupported GGUF | Full graphs · `86ac55c5` | Model-recommended |
| 2 | plain | code | 1750.5 | Unsupported GGUF | 29.2 | Unsupported GGUF | Full graphs · `c6f22a6f` | Model-recommended |
| 4 | plain | code | 1195.9 | Unsupported GGUF | 53.4 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |

#### [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q3_K_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 1345.8 | Unsupported GGUF | 44.2 | Unsupported GGUF | Full graphs | Model-recommended |
| 1 | plain | code | 1342.2 | Unsupported GGUF | 44.2 | Unsupported GGUF | Full graphs | Model-recommended |

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q2_K_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 975.2 | 802.2 | 46.4 | 41.0 | kaiLLM Full graphs · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 977.2 | 802.8 | 46.4 | 38.2 | kaiLLM Full graphs · llama.cpp default (ub 512) | Model-recommended |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 995.2 | 893.3 | 47.7 | 51.9 | kaiLLM Full graphs · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 970.8 | 803.1 | 46.4 | 41.0 | kaiLLM Full graphs · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 973.9 | 804.1 | 46.4 | 38.2 | kaiLLM Full graphs · llama.cpp default (ub 512) | Model-recommended |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 991.5 | 885.2 | 47.7 | 51.8 | kaiLLM Full graphs · llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 875.9 | — | 67.1† | llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 782.9 | — | 41.2† | llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 868.0 | — | 94.1† | llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 975.2 | 777.8 | $\color{red}{23.6}$ | 60.1 | kaiLLM Full graphs · llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 978.1 | 778.4 | $\color{red}{23.5}$ | 60.1 | kaiLLM Full graphs · llama.cpp default (ub 512) | Archived greedy |

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q3_K_S)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | $\color{red}{251.7}$ | 866.4 | $\color{red}{19.7}$ | 48.8 | kaiLLM Full graphs · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{249.9}$ | 845.1 | $\color{red}{19.7}$ | 48.9 | kaiLLM Full graphs · llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 849.2 | — | 44.5† | llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 907.0 | — | 19.5 | llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 846.3 | — | 63.0† | llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 908.0 | — | 59.2 | llama.cpp default (ub 512) | Model-recommended |

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q3_K_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | $\color{red}{264.0}$ | 870.4 | $\color{red}{19.6}$ | 48.1 | kaiLLM Full graphs · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | $\color{red}{341.0}$ | 858.3 | $\color{red}{27.6}$ | 45.8 | kaiLLM Full graphs · `a59d68f0` · llama.cpp default (ub 512) | Model-recommended |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | $\color{red}{265.7}$ | 858.3 | $\color{red}{19.7}$ | 45.8 | kaiLLM Full graphs · `c6f22a6f` · llama.cpp default (ub 512) | Model-recommended |
| 1 | plain | code | 333.1 | — | 27.4 | — | Full graphs | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 861.3 | — | 47.9 | llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{340.9}$ | 853.6 | $\color{red}{27.6}$ | 45.8 | kaiLLM Full graphs · `a59d68f0` · llama.cpp default (ub 512) | Model-recommended |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{265.2}$ | 853.6 | $\color{red}{19.7}$ | 45.8 | kaiLLM Full graphs · `c6f22a6f` · llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 859.2 | — | 12.0† | llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 834.7 | — | 33.0† | llama.cpp default (ub 512) | Model-recommended |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 778.7 | — | 61.3 | llama.cpp default (ub 512) | Model-recommended |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{633.3}$ | 908.9 | $\color{red}{18.9}$ | 63.9 | kaiLLM Full graphs · llama.cpp default (ub 512) | Model-recommended |

<a id="gpu-3090-1-model-qwen4"></a>

### Qwen4-35B-A3B

#### 2-shard GGUF with UVA host Engram and native embedded MTP (December 5)

Measured on a single 24 GB RTX 3090 (`sm_86`) serving [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ2_XXS`, 2-shard) with BF16 KV cache (`4.0 GiB` reserved: `162,710` KV tokens plain / `105,676` tokens with embedded MTP), `--max-model-len 24576`, `--max-num-seqs 8`, decode CUDA graphs, and greedy decoding (`temperature=0.0`, 256 output tokens/request for `B1` and `B4`; `8,770`-token prompt for prefill). Shard 2 (`IQ4_NL` Engram table, `10.73 GiB`) stays UVA-pinned in host RAM (`0 MiB` VRAM).

| Mode (`UD-IQ2_XXS`, 2-shard) | 8.8k Prefill (tok/s) | B1 Decode (tok/s) | B4 Decode (agg / per-req) | MTP Accept / Mean tok/step | GPQA Mean Decode¹ | Load / Ready VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Exact plain (`--spec-tokens 0`) | 2,863.2 | 131.6 | 220.7 / 84.4 | — | 129.4 | 11.23 GiB / 16,418 MiB |
| Exact + embedded MTP (`--spec-tokens 3`) | — | **161.1** (1.22×) | 224.1 / 83.7 | 43.3% / 2.300 | **177.6** | 12.07 GiB / 17,520 MiB |
| `--trust-me-bro 2` + embedded MTP (`--spec-tokens 3`) | **3,173.6** | 157.9 | **290.2** / 84.6 | 43.5% / 2.306 | 161.5 | 12.07 GiB / 17,660 MiB |

¹ Mean single-stream decode speed across greedy GPQA Diamond reasoning prompts (`10` prompts plain; `5` prompts with MTP, up to `16,384` output tokens/prompt).

<a id="gpu-3090-4"></a>

## 4 × RTX 3090

No full-length benchmark results.

<a id="gpu-5070-ti-1"></a>

## 1 × RTX 5070 Ti

<a id="gpu-5070-ti-1-model-lfm"></a>

### LFM3 1.7B

#### [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) (QAD-Q4_0)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 28068.2 | 22181.7 | 357.0 | 212.6 | kaiLLM Full graphs · llama.cpp Forced graphs | Archived greedy |
| 1 | plain | code | 27786.0 | 24483.9 | 364.8 | 211.2 | kaiLLM Full graphs · llama.cpp Forced graphs | Archived greedy |
| 1 | ngram3 | prose | — | 23301.0 | — | 237.2† | Forced graphs | Archived greedy |
| 1 | ngram3 | code | — | 22684.8 | — | 220.9 | Forced graphs | Archived greedy |
| 2 | plain | prose | 28388.0 | 20238.0 | 593.6 | 153.9 | kaiLLM Full graphs · llama.cpp Forced graphs | Archived greedy |
| 2 | plain | code | 28397.1 | 23082.6 | 593.4 | 159.7 | kaiLLM Full graphs · llama.cpp Forced graphs | Archived greedy |
| 2 | ngram3 ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | prose | — | 25542.7 | — | 205.7 | llama.cpp default (ub 512) | Model-recommended |
| 2 | ngram3 ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | code | — | 25336.0 | — | 179.6 | llama.cpp default (ub 512) | Model-recommended |
| 4 | plain ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | prose | 28799.9 | 27151.9 | 857.2 | 225.8 | kaiLLM CUDA graphs captured at startup · llama.cpp default (ub 512) | Archived greedy |
| 4 | plain ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | code | 28361.3 | 26871.0 | 858.2 | 226.6 | kaiLLM CUDA graphs captured at startup · llama.cpp default (ub 512) | Archived greedy |
| 8 | plain ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | code | — | 25093.9 | — | 162.9 | llama.cpp default (ub 512) | Model-recommended |

#### [kaitchup/LFM3-1.7B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/LFM3-1.7B-chimachima-kaiPTQ/tree/f9963f2a326732d3aa3202c316ebe9e7784999ab) (ITQ 750 MB)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 17774.2 | Unsupported GGUF | 324.9 | Unsupported GGUF | Full graphs | Archived greedy |
| 1 | plain | code | 17848.8 | Unsupported GGUF | 280.2 | Unsupported GGUF | Default (prefill piecewise graphs, decode graphs, eager head) · `d0f8e74a` | Model-recommended |

#### [kaitchup/LFM3-1.7B-suisui-GGUF](https://huggingface.co/kaitchup/LFM3-1.7B-suisui-GGUF/tree/6fcfa6348c8399bd436b7ccd8a0c5e6c9dfe765b) (Q4_0_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 27783.7 | 25162.0 | 338.9 | 203.3 | kaiLLM Full graphs · llama.cpp Forced graphs | Archived greedy |
| 1 | plain | code | 27274.5 | 25123.5 | 342.8 | 207.8 | kaiLLM Full graphs · llama.cpp Forced graphs | Archived greedy |
| 1 | ngram3 ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | prose | — | 26519.0 | — | 203.9 | llama.cpp default (ub 512) | Model-recommended |
| 1 | ngram3 ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | code | — | 26014.2 | — | 220.1 | llama.cpp default (ub 512) | Model-recommended |
| 2 | plain | prose | 28265.0 | — | 539.5 | — | Full graphs | Archived greedy |
| 2 | plain ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | prose | — | 27760.8 | — | 199.8 | llama.cpp default (ub 512) | Archived greedy |
| 2 | plain | code | 28330.4 | — | 539.8 | — | Full graphs | Archived greedy |
| 2 | plain ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | code | — | 27379.4 | — | 194.7 | llama.cpp default (ub 512) | Archived greedy |
| 2 | ngram3 ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | prose | — | 25755.4 | — | 154.3 | llama.cpp default (ub 512) | Model-recommended |
| 2 | ngram3 ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | code | — | 25464.1 | — | 163.6 | llama.cpp default (ub 512) | Model-recommended |
| 4 | plain ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | prose | 28364.5 | 27214.1 | 802.2 | 222.9 | kaiLLM CUDA graphs captured at startup · llama.cpp default (ub 512) | Archived greedy |
| 4 | plain ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | code | 28231.2 | 26764.5 | 802.7 | 223.6 | kaiLLM CUDA graphs captured at startup · llama.cpp default (ub 512) | Archived greedy |
| 8 | plain ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | prose | 29173.2 | 27029.1 | 936.9 | 233.6 | kaiLLM CUDA graphs captured at startup · llama.cpp default (ub 512) | Archived greedy |
| 8 | plain ([llama.cpp f4f6f2e](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044)) | code | 28898.5 | 26974.7 | 934.2 | 235.7 | kaiLLM CUDA graphs captured at startup · llama.cpp default (ub 512) | Archived greedy |

<a id="gpu-5070-ti-1-model-inkling"></a>

### Inkling 2 Mini

#### [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q2_K_XL)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 1254.0 | 1252.1 | 65.5 | 65.5 | kaiLLM Default (prefill eager, decode graphs, eager head) · `ba2b758b` · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | $\color{red}{274.5}$ | 1252.1 | $\color{red}{26.6}$ | 65.5 | kaiLLM CUDA graphs captured at startup · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | $\color{red}{283.3}$ | 1224.5 | $\color{red}{24.9}$ | 63.3 | kaiLLM Default (prefill eager, decode graphs, eager head) · `a8d3a360` · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 1280.9 | 1224.5 | 66.5 | 63.3 | kaiLLM Default (prefill eager, decode graphs, eager head) · `ba2b758b` · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 1246.5 | 1244.1 | 65.5 | 65.5 | kaiLLM Default (prefill eager, decode graphs, eager head) · `ba2b758b` · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | $\color{red}{274.6}$ | 1244.1 | $\color{red}{26.6}$ | 65.5 | kaiLLM CUDA graphs captured at startup · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | $\color{red}{284.1}$ | 1216.5 | $\color{red}{24.9}$ | 63.3 | kaiLLM Default (prefill eager, decode graphs, eager head) · `a8d3a360` · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 1280.4 | 1216.5 | 66.5 | 63.3 | kaiLLM Default (prefill eager, decode graphs, eager head) · `ba2b758b` · llama.cpp default (ub 256) | Archived greedy |
| 1 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | — | 990.8 | — | 81.8† | llama.cpp default (ub 128) · 4/8 greedy control texts matched | Archived greedy |
| 1 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | — | 1000.5 | — | 123.9† | llama.cpp default (ub 128) · 4/8 greedy control texts matched | Archived greedy |
| 2 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | — | 1009.7 | — | 94.7 | llama.cpp default (ub 128) | Archived greedy |
| 2 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | — | 995.1 | — | 94.8 | llama.cpp default (ub 128) | Archived greedy |

<details>
<summary>Configuration limits (8)</summary>

| Engine | Mode | Batch | Observation |
|---|---|---:|---|
| llama.cpp default | dspark5 | 4 | The 9,248 MiB GPU KV allocation and at least 8,469 MiB of resident model weights exceed the 16,303 MiB device capacity. |
| llama.cpp default | dspark5 | 8 | The 18,496 MiB GPU KV allocation exceeds the 16,303 MiB device capacity. |
| llama.cpp default | dspark5 | 16 | The 36,992 MiB GPU KV allocation exceeds the 16,303 MiB device capacity. |
| llama.cpp default | dspark5 | 32 | The 73,984 MiB GPU KV allocation exceeds the 16,303 MiB device capacity. |
| llama.cpp default | plain | 4 | The 9,216 MiB GPU KV allocation and at least 8,469 MiB of resident model weights exceed the 16,303 MiB device capacity. |
| llama.cpp default | plain | 8 | The 18,432 MiB GPU KV allocation exceeds the 16,303 MiB device capacity. |
| llama.cpp default | plain | 16 | The 36,864 MiB GPU KV allocation exceeds the 16,303 MiB device capacity. |
| llama.cpp default | plain | 32 | The 73,728 MiB GPU KV allocation exceeds the 16,303 MiB device capacity. |

</details>

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q2_K_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 1218.8 | — | 59.2 | llama.cpp default (ub 256) | Model-recommended |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 1390.2 | 1211.7 | 62.1 | 59.4 | kaiLLM Full graphs · llama.cpp default (ub 256) | Model-recommended |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{316.2}$ | 1209.5 | $\color{red}{25.5}$ | 59.2 | kaiLLM Full graphs · `c6f22a6f` · llama.cpp default (ub 256) | Model-recommended |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{316.4}$ | 1209.5 | 61.8 | 59.2 | kaiLLM Full graphs · `e1448455` · llama.cpp default (ub 256) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 1178.3 | — | 29.1† | llama.cpp default (ub 256) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 1176.1 | — | 64.8† | llama.cpp default (ub 256) | Model-recommended |

<a id="gpu-5080-1"></a>

## 1 × RTX 5080

<a id="gpu-5080-1-model-lfm"></a>

### LFM3 1.7B

#### [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) (QAD-Q4_0)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 35520.7 | 32601.1 | 366.0 | 352.9 | Unrecorded | Archived greedy |
| 1 | plain | code | 35509.3 | 32566.5 | 366.0 | 354.2 | Unrecorded | Archived greedy |
| 1 | ngram3 | prose | 35356.5 | 32688.4 | 1355.9 | 534.4† | Unrecorded | Archived greedy |
| 1 | ngram3 | code | 35439.6 | 32520.1 | 1187.5† | 459.4† | Unrecorded | Archived greedy |
| 2 | plain | prose | 36105.4 | 32007.9 | 590.0 | 245.3 | Unrecorded | Archived greedy |
| 2 | plain | code | 35919.8 | 31828.1 | 590.6 | 245.6 | Unrecorded | Archived greedy |
| 2 | ngram3 | prose | 36092.2 | 31904.7 | 2047.2 | 510.3† | Unrecorded | Archived greedy |
| 2 | ngram3 | code | 36047.5 | 31927.0 | 1748.6† | 413.5† | Unrecorded | Archived greedy |
| 4 | plain | prose | 36438.0 | 31777.2 | 883.3 | 274.9 | Unrecorded | Archived greedy |
| 4 | plain | code | 36258.5 | 31719.4 | 881.4 | 276.3 | Unrecorded | Archived greedy |
| 4 | ngram3 | prose | 36571.0 | — | 2392.4 | — | Unrecorded | Archived greedy |
| 4 | ngram3 | code | 36478.8 | — | 2584.8† | — | Unrecorded | Archived greedy |
| 8 | plain | prose | 36520.3 | 31559.3 | 1122.2 | 289.6 | Unrecorded | Archived greedy |
| 8 | plain | code | 36156.5 | 31480.2 | 1121.8 | 288.4 | Unrecorded | Archived greedy |
| 8 | ngram1 (llama.cpp map-k) | prose | 36429.9 | 31496.3 | 2026.5† | 310.3† | Unrecorded | Archived greedy |
| 8 | ngram1 | code | 36216.8 | — | 1991.6† | — | Unrecorded | Archived greedy |

<details>
<summary>Configuration limits (1)</summary>

| Engine | Mode | Batch | Observation |
|---|---|---:|---|
| llama.cpp | plain | 32 | Memory allocation failed at the requested context |

</details>

#### [kaitchup/LFM3-1.7B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/LFM3-1.7B-chimachima-kaiPTQ/tree/f9963f2a326732d3aa3202c316ebe9e7784999ab) (ITQ 750 MB)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 21915.6 | Unsupported GGUF | 326.8 | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | plain | code | 21869.9 | Unsupported GGUF | 326.8 | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | ngram3 | prose | 21858.9 | Unsupported GGUF | 1173.6 | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | ngram3 | code | 21855.1 | Unsupported GGUF | 1072.8† | Unsupported GGUF | Unrecorded | Archived greedy |
| 2 | plain | prose | 22252.7 | Unsupported GGUF | 529.2 | Unsupported GGUF | Unrecorded | Archived greedy |
| 2 | plain | code | 22289.1 | Unsupported GGUF | 529.2 | Unsupported GGUF | Unrecorded | Archived greedy |
| 2 | ngram3 | prose | 22239.5 | Unsupported GGUF | 1867.7† | Unsupported GGUF | Unrecorded | Archived greedy |
| 2 | ngram3 | code | 22376.0 | Unsupported GGUF | 1852.4† | Unsupported GGUF | Unrecorded | Archived greedy |
| 4 | plain | prose | 22538.8 | Unsupported GGUF | 800.3 | Unsupported GGUF | Default (prefill piecewise graphs, decode full graphs + piecewise graphs, eager head) · `d0f8e74a` | Archived greedy |
| 4 | plain | code | 22502.2 | Unsupported GGUF | 798.8 | Unsupported GGUF | Default (prefill piecewise graphs, decode full graphs + piecewise graphs, eager head) · `d0f8e74a` | Archived greedy |

#### [kaitchup/LFM3-1.7B-suisui-GGUF](https://huggingface.co/kaitchup/LFM3-1.7B-suisui-GGUF/tree/6fcfa6348c8399bd436b7ccd8a0c5e6c9dfe765b) (Q4_0_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 35111.7 | 32097.0 | 339.5 | 327.3 | Unrecorded | Archived greedy |
| 1 | plain | code | 35123.0 | 32245.6 | 339.3 | 327.7 | Unrecorded | Archived greedy |
| 1 | ngram3 | prose | 35250.0 | 32050.0 | 1220.4 | 593.5 | Unrecorded | Archived greedy |
| 1 | ngram3 | code | 35213.8 | 32214.8 | 1158.6† | 463.7† | Unrecorded | Archived greedy |
| 2 | plain | prose | 35857.3 | 31700.2 | 539.4 | 239.7 | Unrecorded | Archived greedy |
| 2 | plain | code | 35861.4 | 31674.2 | 539.5 | 240.7 | Unrecorded | Archived greedy |
| 2 | ngram3 | prose | 36233.8 | 31627.3 | 1919.6† | 551.6† | Unrecorded | Archived greedy |
| 2 | ngram3 | code | 35768.8 | 31554.7 | 1759.7† | 424.9† | Unrecorded | Archived greedy |
| 4 | plain | prose | 36115.8 | 31433.4 | 825.9 | 271.4 | Unrecorded | Archived greedy |
| 4 | plain | code | 35994.4 | 31386.3 | 824.5 | 272.5 | Unrecorded | Archived greedy |
| 4 | ngram3 | prose | 36154.5 | 31338.6 | 2723.1† | 518.8† | Unrecorded | Archived greedy |
| 4 | ngram3 | code | 36064.4 | 31233.2 | 2525.8† | 365.2† | Unrecorded | Archived greedy |

<details>
<summary>Configuration limits (1)</summary>

| Engine | Mode | Batch | Observation |
|---|---|---:|---|
| llama.cpp | plain | 16 | Memory allocation failed at the requested context |

</details>

<a id="gpu-5080-1-model-daisy"></a>

### DaisyRose 27B

#### [bartowski/RadixArk_DaisyRose-27B-GGUF](https://huggingface.co/bartowski/RadixArk_DaisyRose-27B-GGUF/tree/4514fec3c6573951bce8acc7f850d9eb496301c7) (IQ2_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | — | 1959.7 | — | 43.3 | Unrecorded | Archived greedy |
| 1 | plain | code | — | 1956.7 | — | 43.3 | Unrecorded | Archived greedy |

<details>
<summary>Configuration limits (3)</summary>

| Engine | Mode | Batch | Observation |
|---|---|---:|---|
| llama.cpp | mtp5 | 1 | Memory allocation failed at the requested context |
| llama.cpp | mtp5 | 2 | Memory allocation failed at the requested context |
| llama.cpp | plain | 2 | Memory allocation failed at the requested context |

</details>

#### [kaitchup/DaisyRose-27B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/DaisyRose-27B-chimachima-kaiPTQ/tree/6c1a63358c57f5baf2730574ba418195eb7edfa8) (Q2_K_XS)

<details>
<summary>Configuration limits (2)</summary>

| Engine | Mode | Batch | Observation |
|---|---|---:|---|
| kaiLLM | dspine15 | 1 | Memory allocation failed at the requested context |
| kaiLLM | dspine7 | 1 | Memory allocation failed at the requested context |

</details>

#### [kaitchup/DaisyRose-27B-dondon-GGUF](https://huggingface.co/kaitchup/DaisyRose-27B-dondon-GGUF/tree/3592e073925dbdbc65a340fca851fc01b8d2c409) (IQ2_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | — | 1942.0 | — | 42.8 | Unrecorded | Archived greedy |
| 1 | plain | code | — | 1937.9 | — | 42.8 | Unrecorded | Archived greedy |

<details>
<summary>Configuration limits (3)</summary>

| Engine | Mode | Batch | Observation |
|---|---|---:|---|
| llama.cpp | mtp5 | 1 | Memory allocation failed at the requested context |
| llama.cpp | mtp5 | 2 | Memory allocation failed at the requested context |
| llama.cpp | plain | 2 | Memory allocation failed at the requested context |

</details>

<a id="gpu-5080-1-model-qwen"></a>

### Qwen3.8 27B

#### [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9) (UD-Q2_K_XL)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | — | 2177.4 | — | 43.5 | Unrecorded | Archived greedy |
| 1 | plain | code | — | 2168.4 | — | 43.5 | Unrecorded | Archived greedy |

<details>
<summary>Configuration limits (2)</summary>

| Engine | Mode | Batch | Observation |
|---|---|---:|---|
| llama.cpp | mtp5 | 2 | Memory allocation failed at the requested context |
| llama.cpp | plain | 2 | Memory allocation failed at the requested context |

</details>

#### [kaitchup/Qwen3.8-27B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen3.8-27B-chimachima-kaiPTQ/tree/aa5396581a0d09201312c0262dcfa2d0e1871eba) (Q2_K_XXS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 1682.2 | Unsupported GGUF | 68.5 | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | plain | code | 1679.7 | Unsupported GGUF | 68.5 | Unsupported GGUF | Unrecorded | Archived greedy |

<details>
<summary>Configuration limits (2)</summary>

| Engine | Mode | Batch | Observation |
|---|---|---:|---|
| kaiLLM | dspine15 | 1 | Memory allocation failed at the requested context |
| kaiLLM | dspine7 | 1 | Memory allocation failed at the requested context |

</details>

<a id="gpu-5080-1-model-inkling"></a>

### Inkling 2 Mini

<a id="gpu-5080-1-inkling-dec2"></a>

#### Blackwell kernels on main (December 2)

Prose at temperature 1.0 with BF16 KV and `--max-model-len 73728`. Decode rates are aggregate across the batch. The [December 2 runtime](https://github.com/the-kaitchup/kaiLLM/commit/00b83b715e6f2ea80cb079d86ad27b5410e77e4d) provides both the exact default and the approximate `--trust-me-bro` mode. The flag retains BF16 KV.

**8,192-token prompts**

Prefill rates use 8,192 input tokens. Short decode uses 256 output tokens per stream. The highest reported batch includes its decode rate when that batch has no dedicated column.

| Checkpoint | Mode | Prefill | Decode B1 | Decode B2 | Decode B4 | Decode B8 | Highest reported batch | Peak VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) (Q2_K_XXS) | Exact default | 5,756 | 139.6 | 206.1 | 305.9 | 398.9 | B12: 455.2 | 15,600 / 13,400¹ |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro` | 6,263 | 154.5 | 228.3 | 335.6 | 434.5 | B12: 501.4 | 15,548 / 13,152¹ |
| [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q2_K_XS) | Exact default | 5,802 | 147.9 | — | 313.8 | 407.6 | B10: 432.3 | 15,838 / 14,502¹ |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro` | 6,418 | 160.4 | — | 340.7 | 441.2 | B10: 471.4 | 15,842 / 14,450¹ |
| [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q3_K_S) | Exact default | 5,636 | 139.8 | — | 288.7 | — | B4 | 15,630 |
| kaiPTQ `Q3_K_S` | `--trust-me-bro` | 6,156 | 153.1 | — | 311.0 | — | B4 | 15,498 |
| [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) (Q2_K_XXS) | Exact default | 4,480 | 158.5 | — | 291.3 | 351.0 | B12: 375.8 | 15,502 |
| Dondon `Q2_K_XXS` | `--trust-me-bro` | 6,703 | 167.4 | — | 309.6 | 372.6 | B12: 400.7 | 15,584 |
| [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q2_K_XS) | Exact default | 4,465 | 148.3 | — | 282.9 | 344.2 | B8 | 14,804 |
| Dondon `Q2_K_XS` | `--trust-me-bro` | 6,699 | 164.9 | — | 307.6 | 370.2 | B8 | 14,702 |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-IQ1_M) | Exact default | 4,467 | 148.4 | — | 282.5 | 344.9 | B8 | 14,800 |
| Unsloth `UD-IQ1_M` | `--trust-me-bro` | 6,775 | 164.8 | — | 308.0 | 372.6 | B8 | 14,570 |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q2_K_XL) | Exact default | 4,448 | 150.2 | — | 279.1 | 336.1 | B8 | 15,664 |
| Unsloth `UD-Q2_K_XL` | `--trust-me-bro` | 6,759 | 163.0 | — | 299.4 | 358.1 | B8 | 15,680 |
| kaiPTQ `Q2_K_XXS` | `--dspark --spec-tokens 3` | 5,673 | 110.2 | 161.6 | 215.6 | — | — | 14,480¹ |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro --dspark --spec-tokens 3` | 6,189 | 114.6 | 181.0 | 239.8 | — | — | 13,948¹ |
| Dondon `Q2_K_XXS` | `--dspark --spec-tokens 3` | 4,452 | 104.9 | 142.7 | 178.0 | — | — | 14,436¹ |
| Dondon `Q2_K_XXS` | `--trust-me-bro --dspark --spec-tokens 3` | 6,504 | 118.1 | 147.1 | 175.9 | — | — | 14,016¹ |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro --dspark --spec-tokens 3` + lossy (`beta=1.8`) | 6,180 | 129.1 | 201.3 | 280.2 | — | — | 13,948¹ |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 4` + lossy (`beta=5.0`) | 7,227 | 200.9 | 260.5 | — | — | — | 15,190¹ |
| Unsloth `UD-Q2_K_XL` | `--trust-me-bro --dspark` + lossy (`beta=5.0`) | 6,439 | 208.3 | 257.2 | — | — | — | 15,212¹ |

¹ Peak VRAM from the DSpark and full-output sweep. Unmarked values are from the exact-default and `--trust-me-bro` batch sweep. Each sweep reports one peak per configuration across its workloads.

**57,344-token prompts, 256 output tokens per stream**

| Checkpoint | Mode | Decode B1 |
| --- | --- | ---: |
| kaiPTQ `Q2_K_XXS` | Exact default | 110.6 |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro` | 152.9 |
| kaiPTQ `Q2_K_XS` | Exact default | 115.5 |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro` | 158.7 |
| kaiPTQ `Q3_K_S` | Exact default | 110.3 |
| kaiPTQ `Q3_K_S` | `--trust-me-bro` | 152.3 |
| Dondon `Q2_K_XXS` | Exact default | 122.4 |
| Dondon `Q2_K_XXS` | `--trust-me-bro` | 166.6 |
| Dondon `Q2_K_XS` | Exact default | 116.2 |
| Dondon `Q2_K_XS` | `--trust-me-bro` | 164.4 |
| Unsloth `UD-IQ1_M` | Exact default | 116.2 |
| Unsloth `UD-IQ1_M` | `--trust-me-bro` | 164.3 |
| Unsloth `UD-Q2_K_XL` | Exact default | 117.4 |
| Unsloth `UD-Q2_K_XL` | `--trust-me-bro` | 162.3 |
| kaiPTQ `Q2_K_XXS` | `--dspark --spec-tokens 3` | 107.1 |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro --dspark --spec-tokens 3` | 119.3 |
| Dondon `Q2_K_XXS` | `--dspark --spec-tokens 3` | 105.0 |
| Dondon `Q2_K_XXS` | `--trust-me-bro --dspark --spec-tokens 3` | 105.1 |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro --dspark --spec-tokens 3` + lossy (`beta=1.8`) | 119.9 |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 4` + lossy (`beta=5.0`) | 188.4 |
| Unsloth `UD-Q2_K_XL` | `--trust-me-bro --dspark` + lossy (`beta=5.0`) | 177.9 |

**4,096-token prompts, 65,536 output tokens per stream**

These runs used `ignore_eos`.

| Checkpoint | Mode | Decode B1 |
| --- | --- | ---: |
| kaiPTQ `Q2_K_XXS` | Exact default | 119.6 |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro` | 157.2 |
| kaiPTQ `Q2_K_XS` | Exact default | 125.6 |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro` | 171.7 |
| kaiPTQ `Q2_K_XXS` | `--dspark --spec-tokens 3` | 116.4 |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro --dspark --spec-tokens 3` | 143.3 |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 3` | 169.5 |

The DSpark and full-output sweep reported a peak of 15,152 MiB for the last configuration.

Lossy DSpark rows enable `KAILLM_T2_LOSSY_SPEC=1`, which changes the target distribution.

**Earlier checkpoint and engine comparisons**

#### [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q2_K_XL)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 1567.4 | 1418.8 | $\color{red}{63.8}$ | 70.9 | kaiLLM Default (prefill eager, decode graphs, eager head) · `4c744485` · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | $\color{red}{316.7}$ | 1418.8 | $\color{red}{27.2}$ | 70.9 | kaiLLM Default (prefill eager, decode graphs, eager head) · `a8d3a360` · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 1567.3 | 1418.8 | 72.5 | 70.9 | kaiLLM Default (prefill eager, decode graphs, eager head) · `a989472f` · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 1556.5 | 1413.9 | $\color{red}{63.8}$ | 70.8 | kaiLLM Default (prefill eager, decode graphs, eager head) · `4c744485` · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | $\color{red}{316.9}$ | 1413.9 | $\color{red}{27.2}$ | 70.8 | kaiLLM Default (prefill eager, decode graphs, eager head) · `a8d3a360` · llama.cpp default (ub 256) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 1556.1 | 1413.9 | 72.5 | 70.8 | kaiLLM Default (prefill eager, decode graphs, eager head) · `a989472f` · llama.cpp default (ub 256) | Archived greedy |
| 1 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | — | 1139.3 | — | 94.4† | llama.cpp default (ub 128) | Archived greedy |
| 1 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | — | 1132.3 | — | 144.4† | llama.cpp default (ub 128) | Archived greedy |
| 2 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 1572.8 | 1150.5 | 115.2 | 107.0 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `67251f9b` · B2 verified on workload (1.65 nominal slots) · llama.cpp default (ub 128) | Archived greedy |
| 2 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 1561.8 | 1143.7 | 114.9 | 106.7 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `67251f9b` · B2 verified on workload (1.65 nominal slots) · llama.cpp default (ub 128) | Archived greedy |

<details>
<summary>Configuration limits (1)</summary>

| Engine | Mode | Batch | Observation |
|---|---|---:|---|
| llama.cpp default | dspark5 | 2 | On the tested 16,303 MiB board, allocation failed for target compute at ub512/256, draft weights at ub128, draft KV at ub64. |

</details>

#### [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q2_K_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain (earlier kaiLLM · deterministic Humming) | code | 1823.5 | Unsupported GGUF | 61.2 | Unsupported GGUF | Full graphs | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 46d0dc4) | prose | 1376.5 | Unsupported GGUF | 28.9 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 46d0dc4) | code | 1363.3 | Unsupported GGUF | 74.8 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 2 | plain | code | 1384.0 | Unsupported GGUF | 38.4 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |

#### [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q3_K_S)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain (earlier kaiLLM · deterministic Humming) | code | 2169.8 | Unsupported GGUF | 64.8 | Unsupported GGUF | Full graphs · 1,024-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 16b936a) | prose | 1167.1 | Unsupported GGUF | 31.3 | Unsupported GGUF | Full graphs · `16b936a9` · 256-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 3116655) | prose | 568.6 | Unsupported GGUF | 37.8 | Unsupported GGUF | Full graphs · `31166554` · 64-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 16b936a) | code | 1144.6 | Unsupported GGUF | 86.5 | Unsupported GGUF | Full graphs · `16b936a9` · 256-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 3116655) | code | 591.7 | Unsupported GGUF | 63.3 | Unsupported GGUF | Full graphs · `31166554` · 64-token prefill chunks | Model-recommended |
| 2 | plain | code | 617.7 | Unsupported GGUF | 38.8 | Unsupported GGUF | Full graphs · 64-token prefill chunks | Model-recommended |

#### [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q3_K_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | code | 570.6 | Unsupported GGUF | 62.8 | Unsupported GGUF | Full graphs · 64-token prefill chunks | Model-recommended |

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q2_K_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 1681.1 | 1410.9 | 67.4 | 62.1 | kaiLLM Full graphs · llama.cpp default (ub 256) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 1374.5 | — | 43.0 | llama.cpp default (ub 256) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 1372.8 | — | 90.9† | llama.cpp default (ub 256) | Model-recommended |

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q3_K_S)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{925.1}$ | 1405.3 | $\color{red}{48.9}$ | 60.6 | kaiLLM Full graphs · `8a0cf56f` · llama.cpp default (ub 256) | Model-recommended |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{1250.2}$ | 1405.3 | 70.2 | 60.6 | kaiLLM Full graphs · `bdaaef83` · llama.cpp default (ub 256) | Model-recommended |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 1307.3 | 1405.3 | 70.3 | 60.6 | kaiLLM Full graphs · `eee78c36` · llama.cpp default (ub 256) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 1081.4 | — | 53.7 | llama.cpp default (ub 128) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 1074.0 | — | 77.6† | llama.cpp default (ub 128) | Model-recommended |

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q3_K_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{387.2}$ | 1107.6 | $\color{red}{28.8}$ | 58.7 | kaiLLM Full graphs · llama.cpp default (ub 128) | Model-recommended |

<a id="gpu-5080-4"></a>

## 4 × RTX 5080

<a id="gpu-5080-4-model-hy4"></a>

### Hy4 Flash

#### [kaitchup/Hy4-flash-dondon-GGUF](https://huggingface.co/kaitchup/Hy4-flash-dondon-GGUF/tree/ee58ad539c09c0b2b290a06f17c99e638a0db139) (Q2_K_M)

<details>
<summary>Configuration limits (1)</summary>

| Engine | Mode | Batch | Observation |
|---|---|---:|---|
| llama.cpp default | plain | 1 | One GPU failed to initialize CUDA before and after a container reboot. |

</details>

<a id="gpu-5090-1"></a>

## 1 × RTX 5090

<a id="gpu-5090-1-model-nanbeige"></a>

### Nanbeige4.3-3B

#### Standard `8k64k-v1` (8,192 input / 65,536 output, exact BF16 KV) vs. `llama.cpp` (December 10)

Measured on a single NVIDIA GeForce RTX 5090 (`sm_120`, 32 GiB VRAM) using the `8k64k-v1` protocol (**8,192 input tokens, 65,536 output tokens**, `73,728`-token context, exact BF16 KV cache, CUDA graphs enabled, model-recommended sampling `T=0.6, top_p=0.95, top_k=20`, CPython `code` prompt bank). `kaillm serve` beats `llama-server` (`-ngl 99 -fa 1`) on **9/9 matched decode cells** (`+2.5%` to `+7.9%`). Exact BF16 KV uses `12.375 GiB` per `73,728`-token request, fitting `B=2` (`24.75 GiB` KV) for all quantized checkpoints and `B=1` for BF16.

| Checkpoint (Size) | Batch | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode |
|---|---:|---:|---:|---:|---:|
| `Nanbeige4.3-3B-Chimachima-1.5GB.gguf` (1.49 GB) | 1 | 6,566.7 | — | **114.0** | — |
| `Nanbeige4.3-3B-Chimachima-1.5GB.gguf` (1.49 GB) | 2 | 6,528.2 | — | **147.4** | — |
| `Nanbeige4.3-3B-Chimachima-2.0GB.gguf` (1.99 GB) | 1 | 6,475.4 | — | **108.3** | — |
| `Nanbeige4.3-3B-Chimachima-2.0GB.gguf` (1.99 GB) | 2 | 6,439.6 | — | **142.4** | — |
| `Nanbeige4.3-3B-Chimachima-2.5GB.gguf` (2.49 GB) | 1 | 6,596.8 | — | **103.7** | — |
| `Nanbeige4.3-3B-Chimachima-2.5GB.gguf` (2.49 GB) | 2 | 6,552.7 | — | **139.7** | — |
| `Nanbeige4.3-3B-Dondon-1.5GB.gguf` (1.50 GB) | 1 | <span style="color:#b00">7,583.0</span> | 9,429.3 | **128.1** | 123.1 |
| `Nanbeige4.3-3B-Dondon-1.5GB.gguf` (1.50 GB) | 2 | <span style="color:#b00">7,523.5</span> | 9,445.4 | **158.9** | 150.7 |
| `Nanbeige4.3-3B-Dondon-2.0GB.gguf` (2.00 GB) | 1 | <span style="color:#b00">7,915.3</span> | 10,018.9 | **122.7** | 119.7 |
| `Nanbeige4.3-3B-Dondon-2.0GB.gguf` (2.00 GB) | 2 | **7,863.4** | 6,597.4 | **154.5** | 148.4 |
| `Nanbeige4.3-3B-Dondon-2.5GB.gguf` (2.50 GB) | 1 | <span style="color:#b00">7,869.4</span> | 10,053.6 | **118.0** | 113.5 |
| `Nanbeige4.3-3B-Dondon-2.5GB.gguf` (2.50 GB) | 2 | **7,817.1** | 6,635.6 | **152.1** | 140.9 |
| [`Nanbeige4.3-3B-Q4_K_M.gguf`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/tree/fe50591c889c2beeb957f0bc39a9bec23783846f) (2.79 GB) | 1 | <span style="color:#b00">7,685.2</span> | 9,742.3 | **115.6** | 112.1 |
| [`Nanbeige4.3-3B-Q4_K_M.gguf`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/tree/fe50591c889c2beeb957f0bc39a9bec23783846f) (2.79 GB) | 2 | <span style="color:#b00">7,626.3</span> | 9,755.5 | **141.5** | 135.8 |
| [`Nanbeige4.3-3B-BF16.gguf`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/tree/fe50591c889c2beeb957f0bc39a9bec23783846f) (8.34 GB) | 1 | 7,443.0 | 7,498.6 | **74.5** | 71.2 |

#### Short-output (`128` tok/req) batched HTTP serving vs. `llama.cpp` (December 9)

Measured on a single NVIDIA GeForce RTX 5090 (`sm_120`, 32 GiB VRAM) with exact BF16 KV cache (`kv_cache_dtype="auto"`), CUDA graphs enabled, and `nanbeige_bf16_cuda.cu` split-K4 BF16 GEMV / fused QKV / fused `gate_up` + SiLU-and-mul kernels. Both `kaillm serve` and `llama-server` (`llama.cpp` build `279ba5e`, `-ngl 99 -fa 1`) were benchmarked over HTTP on the same GPU with 128 output tokens per request (`B=1, 8, 32, 64` concurrent requests, aggregate tok/s). Prefill compares `kaillm serve` HTTP median (3 runs, `PP512` / `PP2048` / `PP8192`) against raw C++ `llama-bench -ngl 99 -fa 1`.

**Decode throughput (aggregate tok/s, `kaillm serve` vs. `llama-server`, 128 output tok/req, exact BF16 KV)**

| Checkpoint (Size) | B=1 kaiLLM / llama-server | B=8 kaiLLM / llama-server | B=32 kaiLLM / llama-server | B=64 kaiLLM / llama-server |
|---|---:|---:|---:|---:|
| [`Nanbeige4.3-3B-BF16.gguf`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/tree/fe50591c889c2beeb957f0bc39a9bec23783846f) (7.77 GiB) | **111.5** / 103.4 (**1.08×**)¹ | **744.3** / 571.1 (**1.30×**) | **2,796.5** / 1,243.2 (**2.25×**) | **5,077.3** / 1,422.1 (**3.57×**) |
| [`Nanbeige4.3-3B-Q4_K_M.gguf`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/tree/fe50591c889c2beeb957f0bc39a9bec23783846f) (2.60 GiB) | **236.3** / 190.5 (**1.24×**) | **1,123.8** / 959.1 (**1.17×**) | **3,958.2** / 1,597.5 (**2.48×**) | **5,848.0** / 1,666.3 (**3.51×**) |

¹ Raw C++ `llama-bench -ngl 99 -fa 1` (`tg128`, no HTTP overhead): `109.94 tok/s` (BF16) and `246.79 tok/s` (`Q4_K_M`).

**Prefill throughput (tok/s, `kaillm serve` HTTP median vs. raw C++ `llama-bench -ngl 99 -fa 1`)**

| Checkpoint | PP512 kaiLLM / llama-bench | PP2048 kaiLLM / llama-bench | PP8192 kaiLLM / llama-bench |
|---|---:|---:|---:|
| `Nanbeige4.3-3B-BF16.gguf` | **9,913** (max 10,476) / 9,817 (**+1.0%**) | **10,911** / 9,497 (**+14.9%**) | 7,670 (max 7,717) / 7,881 (-2.7%) |
| `Nanbeige4.3-3B-Q4_K_M.gguf` | <span style="color:#b00">6,240</span> / 14,070 (-55.7%)² | 11,854 (max 12,126) / 13,097 (-9.5%) | <span style="color:#b00">7,769</span> / 10,206 (-23.9%)² |

² `kaillm serve` HTTP numbers include tokenization and server scheduling overhead under default `TRITON_ATTN`. Multi-GPU `--tensor-parallel-size 2` on 2× RTX 5090 unlocks full `262,144`-token context (`280,016` exact BF16 KV tokens with `--extra-vllm-args '["--attention-config","{\"backend\":\"FLASHINFER\"}"]'`, reaching `128.6 tok/s` aggregate B=3 warm decode at 67k context).

**Exactness & chat parity:** 201/201 tensors load bitwise-identical to HF BF16 (`last_pos_kl = 2e-8` vs. pure-PyTorch HF BF16); bit-exact `/tokenize` parity across `enable_thinking=True/False` and multi-turn `preserve_thinking=True/False`, plus verified live `qwen3` reasoning extraction and `qwen3_xml` tool-call parsing.

<a id="gpu-5090-1-model-lfm"></a>

### LFM3 1.7B

#### [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) (QAD-Q4_0)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 53571.1 | 34327.9 | 559.4 | 412.5 | Unrecorded | Archived greedy |
| 1 | plain | code | 53218.8 | 33115.7 | 559.8 | 419.0 | Unrecorded | Archived greedy |
| 1 | ngram3 | prose | 52814.2 | 34260.5 | 2016.7 | 480.3† | Unrecorded | Archived greedy |
| 1 | ngram3 | code | 51734.5 | 33584.8 | 1912.6 | 451.9† | Unrecorded | Archived greedy |
| 2 | plain | prose | 58611.0 | 32404.8 | 922.9 | 344.4 | Unrecorded | Archived greedy |
| 2 | plain | code | 56988.6 | 32880.5 | 924.2 | 343.7 | Unrecorded | Archived greedy |
| 2 | ngram3 | prose | 56198.7 | 32353.2 | 3155.0 | 407.8† | Unrecorded | Archived greedy |
| 2 | ngram3 | code | 58024.8 | 32158.6 | 2917.5† | 331.5† | Unrecorded | Archived greedy |
| 4 | plain | prose | 58631.7 | 32206.9 | 1417.8 | 381.7 | Unrecorded | Archived greedy |
| 4 | plain | code | 59293.6 | 32048.1 | 1415.9 | 385.5 | Unrecorded | Archived greedy |
| 4 | ngram3 | prose | 59427.2 | 31964.1 | 3418.9† | 395.9† | Unrecorded | Archived greedy |
| 4 | ngram3 | code | 58170.5 | 32184.9 | 3603.2† | 310.6† | Unrecorded | Archived greedy |

#### [kaitchup/LFM3-1.7B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/LFM3-1.7B-chimachima-kaiPTQ/tree/f9963f2a326732d3aa3202c316ebe9e7784999ab) (ITQ 750 MB)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 37731.9 | Unsupported GGUF | 450.9 | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | plain | code | 37592.6 | Unsupported GGUF | 451.1 | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | ngram3 | prose | 38786.6 | Unsupported GGUF | 1603.8 | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | ngram3 | code | 37272.3 | Unsupported GGUF | 1599.9† | Unsupported GGUF | Unrecorded | Archived greedy |
| 2 | plain | prose | 39879.6 | Unsupported GGUF | 753.9 | Unsupported GGUF | Unrecorded | Archived greedy |
| 2 | plain | code | 39793.9 | Unsupported GGUF | 753.8 | Unsupported GGUF | Unrecorded | Archived greedy |
| 2 | ngram3 | prose | 40613.0 | Unsupported GGUF | 1574.0† | Unsupported GGUF | Unrecorded | Archived greedy |
| 2 | ngram3 | code | 38943.9 | Unsupported GGUF | 2670.0† | Unsupported GGUF | Unrecorded | Archived greedy |
| 4 | plain | prose | 41032.6 | Unsupported GGUF | 1194.8 | Unsupported GGUF | Unrecorded | Archived greedy |
| 4 | plain | code | 40494.9 | Unsupported GGUF | 1193.8 | Unsupported GGUF | Unrecorded | Archived greedy |
| 4 | ngram3 | prose | 40770.4 | Unsupported GGUF | 4490.3† | Unsupported GGUF | Unrecorded | Archived greedy |
| 4 | ngram3 | code | 41304.5 | Unsupported GGUF | 4363.2† | Unsupported GGUF | Unrecorded | Archived greedy |

#### [kaitchup/LFM3-1.7B-suisui-GGUF](https://huggingface.co/kaitchup/LFM3-1.7B-suisui-GGUF/tree/6fcfa6348c8399bd436b7ccd8a0c5e6c9dfe765b) (Q4_0_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 52662.8 | 33857.7 | 523.8 | 394.2 | Unrecorded | Archived greedy |
| 1 | plain | code | 52829.1 | 34539.5 | 524.0 | 414.8 | Unrecorded | Archived greedy |
| 1 | ngram3 | prose | 51606.1 | 34036.5 | 1807.1† | 525.7 | Unrecorded | Archived greedy |
| 1 | ngram3 | code | 51467.9 | 33956.2 | 1804.7† | 423.2† | Unrecorded | Archived greedy |
| 2 | plain | prose | 57605.2 | 33287.1 | 834.7 | 339.5 | Unrecorded | Archived greedy |
| 2 | plain | code | 56770.6 | 32735.7 | 834.4 | 341.0 | Unrecorded | Archived greedy |
| 2 | ngram3 | prose | 57189.5 | 32566.9 | 2912.6† | 414.2† | Unrecorded | Archived greedy |
| 2 | ngram3 | code | 57069.6 | 32249.8 | 2689.3† | 322.5† | Unrecorded | Archived greedy |
| 4 | plain | prose | 58750.6 | 32425.0 | 1311.3 | 377.3 | Unrecorded | Archived greedy |
| 4 | plain | code | 58544.6 | 32178.8 | 1309.7 | 379.5 | Unrecorded | Archived greedy |
| 4 | ngram3 | prose | 58920.4 | 32120.1 | 3985.3† | 407.2† | Unrecorded | Archived greedy |
| 4 | ngram3 | code | 57635.3 | 32029.3 | 3754.2† | 365.3† | Unrecorded | Archived greedy |

<a id="gpu-5090-1-model-daisy"></a>

### DaisyRose 27B

#### [kaitchup/DaisyRose-27B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/DaisyRose-27B-chimachima-kaiPTQ/tree/6c1a63358c57f5baf2730574ba418195eb7edfa8) (Q2_K_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 3097.6 | Unsupported GGUF | 94.9 | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | plain | code | 3063.4 | Unsupported GGUF | 94.9 | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | dspine7 | prose | 3068.7 | Unsupported GGUF | 411.5† | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | dspine7 | code | 3039.5 | Unsupported GGUF | 412.9† | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | dspine15 | prose | 3073.1 | Unsupported GGUF | 237.4† | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | dspine15 | code | 3072.5 | Unsupported GGUF | 241.7† | Unsupported GGUF | Unrecorded | Archived greedy |
| 2 | plain | prose | 3104.7 | Unsupported GGUF | 146.7 | Unsupported GGUF | Unrecorded | Archived greedy |
| 2 | plain | code | 3086.5 | Unsupported GGUF | 146.7 | Unsupported GGUF | Unrecorded | Archived greedy |

<a id="gpu-5090-1-model-qwen"></a>

### Qwen3.8 27B

#### [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9) (UD-Q2_K_XL)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 4085.3 | 3474.2 | 96.2 | 72.5 | Unrecorded | Archived greedy |
| 1 | plain | code | 4026.7 | 3478.9 | 96.1 | 72.4 | Unrecorded | Archived greedy |
| 1 | mtp5 | prose | 4006.5 | 3252.8 | 275.6† | 208.4† | Unrecorded | Archived greedy |
| 1 | mtp5 | code | 3959.1 | 3239.6 | 292.8† | 204.2† | Unrecorded | Archived greedy |
| 1 | dspine7 | prose | 4035.9 | — | 294.3† | — | Unrecorded | Archived greedy |
| 1 | dspine7 | code | 3982.3 | — | 296.2† | — | Unrecorded | Archived greedy |
| 1 | dspine15 | prose | 4032.7 | — | 155.0† | — | Unrecorded | Archived greedy |
| 1 | dspine15 | code | 4017.8 | — | 221.5† | — | Unrecorded | Archived greedy |
| 2 | plain | prose | 4087.2 | 3471.6 | 153.6 | 81.1 | Unrecorded | Archived greedy |
| 2 | plain | code | 4052.3 | 3441.0 | 153.5 | 81.1 | Unrecorded | Archived greedy |
| 2 | mtp5 | prose | 4006.2 | 3195.4 | 447.8† | 236.7† | Unrecorded | Archived greedy |
| 2 | mtp5 | code | 3959.0 | 3191.4 | 472.0† | 256.4† | Unrecorded | Archived greedy |

#### [kaitchup/Qwen3.8-27B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen3.8-27B-chimachima-kaiPTQ/tree/aa5396581a0d09201312c0262dcfa2d0e1871eba) (Q2_K_XXS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 3092.8 | Unsupported GGUF | 110.5 | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | plain | code | 3068.2 | Unsupported GGUF | 110.5 | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | dspine7 | prose | 3072.5 | Unsupported GGUF | 464.3† | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | dspine7 | code | 3034.8 | Unsupported GGUF | 464.9† | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | dspine15 | prose | 3061.1 | Unsupported GGUF | 192.0† | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | dspine15 | code | 3060.3 | Unsupported GGUF | 242.7† | Unsupported GGUF | Unrecorded | Archived greedy |
| 2 | plain | prose | 3088.2 | Unsupported GGUF | 168.0 | Unsupported GGUF | Unrecorded | Archived greedy |
| 2 | plain | code | 3076.6 | Unsupported GGUF | 168.0 | Unsupported GGUF | Unrecorded | Archived greedy |

<a id="gpu-5090-1-model-inkling"></a>

### Inkling 2 Mini

<a id="gpu-5090-1-inkling-dec3"></a>

#### Multi-GPU exact, 3-level `--trust-me-bro`, and DSpark kernels (December 3)

Prose and Coding at `--max-model-len 73728` with an **exact BF16 KV cache** across every track and `--trust-me-bro` level (`1`, `2`, `3`). Decode rates are aggregate tokens/s across the batch (256 output tokens for 8k and 57k cells; 65,536 output tokens for the full-generation table).

**Track 1 exact & Track 2 (`--trust-me-bro 1|2|3`) — 8,192-token & 57,344-token prompts (Prose / Coding tok/s)**

| Checkpoint | Mode | Prefill (P / C) | 8k B1 (P / C) | 8k B4 (P / C) | 8k B8 / B16 (P / C) | 8k B32¹ (P / C) | 57k B1 (P / C) | 57k B4 (P / C) | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [kaiPTQ `Q2_K_XXS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) | Stock `1b8e1f3` exact | 12,874 / 12,626 | 173.2 / 174.3 | 414.0 / 424.0 | B16: 771.0 / 790.5 | 962.3 / 989.9 | 150.3 / 151.8 | 312.4 / 317.6 | 28,744 MiB |
| **kaiPTQ `Q2_K_XXS`** | **Dec 3 exact** | **13,013 / 12,862** | **193.9 / 196.2** | **460.7 / 468.2** | **B16: 846.6 / 873.8** | **1,047.8 / 1,079.6** | **166.1 / 167.5** | **337.1 / 340.9** | 28,784 MiB |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro 1` | 14,001 / 13,999 | 209.6 / 211.3 | 479.8 / 492.0 | B16: 873.8 / 899.7 | 1,124.2 / 1,155.9 | 210.3 / 211.9 | 491.5 / 496.8 | 29,654 MiB |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro 2` | 14,556 / 14,326 | 218.4 / 219.9 | 546.8 / 559.9 | B16: 1,087.0 / 1,118.2 | 1,433.7 / 1,479.9 | 219.6 / 220.8 | 556.3 / 562.8 | 29,336 MiB |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro 3` | 14,820 / 14,777 | 226.4 / 227.4 | 592.5 / 602.3 | B16: 1,198.5 / 1,237.9 | **1,605.5 / 1,658.8** | 227.8 / 229.0 | **601.3 / 601.4** | 29,262 MiB |
| [kaiPTQ `Q2_K_XS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) | Dec 3 exact | 13,070 / 12,939 | 197.7 / 201.2 | 462.0 / 470.7 | B16: 800.8 / 813.4 | 975.0 / 997.8 | 169.8 / 169.5 | 339.1 / 341.7 | 28,878 MiB |
| [kaiPTQ `Q3_K_M`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (12 GB) | Dec 3 exact | 12,038 / 11,946 | 190.6 / 191.2 | 412.7 / 417.2 | B16: 694.6 / 698.4 | —¹ | 162.9 / 163.6 | 313.0 / 315.2 | 29,520 MiB |
| [Dondon `Q2_K_XXS`](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) | Stock `1b8e1f3` exact | 9,837 / 9,666 | 222.7 / 221.2 | 438.1 / 435.5 | B16: 689.2 / 686.3 | 890.9 / 888.2 | 186.3 / 186.5 | 326.7 / 327.9 | 28,096 MiB |
| **Dondon `Q2_K_XXS`** | **Dec 3 exact** | 9,741 / 9,698 | **222.8 / 221.9** | 438.0 / 436.7 | B16: 691.1 / 690.6 | **891.9 / 888.4** | 186.2 / 186.3 | 327.0 / 327.0 | 28,102 MiB |
| Dondon `Q2_K_XXS` | `--trust-me-bro 1` | 14,002 / 14,004 | 231.2 / 230.0 | 442.5 / 441.0 | B16: 703.9 / 700.2 | 939.3 / 931.0 | 227.9 / 230.7 | 456.1 / 453.7 | 28,832 MiB |
| Dondon `Q2_K_XXS` | `--trust-me-bro 2` | 15,035 / 14,764 | 257.3 / 255.8 | 557.0 / 555.0 | B16: 937.4 / 929.4 | 1,145.8 / 1,142.0 | 258.1 / 256.9 | 569.6 / 566.9 | 29,028 MiB |
| Dondon `Q2_K_XXS` | `--trust-me-bro 3` | 15,454 / 15,416 | **262.8 / 261.2** | 617.7 / 615.2 | B16: 1,071.7 / 1,062.4 | 1,312.2 / 1,306.6 | **263.6 / 261.9** | **629.1 / 625.7** | 29,002 MiB |
| [Unsloth `UD-IQ1_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) | Dec 3 exact | 9,800 / 9,672 | 208.6 / 207.7 | 418.1 / 417.5 | B16: 683.7 / 680.0 | 860.5 / 854.0 | 176.6 / 176.0 | 316.0 / 316.2 | 28,642 MiB |
| [Unsloth `UD-Q2_K_XL`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) | Dec 3 exact | 9,715 / 9,642 | 211.4 / 210.7 | 415.4 / 413.0 | B16: 663.6 / 658.6 | 831.8 / 825.9 | 178.8 / 178.1 | 314.6 / 314.2 | 28,558 MiB |
| [Unsloth `UD-Q3_K_XL`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (13 GB) | Dec 3 exact | 9,697 / 9,598 | 201.3 / 200.4 | 381.7 / 379.5 | B16: 612.6 / 599.9 | —¹ | 170.9 / 169.1 | 295.9 / 295.8 | 29,542 MiB |
| [Unsloth `UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (16 GB) | Dec 3 exact | 9,668 / 9,611 | 196.9 / 194.7 | 375.4 / 372.2 | B16: 611.0 / 596.4 | —¹ | 166.4 / 166.1 | 292.2 / 292.1 | 30,078 MiB |
| Unsloth `UD-Q4_K_M` (16 GB) | `--trust-me-bro 1` | 13,734 / 13,636 | 209.6 / 209.3 | 383.8 / 381.5 | B16: 621.7 / 606.5 | —¹ | 210.7 / 209.7 | 396.9 / 391.2 | 31,352 MiB |
| Unsloth `UD-Q4_K_M` (16 GB) | `--trust-me-bro 2` | 14,743 / 14,383 | 239.0 / 238.8 | 482.7 / 478.2 | B16: 802.5 / 786.3 | —¹ | 241.0 / 235.9 | 494.9 / 492.1 | 31,160 MiB |
| Unsloth `UD-Q4_K_M` (16 GB) | `--trust-me-bro 3` | 15,135 / 15,053 | 246.7 / 245.4 | 540.2 / 534.9 | B16: 904.1 / 894.4 | —¹ | 248.3 / 246.9 | 552.3 / 548.0 | 31,384 MiB |
| [Unsloth `UD-Q8_K_XL`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (22 GB) | Dec 3 exact | 9,593 / 9,514 | 162.6 / 162.1 | 340.9 / 337.1 | **B8: 446.5 / 439.5** | —¹ | 142.6 / 140.8 | — | 30,368 MiB |

¹ On 32 GB RTX 5090, 32 concurrent 8k sequences require ≥ 15.5 GiB exact BF16 KV cache (fits checkpoints ≤ 8.6 GB). For 12–16 GB checkpoints (`Q3_K_M`, `UD-Q3_K_XL`, `UD-Q4_K_M`), maximum zero-queuing concurrency is `B16` (57k `B4` fits cleanly at `70.6%–76.3%` KV); for 22 GB `UD-Q8_K_XL`, maximum zero-queuing concurrency is `B8`.

**Track 3 lossless `--dspark` & Track 2+3 anti-looping lossy spec (Prose / Coding, sampled `s` / greedy `g`)**

| Checkpoint | Mode | Prefill (P / C) | Prose B1 s / g | Prose B4 s / g | Prose 57k s / g | Code B1 s / g | Code B4 s / g | Code 57k s / g | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| kaiPTQ `Q2_K_XS` | Stock `1b8e1f3` `--dspark K=5` | 12,748 / 12,701 | 134.9 / 164.1 | 278.6 / 359.1 | 130.0 / 157.6 | 329.8 / 419.5 | 493.5 / 628.6 | 288.9 / 286.6 | 28,676 MiB |
| **kaiPTQ `Q2_K_XS`** | **Dec 3 lossless `--dspark K=5`** | 12,951 / 12,844 | 134.1 / 157.4 | 286.8 / 370.7 | **140.8 / 168.1** | **363.0 / 438.4** | **555.9** / 589.3 | **339.6 / 303.8** | 28,704 MiB |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro 2 --dspark K=5` | 14,300 / 14,325 | 181.3 / 177.6 | 375.1 / 355.1 | 207.6 / 176.0 | **531.1** / 446.8 | 735.5 / 611.9 | 266.3 / 284.2 | 28,060 MiB |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro 3 --dspark K=6` | 14,892 / 14,729 | **235.5** / 168.3 | **456.2** / 402.8 | 198.1 / 175.6 | 442.4 / 449.9 | **792.8** / 699.4 | **354.5** / 297.7 | 28,206 MiB |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro 3 --dspark K=7` | 14,827 / 14,770 | 197.5 / 148.2 | 404.6 / 336.8 | **210.6** / 167.5 | 516.6 / 432.2 | 735.1 / 613.5 | 338.4 / 275.1 | 28,120 MiB |
| kaiPTQ `Q2_K_XXS` | Dec 3 lossless `--dspark K=5` | 12,694 / 12,649 | 133.9 / 153.4 | 282.5 / 415.3 | 138.5 / 204.7 | 346.6 / 421.9 | 634.9 / 736.5 | 271.2 / 307.0 | 27,542 MiB |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro 2 --dspark K=5` | 14,141 / 13,884 | 195.3 / 210.4 | 440.3 / 419.8 | 175.4 / 162.2 | 470.5 / 385.8 | **868.7** / 706.1 | 283.4 / 305.6 | 27,042 MiB |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro 3 --dspark K=6` | 14,519 / 14,477 | 227.8 / 204.3 | **460.0** / 380.4 | 209.2 / 149.2 | 401.7 / 426.1 | 865.0 / 730.1 | 323.4 / 305.6 | 26,876 MiB |
| Dondon `Q2_K_XS` | Dec 3 lossless `--dspark K=5` | 9,662 / 9,544 | 132.6 / 153.8 | 225.3 / 290.1 | 118.0 / 199.1 | 305.2 / 384.9 | 432.8 / 544.0 | 288.9 / 261.6 | 28,142 MiB |
| Dondon `Q2_K_XS` | `--trust-me-bro 2 --dspark K=5` | 14,586 / 14,433 | 163.9 / 149.2 | 330.5 / 294.4 | 178.3 / 149.9 | 312.9 / 296.5 | 559.5 / 421.4 | 286.2 / 254.3 | 27,462 MiB |
| Dondon `Q2_K_XS` | `--trust-me-bro 3 --dspark K=6` | 15,295 / 15,034 | 206.9 / 146.2 | 379.6 / 321.4 | 182.3 / 163.0 | 416.1 / 278.8 | 669.1 / 527.0 | 319.5 / 280.1 | 27,516 MiB |
| Unsloth `UD-Q4_K_M` | Stock `1b8e1f3` `--dspark K=5` | 9,519 / 9,483 | 114.9 / 167.9 | 212.6 / 241.5 | 103.4 / 171.4 | 233.7 / 337.4 | 368.5 / 515.0 | 236.0 / 221.8 | 29,768 MiB |
| **Unsloth `UD-Q4_K_M`** | **Dec 3 lossless `--dspark K=5`** | 9,549 / 9,467 | 103.9 / 171.8 | **220.1 / 275.4** | 111.2 / 114.3 | **283.2 / 348.7** | **421.3 / 559.8** | 211.3 / **255.4** | 29,826 MiB |
| Unsloth `UD-Q4_K_M` | `--trust-me-bro 2 --dspark K=5` | 14,246 / 14,117 | 152.1 / 131.0 | 284.5 / 260.5 | 151.1 / 149.3 | **377.4** / 314.5 | 510.0 / 418.0 | **313.2** / 235.0 | 29,354 MiB |
| Unsloth `UD-Q4_K_M` | `--trust-me-bro 3 --dspark K=6` | 14,840 / 14,987 | 157.8 / 165.6 | 344.4 / 277.9 | 171.6 / 124.7 | 373.6 / 378.6 | **615.8** / 439.3 | 263.8 / 275.3 | 29,060 MiB |

**Full 65,536-token generation (`kaiPTQ Q2_K_XS`, 4,096-token prompts, temperature 1.0, `ignore_eos`, exact BF16 KV, 0 OOM)**

| Mode | Prose B1 (tok/s) | Prose `rep8_late` | Code B1 (tok/s) | Spec `mean_len` (P / C) | Peak VRAM |
|---|---:|---:|---:|---|---:|
| Exact default | 179.9 | 0.711 | 181.0 | — | 27,676 MiB |
| `--trust-me-bro 1` | 211.3 | 0.000 | 211.6 | — | 28,336 MiB |
| `--trust-me-bro 2` | 212.3 | 0.509 | 221.0 | — | 28,208 MiB |
| `--trust-me-bro 3` | **239.6** | 0.000 | 227.4 | — | 28,244 MiB |
| `--trust-me-bro 3 --dspark --spec-tokens 6` | 230.2 | 0.000 | **378.2** | 2.49 / 4.12 | 28,000 MiB |

**Exactness & quality:** 16,376 pos/domain exact PPL vs stock `main` `sm_120`: `kaiPTQ Q2_K_XXS` Prose `+0.015%` (`7.34489 → 7.34598`) / Coding `+0.051%` (`2.06249 → 2.06355`) plus 65,528-token Prose `+0.005%` (`6.47677 → 6.47711`); `UD-Q4_K_M` Prose `+0.056%` (`6.99004 → 6.99395`) / Coding `-0.078%` (`1.98809 → 1.98655`). G3 57k exact-copy prose needle (`kaiPTQ Q2_K_XXS`): Exact `100.0%`, L1 `100.0%`, L2 `76.6%`, L3 `58.4%`. With the hard 5-gram anti-loop guard, `kaiPTQ Q2_K_XS` L3 `K=6` passed `0/8` loops (`uniq4_ratio = 0.804–0.990`), `4/4` valid Python AST, and `3/3` 57k code needle; L2 `K=5` passed `0/4` sampled loops and `4/4` valid Python AST.

<a id="gpu-5090-1-inkling-dec2"></a>

#### Blackwell kernels on main (December 2)

Prose at temperature 1.0 with BF16 KV and `--max-model-len 73728`. Decode rates are aggregate across the batch. The [December 2 runtime](https://github.com/the-kaitchup/kaiLLM/commit/00b83b715e6f2ea80cb079d86ad27b5410e77e4d) provides both the exact default and the approximate `--trust-me-bro` mode. The flag retains BF16 KV.

**8,192-token prompts**

Prefill rates use 8,192 input tokens. Short decode uses 256 output tokens per stream.

| Checkpoint | Mode | Prefill | Decode B1 | Decode B2 | Decode B4 | Decode B8 | Decode B16 | Decode B32 | Peak VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) (Q2_K_XXS) | Exact default | 13,162 | 181.8 | — | 432.0 | 594.1 | 791.7 | 917.1 | 30,724 |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro` | 14,536 | 191.6 | — | 454.8 | 636.4 | 860.4 | 992.7 | 31,126 |
| [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q2_K_XS) | Exact default | 13,441 | 196.2 | — | 455.4 | 624.8 | 778.4 | 890.3 | 29,914 / 26,618¹ |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro` | 14,919 | 203.6 | — | 475.4 | 663.7 | 839.1 | 960.4 | 30,630 / 27,026¹ |
| [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q3_K_S) | Exact default | 13,029 | 187.5 | — | 424.6 | 582.2 | 722.7 | — | 27,516 |
| kaiPTQ `Q3_K_S` | `--trust-me-bro` | 14,375 | 196.4 | — | 445.6 | 618.9 | 774.7 | — | 28,148 |
| [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q3_K_M) | Exact default | 12,312 | 186.4 | — | 408.4 | 553.6 | 682.0 | — | 27,348 |
| kaiPTQ `Q3_K_M` | `--trust-me-bro` | 13,787 | 192.9 | — | 426.2 | 585.2 | 727.8 | — | 27,592 |
| [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) (Q2_K_XXS) | Exact default | 11,146 | 218.2 | — | 454.0 | 568.6 | 674.5 | 807.7 | 30,958 |
| Dondon `Q2_K_XXS` | `--trust-me-bro` | 15,578 | 220.5 | — | 464.7 | 596.4 | 712.3 | 861.0 | 31,656 |
| [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q2_K_XS) | Exact default | 9,945 | 203.6 | — | 435.3 | 553.6 | 654.4 | 766.3 | 29,642 |
| Dondon `Q2_K_XS` | `--trust-me-bro` | 14,566 | 216.0 | — | 458.2 | 588.6 | 697.4 | 825.6 | 30,254 |
| [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q3_K_M) | Exact default | 9,842 | 201.8 | — | 408.5 | 512.4 | 583.2 | — | 26,660 |
| Dondon `Q3_K_M` | `--trust-me-bro` | 14,326 | 208.7 | — | 423.8 | 539.3 | 615.3 | — | 26,950 |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-IQ1_M) | Exact default | 11,100 | 203.0 | — | 428.1 | 552.7 | 586.0 | 765.6 | 32,016 |
| Unsloth `UD-IQ1_M` | `--trust-me-bro` | 14,588 | 216.1 | — | 458.3 | 589.1 | 700.6 | 826.3 | 30,134 |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q2_K_XL) | Exact default | 9,911 | 206.2 | — | 429.2 | 542.3 | 632.8 | 751.5 | 30,080 |
| Unsloth `UD-Q2_K_XL` | `--trust-me-bro` | 14,487 | 214.0 | — | 446.4 | 572.2 | 670.1 | 804.0 | 30,758 |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q3_K_XL) | Exact default | 9,846 | 198.1 | — | 390.7 | 488.1 | 580.3 | — | 28,364 |
| Unsloth `UD-Q3_K_XL` | `--trust-me-bro` | 14,285 | 204.6 | — | 405.6 | 511.9 | 615.7 | — | 28,672 |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-IQ4_XS) | Exact default | 9,846 | 196.4 | — | 385.0 | 480.0 | 584.6 | — | 28,304 |
| Unsloth `UD-IQ4_XS` | `--trust-me-bro` | 14,274 | 204.0 | — | 400.5 | 504.0 | 621.0 | — | 28,508 |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q4_K_M) | Exact default | 9,831 | 193.7 | — | 381.6 | 476.6 | 581.6 | — | 29,034 |
| Unsloth `UD-Q4_K_M` | `--trust-me-bro` | 14,244 | 202.8 | — | 397.3 | 499.3 | 618.5 | — | 29,220 |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q4_K_XL) | Exact default | 9,835 | 193.4 | — | 381.6 | 476.8 | 586.6 | — | 30,010 |
| Unsloth `UD-Q4_K_XL` | `--trust-me-bro` | 14,221 | 202.3 | — | 397.3 | 501.1 | 621.2 | — | 30,196 |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q8_K_XL) | Exact default | 9,737 | 159.4 | — | 336.0 | 425.9 | — | — | 29,968 |
| Unsloth `UD-Q8_K_XL` | `--trust-me-bro` | 14,116 | 197.4 | — | 389.2 | 479.7 | — | — | 29,798 |
| kaiPTQ `Q2_K_XS` | `--dspark --spec-tokens 3` | 13,137 | 140.0 | 240.9 | 341.5 | 417.4 | — | — | 26,964¹ |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 3` | 14,596 | 153.8 | 251.2 | 345.9 | 435.8 | — | — | 30,378¹ |
| kaiPTQ `Q2_K_XXS` | `--dspark --spec-tokens 3` | 13,017 | 159.2 | 231.1 | 336.4 | 426.2 | — | — | 25,602¹ |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro --dspark --spec-tokens 3` | 14,287 | 131.3 | 215.7 | 342.2 | 433.2 | — | — | 25,066¹ |
| Dondon `Q2_K_XXS` | `--dspark --spec-tokens 3` | 9,914 | 154.9 | 215.4 | 281.0 | 378.6 | — | — | 25,058¹ |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro --dspark --spec-tokens 3` + lossy (`beta=1.8`) | 14,246 | 151.1 | 255.3 | 387.8 | 504.2 | — | — | 25,206¹ |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 3` + lossy (`beta=1.8`) | 14,545 | 169.3 | 267.1 | 373.5 | 466.9 | — | — | 26,632¹ |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 3` + lossy (`beta=5.0`) | 18,585 | 212.4 | — | 549.2 | — | — | — | 25,902¹ |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 4` + lossy (`beta=5.0`) | 18,596 | 232.1 | — | 596.2 | — | — | — | 26,150¹ |
| Dondon `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 3` + lossy (`beta=5.0`) | 18,591 | 252.5 | — | 533.8 | — | — | — | 25,870¹ |

¹ Peak VRAM from the DSpark and full-output sweep. Unmarked values are from the exact-default and `--trust-me-bro` batch sweep. Each sweep reports one peak per configuration across its workloads.

**57,344-token prompts, 256 output tokens per stream**

| Checkpoint | Mode | Decode B1 | Decode B2 | Decode B4 |
| --- | --- | ---: | ---: | ---: |
| kaiPTQ `Q2_K_XXS` | Exact default | 156.9 | — | 299.6 |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro` | 193.7 | — | 439.8 |
| kaiPTQ `Q2_K_XS` | Exact default | 167.1 | — | 306.9 |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro` | 206.7 | — | 454.6 |
| kaiPTQ `Q3_K_S` | Exact default | 161.0 | — | 294.6 |
| kaiPTQ `Q3_K_S` | `--trust-me-bro` | 198.3 | — | 427.6 |
| kaiPTQ `Q3_K_M` | Exact default | 160.2 | 217.2 | — |
| kaiPTQ `Q3_K_M` | `--trust-me-bro` | 195.3 | 283.0 | — |
| Dondon `Q2_K_XXS` | Exact default | 183.0 | — | 311.7 |
| Dondon `Q2_K_XXS` | `--trust-me-bro` | 223.7 | — | 453.4 |
| Dondon `Q2_K_XS` | Exact default | 172.5 | — | 300.3 |
| Dondon `Q2_K_XS` | `--trust-me-bro` | 219.0 | — | 441.3 |
| Dondon `Q3_K_M` | Exact default | 171.0 | 225.4 | — |
| Dondon `Q3_K_M` | `--trust-me-bro` | 211.8 | 298.2 | — |
| Unsloth `UD-IQ1_M` | Exact default | 172.5 | — | 299.0 |
| Unsloth `UD-IQ1_M` | `--trust-me-bro` | 219.2 | — | 440.9 |
| Unsloth `UD-Q2_K_XL` | Exact default | 174.3 | — | 297.5 |
| Unsloth `UD-Q2_K_XL` | `--trust-me-bro` | 214.6 | — | 430.8 |
| Unsloth `UD-Q3_K_XL` | Exact default | 168.7 | 218.9 | — |
| Unsloth `UD-Q3_K_XL` | `--trust-me-bro` | 207.2 | 288.6 | — |
| Unsloth `UD-IQ4_XS` | Exact default | 167.3 | 217.5 | — |
| Unsloth `UD-IQ4_XS` | `--trust-me-bro` | 207.6 | 286.5 | — |
| Unsloth `UD-Q4_K_M` | Exact default | 166.0 | 215.6 | — |
| Unsloth `UD-Q4_K_M` | `--trust-me-bro` | 206.5 | 284.2 | — |
| Unsloth `UD-Q4_K_XL` | Exact default | 165.3 | 215.8 | — |
| Unsloth `UD-Q4_K_XL` | `--trust-me-bro` | 205.8 | 284.1 | — |
| Unsloth `UD-Q8_K_XL` | Exact default | 139.7 | — | — |
| Unsloth `UD-Q8_K_XL` | `--trust-me-bro` | 199.8 | — | — |
| kaiPTQ `Q2_K_XS` | `--dspark --spec-tokens 3` | 150.7 | — | 268.6 |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 3` | 142.9 | — | 268.0 |
| kaiPTQ `Q2_K_XXS` | `--dspark --spec-tokens 3` | 145.0 | — | 270.1 |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro --dspark --spec-tokens 3` | 144.4 | — | 275.9 |
| Dondon `Q2_K_XXS` | `--dspark --spec-tokens 3` | 133.8 | — | 244.9 |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro --dspark --spec-tokens 3` + lossy (`beta=1.8`) | 166.3 | — | 283.8 |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 3` + lossy (`beta=1.8`) | 164.8 | — | 311.1 |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 3` + lossy (`beta=5.0`) | 236.3 | — | 450.5 |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 4` + lossy (`beta=5.0`) | 221.5 | — | 423.4 |
| Dondon `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 3` + lossy (`beta=5.0`) | 238.5 | — | 424.2 |

**4,096-token prompts, 65,536 output tokens per stream**

These runs used `ignore_eos`.

| Checkpoint | Mode | Decode B1 | Decode B4 |
| --- | --- | ---: | ---: |
| kaiPTQ `Q2_K_XS` | Exact default | 177.2 | 370.5 |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro` | 202.9 | 473.3 |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 3` | 214.3 | 410.8 |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro --dspark --spec-tokens 3` + lossy (`beta=1.8`) | 318.2‡ | 594.0‡ |

Lossy DSpark rows enable `KAILLM_T2_LOSSY_SPEC=1`, which changes the target distribution. ‡ marks elevated late-stage repetition in the full unconditional prose runs with `beta > 1.0`.

#### December 1 Blackwell validation on RTX 5090

[kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q2_K_XS), archived greedy plain decode, 8,192 input and 65,536 output tokens per stream, BF16 KV and 4,096-token prefill chunks. These measurements informed the [December 1 kernels](https://github.com/the-kaitchup/kaiLLM/commit/e17637c). llama.cpp does not support this checkpoint.

| Batch | Domain | kaiLLM prefill | kaiLLM decode |
| --- | --- | ---: | ---: |
| 1 | code | 12326.2 | 176.6 |
| 2 | code | 12446.8 | 251.6 |
| 4 | code | 12493.8 | 356.8 |
| 8 | code | 12474.4 | 463.4 |

**Earlier checkpoint and engine comparisons**

#### [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q2_K_XL)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 3137.2 | 1989.6 | 89.9 | 82.5 | kaiLLM Default (prefill eager, decode graphs, eager head) · `800ab62d` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | $\color{red}{521.2}$ | 1989.6 | $\color{red}{30.8}$ | 82.5 | kaiLLM Default (prefill eager, decode graphs, eager head) · `a8d3a360` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 3112.1 | 2005.0 | 89.9 | 82.5 | kaiLLM Default (prefill eager, decode graphs, eager head) · `800ab62d` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | $\color{red}{522.6}$ | 2005.0 | $\color{red}{30.8}$ | 82.5 | kaiLLM Default (prefill eager, decode graphs, eager head) · `a8d3a360` · llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | — | 1931.9 | — | 41.2 | llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | — | 1917.6 | — | 82.2 | llama.cpp default (ub 512) | Model-recommended |
| 2 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | — | 1925.7 | — | 118.2 | llama.cpp default (ub 512) | Model-recommended |

#### [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af) (IQ4_NL)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain (Inkling PR) | prose | — | 2010.7 | — | 81.2 | Unrecorded | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 3251.2 | 2038.0 | $\color{red}{65.9}$ | 80.2 | kaiLLM Default (prefill eager, decode graphs, eager head) · `328c2ce9` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 3243.3 | 2038.0 | 98.3 | 80.2 | kaiLLM Default (prefill eager, decode graphs, eager head) · `6758422b` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain (earlier kaiLLM · Humming unrecorded · [Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | $\color{red}{1094.3}$ | 2038.0 | $\color{red}{62.1}$ | 80.2 | kaiLLM Decode-only capture · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain (earlier kaiLLM · Humming unrecorded) | prose | $\color{red}{1049.9}$ | 1996.8 | $\color{red}{61.8}$ | 80.8 | Unrecorded | Archived greedy |
| 1 | plain (earlier kaiLLM · deterministic Humming · [Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | $\color{red}{1067.3}$ | 2038.0 | $\color{red}{46.2}$ | 80.2 | kaiLLM Full graphs · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain (earlier kaiLLM · deterministic Humming) | prose | $\color{red}{1067.3}$ | 2052.8 | $\color{red}{46.2}$ | 80.5 | kaiLLM Full graphs · llama.cpp Forced graphs | Archived greedy |
| 1 | plain (Inkling PR) | code | — | 1997.0 | — | 81.2 | Unrecorded | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 3231.4 | 2018.0 | $\color{red}{65.9}$ | 80.1 | kaiLLM Default (prefill eager, decode graphs, eager head) · `328c2ce9` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 3224.5 | 2018.0 | 98.3 | 80.1 | kaiLLM Default (prefill eager, decode graphs, eager head) · `6758422b` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain (earlier kaiLLM · Humming unrecorded) | code | $\color{red}{1035.5}$ | 1996.6 | $\color{red}{61.9}$ | 81.3 | Unrecorded | Archived greedy |
| 1 | plain (earlier kaiLLM · deterministic Humming · [Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | $\color{red}{1066.8}$ | 2018.0 | $\color{red}{46.2}$ | 80.1 | kaiLLM Full graphs · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain (earlier kaiLLM · deterministic Humming) | code | $\color{red}{1066.8}$ | 2042.5 | $\color{red}{46.2}$ | 80.4 | kaiLLM Full graphs · llama.cpp Forced graphs | Archived greedy |
| 1 | dspark5 (Inkling PR) | prose | — | 1959.6 | — | 129.5† | Unrecorded | Archived greedy |
| 1 | dspark5 (Inkling PR) | prose | — | 1980.0 | — | 129.3† | Forced graphs | Archived greedy |
| 1 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | — | 1973.0 | — | 128.0† | llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 (Inkling PR) | code | — | 1947.3 | — | 154.1† | Unrecorded | Archived greedy |
| 1 | dspark5 (Inkling PR) | code | — | 1965.6 | — | 151.6† | Forced graphs | Archived greedy |
| 1 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | — | 1957.8 | — | 151.4† | llama.cpp default (ub 512) | Archived greedy |
| 2 | plain (Inkling PR) | prose | — | 1982.5 | — | 123.9 | Forced graphs | Archived greedy |
| 2 | plain (Inkling PR) | prose | $\color{red}{1093.1}$ | 1985.8 | $\color{red}{101.5}$ | 123.2 | kaiLLM Decode-only capture · llama.cpp Unrecorded | Archived greedy |
| 2 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 3259.0 | 1986.9 | 145.6 | 123.0 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `609c1611` · llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | $\color{red}{1093.1}$ | 1986.9 | $\color{red}{101.5}$ | 123.0 | kaiLLM Decode-only capture · llama.cpp default (ub 512) | Archived greedy |
| 2 | plain (Inkling PR) | code | — | 1960.2 | — | 123.2 | Forced graphs | Archived greedy |
| 2 | plain (Inkling PR) | code | $\color{red}{1087.5}$ | 1964.2 | $\color{red}{101.2}$ | 122.9 | kaiLLM Decode-only capture · llama.cpp Unrecorded | Archived greedy |
| 2 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 3244.0 | 1961.2 | 144.7 | 122.2 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `609c1611` · llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | $\color{red}{1087.5}$ | 1961.2 | $\color{red}{101.2}$ | 122.2 | kaiLLM Decode-only capture · llama.cpp default (ub 512) | Archived greedy |
| 2 | dspark5 (Inkling PR) | prose | — | 1911.2 | — | 140.7† | Unrecorded | Archived greedy |
| 2 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | — | 1917.9 | — | 140.1† | llama.cpp default (ub 512) | Archived greedy |
| 2 | dspark5 (Inkling PR) | code | — | 1912.4 | — | 187.0† | Unrecorded | Archived greedy |
| 2 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | — | 1888.2 | — | 189.8† | llama.cpp default (ub 512) | Archived greedy |
| 4 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | $\color{red}{1053.8}$ | 1793.3 | $\color{red}{127.0}$ | 157.8 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `6758422b` · llama.cpp default (ub 256) | Archived greedy |
| 4 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 3261.3 | 1793.3 | 211.7 | 157.8 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `724c29d5` · llama.cpp default (ub 256) | Archived greedy |
| 4 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | $\color{red}{1051.7}$ | 1770.4 | $\color{red}{124.6}$ | 156.2 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `6758422b` · llama.cpp default (ub 256) | Archived greedy |
| 4 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 3240.1 | 1770.4 | 210.5 | 156.2 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `724c29d5` · llama.cpp default (ub 256) | Archived greedy |

At batch 4, kaiLLM `724c29d5` reproduced the full prose output of `6758422b` for 1 of 4 requests (Archived greedy). At batch 4, kaiLLM `724c29d5` reproduced the full code output of `6758422b` for 2 of 4 requests (Archived greedy). With matching request order, a fresh greedy control agreed on all 16,384 token decisions and top-eight scores.

#### [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q2_K_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 3084.5 | Unsupported GGUF | 66.5 | Unsupported GGUF | Default (prefill eager, decode graphs, eager head) · `800ab62d` | Archived greedy |
| 1 | dspark5 (deterministic kaiLLM 62cb750) | prose | 2200.1 | Unsupported GGUF | 29.9 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 62cb750) | code | 2169.7 | Unsupported GGUF | 78.7 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 2 | plain | prose | 3089.9 | Unsupported GGUF | 112.4 | Unsupported GGUF | Default (prefill eager, decode graphs + eager, eager head) · `800ab62d` | Archived greedy |
| 4 | plain | prose | 2891.2 | Unsupported GGUF | 177.8 | Unsupported GGUF | Default (prefill eager, decode graphs + eager, eager head) · `800ab62d` | Archived greedy |
| 4 | plain | prose | 2899.5 | Unsupported GGUF | 176.8 | Unsupported GGUF | Default (prefill eager, decode graphs + eager, eager head) · `800ab62d` | Model-recommended |
| 4 | plain | code | 2916.5 | Unsupported GGUF | 177.4 | Unsupported GGUF | Default (prefill eager, decode graphs + eager, eager head) · `800ab62d` | Model-recommended |

#### [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q3_K_S)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain (earlier kaiLLM · deterministic Humming) | prose | 4034.4 | Unsupported GGUF | 70.5 | Unsupported GGUF | Full graphs | Archived greedy |
| 1 | plain (earlier kaiLLM · deterministic Humming) | code | 4046.8 | Unsupported GGUF | 70.6 | Unsupported GGUF | Full graphs | Archived greedy |
| 1 | plain (earlier kaiLLM · deterministic Humming) | code | 4040.7 | Unsupported GGUF | 70.6 | Unsupported GGUF | Full graphs | Model-recommended |
| 1 | dspark3 | prose | 2756.6 | Unsupported GGUF | 33.4 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 1 | dspark3 | code | 2719.5 | Unsupported GGUF | 86.1 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM e4b7dab) | prose | 2769.0 | Unsupported GGUF | 40.3 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM e4b7dab) | code | 2733.9 | Unsupported GGUF | 82.3 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 2 | plain | code | 4070.3 | Unsupported GGUF | 74.5 | Unsupported GGUF | Full graphs | Model-recommended |
| 4 | plain | code | 4078.5 | Unsupported GGUF | 76.4 | Unsupported GGUF | Full graphs | Model-recommended |

#### [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q3_K_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain (earlier kaiLLM · deterministic Humming) | prose | 3671.8 | Unsupported GGUF | 69.1 | Unsupported GGUF | Full graphs | Archived greedy |
| 1 | plain (earlier kaiLLM · deterministic Humming) | code | 3661.9 | Unsupported GGUF | 69.2 | Unsupported GGUF | Full graphs | Archived greedy |
| 1 | plain (earlier kaiLLM · deterministic Humming) | code | 3668.4 | Unsupported GGUF | 69.2 | Unsupported GGUF | Full graphs | Model-recommended |
| 1 | dspark3 | prose | 2583.7 | Unsupported GGUF | 59.1 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 1 | dspark3 | code | 2554.4 | Unsupported GGUF | 77.7 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 0c59ea4) | prose | 2600.1 | Unsupported GGUF | 30.4 | Unsupported GGUF | Full graphs · `0c59ea4e` · 512-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM ea990bc) | prose | 2592.0 | Unsupported GGUF | 31.1 | Unsupported GGUF | Full graphs · `ea990bcb` · 512-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 0c59ea4) | code | 2564.0 | Unsupported GGUF | 103.6 | Unsupported GGUF | Full graphs · `0c59ea4e` · 512-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM ea990bc) | code | 2565.6 | Unsupported GGUF | 105.8 | Unsupported GGUF | Full graphs · `ea990bcb` · 512-token prefill chunks | Model-recommended |
| 2 | plain | code | 3680.1 | Unsupported GGUF | 69.6 | Unsupported GGUF | Full graphs | Model-recommended |
| 4 | plain | code | 3701.0 | Unsupported GGUF | 76.2 | Unsupported GGUF | Full graphs · `c6f22a6f` | Model-recommended |
| 4 | plain | code | 3695.8 | Unsupported GGUF | 125.3 | Unsupported GGUF | Full graphs · `c87ed8e0` | Model-recommended |

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q2_K_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 3173.2 | 2011.6 | 89.0 | 84.1 | kaiLLM Default (prefill eager, decode graphs, eager head) · `41776a15` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 3174.3 | 2011.6 | $\color{red}{75.8}$ | 84.1 | kaiLLM Default (prefill eager, decode graphs, eager head) · `426c7f23` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 3145.9 | 1994.8 | 89.0 | 84.1 | kaiLLM Default (prefill eager, decode graphs, eager head) · `41776a15` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 3146.4 | 1994.8 | $\color{red}{75.9}$ | 84.1 | kaiLLM Default (prefill eager, decode graphs, eager head) · `426c7f23` · llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 1919.7 | — | 115.1† | llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 1893.5 | — | 130.1† | llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 3183.5 | 1954.9 | 121.4 | 127.9 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `e66200d7` · llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 3153.2 | 1944.4 | 121.3 | 127.7 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `e66200d7` · llama.cpp default (ub 512) | Archived greedy |
| 2 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 1815.8 | — | 149.1 | llama.cpp default (ub 512) | Archived greedy |
| 2 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 1806.0 | — | 194.5 | llama.cpp default (ub 512) | Archived greedy |
| 4 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | $\color{red}{595.7}$ | 1868.8 | $\color{red}{86.2}$ | 170.0 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `800ab62d` · llama.cpp default (ub 512) | Archived greedy |
| 4 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 2975.0 | 1869.8 | 183.5 | 139.6 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `1c797924` · llama.cpp default (ub 512) | Model-recommended |
| 4 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{599.1}$ | 1868.3 | $\color{red}{85.7}$ | 169.2 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `800ab62d` · llama.cpp default (ub 512) | Archived greedy |
| 4 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 2945.8 | 1859.2 | 183.1 | 139.3 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `1c797924` · llama.cpp default (ub 512) | Model-recommended |
| 4 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 1803.4 | — | 53.3† | llama.cpp default (ub 512) | Model-recommended |
| 4 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 1793.1 | — | 121.0† | llama.cpp default (ub 512) | Model-recommended |

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q3_K_S)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain (earlier kaiLLM · deterministic Humming · [llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | $\color{red}{528.2}$ | 1968.2 | $\color{red}{30.8}$ | 84.7 | kaiLLM Full graphs · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain (earlier kaiLLM · deterministic Humming · [llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 2245.1 | 1966.1 | 85.0 | 79.9 | kaiLLM Full graphs · llama.cpp default (ub 512) | Model-recommended |
| 1 | plain (earlier kaiLLM · deterministic Humming · [llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{528.0}$ | 1956.8 | $\color{red}{30.8}$ | 85.0 | kaiLLM Full graphs · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain (earlier kaiLLM · deterministic Humming · [llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 2231.4 | 1955.4 | 85.0 | 80.0 | kaiLLM Full graphs · llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark3 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | $\color{red}{502.1}$ | 1896.6 | $\color{red}{22.6}$ | 60.5† | kaiLLM Full graphs · 512-token prefill chunks · llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark3 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{497.0}$ | 1899.9 | $\color{red}{51.7}$ | 101.5† | kaiLLM Full graphs · 512-token prefill chunks · llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 3f45daf · Inkling PR · [llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | $\color{red}{500.4}$ | 1900.4 | $\color{red}{58.7}$ | 131.2† | kaiLLM Full graphs · 512-token prefill chunks · llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 (deterministic kaiLLM 3f45daf · Inkling PR · [llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{495.6}$ | 1892.1 | $\color{red}{85.4}$ | 167.2† | kaiLLM Full graphs · 512-token prefill chunks · llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 1920.1 | — | 129.1 | llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 1796.2 | 1919.1 | $\color{red}{68.6}$ | 128.7 | kaiLLM Full graphs · llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 2157.5 | 1914.6 | $\color{red}{78.2}$ | 117.5 | kaiLLM Full graphs · `4dc683e8` · llama.cpp default (ub 512) | Model-recommended |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 2159.1 | 1914.6 | $\color{red}{72.6}$ | 117.5 | kaiLLM Full graphs · `5c55c760` · llama.cpp default (ub 512) | Model-recommended |
| 2 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 1836.3 | — | 148.0† | llama.cpp default (ub 512) | Archived greedy |
| 2 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 1832.2 | — | 185.7† | llama.cpp default (ub 512) | Archived greedy |
| 4 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{539.2}$ | 1895.3 | $\color{red}{73.2}$ | 148.2 | kaiLLM Full graphs · llama.cpp default (ub 512) | Model-recommended |

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q3_K_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 1885.2 | 1974.6 | 81.8 | 82.7 | kaiLLM Full graphs · `b9e3d1a0` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | $\color{red}{578.3}$ | 1974.6 | $\color{red}{32.0}$ | 82.7 | kaiLLM Full graphs · `c6f22a6f` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 1880.0 | 1987.9 | 81.8 | 78.0 | kaiLLM Full graphs · `21259a7e` · llama.cpp default (ub 512) | Model-recommended |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 2003.7 | 1987.9 | 98.1 | 78.0 | kaiLLM Full graphs · `7417185d` · llama.cpp default (ub 512) | Model-recommended |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 1872.1 | 1971.7 | 81.8 | 82.8 | kaiLLM Full graphs · `b9e3d1a0` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{572.7}$ | 1971.7 | $\color{red}{32.0}$ | 82.8 | kaiLLM Full graphs · `c6f22a6f` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 1871.4 | 1968.7 | 81.7 | 77.9 | kaiLLM Full graphs · `21259a7e` · llama.cpp default (ub 512) | Model-recommended |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 1993.6 | 1968.7 | 98.0 | 77.9 | kaiLLM Full graphs · `7417185d` · llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 1901.9 | — | 120.6† | llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 1920.0 | — | 40.7† | llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 1903.3 | — | 134.3† | llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 1911.9 | — | 61.6† | llama.cpp default (ub 512) | Model-recommended |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 1928.8 | — | 127.0 | llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | $\color{red}{592.5}$ | 1928.7 | $\color{red}{66.3}$ | 116.3 | kaiLLM Full graphs · llama.cpp default (ub 512) | Model-recommended |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 1922.1 | — | 126.8 | llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{593.3}$ | 1919.7 | $\color{red}{66.3}$ | 115.7 | kaiLLM Full graphs · `0fad3c94` · llama.cpp default (ub 512) | Model-recommended |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 1778.8 | 1919.7 | $\color{red}{67.0}$ | 115.7 | kaiLLM Full graphs · `1d2d0305` · llama.cpp default (ub 512) | Model-recommended |
| 2 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 1845.0 | — | 40.4† | llama.cpp default (ub 512) | Model-recommended |
| 2 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 1844.0 | — | 98.1† | llama.cpp default (ub 512) | Model-recommended |
| 4 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 1900.9 | — | 137.3 | llama.cpp default (ub 512) | Model-recommended |

<a id="gpu-5090-2"></a>

## 2 × RTX 5090

<a id="gpu-5090-2-model-hy4"></a>

### Hy4 Flash

#### [kaitchup/Hy4-flash-dondon-GGUF](https://huggingface.co/kaitchup/Hy4-flash-dondon-GGUF/tree/ee58ad539c09c0b2b290a06f17c99e638a0db139) (Q2_K_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([Hy4 PR 0a054d0](https://github.com/ggml-org/llama.cpp/commit/0a054d0b02454c998e068381d15f3f6615bdd987)) | prose | — | 1443.0 | — | 20.3 | llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([Hy4 PR 0a054d0](https://github.com/ggml-org/llama.cpp/commit/0a054d0b02454c998e068381d15f3f6615bdd987)) | code | — | 1414.1 | — | 20.0 | llama.cpp default (ub 512) | Archived greedy |

<a id="gpu-pro-6000-1"></a>

## 1 × RTX PRO 6000

<a id="gpu-pro-6000-1-model-lfm"></a>

### LFM3 1.7B

#### [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) (QAD-Q4_0)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 32 | plain | prose | 65970.5 | 34098.0 | 2435.6 | 483.3 | Unrecorded | Archived greedy |
| 32 | plain | code | 62457.6 | 34256.5 | 2441.6 | 480.8 | Unrecorded | Archived greedy |

<a id="gpu-pro-6000-1-model-daisy"></a>

### DaisyRose 27B

#### [bartowski/RadixArk_DaisyRose-27B-GGUF](https://huggingface.co/bartowski/RadixArk_DaisyRose-27B-GGUF/tree/4514fec3c6573951bce8acc7f850d9eb496301c7) (IQ2_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | — | 3539.9 | — | 74.3 | Unrecorded | Archived greedy |
| 1 | plain | code | — | 3435.6 | — | 74.3 | Unrecorded | Archived greedy |

#### [kaitchup/DaisyRose-27B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/DaisyRose-27B-chimachima-kaiPTQ/tree/6c1a63358c57f5baf2730574ba418195eb7edfa8) (Q2_K_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 4285.9 | Unsupported GGUF | 96.4 | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | plain | code | 4081.2 | Unsupported GGUF | 96.3 | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | dspine7 | prose | 4314.2 | Unsupported GGUF | 122.0† | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | dspine7 | code | 4038.1 | Unsupported GGUF | 416.6† | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | dspine15 | prose | 4224.5 | Unsupported GGUF | 261.9† | Unsupported GGUF | Unrecorded | Archived greedy |
| 1 | dspine15 | code | 4217.6 | Unsupported GGUF | 245.2† | Unsupported GGUF | Unrecorded | Archived greedy |

#### [kaitchup/DaisyRose-27B-dondon-GGUF](https://huggingface.co/kaitchup/DaisyRose-27B-dondon-GGUF/tree/3592e073925dbdbc65a340fca851fc01b8d2c409) (IQ2_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 3937.0 | 3389.1 | 94.0 | 72.9 | Unrecorded | Archived greedy |
| 1 | plain | code | 3730.1 | 3388.0 | 93.8 | 72.8 | Unrecorded | Archived greedy |
| 1 | dspine7 | prose | 3894.4 | — | 286.5† | — | Unrecorded | Archived greedy |
| 1 | dspine7 | code | 3724.1 | — | 284.8† | — | Unrecorded | Archived greedy |
| 1 | dspine15 | prose | 3891.1 | — | 230.0 | — | Unrecorded | Archived greedy |
| 1 | dspine15 | code | 3837.9 | — | 219.3† | — | Unrecorded | Archived greedy |

<a id="gpu-pro-6000-1-model-qwen"></a>

### Qwen3.8 27B

#### [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9) (UD-Q2_K_XL)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | mtp5 | prose | 4315.7 | — | 269.8 | — | Unrecorded | Archived greedy |
| 1 | mtp5 | code | 4089.9 | — | 291.3 | — | Unrecorded | Archived greedy |

<a id="gpu-pro-6000-1-model-inkling"></a>

### Inkling 2 Mini

<a id="blackwell-kernels-on-main-december-1"></a>

#### Blackwell kernels (December 1)

8,192-token prompts from held-out text and 256 greedy output tokens per stream. BF16 KV, `--max-num-seqs 8` and `--max-num-batched-tokens 4096`. The “before” runs used `main` at `0f65068` on the same GPU.

| Checkpoint | Tested build | Prefill | Decode B1 | Decode B8 | Before: prefill / decode B1 / decode B8 |
| --- | --- | ---: | ---: | ---: | ---: |
| [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) (Q2_K_XS) | Merged `main` | 12955.0 | 172.8 | 595.8 | 3130.0 / 96.5 / 383.2 |
| [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) (Q2_K_S) | Pre-merge Blackwell branch | 12890.4 | 172.9 | 596.3 | 3126.1 / 96.4 / 382.4 |
| [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) (Q2_K_XXS) | Pre-merge Blackwell branch | 7150.0 | 135.2 | 508.8 | 4284.3 / 100.0 / 422.6 |
| [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) (Q2_K_XS) | Pre-merge Blackwell branch | 1087.1 | 56.2 | 206.7 | 631.3 / 36.8 / 134.7 |
| [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) (Q2_K_XXS) | Pre-merge Blackwell branch | 1642.6 | 79.7 | 284.8 | 758.0 / 39.5 / 155.5 |
| [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) (Q2_K_S) | Merged `main` | 1204.8 | 58.3 | 222.2 | 611.1 / 36.2 / 133.2 |

The merged build uses eager MoE combine. For Dondon Q2_K_S it decoded at 58.3 tok/s at batch 1, compared with 60.7 tok/s on the Blackwell branch.

**Earlier checkpoint and engine comparisons**

#### [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q2_K_XL)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 3280.5 | 2246.6 | 109.6 | 85.1 | kaiLLM Default (prefill eager, decode graphs, eager head) · `ed9235e9` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 3210.8 | 2242.7 | 109.6 | 85.1 | kaiLLM Default (prefill eager, decode graphs, eager head) · `ed9235e9` · llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | — | 2211.9 | — | 124.8† | llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | — | 2203.5 | — | 184.4† | llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | — | 2198.6 | — | 133.7 | llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | — | 2176.6 | — | 133.6 | llama.cpp default (ub 512) | Archived greedy |
| 4 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | — | 2171.3 | — | 172.0 | llama.cpp default (ub 512) | Archived greedy |
| 4 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | — | 2162.9 | — | 171.7 | llama.cpp default (ub 512) | Archived greedy |

#### [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af) (IQ4_NL)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 4807.2 | 2279.0 | 84.4 | 81.5 | kaiLLM Default (prefill eager, decode graphs, eager head) · `ffe8fc5e` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 4743.7 | 2267.6 | 84.4 | 81.5 | kaiLLM Default (prefill eager, decode graphs, eager head) · `ffe8fc5e` · llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | — | 2247.5 | — | 128.8† | llama.cpp default (ub 512) | Archived greedy |
| 1 | dspark5 ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | — | 2231.0 | — | 177.0† | llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 4875.1 | 2228.0 | 149.2 | 127.5 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `bd300e88` · llama.cpp default (ub 512) | Archived greedy |
| 2 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 4785.3 | 2209.5 | 148.2 | 127.0 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `bd300e88` · llama.cpp default (ub 512) | Archived greedy |
| 4 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | prose | 4864.9 | 2197.2 | 212.4 | 165.7 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `5ee051c5` · llama.cpp default (ub 512) | Archived greedy |
| 4 | plain ([Inkling PR e4b1cb5](https://github.com/ggml-org/llama.cpp/commit/e4b1cb5318f1ac55d148be228c6347c6a94cc4c6)) | code | 4767.0 | 2178.7 | 211.1 | 164.0 | kaiLLM Default (prefill eager, decode graphs + eager, eager head) · `5ee051c5` · llama.cpp default (ub 512) | Archived greedy |

#### [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q3_K_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain (earlier kaiLLM · deterministic Humming) | code | 4150.0 | Unsupported GGUF | 69.3 | Unsupported GGUF | Full graphs | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 5e81374) | prose | 2794.8 | Unsupported GGUF | 52.3 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 5e81374) | code | 2794.1 | Unsupported GGUF | 93.4 | Unsupported GGUF | Full graphs · 512-token prefill chunks | Model-recommended |
| 8 | plain | code | 4130.3 | Unsupported GGUF | 209.4 | Unsupported GGUF | Full graphs · `2028e6a3` | Model-recommended |
| 8 | plain | code | 4128.0 | Unsupported GGUF | 148.9 | Unsupported GGUF | Full graphs · `c6f22a6f` | Model-recommended |

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q3_K_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain (earlier kaiLLM · deterministic Humming · [llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 2055.0 | 2258.6 | 82.1 | 79.5 | kaiLLM Full graphs · `784dde45` · llama.cpp default (ub 512) | Model-recommended |
| 1 | plain (earlier kaiLLM · deterministic Humming · [llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{1997.8}$ | 2258.6 | 82.1 | 79.5 | kaiLLM Full graphs · `789a1e59` · llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM c18a38c · Inkling PR · [llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | $\color{red}{528.7}$ | 2196.0 | $\color{red}{16.7}$ | 37.7 | kaiLLM Full graphs · 512-token prefill chunks · llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM c18a38c · Inkling PR · [llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{533.8}$ | 2187.4 | $\color{red}{47.3}$ | 95.3† | kaiLLM Full graphs · 512-token prefill chunks · llama.cpp default (ub 512) | Model-recommended |
| 2 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{643.5}$ | 2217.2 | $\color{red}{30.1}$ | 120.9 | kaiLLM Full graphs · llama.cpp default (ub 512) | Model-recommended |
| 8 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{994.3}$ | 2149.9 | $\color{red}{105.8}$ | 189.6 | kaiLLM Full graphs · `98a70af8` · llama.cpp default (ub 512) | Model-recommended |
| 8 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{630.1}$ | 2149.9 | $\color{red}{88.3}$ | 189.6 | kaiLLM Full graphs · `c6f22a6f` · llama.cpp default (ub 512) | Model-recommended |
| 8 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{630.2}$ | 2149.9 | $\color{red}{106.7}$ | 189.6 | kaiLLM Full graphs · `ccf04fd4` · llama.cpp default (ub 512) | Model-recommended |
| 8 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 2066.2 | — | 64.0 | llama.cpp default (ub 512) | Model-recommended |
| 8 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 2070.1 | — | 149.5† | llama.cpp default (ub 512) | Model-recommended |

<a id="gpu-pro-6000-1-model-hy4"></a>

### Hy4 Flash

#### [Xylolabs/Hy4-flash-GGUF](https://huggingface.co/Xylolabs/Hy4-flash-GGUF/tree/cc17e8a68a84db84a367f56fd42fbd40b54b28e2) (IQ2_M-E4)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain | prose | 194.7 | — | 5.3 | — | Unrecorded | Archived greedy |
| 1 | plain ([Hy4 PR 0a054d0](https://github.com/ggml-org/llama.cpp/commit/0a054d0b02454c998e068381d15f3f6615bdd987)) | prose | — | 1702.5 | — | 41.9 | llama.cpp default (ub 512) | Archived greedy |
| 1 | plain | code | 195.9 | — | 5.4 | — | Unrecorded | Archived greedy |
| 1 | plain ([Hy4 PR 0a054d0](https://github.com/ggml-org/llama.cpp/commit/0a054d0b02454c998e068381d15f3f6615bdd987)) | code | — | 1711.5 | — | 42.1 | llama.cpp default (ub 512) | Archived greedy |

#### [kaitchup/Hy4-flash-dondon-GGUF](https://huggingface.co/kaitchup/Hy4-flash-dondon-GGUF/tree/ee58ad539c09c0b2b290a06f17c99e638a0db139) (Q2_K_M)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([Hy4 PR 0a054d0](https://github.com/ggml-org/llama.cpp/commit/0a054d0b02454c998e068381d15f3f6615bdd987)) | code | — | 2071.3 | — | 49.7 | llama.cpp default (ub 512) | Model-recommended |

<a id="gpu-pro-6000-1-model-qwen4"></a>

### Qwen4-35B-A3B

#### Blackwell `sm_120` throughput, native MTP `K=3`, and agentic serving (December 5)

Measured on a single 96 GiB NVIDIA RTX PRO 6000 Blackwell (`sm_120`) in kaiLLM with an exact BF16 KV cache, CUDA graphs, and host-mapped `engram-BF16` (`40.96 GB` host RAM, **`0 MiB` VRAM** via CUDA UVA; `engram-IQ4_NL` at `11.52 GB` host RAM is a drop-in lower-RAM alternative with `+0.0017` held-out KL@10 on `chimachima Q3_K_S`). Chimachima checkpoints use `itq-moe` routed experts with BF16 dense MLP compensators and fused Blackwell SwiGLU ITQ kernels; Dondon and Unsloth checkpoints use stock GGML kernels.

**Throughput sweep — Plain vs. MTP `K=3` (aggregate tok/s, BF16 KV, `engram-BF16` at 0 MiB VRAM)**

| Checkpoint (Layers 0–39 GB)¹ | `PP8192` Prefill | B1 Plain² | B1 MTP `K=3`³ (Speedup) | B8 Plain² | B8 MTP `K=3`³ (Speedup) | B32 Plain / MTP² | B64 Plain / MTP² | Model + MTP Load VRAM⁴ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [kaiPTQ `IQ2_XXS`](https://huggingface.co/kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ) (7.98 GB) | 19,906 | 170.5 | **230.3** (1.35×) | 679.7 | **746.5** (1.10×) | 1,429.2 / 1,020.3 | **2,155.6** / 1,478.5 | 10.63 GiB |
| [kaiPTQ `IQ2_XS`](https://huggingface.co/kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ) (9.98 GB) | **20,194** | 161.5 | **209.2** (1.30×) | 663.7 | **733.9** (1.11×) | **1,436.1** / 874.2 | **2,101.3** / 1,692.7 | 12.49 GiB |
| [kaiPTQ `Q2_K_S`](https://huggingface.co/kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ) (11.98 GB) | 19,751 | 159.1 | **208.2** (1.31×) | 643.3 | **679.0** (1.06×) | 1,338.5 / 872.6 | **2,041.7** / 1,635.1 | 14.33 GiB |
| [kaiPTQ `Q3_K_S`](https://huggingface.co/kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ) (15.98 GB) | 19,802 | 167.4 | **216.2** (1.29×) | 648.7 | **667.1** (1.03×) | 1,315.1 / 986.3 | **2,001.5** / 1,624.1 | 18.09 GiB |
| [Dondon `IQ2_XXS`](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) (7.99 GB) | 17,586 | 189.9 | **239.5** (1.26×) | 664.3 | 649.4 (0.98×) | 1,331.1 / 894.0 | 1,718.6 / 1,527.7 | — |
| [Dondon `IQ2_XS`](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) (9.98 GB) | 17,638 | 184.6 | **235.0** (1.27×) | 704.8 | 651.7 (0.92×) | 1,297.3 / 1,006.7 | 1,665.0 / 1,573.4 | 12.23 GiB |
| [Dondon `Q2_K_S`](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) (11.98 GB) | 17,686 | 179.8 | **219.5** (1.22×) | 676.0 | 649.0 (0.96×) | 1,309.3 / 968.0 | 1,738.5 / 1,595.0 | 14.17 GiB |
| [Dondon `Q3_K_S`](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) (15.98 GB) | 17,649 | 177.5 | **218.2** (1.23×) | 669.1 | 652.7 (0.98×) | 1,277.7 / 1,032.4 | 1,682.5 / 1,649.7 | 18.02 GiB |
| [Unsloth `UD-IQ1_S`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (9.27 / 9.75 GB*) | 17,695 | **192.6** | **240.9** (1.25×) | **741.2** | 669.9 (0.90×) | 1,359.4 / 1,118.6 | 1,706.6 / 1,492.3 | — |
| [Unsloth `UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (11.39 / 11.88 GB*) | 17,688 | 189.3 | **234.5** (1.24×) | 707.5 | 707.9 (1.00×) | 1,348.1 / 1,030.4 | 1,755.2 / 1,668.7 | — |
| [Unsloth `UD-Q2_K_XL`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (15.67 / 16.16 GB*) | 17,801 | 187.3 | **230.1** (1.23×) | 696.2 | 647.1 (0.93×) | 1,274.5 / 1,010.1 | 1,670.9 / 1,456.1 | — |
| [Unsloth `UD-Q4_K_XL`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (24.13 / 24.72 GB*) | 17,475 | 173.0 | **227.4** (1.31×) | 666.4 | 596.1 (0.89×) | 1,176.7 / 962.2 | 1,658.8 / 1,531.2 | — |
| `Qwen4-35B-A3B` BF16 (70.13 GB) | 17,169 | 133.1 | **170.6** (1.28×) | 526.7 | **545.4** (1.04×) | 1,149.1 / 968.9 | — / — | — |

¹ Checkpoint sizes exclude the external host-mapped Engram table (`engram-BF16` 40.96 GB / `engram-IQ4_NL` 11.52 GB) and standalone MTP drafter. `*` Unsloth shard-1 raw sizes include `0.49–0.59 GB` of embedded `blk.40.*` MTP weights.

² Plain `B1 / B8 / B32 / B64`, MTP `B32 / B64`, and `PP8192` prefill (8,192 prompt tokens → 1 output token, median of 3 runs) use `--max-model-len 16384`, ~128-token technical prompts, and 256 output tokens/request (`temperature=0.7, top_p=0.95, top_k=20`). On that same 256-token sampled prompt, MTP `K=3` reached `175.7–213.4 tok/s` (`B1`) / `531.3–727.5` (`B8`) on Chimachima and `203.0–225.9` (`B1`) / `626.3–689.3` (`B8`) on Dondon. At `B=32/64`, plain decoding is faster than MTP; Chimachima scales `+18%–26%` higher at `B=64` (`2,001.5–2,155.6` vs `1,665.0–1,738.5 tok/s`) and `+12%` faster on `PP8192` prefill (`19.8–20.2k` vs `~17.6k tok/s`).

³ `B1` and `B8` MTP `K=3` rates use the deterministic 8-prompt × 512-token (`4,096` generated tokens, greedy `temperature=0.0`, `max_model_len=8192`) multi-domain suite with Qwen4's standalone BF16 MTP draft head (`num_speculative_tokens=3`). Both `chimachima` and `dondon` repositories also ship `mtp-Qwen4-35B-A3B-Q8_0.gguf` (`2.01 GB`) for `llama.cpp --spec-type draft-mtp`; kaiLLM uses either an embedded GGUF MTP head (as on RTX 3090 above) or the standalone BF16 MTP draft head.

⁴ Resident GPU weight memory reported by vLLM at startup (`Model loading took ...`) with the standalone BF16 MTP draft head loaded alongside the checkpoint (`max_model_len=65536`, `gpu_memory_utilization=0.85`), leaving `56.33–64.31 GiB` for BF16 KV cache (`1.82M–2.08M` KV tokens; `27.8×–31.8×` concurrency at 65k).

**Native MTP `K=3` draft acceptance (`8 × 512 = 4,096` greedy tokens, BF16 MTP draft) & multimodal vision check**

| Checkpoint | B1 MTP (tok/s) | B1 Accept % | B1 Mean tok/step | B8 MTP (tok/s) | B8 Accept % | B8 Mean tok/step | Vision (`mmproj-BF16`)⁵ |
|---|---:|---:|---:|---:|---:|---:|:---:|
| kaiPTQ `IQ2_XXS` | 230.3 | 46.01% | 2.380 | **746.5** | 46.37% | 2.391 | PASS |
| kaiPTQ `IQ2_XS` | 209.2 | 45.30% | 2.359 | 733.9 | 45.46% | 2.364 | PASS |
| kaiPTQ `Q2_K_S` | 208.2 | 46.57% | 2.397 | 679.0 | 45.01% | 2.350 | PASS |
| kaiPTQ `Q3_K_S` | 216.2 | **47.37%** | **2.421** | 667.1 | 47.11% | 2.413 | PASS |
| Dondon `IQ2_XXS` | 239.5 | 44.79% | 2.344 | 649.4 | 42.56% | 2.277 | PASS |
| Dondon `IQ2_XS` | 235.0 | 45.21% | 2.356 | 651.7 | 45.00% | 2.350 | PASS |
| Dondon `Q2_K_S` | 219.5 | 45.76% | 2.373 | 649.0 | 45.01% | 2.350 | PASS |
| Dondon `Q3_K_S` | 218.2 | 45.08% | 2.352 | 652.7 | 46.86% | 2.406 | PASS |
| Unsloth `UD-IQ1_S` | **240.9** | 44.00% | 2.320 | 669.9 | 42.83% | 2.285 | — |
| Unsloth `UD-IQ2_XXS` | 234.5 | 45.39% | 2.362 | 707.9 | 46.92% | 2.408 | — |
| Unsloth `UD-Q2_K_XL` | 230.1 | 45.96% | 2.379 | 647.1 | 45.73% | 2.372 | — |
| Unsloth `UD-Q4_K_XL` | 227.4 | 45.55% | 2.366 | 596.1 | 45.86% | 2.376 | — |
| `Qwen4-35B-A3B` BF16 | 170.6 | 45.41% | 2.362 | 545.4 | **47.15%** | **2.414** | PASS |

⁵ End-to-end multimodal verification (shape recognition, synthetic OCR, and bar-chart reading) using untouched `Qwen4-35B-A3B-mmproj-BF16.gguf` (`0.90 GB`).

**Sustained agentic multi-turn throughput — 64 interactive 3D voxel worlds (8 worlds/checkpoint, `engram-BF16` + BF16 MTP `K=3`, `max_model_len=65536`, `thinking=high`, `T=1.0, top_p=0.95, top_k=20`, prefix caching on)**

| Checkpoint | Worlds Built | Total Output Tokens | Total LLM Time | Avg LLM Speed (tok/s) | Per-World Speed Range |
|---|:---:|---:|---:|---:|---:|
| kaiPTQ `IQ2_XXS` | 8/8 | 155,128 | 708.6 s | 218.9 | 210.7–231.8 |
| kaiPTQ `IQ2_XS` | 8/8 | 129,687 | 638.8 s | 203.0 | 194.7–214.2 |
| kaiPTQ `Q2_K_S` | 8/8 | 164,755 | 837.3 s | 196.8 | 189.0–217.1 |
| kaiPTQ `Q3_K_S` | 8/8 | 125,849 | 628.4 s | 200.3 | 187.4–216.9 |
| Dondon `IQ2_XXS` | 2/8 | 362,004 | 1,707.0 s | 212.1 | 206.0–219.6 |
| Dondon `IQ2_XS` | 6/8 | 223,453 | 1,017.6 s | **219.6** | 205.6–237.9 |
| Dondon `Q2_K_S` | 8/8 | 144,411 | 669.6 s | 215.7 | 208.1–235.1 |
| Dondon `Q3_K_S` | 8/8 | 167,458 | 815.4 s | 205.4 | 198.6–233.2 |

<a id="gpu-pro-6000-1-qwen4-actquant"></a>

#### Dynamic activation quantization (`--plan balanced|fast`, `--act`, exact BF16 KV) — 8k / 64k validation (December 14)

Measured end-to-end over HTTP on 1× RTX PRO 6000 Blackwell (`sm_120`, `max_model_len=262144`, **exact BF16 KV cache only — zero KV quantization**, `engram-BF16` at `0 MiB` VRAM, `--no-enable-prefix-caching`, `8,192`-token non-repeating Python stdlib code prompts). `--plan balanced` enables fused 8-bit MoE (`i8_row` for Dondon / `int8_row` + `DECODE_ROWS=1536` for Chimachima / `i8_moe` for Dokidoki), post-RMSNorm FP8 dense (`prenorm`, `M>=256`, `sm_89+`, auto-skipped on Ampere), and lossless standalone MTP draft quantization (`u4_fp8` linear/`lm_head` + FP8/INT8 MTP routed experts — `0.0000 KL` via exact target verification, freeing `1.90 GB` BF16 draft weights).

**Official 8,192-input → 8,192 / 65,536-output sweep — Plain vs. MTP `K=3` (aggregate tok/s, exact BF16 KV)⁶**

| Checkpoint | Mode | `PP8k` Prefill | `8k` B1 | `8k` B8 | `8k` B32 | `64k` B1 Decode | Fidelity (`hc2` / `voxel` KL@10)⁷ |
|---|---|---:|---:|---:|---:|---:|---|
| Dondon `Q3_K_S` (16 GB) | Plain exact | 11,432.6 | 163.8 | 758.7 | 1,356.9 | 171.5 | `0.0928` / `0.0425` |
| Dondon `Q3_K_S` (16 GB) | Plain `--plan balanced` | **13,497.9** (+18.1%) | **165.0** (+0.7%) | **773.6** (+2.0%) | **1,382.0** (+1.9%) | **171.8** (+0.1%) | `0.0958` / `0.0434` (+0.0009) |
| Dondon `Q3_K_S` (16 GB) | MTP `K=3` exact | 11,168.0 | 413.9 | 1,345.9 | 2,333.3 | 440.7 | exact target |
| Dondon `Q3_K_S` (16 GB) | MTP `K=3` `--plan balanced` | **13,084.5** (+17.2%) | **445.6** (+7.7%) | **1,415.8** (+5.2%) | **3,035.8** (+30.1%) | **476.9** (+8.2%) | `0.0000` MTP KL (lossless) |
| Dondon `IQ2_XXS` (8 GB) | Plain exact | 14,883.9 | 173.3 | 809.7 | 1,513.5 | 179.4 | — |
| Dondon `IQ2_XXS` (8 GB) | Plain `--plan balanced` | **18,444.2** (+23.9%) | 166.3 (-4.0%) | 798.2 (-1.4%) | **1,538.0** (+1.6%) | 170.3 (-5.1%) | — |
| Dondon `IQ2_XXS` (8 GB) | MTP `K=3` exact | 13,865.1 | 432.4 | 1,509.9 | 2,569.9 | 460.5 | exact target |
| Dondon `IQ2_XXS` (8 GB) | MTP `K=3` `--plan balanced` | **18,251.4** (+31.6%) | **457.0** (+5.7%) | **1,567.7** (+3.8%) | **3,441.4** (+33.9%) | **476.9** (+3.6%) | `0.0000` MTP KL (lossless) |
| Chimachima `Q3_K_S` (16 GB) | Plain exact | 12,237.5 | 153.3 | 741.4 | 1,666.1 | 155.2 | `0.0750` / `0.0365` |
| Chimachima `Q3_K_S` (16 GB) | Plain `--plan balanced` | **12,885.2** (+5.3%) | 153.2 (-0.1%) | **741.6** (+0.0%) | **1,681.2** (+0.9%) | **155.4** (+0.2%) | `0.0774` (+0.0023) |
| Chimachima `Q3_K_S` (16 GB) | MTP `K=3` exact | 11,891.6 | 377.0 | 1,618.4 | 1,764.9 | 396.6 | exact target |
| Chimachima `Q3_K_S` (16 GB) | MTP `K=3` `--plan balanced` | **12,672.2** (+6.6%) | **393.9** (+4.5%) | **1,683.0** (+4.0%) | **2,714.9** (+53.8%) | **425.2** (+7.2%) | `-710 MiB` VRAM, lossless MTP |
| Chimachima `IQ2_XXS` (8 GB) | Plain exact | 13,295.0 | 153.2 | 789.3 | 1,662.6 | 154.5 | — |
| Chimachima `IQ2_XXS` (8 GB) | Plain `--plan balanced` | **14,277.8** (+7.4%) | **153.3** (+0.1%) | **791.5** (+0.3%) | **1,676.8** (+0.9%) | **154.9** (+0.3%) | — |
| Chimachima `IQ2_XXS` (8 GB) | MTP `K=3` exact | 12,885.2 | 392.0 | 1,630.2 | 1,932.6 | 405.8 | exact target |
| Chimachima `IQ2_XXS` (8 GB) | MTP `K=3` `--plan balanced` | **13,671.1** (+6.1%) | **407.5** (+4.0%) | **1,678.2** (+2.9%) | **2,509.2** (+29.8%) | **425.0** (+4.7%) | lossless MTP |
| Dokidoki `24 GB` (Humming) | Plain exact (WNA16) | 21,100.8 | 179.0 | 1,020.0 | 2,564.3 | 180.8 | baseline |
| Dokidoki `24 GB` (Humming) | Plain `--act i8_moe` | **21,657.9** (+2.6%) | 178.0 (-0.6%) | 1,014.7 (-0.5%) | **2,611.0** (+1.8%) | 179.6 (-0.7%) | MoE-only INT8 (`-0.01` pp EAR) |

**Realistic natural-EOS chat `8,192-in / 8,192-out` — MTP `K=3` (`T=1.0, top_p=0.95, top_k=20`, exact BF16 KV, matched `mtp_len ≈ 2.24–2.36`)**

| Checkpoint | Mode | `PP8k` Prefill | `8k` B1 (`mtp_len`) | `8k` B8 (`mtp_len`) | `8k` B32 (`mtp_len`) | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| Dondon `Q3_K_S` (16 GB) | MTP `K=3` exact | 11,198.5 | 227.0 (`2.165`) | 777.8 (`2.310`) | 1,091.9 (`2.344`) | 89,419 MiB |
| Dondon `Q3_K_S` (16 GB) | MTP `K=3` `--plan balanced` | **13,001.6** (+16.1%) | **251.0** (+10.6%, `2.239`) | **798.7** (+2.7%, `2.304`) | **1,500.9** (+37.4%, `2.331`) | 89,483 MiB |
| Chimachima `Q3_K_S` (16 GB) | MTP `K=3` exact | 11,860.6 | 221.3 (`2.395`) | 851.5 (`2.375`) | 983.8 (`2.361`) | 89,779 MiB |
| Chimachima `Q3_K_S` (16 GB) | MTP `K=3` `--plan balanced` | **12,782.8** (+7.8%) | **234.8** (+6.1%, `2.326`) | **871.8** (+2.4%, `2.348`) | **1,521.2** (+54.6%, `2.361`) | **89,069 MiB** (-710 MiB) |

⁶ Forced-length `/v1/completions` (`ignore_eos=True`) drives `mtp_mean_len=4.0` identically across exact and `--plan balanced` runs (measuring steady-state step throughput at 8k and 64k lengths); the realistic `/v1/chat/completions` table below confirms even larger end-to-end gains at natural reasoning acceptance (`mtp_mean_len=2.24–2.36`). Plain `B=1`/`B=8` decode on 3B-active MoE is weight-bandwidth-bound (roofline-limited), so activation quantization primarily accelerates compute-bound prefill (`+5%–32%`) and batched MTP verification (`+30%–55%`), while lossless MTP draft quantization lifts `B=1`/`64k` MTP decode (`+4%–11%`).

⁷ Teacher-forced `hc2` / `voxel-dev` KL@10 with exact BF16 KV. Restricting dense FP8 to smooth post-RMSNorm projections (`prenorm`: `qkv_proj`, `in_proj_qkvz`, `gate_up_proj`) eliminates `75%–80%` of dense FP8 KL error (`+0.0009` KL vs `+0.0040` for all-dense FP8) while keeping `98%` of peak prefill throughput.

<a id="gpu-pro-6000-4"></a>

## 4 × RTX PRO 6000

<a id="gpu-pro-6000-4-model-deepseek41"></a>

### DeepSeek-V4.1-Flash-1214

#### Unsloth `UD-IQ1_S` TP4 serving (December 17)

Measured on `4 × RTX PRO 6000 Blackwell` (`--tensor-parallel-size 4`, `393K` context, CPU-pinned BF16 `token_embd`, native shard-5 host-mmap `IQ4_NL` Engram) with **prefix caching off and `--max-num-batched-tokens 2048`** (`2f0baa6` defaults; separate from the newer `e49919c` serving defaults of `--enable-prefix-caching` and `--max-num-batched-tokens 8192`).

| Workload | Concurrency | kaiLLM | llama-server | Notes |
|---|---:|---:|---:|---|
| Short-prompt sweep (`256`-tok cap) | `c=1` | **71.5 tok/s** | — | single-stream decode |
| Short-prompt sweep (`256`-tok cap) | `c=16` | **358.9 agg tok/s** | — | batched decode |
| Short-prompt sweep (`256`-tok cap) | `c=32` | **498.8 agg tok/s** | — | batched decode |
| Short-prompt sweep (`256`-tok cap) | `c=64` | **725.3 agg tok/s** | — | batched decode |
| Same-suite `agentic_proxy` (`34` items) | `c=32` | **214.5 tok/s** (`34,788` tok / `162.2 s`) | 117.8 tok/s (`33,895` tok / `287.8 s`) | **`1.82×` aggregate gen-tok/s** (`1.77×` wall-time speedup: `162.2 s` vs `287.8 s`) |
| `scicode` (`20` parents / `84` subtasks) | `c=20` | **299.1 tok/s** sustained | — | `564,697` gen tok in `31m28s` (incl. grading) |

<a id="gpu-dgx-spark-1"></a>

## 1 × DGX Spark

<a id="gpu-dgx-spark-1-model-inkling"></a>

### Inkling 2 Mini

<a id="gpu-dgx-spark-1-inkling-dec3"></a>

#### GB10 exact, B=64 high-batch, 3-level `--trust-me-bro`, and DSpark kernels (December 3)

Prose and Coding on NVIDIA GB10 (`sm_121`, 48 SMs, 24 MiB L2, ~273 GB/s unified LPDDR5X, 121 GiB RAM) with an **exact BF16 KV cache** across every track and `--trust-me-bro` level (`1`, `2`, `3`), zero OOMs, and zero KV-exhaustion queuing. All seven Track 1 checkpoints—including 22 GB `UD-Q8_K_XL`—serve 64 concurrent 8k sequences on exact BF16 KV40 (`max_run=64`, `67.6%–68.6%` KV).

**Track 1 exact & Track 2 (`--trust-me-bro 1|2|3`) — 8,192-token & 57,344-token prompts (Prose / Coding tok/s)**

| Checkpoint | Mode | Prefill (P / C) | 8k B1 (P / C) | 8k B4 (P / C) | 8k B16 (P / C) | 8k B32 (P / C) | 8k B64¹ (P / C) | 57k B1 (P / C) | 57k B4 (P / C) | Peak RAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [kaiPTQ `Q2_K_XXS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) | Stock `1b8e1f3` exact | 729.4 / 733.3 | 40.0 / 40.8 | 95.1 / 97.3 | — | — | — | 31.7 / 32.5 | — | — |
| **kaiPTQ `Q2_K_XXS`** | **Dec 3 exact** | **2,295.7 / 2,289.7** | **53.7 / 54.9** | **111.2 / 111.2** | **198.3 / 201.3** | **259.3 / 260.7** | **377.2 / 380.9** | **39.5 / 40.6** | **67.8 / 68.6** | 61.7 GiB |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro 1` | 2,350.1 / 2,354.7 | 65.4 / 67.3 | 131.8 / 136.6 | 226.9 / 228.0 | 292.9 / 296.2 | 434.7 / 438.1 | 63.7 / 65.8 | 135.8 / 139.4 | 63.5 GiB |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro 2` | 2,169.5 / 2,164.6 | 74.6 / 76.6 | 161.3 / 167.3 | 281.8 / 283.5 | 370.2 / 372.6 | 550.4 / 555.4 | 72.8 / 75.5 | 164.6 / 168.8 | 63.2 GiB |
| kaiPTQ `Q2_K_XXS` | `--trust-me-bro 3` | 2,226.2 / 2,214.6 | 78.5 / 80.3 | 176.9 / 184.7 | 311.3 / 312.9 | **409.6 / 410.2** | **615.1 / 617.5** | 77.1 / 78.6 | **178.7 / 183.3** | 63.1 GiB |
| [kaiPTQ `Q2_K_XS`](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) | Dec 3 exact | 2,275.6 / 2,268.1 | 54.1 / 55.5 | 105.0 / 109.8 | 189.7 / 190.1 | 248.1 / 250.3 | 363.5 / 365.8 | 39.6 / 40.5 | 66.4 / 67.1 | 62.6 GiB |
| [Dondon `Q2_K_XXS`](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) | Stock `1b8e1f3` exact | 166.6 / 166.3 | 18.1 / 18.1 | — | — | — | — | — | — | — |
| **Dondon `Q2_K_XXS`** | **Dec 3 exact** | **1,794.8 / 1,782.6** | **58.2 / 58.1** | 108.7 / 107.9 | 159.5 / 156.3 | 203.2 / 198.4 | 292.5 / 290.8 | 42.2 / 42.2 | 67.1 / 67.0 | 60.6 GiB |
| Dondon `Q2_K_XXS` | `--trust-me-bro 1` | 2,337.1 / 2,328.4 | 67.5 / 67.5 | 123.9 / 123.9 | 174.5 / 172.1 | 222.0 / 219.8 | — | 66.3 / 65.9 | 128.9 / 128.8 | 53.5 GiB |
| Dondon `Q2_K_XXS` | `--trust-me-bro 2` | 2,200.7 / 2,184.1 | 79.8 / 79.9 | 158.7 / 158.7 | 228.1 / 223.1 | 289.7 / 282.7 | — | 78.2 / 77.6 | 162.5 / 162.4 | 53.2 GiB |
| Dondon `Q2_K_XXS` | `--trust-me-bro 3` | 2,273.9 / 2,241.8 | **84.0 / 84.2** | 176.6 / 176.7 | 256.6 / 251.3 | 327.8 / 322.0 | — | **82.6 / 82.0** | 179.4 / 179.5 | 53.4 GiB |
| [Unsloth `UD-IQ1_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) | Dec 3 exact | 1,784.4 / 1,782.7 | 54.1 / 54.1 | 102.8 / 102.4 | 152.8 / 148.8 | 195.1 / 192.6 | 282.0 / 280.0 | 39.5 / 40.0 | 64.9 / 64.6 | 62.2 GiB |
| [Unsloth `UD-Q2_K_XL`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) | Dec 3 exact | 1,777.8 / 1,722.2 | 54.2 / 54.0 | 98.9 / 98.5 | 148.4 / 145.5 | 190.2 / 187.3 | 273.8 / 271.8 | 40.0 / 40.0 | 61.8 / 63.4 | 63.4 GiB |
| [Unsloth `UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) | Stock `1b8e1f3` exact | 611.9 / 613.3 | 33.3 / 33.3 | — | — | — | — | — | — | — |
| **Unsloth `UD-Q4_K_M`** | **Dec 3 exact** | **1,750.9 / 1,738.7** | **43.2 / 43.2** | 73.7 / 73.3 | 133.1 / 130.3 | 172.2 / 169.8 | 251.2 / 249.7 | 33.8 / 33.5 | 53.5 / 53.0 | 69.4 GiB |
| Unsloth `UD-Q4_K_M` | `--trust-me-bro 1` | 2,244.1 / 2,233.4 | 51.1 / 51.0 | 82.8 / 82.0 | 147.0 / 143.5 | 188.8 / 185.9 | — | 50.2 / 50.5 | 88.1 / 87.8 | 62.6 GiB |
| Unsloth `UD-Q4_K_M` | `--trust-me-bro 2` | 2,116.2 / 2,084.3 | 63.6 / 63.7 | 109.4 / 108.6 | 188.5 / 178.9 | 244.0 / 236.6 | — | 62.8 / 62.4 | 116.1 / 114.9 | 62.5 GiB |
| Unsloth `UD-Q4_K_M` | `--trust-me-bro 3` | 2,192.0 / 2,155.1 | 68.9 / 68.7 | 122.7 / 124.0 | 212.8 / 205.6 | 276.4 / 265.0 | — | 67.9 / 68.0 | 130.7 / 130.7 | 62.3 GiB |
| [Unsloth `UD-Q8_K_XL`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (22 GB) | Dec 3 exact | 1,727.3 / 1,717.9 | 27.9 / 27.8 | 62.0 / 60.9 | 119.5 / 115.1 | 159.7 / 156.5 | **238.8 / 235.4** | 23.5 / 23.6 | 46.7 / 46.5 | 75.2 GiB |

¹ All `B64` runs reached `Running: 64, Waiting: 0` at `67.0%–68.6%` exact BF16 KV40 (`805k` KV tokens). Under the `decode_tokens=160` streaming benchmark formula, 128 prefill chunks (`mbt=4096`) overlap early decode steps before `t0 = max(first_ts)`; steady-state `Running: 64` server-log decode on `kaiPTQ Q2_K_XXS` exact is `~241–290 tok/s`.

**Track 3 lossless `--dspark` & Track 2+3 anti-looping lossy spec (Prose / Coding, sampled `s` / greedy `g`)**

| Checkpoint | Mode | Prefill (P / C) | Prose B1 s / g | Prose B4 s / g | Prose 57k s / g | Code B1 s / g (`ml`) | Code B4 s / g | Code 57k s / g |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| kaiPTQ `Q2_K_XS` | Stock `1b8e1f3` `--dspark K=5` | 569.4 / 568.6 | 27.9 / 31.7 | — | — | 57.6 / 78.9 | — | — |
| **kaiPTQ `Q2_K_XS`** | **Dec 3 lossless `--dspark K=5`** | **2,271.0 / 2,259.3** | 37.5 / 37.2 | 77.8 / 97.9 | 33.3 / 40.8 | **96.7** (`4.06`) / **113.7** (`4.78`) | 147.5 / 177.2 | 87.6 / 89.6 |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro 2 --dspark K=5` | 2,162.5 / 2,137.1 | 52.6 / 47.9 | 109.1 / 102.7 | 51.5 / 49.9 | 118.3 (`3.82`) / 113.1 (`3.69`) | 192.6 / 162.8 | 99.0 / 74.2 |
| kaiPTQ `Q2_K_XS` | `--trust-me-bro 3 --dspark K=6` | 2,216.3 / 2,210.1 | **60.2** / 49.0 | **135.7** / 103.4 | **66.4** / 49.3 | **187.7** (`6.16`) / 142.3 (`4.66`) | **215.9** / 179.7 | **117.9** / 84.1 |
| Unsloth `UD-Q4_K_M` | Dec 3 lossless `--dspark K=5` | 1,698.9 / 1,697.6 | 24.1 / 25.7 | 52.3 / 62.1 | 26.2 / 24.9 | 62.5 (`4.43`) / 67.2 (`4.66`) | 86.5 / 123.0 | 49.0 / 57.9 |
| Unsloth `UD-Q4_K_M` | `--trust-me-bro 2 --dspark K=5` | 2,090.5 / 2,060.3 | 37.9 / 36.3 | 78.2 / 73.7 | 34.5 / 31.0 | 81.7 (`4.00`) / 83.2 (`4.06`) | 139.4 / 107.1 | 75.1 / 60.2 |
| Unsloth `UD-Q4_K_M` | `--trust-me-bro 3 --dspark K=6` | 2,178.4 / 2,151.2 | 43.1 / 34.7 | 83.2 / 73.8 | 42.7 / 33.4 | 89.3 (`4.33`) / 81.5 (`3.92`) | 149.5 / 117.4 | 79.1 / 68.4 |

**Full 65,536-token generation, exactness & quality (exact BF16 KV32, 0 OOM):**
- Full 65,536-token prose (`4,096`-tok prompt, temperature 1.0, `ignore_eos`): `kaiPTQ Q2_K_XXS` Exact **`45.4 tok/s`** (`65,820` tok, `rep8_late=0.0`); `kaiPTQ Q2_K_XS` `--trust-me-bro 3 --dspark K=6` **`61.4 tok/s`** (`66,483` tok, `ml=2.13`, `rep8_late=0.0`).
- 16,376 pos/domain exact PPL vs stock `main`: `kaiPTQ Q2_K_XXS` Prose `+0.094%` (`7.34248 → 7.34937`) / Coding `-0.005%` (`2.06415 → 2.06404`); `UD-Q4_K_M` vs stock `sm_121` Prose `-0.062%` (`6.99686 → 6.99252`) / Coding `+0.005%` (`1.98796 → 1.98805`) (vs `BLACKWELL_FAST=0` `+0.014% / +0.035%`).
- Quality evals (`8×` configs across Exact, L1, L2, L3, L2 `K=5`, L3 `K=6`): `0/4` sampled loops on every config (`uniq4_ratio = 0.818–1.000`, `max16_rep <= 2`); L2 `K=5` `2/2` sampled AST & `2/3` 57k code needle; L3 `K=6` `2/2` greedy AST & `3/3` 57k code needle.

**Earlier checkpoint and engine comparisons**

#### [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q2_K_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain (deterministic kaiLLM 7871156) | code | 563.1 | Unsupported GGUF | 32.9 | Unsupported GGUF | Full graphs | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 7871156) | prose | 549.2 | Unsupported GGUF | 30.0 | Unsupported GGUF | Full graphs | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM 7871156) | code | 556.1 | Unsupported GGUF | 40.6† | Unsupported GGUF | Full graphs | Model-recommended |

#### [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q3_K_S)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain (deterministic kaiLLM f1e1514) | code | 715.7 | Unsupported GGUF | 33.2 | Unsupported GGUF | Full graphs | Model-recommended |
| 1 | dspark3 | prose | 698.6 | Unsupported GGUF | 45.1 | Unsupported GGUF | Full graphs | Model-recommended |
| 1 | dspark3 | code | 699.6 | Unsupported GGUF | 43.7 | Unsupported GGUF | Full graphs | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM e1ef426) | prose | 696.5 | Unsupported GGUF | 20.3 | Unsupported GGUF | Full graphs · `e1ef426d` | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM f1e1514) | prose | 698.2 | Unsupported GGUF | 20.3 | Unsupported GGUF | Full graphs · `f1e15143` | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM e1ef426) | code | 697.6 | Unsupported GGUF | 49.4 | Unsupported GGUF | Full graphs · `e1ef426d` | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM f1e1514) | code | 699.6 | Unsupported GGUF | 49.3† | Unsupported GGUF | Full graphs · `f1e15143` | Model-recommended |

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q2_K_XS)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 649.7 | 495.7 | 33.5 | 35.0 | kaiLLM Default (prefill eager, decode graphs, eager head) · `47daa6ef` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 648.6 | 495.7 | 36.2 | 35.0 | kaiLLM Default (prefill eager, decode graphs, eager head) · `c1db9916` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | 647.0 | 494.7 | 36.2 | 33.8 | kaiLLM Default (prefill eager, decode graphs, eager head) · `c1db9916` · llama.cpp default (ub 512) | Model-recommended |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 639.5 | 493.1 | 33.6 | 34.9 | kaiLLM Default (prefill eager, decode graphs, eager head) · `47daa6ef` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 640.5 | 493.1 | 36.2 | 34.9 | kaiLLM Default (prefill eager, decode graphs, eager head) · `c1db9916` · llama.cpp default (ub 512) | Archived greedy |
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | 641.3 | 493.3 | 36.1 | 34.1 | kaiLLM Default (prefill eager, decode graphs, eager head) · `c1db9916` · llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 488.2 | — | 14.5† | llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM be9d799 · Inkling PR · [llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | $\color{red}{152.6}$ | 489.5 | $\color{red}{7.0}$ | 10.9 | kaiLLM Full graphs · llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 487.2 | — | 38.2† | llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 (deterministic kaiLLM be9d799 · Inkling PR · [llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{153.7}$ | 490.1 | 21.9 | 12.2 | kaiLLM Full graphs · llama.cpp default (ub 512) | Model-recommended |

#### [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q3_K_S)

| Batch | Mode | Domain | kaiLLM prefill | llama.cpp prefill | kaiLLM decode | llama.cpp decode | GPU execution | Sampling |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | plain ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | $\color{red}{141.3}$ | 489.7 | $\color{red}{17.5}$ | 32.1 | kaiLLM Full graphs · llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | prose | — | 485.5 | — | 10.0 | llama.cpp default (ub 512) | Model-recommended |
| 1 | dspark5 ([llama.cpp b5ed9f2](https://github.com/unslothai/llama.cpp/commit/b5ed9f2845358124d1cbce91f475011047515e74)) | code | — | 486.0 | — | 9.7† | llama.cpp default (ub 512) | Model-recommended |

## Earlier checkpoint and GPU measurements

| Scope | Checkpoint | GPU | Engine | Batch | Mode | Domain | Prefill | Decode | GPU execution | Sampling |
|---|---|---|---|---:|---|---|---:|---:|---|---|
| Earlier checkpoint | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/45fd08764f2b0bf16b03a5483a80e5c7aaec8772) (UD-Q2_K_XL) | 1 × RTX 5080 | kaiLLM | 1 | plain | code | 317.9 | 27.2 | Decode-only capture | Archived greedy |
| Earlier checkpoint | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/45fd08764f2b0bf16b03a5483a80e5c7aaec8772) (UD-Q2_K_XL) | 1 × RTX 5080 | kaiLLM | 1 | plain | prose | 318.0 | 27.2 | Decode-only capture | Archived greedy |
| Retired GPU | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) (QAD-Q4_0) | 1 × RTX 3060 | kaiLLM | 1 | plain | code | 8084.9 | 167.8 | Unrecorded | Archived greedy |
| Retired GPU | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) (QAD-Q4_0) | 1 × RTX 3060 | kaiLLM | 1 | plain | prose | 8236.8 | 168.0 | Unrecorded | Archived greedy |

## DSpark5 throughput · 8,192-token prompt checked

Each kaiLLM build matched ordinary decoding on four 48-token outputs after 8,192-token prompts. Three shorter prose cases diverged.

| Checkpoint | GPU | Batch | Domain | Engine | Prefill tok/s | Decode tok/s | Draft tokens accepted/proposed | CUDA graphs | Full text matching ordinary kaiLLM runs | Sampling |
|---|---|---:|---|---|---:|---:|---:|---|---|---|
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q2_K_XL) | 1 × RTX 5070 Ti | 1 | prose | kaiLLM `c6f22a6f` | $\color{red}{256.0}$ | $\color{red}{51.7}$ | 52,339/65,976 (79.3%) | Verified | `ba2b758b` no, `fb0fbe68` no | Archived greedy |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q2_K_XL) | 1 × RTX 5070 Ti | 1 | prose | llama.cpp default `e4b1cb53` (ub128) | 990.8 | 81.8 | 48,851/83,415 (58.6%) | Upstream default | — | Archived greedy |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q2_K_XL) | 1 × RTX 5070 Ti | 1 | prose | kaiLLM `fcebd21c` · packed expert gates | 1257.2 | 98.9 | 52,339/65,976 (79.3%) | Verified | `ba2b758b` no, `fb0fbe68` no | Archived greedy |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q2_K_XL) | 1 × RTX 5070 Ti | 1 | code | kaiLLM `c6f22a6f` | $\color{red}{256.3}$ | $\color{red}{54.5}$ | 53,807/58,638 (91.8%) | Verified | `ba2b758b` no, `fb0fbe68` no | Archived greedy |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q2_K_XL) | 1 × RTX 5070 Ti | 1 | code | llama.cpp default `e4b1cb53` (ub128) | 1000.5 | 123.9 | 54,308/56,135 (96.7%) | Upstream default | — | Archived greedy |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q2_K_XL) | 1 × RTX 5070 Ti | 1 | code | kaiLLM `fcebd21c` · packed expert gates | 1250.8 | $\color{red}{110.9}$ | 53,807/58,638 (91.8%) | Verified | `ba2b758b` no, `fb0fbe68` no | Archived greedy |

## Availability

See configuration limits under each checkpoint and GPU.

## Checkpoint files

<details>
<summary>Hugging Face revisions and filenames</summary>

| Family | Checkpoint | Format | GGUF files |
|---|---|---|---|
| LFM3 1.7B | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) (QAD-Q4_0) | ordinary | `LFM3-1.7B-QAD-Q4_0.gguf` |
| LFM3 1.7B | [kaitchup/LFM3-1.7B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/LFM3-1.7B-chimachima-kaiPTQ/tree/f9963f2a326732d3aa3202c316ebe9e7784999ab) (ITQ 750 MB) | kaiPTQ | `LFM3-1.7B-chimachima-750MB.gguf` |
| LFM3 1.7B | [kaitchup/LFM3-1.7B-suisui-GGUF](https://huggingface.co/kaitchup/LFM3-1.7B-suisui-GGUF/tree/6fcfa6348c8399bd436b7ccd8a0c5e6c9dfe765b) (Q4_0_XS) | suisui | `LFM3-1.7B-suisui-Q4_0_XS.gguf` |
| DaisyRose 27B | [bartowski/RadixArk_DaisyRose-27B-GGUF](https://huggingface.co/bartowski/RadixArk_DaisyRose-27B-GGUF/tree/4514fec3c6573951bce8acc7f850d9eb496301c7) (IQ2_M) | ordinary | `RadixArk_DaisyRose-27B-IQ2_M.gguf` |
| DaisyRose 27B | [kaitchup/DaisyRose-27B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/DaisyRose-27B-chimachima-kaiPTQ/tree/6c1a63358c57f5baf2730574ba418195eb7edfa8) (Q2_K_XS) | kaiPTQ | `DaisyRose-27B-chimachima-kaiPTQ-Q2_K_XS.gguf` |
| DaisyRose 27B | [kaitchup/DaisyRose-27B-dondon-GGUF](https://huggingface.co/kaitchup/DaisyRose-27B-dondon-GGUF/tree/3592e073925dbdbc65a340fca851fc01b8d2c409) (IQ2_M) | dondon | `DaisyRose-27B-dondon-IQ2_M.gguf` |
| Qwen3.8 27B | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9) (UD-Q2_K_XL) | ordinary | `Qwen3.8-27B-UD-Q2_K_XL.gguf` |
| Qwen3.8 27B | [kaitchup/Qwen3.8-27B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen3.8-27B-chimachima-kaiPTQ/tree/aa5396581a0d09201312c0262dcfa2d0e1871eba) (Q2_K_XXS) | kaiPTQ | `Qwen3.8-27B-chimachima-Q2_K_XXS.gguf` |
| Inkling 2 Mini | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-IQ1_M) | ordinary | `Inkling-2-Mini-UD-IQ1_M.gguf` |
| Inkling 2 Mini | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q2_K_XL) | ordinary | `Inkling-2-Mini-UD-Q2_K_XL.gguf` |
| Inkling 2 Mini | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q3_K_XL) | ordinary | `Inkling-2-Mini-UD-Q3_K_XL.gguf` |
| Inkling 2 Mini | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-IQ4_XS) | ordinary | `Inkling-2-Mini-UD-IQ4_XS.gguf` |
| Inkling 2 Mini | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q4_K_M) | ordinary | `Inkling-2-Mini-UD-Q4_K_M.gguf` |
| Inkling 2 Mini | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q4_K_XL) | ordinary | `Inkling-2-Mini-UD-Q4_K_XL.gguf` |
| Inkling 2 Mini | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) (UD-Q8_K_XL) | ordinary | `Inkling-2-Mini-UD-Q8_K_XL.gguf` |
| Inkling 2 Mini | [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af) (IQ4_NL) | ordinary | `Inkling-2-Mini-IQ4_NL.gguf` |
| Inkling 2 Mini | [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) (Q2_K_XXS) | kaiPTQ | `Inkling-2-Mini-chimachima-kaiPTQ-Q2_K_XXS.gguf` |
| Inkling 2 Mini | [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/73d6fcab60517d8ec4d678640e2ee4c2f5f632a5) (Q2_K_S) | kaiPTQ | `Inkling-2-Mini-chimachima-kaiPTQ-Q2_K_S.gguf` |
| Inkling 2 Mini | [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q2_K_XS) | kaiPTQ | `Inkling-2-Mini-chimachima-kaiPTQ-Q2_K_XS.gguf` |
| Inkling 2 Mini | [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q3_K_S) | kaiPTQ | `Inkling-2-Mini-chimachima-kaiPTQ-Q3_K_S.gguf` |
| Inkling 2 Mini | [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/1b27e927c15a6cde7f717926a25b2ce831d08fc1) (Q3_K_M) | kaiPTQ | `Inkling-2-Mini-chimachima-kaiPTQ-Q3_K_M.gguf` |
| Inkling 2 Mini | [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) (Q2_K_XXS) | dondon | `Inkling-2-Mini-dondon-Q2_K_XXS.gguf` |
| Inkling 2 Mini | [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/e151c0c4c8eb09eec1511abe72bc571f8f50cb14) (Q2_K_S) | dondon | `Inkling-2-Mini-dondon-Q2_K_S.gguf` |
| Inkling 2 Mini | [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q2_K_XS) | dondon | `Inkling-2-Mini-dondon-Q2_K_XS.gguf` |
| Inkling 2 Mini | [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q3_K_S) | dondon | `Inkling-2-Mini-dondon-Q3_K_S.gguf` |
| Inkling 2 Mini | [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF/tree/1268c29b21d41c668a5b11044e9e9e2c6f0c2b75) (Q3_K_M) | dondon | `Inkling-2-Mini-dondon-Q3_K_M.gguf` |
| Hy4 Flash | [Xylolabs/Hy4-flash-GGUF](https://huggingface.co/Xylolabs/Hy4-flash-GGUF/tree/cc17e8a68a84db84a367f56fd42fbd40b54b28e2) (IQ2_M-E4) | ordinary | `Hy4-flash-IQ2_M-E4-00001-of-00002.gguf`<br>`Hy4-flash-IQ2_M-E4-00002-of-00002.gguf` |
| Hy4 Flash | [kaitchup/Hy4-flash-dondon-GGUF](https://huggingface.co/kaitchup/Hy4-flash-dondon-GGUF/tree/ee58ad539c09c0b2b290a06f17c99e638a0db139) (Q2_K_M) | dondon | `Hy4-flash-dondon-Q2_K_M-00001-of-00002.gguf`<br>`Hy4-flash-dondon-Q2_K_M-00002-of-00002.gguf` |
| Qwen4-35B-A3B | [kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ) (IQ2_XXS) | kaiPTQ | `Qwen4-35B-A3B-chimachima-kaiPTQ-IQ2_XXS.gguf` |
| Qwen4-35B-A3B | [kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ) (IQ2_XS) | kaiPTQ | `Qwen4-35B-A3B-chimachima-kaiPTQ-IQ2_XS.gguf` |
| Qwen4-35B-A3B | [kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ) (Q2_K_S) | kaiPTQ | `Qwen4-35B-A3B-chimachima-kaiPTQ-Q2_K_S.gguf` |
| Qwen4-35B-A3B | [kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ) (Q3_K_S) | kaiPTQ | `Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S.gguf` |
| Qwen4-35B-A3B | [kaitchup/Qwen4-35B-A3B-dondon-GGUF](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) (IQ2_XXS) | dondon | `Qwen4-35B-A3B-dondon-IQ2_XXS.gguf` |
| Qwen4-35B-A3B | [kaitchup/Qwen4-35B-A3B-dondon-GGUF](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) (IQ2_XS) | dondon | `Qwen4-35B-A3B-dondon-IQ2_XS.gguf` |
| Qwen4-35B-A3B | [kaitchup/Qwen4-35B-A3B-dondon-GGUF](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) (Q2_K_S) | dondon | `Qwen4-35B-A3B-dondon-Q2_K_S.gguf` |
| Qwen4-35B-A3B | [kaitchup/Qwen4-35B-A3B-dondon-GGUF](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) (Q3_K_S) | dondon | `Qwen4-35B-A3B-dondon-Q3_K_S.gguf` |
| Qwen4-35B-A3B | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (UD-IQ1_S) | ordinary | `UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf`<br>`UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf` |
| Qwen4-35B-A3B | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (UD-IQ2_XXS) | ordinary | `UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`<br>`UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf` |
| Qwen4-35B-A3B | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (UD-Q2_K_XL) | ordinary | `UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf`<br>`UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf` |
| Qwen4-35B-A3B | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (UD-Q4_K_XL) | ordinary | `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`<br>`UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` |
| Qwen4-35B-A3B (Engram) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram) (PLE tables) | companion | `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (11.52 GB)<br>`engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file` (15.36 GB)<br>`engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` (21.76 GB)<br>`engram/Qwen4-35B-A3B-engram-BF16.gguf_file` (40.96 GB) |
| Qwen4-35B-A3B (Vision / MTP) | [kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ) · [dondon-GGUF](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) | companion | `Qwen4-35B-A3B-mmproj-BF16.gguf` (0.90 GB)<br>`mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.01 GB, for llama.cpp) |
| Nanbeige4.3-3B | [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/tree/fe50591c889c2beeb957f0bc39a9bec23783846f) (BF16, Q4_K_M) | ordinary | `Nanbeige4.3-3B-BF16.gguf` (7.77 GiB)<br>`Nanbeige4.3-3B-Q4_K_M.gguf` (2.60 GiB) |

</details>

## Earlier short-context benchmarks

The earlier short-context measurements below used plain decoding unless otherwise indicated.

For a single sequence, kaiLLM can still be much slower than llama.cpp, especially on the RTX 5090. Most of the optimization work has focused on batching.

**The llama.cpp baseline was not optimized.** All the comparisons use llama.cpp master (93cf736).

Generation: 512 input / 256 output tokens. Prefill: 2048 input tokens. Rates are batch totals in tokens/s.

### Qwen3.8 27B: kaiLLM vs llama.cpp (same GGUF)

I optimized kaiLLM for Qwen3.8 27B on a rented RTX Pro 6000 (Blackwell, 96 GB). Both engines ran the same unsloth GGUFs in the same session. Each figure is the median of 3 to 5 runs. Rates are kaiLLM / llama.cpp in tokens/s.

Without speculative decoding:

| Checkpoint | Batch 1 | Batch 2 | Batch 8 | Batch 16 | Prefill |
|---|---:|---:|---:|---:|---:|
| UD-Q4_K_XL | 67.8 / 66.4 (**+2.1%**) | 122.6 / 116.8 (**+5.0%**) | 344.0 / 260.8 (**+31.9%**) | 502.3 / 353.3 (**+42.2%**) | 4,736 / 3,198 (**+48.1%**) |
| UD-Q2_K_XL | 94.8 / 92.7 (**+2.3%**) | 162.6 / 153.8 (**+5.7%**) | 355.5 / 273.9 (**+29.8%**) | 508.1 / 353.0 (**+43.9%**) | 4,466 / 3,001 (**+48.8%**) |
| UD-IQ1_M | 81.4 / 109.2 (-25.5%) | 115.0 / 172.4 (-33.3%) | 168.5 / 287.2 (-41.3%) | 138.6 / 333.9 (-58.5%) | 549 / 3,091 (-82.2%) |

UD-IQ1_M was measured with kaiLLM 0.1.0rc5. kaiLLM's kernels for the IQ1_M and IQ2 formats aren't optimized yet: llama.cpp is much faster with this file.

With MTP speculative decoding, each engine at its best draft length (2, 3 or 4) for each batch size:

| Checkpoint | Batch 1 | Batch 2 | Batch 8 | Batch 16 |
|---|---:|---:|---:|---:|
| UD-Q4_K_XL | 140.3 (n=4) / 122.3 (n=4) (**+14.7%**) | 223.9 (n=3) / 187.4 (n=2) (**+19.5%**) | 544.4 (n=3) / 316.5 (n=2) (**+72.0%**) | 620.6 (n=2) / 396.8 (n=3) (**+56.4%**) |
| UD-Q2_K_XL | 153.6 (n=4) / 137.3 (n=3) (**+11.9%**) | 254.2 (n=2) / 210.4 (n=2) (**+20.8%**) | 593.8 (n=3) / 347.3 (n=3) (**+71.0%**) | 631.0 (n=2) / 382.3 (n=2) (**+65.1%**) |

<a id="chimachima-kaiptq-kaillm-vs-liquidai-q4_k_m-llamacpp"></a>

### LFM3 1.7B kaiPTQ (kaiLLM) vs LiquidAI Q4_K_M (llama.cpp)

llama.cpp can't run kaiPTQ checkpoints, so the baseline is LiquidAI's Q4_K_M GGUF. These rows were measured with kaiLLM 0.1.0rc4 and the first versions of the 500 MB, 750 MB and 1000 MB checkpoints.

| GPU | Checkpoint | Batch 1 | Batch 8 | Batch 16 | Prefill |
|---|---|---:|---:|---:|---:|
| RTX 3060 | chimachima 500 MB | 147.8 / 194.6 (-24.0%) | 584.3 / 582.3 (**+0.3%**) | 819.9 / 954.4 (-14.1%) | 4,273 / 7,917 (-46.0%) |
| RTX 3060 | chimachima 750 MB | 155.8 / 194.6 (-19.9%) | 587.4 / 582.3 (**+0.9%**) | 799.8 / 954.4 (-16.2%) | 4,235 / 7,917 (-46.5%) |
| RTX 3060 | chimachima 1000 MB | 166.0 / 194.6 (-14.7%) | 585.3 / 582.3 (**+0.5%**) | 806.0 / 954.4 (-15.5%) | 4,246 / 7,917 (-46.4%) |
| RTX 3060 | chimachima 1250 MB | 169.4 / 194.6 (-12.9%) | 617.3 / 582.3 (**+6.0%**) | 1,013 / 954.4 (**+6.2%**) | 6,073 / 7,917 (-23.3%) |
| RTX 3060 | chimachima 1500 MB | 167.5 / 194.6 (-13.9%) | 610.5 / 582.3 (**+4.8%**) | 1,175 / 954.4 (**+23.1%**) | 7,824 / 7,917 (-1.2%) |
| A40 | chimachima 500 MB | 233.0 / 300.0 (-22.3%) | 1,040 / 1,106 (-6.0%) | 1,607 / 1,557 (**+3.2%**) | 11,021 / 15,561 (-29.2%) |
| A40 | chimachima 750 MB | 221.7 / 300.0 (-26.1%) | 1,047 / 1,106 (-5.3%) | 1,568 / 1,557 (**+0.7%**) | 10,983 / 15,561 (-29.4%) |
| A40 | chimachima 1000 MB | 241.1 / 300.0 (-19.6%) | 1,039 / 1,106 (-6.1%) | 1,553 / 1,557 (-0.3%) | 11,087 / 15,561 (-28.8%) |
| A40 | chimachima 1250 MB | 253.4 / 300.0 (-15.5%) | 1,193 / 1,106 (**+7.9%**) | 1,775 / 1,557 (**+14.0%**) | 14,158 / 15,561 (-9.0%) |
| A40 | chimachima 1500 MB | 261.6 / 300.0 (-12.8%) | 1,229 / 1,106 (**+11.1%**) | 1,838 / 1,557 (**+18.0%**) | 16,165 / 15,561 (**+3.9%**) |
| RTX 5090 | chimachima 500 MB | 461.3 / 630.0 (-26.8%) | 2,051 / 2,100 (-2.3%) | 2,872 / 2,746 (**+4.6%**) | 30,814 / 31,900 (-3.4%) |
| RTX 5090 | chimachima 750 MB | 426.3 / 630.0 (-32.3%) | 1,926 / 2,100 (-8.3%) | 2,844 / 2,746 (**+3.6%**) | 30,381 / 31,900 (-4.8%) |
| RTX 5090 | chimachima 1000 MB | 475.9 / 630.0 (-24.5%) | 1,971 / 2,100 (-6.2%) | 2,926 / 2,746 (**+6.6%**) | 30,764 / 31,900 (-3.6%) |
| RTX 5090 | chimachima 1250 MB | 446.5 / 630.0 (-29.1%) | 2,472 / 2,100 (**+17.7%**) | 3,550 / 2,746 (**+29.3%**) | 39,675 / 31,900 (**+24.4%**) |
| RTX 5090 | chimachima 1500 MB | 437.7 / 630.0 (-30.5%) | 2,974 / 2,100 (**+41.6%**) | 4,369 / 2,746 (**+59.1%**) | 46,679 / 31,900 (**+46.3%**) |

### Qwen3.8 27B kaiPTQ (kaiLLM) vs UD-IQ1_M (llama.cpp)

llama.cpp can't run kaiPTQ checkpoints, so the baseline is unsloth's UD-IQ1_M GGUF, which has the same file size. Measured with kaiLLM 0.1.0rc5. On the RTX 3060, both engines served 16 sequences with a shorter context than in the other tables, to fit in 12 GB next to the desktop. Each figure is the median of 3 to 5 runs.

| GPU | Checkpoint | Batch 1 | Batch 2 | Batch 8 | Batch 16 | Prefill |
|---|---|---:|---:|---:|---:|---:|
| RTX 3060 | chimachima Q2_K_XXS / UD-IQ1_M | 26.7 / 23.5 (**+13.6%**) | 37.9 / 34.6 (**+9.5%**) | 69.7 / 51.9 (**+34.3%**) | 68.3 / 70.8 (-3.5%) | 966 / 527 (**+83.3%**) |
| RTX Pro 6000 | chimachima Q2_K_XXS / UD-IQ1_M | 106.3 / 109.2 (-2.7%) | 184.4 / 172.4 (**+7.0%**) | 528.6 / 287.2 (**+84.1%**) | 774.5 / 333.9 (**+132.0%**) | 4,772 / 3,091 (**+54.4%**) |

With DSpine (`--dspine`, one sequence), in a chat with thinking enabled (temperature 1.0, top-p 0.95, top-k 20; 16 everyday prompts of up to 1,024 generated tokens), kaiLLM generates the chimachima checkpoint's tokens 1.85× faster on the RTX Pro 6000 (207.8 instead of 112.1 tokens/s) and 1.92× faster on the RTX 3060 (52.3 instead of 27.2 tokens/s).

### suisui: kaiLLM vs llama.cpp (same GGUF)

| GPU | Checkpoint | Batch 1 | Batch 2 | Batch 8 | Batch 16 | Prefill |
|---|---|---:|---:|---:|---:|---:|
| RTX 3060 | suisui Q4_0_XXS | 223.9 / 207.1 (**+8.1%**) | 402.3 / 363.5 (**+10.7%**) | 780.9 / 636.4 (**+22.7%**) | 1,407 / 1,008 (**+39.5%**) | 8,836 / 8,261 (**+7.0%**) |
| RTX 3060 | suisui Q4_0_XS | 196.9 / 174.2 (**+13.0%**) | 353.2 / 311.7 (**+13.3%**) | 783.0 / 636.1 (**+23.1%**) | 1,320 / 947.4 (**+39.3%**) | 8,970 / 8,147 (**+10.1%**) |
| RTX 3060 | suisui Q8_0_S | 168.6 / 152.4 (**+10.6%**) | 315.8 / 275.6 (**+14.6%**) | 764.2 / 624.9 (**+22.3%**) | 1,245 / 910.8 (**+36.6%**) | 8,914 / 8,313 (**+7.2%**) |
| A40 | suisui Q4_0_XXS | 321.2 / 329.0 (-2.4%) | 596.7 / 579.6 (**+3.0%**) | 1,467 / 1,223 (**+19.9%**) | 2,198 / 1,620 (**+35.6%**) | 17,499 / 15,375 (**+13.8%**) |
| A40 | suisui Q4_0_XS | 296.7 / 289.5 (**+2.5%**) | 533.5 / 506.1 (**+5.4%**) | 1,449 / 1,209 (**+19.9%**) | 2,069 / 1,552 (**+33.3%**) | 17,961 / 16,264 (**+10.4%**) |
| A40 | suisui Q8_0_S | 261.1 / 259.0 (**+0.8%**) | 475.9 / 461.5 (**+3.1%**) | 1,383 / 1,152 (**+20.1%**) | 1,948 / 1,474 (**+32.2%**) | 17,564 / 16,293 (**+7.8%**) |
| RTX 5090 | suisui Q4_0_XXS | 441.7 / 636.7 (-30.6%) | 898.5 / 1,075 (-16.4%) | 3,012 / 2,279 (**+32.1%**) | 4,891 / 2,806 (**+74.3%**) | 53,788 / 37,511 (**+43.4%**) |
| RTX 5090 | suisui Q4_0_XS | 463.5 / 571.5 (-18.9%) | 899.8 / 985.8 (-8.7%) | 3,044 / 2,219 (**+37.2%**) | 4,788 / 2,757 (**+73.7%**) | 55,408 / 35,789 (**+54.8%**) |
| RTX 5090 | suisui Q8_0_S | 459.8 / 533.1 (-13.7%) | 942.1 / 849.4 (**+10.9%**) | 2,946 / 2,144 (**+37.4%**) | 4,161 / 2,630 (**+58.2%**) | 56,181 / 32,847 (**+71.0%**) |

### Other GGUFs: kaiLLM vs llama.cpp (same GGUF)

These checkpoints use kaiLLM's shared GGUF kernels, without further optimization
for the individual checkpoints.

| GPU | Checkpoint | Batch 1 | Batch 8 | Batch 16 | Prefill |
|---|---|---:|---:|---:|---:|
| RTX 3060 | AtomicChat AD-IQ3_S | 210.5 / 187.0 (**+12.6%**) | 764.8 / 612.5 (**+24.9%**) | 1,356 / 979.5 (**+38.4%**) | 8,574 / 8,142 (**+5.3%**) |
| RTX 3060 | LiquidAI QAD-Q4_0 | 220.5 / 204.3 (**+7.9%**) | 806.1 / 656.4 (**+22.8%**) | 1,417 / 1,011 (**+40.1%**) | 8,923 / 8,304 (**+7.5%**) |
| RTX 3060 | AtomicChat AD-Q5_K_M | 188.7 / 176.0 (**+7.2%**) | 647.5 / 555.9 (**+16.5%**) | 1,273 / 936.5 (**+35.9%**) | 8,081 / 7,663 (**+5.5%**) |
| RTX 3060 | AtomicChat AD-Q6_K | 163.6 / 154.5 (**+5.9%**) | 647.3 / 577.7 (**+12.0%**) | 1,171 / 881.2 (**+32.9%**) | 8,040 / 7,641 (**+5.2%**) |
| RTX 3060 | LiquidAI Q8_0 | 146.7 / 138.3 (**+6.1%**) | 732.3 / 581.3 (**+26.0%**) | 1,153 / 845.3 (**+36.4%**) | 8,815 / 8,298 (**+6.2%**) |
| A40 | AtomicChat AD-IQ3_S | 331.2 / 316.8 (**+4.5%**) | 1,514 / 1,165 (**+30.0%**) | 2,199 / 1,573 (**+39.8%**) | 18,714 / 16,037 (**+16.7%**) |
| A40 | LiquidAI QAD-Q4_0 | 330.3 / 321.4 (**+2.8%**) | 1,534 / 1,218 (**+26.0%**) | 2,162 / 1,541 (**+40.3%**) | 18,234 / 15,699 (**+16.1%**) |
| A40 | AtomicChat AD-Q5_K_M | 286.2 / 265.2 (**+7.9%**) | 1,319 / 1,038 (**+27.1%**) | 1,986 / 1,442 (**+37.7%**) | 17,170 / 14,685 (**+16.9%**) |
| A40 | AtomicChat AD-Q6_K | 247.7 / 247.5 (**+0.1%**) | 1,286 / 1,028 (**+25.1%**) | 1,832 / 1,351 (**+35.7%**) | 17,433 / 15,216 (**+14.6%**) |
| A40 | LiquidAI Q8_0 | 225.7 / 211.6 (**+6.7%**) | 1,310 / 992.3 (**+32.0%**) | 1,812 / 1,281 (**+41.4%**) | 17,917 / 15,606 (**+14.8%**) |
| RTX 5090 | AtomicChat AD-IQ3_S | 460.4 / 614.4 (-25.1%) | 2,622 / 2,143 (**+22.4%**) | 4,481 / 2,902 (**+54.4%**) | 56,525 / 37,255 (**+51.7%**) |
| RTX 5090 | LiquidAI QAD-Q4_0 | 454.4 / 641.7 (-29.2%) | 2,804 / 2,535 (**+10.6%**) | 4,675 / 2,979 (**+56.9%**) | 52,507 / 28,458 (**+84.5%**) |
| RTX 5090 | AtomicChat AD-Q5_K_M | 485.1 / 560.8 (-13.5%) | 3,010 / 1,920 (**+56.8%**) | 4,409 / 2,702 (**+63.2%**) | 47,061 / 35,601 (**+32.2%**) |
| RTX 5090 | AtomicChat AD-Q6_K | 474.3 / 516.9 (-8.2%) | 2,938 / 2,026 (**+45.1%**) | 4,022 / 2,643 (**+52.1%**) | 49,160 / 30,349 (**+62.0%**) |
| RTX 5090 | LiquidAI Q8_0 | 452.5 / 497.3 (-9.0%) | 2,966 / 2,116 (**+40.2%**) | 4,188 / 2,700 (**+55.1%**) | 53,215 / 27,689 (**+92.2%**) |
