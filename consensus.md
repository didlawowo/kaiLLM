# Experimental: Single-Pass Consensus Decoding (`--consensus`)

> **Experimental feature — not evaluated with an external standardized harness.**
> `--consensus` is an experimental test-time scaling mode built into kaiLLM's serving layer. The measurements below come from custom in-repo evaluation scripts on fixed slices (`N = 75` GPQA Diamond, 10% stratified LiveCodeBench `release_v5`, and 10% SciCode `test`), **not** an external standardized benchmark or agent harness (such as `lm-evaluation-harness`, Inspect, or SWE-bench). Individual slice differences of a few problems sit within sampling variance (`p > 0.05` on single slices; exact two-sided McNemar p-values are reported throughout), and `--consensus` increases per-request wall-clock latency (`~1.6–3.1×`) and active KV-cache usage (`K` concurrent decode slots).

## How it works

When a server is started with `--consensus [N]` (default `N = 5`, minimum `2`), every incoming `/v1/chat/completions` request is automatically fanned out inside vLLM into `N` parallel decoding streams sharing a single prompt prefill and batched together on the GPU, then reduced back to a single standard OpenAI response:

1. **Shared prefill & batched decode.** `--consensus` auto-enables vLLM prefix caching (unless explicitly disabled) and ensures `--max-num-seqs >= N` so the prompt is prefilled once and all `N` streams decode in parallel in a single server pass. It works alongside exact or lossy `--dspark` speculative decoding.
2. **Diverse sampling portfolio (`--consensus-portfolio diverse`, default).** Rather than running `N` identical copies or forcing low temperatures (which induced repetition/degeneration on 1–2-bit checkpoints during development), streams span a tight window centered on the request's sampling settings. At Inkling 2 Mini's recommended `temperature=1.0, top_p=1.0`:
   - `K = 5`: `T = [0.90, 0.95, 1.00, 1.05, 1.10]`, `top_p = [0.95, 0.975, 1.0, 1.0, 1.0]`, `top_k = 0`, `presence_penalty = [0.0, 0.0, 0.0, 0.03, 0.06]`.
   - `K = 7`: seven evenly spaced streams across `T = 0.90..1.10` centered on `(T=1.0, top_p=1.0, top_k=0, pp=0.0)`.
3. **Automatic strategy selection (`--consensus-strategy auto`, default).**
   - **Structured / verifiable / short answers** (multiple choice, `\boxed{...}`, numeric): confidence-weighted majority voting (DeepConf / CISC tail logprob weighting using internal `--consensus-top-logprobs 20`).
   - **Code & open-ended outputs**: Python AST syntax guard + code-normalized / AST-skeleton Minimum Bayes Risk (MBR) selection, preferring clean-stop (`finish_reason == "stop"`) streams over truncated ones.
4. **Early stopping & loop protection (`--consensus-early-stop`, default on).** Remaining streams are cancelled early once a strict consensus quorum is mathematically uncatchable, a generous straggler deadline (`5.0×`) prevents one runaway stream from stalling a finished majority, and a catastrophic-only live loop detector aborts only stuck degenerate streams (`0` false aborts on valid traces up to 168k tokens).

### Usage

```bash
# Serve Inkling 2 Mini with 5-stream consensus (exact BF16 KV + lossless DSpark)
kaillm serve /path/to/Inkling-2-Mini-dondon-Q2_K_XXS.gguf \
  --max-model-len 49152 --consensus 5 --dspark /path/to/dspark-Inkling-2-Mini-Q8_0.gguf

# Useful options (defaults shown)
#   --consensus [N]                 (bare flag defaults to 5; requires N >= 2; incompatible with --dspine)
#   --consensus-strategy auto       (auto | deepconf | self_certainty | borda | mbr | majority | logprob | bon)
#   --consensus-portfolio diverse   (diverse | diverse_greedy_anchor | identical_t06 | temp_only)
#   --consensus-early-stop          (--no-consensus-early-stop to wait for all N streams)
#   --consensus-top-logprobs 20     (0..20 internal top-K logprobs for confidence weighting)
```

To bypass consensus for an individual request on a `--consensus` server, pass `{"vllm_xargs": {"consensus": 0}}` in the request JSON body. Note that streaming responses (`"stream": true`) buffer until consensus resolution completes and then emit the winning response.

---

## Computed results

### Evaluation setup

- **Target models:**
  - **20 GB unquantized BF16 reference:** `thinkingmachines/Inkling-2-Mini` (`1 × RTX PRO 6000`, exact BF16 KV + bundled DSpark, single-stream `T=1.0, top_p=1.0`).
  - **6.5 GB `dondon` (`Q2_K_XXS`):** `kaitchup/Inkling-2-Mini-dondon-GGUF` (`1 × RTX 3090 24 GB`, exact BF16 KV + exact `--dspark K=5`, single-stream `T=1.0` vs `--consensus 5`).
  - **5.0 GB `chimachima` (`Q1_0_XS`):** `kaitchup/Inkling-2-Mini-chimachima-kaiPTQ` (`1 × RTX 3090 24 GB`, exact BF16 KV + exact `--dspark K=5`, single-stream `T=1.0` vs `--consensus 7`).
- **Sampling & controls:** Every single-stream baseline uses the model's official recommended sampling (`temperature=1.0, top_p=1.0`, no greedy `T=0.0` shortcuts). Exact BF16 KV cache only (zero FP8/packed KV), zero client-side loop aborts, and isolated subprocess execution grading with zero test leakage for all coding benchmarks.
- **Benchmarks (custom in-repo harnesses, not an external harness):**
  - **GPQA Diamond (`N = 75`):** items `gpqa_0..74`, `max_tokens = 262,144`, `reasoning_effort = "max"` (`concurrency = 1` for `--consensus`; `concurrency = 2` on RTX 3090 and `12` on RTX PRO 6000 for single-stream `T=1.0` baselines).
  - **SciCode 10% (`test` split):** `6` main problems / `25` chained sub-problems (`with_background = True`), `max_tokens = 32,768`, `reasoning_effort = "high"`, execution-graded against `test_data.h5` (each method chains its own prior outputs).
  - **LiveCodeBench 10% (`release_v5`, `N = 88`):** stratified `28` Easy / `33` Medium / `27` Hard, `max_tokens = 32,768`, `reasoning_effort = "high"`, execution-graded against all public + private tests.

### 1. Summary: No consensus (`T=1.0`) vs `--consensus` vs 20 GB BF16

| Benchmark | 20 GB BF16 (`T=1.0`) | 6.5 GB `dondon` (`T=1.0`) | 6.5 GB `dondon` (`--consensus 5`) | `dondon` Δ (`W/L`, McNemar *p*) | 5.0 GB `Q1_0_XS` (`T=1.0`) | 5.0 GB `Q1_0_XS` (`--consensus 7`) | `Q1_0_XS` Δ (`W/L`, McNemar *p*) |
|---|---:|---:|---:|---|---:|---:|---|
| **GPQA Diamond** (`N = 75`) | **67 / 75** (`89.33%`) | 64 / 75 (`85.33%`) | **65 / 75** (`86.67%`) | **+1.33 pp** (`4W / 3L`, `p = 1.000`) | **67 / 75** (`89.33%`) | 64 / 75 (`85.33%`) | -4.00 pp (`1W / 4L`, `p = 0.375`) |
| **SciCode 10% sub** (`N = 25`) | **12 / 25** (`48.0%`) | 8 / 25 (`32.0%`) | **11 / 25** (`44.0%`) | **+12.0 pp** (`3W / 0L`, `p = 0.250`) | 10 / 25 (`40.0%`) | 10 / 25 (`40.0%`) | 0.0 pp (`3W / 3L`, `p = 1.000`) |
| **SciCode 10% main** (`N = 6`) | **1 / 6** (`16.7%`) | 0 / 6 (`0.0%`) | **1 / 6** (`16.7%`) | **+16.7 pp** (`1W / 0L`, `p = 1.000`) | **1 / 6** (`16.7%`) | 0 / 6 (`0.0%`) | -16.7 pp (`0W / 1L`, `p = 1.000`) |
| **LiveCodeBench 10%** (`N = 88`) | **67 / 88** (`76.14%`) | 62 / 88 (`70.45%`) | **64 / 88** (`72.73%`) | **+2.27 pp** (`8W / 6L`, `p = 0.791`) | 62 / 88 (`70.45%`) | **65 / 88** (`73.86%`) | **+3.41 pp** (`8W / 5L`, `p = 0.581`) |
| **Combined coding** (`113` checks¹) | **79 / 113** (`69.9%`) | 70 / 113 (`61.9%`) | **75 / 113** (`66.4%`) | **+4.4 pp** (`11W / 6L`) | 72 / 113 (`63.7%`) | **75 / 113** (`66.4%`) | **+2.7 pp** (`11W / 8L`) |

¹ Combined coding sums all `25` SciCode sub-problems and `88` LiveCodeBench problems (`113` execution-graded checks per checkpoint; `226` total across both quantized checkpoints: `142/226 = 62.8%` without consensus → **`150/226 = 66.4%`** with `--consensus`, `22W / 14L`).

### 2. LiveCodeBench 10% (`N = 88`) breakdown by difficulty

| Model & Mode | Overall (`N = 88`) | Easy (`N = 28`) | Medium (`N = 33`) | Hard (`N = 27`) | AST-Valid | Clean Stop (`stop`) | Truncated (`32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **20 GB BF16** (`T=1.0`) | **67 / 88** (`76.1%`) | **28 / 28** (`100.0%`) | **30 / 33** (`90.9%`) | 9 / 27 (`33.3%`) | `86.4%` | `86.4%` | 12 |
| 6.5 GB `dondon` (`T=1.0`) | 62 / 88 (`70.5%`) | 25 / 28 (`89.3%`) | 29 / 33 (`87.9%`) | 8 / 27 (`29.6%`) | `81.8%` | `81.8%` | 16 |
| **6.5 GB `dondon` (`--consensus 5`)** | **64 / 88** (`72.7%`) | **28 / 28** (`100.0%`) | 28 / 33 (`84.8%`) | 8 / 27 (`29.6%`) | **`88.6%`** | **`89.8%`** | **9** |
| 5.0 GB `Q1_0_XS` (`T=1.0`) | 62 / 88 (`70.5%`) | 27 / 28 (`96.4%`) | 25 / 33 (`75.8%`) | **10 / 27** (`37.0%`) | `80.7%` | `80.7%` | 17 |
| **5.0 GB `Q1_0_XS` (`--consensus 7`)** | **65 / 88** (`73.9%`) | **28 / 28** (`100.0%`) | **28 / 33** (`84.8%`) | 9 / 27 (`33.3%`) | **`87.5%`** | **`86.4%`** | **12** |

### 3. Completion reliability, output length & latency tradeoffs

| Benchmark & Checkpoint | Mode | Clean Stop | Truncated | Mean Winner Tokens | Median Wall (s) | Mean Wall (s) | Mean Wall Ratio vs `T=1.0` |
|---|---|---:|---:|---:|---:|---:|---:|
| **GPQA `N = 75`** · 20 GB BF16 | `T=1.0` (PRO 6000) | `100.0%` (`75/75`) | 0 | 17,993 | 129.8 | 184.5 | — |
| **GPQA `N = 75`** · `dondon` | `T=1.0` (3090) | `98.7%` (`74/75`) | 1 | 29,103 | 150.1 | 348.9 | `1.00×` |
| **GPQA `N = 75`** · `dondon` | `--consensus 5` (3090) | **`100.0%`** (`75/75`) | **0** | **20,856** | 219.6 | 555.7 | `1.59×` |
| **GPQA `N = 75`** · `Q1_0_XS` | `T=1.0` (3090) | `100.0%` (`75/75`) | 0 | 27,568 | 130.8 | 278.3 | `1.00×` |
| **GPQA `N = 75`** · `Q1_0_XS` | `--consensus 7` (3090) | `100.0%` (`75/75`) | 0 | **23,472** | 289.9 | 596.9 | `2.14×` |
| **SciCode 10%** · 20 GB BF16 | `T=1.0` (PRO 6000) | `80.0%` (`20/25`) | 5 | 11,543 | 54.3 | 81.7 | — |
| **SciCode 10%** · `dondon` | `T=1.0` (3090) | `76.0%` (`19/25`) | 6 | 14,800 | 99.2 | 106.8 | `1.00×` |
| **SciCode 10%** · `dondon` | `--consensus 5` (3090) | **`84.0%`** (`21/25`) | **4** | **12,667** | 198.5 | 333.6 | `3.12×` |
| **SciCode 10%** · `Q1_0_XS` | `T=1.0` (3090) | `76.0%` (`19/25`) | 6 | 15,643 | 80.4 | 109.2 | `1.00×` |
| **SciCode 10%** · `Q1_0_XS` | `--consensus 7` (3090) | **`88.0%`** (`22/25`) | **3** | **12,359** | 202.8 | 295.8 | `2.71×` |
| **LiveCodeBench 10%** · 20 GB BF16 | `T=1.0` (PRO 6000) | `86.4%` (`76/88`) | 12 | 8,942 | 33.6 | 131.9 | — |
| **LiveCodeBench 10%** · `dondon` | `T=1.0` (3090) | `81.8%` (`72/88`) | 16 | 11,252 | 32.1 | 87.9 | `1.00×` |
| **LiveCodeBench 10%** · `dondon` | `--consensus 5` (3090) | **`89.8%`** (`79/88`) | **9** | **9,347** | 94.6 | 274.0 | `3.12×` |
| **LiveCodeBench 10%** · `Q1_0_XS` | `T=1.0` (3090) | `80.7%` (`71/88`) | 17 | 11,096 | 30.3 | 83.6 | `1.00×` |
| **LiveCodeBench 10%** · `Q1_0_XS` | `--consensus 7` (3090) | **`86.4%`** (`76/88`) | **12** | **9,147** | 105.8 | 253.3 | `3.03×` |

## Takeaways and caveats

- **Clear coding reliability & pass-rate improvements:** Across all `226` quantized coding checks (`dondon` + `Q1_0_XS`), `--consensus` improves pass@1 from `62.8%` to **`66.4%`** (`+3.5 pp`, `22W / 14L`), cuts `32k` truncations by **38%** (`45 → 28`), raises clean-stop rate from `80.1%` to **`87.6%`** (higher than 20 GB BF16's `85.0%`), improves LiveCodeBench Python AST validity from `80.7–81.8%` to **`87.5–88.6%`** (`79.6–80.5%` → `86.7–87.6%` combined), and achieves **`56 / 56` (`100.0%`)** on Easy LiveCodeBench across both 1–2-bit checkpoints. On `5.0 GB Q1_0_XS`, `--consensus 7` reaches `73.9%` on LiveCodeBench—within `2.3 pp` of the 20 GB unquantized BF16 reference (`76.1%`).
- **GPQA Diamond (`N = 75`, `262k`) stays near baseline noise:** At true `T=1.0, top_p=1.0`, both quantized checkpoints already perform close to or at the 20 GB BF16 baseline (`85.3%` and `89.3%` vs `89.3%`), so `--consensus` gives a small gain on `dondon` (`+1.33 pp`, `4W/3L`, `p = 1.000`, eliminating the lone truncation) and a small dip on `Q1_0_XS` (`-4.00 pp`, `1W/4L`, `p = 0.375`), while consistently selecting shorter winning reasoning traces (`-15%` to `-28%` mean winner tokens).
- **Latency & memory cost:** Batched single-pass execution avoids paying a full `K×` latency multiplier (`1.59×` for `K=5` and `2.14×` for `K=7` on GPQA; `~2.7–3.1×` on coding), but it still costs more wall time and requires `K×` decode KV-cache capacity.
- **Scope limits:** Inkling 2 Mini results above come from custom in-repo scripts on fixed slices; Qwen4-35B-A3B results below cover LiveCodeBench `v6` (`175` problems) and 3D Voxel Pirate Cove (`Three.js` HTML) under the exact same zero-execution consensus strategy.

---

## Qwen4-35B-A3B unified zero-execution results (`N = 1, 2, 4, 8`)

Updated December 12–13, 2026 (`consensus.py` unified zero-execution selector: `diverse` portfolio + live loop guard + `continuous_usage_stats=True` + code-MBR for coding/general turns + static HTML/WebGL hygiene, DeepConf-v2, and framing selector for long HTML/Three.js artifacts + `N = 2` straggler guard — **zero server-side code execution**).

### LiveCodeBench `v6` (`N = 175`, zero execution)

| Checkpoint | `N = 1` (Single Stream) | `--consensus 2` | `--consensus 4` | `--consensus 8` | Best Δ vs `N = 1` |
|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B BF16** (`69.1 GB`) | `76.57%` (`134/175`) | `80.00%` (`140/175`, `+3.43 pp`) | `82.29%` (`144/175`, `+5.71 pp`) | **`85.14%`** (`149/175`, **`+8.57 pp`**) | **`+8.57 pp`** |
| **Qwen4-35B-A3B `dondon` 8 GB (`IQ2_XXS`)** | `54.29%` (`95/175`) | **`60.57%`** (`106/175`, **`+6.29 pp`**) | `59.43%` (`104/175`, `+5.14 pp`) | **`60.57%`** (`106/175`, **`+6.29 pp`**) | **`+6.29 pp`** |

### 3D Voxel Pirate Cove (`Three.js` HTML, same unified zero-execution selector)

| Checkpoint | `--consensus 2` | `--consensus 4` | `--consensus 8` | Console / Blank Failures |
|---|---|---|---|---:|
| **Qwen4-35B-A3B BF16** | `49,565 B` (`22,494` voxels, `16m 22s`) | `59,928 B` (`26,217` voxels, `30m 17s`) | `46,448 B` (`19,962` voxels, `36m 40s`) | **`0 / 3`** (`err=0`, `blank=False`) |
| **Qwen4-35B-A3B `dondon` 8 GB (`IQ2_XXS`)** | `30,039 B` (`18m 32s`) | `31,070 B` (`50,605` voxels, `32m 57s`) | `22,680 B` (`18m 13s`) | **`0 / 3`** (`err=0`, `blank=False`) |

- **Practical takeaway:** On Qwen4-35B-A3B, `--consensus 2` already captures the full `+6.29 pp` LiveCodeBench gain on `dondon` 8 GB (`54.3% → 60.6%`) and `+3.43 pp` on BF16 (`76.6% → 80.0%`), while BF16 continues scaling monotonically all the way to **`85.14%` (`+8.57 pp`)** at `N = 8`, with `6/6` clean rendered 3D HTML scenes (`0` JS/WebGL errors, `0` blank frames).
