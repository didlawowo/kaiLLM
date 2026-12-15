# Experimental: Single-Pass Consensus Decoding (`--consensus`)

> **Experimental feature — zero-execution test-time scaling.**
> `--consensus` fans out each request into `N` parallel decoding streams inside a single GPU pass and reduces them back to one OpenAI response using the exact same zero-execution selector across coding and long HTML/Three.js artifact tasks (**zero server-side code execution**). Tradeoff: `--consensus` increases per-request wall-clock latency and requires `N×` concurrent decode KV-cache capacity.

## How it works

When a server is started with `--consensus [N]` (default `N = 5`, minimum `2`), every incoming `/v1/chat/completions` request is automatically fanned out inside vLLM into `N` parallel streams sharing a single prompt prefill and batched together on the GPU, then reduced back to a single standard OpenAI response:

1. **Shared prefill & batched decode.** `--consensus` auto-enables vLLM prefix caching (unless explicitly disabled) and ensures `--max-num-seqs >= N` so the prompt is prefilled once and all `N` streams decode in parallel in a single server pass. It works alongside `--dspark` and native MTP speculative decoding.
2. **Diverse sampling portfolio (`--consensus-portfolio diverse`, default).** Streams span a tight sampling window centered on the request's sampling settings (temperature, `top_p`, and mild presence penalty diversity) rather than running identical copies or forcing greedy decoding.
3. **Unified zero-execution strategy selection (`--consensus-strategy auto`, default):**
   - **Structured / verifiable / short answers** (multiple choice, `\boxed{...}`, numeric): confidence-weighted majority voting (DeepConf / CISC tail logprob weighting using internal `--consensus-top-logprobs 20`).
   - **Code & general outputs:** Python AST syntax guard + code-normalized / AST-skeleton Minimum Bayes Risk (MBR) selection, preferring clean-stop (`finish_reason == "stop"`) streams over truncated ones.
   - **Long HTML / Three.js artifacts:** static HTML/WebGL hygiene checks + DeepConf-v2 confidence + framing selector (`select_artifact_v4`) — no browser or code execution on the server.
4. **Early stopping, straggler guard & loop protection (`--consensus-early-stop`, default on).** Remaining streams cancel once a consensus quorum is mathematically uncatchable, an `N = 2` / majority straggler guard prevents a single runaway stream from stalling a finished answer, and a catastrophic-only live loop detector aborts stuck degenerate streams.

### Usage

```bash
# Serve Qwen4-35B-A3B with 2-stream or 4-stream consensus (exact BF16 KV + native MTP)
kaillm serve /path/to/Qwen4-35B-A3B-dondon-IQ2_XXS.gguf \
  --ple /path/to/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --consensus 2

# Useful options (defaults shown)
#   --consensus [N]                 (bare flag defaults to 5; requires N >= 2; incompatible with --dspine)
#   --consensus-strategy auto       (auto | deepconf | self_certainty | borda | mbr | majority | logprob | bon)
#   --consensus-portfolio diverse   (diverse | diverse_greedy_anchor | identical_t06 | temp_only)
#   --consensus-early-stop          (--no-consensus-early-stop to wait for all N streams)
#   --consensus-top-logprobs 20     (0..20 internal top-K logprobs for confidence weighting)
```

To bypass consensus for an individual request on a `--consensus` server, pass `{"vllm_xargs": {"consensus": 0}}` in the request JSON body. Note that streaming responses (`"stream": true`) buffer until consensus resolution completes and then emit the winning response.

---

## Qwen4-35B-A3B unified zero-execution results (`N = 1, 2, 4, 8`)

Evaluated with the exact same unified zero-execution selector across both benchmarks (exact BF16 KV cache, shared BF16 Engram, zero server-side code execution):

### 1. LiveCodeBench `v6` (`N = 175`)

| Checkpoint | `N = 1` (Single Stream) | `--consensus 2` | `--consensus 4` | `--consensus 8` | Best Δ vs `N = 1` |
|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B BF16** (`69.1 GB`) | `76.57%` (`134/175`) | `80.00%` (`140/175`, `+3.43 pp`) | `82.29%` (`144/175`, `+5.71 pp`) | **`85.14%`** (`149/175`, **`+8.57 pp`**) | **`+8.57 pp`** |
| **Qwen4-35B-A3B `dondon` 8 GB (`IQ2_XXS`)** | `54.29%` (`95/175`) | **`60.57%`** (`106/175`, **`+6.29 pp`**) | `59.43%` (`104/175`, `+5.14 pp`) | **`60.57%`** (`106/175`, **`+6.29 pp`**) | **`+6.29 pp`** |

### 2. 3D Voxel Pirate Cove (`Three.js` HTML)

| Checkpoint | `--consensus 2` | `--consensus 4` | `--consensus 8` | Console / Blank Failures | Interactive 4-Way Compare (`N = 1, 2, 4, 8`) |
|---|---|---|---|---:|---|
| **Qwen4-35B-A3B BF16** | `49,565 B` (`22,494` voxels, `16m 22s`) | `59,928 B` (`26,217` voxels, `30m 17s`) | `46,448 B` (`19,962` voxels, `36m 40s`) | **`0 / 3`** (`err=0`, `blank=False`) | [HTML file](docs/consensus/qwen4-bf16-pirate-cove-consensus-compare.html) · [Live preview](https://htmlpreview.github.io/?https://github.com/the-kaitchup/kaiLLM/blob/main/docs/consensus/qwen4-bf16-pirate-cove-consensus-compare.html) |
| **Qwen4-35B-A3B `dondon` 8 GB (`IQ2_XXS`)** | `30,039 B` (`18m 32s`) | `31,070 B` (`50,605` voxels, `32m 57s`) | `22,680 B` (`18m 13s`) | **`0 / 3`** (`err=0`, `blank=False`) | [HTML file](docs/consensus/qwen4-dondon-8gb-pirate-cove-consensus-compare.html) · [Live preview](https://htmlpreview.github.io/?https://github.com/the-kaitchup/kaiLLM/blob/main/docs/consensus/qwen4-dondon-8gb-pirate-cove-consensus-compare.html) |

## Takeaways and caveats

- **Strong coding gains with zero test execution:** On LiveCodeBench `v6` (`175` problems), BF16 scales monotonically from `76.57%` (`N = 1`) to **`85.14%` (`+8.57 pp`)** at `N = 8`, and 8 GB `dondon` (`IQ2_XXS`) jumps **`+6.29 pp` (`54.29% → 60.57%`)** already at `N = 2`.
- **Clean long-artifact rendering:** All `6 / 6` Voxel Pirate Cove scenes (`N = 2, 4, 8` for both BF16 and 8 GB `dondon`) rendered cleanly in headless Chromium with `0` JavaScript/WebGL console errors and `0` blank frames.
- **Cost & memory:** `--consensus 2` gives the best accuracy-per-compute knee on low-bit checkpoints (capturing the full `+6.29 pp` gain on `dondon` 8 GB), while higher `N` continues to scale on high-precision models at higher latency and `N×` decode KV-cache usage.
