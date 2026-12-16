# Qwen4-35B-A3B on sm86: grouped MoE, QSA tiles, expert offload

Status: written from the decode trace of the served model (Qwen4-35B-A3B Q2_K_S chimachima kaiPTQ on an
RTX 3090) and from the code of this plugin. **None of the three switches has been measured on a GPU
yet.** All three are off by default; the CPU rules are tested (`tests/test_qwen4_moe_grouped.py`,
`tests/test_qwen4_qsa_tiles_sm86.py`, `tests/test_qwen4_moe_offload.py`), and each switch comes
with a GPU script that checks parity and measures it on an idle card.

## What the trace says

The routed experts of this model are **ITQ** stages (`Qwen4ITQExperts`, `ITQExpertStage`), not the GGUF
`moe_vec` path: E=256, top_k=8, gate_up 1024x2048 (act_div 8), down 2048x512, about 1 MB of weights per
expert and layer. Decode time by kernel, before this change:

| Kernel                                   | Share  |
|------------------------------------------|--------|
| `itq_moe_gemv_all_fast_kernel<4>`        | 24.6 % |
| dense `mmvq_dual`                        | ~22 %  |
| `_compact_gemv`                          | 14.2 % |
| `itq_moe_gemv_grouped` (BM 8)            | 1.5 %  |
| QSA split-k / merge                      | 1.1 % / 0.6 % |

`_qwen4_itq_gemv` picks split-k for R <= 32 routes, the grouped kernel only for V2-heavy stages at
R >= 256, and `all_fast` everywhere between: a decode batch of 5 to 31 tokens (R = 40..248 routes,
several sessions or MTP drafts) reads each expert once per route.

## A. Grouped MoE for 33..255 routes (`KAILLM_QWEN4_MOE_GROUPED`)

| Variable                                  | Default | Effect                                                  |
|-------------------------------------------|---------|---------------------------------------------------------|
| `KAILLM_QWEN4_MOE_GROUPED`                | `off`   | `auto`: sm86 only; `on`: any card                        |
| `KAILLM_QWEN4_MOE_GROUPED_MIN_R`          | 33      | below: split-k, unchanged                               |
| `KAILLM_QWEN4_MOE_GROUPED_MAX_R`          | 255     | above: the existing dispatch, unchanged                 |
| `KAILLM_QWEN4_MOE_GROUPED_BM8_MIN_R`      | 128     | BM 4 tiles below, BM 8 from here                         |

The routes are sorted by expert on the GPU (`sort_and_build_tiles_small`, one block, graph-safe) and
`itq_moe_gemv_grouped<BM>` reads each expert's weights once per tile of BM routes. Same quantisation,
same routing, same output rows (each route writes its own row), same fp32 accumulators. The choice
depends on shapes only, so it is stable under CUDA graphs. The first failure logs an error and the
process goes back to the current dispatch.

The gain depends on routes sharing an expert. At R=64 over 256 experts few do, and an upstream comment
only found the grouped kernel faster at R >= 256 on V2: this is why the switch is off until measured.

    CUDA_VISIBLE_DEVICES=<idle card> $PY tests/gpu/check_qwen4_moe_grouped.py --v4-only

Pass: every row within 1e-3 of the current dispatch; the timing line says current vs BM 4 vs BM 8 per
pattern, with the measured routes per expert.

## B. QSA attention tiles for sm86 (`KAILLM_QWEN4_QSA_TILES`)

| Variable                        | Default | Effect                                                         |
|---------------------------------|---------|----------------------------------------------------------------|
| `KAILLM_QWEN4_QSA_TILES`        | `off`   | `auto`: sm86 only; `on`: any card                               |
| `KAILLM_QWEN4_QSA_TILES_FILE`   | unset   | tile table written by the sweep; without it nothing is installed |

Upstream `ops/qsa.py:_select_config` has tables for sm_120 and sm_90; sm86 takes the default table
("tuned on GB300"). The hook guesses nothing: it applies the entries of the sweep, only when the bound
arguments of `_select_config` match an entry exactly, and only on keys the upstream result already
carries. Any other call, an unknown result shape or a failure keeps the upstream tiles. The fused
`qsa_prepare_sm86` work (PR #7) is a separate kernel and is not touched.

    CUDA_VISIBLE_DEVICES=<idle card> $PY tests/gpu/check_qwen4_qsa_tiles_sm86.py --inspect
    CUDA_VISIBLE_DEVICES=<idle card> $PY tests/gpu/check_qwen4_qsa_tiles_sm86.py --kv fp8 --write /tmp/qsa-tiles-sm86.json

`--inspect` prints the signature and source of `_select_config` first: check the attention shapes
(`--q-heads`, `--kv-heads`, `--head-dim`, `--page-size`, `--width`) against the served model before
the sweep. A candidate that changes the output is reported `FAIL` and never kept; one is kept only when
at least `--min-gain` (1.05) faster. Scenarios that `_select_config` cannot tell apart (same scalar
arguments) share one entry: tiles are kept only if they are never slower in any of them.
`--phases decode,prefill` also sweeps `use_prefill_config=True`. QSA was 1.7 % of decode in the trace:
expect little in decode, more in long prefill.

## C. Expert offload to pinned host memory (`KAILLM_QWEN4_MOE_OFFLOAD`)

| Variable                                     | Default | Effect                                                      |
|----------------------------------------------|---------|-------------------------------------------------------------|
| `KAILLM_QWEN4_MOE_OFFLOAD`                   | `off`   | `auto`/`on`: place experts from the profile (`on` logs errors) |
| `KAILLM_QWEN4_MOE_PROFILE_OUT`               | unset   | count routes into this JSON file (any mode)                  |
| `KAILLM_QWEN4_MOE_PROFILE_IN`                | unset   | profile used for the placement                               |
| `KAILLM_QWEN4_MOE_PROFILE_EVERY_S`           | 600     | profile save period                                          |
| `KAILLM_QWEN4_MOE_HOT_COVERAGE`              | 0.95    | share of decode routes kept in VRAM per layer                |
| `KAILLM_QWEN4_MOE_PREFILL_WEIGHT`            | 0       | weight of prefill routes in the score                        |
| `KAILLM_QWEN4_MOE_HOST_RESERVE_GIB`          | 8       | host memory left free after the move                         |
| `KAILLM_QWEN4_MOE_VRAM_MARGIN_MIB`           | 256     | VRAM left free while building the hot buffer                 |
| `KAILLM_QWEN4_MOE_MIN_ROUTES`                | 1000    | a layer with fewer counted routes keeps every expert         |

Two steps. **Profile**: with `PROFILE_OUT`, the routes of each layer are counted on the GPU
(`index_add_`, decode and prefill apart; skipped routes go to a spare bin) and saved by a background
thread without synchronising the serving stream (copy on a side stream, event polled). The first save
comes after `PROFILE_EVERY_S` (at least 300 s), past the CUDA graph capture of the start, and one at
exit; the cost is two small kernels per MoE layer.
**Placement**: at the next start with `PROFILE_IN`, each layer keeps the experts that cover
`HOT_COVERAGE` of its decode routes in a new VRAM buffer; the others go to pinned host memory, read by
the same kernels through UVA (the 64-bit per-expert offsets point into either buffer). Weights,
formats and kernels are unchanged.

Memory checks before each allocation: the whole move is refused unless the host keeps
`HOST_RESERVE` free (the tighter of `MemAvailable` and the cgroup limit); a stage is skipped unless
the hot buffer fits in free VRAM minus `VRAM_MARGIN`. A stage that fails keeps its VRAM copy and the
remaining stages stay in VRAM. Already offloaded stages are never moved twice.

**Budget** (about 1 MB per expert and layer, L MoE layers):

- VRAM freed: about `0.25 x 256 x L` MB when a quarter of the experts is cold (about 2.5 GiB for 40 layers).
- Pinned host memory used: the same amount, plus `HOST_RESERVE` left free.
- PCIe per decode token: `8 x (1 - HOT_COVERAGE) x L` cold experts read, about 0.4 MB per layer at 95 %
  (about 16 MB per token for 40 layers, at least 0.6 ms on PCIe 4.0 x16, more on narrower links).
- **Prefill reads every expert of every layer** (`_qwen4_itq_prefill` decodes them all by chunks):
  every prefill pass reads all cold experts over PCIe (about 2.5 GiB per pass at 25 % cold, about
  0.1 s on PCIe 4.0 x16). Long prompts pay it once per chunk.

Use it only when the freed VRAM buys more than this costs (a longer KV cache, a second model).

    CUDA_VISIBLE_DEVICES=<idle card> $PY tests/gpu/check_qwen4_moe_offload.py

Pass: bit-identical rows before and after the split; the timing compares routes on hot experts with
routes on cold ones (the PCIe cost per stage call).

## Rollback

Unset the variables or set them to `off`: `KAILLM_QWEN4_MOE_GROUPED=off`, `KAILLM_QWEN4_QSA_TILES=off`,
`KAILLM_QWEN4_MOE_OFFLOAD=off` and no `KAILLM_QWEN4_MOE_PROFILE_OUT`. Nothing is written to the weights or
the cache; a restart is enough.

## Limits

- No gain is measured; each switch is to be judged on an idle card first, then on the serving grid
  (short / 16k / 64k at 1, 2 and 4 sessions) with the same options and quality ladder.
- A: only for R in 33..255; the order of routes within an expert is not deterministic, rows are.
- B: the shape of `_select_config`'s result was not readable here (upstream source not in this repo);
  the hook adapts to dict or named-tuple results and leaves anything else upstream.
- C: the profile is per model (keyed by layer count); a profile from another workload places experts
  for that workload. The non-fused path (Turing) is not counted.
