# Qwen4 on sm86: fused QSA prepare with an fp8 cache

Status (16/12/2026): **written and tested on CPU, never run on a GPU, off by default.** Nothing
changes for the served model until `KAILLM_QWEN4_QSA_PREPARE_CUDA=auto` is set, and that should
only happen after the GPU check below has passed on a free RTX 3090.

## Why this kernel

No trace of the served setting exists yet (see [qwen4-sm86-profiling.md](qwen4-sm86-profiling.md)),
so the choice comes from reading the r13 code:

- each of the 10 QSA layers runs `_run_qsa` as an eager break of the CUDA graphs, so every kernel
  it launches costs a CPU launch on every decode step;
- the release fuses the whole preparation of a QSA layer into one Triton launch (`qsa_prepare`:
  indexer Q norm/RoPE, K compression, raw-state ring, main QK-norm/RoPE, gate copy, main K/V
  cache write), but turns it off below sm_89 with an fp8 cache, because Triton cannot emit an
  `fp8e4nv` pointer there;
- the 3090 therefore takes the unfused path: Gemma RMSNorm, RoPE, compression and cache-row
  stores for the indexer, the separate QK-norm/RoPE/gate kernel, then `reshape_and_cache` for
  the main cache. About a dozen launches per layer instead of one (counted in the code, not measured).

This is a launch-count lever, not a bandwidth one. Whether it shows on the token rate depends on
how much of a decode step is spent waiting between kernels, which only a trace or the grid will
tell (kernel time / span, profiling page §5).

## What it does

`runtime-source/vllm_gguf_plugin/qwen4/qsa_prepare_sm86_kernel.py` is a copy of the release
kernel with one change: the main cache is passed as its `uint8` storage and `_encode_e4m3` writes
the E4M3FN bytes with integer arithmetic. Same value as the release fp8 branch,
`fp8(x.to(bf16).to(fp32) / scale)`: round half to even, saturate to ±448 (like
`cvt.rn.satfinite` and `reshape_and_cache`), NaN to `0x7F` with its sign. Everything else (the
indexer work, the main Q, the gate) is the release code unchanged.

`runtime-source/vllm_gguf_plugin/qwen4/qsa_prepare_sm86.py` holds the rules, with no Triton or
vLLM import (tested on CPU): mode, selection, NumPy mirror of the encoder, fallback.

`runtime_patches._patch_qsa_prepare_sm86()` (called by `install()`, idempotent):

- wraps `Qwen4ExpQSAAttention.__init__` after the sm_75 wrapper and turns
  `use_fused_qsa_prepare` on when all of these hold: mode `auto`, compute capability exactly 8.6,
  main cache fp8 (`uint8` storage), BF16 model, release QK-norm/RoPE/gate and pre-indexer fusions
  both on, release fusion off, and a one-time GPU self-test of the encoder (every BF16 value and
  every rounding tie, compared with PyTorch's saturating fp8 cast) passed;
- replaces the indexer's `qsa_prepare` name: an fp8 cache on an enabled process goes to the sm86
  kernel, everything else to the release launcher, unchanged.

## Setting

| `KAILLM_QWEN4_QSA_PREPARE_CUDA` | Effect |
|---|---|
| unset, empty, `off`, unknown value | release behaviour, nothing patched (unknown values log a warning) |
| `auto` | sm86 kernel on a 3090 with an fp8 cache; any other case keeps the release path and logs why once |

Rollback: remove the variable (or set `off`) in `extraEnv`, no image rebuild.

## Fallback and its limits

- Self-test failed, or a condition missing: the layer keeps the release unfused path, logged once.
- The sm86 launch raises (Triton compilation, resources): one ERROR log with the trace, then every
  call runs the release kernel on a BF16 scratch cache and writes the fp8 bytes with PyTorch
  (`write_fp8_rows`, no host sync). Same bytes at scale 1, a few more launches.
  The layer flag is not flipped back: `torch.compile` has already traced `forward` with it, and a
  flipped flag would hand `_run_qsa` no K/V.
- Not covered: an asynchronous CUDA fault inside the kernel (illegal address) is not a Python
  exception and stops the process like any other kernel fault. The GPU check below is there to
  rule it out before `auto` is set anywhere.

## Checks

- CPU (Mac): `python -m pytest -q tests/test_qwen4_qsa_prepare_sm86.py`: mode parsing, selection by
  architecture, NumPy encoder against PyTorch's cast on every BF16 value, ties and several scales,
  fp8 row write (skipped slots, slot 0, transposed cache), BF16-scratch fallback, dispatch and
  single error log, hook off/auto/idempotent.
- GPU, **not run yet**, on a free 3090 inside the kaiLLM image (never the card serving
  production):

  ```
  CUDA_VISIBLE_DEVICES=<free sm_86 card> PYTHONPATH=runtime-source python tests/gpu/check_qwen4_sm86_kernel.py
  ```

  It compares the sm86 kernel on a `uint8` cache with the release kernel on a BF16 cache, at 5,
  64 and 4100 tokens (both Q tilings), scale 1 and other scales: indexer Q, compressed cache,
  raw-state ring, main Q and gate bit for bit; main cache bytes equal to `fp8(bf16 / scale)`
  (exact at scale 1; at most one code apart on 1e-4 of the bytes otherwise, where Triton's
  division rounds differently); and the fallback gives the same bytes.

## What remains to measure (main session)

One lever at a time, after the GPU check, on an r14 image carrying this hook:

1. `auto` against `off` on the same image: served grid (short / 16k / 64k at c1, c2, c4), 128-token
   probe, 4 × 60k rotation, ladder L1-L15, and the 32k/128k protocol;
2. a decode trace with and without (`tools/qwen4_kernel_profile.py`): `qsa_prepare` should replace
   the indexer prepare, norm/RoPE/gate and cache-write families, and kernel time / span should rise;
3. quality: the cache bytes are those of the release fp8 path, so the ladder should not move; a
   drop means a bug, not noise.
