# Qwen4-Exp: KV parking in host memory and KV-cache dtype

Status: established by reading the code of the pinned compatible vLLM (0.32.1rc1.dev399+gf3871c3cb) and of
this plugin. **Not measured on a GPU yet.** The checks below are CPU-tested (`tests/test_qwen4_kv_parking.py`).

## Parking (host-memory KV offload)

No new kernel is needed: vLLM's native KV offloading already handles the cache groups of Qwen4-Exp.

| Cache group (spec)                           | Parked? | Why                                                         |
|----------------------------------------------|---------|-------------------------------------------------------------|
| QSA main K/V (`FullAttentionSpec`)           | yes     | attention spec, prefix-cacheable                            |
| QSA compressed keys (`MLAAttentionSpec`)     | yes     | attention spec, prefix-cacheable                            |
| GDN / PLE short-conv states (`MambaSpec`)    | yes     | `align` mamba mode, selected by vLLM with prefix caching    |
| QSA key ring (`CircularBufferSpec`)          | no      | `prefix_cacheable=False`: refilled after the hit            |

Cache hits land on block boundaries, which are multiples of the QSA compression ratio: the ring holds no open
group there, and the request refills it from the boundary, exactly as with plain `--enable-prefix-caching`.

Enable it with:

```
kaillm serve MODEL.gguf --enable-prefix-caching --kv-parking-gib 6.5 ...
```

`--kv-parking-gib` adds `--kv-offloading-size 6.5 --kv-offloading-backend native`. A raw
`--kv-offloading-size` passed in `--extra-vllm-args` goes through the same checks. The command is refused when:

- prefix caching is off (parking reloads blocks on a prefix-cache hit, and GDN states are only kept in `align` mode);
- `VLLM_USE_SIMPLE_KV_OFFLOAD` is set (SimpleCPUOffloadConnector is not verified on hybrid groups);
- the backend is not `native`;
- the requested size does not fit the container memory (Engram table + engine + parking + one
  conversation in flight + margin, against the cgroup limit or 26 GiB when unreadable);
- a `--kv-cache-dtype` forwarded in `--extra-vllm-args` is not a QSA dtype (it would override the
  plugin's own flag in vLLM), or `--kv-offloading-size` is forwarded without a positive value;
- the model is not Qwen4-Exp.

Keep `prefix_cache_retention_interval` at its default (0): only the semantic checkpoints are kept, so one or
two GDN states per conversation are parked.

## KV-cache dtype

- **TurboQuant and packed dtypes: not possible without new QSA kernels.** The QSA attention runs its own
  kernels and raises `NotImplementedError("Qwen4Exp QSA requires a BF16 or FP8-e4m3 main KV cache")` for any
  other `cache_dtype`, and for a `kv_cache_scheme` (`models/qwen4_exp/nvidia/qsa.py`). TurboQuant's layer
  selection also needs `layer_types` in the config (`turboquant/config.py`). `kaillm serve` now refuses these
  dtypes for Qwen4-Exp before vLLM starts.
- **fp8 (`--kv-cache-dtype fp8`): supported by the QSA path, checked by reading the code (not measured).**
  - Below sm_89 (RTX 3090 is sm_86) the cache is a `uint8` tensor: `reshape_and_cache_flash` writes e4m3
    bytes (saturating conversion of `x / scale`) and the QSA kernel decodes each byte in registers
    (`_maybe_dequant` in `nvidia/ops/qsa.py`, exact for normal and subnormal values, scale folded into the
    softmax and output scales). From sm_89 the cache is viewed as `float8_e4m3fn`.
  - Only the main K/V of the 10 QSA layers change. **The indexer does not follow `--kv-cache-dtype`**: its
    cache dtype comes from `attention_config.indexer_kv_dtype` (`auto` = BF16 for Qwen4-Exp). Keep it at
    `auto` on a 3090: an fp8 indexer cache uses `torch.float8_e4m3fn`, which Triton cannot lower below sm_89.
    This is why fp8 saves 10,240 bytes per token, not 12,288.
  - The GDN states keep their own dtype (`mamba_ssm_cache_dtype`); the `align` prefix-caching mode and the
    parking copy the fp8 blocks as raw bytes, so both are dtype-agnostic.
  - Speed: on sm_86 with a `uint8` cache the fused QSA prepare kernel is disabled
    (`use_fused_qsa_prepare`), so each QSA layer runs the unfused norm + RoPE + cache-write path. The decode
    speed must be measured against BF16.
  - `--kv-cache-dtype-skip-layers` keeps chosen layers in BF16 (by layer index).
- **fp8 scales.** vLLM has no option to set or compute KV scales in this build: scales come only from a
  checkpoint `kv_cache_scheme`, which the QSA path refuses, so every layer runs with 1.0. K is normalized
  (`k_norm`) and stays well below 448, so saturation is unlikely for K; the risk is precision on small V
  values (e4m3 resolution near 0 at scale 1.0 is about 0.002). A per-layer calibration needs no new kernel:
  the write takes the layer buffers `_k_scale` / `_v_scale` and the kernel takes `_k_scale_float` /
  `_v_scale_float`, both per layer. It needs measured amax per QSA layer (amax / 448) on real prompts, set
  after weight loading and before graph capture. Not done here: no measurement is available.

## Memory cost

Per token: 24,576 bytes in BF16 (20,480 for the 10 QSA layers' K and V, the rest for the indexer and the
compressed cache). In fp8 only the main K/V halves: 14,336 bytes (+1,024 per layer kept in BF16).

Four conversations of 64k tokens, all parked at once (`kv_parking.host_budget`):

| KV dtype | `--kv-parking-gib` | Host total (Engram 10.7 + engine 4 + parking + 1 conversation in flight + 1 margin) |
|----------|--------------------|-------------------------------------------------------------------------------------|
| BF16     | 6.5                | about 23.7 GiB                                                                      |
| fp8      | 4.0                | about 20.6 GiB                                                                      |

Pinned host memory counts against the container memory limit. Four conversations of 128k in BF16 do not fit
26 GiB (`require_budget` refuses).

## Uncertainties (to check on a GPU)

- Greedy outputs with and without parking (same prompt, conversation evicted then resumed) must be identical.
- Only prompt tokens are parked (`offload_prompt_only`): on the next turn, the previous answer is recomputed.
- Parked blocks travel over the same PCIe link as Engram rows.
- Speculative decoding (MTP) with offloading: the ring capacity grows with the draft tokens; hits still land on
  block boundaries, but this combination has not been exercised.
- fp8 quality with default scales, and decode speed without the fused QSA prepare on sm_86.

## MTP draft (speculative decoding)

The draft's CUDA graph capture failed on the 3090 with vision and the pinned Engram table. Probable cause,
from the code (to confirm on a GPU): the draft loads after the target, the automatic GGUF expert offload sees
little free VRAM and sends the draft's routed experts to host RAM, and that MoE path copies expert ids to
the CPU inside the captured graph. Details and the fix: `runtime-source/vllm_gguf_plugin/qwen4/draft_graphs.py`.

- The draft's experts now stay in VRAM when they fit (free VRAM >= experts + 512 MiB). They come out of the
  KV pool. `KAILLM_QWEN4_MTP_EXPERT_OFFLOAD=1` restores the old placement;
  `KAILLM_QWEN4_MTP_EXPERT_MARGIN_MIB` changes the margin.
- If the draft's experts are in host RAM anyway, the draft runs eager (prefill and decode) instead of failing
  the capture; the target keeps its graphs. The log says `MTP draft CUDA graphs -> none`.
- `KAILLM_QWEN4_DRAFT_GRAPHS` overrides this: `auto` (default), `all` (stock vLLM), `decode` (draft prefill
  eager, draft decode captured), `none` (draft fully eager). Use `decode` then `none` if capture still fails.

## Prefill workspace and allocator (r12)

With the MTP draft loaded, the 3090 died at the first request: the QSA prefill indexer allocates its
worst-case logits workspace (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`, 512 MiB) on every prefill, while the card
had 469 MiB free and 531 MiB reserved but unused by PyTorch. Details:
`runtime-source/vllm_gguf_plugin/qwen4/prefill_workspace.py`.

- `KAILLM_QWEN4_PREFILL_WORKSPACE=auto` (default): the stock call first; on a CUDA OOM, free PyTorch's
  unused reserve and retry, then halve the workspace down to `KAILLM_QWEN4_PREFILL_WORKSPACE_MIN_MIB`
  (64 by default). The workspace only sets how many query rows are scored per chunk, so a smaller one gives
  the same selection. A lowered budget stays lowered; each recovery logs a WARNING with a counter. An OOM
  during a CUDA graph capture is never retried. `strict` restores the old behaviour (an OOM kills the
  engine), `off` uses the minimum budget from the start. Any other value stops the server at start-up.
- The allocator default is only set when **no parking** is in use: with `--kv-offloading-size` the server
  leaves `PYTORCH_CUDA_ALLOC_CONF` alone, because the kaiLLM notes advise against expandable segments with
  the offload connector parking uses, and that combination is not measured yet. Without parking,
  `kaillm serve` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before the server's first CUDA
  call, unless the container already sets `PYTORCH_CUDA_ALLOC_CONF` or `PYTORCH_ALLOC_CONF` (even empty).
  An invalid `KAILLM_QWEN4_PREFILL_WORKSPACE` now fails at the CLI, before the server starts.
- The stock budget is read with a fallback (`prefill_workspace.stock_budget_mib`): a release that renames
  `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` must not stop the server from starting, this path being a safety net.
- Metrics of the fallback, served through the engine process registry (vLLM collects it in `/metrics` with
  `PROMETHEUS_MULTIPROC_DIR`, see `vllm/v1/metrics/prometheus.py`):
  `kaillm_qwen4_prefill_workspace_recoveries_total{kind}` (`kind=retry` when freeing PyTorch's reserve was
  enough, `kind=smaller` when a smaller workspace was used) and
  `kaillm_qwen4_prefill_workspace_budget_mib` (workspace in use after the last recovery). Without
  `prometheus_client` the module is inert; a metric never breaks a prefill.
