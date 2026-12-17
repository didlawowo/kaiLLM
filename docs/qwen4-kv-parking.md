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
  dtypes for Qwen4-Exp before vLLM starts. The QSA path has its own 4-bit cache, set on top of fp8:
  [`KAILLM_QWEN4_QSA_KV_PACKING`](qwen4-qsa-kv-packing.md).
- **fp8 (`--kv-cache-dtype fp8`): supported by the QSA path.** Below sm_89 (RTX 30xx) the cache is stored as
  bytes and decoded by the kernel; from sm_89 it is viewed as `float8_e4m3fn`. The indexer follows the dtype;
  the GDN states keep their own dtype. The scales are the defaults (1.0): values above 448 saturate, so the
  quality cost must be measured before use. `--kv-cache-dtype-skip-layers` keeps chosen layers in BF16.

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
- fp8 quality with default scales.
