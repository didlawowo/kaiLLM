# Qwen4: packed QSA K/V cache

`KAILLM_QWEN4_QSA_KV_PACKING` stores the main K/V cache of the QSA layers in fewer bytes, on top of
`--kv-cache-dtype fp8`. It is off by default: nothing changes for a served model until it is set.

| Value | K | V | Bytes per token and KV head (256 values) |
|---|---|---|---|
| `off` (default) | fp8 | fp8 | 512 |
| `fp4` | 4-bit | 4-bit | 272 |
| `k8v4` | fp8 | 4-bit | 392 |

Values are e2m1 (0, 0.5, 1, 1.5, 2, 3, 4, 6, signed), two per byte, with one fp8-e4m3 scale per
block of 32. The sparse-attention index cache is not packed. An unknown value is an error, and so
is any K/V dtype other than fp8.

## Measured on an RTX 3090 (Qwen4-35B-A3B, 5 GiB of K/V cache)

| | `off` | `fp4` |
|---|---|---|
| Tokens held on the card | 330,048 | 527,106 |
| Full 131,072-token requests | 2.52 | 4.02 |
| Three 125k conversations, ~500 new tokens per turn: total output | 74 tok/s | 99 tok/s |
| Same: worst time to first token | 9.2 s | 5.8 s |
| Same: median decode per conversation | 6.1 ms/token | 8.9 ms/token |
| 60k-token recall | 40/40 | 40/40 |

One pass per setting. With `fp8`, the three conversations do not fit together: one is parked in host
memory while the others decode, which is why each decodes faster and the total is lower.

Parking keeps working with `fp4`: five 110k conversations, more than the card holds, each with four
hidden numbers. After the others had filled the cache, 536,000 tokens were loaded back from host
memory and every conversation still gave its four numbers (20/20); reloading took 2.4 to 21 s against
59 to 70 s for the first prefill, measured while another client was using the server. A private
22-task tool-call bench scores 9/22 with `fp4`, as with `off`.

Kernel time per layer, `off` / `fp4` / `k8v4`: decode of 8 rows 137 / 172 / 159 us, prefill of
2,048 rows 4.5 / 7.9 / 22.7 ms. `k8v4` prefills about five times slower for no measurable quality
gain; `fp4` is the one to use.

## Limits

- The fused prepare only writes plain fp8, so a packed cache turns it off: both
  `KAILLM_QWEN4_QSA_PREPARE_CUDA` on sm_86 and the built-in one on sm_89 and later (cost there not
  measured).
- BF16 models on sm_80 or later only; the sm_75 path refuses a packed cache.
- The host-memory budget of K/V parking (`kv_parking.py`) still counts fp8 bytes, so it asks for more
  host memory than `fp4` needs.

## Checks

`tests/test_qwen4_qsa_kv_packing.py` covers the option and the layouts, and
`tests/test_qwen4_qsa_fp4_kv.py` the host reference. `tests/gpu/check_qwen4_qsa_kv_packed.py`
compares the kernels with it on a free card: stored bytes, attention output, timing.
