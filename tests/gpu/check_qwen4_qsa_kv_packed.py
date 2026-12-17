# SPDX-License-Identifier: Apache-2.0
"""Packed QSA K/V cache (KAILLM_QWEN4_QSA_KV_PACKING) against the host reference, then its speed.

For each layout (fp4, k8v4), at the size of Qwen4-35B-A3B (2 KV heads, 256 values):

1. ``store_packed_kv`` through a paged cache with shuffled slots, padding rows and negative
   slots must write the bytes of ``qsa_fp4_kv.pack`` (torch e4m3 for an fp8 K) and leave every
   other cell untouched;
2. ``qsa_sparse_paged_attention`` over that cache must match the same attention computed in
   float32 from the dequantized values;
3. on a card, the median time of both next to plain fp8, and no kernel compiled by the first
   writes after the startup warmup.

The Triton interpreter gets the attention kernel wrong even on a plain BF16 cache, so without a
card only the writes are checked.

Never on a card that is serving:

    CUDA_VISIBLE_DEVICES=<free card> $PY tests/gpu/check_qwen4_qsa_kv_packed.py
    TRITON_INTERPRET=1 $PY tests/gpu/check_qwen4_qsa_kv_packed.py --device cpu   # fp4 writes only
"""

from __future__ import annotations

import argparse
import statistics
import sys

import torch

from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_kv_packing as packing
from vllm_gguf_plugin.qwen4 import qsa_fp4_kv

HEADS, DIM, QUERY_HEADS, PAGE = 2, 256, 16, 16
# Per-tensor fp8 scales: only a half kept in fp8 may use them.
K_SCALE, V_SCALE = 0.5, 0.25


def fp8_bytes(x: torch.Tensor) -> torch.Tensor:
    return x.float().clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


def expected_cells(k: torch.Tensor, v: torch.Tensor, mode: str):
    """(cell bytes, dequantized K, dequantized V), all from the host reference."""
    packed, scales = qsa_fp4_kv.pack(torch.stack((k, v), dim=1))
    scales = scales.view(torch.uint8)
    values = qsa_fp4_kv.unpack(packed, scales.view(torch.float8_e4m3fn)).float()
    if mode == packing.FP4:
        cells = torch.cat((packed[:, 0], packed[:, 1], scales[:, 0], scales[:, 1]), dim=-1)
        return cells, values[:, 0], values[:, 1]
    k8 = fp8_bytes(k / K_SCALE)
    return torch.cat((k8, packed[:, 1], scales[:, 1]), dim=-1), k8.view(torch.float8_e4m3fn).float() * K_SCALE, values[:, 1]


def attention_reference(q, k, v, indices, gate):
    """Dense softmax over the selected tokens, in float32 on the host."""
    group = q.shape[1] // k.shape[1]
    rows = []
    for row in range(q.shape[0]):
        chosen = indices[row, : indices[row, -1]].long()
        keys = k[chosen].repeat_interleave(group, dim=1).transpose(0, 1)
        values = v[chosen].repeat_interleave(group, dim=1).transpose(0, 1)
        scores = torch.einsum("hd,hnd->hn", q[row].float(), keys) * q.shape[2] ** -0.5
        rows.append(torch.einsum("hn,hnd->hd", scores.softmax(-1), values))
    return torch.stack(rows) * gate.float().sigmoid()


def median_us(fn, iters: int) -> float:
    for _ in range(5):
        fn()
    samples = []
    for _ in range(iters):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(samples)


def check_store(mode: str, tokens: int, amplitude: float, dev: torch.device) -> bool:
    gen = torch.Generator().manual_seed(int(amplitude * 1000))
    k, v = ((torch.randn(tokens, HEADS, DIM, generator=gen) * amplitude).to(torch.bfloat16) for _ in range(2))
    k[0] = v[0] = 0.0
    layout = packing.packed_layout(mode, DIM)
    blocks = tokens // PAGE + 3
    cache = torch.full((blocks, HEADS, PAGE, layout.content_bytes), 0xA5, dtype=torch.uint8, device=dev)
    slots = torch.randperm(blocks * PAGE, generator=gen)[:tokens]
    slots[3] = -1
    want = cache.cpu().transpose(1, 2).reshape(blocks * PAGE, HEADS, -1).clone()
    cells, _, _ = expected_cells(k, v, mode)
    want[slots[slots >= 0]] = cells[slots >= 0]
    pad = torch.full((5, HEADS, DIM), 7.0, dtype=torch.bfloat16)
    packing.store_packed_kv(torch.cat((k, pad)).to(dev), torch.cat((v, pad)).to(dev), cache, slots.to(dev), layout, K_SCALE)
    got = cache.cpu().transpose(1, 2).reshape(blocks * PAGE, HEADS, -1)
    bad = int((got != want).sum())
    print(f"{mode} store amplitude {amplitude:g}: {'ok' if not bad else 'FAIL'} ({bad}/{want.numel()} bytes differ)", flush=True)
    return not bad


def compiled_variants(kernel) -> int:
    """Number of compiled variants Triton holds for a kernel, on every device."""
    caches = getattr(kernel, "device_caches", None)
    if caches is not None:
        return sum(len(entry[0]) for entry in caches.values())
    return sum(len(entry) for entry in kernel.cache.values())


def check_store_warmup(mode: str, dev: torch.device) -> bool:
    """After the startup warmup, the first write must not compile anything."""
    layout, kernel = packing.packed_layout(mode, DIM), packing._qsa_store_packed_kernel
    cache = torch.zeros((4097, HEADS, PAGE, layout.content_bytes), dtype=torch.uint8, device=dev)
    before = compiled_variants(kernel)
    packing.warmup_store_packed_kv(cache, layout)
    warmed = compiled_variants(kernel) - before
    for rows in (1, 7, 64):
        x = torch.ones((rows, HEADS, DIM), dtype=torch.bfloat16, device=dev)
        packing.store_packed_kv(x, x, cache, torch.arange(rows, device=dev), layout, K_SCALE)
    late = compiled_variants(kernel) - before - warmed
    print(f"{mode} store warmup: {'ok' if warmed and not late else 'FAIL'} "
          f"({warmed} compiled at startup, {late} on the first writes)", flush=True)
    return bool(warmed) and not late


def attention_case(rows: int, ctx: int, width: int, dev: torch.device):
    gen = torch.Generator().manual_seed(rows)
    k, v = ((torch.randn(ctx, HEADS, DIM, generator=gen) * 0.5).to(torch.bfloat16) for _ in range(2))
    # A few keys follow the query so the softmax is not flat.
    q = torch.randn(rows, QUERY_HEADS, DIM, generator=gen).to(torch.bfloat16)
    gate = torch.randn(rows, QUERY_HEADS, DIM, generator=gen).to(torch.bfloat16)
    valid = min(width, ctx)
    indices = torch.full((rows, width + 1), -1, dtype=torch.int32)
    for row in range(rows):
        indices[row, :valid] = torch.randperm(ctx, generator=gen)[:valid].sort().values.to(torch.int32)
    indices[:, width] = valid
    blocks = ctx // PAGE + 1
    table = torch.randperm(blocks, generator=gen)[: ctx // PAGE]
    slots = (table[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)
    table = table.to(torch.int32)[None].expand(rows, -1).contiguous()
    return {"q": q, "k": k, "v": v, "gate": gate, "indices": indices, "table": table, "slots": slots, "blocks": blocks}


def check_attention(mode: str, rows: int, ctx: int, width: int, prefill: bool, iters: int, dev) -> tuple[bool, float]:
    c = attention_case(rows, ctx, width, dev)
    layout = packing.packed_layout(mode, DIM)
    content = 2 * DIM if layout is None else layout.content_bytes
    cache = torch.zeros((c["blocks"], HEADS, PAGE, content), dtype=torch.uint8, device=dev)
    cells = cache.transpose(1, 2)
    if layout is None:
        scales = {"k": K_SCALE, "v": V_SCALE}
        k8, v8 = (fp8_bytes(c[x] / scales[x]) for x in "kv")
        host = torch.cat((k8, v8), dim=-1)
        k_ref, v_ref = (x.view(torch.float8_e4m3fn).float() * s for x, s in ((k8, K_SCALE), (v8, V_SCALE)))
        k_cache, v_cache = cells.split(DIM, dim=-1)
    else:
        host, k_ref, v_ref = expected_cells(c["k"], c["v"], mode)
        k_cache, v_cache = packing.split_packed(cache, layout)
    slots = c["slots"].to(dev)
    cells[slots // PAGE, slots % PAGE] = host.to(dev)
    out = torch.zeros_like(c["q"]).to(dev)
    args = (c["q"].to(dev), k_cache, v_cache, c["indices"].to(dev), c["table"].to(dev),
            torch.arange(rows, dtype=torch.int32, device=dev), prefill, out)
    kwargs = {"k_scale": K_SCALE, "v_scale": V_SCALE, "output_gate": c["gate"].to(dev)}
    if layout is not None:
        kwargs["packed"] = layout

    def run():
        qsa_ops.qsa_sparse_paged_attention(*args, **kwargs)

    run()
    sample = slice(0, min(rows, 8))
    want = attention_reference(c["q"][sample], k_ref, v_ref, c["indices"][sample], c["gate"][sample])
    error = float((out[sample].float().cpu() - want).abs().max() / want.abs().max())
    ok = error < 1e-2
    micros = median_us(run, iters) if dev.type == "cuda" else float("nan")
    store = float("nan")
    if dev.type == "cuda" and layout is not None:
        k, v = c["k"][:rows].to(dev), c["v"][:rows].to(dev)
        store = median_us(lambda: packing.store_packed_kv(k, v, cache, slots[:rows], layout, K_SCALE), iters)
    print(f"{mode:5} rows={rows:<5} ctx={ctx} {'prefill' if prefill else 'decode'}: "
          f"{'ok' if ok else 'FAIL'} error {error:.1e}, read {micros:.1f} us, write {store:.1f} us", flush=True)
    return ok, micros


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--modes", default=None, help="comma list (default: every layout the device can run)")
    parser.add_argument("--tokens", type=int, default=None)
    parser.add_argument("--ctx", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--rows", default=None)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    if cuda and not torch.cuda.is_available():
        print("FAIL: no CUDA device")
        return 1
    # The fp8 byte decode is inline PTX: the interpreter only runs the fp4 path.
    modes = (args.modes or ("off,fp4,k8v4" if cuda else "fp4")).split(",")
    tokens = args.tokens or (4096 if cuda else 8)
    ctx, width = args.ctx or 65536, args.width or 2048
    rows = [int(r) for r in (args.rows or "1,4,8,64,2048").split(",")]
    ok = True
    for mode in modes:
        if mode != packing.OFF:
            # First: the other checks compile the kernel themselves.
            if cuda:
                ok &= check_store_warmup(mode, dev)
            for amplitude in (1e-3, 3e-2, 1.0, 37.0, 900.0):
                ok &= check_store(mode, tokens, amplitude, dev)
    for count in rows if cuda else ():
        for mode in modes:
            ok &= check_attention(mode, count, ctx, width, count > 64, args.iters, dev)[0]
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
