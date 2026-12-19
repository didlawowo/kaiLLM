"""SM86 sparse MQA kernels. One 272-byte row per token, 256 K + 256 V."""
import torch
import triton
import triton.language as tl


@triton.jit
def _encode(v, inv):
    x = tl.abs(v) * inv
    return ((x > .25).to(tl.int32) + (x >= .75).to(tl.int32)
            + (x > 1.25).to(tl.int32) + (x >= 1.75).to(tl.int32)
            + (x > 2.5).to(tl.int32) + (x >= 3.5).to(tl.int32)
            + (x > 5.).to(tl.int32) + tl.where(v < 0, 8, 0))


@triton.jit
def _write(K, V, Slots, Cache, KS, VS, BS, RS, PAGE: tl.constexpr, NP):
    t = tl.program_id(0)
    g = tl.program_id(1)
    slot = tl.load(Slots + t).to(tl.int64)
    if slot < 0 or slot >= NP * PAGE:
        return
    row = Cache + (slot // PAGE) * BS + (slot % PAGE) * RS
    d = tl.arange(0, 16)
    offset = (g % 8) * 32 + 2 * d
    if g < 8:
        lo = tl.load(K + t * KS + offset).to(tl.float32)
        hi = tl.load(K + t * KS + offset + 1).to(tl.float32)
    else:
        lo = tl.load(V + t * VS + offset).to(tl.float32)
        hi = tl.load(V + t * VS + offset + 1).to(tl.float32)
    peak = tl.max(tl.maximum(tl.abs(lo), tl.abs(hi)), 0)
    e = tl.where(peak == 0., 0, tl.maximum(-126, (peak.to(tl.int32, bitcast=True) >> 23) - 129))
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
    packed = _encode(lo, inv) | (_encode(hi, inv) << 4)
    tl.store(row + g * 16 + d, packed.to(tl.uint8))
    tl.store(row + 256 + g, (e + 127).to(tl.uint8))


@triton.jit
def _decode(Cache, base, valid, d, side: tl.constexpr):
    p = Cache + base[:, None]
    b = tl.load(p + side * 128 + d[None, :] // 2, valid[:, None], 0).to(tl.int32)
    e = tl.load(p + 256 + side * 8 + d[None, :] // 32, valid[:, None], 127).to(tl.int32)
    c = (b >> (4 * (d[None, :] % 2))) & 15
    a = c & 7
    mag = tl.where(a < 5, a * .5, tl.where(a == 5, 3., tl.where(a == 6, 4., 6.)))
    return tl.where(c >= 8, -mag, mag) * (e << 23).to(tl.float32, bitcast=True)


@triton.jit
def _attend(Q, Cache, Table, Req, Ids, Out, SCALE, BS, RS, TS, QS, HS,
            NP, NR, NC, PAGE: tl.constexpr, TOP: tl.constexpr, H: tl.constexpr,
            TILE: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1)
    r = tl.load(Req + t).to(tl.int64)
    d = tl.arange(0, 256)
    q = tl.load(Q + t * QS + h * HS + d).to(tl.float32)
    acc = tl.zeros((256,), tl.float32)
    m = -float("inf")
    denom = 0.
    for j in range(0, tl.cdiv(TOP, TILE)):
        i = j * TILE + tl.arange(0, TILE)
        pos = tl.load(Ids + t * TOP + i, i < TOP, -1)
        ok = (pos >= 0) & (pos // PAGE < NC) & (r >= 0) & (r < NR)
        page = tl.load(Table + r * TS + pos // PAGE, ok, -1).to(tl.int64)
        valid = ok & (page >= 0) & (page < NP)
        base = page * BS + (pos % PAGE) * RS
        k = _decode(Cache, base, valid, d, 0)
        scores = tl.where(valid, tl.sum(k * q[None, :], 1) * SCALE, -float("inf"))
        new_m = tl.maximum(m, tl.max(scores, 0))
        safe = tl.where(new_m == -float("inf"), 0., new_m)
        alpha = tl.exp(m - safe)
        prob = tl.exp(scores - safe)
        v = _decode(Cache, base, valid, d, 1)
        acc = acc * alpha + tl.sum(prob[:, None] * v, 0)
        denom = denom * alpha + tl.sum(prob, 0)
        m = new_m
    tl.store(Out + (t * H + h) * 256 + d, acc / tl.maximum(denom, 1.))


def _check(cache, *args):
    if (cache.ndim != 3 or cache.shape[2] != 272 or cache.dtype != torch.uint8
            or not cache.is_cuda or min(cache.shape) < 1
            or any(t.device != cache.device or t.stride(-1) != 1 for t in (cache, *args))):
        raise ValueError("expected CUDA cache [pages, page_size, 272] and unit last strides")


def write(k, v, cache, slots):
    """Slots must be unique except for -1 padding. K/V may be fused projection views."""
    _check(cache, k, v, slots)
    if (k.shape != v.shape or k.shape != (len(slots), 256) or slots.ndim != 1
            or slots.dtype not in (torch.int32, torch.int64)
            or k.dtype != v.dtype or k.dtype not in (torch.bfloat16, torch.float16, torch.float32)):
        raise ValueError("expected floating K,V [tokens,256] and integer slots")
    if len(slots):
        with torch.cuda.device(cache.device):
            _write[(len(slots), 16)](k, v, slots, cache, k.stride(0), v.stride(0),
                                     *cache.stride()[:2], cache.shape[1], len(cache), num_warps=1)


def attend(q, cache, table, requests, ids, scale=1/16):
    """Fused gather, unpack and online softmax. IDs are causal request-relative positions."""
    _check(cache, q, table, requests, ids)
    if (q.ndim != 3 or q.shape[-1] != 256 or ids.ndim != 2 or not ids.is_contiguous()
            or len(ids) != len(q) or requests.shape != (len(q),) or table.ndim != 2
            or min(ids.shape[1], q.shape[1]) < 1
            or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or any(x.dtype not in (torch.int32, torch.int64) for x in (table, requests, ids))):
        raise ValueError("invalid sparse attention inputs")
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    if len(q):
        with torch.cuda.device(cache.device):
            _attend[(len(q), q.shape[1])](q, cache, table, requests, ids, out, scale,
                *cache.stride()[:2], table.stride(0), *q.stride()[:2], len(cache),
                *table.shape, cache.shape[1], ids.shape[1], q.shape[1], 16, num_warps=4)
    return out
