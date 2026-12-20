"""Nano DSA paged scores without DeepGEMM or a full gather of the keys."""
from contextlib import nullcontext
import torch
import triton
import triton.language as tl


@triton.jit
def _score(Q, W, K, Table, Requests, Positions, Scores, NP, NR, TS, BS, RS,
           PAGE: tl.constexpr, N, TILE: tl.constexpr):
    t = tl.program_id(0)
    s = tl.program_id(1) * TILE + tl.arange(0, TILE)
    r = tl.load(Requests + t).to(tl.int64)
    end = tl.load(Positions + t)
    ok = (r >= 0) & (r < NR) & (s < N) & (s <= end)
    page = tl.load(Table + r * TS + s // PAGE, ok, -1).to(tl.int64)
    valid = ok & (page >= 0) & (page < NP)
    d = tl.arange(0, 128)
    offset = page * BS + (s % PAGE) * RS
    k = tl.load(K + offset[:, None] + d[None, :], valid[:, None], 0).to(tl.float32)
    score = tl.zeros((TILE,), dtype=tl.float32)
    for h in tl.static_range(4):
        q = tl.load(Q + t * 512 + h * 128 + d).to(tl.float32)
        w = tl.load(W + t * 4 + h).to(tl.float32)
        score += w * tl.maximum(tl.sum(k * q[None, :], 1), 0.)
    tl.store(Scores + t * N + s, tl.where(valid, score, -float("inf")), s < N)


@triton.jit
def _score_tile(Q, W, K, Table, Requests, Positions, Scores, NP, NR, TS, BS, RS,
                PAGE: tl.constexpr, N, TILE: tl.constexpr):
    # Each group of 16 consecutive rows belongs to one slot. Per-row
    # causal masking is still required inside that group.
    t = tl.program_id(0)*16 + tl.arange(0,16)
    s = tl.program_id(1)*TILE + tl.arange(0,TILE)
    r = tl.load(Requests + tl.program_id(0)*16).to(tl.int64)
    end = tl.load(Positions+t)
    ok = (r>=0) & (r<NR) & (s<N) & (s<=tl.max(end,0))
    page = tl.load(Table+r*TS+s//PAGE,ok,-1).to(tl.int64)
    valid = ok & (page>=0) & (page<NP)
    d = tl.arange(0,128)
    base = page*BS + (s%PAGE)*RS
    k = tl.load(K+base[:,None]+d[None,:],valid[:,None],0)
    score = tl.zeros((16,TILE),tl.float32)
    for h in tl.static_range(4):
        q = tl.load(Q+t[:,None]*512+h*128+d[None,:])
        w = tl.load(W+t*4+h).to(tl.float32)
        score += w[:,None]*tl.maximum(tl.dot(q,tl.trans(k)),0.)
    mask = valid[None,:] & (s[None,:]<=end[:,None])
    tl.store(Scores+t[:,None]*N+s[None,:],tl.where(mask,score,-float("inf")),s[None,:]<N)


def select(q, weights, keys, table, requests, positions, context, topk=2048, chunk=64,
           *,query_width=1,timings=None):
    """Weights already include the ML5 scaling. Positions are inclusive."""
    if (q.shape != (len(q),4,128) or weights.shape != (len(q),4)
            or keys.ndim != 3 or keys.shape[-1] != 128 or table.ndim != 2
            or requests.shape != (len(q),) or positions.shape != requests.shape
            or not 0 < context <= table.shape[1] * keys.shape[1]
            or min(topk, chunk, keys.shape[1]) < 1 or not q.is_cuda
            or any(t.device != q.device for t in (keys, weights, table, requests, positions))
            or any(t.dtype not in (torch.int32, torch.int64) for t in (table,requests,positions))
            or keys.stride(-1) != 1 or table.stride(-1) != 1):
        raise ValueError("invalid Nano DSA inputs")
    # query_width comes from Engine.batch's repeat_interleave(t).
    tiled = (query_width>=16 and query_width%16==0 and len(q)%query_width==0
             and chunk%16==0 and q.dtype==keys.dtype==torch.bfloat16)
    def span(name):
        return timings.span(name,q.device) if timings is not None else nullcontext()
    out = torch.full((len(q),topk), -1, device=q.device,dtype=torch.int32)
    with torch.cuda.device(q.device):
        for start in range(0,len(q),chunk):
            s = slice(start,start+chunk)
            n = len(q[s])
            scores = torch.empty(n,context,dtype=torch.float32,device=q.device)
            with span("dsa_scores"):
                kernel = _score_tile if tiled else _score
                kernel[(n//16 if tiled else n,triton.cdiv(context,32))](
                    q[s].contiguous(), weights[s].contiguous(), keys, table,
                    requests[s].contiguous(), positions[s].contiguous(), scores,
                    len(keys), len(table), table.stride(0), *keys.stride()[:2],
                    keys.shape[1], context, 32)
            with span("dsa_topk"):
                values, ids = scores.topk(min(topk,context))
                out[s,:ids.shape[1]] = ids.masked_fill(~values.isfinite(),-1).int()
    return out
