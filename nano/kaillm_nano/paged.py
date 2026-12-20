"""One physical page table for Nano K/V and BF16 lightning-indexer keys."""
from contextlib import nullcontext
import torch
import triton
import triton.language as tl
from .indexer import select
from .kv import write, attend


@triton.jit
def _store_keys(Keys, Slots, Index, KS, BS, RS, NP, PAGE: tl.constexpr):
    t = tl.program_id(0)
    slot = tl.load(Slots + t).to(tl.int64)
    if slot >= 0 and slot < NP * PAGE:
        d = tl.arange(0,128)
        tl.store(Index + (slot // PAGE) * BS + (slot % PAGE) * RS + d,
                 tl.load(Keys + t * KS + d))


def views(rows):
    if (rows.ndim != 3 or rows.shape[-1] != 528 or rows.dtype != torch.uint8
            or rows.stride(-1) != 1 or rows.stride(1) < 528
            or rows.stride(0) < rows.shape[1] * rows.stride(1)):
        raise ValueError("expected nonoverlapping uint8 Nano pages [blocks, page, 528]")
    return rows[..., :272], rows[..., 272:].view(torch.bfloat16)


def forward(rows, table, slots, requests, positions, q, k, v, iq, ik, weights, context, *, tiled=False, timings=None, query_width=1):
    """Attention for projected tensors. All writes precede causal selection.
    Caller supplies normalized indexer keys, scaled weights and unique live slots.
    """
    kv, index = views(rows)
    n = len(slots)
    if (ik.shape != (n,128) or ik.dtype != torch.bfloat16 or ik.stride(-1) != 1
            or ik.device != rows.device or len(q) != n or len(iq) != n
            or requests.shape != (n,) or positions.shape != (n,)):
        raise ValueError("inconsistent Nano token batch")
    def span(name):
        return timings.span(name,q.device) if timings is not None else nullcontext()
    with span("kv_write"):
        write(k,v,kv,slots)
        if n:
            with torch.cuda.device(rows.device):
                _store_keys[(n,)](ik,slots,index,ik.stride(0),*index.stride()[:2],
                                  len(index),index.shape[1])
    with span("dsa_select"):
        if context <= 2048:
            # Short contexts attend every causal position, without a redundant sort.
            cols = torch.arange(context, dtype=torch.int32, device=q.device)[None, :]
            ids = torch.where(cols <= positions[:, None], cols, -1).contiguous()
        else:
            ids = select(iq,weights,index,table,requests,positions,context,
                         query_width=query_width,timings=timings)
    with span("sparse_mqa"):
        return attend(q,kv,table,requests,ids,tiled=tiled), ids


def from_ml5_metadata(cache, metadata, positions, q, k, v, iq, ik, weights, context):
    """Eager adapter for SparseMQAMetadata and a dedicated Nano storage tensor.
    Never pass an FP8 cache here, even though its row has the same width.
    """
    if cache.ndim != 4 or cache.shape[1] != 1 or metadata.prefill is not None:
        raise ValueError("expected Nano [blocks,1,page,528] without FP8 workspace")
    n = metadata.num_actual_tokens
    result = torch.zeros_like(q)
    result[:n], ids = forward(
        cache[:,0],metadata.block_table,metadata.slot_mapping[:n],
        metadata.token_to_req[:n],positions[:n],q[:n],k[:n].reshape(n,256),
        v[:n].reshape(n,256),iq[:n],ik[:n],weights[:n],context)
    return result, ids
