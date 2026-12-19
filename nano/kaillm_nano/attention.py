"""Paged BF16 DSA selection. Request-relative indices, including current token."""
import torch


def select(q, weights, keys, table, requests, positions, context, topk=2048, chunk=8):
    """q [T,H,128], pre-scaled weights [T,H], keys [pages,page,128].
    context is the static upper bound. Never form a context x context tensor.
    """
    if (q.ndim != 3 or keys.ndim != 3 or q.shape[-1] != keys.shape[-1]
            or weights.shape != q.shape[:2] or table.ndim != 2
            or requests.shape != positions.shape or requests.shape != (len(q),)
            or not 0 < context <= table.shape[1] * keys.shape[1]
            or min(topk, chunk) < 1):
        raise ValueError("inconsistent paged DSA geometry")
    out = torch.full((len(q), topk), -1, device=q.device, dtype=torch.int32)
    page = keys.shape[1]
    cols = torch.arange(context, device=q.device)
    # Limit peak gather size even for a 128k prompt.
    for i in range(0, len(q), chunk):
        s = slice(i, i + chunk)
        req = requests[s, None].long()
        pages = table[req.clamp(0, len(table)-1), cols // page].long()
        valid = ((req >= 0) & (req < len(table)) & (cols <= positions[s, None])
                 & (pages >= 0) & (pages < len(keys)))
        k = keys[pages.clamp(0, len(keys)-1), cols % page]
        dots = torch.bmm(q[s].float(), k.float().transpose(1, 2))
        scores = (dots.relu_() * weights[s, :, None].float()).sum(1)
        vals, ids = scores.masked_fill_(~valid, -torch.inf).topk(min(topk, context))
        out[s, :ids.shape[1]] = ids.masked_fill(~vals.isfinite(), -1).int()
    return out
