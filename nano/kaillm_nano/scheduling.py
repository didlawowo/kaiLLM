"""Pure scheduling rules shared by prefill, decode and speculative verification."""
from collections import defaultdict


def prefill_groups(active, chunk):
    groups = defaultdict(list)
    for job in active:
        left = len(job.prompt) - job.pos
        if left > 0:
            groups[min(left,chunk)].append(job)
    return list(groups.items())


def depth(active, mtp, ctx):
    return min([mtp]+[min(j.limit-len(j.output)-1,ctx-j.pos-1)
                      if j.temperature==0 else 0 for j in active])


def verified(draft, target):
    """The input token is already emitted. Commit it and matching proposals.
    The bonus/correction token remains the next unconsumed input.
    """
    if len(target)!=len(draft)+1:
        raise ValueError("one target per input including the initial token")
    for i, proposal in enumerate(draft):
        if target[i]!=proposal:
            return target[:i+1]
    return target


def cache_repair(accepted):
    # The first draft row used an exact hidden state. Later rows need
    # replacement, including the final accepted proposal on full acceptance.
    return max(0,accepted-1)


def advance_draft(active, prefix):
    # A short or sampling request can force depth zero for longer peers.
    # Their next speculative step still requires a contiguous draft cache.
    return prefix or any(j.temperature==0 and len(j.output)+1<j.limit for j in active)
