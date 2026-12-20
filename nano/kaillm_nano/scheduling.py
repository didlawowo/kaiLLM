"""Pure scheduling rules shared by prefill, decode and speculative verification."""
from collections import defaultdict


def prefill_groups(active, chunk, mixed_budget=0):
    # Re-evaluate after decode and exact prefix hits. A finished request
    # no longer needs protection. One rectangular batch bounds total work
    # even with different prompt lengths and leaves no pending row behind.
    if mixed_budget and any(j.output and not j.done for j in active):
        pending = [j for j in active if not j.output and j.pos<len(j.prompt)]
        if pending:
            width = min(chunk,mixed_budget//len(pending),
                        min(len(j.prompt)-j.pos for j in pending))
            if width<1:
                raise ValueError("mixed budget smaller than pending batch")
            return [(width,pending)]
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


def pipeline_size(active,group,width,args):
    if (not args.pipeline_prefill or args.mtp or len(group)!=len(active)
            or width!=args.chunk or any(j.output for j in group)):
        return 1
    return min(4,min((len(j.prompt)-j.pos)//width for j in group))


def pipeline(count,produce,transfer,consume,timings,device,complete):
    # The transfer must be queued BEFORE the next producer. Otherwise
    # the destination stream would wait for two chunks instead of one.
    ahead = None
    for i in range(count):
        if i:
            timings.current,timings.chunk = ahead
        with timings.span("step",device):
            if not i:
                data = produce(i)
            with timings.prefill_span("handoff",device):
                incoming = transfer(data)
            del data
            if i+1<count:
                current = timings.current,timings.chunk
                data = produce(i+1)
                ahead = timings.current,timings.chunk
                timings.current,timings.chunk = current
            output = consume(i,incoming)
            del incoming
            if i+1==count:
                complete(output)
            del output
        timings.finish()
