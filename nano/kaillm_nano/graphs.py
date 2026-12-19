"""One resident decode graph per device, batch size and target width, with live warmup."""
from contextlib import contextmanager
import logging

LOG = logging.getLogger("nano")


def context_bound(starts,t,limit):
    length = max(starts)+t
    return min(limit,max(64,1 << (length-1).bit_length()))


def verification_indices(rows,accepted,width,offsets):
    """Flat GDP histories and three convolution taps per committed row."""
    last = rows*width+accepted-1
    conv = (rows*(width+3)+accepted)[:,None]+offsets
    return last,conv


class Stage:
    def __init__(self,device,b,context,example):
        import torch
        self.context = context
        self.data = torch.empty(example.shape,dtype=example.dtype,device=device)
        self.meta = torch.empty((2,b),dtype=torch.long,device=device)
        self.stream = torch.cuda.Stream(device=device)
        self.graph = None
        self.events = []
        self.warm = 0

    @contextmanager
    def side(self):
        import torch
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)
        try:
            with torch.cuda.stream(self.stream):
                yield
        finally:
            caller.wait_stream(self.stream)

    def run(self,fn,timings,stats):
        import torch
        if self.warm < 3:
            # Real steps only. Running artificial warmup inputs would advance
            # GDP state and double-count the routing histograms.
            with self.side():
                out = fn(self.data,self.meta,self.context)
            # Output allocated on the warmup stream is consumed by the caller.
            out.record_stream(torch.cuda.current_stream())
            self.warm += 1
            return out
        if self.graph is None:
            graph = torch.cuda.CUDAGraph()
            with timings.capture(self.events), torch.cuda.graph(
                    graph,stream=self.stream,capture_error_mode="thread_local"):
                self.output = fn(self.data,self.meta,self.context)
            self.graph = graph
            stats["captures"] += 1
            LOG.info("captured decode device=%s input=%s context=%d",
                     self.data.device,self.data.shape,self.context)
        # Capture records commands without executing them. One replay per
        # input, including the first one, on the caller's current stream.
        self.graph.replay()
        timings.replayed(self.events)
        stats["replays"] += 1
        return self.output


class DecodeGraphs:
    def __init__(self,enabled):
        self.stages = {}
        self.stats = dict(enabled=enabled,captures=0,replays=0)

    def run(self,engine,places,starts,tokens,width):
        import torch
        b = len(places)
        context = context_bound(starts,width,engine.args.ctx)
        metadata = torch.tensor([places,starts],dtype=torch.long,device="cpu")
        data = tokens
        for rank,device in enumerate(engine.devices):
            key = (rank,b,width)
            with torch.cuda.device(device):
                stage = self.stages.get(key)
                if stage is None or stage.context != context:
                    # Preserve the exact eager attention bound and top-k
                    # shape. Drop stale buckets to bound graph-private pools.
                    self.stages.pop(key,None)
                    stage = Stage(device,b,context,data)
                    self.stages[key] = stage
                stage.meta.copy_(metadata)
                # Cross-device transfer and host metadata are outside capture.
                stage.data.copy_(data)
                def forward(x,meta,bound):
                    slots,pos = meta.unbind()
                    req = slots
                    if width>1:
                        req = slots[:,None].expand(-1,width).reshape(-1).contiguous()
                        pos = (pos[:,None]+torch.arange(width,device=device)).flatten()
                    batch = (slots,width,engine.tables[rank],req,pos,
                             req*engine.args.ctx+pos,bound)
                    return engine.stage(rank,x,batch,width>1,True)
                data = stage.run(forward,engine.timings,self.stats)
                if stage.graph is not None and rank==1:
                    by_width = self.stats.setdefault("steps_by_width",{})
                    by_width[str(width)] = by_width.get(str(width),0)+1
        return data
