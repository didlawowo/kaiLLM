"""One resident decode graph per device and batch size, with live warmup."""
from contextlib import contextmanager
import logging

LOG = logging.getLogger("nano")


def context_bound(starts,t,limit):
    length = max(starts)+t
    return min(limit,max(64,1 << (length-1).bit_length()))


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
            LOG.info("captured decode device=%s batch=%d context=%d",
                     self.data.device,len(self.data),self.context)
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

    def run(self,engine,places,starts,tokens):
        import torch
        b = len(places)
        context = context_bound(starts,1,engine.args.ctx)
        metadata = torch.tensor([places,starts],dtype=torch.long,device="cpu")
        data = tokens
        for rank,device in enumerate(engine.devices):
            key = (rank,b)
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
                    batch = (slots,1,engine.tables[rank],slots,pos,
                             slots*engine.args.ctx+pos,bound)
                    return engine.stage(rank,x,batch,False,True)
                data = stage.run(forward,engine.timings,self.stats)
        return data
