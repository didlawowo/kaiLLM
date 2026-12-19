"""Bounded decode graph caches keyed by exact attention shape, with live warmup."""
from collections import OrderedDict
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
            timings.warming = True
            # Real steps only. Running artificial warmup inputs would advance
            # GDP state and double-count the routing histograms.
            with self.side():
                out = fn(self.data,self.meta,self.context)
            # Output allocated on the warmup stream is consumed by the caller.
            out.record_stream(torch.cuda.current_stream())
            self.warm += 1
            return out
        if self.graph is None:
            timings.new_graph = True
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


class StageCache:
    """LRU per GPU. Each entry owns static buffers and its private CUDA pool."""
    def __init__(self,enabled,capacity=6):
        self.stages = OrderedDict()
        self.capacity = capacity
        self.stats = dict(enabled=enabled,captures=0,replays=0,evictions=0,
                          capacity_per_gpu=capacity,resident=0)

    def use(self,rank,b,width,bound,device,data):
        key = (rank,b,width,bound)
        if key in self.stages:
            self.stages.move_to_end(key)
            return self.stages[key]
        local = [k for k in self.stages if k[0]==rank]
        if len(local)>=self.capacity:
            del self.stages[local[0]]
            self.stats["evictions"] += 1
        stage = Stage(device,b,bound,data)
        self.stages[key] = stage
        return stage

    def record(self,stage,b,width):
        self.stats["resident"] = sum(s.graph is not None for s in self.stages.values())
        if stage.graph is not None:
            by_shape = self.stats.setdefault("steps_by_shape",{})
            key = f"{b}x{width}"
            by_shape[key] = by_shape.get(key,0)+1


class DecodeGraphs(StageCache):
    def run(self,engine,places,starts,tokens,width):
        import torch
        b = len(places)
        context = context_bound(starts,width,engine.args.ctx)
        metadata = torch.tensor([places,starts],dtype=torch.long,device="cpu")
        data = tokens
        for rank,device in enumerate(engine.devices):
            with torch.cuda.device(device):
                stage = self.use(rank,b,width,context,device,data)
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
                if rank==1:
                    self.record(stage,b,width)
                if stage.graph is not None and rank==1:
                    by_width = self.stats.setdefault("steps_by_width",{})
                    by_width[str(width)] = by_width.get(str(width),0)+1
        return data


class DraftGraphs(StageCache):
    """Capture one proposal at a time. Repair and prompt ingestion stay eager."""
    def run(self,engine,places,starts,embed,hidden):
        import torch
        b = len(places)
        device = engine.devices[1]
        bound = context_bound(starts,1,engine.args.ctx)
        stage = self.use(1,b,1,bound,device,embed)
        if not hasattr(stage,"hidden"):
            stage.hidden = torch.empty((b,3072),device=device,dtype=hidden.dtype)
        stage.meta.copy_(torch.tensor([places,starts],dtype=torch.long,device="cpu"))
        stage.data.copy_(embed)
        # The next proposal may use the previous replay's output. Copy it
        # before the same graph writes that output address again.
        stage.hidden.copy_(hidden.reshape(b,3072))

        def forward(x,meta,context):
            slots,pos = meta.unbind()
            batch = (slots,1,engine.tables[1],slots,pos,
                     slots*engine.args.ctx+pos,context)
            return engine.draft.draft(x,stage.hidden,batch).view(b,1,3072)

        # The mtp_draft event pair wraps each call outside capture, since
        # replaying twice in one step would overwrite internal event times.
        out = stage.run(forward,engine.timings,self.stats)
        self.record(stage,b,1)
        return out
