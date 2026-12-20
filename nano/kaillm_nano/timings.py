"""Decode and opt-in prefill CUDA event pairs on each operation's device and stream."""
from collections import deque
from contextlib import contextmanager, nullcontext
from threading import Lock
from time import perf_counter
import numpy as np
from .prefill_stats import Chunk, summary


CATEGORIES = ("step","attention","kv_write","dsa_select","dsa_scores","dsa_topk","sparse_mqa","gdp","moe_hot","moe_cold_uva","lm_head","sampling","mtp_draft","mtp_verify","ffn_other")


PREFILL = ("stage0","stage1","handoff","gdp_recurrence","q8_linear","histogram")


ROUTE_FIELDS = ("routes","cold_routes","unique_total","unique_hot","unique_cold",
                "repeated_total","repeated_hot","repeated_cold","uva_payload_bytes")


def decode_routes(sample):
    """Reduce completed counter deltas on CPU before recycling pinned memory."""
    result = {}
    for modules,host in sample.copies:
        for expert,row in zip(modules,host.numpy(),strict=True):
            cold = row[expert.cold_ids]
            unique = np.count_nonzero(row)
            unique_cold = np.count_nonzero(cold)
            repeated = np.count_nonzero(row>1)
            repeated_cold = np.count_nonzero(cold>1)
            result[str(expert.layer)] = (int(row.sum()),int(cold.sum()),unique,
                unique-unique_cold,unique_cold,repeated,repeated-repeated_cold,
                repeated_cold,unique_cold*expert.bytes_per_expert)
    return result


def route_means(group):
    if not group[0][3]:
        return {}
    layers = {}
    for layer in group[0][3]:
        means = np.mean([r[3][layer] for r in group],axis=0).tolist()
        layers[layer] = dict(zip(ROUTE_FIELDS,means,strict=True))
    return layers


class DecodeTimings:
    def __init__(self,window,prefill_window=0):
        self.prefill = deque(maxlen=prefill_window)
        self.chunk = None
        self.window = window
        self.history = deque(maxlen=window)
        self._totals = {"prefill":{}, "decode":{}}
        self.pending = deque()
        self.lock = Lock()
        self.current = None
        self.pool = {}
        self.capturing = None
        self.graph_events = []
        self.before = []
        self.route_sample = None
        self.setup = {"warmup":0,"capture":0}
        self.width = 1
        self.new_graph = self.warming = False

    @contextmanager
    def capture(self,events):
        self.capturing = events
        try:
            yield
        finally:
            self.capturing = None

    def replayed(self,events):
        self.graph_events.extend(events)

    def track_routes(self,engine):
        self.route_sample = Chunk(0,0,0)
        for device,layers,counts in engine.routes.buffers:
            modules = [engine.blocks[i].experts for i in layers]
            self.before.append((device,modules,counts,counts[:,1].clone()))

    def end_routes(self):
        if not self.before:
            return
        import torch
        for device,modules,counts,old in self.before:
            with self.span("route_copy",device):
                host = torch.empty_like(old,device="cpu",pin_memory=True)
                host.copy_(counts[:,1]-old,non_blocking=True)
                self.route_sample.copies.append((modules,host))
        self.before.clear()

    def begin(self,batch,width=1):
        self.width = width
        self.new_graph = self.warming = False
        if self.window:
            self.current = (batch,[])

    def begin_prefill(self,batch,width,context):
        if self.prefill.maxlen:
            self.chunk = Chunk(batch,width,context)
            self.chunk.host_ms = dict(host_stage0=0.,host_stage1=0.,host_handoff=0.)
            self.current = (batch,[])

    def prefill_span(self,name,device):
        return nullcontext() if self.chunk is None else self.span(name,device)

    def span(self,name,device):
        return nullcontext() if self.current is None else self._events(name,device)

    @contextmanager
    def _events(self,name,device):
        import torch
        stream = torch.cuda.current_stream(device)
        key = (device,stream.cuda_stream)
        pool = self.pool.setdefault(key,[])
        if self.capturing is not None:
            # Explicit CUDA graph event nodes. These pairs must live as long
            # as the graph and must never go back to the eager event pool.
            start = torch.cuda.Event(enable_timing=True,external=True)
            end = torch.cuda.Event(enable_timing=True,external=True)
        elif pool:
            start,end = pool.pop()
        else:
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record(stream)
        measured = self.chunk if name in ("stage0","stage1","handoff") else None
        if measured is not None:
            submitted = perf_counter()
        try:
            yield
        finally:
            if measured is not None:
                measured.host_ms["host_"+name] = 1000*(perf_counter()-submitted)
            end.record(stream)
            if self.capturing is not None:
                self.capturing.append((name,start,end))
            else:
                self.current[1].append((name,key,start,end))

    def finish(self):
        if self.current is None:
            return
        with self.lock:
            # Worker.sample() has already read back the selected IDs, after
            # both stages. Consume graph event times before any future replay.
            totals = dict.fromkeys((*CATEGORIES,"ffn_total"),0.0)
            for name,start,end in self.graph_events:
                totals[name] += start.elapsed_time(end)
            self.graph_events.clear()
            if self.chunk is not None:
                totals.update(dict.fromkeys(PREFILL,0.0))
                totals.update(self.chunk.host_ms)
            totals["route_copy"] = 0.
            phase = "capture" if self.new_graph else "warmup" if self.warming else None
            self.pending.append((*self.current,totals,self.width,phase,self.route_sample,self.chunk))
            self.route_sample = None
            self.chunk = None
            self.current = None
            self._drain()

    def totals(self):
        # Rows are replaced, never modified. Scrapers need neither the CUDA
        # event lock nor a synchronization with the worker.
        return {phase:rows.copy() for phase,rows in self._totals.items()}

    def _accumulate(self,phase,shape,ms,layers):
        rows = self._totals[phase]
        previous = rows.get(shape,{})
        elapsed = previous.get("ms",{})
        counts = previous.get("experts",{}).copy()
        if layers and phase=="decode":
            for key,value in zip(ROUTE_FIELDS,map(sum,zip(*layers.values())),strict=True):
                counts[key] = counts.get(key,0)+int(value)
        elif layers:
            for key in ("cold_routes","unique_cold","uva_payload_bytes"):
                counts[key] = counts.get(key,0)+sum(row[key] for row in layers.values())
        rows[shape] = dict(steps=previous.get("steps",0)+1,
                           ms={k:elapsed.get(k,0)+v for k,v in ms.items() if k!="route_copy"},
                           experts=counts)

    def _drain(self):
        # Only the final event on each stream must be queried. No synchronize
        # per layer. Inference already reads selected token IDs back to CPU.
        while self.pending:
            batch,events,ms,width,phase,sample,chunk = self.pending[0]
            last = {key:end for _,key,_,end in events}
            if not all(event.query() for event in last.values()):
                break
            for name,key,start,end in events:
                ms[name] += start.elapsed_time(end)
                self.pool[key].append((start,end))
            ms["ffn_other"] = max(0.,ms.pop("ffn_total")-ms["moe_hot"]-ms["moe_cold_uva"])
            if chunk is None:
                if phase:
                    self.setup[phase] += 1
                else:
                    routes = decode_routes(sample) if sample else {}
                    shape = f"{batch}x{width}"
                    self._accumulate("decode",shape,ms,routes)
                    self.history.append((batch,ms,shape,routes))
            else:
                row = chunk.result(ms)
                # The last chunk can have any width. Keep label cardinality bounded.
                self._accumulate("prefill",str(batch),row["ms"],row["layers"])
                self.prefill.append(row)
            self.pending.popleft()

    def report(self):
        with self.lock:
            self._drain()
            cumulative = self.totals()
            rows = list(self.history)
            excluded = self.setup.copy()
            chunks = list(self.prefill)
            outstanding = sum(item[-1] is not None for item in self.pending)
            pending = len(self.pending)-outstanding
        n = len(rows)
        shapes = {}
        for shape in sorted({r[2] for r in rows}):
            group = [r for r in rows if r[2]==shape]
            layers = route_means(group)
            totals = {k:sum(layer[k] for layer in layers.values()) for k in ROUTE_FIELDS} if layers else {}
            shapes[shape] = dict(steps=len(group),layers=layers,expert_totals=totals,
                mean_ms={k:sum(r[1][k] for r in group)/len(group) for k in CATEGORIES},
                mean_per_step={k:totals[k] for k in
                               ("cold_routes","unique_cold","uva_payload_bytes") if k in totals})
        return dict(totals=cumulative,by_shape=shapes,excluded_steps=excluded,prefill=summary(chunks,self.prefill.maxlen,outstanding),
                    enabled=bool(self.window),window=self.window,steps=n,pending=pending,
                    mean_batch=sum(r[0] for r in rows)/n if n else None,
                    mean_ms={k:sum(r[1][k] for r in rows)/n for k in CATEGORIES} if n else {})
