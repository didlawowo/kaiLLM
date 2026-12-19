"""Decode-only CUDA event pairs on each operation's device and stream."""
from collections import deque
from contextlib import contextmanager, nullcontext
from threading import Lock


CATEGORIES = ("step","attention","gdp","moe_hot","moe_cold_uva","lm_head","sampling","mtp_draft","mtp_verify","ffn_other")


class DecodeTimings:
    def __init__(self,window):
        self.window = window
        self.history = deque(maxlen=window)
        self.pending = deque()
        self.lock = Lock()
        self.current = None
        self.pool = {}
        self.capturing = None
        self.graph_events = []

    @contextmanager
    def capture(self,events):
        self.capturing = events
        try:
            yield
        finally:
            self.capturing = None

    def replayed(self,events):
        self.graph_events.extend(events)

    def begin(self,batch):
        if self.window:
            self.current = (batch,[])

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
        try:
            yield
        finally:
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
            self.pending.append((*self.current,totals))
            self.current = None
            self._drain()

    def _drain(self):
        # Only the final event on each stream must be queried. No synchronize
        # per layer. Inference already reads selected token IDs back to CPU.
        while self.pending:
            batch,events,ms = self.pending[0]
            last = {key:end for _,key,_,end in events}
            if not all(event.query() for event in last.values()):
                break
            for name,key,start,end in events:
                ms[name] += start.elapsed_time(end)
                self.pool[key].append((start,end))
            ms["ffn_other"] = max(0.,ms.pop("ffn_total")-ms["moe_hot"]-ms["moe_cold_uva"])
            self.history.append((batch,ms))
            self.pending.popleft()

    def report(self):
        with self.lock:
            self._drain()
            rows = list(self.history)
            pending = len(self.pending)
        n = len(rows)
        return dict(enabled=bool(self.window),window=self.window,steps=n,pending=pending,
                    mean_batch=sum(b for b,_ in rows)/n if n else None,
                    mean_ms={k:sum(m[k] for _,m in rows)/n for k in CATEGORIES} if n else {})
