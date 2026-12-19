"""Decode-only CUDA event pairs on each operation's device and stream."""
from collections import deque
from contextlib import contextmanager, nullcontext
from threading import Lock


CATEGORIES = ("step","attention","gdp","moe_hot","moe_cold_uva","lm_head","sampling","mtp_draft")


class DecodeTimings:
    def __init__(self,window):
        self.window = window
        self.history = deque(maxlen=window)
        self.pending = deque()
        self.lock = Lock()
        self.current = None
        self.pool = {}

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
        if pool:
            start,end = pool.pop()
        else:
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record(stream)
        try:
            yield
        finally:
            end.record(stream)
            self.current[1].append((name,key,start,end))

    def finish(self):
        if self.current is None:
            return
        with self.lock:
            self.pending.append(self.current)
            self.current = None
            self._drain()

    def _drain(self):
        # Only the final event on each stream must be queried. No synchronize
        # per layer. Inference already reads selected token IDs back to CPU.
        while self.pending:
            batch,events = self.pending[0]
            last = {key:end for _,key,_,end in events}
            if not all(event.query() for event in last.values()):
                break
            ms = dict.fromkeys(CATEGORIES,0.0)
            for name,key,start,end in events:
                ms[name] += start.elapsed_time(end)
                self.pool[key].append((start,end))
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
