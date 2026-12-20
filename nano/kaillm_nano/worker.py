"""Single-owner execution of two CUDA devices with chunked continuous batching."""
from dataclasses import dataclass,field
import logging
import queue
import threading
import time
import torch

from contextlib import nullcontext
from .scheduling import pipeline_size, pipeline
from .metrics import NanoMetrics
from .pipeline_streams import PipelineStreams
from .prefix import PrefixPool
from .scheduling import prefill_groups,depth,verified,cache_repair,advance_draft

LOG = logging.getLogger("nano")


@dataclass(eq=False)
class Job:
    prompt: list
    limit: int
    temperature: float
    eos: int
    events: queue.Queue = field(default_factory=queue.Queue)
    cancel: threading.Event = field(default_factory=threading.Event)
    pos: int = 0
    slot: int = -1
    hidden: object = None
    prompt_hidden: object = None
    cached: int = 0
    salt: str = ""
    blocked: tuple = ()
    output: list = field(default_factory=list)
    done: bool = False
    started: float = field(default_factory=time.monotonic)

    def emit(self,tokens):
        for token in tokens:
            self.output.append(token)
            self.done = token==self.eos or len(self.output)>=self.limit
            reason = ("stop" if token==self.eos else "length") if self.done else None
            self.events.put((token,reason))
            if self.done:
                break


class Worker:
    def __init__(self,engine,eos):
        self.engine,self.eos = engine,eos
        self.args = engine.args
        self.incoming = queue.Queue(maxsize=2*self.args.places)
        self.active = []
        self.free = list(range(self.args.places))
        self.failed = threading.Event()
        self.counters = dict(decode_by_shape={},pipelined_chunks=0,idle_generated=0,prompt_tokens=0,generated=0,proposed=0,accepted=0)
        self.streams = None
        self.counters.update(mixed_decode_steps=0,prefill_by_batch={},pipeline_by_batch={})
        self.metrics = NanoMetrics(self)
        self.pool = PrefixPool(engine,self.counters)
        self.thread = threading.Thread(target=self.loop,daemon=True,name="nano-worker")

    def choose(self,hidden,jobs):
        logits = self.engine.project(hidden)
        with self.engine.timings.span("sampling",logits.device):
            # Apply the same restriction to the draft and all verification rows.
            for row,job in enumerate(jobs):
                for token in job.blocked:
                    logits[row,...,token] = -torch.inf
            if all(j.temperature==0 for j in jobs):
                return logits.argmax(-1)
            return torch.stack([row.argmax() if not job.temperature else
                                torch.multinomial((row/job.temperature).softmax(-1),1)[0]
                                for row,job in zip(logits,jobs,strict=True)])

    def sample(self,hidden,jobs):
        return self.choose(hidden,jobs).cpu().tolist()

    def prefill(self,group,t):
        timings = self.engine.timings
        timings.begin_prefill(len(group),t,max(j.pos for j in group)+t)
        with timings.span("step",self.engine.devices[1]):
            self._prefill(group,t)
        timings.finish()

    def pipeline_prefill(self,group,t,count):
        e = self.engine
        slots = [j.slot for j in group]
        starts = [[j.pos+i*t for j in group] for i in range(count)]
        e.timings.begin_prefill(len(group),t,max(starts[0])+t)
        batches = []
        ids = []

        def produce(i):
            if not i:
                # Blocking host metadata copies would otherwise drain the
                # destination stream before its peer could start computing.
                for row in starts:
                    batches.append([e.batch(r,slots,row,t) for r in (0,1)])
                    ids.append(torch.tensor([j.prompt[p:p+t] for j,p in zip(group,row)],
                                            device=e.devices[0]))
            else:
                e.timings.begin_prefill(len(group),t,max(starts[i])+t)
            return e.pipeline_stage(0,ids[i],batches[i][0])

        with e.routes.lock if e.routes is not None else nullcontext():
            if self.args.pipeline_streams and self.streams is None:
                self.streams = PipelineStreams(e.devices,torch.cuda)
            window = (self.streams.window() if self.streams else
                      nullcontext(lambda x:x.to(e.devices[1],non_blocking=True)))
            with window as transfer:
                pipeline(count,produce,transfer,
                         lambda i,x:e.pipeline_stage(1,x,batches[i][1]),
                         e.timings,e.devices[1],lambda h:self.complete_prefill(group,t*count,h))
        self.counters["pipelined_chunks"] += count

    def _prefill(self,group,t):
        slots = [j.slot for j in group]
        starts = [j.pos for j in group]
        ids = torch.tensor([j.prompt[j.pos:j.pos+t] for j in group])
        h = self.engine.trunk(slots,starts,ids)
        if self.args.mtp:
            # Draft position i pairs target hidden i with token i+1.
            # Group rows with a final prompt chunk separately.
            for length in {min(t,len(j.prompt)-j.pos-1) for j in group}:
                if length<=0:
                    continue
                rows = [r for r,j in enumerate(group) if min(t,len(j.prompt)-j.pos-1)==length]
                paired = torch.tensor([group[r].prompt[starts[r]+1:starts[r]+length+1] for r in rows])
                self.engine.predict([slots[r] for r in rows],[starts[r] for r in rows],
                                    paired,h[rows,:length])
        self.complete_prefill(group,t,h)

    def complete_prefill(self,group,t,h):
        ready = []
        for r,j in enumerate(group):
            j.pos += t
            self.counters["prompt_tokens"] += t
            if j.pos==len(j.prompt):
                j.hidden = h[r,-1].clone()
                ready.append(j)
        self.first_tokens(ready)

    def first_tokens(self,ready):
        if ready:
            for job in ready:
                self.pool.save_prompt(job)
            first = self.sample(torch.stack([j.hidden for j in ready]),ready)
            sampled = time.monotonic()
            for j,token in zip(ready,first,strict=True):
                self.metrics.ttft.observe(sampled-j.started)
                j.emit([token])
                self.counters["generated"] += 1
                LOG.info("slot=%d prompt=%d cached=%d ttft_ms=%.2f",j.slot,j.pos,j.cached,1000*(sampled-j.started))

    def decode(self,group):
        timings = self.engine.timings
        timings.begin(len(group),1+depth(group,self.args.mtp,self.args.ctx))
        if timings.window and self.engine.routes is not None:
            timings.track_routes(self.engine)
        with timings.span("step",self.engine.devices[1]):
            results,h = self._decode(group)
        timings.end_routes()
        timings.finish()
        for r,(job,tokens) in enumerate(zip(group,results,strict=True)):
            job.pos += len(tokens)
            job.hidden = h[r,len(tokens)-1].clone()
            before = len(job.output)
            job.emit(tokens)
            self.counters["generated"] += len(job.output)-before

    def _decode(self,group):
        slots = [j.slot for j in group]
        starts = [j.pos for j in group]
        k = depth(group,self.args.mtp,self.args.ctx)
        by_shape = self.counters["decode_by_shape"]
        shape = f"{len(group)}x{k+1}"
        by_shape[shape] = by_shape.get(shape,0)+1
        device = self.engine.devices[1 if self.args.mtp else 0]
        ids = torch.tensor([[j.output[-1]] for j in group],device=device)
        if self.args.mtp:
            hidden = torch.stack([j.hidden for j in group])[:,None]
        if not k and self.args.mtp and advance_draft(group,self.pool.enabled):
            # Even a non-speculative step must keep the draft prefix contiguous.
            self.engine.predict(slots,[p-1 for p in starts],ids,hidden)
        for offset in range(k):
            hidden = self.engine.predict(slots,[p-1+offset for p in starts],ids[:,-1:],hidden,proposal=True)
            proposal = self.choose(hidden[:,0],group)[:,None]
            ids = torch.cat((ids,proposal),dim=1)
        if k:
            # Inclusive span, overlapping the target categories in /v1/timings.
            with self.engine.timings.span("mtp_verify",device):
                h = self.engine.trunk(slots,starts,ids,snapshot=True,decode=True)
                target = self.sample(h,group)
                candidates = ids[:,1:].cpu().tolist()
                results = [verified(a,b) for a,b in zip(candidates,target,strict=True)]
                lengths = list(map(len,results))
                self.engine.commit(slots,lengths,k+1)
            self.counters["proposed"] += k*len(group)
            self.counters["accepted"] += sum(lengths)-len(group)
            for n in set(lengths):
                size = cache_repair(n)
                if size:
                    rows = [r for r,l in enumerate(lengths) if l==n]
                    self.engine.predict([slots[r] for r in rows],[starts[r] for r in rows],
                                        ids[rows,1:n],h[rows,:size])
        else:
            h = self.engine.trunk(slots,starts,ids,decode=True)
            results = [[token] for token in self.sample(h[:,0],group)]
        return results,h

    def admit(self,job):
        self.pool.acquire(job,self.free)
        if self.args.mtp and 0 < job.pos < len(job.prompt):
            # At prefix length P, draft rows [0,P-1) are valid. Fill row
            # P-1 using target hidden P-1 and the first token of the suffix.
            self.engine.predict([job.slot],[job.pos-1],
                                torch.tensor([[job.prompt[job.pos]]]),
                                job.hidden.reshape(1,1,-1))

    @torch.inference_mode()
    def loop(self):
        try:
            while True:
                was_busy = bool(self.active)
                for j in list(self.active):
                    if j.done or j.cancel.is_set():
                        self.pool.release(j)
                        self.free.append(j.slot)
                        self.active.remove(j)
                if was_busy and not self.active:
                    self.engine.refresh_memory()
                    self.counters["idle_generated"] = self.counters["generated"]
                join_until = 0.
                while self.free:
                    try:
                        if not self.active:
                            job = self.incoming.get()
                        else:
                            remaining = join_until-time.monotonic()
                            job = (self.incoming.get(timeout=remaining) if remaining>0
                                   else self.incoming.get_nowait())
                    except queue.Empty:
                        break
                    if job.cancel.is_set():
                        continue
                    if not self.active and self.args.prefill_join_ms:
                        join_until = time.monotonic()+self.args.prefill_join_ms/1000
                    self.metrics.queue.observe(time.monotonic()-job.started)
                    self.active.append(job)
                    self.admit(job)
                    if job.pos==len(job.prompt):
                        join_until = 0.
                decoding = [j for j in self.active if j.output and not j.done]
                self.first_tokens([j for j in self.active if not j.output and j.pos==len(j.prompt)])
                if decoding:
                    self.decode(decoding)
                groups = prefill_groups(self.active,self.args.chunk,self.args.mixed_prefill_tokens)
                if groups and decoding:
                    self.counters["mixed_decode_steps"] += 1
                for t,group in groups:
                    count = pipeline_size(self.active,group,t,self.args)
                    sizes = self.counters["prefill_by_batch"]
                    key = str(len(group))
                    sizes[key] = sizes.get(key,0)+count
                    if count>1:
                        sizes = self.counters["pipeline_by_batch"]
                        sizes[key] = sizes.get(key,0)+count
                        self.pipeline_prefill(group,t,count)
                    else:
                        self.prefill(group,t)
        except Exception:
            LOG.exception("Nano inference failed")
            self.failed.set()
            for j in self.active:
                j.events.put((None,"error"))
            while not self.incoming.empty():
                self.incoming.get_nowait().events.put((None,"error"))
