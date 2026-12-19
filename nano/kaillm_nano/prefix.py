"""One worker owns all slots. Only idle slots are eligible for reuse."""
from dataclasses import dataclass


@dataclass
class Entry:
    salt: str
    tokens: list
    boundary: int
    prompt_hidden: object
    tail_hidden: object


class PrefixPool:
    """Keep KV in place. GDP has one prompt snapshot plus the live tail."""
    def __init__(self, engine, counters):
        self.engine = engine
        self.enabled = engine.args.prefix_cache
        self.idle = {}
        self.stats = counters
        counters.update(prefix_cache=self.enabled, prefix_hits=0, prefix_misses=0,
                        prefix_reused_tokens=0, prefix_evictions=0,
                        prefix_prompt_restores=0, prefix_idle_slots=0)

    def save_prompt(self, job):
        if self.enabled:
            self.engine.save_prompt(job.slot)
            job.prompt_hidden = job.hidden

    def release(self, job):
        if not self.enabled or not job.done or job.prompt_hidden is None:
            return
        # The last sampled token hasn't passed through the trunk. If EOS
        # interrupted a speculative window only the prompt anchor is safe.
        tokens = job.prompt + job.output[:-1]
        if len(tokens) != job.pos:
            tokens = job.prompt
        self.idle[job.slot] = Entry(job.salt,tokens,len(job.prompt),
                                    job.prompt_hidden,job.hidden)
        self.stats["prefix_idle_slots"] = len(self.idle)

    def acquire(self, job, free):
        """Longest exact anchor, then unused slot, then oldest idle slot."""
        if not self.enabled:
            job.slot = free.pop()
            self.engine.reset(job.slot)
            return
        best = 0
        slot = None
        for candidate,entry in self.idle.items():
            if entry.salt != job.salt:
                continue
            for n in (len(entry.tokens),entry.boundary):
                if n>best and n<=len(job.prompt) and entry.tokens[:n]==job.prompt[:n]:
                    slot,best = candidate,n
                    break
        if slot is None:
            self.stats["prefix_misses"] += 1
            slot = next((s for s in reversed(free) if s not in self.idle),None)
            if slot is None:
                slot = next(iter(self.idle))
                del self.idle[slot]
                self.stats["prefix_evictions"] += 1
            self.engine.reset(slot)
        else:
            entry = self.idle.pop(slot)
            if best == entry.boundary:
                self.engine.restore_prompt(slot)
                job.hidden = entry.prompt_hidden
                self.stats["prefix_prompt_restores"] += 1
            else:
                job.hidden = entry.tail_hidden
            job.pos = job.cached = best
            self.stats["prefix_hits"] += 1
            self.stats["prefix_reused_tokens"] += best
        job.slot = slot
        free.remove(slot)
        self.stats["prefix_idle_slots"] = len(self.idle)
