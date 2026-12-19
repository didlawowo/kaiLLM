"""Prometheus for the single Nano worker. Scrapes only read published CPU state."""
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

LATENCY = (.001, .005, .01, .025, .05, .1, .25, .5, 1, 2, 5, 10, 20, 30, 45,
           60, 75, 90, 120, 180, 300, 600, 1200, 3600)


class NanoMetrics:
    def __init__(self, worker):
        self.worker = worker
        self.registry = CollectorRegistry()
        self.registry.register(self)
        self.results = Counter("kaillm_requests", "Generation outcomes after validation.",
                               ["result"], registry=self.registry)
        for result in ("stop", "length", "cancelled", "error", "queue_full"):
            self.results.labels(result)

        def latency(name, help_text):
            return Histogram("kaillm_"+name+"_seconds", help_text, buckets=LATENCY,
                             registry=self.registry)

        self.queue = latency("queue", "Time from enqueue to worker admission.")
        self.ttft = latency("engine_ttft", "Time from enqueue to first sampled token including queue.")
        self.duration = latency("request", "API entry to last token read for successful generations.")

    def render(self):
        return generate_latest(self.registry)

    def collect(self):
        w = self.worker
        counters = w.counters.copy()
        stats = w.engine.stats.copy()
        yield GaugeMetricFamily("kaillm_worker_up", "Worker has not reported failure.",
                                value=int(not w.failed.is_set()))
        yield GaugeMetricFamily("kaillm_waiting", "Entries in admission queue.",
                                value=w.incoming.qsize())
        jobs = tuple(w.active)
        yield GaugeMetricFamily("kaillm_running", "Active requests including prefill.",
                                value=sum(not j.done and not j.cancel.is_set() for j in jobs))
        for key, desc in (
            ("prompt_tokens", "Prompt tokens processed excluding reused prefixes."),
            ("generated", "Tokens emitted by the worker including EOS."),
            ("prefix_hits", "Admissions reusing a prefix."),
            ("prefix_misses", "Prefix lookups without a match."),
            ("prefix_reused_tokens", "Prompt tokens restored from prefix cache."),
            ("pipelined_chunks", "Prompt chunks in pipeline windows."),
            ("proposed", "Proposed speculative tokens."),
            ("accepted", "Accepted speculative tokens."),
        ):
            yield CounterMetricFamily("kaillm_"+key, desc, value=counters.get(key, 0))

        steps = CounterMetricFamily("kaillm_decode_steps", "All decode steps including warmup.",
                                    labels=["shape"])
        for shape, count in counters.get("decode_by_shape", {}).copy().items():
            steps.add_metric([shape], count)
        yield steps
        hot = GaugeMetricFamily("kaillm_hot_experts_per_layer", "Resident trunk experts per layer.",
                                labels=["gpu"])
        for gpu, count in enumerate(stats.get("hot", ())):
            hot.add_metric([str(gpu)], count)
        yield hot
        memory = GaugeMetricFamily("kaillm_last_memory_bytes", "At load or last return to idle.",
                                   labels=["gpu", "kind"])
        for gpu, row in enumerate(stats.get("memory", ())):
            for key, value in row.items():
                memory.add_metric([str(gpu), key], value)
        yield memory
        graphs = CounterMetricFamily("kaillm_graph_events", "CUDA graph events.",
                                     labels=["model", "event"])
        for model, key in (("target", "graphs"), ("draft", "draft_graphs")):
            for event in ("captures", "replays", "evictions"):
                graphs.add_metric([model, event], stats.get(key, {}).get(event, 0))
        yield graphs

        # No routes.health() or timings.report() here: both may touch CUDA.
        timings = w.engine.timings
        samples = CounterMetricFamily("kaillm_profile_steps", "Completed profiled steps.",
                                      labels=["phase", "shape"])
        times = CounterMetricFamily("kaillm_profile_seconds", "CUDA spans and host submission spans, including nested spans.",
                                    labels=["phase", "shape", "operation"])
        volumes = CounterMetricFamily("kaillm_profile_experts", "Profiled trunk layer-expert counts.",
                                      labels=["phase", "shape", "kind"])
        payload = CounterMetricFamily("kaillm_profile_uva_payload_bytes", "Logical cold weight bytes.",
                                      labels=["phase", "shape"])
        for phase, shapes in timings.totals().items():
            for shape, data in shapes.items():
                labels = [phase, shape]
                samples.add_metric(labels, data["steps"])
                for op, value in data["ms"].items():
                    times.add_metric(labels+[op], value/1000)
                for key, value in data["experts"].items():
                    if key == "uva_payload_bytes":
                        payload.add_metric(labels, value)
                    else:
                        volumes.add_metric(labels+[key], value)
        yield samples
        yield times
        yield volumes
        yield payload
