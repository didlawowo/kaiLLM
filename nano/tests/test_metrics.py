import io
import json
import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from kaillm_nano.cli import parse
from kaillm_nano.concurrency import profile_delta, stream
from kaillm_nano.server import api
from kaillm_nano.timings import DecodeTimings


class Metrics(unittest.TestCase):
    def setUp(self):
        self.timings = DecodeTimings(1,1)
        self.worker = SimpleNamespace(engine=SimpleNamespace(
            stats=dict(hot=[407,404],memory=[{"free":1024}]),timings=self.timings,
            routes=Mock()),counters=dict(generated=12,decode_by_shape={"2x1":4}),
            active=[],incoming=queue.Queue(),failed=threading.Event(),eos=0)
        args = parse(["serve","--gguf","m","--tokenizer","t"])
        def job(*args):
            q = queue.Queue()
            q.put((9,"length"))
            return SimpleNamespace(events=q,cancel=threading.Event())
        self.client = TestClient(api(args,self.worker,job,lambda *_:[1],lambda _:"text"))

    def samples(self):
        response = self.client.get("/metrics")
        self.assertEqual(response.status_code,200)
        self.assertTrue(response.headers["content-type"].startswith("text/plain"))
        samples = {}
        for family in text_string_to_metric_families(response.text):
            for sample in family.samples:
                key = (sample.name,tuple(sorted(sample.labels.items())))
                self.assertNotIn(key,samples)
                samples[key] = sample.value
        return lambda name,**labels:samples[("kaillm_"+name,tuple(sorted(labels.items())))]

    def test_idle_active_and_failed_without_gpu(self):
        def job(done,cancel):
            flag = threading.Event()
            if cancel:
                flag.set()
            return SimpleNamespace(done=done,cancel=flag)
        self.worker.active = [job(False,False),job(True,False),job(False,True)]
        self.worker.incoming.put(1)
        with patch.object(self.timings,"_drain",side_effect=AssertionError):
            data = self.samples()
        self.worker.engine.routes.health.assert_not_called()
        self.worker.engine.routes.snapshot.assert_not_called()
        self.assertEqual(data("waiting"),1)
        self.assertEqual(data("running"),1)
        self.assertEqual(data("generated_total"),12)
        self.assertEqual(data("last_memory_bytes",gpu="0",kind="free"),1024)
        self.assertEqual(data("decode_steps_total",shape="2x1"),4)
        self.assertEqual(data("worker_up"),1)
        self.worker.failed.set()
        self.assertEqual(self.samples()("worker_up"),0)

    def test_results_and_rejection(self):
        self.worker.incoming = queue.Queue(maxsize=2)
        for streaming in (False,True):
            r = self.client.post("/v1/completions",json=dict(prompt="secret",stream=streaming))
            self.assertEqual(r.status_code,200)
        self.assertEqual(self.client.post("/v1/completions",json=dict(prompt="x")).status_code,429)
        data = self.samples()
        self.assertEqual(data("requests_total",result="length"),2)
        self.assertEqual(data("requests_total",result="queue_full"),1)
        self.assertEqual(data("requests_total",result="cancelled"),0)
        self.assertEqual(data("request_seconds_count"),2)
        self.assertNotIn("secret",self.client.get("/metrics").text)

    def test_trial_survives_rollover(self):
        t = self.timings
        def chunk(ms,n):
            t.begin_prefill(2,n,4096)
            t.chunk.result = lambda _:dict(ms={"step":ms},layers={"3":dict(
                unique_cold=2,cold_routes=3,uva_payload_bytes=100)},tokens=2*n,
                batch=2,width=n,context=4096)
            t.finish()
        chunk(999,512)
        before = t.totals()
        chunk(10,512)
        chunk(20,333)
        t.begin(2)
        t.new_graph = True
        t.finish()
        t.begin(2)
        t.finish()
        after = t.report()
        self.assertEqual(after["prefill"]["chunks"],1)
        changes = profile_delta(before,after["totals"])
        self.assertEqual(changes["prefill"]["2"]["steps"],2)
        self.assertEqual(changes["prefill"]["2"]["mean_ms"]["step"],15)
        self.assertEqual(changes["decode"]["2x1"]["steps"],1)
        data = self.samples()
        self.assertEqual(data("profile_steps_total",phase="prefill",shape="2"),3)
        self.assertAlmostEqual(data("profile_seconds_total",phase="prefill",shape="2",operation="step"),1.029)
        self.assertEqual(data("profile_uva_payload_bytes_total",phase="prefill",shape="2"),300)

    def test_client_distinguishes_empty_event_and_text(self):
        frames = [dict(choices=[dict(text=v,finish_reason="stop" if v=="b" else None)])
                  for v in ("","a","b")]
        frames.append(dict(choices=[],usage=dict(prompt_tokens=1,completion_tokens=3)))
        response = io.BytesIO(("".join("data: "+json.dumps(f)+"\n\n" for f in frames)
                               +"data: [DONE]\n\n").encode())
        with patch("kaillm_nano.concurrency.urlopen",return_value=response),\
             patch("kaillm_nano.concurrency.time.perf_counter",side_effect=[0,1,3,3.5,4]):
            data = stream(None,10,Mock())
        self.assertEqual(data["ttft_ms"],1000)
        self.assertEqual(data["first_text_ms"],3000)
        self.assertEqual(data["p95_text_gap_ms"],500)
        self.assertEqual(data["max_text_gap_ms"],500)
