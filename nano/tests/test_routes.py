import io
import json
from pathlib import Path
import queue
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kaillm_nano.cli import parse
from kaillm_nano.profile import collect, delta, rank
from kaillm_nano.routes import summarize, validate_order


def counts(n):
    return {str(i):dict(prefill=[n]*10+[0]*502,decode=[0]*10+[2*n]*10+[0]*492)
            for i in range(3,31)}


class RouteTests(unittest.TestCase):
    def test_hot_ids_are_not_assumed_contiguous(self):
        report = summarize(counts(1),{str(i):[1,2,11,12,13,14] for i in range(3,31)})
        self.assertEqual(report["routes"],28*30)
        self.assertEqual(report["cold_routes"],28*20)
        self.assertAlmostEqual(report["cold_fraction"],2/3)
        self.assertAlmostEqual(report["layers"]["3"]["prefill"]["cold_fraction"],.8)
        self.assertAlmostEqual(report["decode"]["cold_fraction"],.6)
        self.assertIsNone(summarize(counts(0),{k:[] for k in counts(0)})["cold_fraction"])

    def test_weighted(self):
        c = {"1":{"prefill":[1,0],"decode":[1,0]},"9":{"prefill":[0,8],"decode":[0,0]}}
        self.assertEqual(summarize(c,{"1":[0],"9":[0]})["cold_fraction"],.8)

    def test_delta(self):
        a = dict(run_id="a",requests=10,hot={},counts=counts(7))
        b = dict(a,requests=12,counts=counts(9))
        self.assertEqual(delta(a,b,2),counts(2))
        for bad in [dict(b,run_id="b"),dict(b,requests=13),dict(b,counts=counts(3))]:
            with self.assertRaises(ValueError):
                delta(a,bad,2)
        b["counts"]["3"]["decode"][10] += 10
        with self.assertRaises(ValueError):
            delta(a,b,2)

    def test_order(self):
        self.assertEqual(rank(counts(1),"prefill")["3"],list(range(512)))
        self.assertEqual(rank(counts(1),"all")["3"][:10],list(range(10,20)))
        with self.assertRaises(ValueError):
            rank(counts(0),"decode")
        for bad in [[0]*512,list(range(511)),[False]+list(range(1,512))]:
            with self.assertRaises(ValueError):
                validate_order(bad)

    def test_client_against_api(self):
        from fastapi.testclient import TestClient
        from kaillm_nano.server import api
        args = parse(["serve","--gguf","x","--tokenizer","y","--profile-routes"])
        self.assertTrue(args.profile_routes)
        class FakeRoutes:
            run_id = "run"
            samples = 5
            hot = {k:list(range(10)) for k in counts(0)}
            def snapshot(self):
                return counts(self.samples)
            def health(self):
                return summarize(self.snapshot(),self.hot)
        routes = FakeRoutes()
        def submit(job):
            routes.samples += 1
            job.events.put((4,None))
            job.events.put((5,None))
            job.events.put((6,"length"))
        worker = SimpleNamespace(active=[],incoming=SimpleNamespace(
            put_nowait=submit,empty=lambda:True),failed=threading.Event(),eos=0,
            counters={},engine=SimpleNamespace(stats={},routes=routes))
        app = api(args,worker,lambda *a:SimpleNamespace(events=queue.Queue(),cancel=threading.Event()),
                  lambda body,chat:[1],lambda tokens:"ok")
        with TestClient(app) as client,tempfile.TemporaryDirectory() as d:
            def request(req,timeout):
                response = client.request(req.method if hasattr(req,"method") else req.get_method(),
                                          req.selector,content=req.data,headers=dict(req.header_items()))
                response.raise_for_status()
                return io.BytesIO(response.content)
            prompts = Path(d)/"prompts.jsonl"
            prompts.write_text('{"prompt":"a"}\n{"messages":[{"role":"user","content":"b"}]}\n[1]\n')
            output = Path(d)/"profile.json"
            params = SimpleNamespace(prompts=prompts,output=output,url="http://testserver",
                                     model=args.served_model_name,max_tokens=3,phase="decode",
                                     timeout=30,concurrency=2)
            with patch("kaillm_nano.profile.urlopen",request):
                result = collect(params)
            self.assertEqual(result["observed"]["routes"],28*30*3)
            self.assertEqual(result["observed"]["decode"]["cold_fraction"],1)
            self.assertEqual(result["estimated_same_sample"]["decode"]["cold_fraction"],0)
            profile = json.loads(output.read_text())
            self.assertEqual(len(profile),28)
            for order in profile.values():
                validate_order(order)
                self.assertEqual(order[:10],list(range(10,20)))
            self.assertEqual(client.get("/health").json()["expert_routes"]["routes"],28*30*8)
            worker.active.append(True)
            self.assertEqual(client.get("/v1/expert-routes").status_code,409)
            worker.engine.routes = None
            self.assertEqual(client.get("/v1/expert-routes").status_code,409)
