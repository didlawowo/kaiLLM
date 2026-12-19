import queue
import threading
import unittest
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace
from kaillm_nano.cli import parse
from kaillm_nano.scheduling import prefill_groups, depth, verified, cache_repair
from kaillm_nano.weights import layout, placement


def args(*extra):
    return parse(["serve","--gguf","a","b","--tokenizer","tekken.json",*extra])


class Policy(unittest.TestCase):
    def test_decisions(self):
        for proposal,target,expected in [
                ([4,5],[1,2,3],[1]),([4,5],[4,2,3],[4,2]),
                ([4,5],[4,5,3],[4,5,3]),([],[8],[8])]:
            self.assertEqual(verified(proposal,target),expected)
            self.assertEqual(cache_repair(len(expected)),len(expected)-1)

    def test_mixed(self):
        jobs = [SimpleNamespace(prompt=list(range(n)),pos=4,limit=5,temperature=0,output=[7])
                for n in (4,8,16,19)]
        self.assertEqual([(t,len(g)) for t,g in prefill_groups(jobs,8)],[(4,1),(8,2)])
        self.assertEqual(depth(jobs,3,6),1)
        jobs[0].temperature = .3
        self.assertEqual(depth(jobs,3,64),0)

    def test_config(self):
        self.assertEqual(args("--mtp","2","--mtp-gguf","draft").places,4)
        for options in [("--ctx","100"),("--mtp","1"),("--kv","fp8"),("--places","0")]:
            with self.assertRaises(SystemExit),redirect_stderr(StringIO()):
                args(*options)

    def test_memory(self):
        data = {i:dict(**({"ssm_a":1} if i%5 else {}),
                       **({"ffn_up_exps":1} if i in range(3,31) else {})) for i in range(40)}
        self.assertEqual(sum(layout(data)[3:31]),14)
        hot,cold = placement(24<<30,3<<30,14,512)
        self.assertLessEqual(hot*3342336*14,21<<30)
        self.assertEqual(cold,(512-hot)*3342336*14)
        with self.assertRaises(MemoryError):
            placement(1,2,14,512)


class API(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from kaillm_nano.server import api
        def submit(job):
            job.events.put((4,None))
            job.events.put((5,"length"))
        worker = SimpleNamespace(incoming=SimpleNamespace(put_nowait=submit),
                                 failed=threading.Event(),eos=0,
                                 counters={},engine=SimpleNamespace(stats={}))
        self.args = args()
        self.client = TestClient(api(self.args,worker,lambda *a:SimpleNamespace(cached=1,
            events=queue.Queue(),cancel=threading.Event()),lambda b,c:[1,2],lambda s:"".join(map(str,s))))

    def test_text(self):
        self.assertEqual(self.client.get("/health").json()["kv"],"mxfp4")
        self.assertEqual(self.client.get("/v1/models").json()["data"][0]["id"],"nemochonk-nano")
        r = self.client.post("/v1/completions",json={"prompt":"a","max_tokens":2})
        self.assertEqual(r.json()["choices"][0]["text"],"45")
        self.assertEqual(r.json()["usage"]["total_tokens"],4)

    def test_stream(self):
        r = self.client.post("/v1/chat/completions",json={"stream":True,"messages":[],
                        "max_tokens":2,"stream_options":{"include_usage":True}})
        self.assertTrue(r.text.endswith("data: [DONE]\n\n"))
        self.assertIn('"completion_tokens": 2',r.text)

    def test_cache_usage(self):
        self.args.prefix_cache = True
        body = {"prompt":"a","max_tokens":2,"cache_salt":"agent-a"}
        r = self.client.post("/v1/completions",json=body)
        self.assertEqual(r.json()["usage"]["prompt_tokens_details"]["cached_tokens"],1)
        r = self.client.post("/v1/completions",json=dict(body,stream=True,stream_options={"include_usage":True}))
        self.assertIn('"cached_tokens": 1',r.text)
        self.assertEqual(self.client.post("/v1/completions",json=dict(body,cache_salt=5)).status_code,400)

    def test_reject(self):
        for req,status in [({"model":"other"},404),({"max_tokens":131072},400)]:
            self.assertEqual(self.client.post("/v1/completions",json=req).status_code,status)
