import json
import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from fastapi.testclient import TestClient
from kaillm_nano.cli import parse
from kaillm_nano.chat import Markers, Reply, effort
from kaillm_nano.server import api
from kaillm_nano.timings import DecodeTimings


class Chat(unittest.TestCase):
    def setUp(self):
        self.markers = Markers(10,11)
        self.tokenizer = Mock()
        self.tokenizer.encode_chat_completion.return_value.tokens = [1,2]
        self.request = Mock()
        self.generated = [10,3,4,11,5,6,0]
        self.msg = {"messages":[{"role":"user","content":"test"}]}
        def submit(job):
            self.job = job
            for i,t in enumerate(self.generated):
                end = ("stop" if t==0 else "length") if i==len(self.generated)-1 else None
                job.events.put((t,end))
        worker = SimpleNamespace(incoming=SimpleNamespace(put_nowait=submit),
                                 failed=threading.Event(),eos=0,counters={},
                                 engine=SimpleNamespace(stats={},timings=DecodeTimings(4)))
        args = parse(["serve","--gguf","x","--tokenizer","y"])
        def encode(body,chat):
            return self.markers.encode(self.tokenizer,self.request,body)
        self.client = TestClient(api(args,worker,lambda *a:SimpleNamespace(
            events=queue.Queue(),cancel=threading.Event(),blocked=()),encode,self.decode,self.markers))

    @staticmethod
    def decode(ids):
        pieces = {3:b"\xc3",4:b"\xa9",5:b"4",6:b"2",0:b""}
        return b"".join(pieces[i] for i in ids).decode("utf-8","replace")

    def test_effort(self):
        for mode,expected in [("low","low"),("medium","high"),("high","high"),("max","max")]:
            body = dict(self.msg,reasoning_effort=mode)
            self.assertEqual(effort(body),expected)
            self.assertEqual(self.markers.encode(self.tokenizer,self.request,body),[1,2])
            self.assertEqual(self.request.from_openai.call_args.kwargs["reasoning_effort"],expected)
        r = self.client.post("/v1/chat/completions",json=dict(self.msg,reasoning_effort="bad"))
        self.assertEqual(r.status_code,400)

    def test_disabled(self):
        self.generated = [5,6,0]
        for extra in [{},{"reasoning_effort":"none"},{"reasoning_effort":None},
                      {"reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":False}}]:
            body = dict(self.msg,**extra)
            self.assertEqual(self.markers.encode(self.tokenizer,self.request,body),[1,2,10,11])
            r = self.client.post("/v1/chat/completions",json=body)
            self.assertEqual(r.status_code,200)
            self.assertEqual(self.job.blocked,(10,11))
            self.assertEqual(r.json()["choices"][0]["message"]["content"],"42")
            self.assertEqual(r.json()["usage"]["completion_tokens_details"]["reasoning_tokens"],0)
        self.tokenizer.encode_chat_completion.return_value.tokens = [2,10]
        self.assertEqual(self.markers.encode(self.tokenizer,self.request,self.msg),[2,10,11])

    def test_both_modes(self):
        body = dict(self.msg,reasoning_effort="low")
        full = self.client.post("/v1/chat/completions",json=body).json()
        self.assertEqual(self.job.blocked,())
        msg = full["choices"][0]["message"]
        self.assertEqual(msg,dict(role="assistant",content="42",reasoning_content="é"))
        self.assertEqual(full["usage"]["completion_tokens_details"]["reasoning_tokens"],2)
        r = self.client.post("/v1/chat/completions",json=dict(body,stream=True,
                             stream_options={"include_usage":True}))
        chunks = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: {")]
        self.assertEqual(chunks[-1]["usage"],full["usage"])
        deltas = [c["choices"][0]["delta"] for c in chunks[:-1]]
        self.assertEqual(deltas[0],dict(role="assistant",reasoning_content="é"))
        self.assertEqual("".join(d.get("content","") for d in deltas),"42")
        self.assertEqual(deltas[1]["content"],"4")

    def test_open_prompt_and_incomplete_thought(self):
        self.tokenizer.encode_chat_completion.return_value.tokens = [1,10]
        self.generated = [3,4]
        r = self.client.post("/v1/chat/completions",json=dict(self.msg,reasoning_effort="high"))
        self.assertEqual(r.json()["choices"][0]["message"],
                         dict(role="assistant",content="",reasoning_content="é"))
        out = Reply(self.decode,self.markers)
        self.assertFalse(out.push(3,None))
        self.assertEqual(out.push(4,"length"),{"content":"é"})

    def test_timings_endpoint(self):
        result = self.client.get("/v1/timings").json()
        self.assertTrue(result["enabled"])
        self.assertEqual(result["window"],4)
        self.assertEqual(result["steps"],0)

    def test_markers(self):
        instruct = SimpleNamespace(BEGIN_THINK=10,END_THINK=11)
        self.assertEqual(Markers.from_tokenizer(SimpleNamespace(instruct_tokenizer=instruct)),self.markers)
