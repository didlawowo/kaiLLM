"""State ownership and rollback tests without a GPU or a model download."""
from types import SimpleNamespace
import unittest

from kaillm_nano.cli import parse
from kaillm_nano.prefix import PrefixPool


def job(prompt, salt=""):
    return SimpleNamespace(prompt=prompt,salt=salt,done=False,hidden=None,
                           prompt_hidden=None,output=[],pos=0,cached=0)


class State:
    def __init__(self):
        self.args = SimpleNamespace(prefix_cache=True)
        self.live = {}
        self.snapshot = {}

    def reset(self, slot):
        self.live[slot] = 0

    def save_prompt(self,slot):
        self.snapshot[slot] = self.live[slot]

    def restore_prompt(self,slot):
        self.live[slot] = self.snapshot[slot]


class Prefix(unittest.TestCase):
    def setUp(self):
        self.state = State()
        self.stats = {}
        self.pool = PrefixPool(self.state,self.stats)
        self.free = list(range(4))

    def admit(self,ids,salt=""):
        j = job(ids,salt)
        self.pool.acquire(j,self.free)
        return j

    def finish(self,j,output,overshoot=0):
        j.hidden = self.state.live[j.slot] = len(j.prompt)
        self.pool.save_prompt(j)
        j.output = output
        j.done = True
        j.hidden = j.pos = self.state.live[j.slot] = len(j.prompt)+len(output)-1+overshoot
        self.pool.release(j)
        self.free.append(j.slot)

    def test_90k_extension_four_conversations(self):
        jobs = [self.admit([i]*90000) for i in range(4)]
        for j in jobs:
            self.finish(j,[7,8,9])
        for old in reversed(jobs):
            j = self.admit(old.prompt+[7,8,9]+[10]*255)
            self.assertEqual((j.slot,j.pos,j.hidden),(old.slot,90002,90002))
            self.assertEqual(len(j.prompt)-j.pos,256)
        self.assertEqual(self.stats["prefix_reused_tokens"],360008)
        self.assertEqual(self.stats["prefix_idle_slots"],0)

    def test_reformatted_reply_restores_prompt(self):
        self.finish(self.admit([1,2]),[3,4,5])
        j = self.admit([1,2,7])
        self.assertEqual((j.pos,j.hidden,self.state.live[j.slot]),(2,2,2))
        self.assertEqual(self.stats["prefix_prompt_restores"],1)
        self.finish(j,[8])
        self.assertEqual(self.admit([1,2,7]).cached,3)

    def test_early_eos_drops_speculative_tail(self):
        self.finish(self.admit([1,2]),[3,0],overshoot=2)
        j = self.admit([1,2,3,4])
        self.assertEqual((j.pos,self.state.live[j.slot]),(2,2))

    def test_no_reuse_for_mismatch_or_shorter_prefix(self):
        self.finish(self.admit([1,2,3]),[4])
        for prompt in [[1,2],[1,8,3,4]]:
            self.assertEqual(self.admit(prompt).cached,0)

    def test_salt_cancel_and_exclusive_access(self):
        self.finish(self.admit([1,2],"a"),[3])
        self.assertEqual(self.admit([1,2],"b").cached,0)
        live = self.admit([1,2],"a")
        self.assertEqual(live.cached,2)
        self.assertEqual(self.admit([1,2],"a").cached,0)
        self.pool.release(live)  # cancelled, not completed
        self.free.append(live.slot)
        self.assertEqual(self.admit([1,2],"a").cached,0)

    def test_longest_match_then_oldest_eviction(self):
        jobs = [self.admit(ids) for ids in [[1],[1,2],[3],[4]]]
        for j in jobs:
            self.finish(j,[5])
        selected = self.admit([1,2,3])
        self.assertEqual(selected.slot,jobs[1].slot)
        self.assertEqual(self.admit([7]).slot,jobs[0].slot)
        self.assertEqual(self.stats["prefix_evictions"],1)

    def test_disabled_default(self):
        self.state.args = parse(["serve","--gguf","x","--tokenizer","y"])
        self.pool = PrefixPool(self.state,self.stats)
        self.finish(self.admit([1,2]),[3,4])
        self.assertEqual(self.admit([1,2,3]).pos,0)
        self.assertFalse(self.state.snapshot)
        self.assertFalse(self.stats["prefix_cache"])


class HTTPProbe(unittest.TestCase):
    def test_isolated_warm_cold(self):
        import io
        import json
        from unittest.mock import patch
        from kaillm_nano.prefix_probe import run
        seen = {}
        def respond(req,timeout):
            if isinstance(req,str):
                return io.BytesIO(b'{"prefix_cache":true,"ctx":32768,"mtp":0}')
            body = json.loads(req.data)
            salt = body["cache_salt"]
            prior = seen.get(salt,[])
            self.assertEqual(body["prompt"][:len(prior)],prior)
            seen[salt] = body["prompt"]
            usage = dict(prompt_tokens_details=dict(cached_tokens=len(prior)),completion_tokens=1)
            events = [dict(choices=[dict(text="42")]),dict(choices=[],usage=usage)]
            return io.BytesIO(("".join("data: "+json.dumps(e)+"\n\n" for e in events)
                               +"data: [DONE]\n\n").encode())
        with patch("urllib.request.urlopen",respond):
            result = run("http://localhost:8000",[1,2,3],[4,5],4,30,"nano")
        self.assertTrue(result["ok"])
        self.assertEqual(len(seen),2)
        self.assertEqual(result["warm"]["cached"],3)


class WorkerBridge(unittest.TestCase):
    def test_partial_and_exact_mtp_resume(self):
        # Load the worker with a tiny CPU tensor stand-in. No production module
        # is patched outside this test, even when Torch is installed.
        import importlib.util
        import sys
        from pathlib import Path
        from unittest.mock import patch, Mock
        import numpy as np
        spec = importlib.util.spec_from_file_location(
            "kaillm_nano._worker_test",Path(__file__).parents[1]/"kaillm_nano/worker.py")
        mod = importlib.util.module_from_spec(spec)
        fake = SimpleNamespace(inference_mode=lambda:lambda fn:fn,tensor=np.array,stack=np.stack)
        with patch.dict(sys.modules,{"torch":fake}):
            spec.loader.exec_module(mod)
        engine = State()
        engine.args.places = 1
        engine.args.mtp = 2
        engine.predict = Mock()
        worker = mod.Worker(engine,0)
        first = mod.Job([1,2],2,0,0)
        worker.admit(first)
        first.hidden = np.array([4.])
        worker.pool.save_prompt(first)
        first.pos = 3
        first.hidden = np.array([9.])
        first.emit([3,5])
        worker.pool.release(first)
        worker.free.append(first.slot)
        extension = mod.Job([1,2,3,5,7],2,0,0)
        worker.admit(extension)
        self.assertEqual(extension.pos,3)
        slots,starts,tokens,hidden = engine.predict.call_args.args
        self.assertEqual((slots,starts,tokens.tolist(),hidden.tolist()),([0],[2],[[5]],[[[9.]]]))
        extension.pos = 5
        extension.hidden = np.array([11.])
        worker.pool.save_prompt(extension)
        extension.emit([0])
        worker.pool.release(extension)
        worker.free.append(extension.slot)
        repeat = mod.Job(extension.prompt,1,0,0)
        worker.admit(repeat)
        self.assertEqual(engine.predict.call_count,1)
        worker.sample = Mock(return_value=[8])
        worker.first_tokens([repeat])
        self.assertEqual(repeat.output,[8])
        self.assertEqual(worker.counters["prompt_tokens"],0)
        self.assertEqual(worker.counters["prefix_reused_tokens"],8)
