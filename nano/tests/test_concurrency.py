import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kaillm_nano.concurrency import trial
from kaillm_nano.graphs import DecodeGraphs,context_bound
from kaillm_nano.probe import parse,header
from kaillm_nano.scheduling import advance_draft,depth


class ConcurrencyTests(unittest.TestCase):
    def test_explicit_probe_arguments(self):
        for batch in (1,2,4):
            info = header(parse(["q8","--batch",str(batch)]))
            self.assertEqual(info["batch"],batch)
            self.assertNotIn("threads",info)
        self.assertNotIn("batch",header(parse(["cpu","--threads","2"])))
        info = header(parse(["attention","--width","3","--batch","4","--context","131072"]))
        self.assertEqual(info["width"]*info["batch"],12)

    def test_peer_finishing(self):
        a,b = [SimpleNamespace(temperature=0,limit=n,pos=32760,output=[101]) for n in (2,8)]
        self.assertEqual(depth([a,b],2,32768),0)
        self.assertTrue(advance_draft([a,b],False))
        self.assertEqual(depth([b],2,32768),2)
        self.assertFalse(advance_draft([a],False))
        self.assertTrue(advance_draft([a],True))
        a.temperature = .5
        self.assertTrue(advance_draft([a,b],False))

    def test_lru_device_isolation_and_long_context(self):
        graphs = DecodeGraphs(True,6)
        with patch("kaillm_nano.graphs.Stage") as make:
            make.side_effect = lambda *a:SimpleNamespace(graph=True)
            for ctx,n in [(32768,10),(131072,12)]:
                bounds = sorted({context_bound([pos],3,ctx) for pos in range(ctx-2)})
                self.assertEqual(len(bounds),n)
                for bound in bounds:
                    for rank in [0,1]:
                        graphs.use(rank,4,3,bound,rank,None)
                self.assertEqual(len(graphs.stages),12)
                for rank in [0,1]:
                    prev = graphs.use(rank,4,3,ctx,rank,None)
                    graphs.use(rank,2,3,ctx,rank,None)
                    self.assertIs(prev,graphs.use(rank,4,3,ctx,rank,None))
                    self.assertEqual(sum(k[0]==rank for k in graphs.stages),6)
            self.assertGreater(graphs.stats["evictions"],0)

    def test_long_context_matrix(self):
        args = SimpleNamespace(url="http://nano",timeout=10,output=256,stagger=7,model="nano",
                               generation_url="https://gateway/v1/completions",api_key_env="TEST_KEY")
        inputs = [[i]*131072 for i in range(4)]
        for context in [32768,131072]:
            for batch in [2,4]:
                prompt = context-args.output
                total = sum(args.output-i*args.stagger for i in range(batch))
                def health(n):
                    return dict(ctx=131072,places=4,mtp=2,hot=[392,321],
                                prompt_tokens=prompt*batch*n,generated=n*total,
                                expert_routes=dict(decode=dict(routes=n*2800,cold_routes=n*50),
                                                   prefill=dict(routes=n*5600,cold_routes=n*300)),
                                decode_by_shape={f"{batch}x3":53*n,"1x1":4*n},
                                graphs=dict(steps_by_shape={f"{batch}x3":50*n}))
                snapshots = iter([health(0),health(1)])
                def handle(req,timeout):
                    if isinstance(req,str):
                        self.assertTrue(req.startswith("http://nano/"))
                        data = next(snapshots) if req.endswith("/health") else {}
                        return io.BytesIO(json.dumps(data).encode())
                    self.assertEqual(req.full_url,args.generation_url)
                    self.assertEqual(req.get_header("Authorization"),"Bearer example")
                    body = json.loads(req.data)
                    self.assertEqual(len(body["prompt"]),prompt)
                    text = str(body["prompt"][0])
                    frames = [dict(choices=[dict(text=text,finish_reason="length")]),
                              dict(choices=[],usage=dict(prompt_tokens=prompt,
                                                        completion_tokens=body["max_tokens"]))]
                    return io.BytesIO(("".join("data: "+json.dumps(f)+"\n\n" for f in frames)
                                       +"data: [DONE]\n\n").encode())
                with patch("kaillm_nano.concurrency.urlopen",handle),patch.dict("os.environ",TEST_KEY="example"):
                    report = trial(args,inputs[:batch],context)
                self.assertEqual(report["full_batch_steps"],53)
                self.assertEqual(report["graphs"]["steps_by_shape"][f"{batch}x3"],50)
                self.assertEqual(len({s["text_sha256"] for s in report["sessions"]}),batch)
                self.assertAlmostEqual(report["prefill"]["cold_fraction"],300/5600)
                self.assertAlmostEqual(report["cold"]["cold_fraction"],50/2800)
