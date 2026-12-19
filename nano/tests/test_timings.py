from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kaillm_nano.timings import DecodeTimings


class Event:
    def __init__(self,clock):
        self.clock = clock

    def record(self,stream):
        self.stream = stream
        self.t = self.clock.now

    def query(self):
        return self.clock.ready

    def elapsed_time(self,other):
        assert self.stream == other.stream
        return other.t-self.t


class Timings(unittest.TestCase):
    def test_two_devices_and_rolling_window(self):
        clock = SimpleNamespace(now=0,ready=False)
        cuda = SimpleNamespace(current_stream=lambda d:SimpleNamespace(cuda_stream=d),
                               Event=lambda enable_timing:Event(clock))
        t = DecodeTimings(2)
        with patch.dict("sys.modules",torch=SimpleNamespace(cuda=cuda)):
            for batch in (1,2,4):
                t.begin(batch)
                with t.span("step",1):
                    for gpu in (0,1):
                        with t.span("moe_cold_uva",gpu):
                            clock.now += batch
                    with t.span("lm_head",1):
                        clock.now += 1
                t.finish()
                if batch==1:
                    self.assertEqual(t.report()["pending"],1)
                    clock.ready=True
        r = t.report()
        self.assertEqual(r["steps"],2)
        self.assertEqual(r["mean_batch"],3)
        self.assertEqual(r["mean_ms"]["step"],7)
        self.assertEqual(r["mean_ms"]["moe_cold_uva"],6)
        self.assertEqual(r["mean_ms"]["lm_head"],1)
        self.assertEqual(r["mean_ms"]["gdp"],0)

    def test_disabled(self):
        t = DecodeTimings(0)
        t.begin(1)
        with t.span("attention",0):
            pass
        t.finish()
        self.assertFalse(t.report()["enabled"])

    def test_prefill_distinct_payload_and_delay(self):
        import numpy as np
        clock = SimpleNamespace(now=0,ready=False)
        cuda = SimpleNamespace(current_stream=lambda d:SimpleNamespace(cuda_stream=d),
                               Event=lambda enable_timing:Event(clock))
        t = DecodeTimings(1,2)
        # Repeated cold visits count once per layer, including across requests.
        layers = [SimpleNamespace(cold_ids=ids,bytes_per_expert=3342336,layer=i)
                  for i,ids in [(3,[1,2]),(4,[1]),(5,[])]]
        host = SimpleNamespace(numpy=lambda:np.array([[10,7,3],[8,12,0],[0,20,0]]))
        with patch.dict("sys.modules",torch=SimpleNamespace(cuda=cuda)):
            for batch,width in [(1,64),(2,256),(1,512)]:
                t.begin_prefill(batch,width,4096)
                with t.span("step",1):
                    with t.span("stage0",0),t.span("ffn_total",0):
                        with t.span("moe_cold_uva",0):
                            clock.now += 4
                        clock.now += 6
                    with t.span("handoff",1):
                        clock.now += 2
                    with t.span("stage1",1):
                        clock.now += 8
                    t.chunk.copies.append((layers,host))
                t.finish()
                if width==64:
                    self.assertEqual(t.report()["prefill"]["pending"],1)
                    clock.ready=True
            t.begin(1)
            with t.span("step",1):
                clock.now += 99
            t.finish()
        data = t.report()
        self.assertEqual(data["mean_ms"]["step"],99)
        r = data["prefill"]
        self.assertEqual((r["chunks"],r["tokens"]),(2,1024))
        self.assertEqual(r["tokens_per_second"],25600)
        self.assertEqual(r["mean_ms"]["handoff"],2)
        self.assertEqual(r["mean_ms"]["ffn_other"],6)
        self.assertEqual(r["mean_per_chunk"],dict(unique_cold=3,cold_routes=22,
                                                 uva_payload_bytes=3*3342336))
        self.assertEqual(r["last"]["width"],512)
        self.assertEqual(r["layers"]["5"]["unique_cold"],0)

    def test_prefill_only(self):
        t = DecodeTimings(0,4)
        t.begin_prefill(1,64,64)
        t.finish()
        self.assertFalse(t.report()["enabled"])
        self.assertEqual(t.report()["prefill"]["chunks"],1)

    def test_graph_setup_and_decode_shapes(self):
        import numpy as np
        from kaillm_nano.prefill_stats import Chunk
        t = DecodeTimings(4)
        for width,phase in [(1,"warmup"),(1,"capture"),(1,"live"),(3,"live")]:
            t.begin(2,width)
            t.new_graph = phase=="capture"
            t.warming = phase=="warmup"
            t.route_sample = Chunk(0,0,0)
            expert = SimpleNamespace(layer=3,cold_ids=[1,2],bytes_per_expert=100)
            host = SimpleNamespace(numpy=lambda:np.array([[9,2,1]]))
            t.route_sample.copies.append(([expert],host))
            t.finish()
        r = t.report()
        self.assertEqual(r["excluded_steps"],{"warmup":1,"capture":1})
        self.assertEqual(r["steps"],2)
        self.assertEqual(set(r["by_shape"]),{"2x1","2x3"})
        self.assertEqual(r["by_shape"]["2x1"]["mean_per_step"],
                         dict(unique_cold=2,cold_routes=3,uva_payload_bytes=200))

    def test_prefill_pipeline_order_and_event_ownership(self):
        from kaillm_nano.scheduling import pipeline
        for window in (0,4):
            t = DecodeTimings(0,window)
            clock = SimpleNamespace(now=0,ready=True)
            cuda = SimpleNamespace(current_stream=lambda d:SimpleNamespace(cuda_stream=d),
                                   Event=lambda enable_timing:Event(clock))
            ops = []
            def produce(i):
                if i:
                    t.begin_prefill(2,512,512*(i+1))
                with t.prefill_span("stage0",0):
                    clock.now += i+1
                    ops.append(("gpu0",i))
                return i
            def transfer(i):
                ops.append(("copy",i))
                return i+10
            def consume(i,data):
                self.assertEqual(data,i+10)
                with t.prefill_span("stage1",1):
                    clock.now += 4
                    ops.append(("gpu1",i))
                return data*2
            with patch.dict("sys.modules",torch=SimpleNamespace(cuda=cuda)):
                t.begin_prefill(2,512,512)
                pipeline(3,produce,transfer,consume,t,1,lambda h:ops.append(("done",h)))
            self.assertEqual(ops,[("gpu0",0),("copy",0),("gpu0",1),("gpu1",0),
                                  ("copy",1),("gpu0",2),("gpu1",1),("copy",2),
                                  ("gpu1",2),("done",24)])
            report = t.report()["prefill"]
            self.assertEqual(report["chunks"],3 if window else 0)
            if window:
                self.assertEqual(report["mean_ms"]["stage0"],2)
                self.assertEqual(report["last"]["ms"]["stage0"],3)
                self.assertEqual(report["tokens"],3072)
                self.assertEqual(sum(r["step_ms"] for r in report["series"]),clock.now)

    def test_prefill_pipeline_bounds(self):
        from kaillm_nano.scheduling import pipeline_size
        from kaillm_nano.cli import parse
        a = parse(["serve","--gguf","g","--tokenizer","t","--pipeline-prefill","--chunk","2048"])
        jobs = [SimpleNamespace(prompt=range(n),pos=100,output=[]) for n in (9000,7000)]
        size = lambda: pipeline_size(jobs,jobs,a.chunk,a)
        self.assertEqual(size(),3)
        self.assertEqual(pipeline_size(jobs,jobs[:1],a.chunk,a),1)
        self.assertEqual(pipeline_size(jobs,jobs,256,a),1)
        jobs.pop()
        self.assertEqual(size(),4)
        a.mtp = 2
        self.assertEqual(size(),1)
        a.mtp = 0
        a.pipeline_prefill = False
        self.assertEqual(size(),1)

    def test_layer_reuse_is_per_step_and_shape(self):
        import numpy as np
        import json
        from kaillm_nano.prefill_stats import Chunk
        t = DecodeTimings(3)
        modules = [SimpleNamespace(layer=i,cold_ids=cold,bytes_per_expert=100)
                   for i,cold in [(3,[1]),(20,[])]]
        for batch,width,row in [(1,1,[1,1,1]),(2,1,[2,2,0]),
                                (1,3,[3,0,1]),(2,1,[1,1,2])]:
            t.begin(batch,width)
            t.route_sample = Chunk(0,0,0)
            for module in modules:
                host = SimpleNamespace(numpy=lambda:np.array([row]))
                t.route_sample.copies.append(([module],host))
            t.finish()
        shapes = json.loads(json.dumps(t.report()))["by_shape"]
        self.assertEqual(set(shapes),{"2x1","1x3"})
        pair = shapes["2x1"]
        self.assertEqual(pair["steps"],2)
        self.assertEqual(pair["layers"]["3"],dict(routes=4,cold_routes=1.5,
            unique_total=2.5,unique_hot=1.5,unique_cold=1,repeated_total=1.5,
            repeated_hot=1,repeated_cold=.5,uva_payload_bytes=100))
        self.assertEqual(pair["layers"]["20"]["unique_cold"],0)
        self.assertEqual(pair["expert_totals"]["unique_total"],5)
        self.assertEqual(pair["expert_totals"]["repeated_hot"],2.5)
        self.assertEqual(shapes["1x3"]["layers"]["3"]["repeated_total"],1)
