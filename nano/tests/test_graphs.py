from contextlib import nullcontext
from types import SimpleNamespace
import unittest
import numpy as np
from unittest.mock import MagicMock, Mock, patch

from kaillm_nano.cli import parse
from kaillm_nano.graphs import DecodeGraphs, Stage, context_bound, verification_indices
from kaillm_nano.timings import DecodeTimings


class GraphTests(unittest.TestCase):
    def test_controls(self):
        base = ["serve","--gguf","w","--tokenizer","t"]
        args = parse(base)
        self.assertFalse(args.no_graph or args.no_q8_gemv)
        args = parse(base+["--no-graph","--no-q8-gemv"])
        self.assertTrue(args.no_graph and args.no_q8_gemv)

    def test_context_bound(self):
        self.assertEqual(context_bound([0],1,8192),64)
        self.assertEqual(context_bound([512,2047],1,8192),2048)
        self.assertEqual(context_bound([2048,5],1,8192),4096)
        self.assertEqual(context_bound([1984],64,8192),2048)
        self.assertEqual(context_bound([4096],1,4160),4160)

    def test_live_steps_and_single_capture(self):
        cuda = Mock()
        cuda.graph.return_value = nullcontext()
        cuda.stream.return_value = nullcontext()
        stats = DecodeGraphs(True).stats
        fn = Mock()
        with patch.dict("sys.modules",torch=SimpleNamespace(cuda=cuda)):
            stage = Stage.__new__(Stage)
            stage.context,stage.meta,stage.data = 128,Mock(),MagicMock(device=0)
            stage.graph,stage.events,stage.stream,stage.warm = None,[],Mock(),0
            timer = DecodeTimings(0)
            for _ in range(7):
                stage.run(fn,timer,stats)
            self.assertEqual(fn.call_count,4)  # 3 real warmups, 1 capture
            self.assertEqual((stats["enabled"],stats["captures"],stats["replays"]),(True,1,4))
            self.assertEqual(cuda.CUDAGraph.return_value.replay.call_count,4)

    def test_reuse_slots_and_cache_buckets(self):
        graphs = DecodeGraphs(True)
        cuda = Mock()
        cuda.device.side_effect = lambda d:nullcontext()
        torch = SimpleNamespace(cuda=cuda,long=int,tensor=lambda rows,**kw:rows)
        engine = SimpleNamespace(args=SimpleNamespace(ctx=8192),devices=[0,1],
                                 timings=DecodeTimings(0))
        with patch.dict("sys.modules",torch=torch), patch("kaillm_nano.graphs.Stage") as make:
            make.side_effect = lambda d,b,c,x:Mock(context=c)
            graphs.run(engine,[0],[94],[3],1)
            src,dst = graphs.stages[0,1,1,128],graphs.stages[1,1,1,128]
            graphs.run(engine,[3],[95],[4],1)
            self.assertEqual(make.call_count,2)
            src.data.copy_.assert_called_with([4])
            dst.data.copy_.assert_called_with(src.run.return_value)
            dst.meta.copy_.assert_called_with([[3],[95]])
            graphs.run(engine,[2,0],[95,12],[4,2],1)
            self.assertEqual(make.call_count,4)
            graphs.run(engine,[0],[128],[7],1)
            self.assertEqual(make.call_count,6)
            self.assertEqual(len(graphs.stages),6)
            self.assertEqual(graphs.stages[1,1,1,256].context,256)

    def test_external_timing_not_pooled_or_reused_by_eager(self):
        class Event:
            def __init__(self,enable_timing,external):
                assert enable_timing and external
            def record(self,stream):
                self.time = clock.now
            def elapsed_time(self,other):
                return other.time-self.time
        clock = SimpleNamespace(now=0,cuda_stream=99)
        cuda = SimpleNamespace(Event=Event,current_stream=lambda _:clock)
        t = DecodeTimings(2)
        pairs = []
        with patch.dict("sys.modules",torch=SimpleNamespace(cuda=cuda)):
            t.begin(1)
            with t.capture(pairs):
                with t.span("ffn_total",0):
                    with t.span("moe_hot",0):
                        clock.now += 2
                    clock.now += 3
            self.assertEqual(len(pairs),2)
            t.replayed(pairs)
            t.finish()
            t.begin(1)
            pairs[0][2].time = 4
            t.replayed(pairs)
            t.finish()
        mean = t.report()["mean_ms"]
        self.assertEqual(mean["moe_hot"],3)
        self.assertEqual(mean["ffn_other"],2)
        self.assertFalse(any(t.pool.values()))

    def test_mtp_indices_mixed_acceptance(self):
        for width in (2,3,4):
            accepted = np.array([width,1,2])
            last,conv = verification_indices(np.arange(3),accepted,width,np.arange(3))
            for i,n in enumerate(accepted):
                self.assertEqual(last[i],i*width+n-1)
                np.testing.assert_array_equal(conv[i],np.arange(n,n+3)+i*(width+3))

    def test_target_width_and_positions(self):
        graphs = DecodeGraphs(True)
        cuda = Mock()
        cuda.device.side_effect = lambda d:nullcontext()
        class Array(np.ndarray):
            def unbind(self):
                return tuple(self)
            def expand(self,b,t):
                return np.broadcast_to(self,(len(self),t)).view(Array)
            def contiguous(self):
                return self.copy()
        torch = SimpleNamespace(cuda=cuda,long=int,arange=lambda n,device:np.arange(n),
                                tensor=lambda rows,**kw:np.asarray(rows).view(Array))
        engine = SimpleNamespace(args=SimpleNamespace(ctx=8192),devices=[0,1],
                                 tables=[0,1],stage=Mock(return_value=Mock()),timings=DecodeTimings(0))
        def stage(d,b,c,x):
            m = Mock(context=c)
            m.meta.copy_.side_effect = lambda data:setattr(m,"live",data)
            m.run.side_effect = lambda fn,*args:fn(x,m.live,c)
            return m
        with patch.dict("sys.modules",torch=torch), patch("kaillm_nano.graphs.Stage",side_effect=stage):
            for width in [1,3,2,3]:
                graphs.run(engine,[3,1],[2046,21],Mock(),width)
                _,_,batch,snapshot,decode = engine.stage.call_args.args
                self.assertEqual(snapshot,width>1)
                self.assertTrue(decode)
                self.assertEqual(batch[1],width)
                self.assertEqual(batch[-1],4096 if width==3 else 2048)
                np.testing.assert_array_equal(batch[3],[3]*width+[1]*width)
                pos = [2046+i for i in range(width)]+[21+i for i in range(width)]
                np.testing.assert_array_equal(batch[4],pos)
                np.testing.assert_array_equal(batch[5],np.array(pos)+batch[3]*8192)
        self.assertEqual(len(graphs.stages),6)
        self.assertEqual(graphs.stats["steps_by_width"],{"1":1,"3":2,"2":1})
