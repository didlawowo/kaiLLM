from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from kaillm_nano.cli import parse
from kaillm_nano.graphs import DraftGraphs


class Buffer(np.ndarray):
    def copy_(self,x):
        self[...] = x
    def unbind(self):
        return tuple(self)


class FakeStage:
    def __init__(self,device,b,bound,embed):
        self.graph = None
        self.context = bound
        self.meta = np.empty((2,b),dtype=int).view(Buffer)
        self.data = np.empty_like(embed).view(Buffer)
        self.output = np.empty((b,1,3072))

    def run(self,fn,timings,stats):
        self.output.fill(-999)
        self.output[:] = fn(self.data,self.meta,self.context)
        return self.output


class DraftTests(unittest.TestCase):
    def test_opt_in(self):
        args = ["serve","--gguf","w","--tokenizer","t","--mtp","2","--mtp-gguf","m"]
        self.assertFalse(parse(args).draft_graph)
        self.assertTrue(parse(args+["--draft-graph"]).draft_graph)

    def test_reused_output_metadata_and_context(self):
        calls = []
        class Output:
            def __init__(self,v):
                self.v = v
            def view(self,*shape):
                return self.v.reshape(*shape)
        def draft(embed,hidden,batch):
            calls.append((batch[5].tolist(),batch[6]))
            return Output(embed+hidden)
        engine = SimpleNamespace(args=SimpleNamespace(ctx=8192),devices=[0,1],
                                 tables=[0,1],draft=SimpleNamespace(draft=draft),timings=None)
        torch = SimpleNamespace(long=int,tensor=lambda rows,**kwargs:np.array(rows),
                                empty=lambda shape,device,dtype:np.empty(shape,dtype=dtype).view(Buffer))
        graphs = DraftGraphs(True)
        with patch.dict("sys.modules",torch=torch), patch("kaillm_nano.graphs.Stage",FakeStage):
            embed = np.ones((2,3072))
            hidden = np.zeros((2,1,3072))
            for i in range(3):
                hidden = graphs.run(engine,[2,0],[62+i,20+i],embed,hidden)
                np.testing.assert_array_equal(hidden,i+1)
        self.assertEqual(calls,[([16446,20],64),([16447,21],64),([16448,22],128)])
        self.assertEqual(len(graphs.stages),2)
