from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from kaillm_nano.checkpoint import inspect
from kaillm_nano.formats import iter_experts, logical_tensor
from kaillm_nano.weights import read, expert_batches, load_matrix


def tensor(name, kind, shape, physical):
    value = np.float32(0) if kind == "F32" else np.uint8(0)
    return SimpleNamespace(name=name+".weight", tensor_type=SimpleNamespace(name=kind),
                           shape=np.array(shape,dtype=np.uint64),
                           data=np.broadcast_to(value,physical))


def reader(tensors):
    return patch.dict("sys.modules",gguf=SimpleNamespace(
        GGUFReader=lambda path,mode: SimpleNamespace(fields={},tensors=tensors)))


def pair(i):
    return [tensor(f"blk.{i}.ffn_up_exps","MXFP4",(768,4096,512,1),(1,512,4096,408)),
            tensor(f"blk.{i}.ffn_down_exps","MXFP4",(4096,768,512,1),(1,512,768,2176))]


class Padding(unittest.TestCase):
    def test_padded_shard(self):
        items = pair(3)+[
            tensor("blk.3.attn_q","Q8_0",(3072,4096,1,1),(1,1,4096,3264)),
            tensor("blk.3.ffn_latent_up","Q8_0",(768,3072,1,1),(1,1,3072,816)),
            tensor("blk.3.attn_norm","F32",(3072,1,1,1),(1,1,1,3072)),
            tensor("output","Q8_0",(3072,262144,1,1),(1,1,262144,3264)),
            tensor("blk.40.ffn_up_exps","Q8_0",(768,4096,512,1),(1,512,4096,816))]
        with reader(items):
            _,root,layers = read(["part1"])
        for src in items:
            dst = root["output"] if src.name=="output.weight" else layers[int(src.name.split(".")[1])][src.name.split(".")[2]]
            np.testing.assert_array_equal(dst.shape,src.shape[:len(dst.shape)])
            self.assertTrue(np.shares_memory(dst.data,src.data))
            self.assertEqual(dst.data.nbytes,src.data.nbytes)
        self.assertEqual(root["output"].data.shape,(262144,3264))
        self.assertEqual(layers[3]["attn_norm"].data.shape,(3072,))
        self.assertEqual(layers[3]["ffn_latent_up"].data.shape,(3072,816))
        self.assertEqual(layers[40]["ffn_up_exps"].shape,(768,4096,512))
        # Exercise the actual dispatch on CPU without importing CUDA packages.
        class Fake:
            def __init__(self,x):
                self.shape=x.shape
            def to(self,device):
                return self
            def contiguous(self):
                return self
        with patch.dict("sys.modules",torch=SimpleNamespace(from_numpy=Fake),
                        **{"kaillm_nano.q8":SimpleNamespace(Q8=lambda x:x)}):
            q = load_matrix(layers[3]["attn_q"],"cpu","q8_0")
            self.assertEqual(q.shape,(4096,96,34))
            ids,weights = next(expert_batches(layers[3],"cpu",chunk=1))
            self.assertEqual(ids,[0])
            self.assertEqual([x.shape for x in weights],
                             [(1,4096,384),(1,768,2048),(1,4096,24),(1,768,128)])

    def test_checkpoint_and_tp_iterator(self):
        with reader([t for i in range(3,31) for t in pair(i)]):
            self.assertEqual(len(inspect(["part1"])["sha256"]),4)
            self.assertEqual(next(iter_experts(["part1"],0))[:3],(3,0,"w1"))

    def test_preserve_non_padding(self):
        src = tensor("x","F32",(4,1,8,1),(1,8,1,4))
        self.assertEqual(logical_tensor(src).data.shape,(8,1,4))
        src = tensor("x","F32",(1,1,1,1),(1,1,1,1))
        self.assertEqual(logical_tensor(src).data.shape,(1,))
        with self.assertRaises(ValueError):
            logical_tensor(tensor("x","F32",(4,1,1,1),(2,1,1,4)))
