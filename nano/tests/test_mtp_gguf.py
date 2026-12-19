"""CPU-only GGUF v3 integration tests, with sparse expert payloads."""
import math
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from kaillm_nano.mtp import load, validate
from kaillm_nano.weights import array, placement


def write_fixture(path,expert_type=39):
    # GGML dimensions, padded as in the Unsloth shards. Real expert sizes,
    # small ordinary projections. No full-size allocation or checkpoint.
    shapes = {
        "ffn_up_exps":(expert_type,(768,4096,512,1)),
        "ffn_down_exps":(expert_type,(4096,768,512,1)),
    }
    for key in ("attn_q","attn_k","attn_v","attn_output","indexer.attn_q_b",
                "indexer.attn_k","indexer.proj","nextn.eh_proj","ffn_gate_inp",
                "ffn_latent_down","ffn_latent_up","ffn_up_shexp","ffn_down_shexp"):
        shapes[key] = (8,(32,4,1,1))
    for key in ("attn_norm","ffn_norm","ffn_routed_norm","exp_probs_b.bias",
                "nextn.enorm","nextn.hnorm","nextn.shared_head_norm",
                "indexer.q_norm","indexer.q_norm.bias","indexer.k_norm","indexer.k_norm.bias"):
        shapes[key] = (0,(32,1,1,1))
    shapes["ffn_pre_exp_norm"] = (1,(32,1,1,1))
    header = bytearray(struct.pack("<4sIQQ",b"GGUF",3,len(shapes),0))
    offset = 0
    for key,(kind,dims) in shapes.items():
        name = ("blk.40."+key+("" if key.endswith(".bias") else ".weight")).encode()
        header.extend(struct.pack("<Q",len(name))+name)
        header.extend(struct.pack("<I4QIQ",4,*dims,kind,offset))
        size = math.prod(dims)//32 * {39:17,8:34,0:128,1:64}[kind]
        offset += (size+31)//32*32
    with path.open("wb") as out:
        out.write(header)
        out.truncate((len(header)+31)//32*32+offset)


class DraftGGUF(unittest.TestCase):
    def fixture(self,kind=39):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name)/"draft-Q8_0.gguf"
        write_fixture(path,kind)
        return load(path)

    def test_real_reader_mixed_types(self):
        tensors,info = self.fixture()
        self.assertEqual(info["block"],40)
        self.assertEqual(info["backend"],"marlin_mxfp4")
        self.assertEqual(info["expert_file_bytes"],1632*1024**2)
        self.assertEqual(info["tensors"]["blk.40.ffn_up_exps.weight"]["ggml_type"],39)
        self.assertEqual(tensors["ffn_down_exps"].data.shape,(512,768,2176))
        self.assertEqual(array(tensors["ffn_gate_inp"]).shape,(4,32))
        self.assertEqual(array(tensors["ffn_pre_exp_norm"]).dtype,np.float16)
        self.assertEqual(array(tensors["attn_norm"]).dtype,np.float32)
        del tensors["ffn_pre_exp_norm"]
        self.assertEqual(validate(tensors),"MXFP4")

    def test_q8_compatibility_and_hot_budget(self):
        _,info = self.fixture(8)
        self.assertEqual(info["backend"],"q8_0")
        self.assertEqual(info["expert_file_bytes"],3264*1024**2)
        free = 20*1024**3
        q8 = placement(free-info["expert_file_bytes"],0,14,512)[0]
        mx = placement(free-info["expert_file_bytes"]//2,0,14,512)[0]
        self.assertIn(mx-q8,(36,37))

    def test_error_includes_received_types(self):
        tensors,_ = self.fixture()
        del tensors["ffn_down_exps"]
        with self.assertRaises(ValueError) as err:
            validate(tensors)
        for word in ("ffn_down_exps","blk.40.ffn_up_exps.weight","MXFP4","Q8_0","F32","F16"):
            self.assertIn(word,str(err.exception))
