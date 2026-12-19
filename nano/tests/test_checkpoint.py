import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from kaillm_nano.checkpoint import inspect, read_tensor


class Checkpoint(unittest.TestCase):
    def test_read(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            idx = root / "index.json"
            idx.write_text(json.dumps({"weight_map":{"x":"part.safetensors"}}))
            header = json.dumps({"x":{"dtype":"U8","shape":[2,2],"data_offsets":[1,5]}}).encode()
            (root/"part.safetensors").write_bytes(len(header).to_bytes(8,"little")+header+b"\xff\x01\x02\x03\x04")
            np.testing.assert_array_equal(read_tensor(idx,"x",(2,2)),[[1,2],[3,4]])
            with self.assertRaises(ValueError):
                read_tensor(idx,"x",(4,))

    def test_two_files(self):
        def reader(path,mode):
            self.assertEqual(mode,"r")
            up = path=="up"
            cols,rows = (768,4096) if up else (4096,768)
            data = np.broadcast_to(np.uint8(0),(512,rows,cols//32*17))
            return SimpleNamespace(tensors=[SimpleNamespace(
                name=f"blk.{i}.ffn_{path}_exps.weight",tensor_type=SimpleNamespace(name="MXFP4"),
                data=data,shape=(cols,rows,512)) for i in range(3,31)])
        with patch.dict("sys.modules",gguf=SimpleNamespace(GGUFReader=reader)):
            result = inspect(["up","down"])
            self.assertEqual(len(result["sha256"]),4)
            self.assertEqual(result["expert_bytes"],int(44.625*2**30))
            with self.assertRaises(ValueError):
                inspect(["up"])
            with self.assertRaises(ValueError):
                inspect(["down","down"])
