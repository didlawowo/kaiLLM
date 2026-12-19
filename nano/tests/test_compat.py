import unittest
from unittest.mock import patch, call
from types import SimpleNamespace
from kaillm_nano.compat import sparse_metadata
from kaillm_nano.cli import parse

ROOT = "vllm.models.mistral."
NEW = ROOT+"mistral5.nvidia.sparse_mqa"
OLD = ROOT+"mistral_large5.nvidia.sparse_mqa"


class Compatibility(unittest.TestCase):
    @patch("kaillm_nano.compat.import_module")
    def test_nightly(self,load):
        load.return_value = SimpleNamespace(SparseMQAMetadata=int)
        self.assertIs(sparse_metadata(),int)
        load.assert_called_once_with(NEW)

    @patch("kaillm_nano.compat.import_module")
    def test_legacy(self,load):
        load.side_effect = [ModuleNotFoundError(name=ROOT+"mistral5"),
                            SimpleNamespace(SparseMQAMetadata=str)]
        self.assertIs(sparse_metadata(),str)
        self.assertEqual(load.call_args_list,[call(NEW),call(OLD)])

    @patch("kaillm_nano.compat.import_module")
    def test_dependency_error_surfaces(self,load):
        load.side_effect = ModuleNotFoundError(name="triton")
        with self.assertRaises(ModuleNotFoundError) as ctx:
            sparse_metadata()
        self.assertEqual(ctx.exception.name,"triton")
        load.assert_called_once_with(NEW)

    def test_linears(self):
        argv = ["serve","--gguf","weights","--tokenizer","tekken.json"]
        self.assertEqual(parse(argv).linears,"bf16")
        self.assertEqual(parse(argv+["--linears","q8_0"]).linears,"q8_0")
