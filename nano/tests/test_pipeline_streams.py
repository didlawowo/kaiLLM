import unittest
from contextlib import nullcontext
from unittest.mock import Mock,call
from kaillm_nano.pipeline_streams import PipelineStreams
from kaillm_nano.cli import parse


class Pipeline(unittest.TestCase):
    def test_stream_dependencies_and_lifetimes(self):
        cuda = Mock()
        a,b,src,dst,old0,old1 = [Mock() for _ in range(6)]
        cuda.Stream.side_effect = [a,b,src,dst]
        cuda.current_stream.side_effect = [old0,old1]
        cuda.stream.side_effect = lambda _:nullcontext()
        streams = PipelineStreams([0,1],cuda)
        x = Mock()
        with streams.window() as transfer:
            a.wait_stream.assert_called_once_with(old0)
            b.wait_stream.assert_called_once_with(old1)
            y = transfer(x)
            x.to.assert_called_once_with(1,non_blocking=True)
            x.record_stream.assert_called_once_with(src)
            y.record_stream.assert_called_once_with(b)
            src.wait_event.assert_called_once_with(a.record_event.return_value)
            b.wait_event.assert_called_once_with(dst.record_event.return_value)
            old0.wait_stream.assert_not_called()
        old0.wait_stream.assert_called_once_with(a)
        old1.wait_stream.assert_called_once_with(b)
        self.assertEqual(cuda.stream.call_args_list,[call(a),call(b),call(src),call(dst)])
        cuda.synchronize.assert_not_called()

    def test_flags(self):
        base = ["serve","--gguf","m","--tokenizer","t"]
        self.assertEqual(parse(base).prefill_join_ms,0)
        self.assertFalse(parse(base).pipeline_streams)
        args = parse(base+["--pipeline-prefill","--pipeline-streams","--prefill-join-ms","25"])
        self.assertTrue(args.pipeline_streams)
        self.assertEqual(args.prefill_join_ms,25)
