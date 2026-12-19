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
