import unittest
import numpy as np
from kaillm_nano.teacher import compare,replay


class Teacher(unittest.TestCase):
    def test_forces_reference_even_after_change(self):
        calls = []
        def forward(slot,start,ids,prefill):
            calls.append((slot,start,ids,prefill))
            return np.array([0.,1.,2.-slot,1.9])
        r = replay([1,3],3,None,0,(),forward)
        self.assertEqual(r["first_change"]["position"],2)
        self.assertEqual(r["changed"],3)
        self.assertEqual(calls,[(s,p,t,b) for p,t,b in
                                [(0,[1,3],True),(2,[2],False),(3,[2],False)] for s in (0,1)])
        self.assertAlmostEqual(r["first_change"]["reference"]["margin"],.1)

    def test_provided_eos_and_mask(self):
        calls = []
        def forward(slot,start,ids,prefill):
            calls.append(ids)
            return np.array([0.,1.,3.,1.])
        r = replay([2],3,[3,0,1],0,(2,),forward)
        self.assertEqual(r["steps"],2)
        self.assertEqual(r["rows"][0]["reference"]["token"],1)
        self.assertEqual(calls,[[2],[2],[3],[3]])
        self.assertIsNone(r["first_change"])

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            compare(np.array([1.,0.]),np.array([np.nan,0.]))
