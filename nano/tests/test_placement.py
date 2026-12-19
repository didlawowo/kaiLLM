import io
import json
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kaillm_nano.cli import parse
from kaillm_nano.placement import main, orders, read_snapshot, score
from kaillm_nano.profile import save


def snapshot(run,hits):
    return dict(run_id=run,requests=sum(hits),hot={str(i):[0] for i in range(28)},
                counts={str(i):dict(prefill=[sum(hits)]*10+[0]*502,
                                    decode=hits+[sum(hits)]*9+[0]*501) for i in range(28)})


class PlacementTests(unittest.TestCase):
    def test_intervals_and_saving(self):
        with TemporaryDirectory() as d:
            before,train,test,out = [Path(d)/x for x in ("before","train","test","out")]
            save(before,snapshot("a",[80,0]))
            save(train,snapshot("a",[80,10]))
            save(test,snapshot("a",[82,18]))
            with redirect_stdout(io.StringIO()) as buffer:
                main(list(map(str,[train,test,"--before",before,"--save-train",out])))
            r = json.loads(buffer.getvalue())
            self.assertTrue(r["cumulative"])
            self.assertEqual(r["test_requests"],10)
            self.assertEqual(r["baseline_cold_fraction"],.98)
            self.assertEqual(r["cold_fraction"],.92)
            self.assertEqual(orders(out,range(28),"decode")["1"][:3],[1,2,3])
            self.assertEqual(orders(out,range(28),"prefill")["1"][:3],[0,1,2])
            with self.assertRaises(ValueError):
                orders(out,range(1,29),"decode")
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                main([str(train),str(train)])

    def test_independent_test_budget_and_shift(self):
        train,test = snapshot("a",[0,10]),snapshot("b",[10,0])
        test["hot"]["0"] = list(range(10))
        r = score(train,test,"decode")
        self.assertEqual(r["layers"]["0"]["hot_experts"],10)
        self.assertEqual(r["layers"]["0"]["cold_fraction"],.1)
        self.assertEqual(r["layers"]["1"]["cold_fraction"],1.)
        self.assertGreater(r["cold_fraction"],r["baseline_cold_fraction"])
        with self.assertRaises(ValueError):
            score(train,snapshot("b",[0,0]),"decode")

    def test_validation(self):
        with TemporaryDirectory() as d:
            path = Path(d)/"in"
            for bad in (-1,True,0.5):
                s = snapshot("a",[0,1])
                s["counts"]["2"]["decode"][0] = bad
                save(path,s)
                with self.assertRaises(ValueError):
                    read_snapshot(path)
            s = snapshot("a",[0,1])
            s["hot"]["0"] = [5,5]
            save(path,s)
            with self.assertRaises(ValueError):
                read_snapshot(path)

    def test_cli(self):
        args = ["serve","--gguf","w","--tokenizer","t","--placement","s"]
        self.assertEqual(parse(args).placement_phase,"decode")
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            parse(args+["--profile","p"])

    def test_mix_at_asymmetric_budget(self):
        train,test = snapshot("a",[0,10]),snapshot("b",[0,10])
        mixed = score(train,test,"all",[1,2])
        self.assertEqual(mixed["layers"]["13"]["hot_experts"],1)
        self.assertEqual(mixed["layers"]["14"]["hot_experts"],2)
        self.assertEqual(mixed["by_phase"],dict(prefill=.85,decode=.85))
        self.assertEqual(mixed["baseline_by_phase"],dict(prefill=.9,decode=1.))
        with self.assertRaises(ValueError):
            score(train,test,"all",[513,1])
