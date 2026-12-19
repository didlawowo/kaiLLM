import unittest
import numpy as np
from kaillm_nano.cli import parse
from kaillm_nano.tiles import splits
from kaillm_nano.probe import parse as probe


class Tiles(unittest.TestCase):
    def test_bounds_and_coverage(self):
        for rows in (1,2,4,6,12,64,255,512,8192):
            for top in (1,64,128,1000,2048):
                count = splits(rows,top)
                self.assertEqual(count & (count-1),0)
                self.assertLessEqual(count,64)
                if count>1:
                    self.assertLess(rows*count,512)
                size = 16*((top+16*count-1)//(16*count))
                indices = [p for i in range(count) for p in range(i*size,(i+1)*size) if p<top]
                self.assertEqual(indices,list(range(top)))
        self.assertEqual(splits(512,2048),1)
        self.assertEqual(splits(1,2048),64)

    def test_merge_empty_and_mixed_partitions(self):
        rng = np.random.default_rng(42)
        for count in (1,4,64):
            for length in (0,1,63,511,2048):
                scores = rng.normal(size=2048)*20
                scores[length:] = -np.inf
                v = rng.normal(size=(2048,8))
                tiles = scores.reshape(count,-1)
                m = tiles.max(axis=1)
                p = np.exp(tiles-np.where(np.isfinite(m),m,0)[:,None])
                part = (p[:,:,None]*v.reshape(count,-1,8)).sum(axis=1)
                weights = np.exp(m-(m.max() if length else 0))
                merged = weights@part/max(weights@p.sum(axis=1),1)
                ref = np.exp(scores-(scores.max() if length else 0))
                np.testing.assert_allclose(merged,ref@v/max(ref.sum(),1),atol=1e-10)

    def test_switch_and_probe(self):
        args = ["serve","--gguf","m","--tokenizer","t"]
        self.assertFalse(parse(args).tiled_attention)
        self.assertTrue(parse(args+["--tiled-attention"]).tiled_attention)
        self.assertEqual(probe(["attention","--width","512","--context","16384"]).width,512)
