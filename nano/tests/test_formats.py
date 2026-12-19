import unittest
import numpy as np
from kaillm_nano.formats import pack, unpack, ggml_mxfp4_to_ocp, expert_shard, q8_0


class Formats(unittest.TestCase):
    def test_exact_row(self):
        pattern = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
        row = np.tile(np.r_[pattern, -pattern], 32)
        x = np.stack([row, row * 4, row / 2, row * 0])
        b = pack(x)
        self.assertEqual(b.shape, (4, 272))
        np.testing.assert_array_equal(b[0, :8], [16, 50, 84, 118, 144, 186, 220, 254])
        np.testing.assert_array_equal(b[:, 256], [127, 129, 126, 127])
        np.testing.assert_array_equal(unpack(b), x)

    def test_ties_and_saturation(self):
        x = np.zeros(32)
        x[:8] = [.25, .75, 1.25, 1.75, 2.5, 3.5, 5., 7.]
        np.testing.assert_array_equal(unpack(pack(x))[:8], [0, 1, 1, 2, 2, 4, 4, 6])

    def test_ggml_permutation(self):
        b = np.array([[131] + [i | ((15-i) << 4) for i in range(16)]], np.uint8)
        q, s = ggml_mxfp4_to_ocp(b)
        np.testing.assert_array_equal(q[0], [16,50,84,118,152,186,220,254,
                                             239,205,171,137,103,69,35,1])
        self.assertEqual(s.item(), 131)

    def test_tensor_parallel(self):
        for name, rows, cols, axis in [('w1',4096,768,0), ('w2',768,4096,1)]:
            x = np.random.default_rng(42).integers(256, size=(rows, cols//32*17), dtype=np.uint8)
            shards = [expert_shard(x, name, r) for r in range(2)]
            for i, full in enumerate(ggml_mxfp4_to_ocp(x)):
                np.testing.assert_array_equal(np.concatenate([s[i] for s in shards], axis), full)

    def test_q8(self):
        x = np.array([[0,56] + [128,127,255,1]*8], np.uint8)
        np.testing.assert_array_equal(q8_0(x)[0], [-64,63.5,-.5,.5]*8)

    def test_invalid(self):
        for f, x in [(pack, np.ones(31)), (pack, np.full(32,np.nan)),
                     (unpack, np.full(17,255,np.uint8)), (ggml_mxfp4_to_ocp, np.zeros(16,np.uint8))]:
            with self.assertRaises(ValueError):
                f(x)
