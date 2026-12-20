from types import SimpleNamespace
import unittest
from kaillm_nano.scheduling import prefill_groups
from kaillm_nano.cli import parse


def job(n,pos=0):
    return SimpleNamespace(prompt=range(n),pos=pos,output=[],done=False)


class Mixed(unittest.TestCase):
    def test_limit_total_and_resume(self):
        decoder = job(12,12)
        decoder.output = [3]
        a,b,c = job(2048),job(900,400),job(81)
        active = [decoder,a,b,c]
        self.assertEqual(prefill_groups(active,512,256),[(81,[a,b,c])])
        for j in [a,b,c]:
            j.pos += 81
        c.output = [5]
        self.assertEqual(prefill_groups(active,512,256),[(128,[a,b])])
        decoder.done = c.done = True
        self.assertEqual(prefill_groups(active,512,256),[(512,[a]),(419,[b])])

    def test_default_and_no_decoder(self):
        active = [job(2048),job(128)]
        self.assertEqual(prefill_groups(active,1024,256),prefill_groups(active,1024))
        active[1].pos = 128
        active[1].output = [8]
        self.assertEqual(prefill_groups(active,1024),[(1024,[active[0]])])
        self.assertEqual(prefill_groups(active,1024,256),[(256,[active[0]])])
        a = parse(["serve","--gguf","m","--tokenizer","t"])
        self.assertEqual(a.mixed_prefill_tokens,0)
        self.assertFalse(a.tiled_indexer)
