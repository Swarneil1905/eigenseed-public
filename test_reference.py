import json
import unittest
from pathlib import Path

import foundation as f
import torch


def parity(m, ids):
    x = torch.tensor([ids])
    z = m(x)[0]
    cache = None
    errors = []
    for i in range(x.size(1)):
        step, cache = m(x[:, i : i + 1], cache)
        ref = z[:, i : i + 1]
        torch.testing.assert_close(step, ref, atol=2e-4, rtol=2e-5)
        torch.testing.assert_close(step.argmax(-1), ref.argmax(-1))
        errors.append(float((step - ref).abs().max()))
    part = m(x[:, 2:], m(x[:, :2])[1])[0]
    torch.testing.assert_close(part, z[:, 2:], atol=2e-4, rtol=2e-5)
    return max(errors)


class Synthetic(unittest.TestCase):
    @torch.inference_mode()
    def test_vectors(self):
        m, c = f.load("synthetic", f.SMALL)
        v = json.loads(Path(__file__).with_name("expected.json").read_bytes())
        ids = v["input"]
        self.assertEqual(ids, [263, 256, 257, 258, 261, 260, 259])
        torch.testing.assert_close(
            m(torch.tensor([ids]))[0][0],
            torch.tensor(v["logits"]),
            atol=1e-5,
            rtol=1e-5,
        )
        parity(m, ids)
        for row, result in zip(v["texts"], v["healed"], strict=True):
            s = row["text"]
            self.assertEqual(c.encode(s), row["ids"])
            self.assertEqual(c.decode(c.encode(s)), s)
            self.assertEqual(list(f.split(s)), row["parts"])
            for cache in (True, False):
                self.assertEqual(list(f.complete(m, c, s, 8, cached=cache)), result)
        self.assertEqual(
            f.complete(m, c, v["texts"][0]["text"], 8, "raw")[1], v["raw_greedy"]
        )
        self.assertRaises(ValueError, m, torch.zeros(1, 33, dtype=torch.long))
        self.assertRaises(
            ValueError,
            f.Codec,
            {"format": "eigenseed-bpe-v1", "eot": 263, "pairs": [[256, 1]] * 7},
            f.SMALL,
        )
        self.assertFalse(f._allowed(b"ak", "word", 5))
        self.assertTrue(f._allowed(b"ak", "partial", 5))
        self.assertFalse(f._allowed(b"\xf0", "free", 2))
        self.assertTrue(c.mask(b"", b"", "word", 1)[-1])
        self.assertFalse(c.mask(b"a", b"", "word", 1)[-1])
        self.assertEqual(
            f.complete(m, c, "a" * 95, 6), f.complete(m, c, "a" * 95, 6, cached=False)
        )


if __name__ == "__main__":
    unittest.main()
