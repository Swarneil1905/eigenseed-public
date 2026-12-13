"""Generate synthetic interoperability fixtures. Requires only Python and CPU wheels."""

import json
import sys
from itertools import groupby
from pathlib import Path

import foundation as f
import torch
from safetensors.torch import save_file

BPE = {
    "format": "eigenseed-bpe-v1",
    "eot": 263,
    "pairs": [[97, 98], [32, 256], [256, 97], [195, 169], [49, 50], [46, 46], [97, 97]],
}
TEXT = [
    "ab ababa..12é",
    "  ab\t aba",
    "ab12...",
    "a\u0301 aaaa",
    "é\u00a0🪁",
    "猫１２\u2003a",
    "x\r\n¿ab?",
    "",
    "a ab",
]


@torch.inference_mode()
def reference():
    torch.set_num_threads(1)
    m = f.Foundation(f.SMALL).eval()
    for j, (key, t) in enumerate(sorted(m.state_dict().items())):
        i = torch.arange(t.numel())
        t.copy_(
            (
                ((i * i * 13 + i * (17 + j) + 31 * j) % 257 - 128) / 1024
                + (1 if t.ndim == 1 else 0)
            ).view_as(t)
        )
    c = f.Codec(BPE, f.SMALL)
    ids = [263] + c.encode(TEXT[0])
    z = m(torch.tensor([ids]))[0][0]
    g = []
    for _ in range(8):
        i = int(m(torch.tensor([ids + g]))[0][0, -1].argmax())
        g.append(i)
        if i == 263:
            break
    return m, {
        "shape": f.SMALL,
        "texts": [
            {"text": s, "parts": list(f.split(s)), "ids": c.encode(s)} for s in TEXT
        ],
        "input": ids,
        "logits": z.tolist(),
        "raw_greedy": g,
        "healed": [f.complete(m, c, s, 8) for s in TEXT],
    }


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir()
    model, vectors = reference()
    save_file(
        model.state_dict(),
        dest / "model.safetensors",
        metadata={"format": "pt", "eigenseed": f.FORMAT},
    )
    for name, obj in [("bpe", BPE), ("expected", vectors)]:
        (dest / (name + ".json")).write_text(json.dumps(obj) + "\n", encoding="utf8")
    with (dest / "unicode.txt").open("w", encoding="ascii") as out:
        for kind, run in groupby(range(0x110000), key=lambda i: f.kind(chr(i))):
            values = list(run)
            start, end = values[0], values[-1]
            print(start, end, kind, file=out)
