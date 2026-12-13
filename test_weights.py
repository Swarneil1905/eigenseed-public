"""Optional production parity. Supply a verified local model directory."""

import sys

import foundation as f
import torch
from test_reference import parity


@torch.inference_mode()
def run(path):
    torch.set_num_threads(1)
    m, c = f.load(path)
    assert (
        len(m.state_dict()) == 50 and sum(t.numel() for t in m.parameters()) == 29499904
    )
    for n in (7, 127, 512):
        ids = torch.randint(8191, (n,), generator=torch.Generator().manual_seed(n))
        print(n, parity(m, ids.tolist()))
    for prompt in [
        "She waved so",
        "A shining pebble.",
        " “Café”\n",
        "e\u0301 🪁猫",
        "A tiny bu",
    ]:
        mode = "partial" if prompt.endswith(" bu") else "continue"
        assert c.decode(c.encode(prompt)) == prompt
        a = f.complete(m, c, prompt, 18, mode)
        assert a == f.complete(m, c, prompt, 18, mode, cached=False)
    print("weight-bearing parity passed")


if __name__ == "__main__":
    run(sys.argv[1])
