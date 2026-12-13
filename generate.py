"""Load a verified local model directory. Print prompt and continuation."""

import argparse

import torch
from foundation import complete, load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("prompt")
    p.add_argument("--mode", choices=["continue", "partial", "raw"], default="continue")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cap", type=int, default=96)
    p.add_argument("--uncached", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    m, c = load(a.folder)
    text, _, _ = complete(
        m, c, a.prompt, a.cap, a.mode, a.temperature, a.top_p, a.seed, not a.uncached
    )
    print(a.prompt + text)


if __name__ == "__main__":
    main()
