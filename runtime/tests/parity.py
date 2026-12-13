"""Local oracle driver. Set PYTHONPATH to the pinned Mac preview/v0_1."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import foundation as f
import torch
from safetensors.torch import save_file

EXPECTED = "d8b5d7bb91ae942051f7db1518a44babe0c1a1fb3dd5466432616d52001689b3"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def synthetic(folder):
    """Separate full-size stress test. Never open an existing destination for writing."""
    folder.mkdir()
    torch.manual_seed(71)
    m = f.Foundation().eval()
    for _, p in sorted(m.named_parameters()):
        p.normal_(1 if p.ndim == 1 else 0, 0.02)
    save_file(
        m.state_dict(),
        folder / "model.safetensors",
        metadata={"format": "pt", "eigenseed": f.FORMAT},
    )
    pairs = [divmod(i, 256) for i in range(7935)]
    (folder / "bpe.json").write_text(
        json.dumps({"format": "eigenseed-bpe-v1", "eot": 8191, "pairs": pairs}),
        encoding="ascii",
    )


class Report:
    def __init__(self, small):
        self.atol, self.rtol = (1e-5, 1e-5) if small else (2e-4, 2e-5)
        self.max_error = self.max_fraction = self.ties = self.total = 0
        self.min_margin = float("inf")

    def logits(self, actual, ref):
        assert len(actual) == len(ref)
        scores = torch.tensor(actual, dtype=torch.float64)
        target = torch.as_tensor(ref, dtype=torch.float64)
        assert torch.isfinite(scores).all() and torch.isfinite(target).all()
        error = (scores - target).abs()
        ratio = float((error / (self.atol + self.rtol * target.abs())).max())
        margin = float(-target.topk(2).values.diff().item())
        self.min_margin = min(self.min_margin, margin)
        self.max_error = max(self.max_error, float(error.max()))
        self.max_fraction = max(self.max_fraction, ratio)
        self.ties += int(margin == 0)
        self.total += len(actual)
        assert ratio <= 1 and scores.argmax() == target.argmax(), (
            self.total,
            ratio,
            float(error.max()),
            margin,
            int(scores.argmax()),
            int(target.argmax()),
        )


def invoke(args, text, *flags):
    proc = subprocess.run(
        [args.exe, "--model", args.folder, *flags],
        input=text.encode(),
        capture_output=True,
        check=True,
    )
    return [json.loads(line) for line in proc.stdout.splitlines()]


def check_ids(args, c, text, known=None):
    (row,) = invoke(args, text, "--tokenize")
    ids = c.encode(text)
    assert row["ids"] == ids and c.decode(ids) == text
    if known:
        assert ids == known["ids"] and list(f.split(text)) == known["parts"]
    parts = list(f.split(text))
    assert row["ends"] == [
        len("".join(parts[: i + 1]).encode()) for i in range(len(parts))
    ]


def check_completion(args, report, m, c, text, cap, mode, known=None):
    expected = f.complete(m, c, text, cap, mode, cached=False)
    assert expected == f.complete(m, c, text, cap, mode, cached=True)
    if known is not None:
        assert list(expected) == known
    history = [c.eot, *c.encode(text)]
    if mode != "raw" and len(history) > 1:
        history.pop()
    ctx = m.shape_spec[-1]
    decisions = expected[1] + ([c.eot] if expected[2] else [])
    runs = []
    for extra in ([], ["--uncached"]):
        rows = invoke(args, text, "--trace", "--cap", str(cap), "--mode", mode, *extra)
        summary = rows.pop()
        assert [r["selected"] for r in rows] == decisions
        assert summary["ids"] == expected[1] and summary["stopped"] == expected[2]
        data = bytes.fromhex(summary["hex"])
        raw = b"".join(c.pieces[i] for i in expected[1])
        if mode == "raw":
            assert data == raw and data.decode(errors="replace") == expected[0]
        else:
            assert data == expected[0].encode()
        runs.append(rows)
    assert runs[0] == runs[1]
    for token, row in zip(decisions, runs[0], strict=True):
        target = m(torch.tensor([history[-ctx:]]))[0][0, -1]
        report.logits(row["logits"], target)
        history.append(token)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("exe")
    p.add_argument("folder", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fixture", type=Path, metavar="EXPECTED_JSON")
    g.add_argument("--make-full", action="store_true")
    g.add_argument("--production", nargs=2, metavar=("MODEL_SHA256", "BPE_SHA256"))
    args = p.parse_args()
    if not __debug__:
        sys.exit("assertions must be enabled")
    torch.set_num_threads(1)
    if args.make_full:
        synthetic(args.folder)
    if args.production:
        if sys.platform != "darwin":
            sys.exit("real checkpoint validation reserved for Mac")
        for name, sha in zip(
            ["model.safetensors", "bpe.json"], args.production, strict=True
        ):
            assert digest(args.folder / name) == sha
    small = bool(args.fixture)
    report = Report(small)
    m, c = f.load(args.folder, f.SMALL if small else f.PROD)
    if small:
        data = args.fixture.read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == EXPECTED
        expected = json.loads(data)
        for row, h in zip(expected["texts"], expected["healed"], strict=True):
            check_ids(args, c, row["text"], row)
            check_completion(args, report, m, c, row["text"], 8, "continue", h)
        text = expected["texts"][0]["text"]
        assert f.complete(m, c, text, 8, "raw")[1] == expected["raw_greedy"]
        assert [c.eot, *c.encode(text)] == expected["input"]
        frozen = expected["logits"]
        check_completion(args, report, m, c, "a" * 95, 6, "continue")
        check_completion(args, report, m, c, "x" * 30, 6, "raw")
    else:
        text = "A cat!"
        frozen = None
        for prompt in ("", text, "  red. blue ", "a\u0301 １２ \u2003猫🪁", "I\nx\t"):
            check_ids(args, c, prompt)
        check_completion(args, report, m, c, text, 4, "continue")
        if args.make_full:
            check_completion(args, report, m, c, "X" * 511, 2, "raw")
    check_completion(args, report, m, c, text, 8, "raw")
    check_completion(args, report, m, c, "ab", 4, "partial")
    check_completion(args, report, m, c, "ab ", 4, "continue")
    full = m(torch.tensor([[c.eot, *c.encode(text)]]))[0][0]
    cached = invoke(args, text, "--probe")
    assert cached == invoke(args, text, "--probe", "--uncached")
    for row, ref in zip(cached, frozen if frozen is not None else full, strict=True):
        report.logits(row, ref)
    print("PASS", tuple(m.shape_spec), vars(report))


if __name__ == "__main__":
    main()
