"""Negative and sampler checks. Only mutates new temporary synthetic files."""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

if not __debug__:
    sys.exit("enable assertions")
exe, prod, source = sys.argv[1:]
base = Path(source)
weights = (base / "model.safetensors").read_bytes()
assert len(weights) < 100000
(n,) = struct.unpack("<Q", weights[:8])
header = json.loads(weights[8 : 8 + n])
payload = weights[8 + n :]
bpe = (base / "bpe.json").read_bytes()
assert len(bpe) < 1024


def make(h, data=payload):
    raw = h if isinstance(h, bytes) else json.dumps(h).encode()
    return struct.pack("<Q", len(raw)) + raw + data


with tempfile.TemporaryDirectory() as temp:
    folder = Path(temp)
    total = 0

    def run(*flags, w=weights, b=bpe, text=b"ab", binary=exe, fail=True):
        global total
        (folder / "model.safetensors").write_bytes(w)
        (folder / "bpe.json").write_bytes(b)
        r = subprocess.run(
            [binary, "--model", temp, *flags],
            check=False,
            input=text,
            capture_output=True,
            timeout=10,
        )
        assert r.returncode == int(fail), (flags, r.returncode, r.stderr)
        if fail:
            assert b"error:" in r.stderr and not r.stdout
            total += 1
        return r

    run(binary=prod)
    for data in (
        b"",
        b"\xff" * 8,
        weights[:-1],
        weights + b"x",
        weights[:8][::-1] + weights[8:],
        make(b'{"bad":\xff}'),
        make(b'{"x":1} garbage'),
        make(b'{"__metadata__":{},' + json.dumps(header).encode()[1:]),
        make(
            json.dumps(header).replace('"dtype":', '"dtype":"F32","dtype":', 1).encode()
        ),
        make(
            json.dumps(header)
            .replace('"shape": [16]', '"shape": [9999999999999999]', 1)
            .encode()
        ),
    ):
        run(w=data)
    for bad in (float("inf"), float("-inf"), float("nan")):
        run(w=weights[:-4] + struct.pack("<f", bad))
    for field, value in (
        ("shape", [264, 17]),
        ("shape", [16, 264]),
        ("dtype", "F16"),
        ("data_offsets", [0, 264 * 16 * 4]),
        ("data_offsets", [-1, 0]),
        ("data_offsets", [4, 264 * 16 * 4 + 4]),
    ):
        mutated = json.loads(json.dumps(header))
        mutated["token.weight"][field] = value
        run(w=make(mutated))
    for key in ("token.weight", "__metadata__", "blocks.0.mid.weight"):
        run(w=make({k: v for k, v in header.items() if k != key}))
    run(w=make({**header, "__metadata__": {"format": "pt", "eigenseed": "other"}}))
    run(w=make({**header, "extra": header["token.weight"]}))
    for data in (
        bpe + b"x",
        bpe[:-5],
        b" " * 1000001,
        bpe.replace(b"263", b"264"),
        bpe.replace(b"97, 98", b"256, 98"),
        bpe.replace(b"97, 98", b"true, 98"),
        bpe.replace(b"97, 97", b"97, 98"),
        bpe.replace(b"v1", b"v2"),
    ):
        run(b=data)
    for text in (
        b"\xff",
        b"\x80",
        b"\xc0\x80",
        b"\xed\xa0\x80",
        b"\xf4\x90\x80\x80",
        b"\xe0",
        b"x" * 65537,
    ):
        run("--tokenize", text=text)
    for args in (
        ["--cap", "0"],
        ["--seed", "-1"],
        ["--top-p", "nan"],
        ["--top-p", "0"],
        ["--temperature", "inf"],
        ["--mode", "unknown"],
        ["--cap", "3x"],
        ["--mode", "partial"],
        ["--seed", "1", "--seed", "2"],
        ["--cap"],
    ):
        run(*args, text=b" ")
    run("--probe", text=b"x" * 32)

    # With an empty prompt, the tied EOT embedding dominates when only it is nonzero.
    raw = bytearray(len(payload))
    for key, desc in header.items():
        if key == "__metadata__":
            continue
        start, end = desc["data_offsets"]
        if key == "token.weight":
            start = end - 64
        elif len(desc["shape"]) != 1:
            continue
        raw[start:end] = struct.pack("<f", 1.0) * ((end - start) // 4)
    stopped = run("--trace", w=make(header, raw), text=b"", fail=False)
    assert json.loads(stopped.stdout.splitlines()[-1]) == {
        "ids": [],
        "hex": "",
        "stopped": True,
    }

    def sample(seed):
        return run(
            "--temperature",
            "0.8",
            "--seed",
            str(seed),
            "--top-p",
            "0.9",
            "--cap",
            "16",
            fail=False,
        ).stdout.decode()

    assert sample(7) == sample(7) != sample(8)
    print(total, "expected rejections, EOT and seeded UTF-8 sampling passed")
