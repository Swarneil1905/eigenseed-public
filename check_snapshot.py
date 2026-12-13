"""Verify a previously authenticated local manifest before importing model code."""

import hashlib
import json
import sys
from pathlib import Path


def check(root, expected):
    manifest = root / "MANIFEST.json"
    if (
        manifest.is_symlink()
        or hashlib.sha256(manifest.read_bytes()).hexdigest() != expected
    ):
        raise ValueError("untrusted manifest")
    files = json.loads(manifest.read_bytes())["files"]
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected snapshot directory")
    observed = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("symlink in snapshot")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("special file")
        if path != manifest:
            observed.add(path.relative_to(root).as_posix())
    if set(files) != observed:
        raise ValueError("snapshot membership differs")
    for name, row in files.items():
        p = root / name
        if p.is_symlink() or not p.is_file() or p.stat().st_size != row["bytes"]:
            raise ValueError(name)
        with p.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(name)
    print("Verified", len(files), "files")


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2])
