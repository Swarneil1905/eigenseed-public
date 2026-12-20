"""Build an entirely local Studio page from the two v0.2.0 release files."""
import argparse
import base64
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {
    "weights": ("model.safetensors", "b9017019917b60ab7d1e2c3040a640929759f52b865553aad9dea34e0ee93e09"),
    "bpe": ("bpe.json", "f90cae1053074e6e9cbffff4a289191c4f6e1dfe73518cc8afd13cd3d275c4a2"),
}


def source(name):
    return (HERE / name).read_text(encoding="utf-8")


def build(folder, output):
    for name, expected in FILES.values():
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Wrong SHA-256 for {name}")
    table = source("../runtime/categories.inc").split("\n", 1)[1]
    html = (source("index.html").replace("__CSS__", source("studio.css"))
            .replace("__ENGINE__", source("engine.js"))
            .replace("__UI__", source("ui.js").replace("/*UNICODE_TABLE*/", table)))
    for name in ["seed.svg", "hills.svg"]:
        image = base64.b64encode((HERE / name).read_bytes()).decode("ascii")
        html = html.replace("/" + name, "data:image/svg+xml;base64," + image)
    start, end = html.split("__DATA__")
    with output.open("xb") as page:
        page.write(start.encode())
        for key, (name, _) in FILES.items():
            with (folder / name).open("rb") as f:
                while chunk := f.read(3 * 1024 * 1024):
                    page.write(f'<script type="application/octet-stream" name="{key}">'.encode())
                    page.write(base64.b64encode(chunk))
                    page.write(b"</script>\n")
        page.write(end.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.folder, args.output)
