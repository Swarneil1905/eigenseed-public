"""Eigenseed Foundation 30M CPU reference. Single stream, FP32."""

import codecs
import itertools
import json
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Literal

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

FORMAT = "eigenseed-f32-v1"
PROD = (8192, 512, 8, 8, 1376, 512)
SMALL = (264, 16, 2, 2, 32, 32)
Mode = Literal["continue", "partial", "raw"]
_CLOSE = "\"'”’»›)]}」』】"
_END = ".?!…。！？"
_SPACE = " \t\n\r\v\f\x85\xa0\u1680\u2028\u2029\u202f\u205f\u3000" + "".join(
    chr(i) for i in range(0x2000, 0x200B)
)
_SEPARATORS = {
    "word": _SPACE + _END + ",:;，：；、—–" + _CLOSE.replace("'", "").replace("’", ""),
    "stop": _SPACE + _CLOSE,
}


def _letter(c: str) -> bool:
    return unicodedata.category(c)[0] in "LMN" or c == "_"


def _intent(prompt: str, mode: Mode) -> str:
    if mode == "partial":
        if not prompt or not _letter(prompt[-1]):
            raise ValueError("partial requires a word fragment")
        return "partial"
    if not prompt or prompt[-1].isspace():
        return "free"
    return "word" if _letter(prompt[-1]) else "stop"


@lru_cache(maxsize=128)
def _can_finish_word_prefix(raw: bytes) -> bool:
    # For a split UTF-8 character, require at least one valid lexical completion.
    for byte in range(128, 192):
        part = raw + bytes([byte])
        try:
            text, _ = codecs.utf_8_decode(part, "strict", False)
        except UnicodeDecodeError:
            continue
        if (text and _letter(text)) or (not text and _can_finish_word_prefix(part)):
            return True
    return False


def _allowed(raw: bytes, intent: str, remaining: int) -> bool:
    try:
        text, used = codecs.utf_8_decode(raw, "strict", False)
    except UnicodeDecodeError:
        return False
    if used < len(raw):
        lead = raw[used]
        width = 2 if lead < 224 else 3 if lead < 240 else 4
        if width - (len(raw) - used) > remaining:
            return False
    if intent == "free" or not raw:
        return True
    if intent == "partial":
        return _letter(text[0]) if text else _can_finish_word_prefix(raw)
    separators = _SEPARATORS[intent]
    if text:
        return text[0] in separators
    return any(c.encode().startswith(raw) for c in separators)


@lru_cache(maxsize=4096)
def kind(char):
    if char.isspace():
        return 0
    cat = unicodedata.category(char)[0]
    return 1 if cat in "LM" else 2 if cat == "N" else 3


def split(text):
    """Greedy homogeneous runs. A leading space is observed, never synthesized."""
    n = len(text)
    i = 0
    while i < n:
        start = i
        if text[i] == " " and i + 1 < n and not text[i + 1].isspace():
            i += 1
        group = kind(text[i])
        i += 1
        while i < n and kind(text[i]) == group:
            i += 1
        yield text[start:i]


class Codec:
    def __init__(self, data, shape=PROD):
        if unicodedata.unidata_version != "15.0.0":
            raise RuntimeError("use CPython 3.12 with Unicode 15.0.0")
        self.eot = shape[0] - 1
        pairs = data["pairs"]
        if (data.get("format"), data.get("eot"), len(pairs)) != (
            "eigenseed-bpe-v1",
            self.eot,
            self.eot - 256,
        ):
            raise ValueError("unexpected BPE header")
        self.pieces = [bytes([i]) for i in range(256)]
        self.rank = {}
        self.mask = lru_cache(maxsize=128)(self.mask)
        for a, b in pairs:
            n = len(self.pieces)
            if (
                any(type(i) is not int or not 0 <= i < n for i in [a, b])
                or (a, b) in self.rank
            ):
                raise ValueError("invalid rank")
            piece = self.pieces[a] + self.pieces[b]
            if len(piece) > 256:
                raise ValueError("oversized piece")
            self.pieces.append(piece)
            self.rank[a, b] = n

    @classmethod
    def read(cls, path, shape=PROD):
        path = Path(path)
        if path.stat().st_size > 1000000:
            raise ValueError("oversized tokenizer")
        return cls(json.loads(path.read_bytes()), shape)

    def run(self, text):
        ids = list(text.encode())
        while len(ids) > 1:
            best = min(
                (self.rank.get(p, self.eot) for p in itertools.pairwise(ids)),
                default=self.eot,
            )
            if best == self.eot:
                break
            out = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and self.rank.get((ids[i], ids[i + 1])) == best:
                    out.append(best)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return tuple(ids)

    def encode(self, text):
        return [i for part in split(text) for i in self.run(part)]

    def decode(self, ids):
        if any(not 0 <= i < self.eot for i in ids):
            raise ValueError("expected lexical IDs")
        return b"".join(self.pieces[i] for i in ids).decode()

    def mask(self, prefix, pending, intent, left):
        ok = [
            p.startswith(prefix) and _allowed(pending + p[len(prefix) :], intent, left)
            for p in self.pieces
        ]
        return torch.tensor(ok + [not prefix and not pending])


def rotate(x, angles):
    a, b = x.chunk(2, -1)
    c, s = angles.cos(), angles.sin()
    return torch.cat((a * c - b * s, b * c + a * s), -1)


class Block(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.h = h
        self.pre = nn.RMSNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.mid = nn.RMSNorm(d, eps=1e-5)
        self.gateup = nn.Linear(d, 2 * ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x, angles, past):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.pre(x))
            .view(b, t, 3, self.h, d // self.h)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        q, k = rotate(q, angles), rotate(k, angles)
        mask = None
        if past is not None:
            k, v = (torch.cat(pair, dim=2) for pair in zip(past, (k, v)))
            if t > 1:
                mask = torch.ones(t, k.size(2), dtype=torch.bool, device=x.device).tril(
                    k.size(2) - t
                )
        a = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=past is None
        )
        y = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        gate, up = self.gateup(self.mid(y)).chunk(2, -1)
        return y + self.down(F.silu(gate) * up), (k, v)


def setup(model, shape):
    v, d, l, h, ff, _ctx = shape
    model.shape_spec = shape
    model.token = nn.Embedding(v, d)
    model.blocks = nn.ModuleList(Block(d, h, ff) for _ in range(l))
    model.final = nn.RMSNorm(d, eps=1e-5)


def forward(model, ids, cache=None):
    _v, d, l, h, _ff, ctx = model.shape_spec
    offset = 0 if cache is None else cache[0][0].size(2)
    t = ids.size(1)
    if not 1 <= t <= ctx - offset or (cache is not None and len(cache) != l):
        raise ValueError("invalid context or cache")
    f = d // h
    angles = torch.outer(
        torch.arange(offset, offset + t, device=ids.device).float(),
        10000.0 ** (-torch.arange(0, f, 2, device=ids.device, dtype=torch.float32) / f),
    )
    x = model.token(ids)
    new = []
    for i, block in enumerate(model.blocks):
        x, kv = block(x, angles, None if cache is None else cache[i])
        new.append(kv)
    return F.linear(model.final(x), model.token.weight), tuple(new)


class Foundation(nn.Module):
    def __init__(self, shape=PROD):
        super().__init__()
        setup(self, shape)

    def forward(self, ids, cache=None):
        return forward(self, ids, cache)


def load(folder, shape=PROD):
    folder = Path(folder)
    m = Foundation(shape).eval()
    path = folder / "model.safetensors"
    state = m.state_dict()
    size = sum(t.numel() * 4 for t in state.values())
    if not size + 8 < path.stat().st_size <= size + 65544:
        raise ValueError("file size")
    with safe_open(path, framework="pt", device="cpu") as f:
        if (f.metadata() or {}).get("eigenseed") != FORMAT or set(f.keys()) != set(
            state
        ):
            raise ValueError("format or names")
        for name, t in state.items():
            w = f.get_tensor(name)
            if (
                w.shape != t.shape
                or w.dtype != torch.float32
                or not torch.isfinite(w).all()
            ):
                raise ValueError(name)
            t.copy_(w)
    return m, Codec.read(folder / "bpe.json", shape)


def sample(z, temperature, top_p, rng):
    if temperature == 0:
        return int(z.argmax())
    s, ix = z.double().sort(descending=True, stable=True)
    c = (s / temperature).softmax(0).cumsum(0)
    k = min(len(c) - 1, int(torch.searchsorted(c, top_p)))
    u = torch.rand((), generator=rng, dtype=torch.float64) * c[k]
    return int(ix[min(k, int(torch.searchsorted(c[: k + 1], u, right=True)))])


@torch.inference_mode()
def complete(
    m,
    c,
    prompt,
    cap=96,
    mode: Mode = "continue",
    temperature=0.0,
    top_p=0.9,
    seed=0,
    cached=True,
):
    if (
        mode not in ("raw", "continue", "partial")
        or not 0 < top_p <= 1
        or not 0 <= temperature <= 100
        or not 1 <= cap <= 4096
    ):
        raise ValueError("invalid decoding arguments")
    history = [c.eot] + c.encode(prompt)
    prefix = c.pieces[history.pop()] if len(history) > 1 and mode != "raw" else b""
    intent = _intent(prompt, mode)
    rng = torch.Generator().manual_seed(seed)
    cache = None
    pending = b""
    raw = bytearray()
    ids = []
    ctx = m.shape_spec[-1]
    for step in range(cap):
        if not cached or len(history) > ctx:
            cache = None
        x = history[-ctx:] if cache is None else history[-1:]
        logits, cache = m(torch.tensor([x]), cache)
        z = logits[0, -1]
        if not torch.isfinite(z).all():
            raise ValueError("nonfinite prediction")
        if mode != "raw":
            z = z.masked_fill(
                ~c.mask(prefix, pending, intent, min(3, cap - step - 1)), -torch.inf
            )
        i = sample(z, temperature, top_p, rng)
        if i == c.eot:
            break
        ids.append(i)
        history.append(i)
        extra = c.pieces[i][len(prefix) :]
        prefix = b""
        raw.extend(extra)
        if mode != "raw":
            buf = pending + extra
            text, n = codecs.utf_8_decode(buf, "strict", False)
            pending = buf[n:]
            if text:
                intent = "free"
    if b"".join(c.pieces[i] for i in history[1:]) != prompt.encode() + raw:
        raise ValueError("boundary")
    return raw.decode(errors="replace" if mode == "raw" else "strict"), ids, i == c.eot
