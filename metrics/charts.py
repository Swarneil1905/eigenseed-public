"""Rebuild the four README charts with Python 3.12, no external dependencies."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from html import escape
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WIDTH = 920
LIGHT = dict(bg="#f8f7f3", ink="#172e46", muted="#485e72", track="#dfe5e7",
             base="#426580", story="#b84120", good="#18776d", grid="#ced9dd")
DARK = dict(bg="#142438", ink="#f2f5f8", muted="#b9cadb", track="#2c4057",
            base="#9abdd7", story="#ff9369", good="#63d2bf", grid="#384e64")


def rows(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def pct(n, d):
    return str((Decimal(n) * 100 / d).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)) + "%"


def palette(colors):
    return "".join(f".{k}{{fill:{v}}}.s-{k}{{stroke:{v}}}" for k, v in colors.items())


class Chart:
    def __init__(self, height, title, subtitle):
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(subtitle)}</desc>',
            '<style>text{font-family:Arial,Helvetica,sans-serif;font-variant-numeric:tabular-nums}'
            + palette(LIGHT) + '@media(prefers-color-scheme:dark){' + palette(DARK) + '}</style>'
        ]
        self.rect(0, 0, WIDTH, height, "bg", 16)
        self.rect(32, 27, 5, 26, "story", 2)
        self.text(50, 49, title, 26, bold=True)
        self.text(32, 80, subtitle, 17, "muted")

    def text(self, x, y, label, size=18, color="ink", anchor="start", bold=False):
        self.svg.append(f'<text x="{x}" y="{y}" font-size="{size}" class="{color}" '
                        f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">'
                        f'{escape(str(label))}</text>')

    def rect(self, x, y, w, h, color, radius=0):
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" '
                        f'rx="{radius}" class="{color}"/>')

    def bar(self, x, y, width, ratio, color, height=16):
        assert 0 <= ratio <= 1
        self.rect(x, y, width, height, "track", height/2)
        self.rect(x, y, width*ratio, height, color, height/2)

    def write(self, filename):
        (ROOT / (filename + ".svg")).write_text("\n".join(self.svg + ["</svg>", ""]), encoding="utf-8")


foundation, story = rows("development")


def prediction():
    g = Chart(399, "How predictable is the next token?",
              "Lexical bits per byte  /  1,024 development stories  /  Lower is better")
    series = [("Bigram baseline", 1.275041, "muted"),
              ("Foundation, halfway", 0.437505, "base"),
              ("Foundation, final", float(foundation["lexical_bpb"]), "base"),
              ("D65-W", float(story["lexical_bpb"]), "story")]
    for i, (label, value, color) in enumerate(series):
        y = 116 + i*40
        g.text(32, y+6, label, 18, bold=i == 3)
        g.bar(248, y-8, 504, value/1.3, color)
        g.text(886, y+6, f"{value:.6f}", 20, color, "end", True)
    g.rect(32, 262, 856, 1, "grid")
    for i, (label, stat) in enumerate([
        ("Token loss · nats", lambda r: float(r["mean_nll"])),
        ("Token perplexity", lambda r: math.exp(float(r["mean_nll"]))),
        ("End-token loss · nats", lambda r: float(r["end_nll"]))]):
        x = 32+i*295
        g.text(x, 297, label, 18, bold=True)
        g.text(x, 330, f"{stat(story):.4f}", 26, "story", bold=True)
        g.text(x, 363, f"Foundation  {stat(foundation):.4f}", 17, "base")
    g.write("prediction")


def retention():
    g = Chart(379, "What happens when a story fact changes?",
              "Each pair needs two correct answers. Bars show the share that passed in each test.")
    for x, model, color in [(267, "Foundation", "base"), (593, "D65-W", "story")]:
        g.rect(x, 108, 12, 12, color, 3)
        g.text(x+21, 121, model, 19, color, bold=True)
    for i, (name, key, total) in enumerate([
        ("Forced choice", "forced_pairs", 12), ("Greedy generation", "greedy_pairs", 12),
        ("One fixed seed suite", "fixed_pairs", 12), ("All 32 seed suites", "sampled_pairs", 384),
        ("End token reached", "sampled_end", 768)]):
        y = 159 + i*40 + (20 if i == 4 else 0)
        if i == 4:
            g.rect(32, y-31, 856, 1, "grid")
        g.text(32, y+6, name)
        for x, row, color in [(267, foundation, "base"), (593, story, "story")]:
            n = int(row[key])
            g.bar(x, y-7, 190, n/total, color, 14)
            g.text(x+292, y+6, f"{n} / {total}", 18, color, "end", True)
    g.write("retention")


def narrative():
    g = Chart(401, "How often did the story work?",
              "D65-W  /  One continuation per opening  /  144 blinded, AI-graded stories")
    for i, row in enumerate(rows("stories")):
        n, d = int(row["passed"]), int(row["total"])
        last = i == 5
        y = 120 + 43*i + (17 if last else 0)
        color = "story" if last else "good"
        if last:
            g.rect(32, y-31, 856, 1, "grid")
        g.text(32, y+6, row["criterion"], 19, bold=last)
        g.bar(241, y-9, 423, n/d, color, 18)
        g.text(778, y+6, f"{n} / {d}", 18, "muted", "end")
        g.text(888, y+7, pct(n, d), 21, color, "end", True)
    g.write("stories")


def learning():
    g = Chart(410, "Training loss across two stages",
              "Each point averages a window of updates, weighted by target count. The scales differ.")
    data = rows("training")
    for x, name, title, color, ticks, limits, scale in [
        (32, "Foundation", "Foundation  /  next-token loss", "base",
         [128, 512, 2048, 8192, 32514], [1, 2, 3, 4, 5, 6], math.log2),
        (482, "D65-W", "D65-W  /  weighted loss", "story",
         [8, 32, 64, 96, 128], [.85, .90, .95, 1.0], float)]:
        records = [r for r in data if r["stage"] == name]
        total = sum(int(r["targets"]) for r in records)
        loss = sum(float(r["loss"])*int(r["targets"]) for r in records) / total
        g.text(x, 125, title, 20, color, bold=True)
        g.text(x, 152, f"{loss:.4f} nats per target  ·  {total:,} targets", 16, "muted")
        left = x+46
        def px(i):
            return left + 336*(scale(i)-scale(ticks[0]))/(scale(ticks[-1])-scale(ticks[0]))

        def py(value):
            return 316 - 136*(value-limits[0])/(limits[-1]-limits[0])

        for value in limits:
            label = str(value) if name == "Foundation" else f"{value:.2f}"
            y = round(py(value), 2)
            g.text(left-10, y+5, label, 15, "muted", "end")
            g.rect(left, y, 336, 1, "grid")
        for tick in ticks:
            g.text(round(px(tick), 2), 343, f"{tick:,}", 15, "muted", "middle")
        points = [(px(int(r["update"])), py(float(r["loss"]))) for r in records]
        assert all(179.99 <= y <= 316.01 for _, y in points)
        path = " ".join(f"{a:.2f},{b:.2f}" for a,b in points)
        g.svg.append(f'<polyline points="{path}" fill="none" class="s-{color}" '
                     'stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')
        for a,b in (points if name == "D65-W" else [points[0],points[-1]]):
            g.svg.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="4" class="{color}"/>')
        axis = "Update · logarithmic scale" if name == "Foundation" else "Update · linear scale"
        g.text(left+168, 380, axis, 16, "muted", "middle")
    g.write("training")


if __name__ == "__main__":
    prediction()
    retention()
    narrative()
    learning()
