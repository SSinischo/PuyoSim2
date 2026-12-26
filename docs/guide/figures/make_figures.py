"""Draws the figures of the guide as SVG files, using the real rules wherever a figure shows a position.

  .venv\\Scripts\\python docs/guide/figures/make_figures.py            all of them
  .venv\\Scripts\\python docs/guide/figures/make_figures.py tspin      only those whose name contains "tspin"
"""
from __future__ import annotations

import sys
from html import escape
from math import ceil, comb, log
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from chainbot import core                                     # noqa: E402
from chainbot.tetris import core as tc                        # noqa: E402
from chainbot.tetris.rules import CELLS, T                    # noqa: E402

FONT = "system-ui, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894")
PUYO = {"R": "#f04854", "G": "#34c769", "B": "#3b8df5", "Y": "#f5c531", "P": "#a55eea", "#": "#9cb0c9"}
TETRIS = {"I": "#38cbe8", "O": "#f5cb42", "T": "#a962eb", "S": "#4fd466", "Z": "#f05458", "J": "#4078f2",
          "L": "#f28d35", "X": "#9aa6b8"}


class Svg:
    def __init__(self, width, height):
        self.w, self.h, self.parts = width, height, []

    def add(self, tag, text=None, **attrs):
        fill = attrs.get("fill")
        if fill and len(fill) == 9:                           # "#rrggbbaa": not every viewer knows it
            attrs["fill"], attrs["fill_opacity"] = fill[:7], round(int(fill[7:], 16) / 255, 2)
        a = "".join(f' {k.rstrip("_").replace("_", "-")}="{v}"' for k, v in attrs.items() if v is not None)
        self.parts.append(f"<{tag}{a}/>" if text is None else f"<{tag}{a}>{text}</{tag}>")

    def rect(self, x, y, w, h, fill="none", stroke=None, r=0, width=1, dash=None):
        self.add("rect", x=round(x, 2), y=round(y, 2), width=round(w, 2), height=round(h, 2), rx=r or None, fill=fill,
                 stroke=stroke, stroke_width=width if stroke else None, stroke_dasharray=dash)

    def circle(self, x, y, r, fill="none", stroke=None, width=1, dash=None):
        self.add("circle", cx=round(x, 2), cy=round(y, 2), r=round(r, 2), fill=fill, stroke=stroke,
                 stroke_width=width if stroke else None, stroke_dasharray=dash)

    def line(self, x1, y1, x2, y2, stroke=AXIS, width=1, dash=None):
        self.add("line", x1=round(x1, 2), y1=round(y1, 2), x2=round(x2, 2), y2=round(y2, 2), stroke=stroke,
                 stroke_width=width, stroke_dasharray=dash)

    def path(self, points, stroke=INK, width=2, dash=None):
        d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        self.add("path", d=d, fill="none", stroke=stroke, stroke_width=width, stroke_dasharray=dash,
                 stroke_linejoin="round", stroke_linecap="round")

    def arrow(self, points, stroke=SOFT, width=1.6, size=7):
        (x1, y1), (x2, y2) = points[-2:]
        n = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** .5
        ux, uy = (x2 - x1) / n, (y2 - y1) / n
        bx, by = x2 - ux * size, y2 - uy * size
        self.path(points[:-1] + [(bx, by)], stroke, width)
        tip = [(x2, y2), (bx - uy * size * .55, by + ux * size * .55), (bx + uy * size * .55, by - ux * size * .55)]
        self.add("polygon", points=" ".join(f"{x:.1f},{y:.1f}" for x, y in tip), fill=stroke)

    def text(self, x, y, s, size=13, fill=INK, anchor="start", weight=None):
        for k, line in enumerate(s.split("\n")):
            self.add("text", escape(line), x=round(x, 1), y=round(y + k * size * 1.3, 1), font_size=size, fill=fill,
                     text_anchor=None if anchor == "start" else anchor, font_weight=weight)

    def box(self, x, y, w, h, title, sub="", fill="#eef4fc", stroke="#9dbbe0", size=14):
        self.rect(x, y, w, h, fill, stroke, r=8, width=1.4)
        lines = sub.split("\n") if sub else []
        top = y + h / 2 - (len(lines) * 16.5 - 9) / 2 + 1
        self.text(x + w / 2, top, title, size, anchor="middle", weight=600)
        for k, s in enumerate(lines):
            self.text(x + w / 2, top + 18 + 16.5 * k, s, 12.5, SOFT, "middle")

    def save(self, name, alt):
        body = "\n".join(self.parts)
        out = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
               f'height="{self.h}" font-family="{escape(FONT)}" role="img">\n<title>{escape(alt)}</title>\n'
               f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n{body}\n</svg>\n')
        with open(HERE / f"{name}.svg", "w", encoding="utf-8", newline="\n") as f:
            f.write(out)


# ------------------------------------------------------------------ positions
def puyo_board(text):
    b = core.new_board()
    for y, row in enumerate(reversed(text.split())):
        for x, ch in enumerate(row):
            b[x, y] = ".RGBYP#".index(ch)
    return b


def draw_puyo(s, x0, y0, cell, b, rows, labels=None, ring=(), ghost=(), numbers=False):
    """A Puyo field with its lower left corner at (x0, y0). ring: cells to outline, ghost: {(x, y): colour letter}."""
    s.rect(x0, y0 - rows * cell, 6 * cell, rows * cell, "#f8f9fb")
    for x in range(7):
        s.line(x0 + x * cell, y0 - rows * cell, x0 + x * cell, y0, GRID)
    for y in range(rows + 1):
        s.line(x0, y0 - y * cell, x0 + 6 * cell, y0 - y * cell, GRID)
    s.path([(x0, y0 - rows * cell), (x0, y0), (x0 + 6 * cell, y0), (x0 + 6 * cell, y0 - rows * cell)], "#7d8794", 2)

    def centre(x, y):
        return x0 + (x + .5) * cell, y0 - (y + .5) * cell
    for x in range(6):
        for y in range(rows):
            if b[x, y]:
                s.circle(*centre(x, y), cell * .44, PUYO[".RGBYP#"[b[x, y]]])
    for (x, y), ch in dict(ghost).items():
        s.circle(*centre(x, y), cell * .42, PUYO[ch] + "55", PUYO[ch], 2, "4 3")
    for x, y in ring:
        s.circle(*centre(x, y), cell * .40, stroke="#ffffff", width=2.4)
        s.circle(*centre(x, y), cell * .47, stroke=INK, width=1.8)
    for (x, y), t in (labels or {}).items():
        cx, cy = centre(x, y)
        dark = b[x, y] == 4
        s.text(cx, cy + cell * .17, str(t), cell * .46, INK if dark else "#ffffff", "middle", 700)
    if numbers:
        for x in range(6):
            s.text(x0 + (x + .5) * cell, y0 + 15, str(x + 1), 11, SOFT, "middle")


def draw_tetris(s, x0, y0, cell, rows, ghost=(), cols=10):
    """A Tetris field from rows of letters, top row first. ghost: {(x, y): letter}, drawn as outlines."""
    n = len(rows)
    s.rect(x0, y0 - n * cell, cols * cell, n * cell, "#f8f9fb")
    for x in range(cols + 1):
        s.line(x0 + x * cell, y0 - n * cell, x0 + x * cell, y0, GRID)
    for y in range(n + 1):
        s.line(x0, y0 - y * cell, x0 + cols * cell, y0 - y * cell, GRID)
    s.path([(x0, y0 - n * cell), (x0, y0), (x0 + cols * cell, y0), (x0 + cols * cell, y0 - n * cell)], "#7d8794", 2)
    for y, row in enumerate(reversed(rows)):
        for x, ch in enumerate(row):
            if ch != ".":
                s.rect(x0 + x * cell + 1, y0 - (y + 1) * cell + 1, cell - 2, cell - 2, TETRIS[ch], r=2)
    for (x, y), ch in dict(ghost).items():
        s.rect(x0 + x * cell + 2, y0 - (y + 1) * cell + 2, cell - 4, cell - 4, TETRIS[ch] + "44", TETRIS[ch], 2, 1.6, "4 3")


# ------------------------------------------------------------------ charts
class Plot:
    """One chart with a horizontal and a vertical axis."""

    def __init__(self, s, x, y, w, h, xr, yr):
        self.s, self.x, self.y, self.w, self.h, self.xr, self.yr = s, x, y, w, h, xr, yr

    def at(self, vx, vy):
        (a, b), (c, d) = self.xr, self.yr
        return self.x + (vx - a) / (b - a) * self.w, self.y + self.h - (vy - c) / (d - c) * self.h

    def axes(self, xt, yt, xlabel, ylabel):
        for v, t in yt:
            _, py = self.at(self.xr[0], v)
            self.s.line(self.x, py, self.x + self.w, py, GRID if v != self.yr[0] else AXIS)
            self.s.text(self.x - 8, py + 4, t, 12, SOFT, "end")
        for v, t in xt:
            px, _ = self.at(v, self.yr[0])
            self.s.text(px, self.y + self.h + 18, t, 12, SOFT, "middle")
        self.s.text(self.x + self.w / 2, self.y + self.h + 38, xlabel, 12.5, SOFT, "middle")
        self.s.text(self.x - 34, self.y - 14, ylabel, 12.5, SOFT)

    def curve(self, pts, colour, label=None, dy=4, dx=10, dot=True):
        p = [self.at(*q) for q in pts]
        self.s.path(p, colour, 2)
        if dot:
            self.s.circle(*p[-1], 6, "#ffffff")
            self.s.circle(*p[-1], 4, colour)
        if label:
            self.s.text(p[-1][0] + dx, p[-1][1] + dy, label, 12.5)


# ------------------------------------------------------------------ the figures
def program_map():
    s = Svg(760, 372)
    s.rect(12, 12, 736, 268, "#ffffff", "#c9ced6", 12, 1.4)
    s.text(28, 34, "Window: draws the session", 13, SOFT, weight=600)
    s.rect(30, 48, 700, 214, "#fafbfc", "#c9ced6", 10, 1.4)
    s.text(46, 70, "Session: your keys, hints, undo, replays, the AIs' button presses", 13, SOFT, weight=600)
    s.rect(50, 86, 226, 158, "#eef4fc", "#9dbbe0", 8, 1.4)
    s.text(163, 109, "Engine", 14.5, anchor="middle", weight=600)
    s.text(163, 127, "turns, time, garbage", 12.5, SOFT, "middle")
    s.box(70, 144, 186, 82, "Rules", "what is legal, what pops,\nwhat it scores", "#ffffff")
    s.rect(484, 86, 226, 158, "#fdf1ea", "#eeb692", 8, 1.4)
    s.text(597, 109, "Player", 14.5, anchor="middle", weight=600)
    for k, t in enumerate(("you", "a search AI", "a neural bot")):
        s.rect(504, 122 + 38 * k, 186, 31, "#ffffff", "#eeb692", 6, 1.2)
        s.text(597, 142 + 38 * k, t, 13, anchor="middle")
    s.arrow([(280, 128), (480, 128)], "#257de0")
    s.text(380, 119, "observation", 13, anchor="middle", weight=600)
    s.text(380, 146, "both fields, visible pieces,\ngarbage on its way, the time", 12, SOFT, "middle")
    s.arrow([(480, 204), (280, 204)], "#f47230")
    s.text(380, 195, "decision", 13, anchor="middle", weight=600)
    s.text(380, 222, "column and rotation", 12, SOFT, "middle")
    s.box(218, 306, 324, 54, "Tools", "thousands of games without a window or a clock", "#eef8f5", "#8fd0bf")
    s.arrow([(252, 306), (252, 248)], "#00917a")
    s.arrow([(508, 306), (508, 248)], "#00917a")
    s.save("program-map", "The parts of the program and what passes between them")


def chain_steps():
    b = puyo_board(".RG... RGB... RGB... RGB...")
    hs = np.zeros(6, np.int32)
    core.get_heights(b, hs)
    cell, y0, s = 23, 178, Svg(760, 236)
    first = b.copy()
    core.get_heights(first, hs)
    core.place(first, hs, 3, 0, 3, 4)                                  # blue below, yellow on top
    states, points = [(first.copy(), None)], []
    mark, fall = np.zeros((6, 13), np.int8), np.zeros((6, 13), np.int8)
    cur, link = first, 1
    while True:
        mark[:] = 0
        pts, _ = core.find_pops(cur, mark, link)
        if not pts:
            break
        states[-1] = (cur.copy(), [(x, y) for x in range(6) for y in range(12) if mark[x, y]])
        points.append(int(pts))
        core.remove_marked(cur, mark)
        core.gravity(cur, fall)
        states.append((cur.copy(), None))
        link += 1
    s.text(16, 22, "The pair lands", 13, weight=600)
    x0 = 16
    draw_puyo(s, x0, y0, cell, b, 6, ghost={(3, 0): "B", (3, 1): "Y"})
    for k, (state, ring) in enumerate(states):
        x0 = 16 + (k + 1) * 148
        draw_puyo(s, x0, y0, cell, state, 6, ring=ring or ())
        name = f"Link {k + 1}: {('blue', 'green', 'red')[k]}" if ring else "The end"
        s.text(x0, 22, name, 13, weight=600)
        s.text(x0, y0 + 21, f"{points[k]} points" if ring else f"together {sum(points):,}", 12.5, SOFT)
    s.text(16, y0 + 21, "yellow on top of blue", 12.5, SOFT)
    s.text(16, y0 + 45, "Outlined blobs pop. Whatever was on top of them falls, and that makes the next group.", 12.5, SOFT)
    s.save("chain-steps", "A three-link chain, step by step")


def attack_timeline():
    s = Svg(760, 246)
    left, scale = 118, 1.66

    def X(f):
        return left + f * scale
    for f in range(0, 361, 60):
        s.line(X(f), 34, X(f), 196, GRID)
        s.text(X(f), 214, str(f), 12, SOFT, "middle")
    s.text(X(180), 234, "frames (60 per second)", 12.5, SOFT, "middle")
    s.text(16, 72, "Player 0", 13, weight=600)
    s.text(16, 89, "fires a chain", 12, SOFT)
    s.text(16, 144, "Player 1", 13, weight=600)
    s.text(16, 161, "keeps building", 12, SOFT)
    bars = ((0, 51, "lands", "#d9dee6"), (51, 135, "link 1", PUYO["B"]), (135, 219, "link 2", PUYO["G"]),
            (219, 297, "link 3", PUYO["R"]))
    for a, b, t, c in bars:
        s.rect(X(a) + 1, 56, (b - a) * scale - 2, 36, c, r=4)
        s.text(X((a + b) / 2), 79, t, 13, INK if t == "lands" else "#ffffff", "middle", 600)
    pairs = (0, 58, 112, 162, 217, 268, 311)
    for k in range(6):
        a, b = pairs[k], pairs[k + 1]
        s.rect(X(a) + 1, 128, (b - a) * scale - 2, 36, "#cfe2fa", r=4)
        s.text(X((a + b) / 2), 151, f"pair {k + 1}", 12.5, anchor="middle")
    s.rect(X(311) + 1, 128, 49 * scale - 2, 36, PUYO["#"], r=4)
    s.text(X(335.5), 151, "garbage", 12.5, anchor="middle", weight=600)
    s.arrow([(X(297), 94), (X(309), 125)], INK)
    s.text(X(310) + 4, 112, "14 garbage", 12.5)
    s.save("attack-timeline", "One chain and the time it gives the opponent")


def _passes(n, k, p):
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def _sequential(p, chunk=64, most=256, a=.05, b=.10, better=.60, gate=.55):
    """Chance that a candidate with win probability p passes the trainer's sequential test (nn/train.py, sprt)."""
    up, low = log((1 - b) / a), log(b / (1 - a))
    dist, passed, n = {0: 1.0}, 0.0, 0
    while dist:
        for _ in range(chunk):
            nxt = {}
            for w, q in dist.items():
                nxt[w + 1] = nxt.get(w + 1, 0) + q * p
                nxt[w] = nxt.get(w, 0) + q * (1 - p)
            dist = nxt
        n += chunk
        going = {}
        for w, q in dist.items():
            evidence = w * log(better / .5) + (n - w) * log((1 - better) / .5)
            if evidence >= up or (n >= most and evidence > low and w / n >= gate):
                passed += q
            elif evidence > low and n < most:
                going[w] = q
        dist = going
    return passed


def promotion_tests():
    s = Svg(760, 356)
    p = Plot(s, 62, 44, 520, 250, (40, 65), (0, 1))
    p.axes([(v, f"{v}%") for v in range(40, 66, 5)], [(v / 4, f"{25 * v}%") for v in range(5)],
           "true win rate of the candidate against the old network", "chance of being promoted")
    x, top = p.at(50, 1)
    s.line(x, top, x, p.y + p.h, SOFT, 1.5, "5 4")
    s.text(x - 8, top + 12, "equally strong", 12.5, SOFT, "end")
    xs = [40 + k / 2 for k in range(51)]
    p.curve([(v, _passes(40, 22, v / 100)) for v in xs], SERIES[1], "55% of 40 games", 5)
    p.curve([(v, _passes(256, ceil(.55 * 256), v / 100)) for v in xs], SERIES[0], "55% of 256 games", -7)
    seq = [(v, _sequential(v / 100)) for v in xs]
    s.path([p.at(*q) for q in seq], SERIES[2], 2, "7 5")
    x, y = p.at(57.2, .42)
    s.line(x, y - 4, x + 26, y - 4, SERIES[2], 2, "7 5")
    s.text(x + 34, y, "sequential test", 12.5)
    s.text(x + 34, y + 17, "almost the same curve,\nbut with fewer games", 12, SOFT)
    s.save("promotion-tests", "How often three tests promote a candidate, by its true win rate")


def beam_search():
    rng = np.random.default_rng(12)
    s = Svg(760, 330)
    levels, kids, width = 4, 4, 3
    top, gap = 44, 78
    kept = [(380.0, None)]
    s.circle(380, top, 9, INK)
    s.text(398, top + 5, "the field now", 12.5, SOFT)
    for d in range(1, levels):
        n = len(kept) * kids
        xs = [140 + (k + .5) * 480 / n for k in range(n)]
        vals = rng.permutation(np.arange(10, 10 + 5 * n, 5))[:n] + rng.integers(0, 5, n)
        best = sorted(range(n), key=lambda k: -vals[k])[:width]
        y0, y = top + (d - 1) * gap, top + d * gap
        for k in range(n):
            px = kept[k // kids][0]
            on = k in best
            s.line(px, y0 + (9 if d == 1 else 11.5), xs[k], y - 11.5, "#257de0" if on else "#d3d8df", 1.8 if on else 1.1)
        for k in range(n):
            on = k in best
            s.circle(xs[k], y, 11.5, "#257de0" if on else "#ffffff", "#257de0" if on else "#c2c8d0", 1.4)
            s.text(xs[k], y + 4, str(vals[k]), 10.5, "#ffffff" if on else SOFT, "middle", 600 if on else None)
        s.text(24, y + 4, f"after pair {d}", 13, weight=600)
        s.text(642, y + 4, f"{n} tried, {width} kept", 12.5, SOFT)
        kept = [(xs[k], vals[k]) for k in sorted(best)]
    s.text(24, 316, "Each number is the value of a field. Only the three best of every level are developed further, "
                    "wherever they come from.", 12.5, SOFT)
    s.save("beam-search", "Beam search with width 3")


BIG = ".B...R BB...Y YY..YR YG.RGR RG.RRB RG.GYY BYYRRY BYGBGB RRBYBB RBBRGG YYYBGR RGGGBB"


def potential():
    b = puyo_board(BIG)
    hs = np.zeros(6, np.int32)
    core.get_heights(b, hs)
    y = int(hs[2])
    fired = b.copy()
    fired[2, y] = 4
    where = {(x, r): (x, r) for x in range(6) for r in range(13) if fired[x, r]}      # cell now -> cell at the start
    labels, mark, fall = {}, np.zeros((6, 13), np.int8), np.zeros((6, 13), np.int8)
    cur, link, total = fired.copy(), 1, 0
    while True:
        mark[:] = 0
        pts, _ = core.find_pops(cur, mark, link)
        if not pts:
            break
        total += int(pts)
        rest = {}
        for x in range(6):
            alive = [r for r in range(13) if cur[x, r] and not mark[x, r]]
            for r in range(13):
                if mark[x, r]:
                    labels[where[x, r]] = link
            for new, r in enumerate(alive):
                rest[x, new] = where[x, r]
        core.remove_marked(cur, mark)
        core.gravity(cur, fall)
        where, link = rest, link + 1
    s = Svg(700, 396)
    cell = 28
    draw_puyo(s, 40, 372, cell, b, 13, labels={c: n for c, n in labels.items() if c != (2, y)}, ghost={(2, y): "Y"})
    cx, cy = 40 + 2.5 * cell, 372 - (y + .5) * cell
    s.arrow([(262, 24), (cx, 24), (cx, cy - cell * .5 - 3)], INK)
    s.text(270, 29, "One yellow blob in the third column", 14, weight=600)
    s.text(270, 49, f"would fire {link - 1} links worth {total:,} points.", 14)
    s.text(270, 92, "The number on a blob is the link in which it pops.\nLink 1 is the yellow group that the new blob completes.\n"
                     "Blobs without a number are left over.", 13, SOFT)
    s.text(270, 166, "On the field as it is, nothing pops at all. The program finds\nthe chain by dropping one or two blobs of "
                     "every colour into\nevery column and letting the rules do the rest.", 13, SOFT)
    s.save("potential", "A field with an eleven-link chain waiting for one yellow blob")


def trigger_colours():
    s = Svg(760, 366)
    p = Plot(s, 62, 44, 520, 246, (0, 12), (0, 1))
    p.axes([(v, str(v)) for v in range(0, 13, 2)], [(v / 4, f"{25 * v}%") for v in range(5)],
           "blobs still to come", "share of the chain's value that is left")
    for k, label in enumerate(("three trigger colours", "two trigger colours", "one trigger colour")):
        q = (k + 1) / 4                                       # the chance that a blob has none of the colours
        p.curve([(v / 10, 1 - q ** (v / 10)) for v in range(121)], SERIES[k], dot=False)
        px, py = p.at(12, 1 - k / 11)
        s.line(px + 12, py, px + 30, py, SERIES[k], 3)
        s.text(px + 36, py + 4, label, 12.5)
    s.text(62, 354, "Four colours in the game. A chain with one trigger colour needs just that one to turn up.", 12.5, SOFT)
    s.save("trigger-colours", "What remains of a chain's value when only a few blobs are still to come")


def bit_layout():
    s = Svg(760, 452)
    cw, ch, y0 = 42, 21, 392
    for word, cols, x0, name in ((0, 4, 44, "first word: columns 1 to 4"), (1, 2, 268, "second word: columns 5 and 6")):
        s.text(x0, 28, name, 13, weight=600)
        for x in range(cols):
            for y in range(16):
                fill = "#ffffff" if y < 12 else "#fdf1ea" if y == 12 else "#eceff3"
                s.rect(x0 + x * cw, y0 - (y + 1) * ch, cw, ch, fill, "#c9ced6")
                s.text(x0 + (x + .5) * cw, y0 - y * ch - 6, str(16 * x + y), 11.5, INK if y < 13 else "#9aa3ae", "middle")
            s.text(x0 + (x + .5) * cw, y0 + 17, str(4 * word + x + 1), 12.5, SOFT, "middle")
    s.text(212, y0 + 38, "column", 12.5, SOFT, "middle")
    s.text(36, 50, "row", 12.5, SOFT, "end")
    for y in (0, 5, 11):
        s.text(36, y0 - y * ch - 6, str(y + 1), 12, SOFT, "end")
    x = 384
    s.rect(x, 46, 16, 14, "#eceff3", "#c9ced6")
    s.text(x + 26, 58, "unused, always 0 after masking", 12.5, SOFT)
    s.rect(x, 70, 16, 14, "#fdf1ea", "#c9ced6")
    s.text(x + 26, 82, "row 13, the hidden row", 12.5, SOFT)
    s.text(x, 140, "The number in a cell is its bit in the word.", 13)
    s.text(x, 184, "One row up: shift left by 1.", 13, weight=600)
    s.text(x, 203, "Cell 37 becomes cell 38. A blob in row 16\nwould move into the next column, but the\n"
                   "mask has cleared these bits before.", 12.5, SOFT)
    s.text(x, 278, "One column to the right: shift left by 16.", 13, weight=600)
    s.text(x, 297, "Cell 21 becomes cell 37. What is shifted\nout of column 4 has to be carried into the\nsecond word.", 12.5, SOFT)
    s.save("bit-layout", "Where the cells of the field live in the two words of a plane")


def _tetris_rows(b, n):
    return ["".join(".X"[b[y] >> x & 1] for x in range(10)) for y in reversed(range(n))]


def tspin():
    text = "XXX..XXXXX XX...XXXXX XXX.XXXXXX"
    b = tc.new_board()
    for y, row in enumerate(reversed(text.split())):
        b[y] = sum(1 << x for x, ch in enumerate(row) if ch == "X")

    def with_piece(rot, x, y, n=5):
        rows = [list(r) for r in _tetris_rows(b, n)]
        for dx, dy in CELLS[T, rot]:
            rows[n - 1 - int(y + dy)][int(x + dx)] = "T"
        return ["".join(r) for r in rows]
    s, cell, y0 = Svg(760, 206), 21, 142
    y = tc.drop_y(b, T, 1, 3, 20)
    new = np.zeros(4, np.int64)
    tc.rotate(b, T, 1, 3, y, 0, new)
    first, second = with_piece(1, 3, y), with_piece(int(new[2]), int(new[0]), int(new[1]))
    tc.lock(b, T, int(new[2]), int(new[0]), int(new[1]))
    for k, (rows, title, sub) in enumerate((
            (first, "1. Drop it upright", "The T comes to rest in the gap."),
            (second, "2. Turn it", "It slides under the overhang."),
            (_tetris_rows(b, 5), "3. Two rows clear", "A T-spin double: four rows of attack."))):
        x0 = 20 + k * 250
        s.text(x0, 24, title, 13.5, weight=600)
        draw_tetris(s, x0, y0, cell, rows)
        s.text(x0, y0 + 24, sub, 12.5, SOFT)
    s.text(20, y0 + 48, "From above, nothing can reach the left cell of the T, because a block covers it. Only the turn gets there.", 12.5, SOFT)
    s.save("tspin", "A T-spin double: the T drops in upright, turns under the overhang and clears two rows")


def tetris_features():
    s, cell, y0 = Svg(760, 344), 21, 300
    left, right = 172, 530
    rows = ["..........", "..........", "..........", "..........", "X.........", "XX....XX..", "XXX..XXXX.", "XXXXXXXXX.",
            "XXXXXXXXX.", "XXXX.XXXX.", "XXXXXXXXX.", "XXXXXXXXX."]
    draw_tetris(s, left, y0, cell, rows)
    slot = ["..........", "X.......X.", "XXX..XXXXX", "XX...XXXXX", "XXX.XXXXXX"]
    draw_tetris(s, right, y0, cell, slot, ghost={(2, 1): "T", (3, 1): "T", (4, 1): "T", (3, 0): "T"})

    def at(x0, x, y, dx=0.0, dy=0.0):
        return x0 + (x + .5 + dx) * cell, y0 - (y + .5 + dy) * cell
    s.rect(left + 3 * cell, y0 - 12 * cell, 4 * cell, 3 * cell, "#f4723022", "#f47230", 2, 1.4, "5 4")
    s.rect(left + 9 * cell + 2, y0 - 7 * cell, cell - 4, 7 * cell - 2, "#257de022", "#257de0", 2, 1.4, "5 4")
    s.rect(left + 4 * cell + 2, y0 - 3 * cell + 2, cell - 4, cell - 4, "#f0545833", "#d03b3b", 2, 1.6)

    def note(x, y, text, sub, to, side):
        anchor = "end" if side < 0 else "start"
        s.text(x, y, text, 13.5, anchor=anchor, weight=600)
        s.text(x, y + 17, sub, 12, SOFT, anchor)
        s.arrow([(x - side * 7, y - 4), to], SOFT, 1.3, 6)
    note(148, 110, "highest column", "8 rows", at(left, 0, 7, -.65), -1)
    note(148, 172, "uneven surface", "steps between columns", at(left, 0, 6, .9, .75), -1)
    note(148, 262, "closed hole", "two blocks on top of it", at(left, 4, 2, -.6), -1)
    note(400, 70, "where pieces appear", "", at(left, 6, 10, .6), 1)
    s.text(400, 87, "blocks here mean\nthe end is near", 12, SOFT)
    note(400, 214, "well", "", at(left, 9, 4, .6), 1)
    s.text(400, 231, "waits for a\nlong piece", 12, SOFT)
    s.text(right, 126, "T-slot", 13.5, weight=600)
    s.text(right, 143, "Two rows are full except for the place\nof the T. The block above its left arm is\nthe overhang.", 12, SOFT)
    s.arrow([at(right, 2, 5, 0, .1), at(right, 2, 2, 0, .6)], SOFT, 1.3, 6)
    s.save("tetris-features", "Two Tetris fields with the features the evaluation looks at")


def patterns():
    s, y0 = Svg(760, 330), 268
    colours = {"A": "R", "B": "G", "C": "B"}
    cell = 28
    b = core.new_board()
    letters = {}
    for y, row in enumerate(reversed("A.. AAB BBC".split())):
        for x, ch in enumerate(row):
            if ch != ".":
                b[x, y] = ".RGBYP#".index(colours[ch])
                letters[x, y] = ch
    s.text(16, 24, "GTR (Puyo)", 13.5, weight=600)
    draw_puyo(s, 16, y0, cell, b, 8, labels=letters)
    s.text(16, y0 + 24, "Equal letters, equal colours.\nThe chain runs along the bottom\nto the wall and turns back above.", 12.5, SOFT)
    s.text(238, 24, "TKI (Tetris opener)", 13.5, weight=600)
    tki = ["..........", "..........", "..........", "..........", ".......J..", "L..ZZ.SJJJ", "L...ZZSSOO", "LL.IIIISOO"]
    slot = {(1, 1): "T", (2, 1): "T", (3, 1): "T", (2, 0): "T"}
    draw_tetris(s, 238, y0, 23, tki, ghost=slot)
    s.text(238, y0 + 24, "Six pieces leave a slot for the T.\nIts turn clears two rows.", 12.5, SOFT)
    s.text(506, 24, "Centre 4-wide (Tetris)", 13.5, weight=600)
    rows = ["XXX....XXX"] * 13 + ["XXXX...XXX", "XXXX...XXX", "XXXX...XXX"]
    rows = ["..........", ".........."] + rows[-14:]
    draw_tetris(s, 506, y0, 14.4, rows)
    s.text(666, 74, "3 + 4 + 3", 13, weight=600)
    s.text(666, 92, "columns", 12.5, SOFT)
    s.text(506, y0 + 24, "Later each piece in the middle clears\na row: a combo of ten and more.", 12.5, SOFT)
    s.save("patterns", "Three patterns: a GTR in Puyo, the TKI opener and the centre 4-wide in Tetris")


def network():
    s = Svg(760, 336)
    s.text(20, 26, "Input: one resulting field", 13.5, weight=600)
    rng = np.random.default_rng(3)
    for side, (x0, y0, name) in enumerate(((20, 60, "own field, 6 layers"), (20, 176, "opponent's field, 6 layers"))):
        for k in reversed(range(6)):
            x, y = x0 + k * 17, y0 + (5 - k) * 2
            s.rect(x, y, 36, 66, "#ffffff", "#aab3bf", 2)
            colour = PUYO["RGBYP#"[k]]
            for _ in range(9):
                cx, cy = rng.integers(6), rng.integers(4, 13)
                s.rect(x + 1 + cx * 5.7, y + cy * 5, 5.2, 4.6, colour)
        s.text(x0, y0 + 92, name, 12.5, SOFT)
    s.rect(20, 286, 168, 34, "#fdf1ea", "#eeb692", 6, 1.2)
    s.text(104, 308, "72 numbers: pairs, time ...", 12.5, anchor="middle")
    s.arrow([(168, 100), (222, 138)])
    s.arrow([(168, 214), (222, 168)])
    s.box(226, 116, 74, 74, "3 × 3", "filters", size=13.5)
    x = 330
    s.arrow([(300, 153), (x - 3, 153)])
    for k in range(6):
        s.rect(x + k * 34, 116, 26, 74, "#eef4fc", "#9dbbe0", 5, 1.3)
        if k < 5:
            s.line(x + k * 34 + 26, 153, x + k * 34 + 34, 153, SOFT, 1.6)
        s.path([(x + k * 34 - 4, 153), (x + k * 34 - 4, 102), (x + k * 34 + 30, 102), (x + k * 34 + 30, 153)], "#9dbbe0", 1.3)
        s.arrow([(x + k * 34 + 13, 303), (x + k * 34 + 13, 194)], "#eeb692", 1.3, 6)
    s.line(188, 303, x + 5 * 34 + 13, 303, "#eeb692", 1.3)
    s.text(x + 98, 86, "six blocks, each with a shortcut", 12.5, SOFT, "middle")
    s.text(x + 98, 324, "the numbers are added in every block", 12.5, SOFT, "middle")
    s.arrow([(x + 200, 146), (580, 116)])
    s.arrow([(x + 200, 160), (580, 196)])
    s.text(584, 26, "Output: two numbers", 13.5, weight=600)
    s.box(584, 82, 160, 62, "preference", "would the teacher\nchoose this?", "#eef8f5", "#8fd0bf", 13.5)
    s.box(584, 168, 160, 62, "value", "who wins from here?\n−1 to 1", "#eef8f5", "#8fd0bf", 13.5)
    s.text(584, 262, "This is done for each of the up\nto 22 placements. The best\nmove wins.", 12.5, SOFT)
    s.save("network", "What goes into the network and what comes out")


def training_loop():
    s = Svg(760, 330)
    s.text(20, 26, "1. Imitation (once)", 13.5, weight=600)
    s.box(20, 44, 166, 66, "Games of a teacher", "and your own replays", "#fdf1ea", "#eeb692", 13.5)
    s.box(254, 44, 166, 66, "First network", "plays like the teacher", size=13.5)
    s.arrow([(186, 77), (250, 77)])
    s.text(20, 158, "2. Then round and round", 13.5, weight=600)
    s.box(254, 176, 166, 66, "Best network", "the current version", size=13.5)
    s.arrow([(337, 110), (337, 172)])
    s.box(20, 176, 166, 66, "Self-play", "against itself, old versions\nand search AIs", "#eef8f5", "#8fd0bf", 13.5)
    s.arrow([(254, 200), (190, 200)])
    s.box(20, 272, 166, 44, "Store of positions", "", "#ffffff", "#aab3bf", 13.5)
    s.arrow([(103, 242), (103, 268)])
    s.box(300, 272, 174, 44, "Learning", "", "#eef8f5", "#8fd0bf", 13.5)
    s.arrow([(186, 294), (296, 294)])
    s.box(560, 262, 180, 60, "Candidate", "plays the best network", "#ffffff", "#aab3bf", 13.5)
    s.arrow([(474, 294), (556, 294)])
    s.box(560, 176, 180, 60, "Gate", "is it clearly better?", "#fdf1ea", "#eeb692", 13.5)
    s.arrow([(650, 262), (650, 240)])
    s.arrow([(560, 194), (424, 194)], "#00917a")
    s.text(492, 185, "yes: new version", 12.5, anchor="middle")
    s.arrow([(560, 224), (446, 224), (446, 268)], "#8b95a3", 1.4)
    s.text(456, 243, "no: learn on", 12.5, SOFT)
    s.save("training-loop", "The training loop: imitation, self-play, learning, gate")


FIGURES = (program_map, chain_steps, attack_timeline, promotion_tests, beam_search, potential, trigger_colours, bit_layout,
           tspin, tetris_features, patterns, network, training_loop)

if __name__ == "__main__":
    want = [a.replace("-", "_") for a in sys.argv[1:]]
    for f in FIGURES:
        if not want or any(w in f.__name__ for w in want):
            f()
            print(f.__name__.replace("_", "-") + ".svg")
