"""Difficulty as a number: the AI levels blended into one continuous scale.

The named levels of a game (Beginner ... Maximum) are points on a line; everything between two of them is a blend of
their settings: the numbers move over gradually (search size, slips, misjudgement, reaction time, Puyo's evaluation
weights), the choice of Tetris's evaluation weights changes half-way. ``Scale`` then spaces the line so that every step
of difficulty is about the same gain in strength.

Some settings only come in whole numbers, and one more can be worth more than a whole step (Tetris: hold and a second
piece of lookahead together about 800 rating points, the first sampled future about 450). Between two of them the AI
uses the higher one for a share of its moves (``Preset.dither``) that grows with the difficulty. Rules that are on
or off (hold, judging the opponent's answer before firing) are mixed in the same way.
"""
from __future__ import annotations

import math
from dataclasses import fields, replace

RATIO = {"width", "think_ms", "resp_width"}      # sizes: half-way between 16 and 64 is 32
DITHER = {"lookahead", "depth", "futures", "extend", "use_hold",                      # whole numbers and
          "counter", "kill", "verify", "garbage_sim", "tetris_defence"}                # rules used on a share of the moves


def blend(a, b, f):
    """The preset a share ``f`` (0-1) of the way from preset ``a`` to preset ``b``.

    Depth 3 to 5, a tenth of the way: depth 3 and the dither entry ("depth", 4, 0.2), so 4 plies on 20% of the moves."""
    out, dither = {}, []
    for fd in fields(a):
        x, y = getattr(a, fd.name), getattr(b, fd.name)
        if x == y:
            continue
        if fd.name in DITHER:
            v = float(x) + (float(y) - float(x)) * f
            low, share = math.floor(v), v - math.floor(v)
            kind = type(x)
            out[fd.name] = kind(low)
            if share > 1e-9:
                dither.append((fd.name, kind(low + 1), share))
            continue
        if fd.name == "fire_score" and not (x and y):    # 0 is not a small score but "judge when to fire"
            if f > 1e-9:
                dither.append((fd.name, y, f))
            continue
        if isinstance(x, (bool, str, tuple, dict)):
            v = x if f < 0.5 else y
        elif fd.name in RATIO and x > 0 and y > 0:
            v = x * (y / x) ** f
        else:
            v = x + (y - x) * f
        out[fd.name] = int(round(v)) if isinstance(x, int) and not isinstance(x, bool) else v
    return replace(a, dither=tuple(dither), **out)


def this_move(p, rng):
    """The settings a preset uses for one move: some levels think further ahead only on a share of them."""
    if not p.dither:
        return p
    r = rng.random()
    return replace(p, **{name: high for name, high, share in p.dither if r < share})


LOWEST, HIGHEST = 1.0, 10.0


class Scale:
    """Difficulty 1-10 for one game.

    presets: the game's named presets. ladder: the keys of the levels on the line, weakest first (level k is at
    position k). knots: (difficulty, position) pairs, straight lines between them, measured so that equal steps of
    difficulty are equal steps of rating. styles: the keys of the playing styles that can be had at any difficulty;
    restyle(level, style) returns the settings a style preset changes on a level preset. step: the rating points
    of one whole difficulty. hard: the rating of the Hard level; when Hard gets stronger this goes up with it, so that
    a neural bot which did not change keeps its rating."""

    def __init__(self, presets, ladder, knots, styles, restyle, step, hard):
        self.presets = presets
        self.ladder = ladder
        self.knots = knots
        self.styles = styles
        self.restyle = restyle
        self.step = step
        self.hard = hard

    def at(self, level, style=""):
        """The preset of a difficulty, optionally in a playing style."""
        level = clamp(level)
        pos = _line(level, self.knots)
        k = min(int(pos), len(self.ladder) - 2)
        p = blend(self.presets[self.ladder[k]], self.presets[self.ladder[k + 1]], pos - k)
        key, label, about = f"{level:g}", f"level {level:g}", f"Difficulty {level:g} of 10."
        if style:
            s = self.presets[style]
            p = replace(p, **self.restyle(p, s))
            key, label, about = f"{style}:{key}", f"{s.label}, {label}", f"{s.about} {about}"
        return replace(p, key=key, label=label, about=about)

    def number(self, key):
        """The difficulty (to a tenth) that a named level stands at."""
        return round(_line(self.ladder.index(key), [(pos, level) for level, pos in self.knots]), 1)

    def rating(self, key):
        """The rating of a named level, on the scale neural bots are rated on."""
        return self.hard + self.step * (self.number(key) - self.number("hard"))

    def split(self, arg):
        """'6.5' -> ('', 6.5), 'aggressive:4' -> ('aggressive', 4.0); named levels and bare styles give the
        difficulty they correspond to; None for anything else (the Cheater, an unknown name)."""
        if arg in self.ladder:
            return "", self.number(arg)
        if arg in self.styles:
            return arg, self.number("strong")             # the styles are built on Strong's search
        style, _, num = arg.rpartition(":")
        try:
            level = float(num)
        except ValueError:
            return None
        if not math.isfinite(level) or (style and style not in self.styles):
            return None
        return style, clamp(level)

    def find(self, arg):
        """The preset for the second part of a player spec: a named preset or a difficulty; None if neither."""
        if arg in self.presets:
            return self.presets[arg]
        got = self.split(arg)
        return None if got is None else self.at(got[1], got[0])


def clamp(level):
    return round(min(max(float(level), LOWEST), HIGHEST), 2)


def _line(x, points):
    """Straight lines through (x, y) points sorted by x."""
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            break
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def fit_rating(results, ratings):
    """The rating under which results against rated opponents are most likely (Elo: 400 points are 10 to 1).

    results: {opponent: dict(w=points won, n=games)}, ratings: {opponent: rating}. A quarter of a drawn game against
    each opponent keeps an all-won or all-lost record finite. (Averaging the rating each score alone would give reads
    strong players 150-200 points low: a clean sweep only says "at least this much".)"""
    lo, hi = 0.0, 4000.0
    for _ in range(40):
        r = (lo + hi) / 2
        won = sum(x["w"] + 0.125 - (x["n"] + 0.25) / (1 + 10 ** ((ratings[k] - r) / 400)) for k, x in results.items())
        lo, hi = (r, hi) if won > 0 else (lo, r)
    return max(1.0, lo)
