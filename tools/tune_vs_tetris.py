"""Tuning what the Puyo search AI does against a Tetris player, on matches.

  .venv\\Scripts\\python -m tools.tune_vs_tetris tune --minutes 45      climb from the settings in use
  .venv\\Scripts\\python -m tools.tune_vs_tetris check --games 1024     the result against the settings in use

tune: Puyo Strong with every setting nudged at random and with the opposite nudges plays the same Tetris Strong on the
same pieces; which of the two won says which direction was better (tools/spsa.py). Both searches are small; check with
--full plays at Strong's own size. The result goes to data/vs_tetris_tuned.json; to adopt it, copy it to VS_TETRIS_* and
TETRIS_* in chainbot/ai/search.py. The rules themselves (what is a reason to fire) are not tuned here: those were found
with games in which a coin decided between firing and building on.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chainbot.paths import data_dir  # noqa: E402
from tools.spsa import climb  # noqa: E402

SMALL = dict(width=48, depth=10, futures=4), dict(width=48, depth=6, futures=0)      # Puyo, Tetris
# numbers are evaluation weights (search_core); a nudge multiplies these by exp(+-share) ...
SCALED = {"2": .25, "3": .25, "5": .4, "6": .4, "7": .5, "13": .3, "14": .3, "17": .25, "18": .25, "24": .3, "29": .25,
          "30": .25, "31": .25, "34": .25, "35": .25, "answer": .25}
# ... and adds this much to these
SHIFTED = {"1": .1, "4": 3.0, "8": 25.0, "9": 10.0, "16": 3.0, "36": 6.0, "crowd": 3.0, "grow_ratio": .1, "spare": 9.0,
           "grown": .08}
NOT_NEGATIVE = ("4", "8", "16")
NAMES = [*SCALED, *SHIFTED]


def in_use():
    from chainbot.ai import search as S
    return {**{str(i): float(v) for i, v in {**S.VS_TETRIS_WEIGHTS, **S.VS_TETRIS_TUNED}.items()},
            "crowd": S.VS_TETRIS_PRESET["crowd"], "grow_ratio": S.VS_TETRIS_PRESET["grow_ratio"],
            "answer": S.TETRIS_ANSWER_PER_PIECE, "spare": S.TETRIS_SPARE, "grown": S.TETRIS_GROWN}


def move(base, x):
    """The settings at a point of the climb."""
    out = {n: base[n] * math.exp(share * v) for (n, share), v in zip(SCALED.items(), x)}
    for (n, step), v in zip(SHIFTED.items(), x[len(SCALED):]):
        out[n] = base[n] + step * float(v)
        if n in NOT_NEGATIVE:
            out[n] = max(0.0, out[n])
    return out


def game(job):
    """1 / 0.5 / 0 for Puyo Strong with these settings in one match against Tetris Strong."""
    s, seed, (puyo, tetris) = job
    from dataclasses import replace
    from chainbot.ai import search as S
    from chainbot.engine import Match
    from chainbot.tetris import search as T
    S.THREADS = T.THREADS = 1
    S.VS_TETRIS_WEIGHTS, S.VS_TETRIS_TUNED = {int(k): v for k, v in s.items() if k.isdigit()}, {}
    S.VS_TETRIS_PRESET = dict(S.VS_TETRIS_PRESET, crowd=round(s["crowd"]), grow_ratio=s["grow_ratio"])
    S.TETRIS_ANSWER_PER_PIECE, S.TETRIS_SPARE, S.TETRIS_GROWN = s["answer"], s["spare"], s["grown"]
    ais = {"puyo": S.SearchAI(replace(S.PRESETS["strong"], think_ms=10 ** 7, **puyo), seed=2 * seed),
           "tetris": T.TetrisSearchAI(replace(T.PRESETS["strong"], think_ms=10 ** 7, **tetris), seed=2 * seed + 1)}
    kinds = ["puyo", "tetris"] if seed % 2 else ["tetris", "puyo"]
    m = Match(kinds=kinds, seed=seed)
    m.max_frames = 60 * 60 * 8
    while True:
        i = m.advance()
        if i is None:
            break
        ai = ais[kinds[i]]
        d = ai.decide(m.observe(i))
        if kinds[i] == "puyo":
            m.apply_move(i, d.x, d.rot)
        else:
            m.apply_tmove(i, d.move, ai.delay_frames)
    return 0.5 if m.winner not in (0, 1) else float(kinds[m.winner] == "puyo")


class Duel:
    """Two points of the climb on the same game (climb's `duel`)."""

    def __init__(self, base):
        self.base = base

    def __call__(self, job):
        plus, minus, seed = job
        return game((move(self.base, plus), seed, SMALL)) - game((move(self.base, minus), seed, SMALL))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "check"])
    ap.add_argument("--minutes", type=float, default=45.0)
    ap.add_argument("--games", type=int, default=1024)
    ap.add_argument("--full", action="store_true", help="check at Strong's own search size")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    from chainbot.ai.search import warmup
    from chainbot.tetris.search import warmup as warmup_tetris
    warmup()                                       # compile once, not in every worker
    warmup_tetris()
    base, result = in_use(), data_dir() / "vs_tetris_tuned.json"
    with ProcessPoolExecutor(a.workers) as ex:
        if a.cmd == "tune":
            def save(x, games):
                result.write_text(json.dumps(dict(settings=move(base, x), pairs=games), indent=1))
            climb(ex, Duel(base), NAMES, a.minutes, save, seed=a.seed)
            print("->", result)
        else:
            tuned, t = json.loads(result.read_text())["settings"], time.time()
            size = ({}, {}) if a.full else SMALL
            jobs = [(s, 55_000 + (a.seed or 0) + g, size) for g in range(a.games) for s in (tuned, base)]
            y = np.array(list(ex.map(game, jobs, chunksize=2))).reshape(-1, 2)
            gain = y[:, 0] - y[:, 1]
            print(f"against Tetris Strong: tuned {100 * y[:, 0].mean():.1f}%, in use {100 * y[:, 1].mean():.1f}%, difference "
                  f"{100 * gain.mean():+.1f} +-{100 * gain.std() / math.sqrt(a.games):.1f} over {a.games} games each "
                  f"[{time.time() - t:.0f} s]")


if __name__ == "__main__":
    main()
