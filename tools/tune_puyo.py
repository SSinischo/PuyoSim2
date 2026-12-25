"""Tuning the Puyo search AI's building evaluation by simulation.

  .venv\\Scripts\\python -m tools.tune_puyo tune --minutes 30     evolve the weights (from the ones in use)
  .venv\\Scripts\\python -m tools.tune_puyo check --games 128     the result against the weights in use, head to head

tune: a player builds alone, with a small search, and is scored by the biggest chain it could fire after 24 and
after 30 seconds, when Strong AIs fire (on a logarithmic scale). Building alone is far less noisy than a match,
and the owner of the biggest chain wins nine games in ten between search AIs. A result only counts once check
confirms it: alone nobody sends garbage. The best weights go to data/puyo_tuned_weights.json; to adopt them, copy
them to search_core.TUNED.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chainbot.paths import data_dir  # noqa: E402
from tools.evolve import evolve  # noqa: E402

SMALL = dict(width=24, depth=9, futures=3)
MARKS = (60 * 24, 60 * 30)           # frames at which the biggest chain is taken
# weight index: (scale on a logarithm, None) or (None, step)
SCALE = {1: (None, 0.10), 2: (0.5, None), 3: (0.8, None), 4: (0.5, None), 5: (0.6, None), 7: (0.6, None),
         8: (0.6, None), 9: (None, 6.0), 13: (0.7, None), 14: (None, 0.12), 16: (None, 2.0), 17: (0.35, None),
         24: (0.5, None), 29: (None, 40.0), 30: (None, 40.0), 31: (None, 12.0), 32: (None, 0.4), 33: (None, 0.06),
         34: (None, 12.0), 35: (0.5, None), 36: (None, 15.0)}
LIMITS = {1: (0.2, 1.0), 14: (0.0, 9.0), 16: (0.0, 20.0), 31: (0.0, 1e9), 32: (0.0, 1.0), 33: (0.0, 1e9)}


def move(base, x):
    w = np.array(base, dtype=float)
    for (i, (lg, step)), v in zip(SCALE.items(), x):
        w[i] = base[i] * math.exp(lg * v) if lg else base[i] + step * v
        if i in LIMITS:
            w[i] = min(max(w[i], LIMITS[i][0]), LIMITS[i][1])
    return w


def build_alone(job):
    """The score of one building game (see the module notes)."""
    w, seed = job
    from chainbot.ai import search as S
    from chainbot.engine import Match
    S.THREADS = 1
    p = replace(S.PRESETS["strong"], grow_ratio=0.0, crowd=99, kill=False, think_ms=10 ** 7, **SMALL)
    ai = S.SearchAI(p, seed=seed, weights=w)
    m = Match(n_players=1, seed=seed, kinds=["puyo"])
    best, at = 0, [0, 0]
    while True:
        i = m.advance()
        if i is None or m.frame > MARKS[1]:
            break
        s = ai.start(m.observe(i))
        while s.step():
            pass
        d = s.best()
        best = max(best, int(s.vis.fire.max()))
        if m.frame <= MARKS[0]:
            at[0] = best
        at[1] = best
        if d.chain >= 2 and d.intent != "build":
            break
        m.apply_move(i, d.x, d.rot)
    return 0.5 * sum(math.log2(1 + v / 70.0) for v in (at[0], max(at)))


def versus(job):
    """1 / 0.5 / 0 for the first weights in one match between two Strong AIs."""
    wa, wb, seed, swap = job
    from chainbot.ai import search as S
    from chainbot.engine import Match
    S.THREADS = 1
    p = replace(S.PRESETS["strong"], think_ms=10 ** 7)
    # the random seed stays with the side: if each AI kept its own, the second game would be the first one mirrored
    ais = [S.SearchAI(p, seed=2 * seed + swap, weights=wa), S.SearchAI(p, seed=2 * seed + 1 - swap, weights=wb)]
    if swap:
        ais.reverse()
    m = Match(seed=seed)
    m.max_frames = 60 * 60 * 6
    while True:
        i = m.advance()
        if i is None:
            break
        d = ais[i].decide(m.observe(i))
        m.apply_move(i, d.x, d.rot)
    return 0.5 if m.winner not in (0, 1) else float((m.winner == 0) != swap)


def result_path():
    return data_dir() / "puyo_tuned_weights.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "check"])
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--games", type=int, default=0, help="per candidate (tune, 48) or in total (check, 128)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    from chainbot.ai.search import PRESETS, warmup
    warmup()                                       # compile once, not in every worker
    start = PRESETS["strong"].weights()
    with ProcessPoolExecutor(a.workers) as ex:
        if a.cmd == "tune":
            def save(w, gen):
                result_path().write_text(json.dumps(dict(weights=[float(v) for v in w], generation=gen)))
            w = evolve(ex, build_alone, lambda x: move(start, x), len(SCALE), start, a.minutes, a.games or 48, save,
                       sigma=0.6, seed=a.seed)
            print("weights:", {i: float(f"{w[i]:.3g}") for i in SCALE}, "->", result_path())
        else:
            w = np.array(json.loads(result_path().read_text())["weights"])
            n = a.games or 128
            r = list(ex.map(versus, [(w, start, 90_000 + g // 2, g % 2 == 1) for g in range(n)]))
            print(f"tuned weights against the ones in use: {np.mean(r) * 100:.1f}% over {n} games "
                  f"(+-{50 / math.sqrt(n):.1f}% standard error)")


if __name__ == "__main__":
    main()
