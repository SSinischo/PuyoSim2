"""Tuning the falling-block (Tetris) search AI's evaluation by simulation.

  .venv\\Scripts\\python -m tools.tune_tetris pace                     pieces/s and attack of every level
  .venv\\Scripts\\python -m tools.tune_tetris tune --hours 3           evolve the evaluation weights
  .venv\\Scripts\\python -m tools.tune_tetris check --games 256        tuned weights against the defaults

tune: a (1+1) evolution strategy. Each generation perturbs a few weights of the champion (multiplicatively,
on a log scale) and plays the challenger against the champion in paired games (each piece sequence from both
sides) at the fact search's width, the search the neural bots and their teachers decide from. A challenger
is accepted only if it scores at least 58% over the first games and 55% over a second, larger round, so a
noisy result is rarely kept. Progress goes to data/tetris_tuning.jsonl; the best weights to
data/tetris_tuned_weights.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chainbot.paths import data_dir  # noqa: E402

TUNABLE = ["height", "top_half", "top_quarter", "bumpiness", "bumpiness_sq", "row_transitions", "cavity", "overhang",
           "covered", "well_depth", "back_to_back", "tslot1", "tslot2", "tslot3", "jeopardy", "clear1", "clear2",
           "clear3", "clear4", "tspin1", "tspin2", "tspin3", "mini1", "mini2", "b2b_clear", "combo_garbage",
           "wasted_t", "garbage_cancel", "softdrop", "softdrop_base", "tst_shape", "attack"]
WIDTH = 48


def _agent(weights, seed, width=WIDTH, delay=16):
    from dataclasses import replace
    from chainbot.tetris.search import TetrisSearchAI, PRESETS
    p = replace(PRESETS["strong"], width=width, style="standard", delay=delay)
    return TetrisSearchAI(p, seed=seed, weights=weights)


def _game(args):
    wa, wb, seed, swap, width = args
    from chainbot.tetris.search import warmup
    from chainbot.engine import Match
    warmup()
    a, b = _agent(wa, seed, width), _agent(wb, seed + 1, width)
    players = [b, a] if swap else [a, b]
    m = Match(kinds=["tetris", "tetris"], seed=seed)
    m.max_frames = 60 * 60 * 6
    while True:
        i = m.advance()
        if i is None:
            break
        m.apply_tmove(i, players[i].decide(m.observe(i)).move, players[i].delay_frames)
    me = 1 if swap else 0
    return 1.0 if m.winner == me else (0.5 if m.winner == -1 else 0.0)


def match(ex, wa, wb, n, seed0, width=WIDTH):
    jobs = [(wa, wb, seed0 + g // 2, g % 2 == 1, width) for g in range(n)]
    return list(ex.map(_game, jobs))


def mutate(w, rng, k=3, sigma=0.35):
    out = dict(w)
    for name in rng.choice(TUNABLE, size=k, replace=False):
        v = float(out.get(name, 0.0))
        if abs(v) < 1e-9:
            out[name] = float(rng.normal(0, 40.0))
        else:
            out[name] = v * float(np.exp(rng.normal(0, sigma)))
    return out


def base_weights():
    from chainbot.tetris.search import DEFAULT_WEIGHTS
    return {k: float(DEFAULT_WEIGHTS[k]) for k in TUNABLE if k in DEFAULT_WEIGHTS}


def tune(hours, games, workers, seed):
    rng = np.random.default_rng(seed)
    out = data_dir() / "tetris_tuned_weights.json"
    log = data_dir() / "tetris_tuning.jsonl"
    champ = base_weights()
    if out.exists():
        champ.update(json.loads(out.read_text())["weights"])
        print("resuming from", out)
    t_end = time.time() + hours * 3600
    gen = 0
    accepted = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        while time.time() < t_end:
            gen += 1
            chal = mutate(champ, rng)
            changed = {k: (round(champ.get(k, 0), 1), round(v, 1)) for k, v in chal.items() if v != champ.get(k)}
            seed0 = int(rng.integers(1, 1 << 30))
            s1 = match(ex, chal, champ, games, seed0)
            sc1 = float(np.mean(s1))
            verdict, sc = "rejected", sc1
            if sc1 >= 0.58:
                s2 = match(ex, chal, champ, 2 * games, seed0 + 100_000)
                sc = float(np.mean(s1 + s2))
                if sc >= 0.55:
                    verdict = "accepted"
                    champ = chal
                    accepted += 1
                    out.write_text(json.dumps(dict(weights=champ, generation=gen, time=time.time()), indent=1))
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(gen=gen, verdict=verdict, score=sc, first=sc1, changed=changed)) + "\n")
            print(f"gen {gen}: {verdict} {sc * 100:.0f}% ({sc1 * 100:.0f}% first) {changed}", flush=True)
    print(f"done: {gen} generations, {accepted} accepted")


def check(games, workers, width):
    path = data_dir() / "tetris_tuned_weights.json"
    tuned = {**base_weights(), **json.loads(path.read_text())["weights"]}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        s = match(ex, tuned, base_weights(), games, 77_000, width)
    print(f"tuned vs default at width {width}: {np.mean(s) * 100:.1f}% over {games} games")


def _pace(args):
    key, delay = args
    from chainbot.tetris.search import TetrisSearchAI, warmup
    from chainbot.engine import Match
    warmup()
    ai = TetrisSearchAI(key, seed=1)
    if delay is not None:
        ai.delay_frames = delay
    pps, app = [], []
    for seed in (11, 12, 13):
        m = Match(kinds=["tetris"], seed=seed)
        m.max_frames = 60 * 150
        while True:
            i = m.advance()
            if i is None or m.players[0].moves >= 250:
                break
            m.apply_tmove(0, ai.decide(m.observe(0)).move, ai.delay_frames)
        p = m.players[0]
        pps.append(p.moves / (m.frame / 60))
        app.append(sum(p.chains) / max(1, p.moves))
    return key, ai.delay_frames, float(np.mean(pps)), float(np.mean(app))


def pace(workers):
    jobs = [(k, None) for k in ("beginner", "easy", "normal", "hard", "strong", "max")] + \
           [("strong", d) for d in (0, 4, 8)] + [("hard", d) for d in (4, 8, 12)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, d, pps, app in ex.map(_pace, jobs):
            print(f"{k:8s} delay {d:3d}: {pps:.2f} pieces/s, {app:.2f} attack/piece, {pps * app * 60:.0f} lines/min",
                  flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "check", "pace"])
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--width", type=int, default=WIDTH)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "tune":
        tune(a.hours, a.games, a.workers, a.seed)
    elif a.cmd == "check":
        check(a.games, a.workers, a.width)
    else:
        pace(a.workers)


if __name__ == "__main__":
    main()
