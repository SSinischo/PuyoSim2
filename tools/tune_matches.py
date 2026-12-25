"""Tuning the search AIs on matches: every number they judge and decide by, all at once.

  .venv\\Scripts\\python -m tools.tune_matches tune puyo --minutes 45            Puyo AIs against a Puyo player
  .venv\\Scripts\\python -m tools.tune_matches tune puyo tetris --minutes 45     ... and against a Tetris player
  .venv\\Scripts\\python -m tools.tune_matches tune tetris --minutes 45          Tetris AIs against a Tetris player
  .venv\\Scripts\\python -m tools.tune_matches tune tetris puyo --minutes 45     ... and against a Puyo player
  .venv\\Scripts\\python -m tools.tune_matches check puyo --games 1024           the result against the settings in use

tune: Strong with every setting nudged at random meets Strong with the opposite nudges; against the other game both
meet the same opponent on the same pieces. The one that does better says which direction was better (tools/spsa.py).
The searches are small; check with --full plays at Strong's own size. A result only counts once check confirms it on
new games. It goes to data/tuned_<player>_vs_<opponent>.json; where each setting lives in the code is written below.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chainbot.paths import data_dir  # noqa: E402
from tools.benchmark import play  # noqa: E402
from tools.spsa import climb, paired_score  # noqa: E402

SMALL = dict(puyo=dict(width=48, depth=10, futures=4),
             tetris=dict(width=48, depth=6, futures=0, book="off", variety=0.0))      # (the book hides the judgement)
FULL = dict(puyo={}, tetris={})


def times(share):
    """A nudge multiplies the setting by exp(+-share)."""
    return lambda now, v: now * math.exp(share * v)


def plus(step, low=-math.inf):
    """A nudge adds this much, for settings near 0 or of either sign."""
    return lambda now, v: max(low, now + step * v)


# Evaluation weights of the Puyo AI by their number (search_core.default_weights) and the rules for firing
PUYO = {**{k: times(.25) for k in ("2", "3", "7", "8", "9", "13", "14", "17", "18", "24", "29", "30", "31", "34", "35")},
        "5": times(.4), "6": times(.4), "1": plus(.1), "4": plus(2.0, 0), "16": plus(2.0, 0), "36": plus(6.0)}
RULES = {"KILL_GROWN": plus(.08), "KILL_AHEAD": plus(.12), "FIRE_AHEAD": plus(.08), "FULL_GROWN": plus(.1),
         "WAIT_GAIN": plus(.12), "READY": plus(.15, 0)}
NUDGES = {
    # VS_PUYO_TUNED and the constants of these names in chainbot/ai/search.py
    ("puyo", "puyo"): {**PUYO, **RULES, "grow_ratio": plus(.06), "crowd": plus(3.0)},
    # VS_TETRIS_* and TETRIS_* in chainbot/ai/search.py
    ("puyo", "tetris"): {**PUYO, "8": plus(25.0, 0), "9": plus(10.0), "TETRIS_ANSWER_PER_PIECE": times(.25),
                         "TETRIS_SPARE": plus(9.0), "TETRIS_GROWN": plus(.08), "grow_ratio": plus(.1), "crowd": plus(3.0)},
    # TUNED in chainbot/tetris/search.py; the wells in mirrored pairs
    ("tetris", "tetris"): {**{k: times(.25) for k in (
        "height", "top_half", "top_quarter", "bumpiness", "bumpiness_sq", "row_transitions", "cavity", "overhang", "covered",
        "well_depth", "back_to_back", "tslot1", "tslot2", "tslot3", "jeopardy", "clear1", "clear2", "clear3", "clear4",
        "tspin1", "tspin2", "tspin3", "mini1", "mini2", "b2b_clear", "combo_garbage", "wasted_t", "garbage_cancel",
        "softdrop", "softdrop_base", "combo_keep", "perfect_clear", "centre", "centre_top", "rise")},
        "cavity_sq": plus(2.0), "overhang_sq": plus(1.5), "covered_sq": plus(.8), "attack": plus(15.0),
        "tst_shape": plus(25.0), "input": plus(4.0), **{f"well_col{c} well_col{9 - c}": plus(15.0) for c in range(5)}},
}
NUDGES["tetris", "puyo"] = NUDGES["tetris", "tetris"]                              # VS_PUYO


def in_use(player, opponent):
    """The settings Strong uses against this opponent now."""
    if player == "tetris":
        from chainbot.tetris.search import PRESETS, WEIGHT_NAMES, weight_vector
        p = PRESETS["strong"]
        return dict(zip(WEIGHT_NAMES, (float(v) for v in weight_vector(p.weights, p.style, p.tuned, opponent == "puyo"))))
    from chainbot.ai import search as S
    p, w = S.PRESETS["strong"], {**dict(enumerate(S.PRESETS["strong"].weights())), **S.VS_PUYO_TUNED}
    if opponent == "tetris":
        p = replace(p, **S.VS_TETRIS_PRESET)
        w = {**S.VS_TETRIS_WEIGHTS, **S.VS_TETRIS_TUNED}
    return {n: float(w[int(n)] if n.isdigit() else getattr(p if hasattr(p, n) else S, n)) for n in NUDGES[player, opponent]}


def at(player, opponent, now, x):
    """The settings at a point of the climb."""
    out = dict(now)
    for (names, nudge), v in zip(NUDGES[player, opponent].items(), x):
        out.update({n: nudge(now[n], float(v)) for n in names.split()})
    return out


class PuyoPlayer:
    """Puyo Strong with settings of its own. The module gets them before every move, because the opponent may be another
    one in the same process."""

    def __init__(self, opponent, settings, size, seed):
        from chainbot.ai import search as S
        p = replace(S.PRESETS["strong"], think_ms=10 ** 7, **size)
        numbers = {int(n): v for n, v in settings.items() if n.isdigit()}
        self.values = {n: v for n, v in settings.items() if n.isupper()}
        rules = {n: round(v) if isinstance(getattr(p, n), int) else v for n, v in settings.items() if hasattr(p, n)}
        if opponent == "tetris":
            self.values.update(VS_TETRIS_WEIGHTS=numbers, VS_TETRIS_TUNED={}, VS_TETRIS_PRESET={**S.VS_TETRIS_PRESET, **rules})
        else:
            self.values["VS_PUYO_TUNED"], p = numbers, replace(p, **rules)
        self.ai = S.SearchAI(p, seed=seed)

    def decide(self, obs):
        from chainbot.ai import search as S
        vars(S).update(self.values)
        return self.ai.decide(obs)


def ai(player, opponent, settings, size, seed):
    if player == "puyo":
        return PuyoPlayer(opponent, settings, size["puyo"], seed)
    from chainbot.tetris import search as T
    return T.TetrisSearchAI(replace(T.PRESETS["strong"], think_ms=10 ** 7, **size["tetris"]), seed=seed, weights=settings)


def game(job):
    """1 / 0.5 / 0 for a player with these settings in one match. rival: the opponent's settings."""
    player, opponent, settings, rival, seed, swap, size = job
    from chainbot.ai import search as S
    from chainbot.tetris import search as T
    S.THREADS = T.THREADS = 1
    kinds = [player, opponent]
    # a random seed stays with its side: if each AI kept its own, the game with sides swapped would be the first mirrored
    ais = [ai(player, opponent, settings, size, 2 * seed + swap), ai(opponent, player, rival, size, 2 * seed + 1 - swap)]
    if swap:
        kinds.reverse(), ais.reverse()
    m = play(ais, kinds, seed, None, 60 * 60 * 8)[0]
    return 0.5 if m.winner not in (0, 1) else float((m.winner == 0) != swap)


class Duel:
    """By how much one point of the climb did better than another (climb's `duel`)."""

    def __init__(self, player, opponent):
        self.names, self.now, self.rival = (player, opponent), in_use(player, opponent), in_use(opponent, player)

    def __call__(self, job):
        plus, minus, seed = job
        a, b = (at(*self.names, self.now, x) for x in (plus, minus))
        if self.names[0] == self.names[1]:
            return 2 * game((*self.names, a, b, seed, seed % 2, SMALL)) - 1
        a, b = (game((*self.names, s, self.rival, seed, seed % 2, SMALL)) for s in (a, b))
        return a - b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "check"])
    ap.add_argument("player", choices=["puyo", "tetris"], help="whose settings")
    ap.add_argument("opponent", nargs="?", choices=["puyo", "tetris"], help="default: another player of the same game")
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
    names = (a.player, a.opponent or a.player)
    now, result = in_use(*names), data_dir() / f"tuned_{names[0]}_vs_{names[1]}.json"
    with ProcessPoolExecutor(a.workers) as ex:
        if a.cmd == "tune":
            def save(x, games):
                result.write_text(json.dumps(dict(settings=at(*names, now, x), x=list(x), pairs=games), indent=1))
            climb(ex, Duel(*names), list(NUDGES[names]), a.minutes, save, batch=560 if names[0] == names[1] else 280,
                  seed=a.seed)
            print("->", result)
            return
        tuned, t = json.loads(result.read_text())["settings"], time.time()
        size, seed0 = FULL if a.full else SMALL, 77_000 + (a.seed or 0)
        if names[0] == names[1]:
            jobs = [(*names, tuned, now, seed0 + g // 2, g % 2, size) for g in range(a.games)]
            score, error = paired_score(list(ex.map(game, jobs, chunksize=2)))
            print(f"tuned settings against the ones in use: {score:.1f}% +-{error:.1f} of {a.games} games [{time.time() - t:.0f} s]")
        else:
            rival = in_use(*names[::-1])
            jobs = [(*names, s, rival, seed0 + g, g % 2, size) for g in range(a.games) for s in (tuned, now)]
            y = np.array(list(ex.map(game, jobs, chunksize=2))).reshape(-1, 2)
            gain = y[:, 0] - y[:, 1]
            print(f"{names[0]} against {names[1]}: tuned {100 * y[:, 0].mean():.1f}%, in use {100 * y[:, 1].mean():.1f}%, difference "
                  f"{100 * gain.mean():+.1f} +-{100 * gain.std() / math.sqrt(a.games):.1f} over {a.games} games each "
                  f"[{time.time() - t:.0f} s]")


if __name__ == "__main__":
    main()
