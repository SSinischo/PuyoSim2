"""Headless benchmarks: match two AIs (Puyo or falling-block, in any combination), or measure one AI's
solo play. Games run in parallel on every core; each pair sequence is played from both sides.

Examples (from the project folder):
  .venv\\Scripts\\python -m tools.benchmark --a search:strong --b search:normal --games 20
  .venv\\Scripts\\python -m tools.benchmark --a tsearch:strong --b search:strong --games 64
  .venv\\Scripts\\python -m tools.benchmark --a tsearch:tspin --b tsearch:strong --games 64
  .venv\\Scripts\\python -m tools.benchmark --solo search:builder --games 5
  .venv\\Scripts\\python -m tools.benchmark --solo tsearch:strong --games 8 --seconds 120
  .venv\\Scripts\\python -m tools.benchmark --a bot:<bot id> --b search:easy --games 30
  .venv\\Scripts\\python -m tools.benchmark --ladder            (every Puyo preset against the next one)
  .venv\\Scripts\\python -m tools.benchmark --tladder           (every Tetris level against the next one)
  .venv\\Scripts\\python -m tools.benchmark --steps tsearch --games 128   (difficulty 2 against 1 ... 10 against 9)
  .venv\\Scripts\\python -m tools.benchmark --first-chain search:strong --games 64
  .venv\\Scripts\\python -m tools.benchmark --a search:max --b search:strong --games 32 --threads 8
                                                              (8 threads per search, as in the app)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chainbot.ai import search  # noqa: E402
from chainbot.ai.search import PRESET_ORDER  # noqa: E402
from chainbot.engine import Match  # noqa: E402
from chainbot.nn.store import BotStore  # noqa: E402
from chainbot.rules import Rules  # noqa: E402
from chainbot.session import make_agent  # noqa: E402
from chainbot.settings import spec_game  # noqa: E402

TETRIS_LEVELS = ["beginner", "easy", "normal", "hard", "strong"]
_THREADS = 1


def _init_worker(threads):
    search.THREADS = threads


def _pool(workers=None):
    """Process pool whose Puyo searches run their sampled futures on _THREADS threads each, as in the app.
    By default, fills the machine: cpu_count // _THREADS games at once."""
    n = workers or max(1, (os.cpu_count() or 1) // _THREADS)
    return ProcessPoolExecutor(max_workers=n, initializer=_init_worker, initargs=(_THREADS,))


def _warm():
    search.warmup()
    from chainbot.tetris import search as tsearch
    tsearch.warmup()


def play(agents, kinds, seed, rules, max_frames):
    m = Match(rules, n_players=len(agents), seed=seed, kinds=kinds)
    m.max_frames = max_frames
    think = [0.0] * len(agents)
    moves = [0] * len(agents)
    while True:
        i = m.advance()
        if i is None:
            break
        obs = m.observe(i)
        t0 = time.perf_counter()
        d = agents[i].decide(obs)
        think[i] += time.perf_counter() - t0
        moves[i] += 1
        if kinds[i] == "tetris":
            delay = getattr(agents[i], "delay_frames", 0)
            if (getattr(d, "extra", None) or {}).get("fast"):     # as in the app (AIController)
                delay = min(delay, getattr(agents[i], "fast_delay_frames", delay))
            m.apply_tmove(i, d.move, delay)
        else:
            m.apply_move(i, d.x, d.rot)
    return m, think, moves


def _side_stats(p):
    if p.kind == "tetris":
        return dict(chain=p.max_chain, lines=p.lines, tspins=p.tspins, tetrises=p.tetrises, pcs=p.pcs,
                    attack=sum(p.chains), sent=p.sent)
    return dict(chain=p.max_chain, sent=p.sent)


def agent_for(spec, store, game):
    """make_agent, plus options after '@' for Tetris AIs, comma-separated: an opener choice (tsearch:strong@none,
    tsearch:hard@TKI, bot:<id>@any; see openbook.Follow) or "nobuild" (no rule-based 4-wide building)."""
    from dataclasses import replace
    base, _, opts = spec.partition("@")
    ag = make_agent(base, store, game=game)
    for opt in filter(None, opts.split(",")):
        if opt == "nobuild" and hasattr(ag, "preset"):
            ag.preset = replace(ag.preset, builder="")
        elif hasattr(ag, "set_opener"):
            ag.set_opener(opt)
    return ag


def _game(args):
    spec_a, spec_b, seed, swap, colors, max_frames = args
    _warm()
    store = BotStore()
    ka, kb = spec_game(spec_a.partition("@")[0], store) or "puyo", spec_game(spec_b.partition("@")[0], store) or "puyo"
    agents = [agent_for(spec_a, store, ka), agent_for(spec_b, store, kb)]
    kinds = [ka, kb]
    if swap:
        agents.reverse()
        kinds.reverse()
    m, th, mv = play(agents, kinds, seed, Rules(colors=colors), max_frames)
    w = m.winner
    if w in (0, 1) and swap:
        w = 1 - w
    sides = [None, None]
    for side in (0, 1):
        real = 1 - side if swap else side
        sides[real] = dict(think=th[side], moves=mv[side], **_side_stats(m.players[side]))
    return w, m.frame, sides


def versus(spec_a, spec_b, games, colors=4, seed0=1000, quiet=False, workers=None):
    """Paired games: each seed is played with A on either side."""
    t0 = time.time()
    jobs = [(spec_a, spec_b, seed0 + g // 2, g % 2 == 1, colors, 60 * 60 * 12) for g in range(games)]
    wins = [0, 0, 0]
    tot = [dict(), dict()]
    with _pool(workers) as ex:
        for k, (w, frames, sides) in enumerate(ex.map(_game, jobs)):
            wins[w if w in (0, 1) else 2] += 1
            for i in (0, 1):
                for key, v in sides[i].items():
                    tot[i][key] = tot[i].get(key, 0) + v
            if not quiet:
                print(f"  game {k + 1}/{games}: {'A' if w == 0 else 'B' if w == 1 else 'draw'}  ({frames // 60}s)",
                      flush=True)
    n = max(1, games)
    print(f"A = {spec_a}   B = {spec_b}")
    print(f"A wins {wins[0]}  B wins {wins[1]}  draws {wins[2]}   (A score {100 * (wins[0] + 0.5 * wins[2]) / n:.0f}%)")
    for k, name in enumerate("AB"):
        t = tot[k]
        extra = ""
        if "lines" in t:
            extra = (f", {t['lines'] / n:.0f} lines, {t['attack'] / n:.0f} attack, {t['tspins'] / n:.1f} T-spins, "
                     f"{t['tetrises'] / n:.1f} Tetrises, {t['pcs'] / n:.2f} PCs")
        print(f"  {name}: avg best chain/combo {t.get('chain', 0) / n:.1f}{extra}, "
              f"{1000 * t.get('think', 0) / max(1, t.get('moves', 1)):.1f} ms/move")
    print(f"{time.time() - t0:.0f}s total")
    return wins


def _solo_game(args):
    spec, seed, colors, seconds = args
    _warm()
    store = BotStore()
    k = spec_game(spec, store) or "puyo"
    m, th, mv = play([make_agent(spec, store, game=k)], [k], seed, Rules(colors=colors), 60 * seconds)
    return m.players[0], th[0], mv[0], m.frame / 60


def solo(spec, games, colors, seconds):
    t0 = time.time()
    with _pool() as ex:
        res = list(ex.map(_solo_game, [(spec, 500 + g, colors, seconds) for g in range(games)]))
    n = max(1, games)
    for g, (p, *_) in enumerate(res):
        if p.kind == "tetris":
            print(f"  game {g + 1}: {p.moves} pieces, {p.lines} lines, attack {sum(p.chains)} "
                  f"({sum(p.chains) / max(1, p.lines):.2f}/line), {p.tspins} T-spins, {p.tetrises} Tetrises, "
                  f"{p.pcs} PCs, best combo {p.max_chain}, {'alive' if p.alive else 'topped out'}")
        else:
            print(f"  game {g + 1}: score {p.score:,}, chains fired {p.chains}", flush=True)
    think = sum(r[1] for r in res)
    moves = sum(r[2] for r in res)
    if res and res[0][0].kind == "tetris":
        att = sum(sum(r[0].chains) for r in res)
        pcs = sum(r[0].moves for r in res)
        print(f"{spec}: {pcs / max(1, sum(r[3] for r in res)):.2f} pieces/s, {att / max(1, pcs):.3f} attack per piece, "
              f"{att / max(1, sum(r[0].lines for r in res)):.2f} per line, "
              f"{sum(not r[0].alive for r in res)} topped out, {1000 * think / max(1, moves):.1f} ms/piece "
              f"({time.time() - t0:.0f}s total)")
    else:
        print(f"{spec}: avg best chain {sum(r[0].max_chain for r in res) / n:.1f}, avg score "
              f"{sum(r[0].score for r in res) / n:,.0f} in {seconds}s of game time, "
              f"{1000 * think / max(1, moves):.1f} ms/move  ({time.time() - t0:.0f}s total)")


def _first_chain(args):
    """One solo game up to the AI's first chain of two or more: (chain, score, move number, forms)."""
    spec, seed, colors = args
    from chainbot.ai import forms
    search.warmup()
    agent = make_agent(spec, BotStore())
    m = Match(Rules(colors=colors), n_players=1, seed=seed)
    m.max_frames = 60 * 600
    moves = 0
    while moves < 70:
        i = m.advance()
        if i is None:
            break
        obs = m.observe(i)
        d = agent.decide(obs)
        moves += 1
        names = forms.detect(obs.board)
        m.apply_move(i, d.x, d.rot)
        if d.chain >= 2 and d.intent in ("fire", "survive", "kill", "counter"):
            return d.chain, d.score, moves, names
    return 0, 0, moves, []


def first_chain(spec, games, colors):
    """How big the first main chain is, and which forms are on the board when it fires."""
    t0 = time.time()
    with _pool() as ex:
        res = list(ex.map(_first_chain, [(spec, 900 + g, colors) for g in range(games)]))
    n = max(1, games)
    print(f"{spec}: first main chain {sum(r[0] for r in res) / n:.2f} links, {sum(r[1] for r in res) / n:,.0f} points, "
          f"fired at move {sum(r[2] for r in res) / n:.0f}  ({games} games, {time.time() - t0:.0f}s)")
    print("  forms on the board when it fires: " + ", ".join(
        f"{name} {100 * sum(name in r[3] for r in res) // n}%" for name in ("GTR", "stairs", "sandwich")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first-chain", metavar="SPEC", help="size of one AI's first main chain in solo play, "
                                                          "and the forms it used (runs games in parallel)")
    ap.add_argument("--a", default="search:strong", help="search:<level>, tsearch:<level> (a preset or a difficulty) or bot:<id>")
    ap.add_argument("--b", default="search:normal")
    ap.add_argument("--solo", help="measure solo play of one AI instead of a match")
    ap.add_argument("--ladder", action="store_true", help="play every Puyo search preset against the next weaker one")
    ap.add_argument("--tladder", action="store_true", help="play every Tetris level against the next weaker one")
    ap.add_argument("--steps", choices=("search", "tsearch"), help="play every whole difficulty against the one below")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seconds", type=int, default=180, help="game time per solo run")
    ap.add_argument("--colors", type=int, default=4)
    ap.add_argument("--workers", type=int, default=None, help="games at once (default: cores // threads)")
    ap.add_argument("--threads", type=int, default=1,
                    help="threads per Puyo search for its sampled futures, as in the app (which uses up to 8); "
                         "thinking-time limits then cover as much search as in live play")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    global _THREADS
    _THREADS = max(1, args.threads)
    _warm()
    if args.first_chain:
        first_chain(args.first_chain, args.games, args.colors)
    elif args.solo:
        solo(args.solo, args.games, args.colors, args.seconds)
    elif args.ladder:
        for lo, hi in zip(PRESET_ORDER, PRESET_ORDER[1:]):
            versus(f"search:{hi}", f"search:{lo}", args.games, args.colors, quiet=True, workers=args.workers)
            print()
    elif args.steps:                                       # is every step of the difficulty scale about as big?
        for k in range(1, 10):
            versus(f"{args.steps}:{k + 1}", f"{args.steps}:{k}", args.games, args.colors, quiet=True,
                   workers=args.workers)
            print()
    elif args.tladder:
        for lo, hi in zip(TETRIS_LEVELS, TETRIS_LEVELS[1:]):
            versus(f"tsearch:{hi}", f"tsearch:{lo}", args.games, args.colors, quiet=True, workers=args.workers)
            print()
    else:
        versus(args.a, args.b, args.games, args.colors, quiet=args.quiet, workers=args.workers)


if __name__ == "__main__":
    main()
