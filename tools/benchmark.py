"""Headless benchmarks: match two AIs, or measure one AI's solo chain building.

Examples (from the project folder):
  .venv\\Scripts\\python -m tools.benchmark --a search:strong --b search:normal --games 20
  .venv\\Scripts\\python -m tools.benchmark --solo search:builder --games 5
  .venv\\Scripts\\python -m tools.benchmark --a bot:<bot id> --b search:easy --games 30
  .venv\\Scripts\\python -m tools.benchmark --ladder            (every preset against the next one)
  .venv\\Scripts\\python -m tools.benchmark --first-chain search:strong --games 64
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chainbot.ai import search  # noqa: E402
from chainbot.ai.search import PRESET_ORDER  # noqa: E402
from chainbot.engine import Match  # noqa: E402
from chainbot.nn.store import BotStore  # noqa: E402
from chainbot.rules import Rules  # noqa: E402
from chainbot.session import make_agent  # noqa: E402


def play(agents, seed, rules, max_frames):
    m = Match(rules, n_players=len(agents), seed=seed)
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
        m.apply_move(i, d.x, d.rot)
    return m, think, moves


def versus(spec_a, spec_b, games, rules, store, seed0=1000, quiet=False):
    wins = [0, 0, 0]
    chains = [[], []]
    think = [0.0, 0.0]
    moves = [0, 0]
    t0 = time.time()
    for g in range(games):
        agents = [make_agent(spec_a, store), make_agent(spec_b, store)]
        swap = g % 2 == 1                       # alternate sides; both get the same pair sequence anyway
        if swap:
            agents.reverse()
        m, th, mv = play(agents, seed0 + g, rules, 60 * 60 * 12)
        w = m.winner
        if w in (0, 1) and swap:
            w = 1 - w
        wins[w if w in (0, 1) else 2] += 1
        for side in (0, 1):
            real = 1 - side if swap else side
            chains[real].append(m.players[side].max_chain)
            think[real] += th[side]
            moves[real] += mv[side]
        if not quiet:
            print(f"  game {g + 1}/{games}: {'A' if w == 0 else 'B' if w == 1 else 'draw'}  "
                  f"({m.frame // 60}s, best chains {m.players[0].max_chain}/{m.players[1].max_chain})", flush=True)
    n = max(1, games)
    print(f"A = {spec_a}   B = {spec_b}")
    print(f"A wins {wins[0]}  B wins {wins[1]}  draws {wins[2]}   (A score {100 * (wins[0] + 0.5 * wins[2]) / n:.0f}%)")
    for k, name in enumerate("AB"):
        print(f"  {name}: avg best chain {sum(chains[k]) / n:.1f}, {1000 * think[k] / max(1, moves[k]):.1f} ms/move")
    print(f"{time.time() - t0:.0f}s total")
    return wins


def solo(spec, games, rules, store, seconds):
    t0 = time.time()
    best, scores, think, moves = [], [], 0.0, 0
    for g in range(games):
        m, th, mv = play([make_agent(spec, store)], 500 + g, rules, 60 * seconds)
        p = m.players[0]
        best.append(p.max_chain)
        scores.append(p.score)
        think += th[0]
        moves += mv[0]
        print(f"  game {g + 1}: score {p.score:,}, chains fired {p.chains}", flush=True)
    n = max(1, games)
    print(f"{spec}: avg best chain {sum(best) / n:.1f}, avg score {sum(scores) / n:,.0f} in {seconds}s of game time, "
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
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    with ProcessPoolExecutor() as ex:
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
    ap.add_argument("--a", default="search:strong", help="search:<preset> or bot:<id>")
    ap.add_argument("--b", default="search:normal")
    ap.add_argument("--solo", help="measure solo chain building of one AI instead of a match")
    ap.add_argument("--ladder", action="store_true", help="play every search preset against the next weaker one")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seconds", type=int, default=180, help="game time per solo run")
    ap.add_argument("--colors", type=int, default=4)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    rules = Rules(colors=args.colors)
    store = BotStore()
    search.warmup()
    if args.first_chain:
        first_chain(args.first_chain, args.games, args.colors)
    elif args.solo:
        solo(args.solo, args.games, rules, store, args.seconds)
    elif args.ladder:
        for lo, hi in zip(PRESET_ORDER, PRESET_ORDER[1:]):
            versus(f"search:{hi}", f"search:{lo}", args.games, rules, store, quiet=True)
            print()
    else:
        versus(args.a, args.b, args.games, rules, store, quiet=args.quiet)


if __name__ == "__main__":
    main()
