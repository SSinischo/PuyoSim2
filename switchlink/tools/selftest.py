"""Closed-loop check against the simulated console: pixels in, button presses out.

    .venv\\Scripts\\python -m switchlink.tools.selftest
    .venv\\Scripts\\python -m switchlink.tools.selftest --camera --latency 6 --moves 60 --opponent hard

It proves the plumbing (recognition, state tracking, AI, input timing, verification). It does not
prove anything about the real game's picture or timing.
"""
from __future__ import annotations

import argparse
import time

from chainbot.ai import search
from chainbot.ai.search import SearchAI

from ..selftest import run_closed_loop, sim_config
from ..sim import Camera


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--moves", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--camera", action="store_true", help="look through the simulated camera (skew, blur, noise)")
    ap.add_argument("--latency", type=int, default=4, help="camera delay in frames")
    ap.add_argument("--fps30", action="store_true", help="the camera delivers every second frame only")
    ap.add_argument("--opponent", default="", help="search preset for the other side; empty = solo")
    ap.add_argument("--bot", default="hard", help="search preset the bot plays with")
    args = ap.parse_args()
    search.warmup()
    cam = Camera(latency=args.latency) if args.camera else None
    cfg = sim_config(cam)
    if cam is not None:
        # what the timing probe would measure: camera delay plus the frames needed to believe a reading
        cfg["inputs"]["latency_ms"] = int((args.latency + 3) * 1000 / 60)
    t0 = time.time()
    r = run_closed_loop(moves=args.moves, seed=args.seed, camera=cam, agent=SearchAI(args.bot, seed=args.seed),
                        opponent=SearchAI(args.opponent, seed=args.seed + 1) if args.opponent else None,
                        solo=not args.opponent, frame_skip=2 if args.fps30 else 1, cfg=cfg)
    print(f"turns {r['turns']}, pairs placed where planned {r['placed_right']}/{r['compared']}, "
          f"boards misread {r['board_errors']}, pairs misread {r['pair_errors']}")
    print(f"rerouted for timing {r['rerouted']}, too late {r['late']}, boards no move explains {r['unexplained']}, "
          f"spawns without a clean board {r['stale']}")
    if args.opponent:
        w = r["winner"]
        print("result:", "bot won" if w == 0 else "bot lost" if w == 1 else "not finished")
    print(f"{r['frames'] / 60:.0f} s of game time in {time.time() - t0:.0f} s")
    for line in [l for l in r["bot"].lines if l.startswith("  ")][:10]:
        print(line)


if __name__ == "__main__":
    main()
