"""This version's search AIs against those of an earlier commit. Both run in the same (current) engine, play the
same pieces, and swap sides on them.

  .venv\\Scripts\\python -m tools.compare_versions --rev 62d8d3d search:strong tsearch:strong
  .venv\\Scripts\\python -m tools.compare_versions --rev HEAD~3 --games 64 tsearch:hard
  .venv\\Scripts\\python -m tools.compare_versions --rev 62d8d3d "search:strong tsearch:strong"
                                          (in quotes: this version's Puyo Strong against the old Tetris Strong)

Every search finishes its full budget on one thread (no time limit), so the result does not depend on how busy the
machine is; what a level may think in a live game is not measured here (tools.benchmark --threads does that).
The standard error of a score is 50 / sqrt(games) points: 4.4 at 128 games. Judge a change by games it was not
tuned on (--seed).
"""
from __future__ import annotations

import argparse
import io
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

NO_LIMIT = 10 ** 7      # ms


def git(*args) -> bytes:
    exe = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"
    return subprocess.run([exe, "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def checkout(rev) -> Path:
    """The package of an earlier commit as `chainbot_old`, in a temporary folder; returns that folder."""
    sha = git("rev-parse", "--verify", rev + "^{commit}").decode().strip()[:12]
    home = Path(tempfile.gettempdir()) / "chainbot_versions" / sha
    if not (home / "chainbot_old").is_dir():
        with tempfile.TemporaryDirectory(dir=_made(home.parent)) as tmp:
            with tarfile.open(fileobj=io.BytesIO(git("archive", sha, "chainbot"))) as t:
                t.extractall(tmp, filter="data")
            shutil.copytree(Path(tmp) / "chainbot", home / "chainbot_old")
    return home


def _made(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    return d


def _init(old_home):
    sys.path[:0] = [str(ROOT), old_home]
    from chainbot.ai import search as puyo
    from chainbot.tetris import search as tetris
    from chainbot_old.ai import search as old_puyo
    from chainbot_old.tetris import search as old_tetris
    for m in (puyo, tetris, old_puyo, old_tetris):
        if hasattr(m, "THREADS"):
            m.THREADS = 1
        m.warmup()


def _agent(spec, old):
    kind, _, level = spec.partition(":")
    if old:
        from chainbot_old.ai import search as puyo
        from chainbot_old.tetris import search as tetris
    else:
        from chainbot.ai import search as puyo
        from chainbot.tetris import search as tetris
    mod, cls = (tetris, tetris.TetrisSearchAI) if kind == "tsearch" else (puyo, puyo.SearchAI)
    preset = mod.PRESETS.get(level) or mod.SCALE.find(level)       # (versions before 81e122b have no SCALE)
    if preset is None:
        raise SystemExit(f"unknown level: {spec}")
    return cls(replace(preset, think_ms=NO_LIMIT))


def play(job):
    """(1 / 0.5 / 0 for this version, length in seconds) of one game."""
    new, old, seed, swap, minutes = job
    from chainbot.engine import Match
    from chainbot.tetris.engine import TMove
    ais = [_agent(new, False), _agent(old, True)]
    kinds = ["tetris" if s.startswith("tsearch") else "puyo" for s in (new, old)]
    if swap:
        ais.reverse()
        kinds.reverse()
    m = Match(seed=seed, kinds=kinds)
    m.max_frames = int(60 * 60 * minutes)
    while True:
        i = m.advance()
        if i is None:
            break
        d = ais[i].decide(m.observe(i))
        if kinds[i] == "tetris":
            wait = ais[i].delay_frames
            if (d.extra or {}).get("fast"):
                wait = min(wait, getattr(ais[i], "fast_delay_frames", wait))
            q = d.move                                     # the old version's move class is another one
            m.apply_tmove(i, TMove(q.hold, q.x, q.y, q.rot, q.spin), wait)
        else:
            m.apply_move(i, d.x, d.rot)
    won = 0.5 if m.winner not in (0, 1) else float((m.winner == 0) != swap)
    return won, m.frame / 60.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("levels", nargs="+", help='search:<level> or tsearch:<level>; "a b" for a against the old b')
    ap.add_argument("--rev", required=True, help="the earlier commit (hash, tag, HEAD~1...)")
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--seed", type=int, default=70_000)
    ap.add_argument("--minutes", type=float, default=10.0, help="a game still running then is a draw")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    home = str(checkout(a.rev))
    _init(home)                                            # compile once, not in every worker
    n = a.games + a.games % 2
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(home,)) as ex:
        for level in a.levels:
            new, _, old = level.partition(" ")
            old = old.strip() or new
            t = time.time()
            res = list(ex.map(play, [(new, old, a.seed + g // 2, g % 2 == 1, a.minutes) for g in range(n)]))
            won = [r[0] for r in res]
            score = sum(won) / n
            sweeps = [sum(won[k] == won[k + 1] == v for k in range(0, n, 2)) for v in (1.0, 0.0)]
            print(f"{new} now against {old} at {a.rev}: {won.count(1.0)}-{won.count(0.0)}"
                  + (f" and {won.count(0.5)} draws" if won.count(0.5) else "")
                  + f" = {score * 100:.1f}% +-{50 / math.sqrt(n):.1f}, both sides of the same pieces won "
                  f"{sweeps[0]} times and lost {sweeps[1]} times, {sum(r[1] for r in res) / n:.0f} s a game "
                  f"[{time.time() - t:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
