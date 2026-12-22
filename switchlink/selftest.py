"""Closed-loop run against the simulated console, in virtual time.

The bot sees rendered frames only (optionally through the simulated camera) and acts through the
pad backend only. Used by the tests and by ``python -m switchlink.tools.selftest``.
"""
from __future__ import annotations

import numpy as np

from chainbot.ai.search import SearchAI
from chainbot.rules import GARBAGE, VIS

from .bot import SwitchBot
from .config import Config
from .controller import Controller
from .sim import SimGame, Camera, sim_layout_dict, LINK_FRAMES


def sim_config(camera: Camera | None = None, mode="play", spec="search:hard", **bot) -> Config:
    cfg = Config({"capture": {"kind": "sim"}, "layout": sim_layout_dict(),
                  "controller": {"kind": "sim"}, "tracker": {"link_frames": LINK_FRAMES},
                  "bot": dict({"mode": mode, "spec": spec}, **bot)})
    if camera is not None:
        cfg["screen"]["corners"] = [list(c) for c in camera.corners]
    return cfg


def run_closed_loop(moves=30, seed=1, camera: Camera | None = None, agent=None, opponent=None, solo=False,
                    frame_skip=1, mode="play", max_frames=60 * 600, cfg: Config | None = None):
    """Play until the bot has had ``moves`` turns (or the game ends). Returns a result dict."""
    game = SimGame(seed=seed, opponent=opponent, solo=solo)
    cfg = cfg or sim_config(camera, mode=mode)
    cfg["tracker"]["opponent"] = not solo
    ctrl = Controller(game.backend(), game.map, keepalive_ms=0)
    agent = agent or SearchAI("hard", seed=seed)
    bot = SwitchBot(cfg, ctrl, agent, sync=True)
    board_errors = 0
    diffs = []                           # (turn, frame, cells where truth and reading disagree on occupancy)
    pair_errors = 0
    decisions = []                       # (x, rot) the bot chose, by turn
    turns_seen = 0
    frame = 0
    while frame < max_frames and not game.match.over and bot.stats.turns < moves:
        game.tick()
        frame += 1
        if frame % frame_skip:
            bot.pump(frame / 60.0)
            continue
        screen = game.render()
        img = camera.shoot(screen) if camera is not None else screen
        bot.process(img, now=frame / 60.0)
        if bot.stats.turns != turns_seen:
            turns_seen = bot.stats.turns
            p = game.match.players[0]
            # ground truth at the moment of the spawn the bot just noticed
            truth = p.board.copy()
            truth[truth[:, VIS] == GARBAGE, VIS] = 0      # garbage above a full column lands where no camera sees
            seen = bot.board
            # colours are numbered differently; compare the pattern of equal/unequal cells
            if not _same_pattern(truth, seen):
                board_errors += 1
                diffs.append((bot.stats.turns, frame, [(int(x), int(y), int(truth[x, y]), int(seen[x, y]))
                                                       for x, y in zip(*np.nonzero((truth > 0) != (seen > 0)))]))
            cur = game.match.pair(p.pair_idx)
            if not _same_pattern(np.array(cur), np.array(bot.tracker.me.current)):
                pair_errors += 1
            if bot.decision is not None and bot.aim is not None:
                decisions.append(tuple(bot.aim))
    placed = game.locks[:len(decisions)]
    right = 0
    for (dx, dr), (lx, lr) in zip(decisions, placed):
        right += (dx, dr) == (lx, lr)
    return dict(turns=bot.stats.turns, decisions=len(decisions), locks=len(game.locks), placed_right=right,
                compared=min(len(decisions), len(placed)), board_errors=board_errors, pair_errors=pair_errors,
                checked=bot.stats.checked, matched=bot.stats.matched, unexplained=bot.stats.unexplained,
                stale=bot.tracker.me.stale, diffs=diffs, rerouted=bot.stats.rerouted, late=bot.stats.late, frames=frame, over=game.match.over, winner=game.match.winner,
                bot=bot, game=game)


def _same_pattern(a, b):
    """True if two arrays are the same up to a renaming of the colours 1-5 (garbage 6 and empty 0 fixed)."""
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()[:a.size] if np.asarray(b).size >= a.size else None
    if b is None:
        return False
    fwd, back = {}, {}
    for u, v in zip(a.tolist(), b.tolist()):
        if (u in (0, 6)) or (v in (0, 6)):
            if u != v:
                return False
            continue
        if fwd.setdefault(u, v) != v or back.setdefault(v, u) != u:
            return False
    return True
