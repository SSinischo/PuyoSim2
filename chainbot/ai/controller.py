"""Background thinking jobs and input-level control of pieces.

AIs never teleport pieces: a ``Steer`` object presses left/right/rotate/down like a player would,
re-planning its inputs against the real piece mechanics every time it acts.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .. import core
from ..engine import PH_FALL, plan_inputs, fits
from .base import fallback_decision, legal_list

_pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="think")


class ThinkJob:
    """Runs an agent's thinking session on a worker thread. ``decision`` is readable at any time
    once the first step has finished and keeps improving until ``done``."""

    def __init__(self, agent, obs, budget_ms, deep=False, min_ms=0):
        self.agent = agent
        self.obs = obs
        self.budget = budget_ms / 1000.0
        self.min = min_ms / 1000.0
        self.deep = deep
        self.decision = None
        self.done = False
        self.cancelled = False
        self.error = None
        self.started = time.perf_counter()
        self.elapsed = 0.0
        self._lock = threading.Lock()
        _pool.submit(self._run)

    def cancel(self):
        self.cancelled = True

    def _run(self):
        obs = self.obs
        tetris = getattr(obs, "kind", "puyo") == "tetris"
        try:
            if tetris:
                from ..tetris.engine import legal_moves
                legal = set(legal_moves(obs))
            else:
                legal = legal_list(obs.board, obs.pairs[0])
            session = self.agent.start(obs, deep=self.deep)
            t_end = self.started + self.budget
            while not self.cancelled:
                more = session.step()
                d = session.best()
                if d is not None and (not legal or d.move in legal):
                    self.decision = d
                self.elapsed = time.perf_counter() - self.started
                if not more or time.perf_counter() >= t_end:
                    break
            if self.decision is None:
                raise RuntimeError("search produced no legal move")
        except Exception as e:  # never let a failed search stall the game
            self.error = repr(e)
            if tetris:
                from ..tetris.search import fallback_tdecision
                self.decision = fallback_tdecision(obs, note=f"fallback after error: {e}")
            else:
                self.decision = fallback_decision(obs, note=f"fallback after error: {e}")
        self.elapsed = time.perf_counter() - self.started
        self.done = True


class Steer:
    """Moves the active piece of one player to a target (column, rotation) with real inputs."""

    def __init__(self, interval=3, hard_drop=False, soft_drop=True):
        self.interval = max(1, interval)
        self.hard_drop = hard_drop
        self.soft_drop = soft_drop
        self.target = None
        self.cool = 0
        self.failed = False

    def set_target(self, x, rot):
        self.target = (int(x), int(rot))
        self.cool = 0
        self.failed = False

    def clear(self):
        self.target = None

    def update(self, player):
        """Set this frame's inputs on the player. Call once per frame while a target is set."""
        pc = player.piece
        inp = player.inp
        if pc is None or self.target is None or player.phase != PH_FALL:
            return
        tx, trot = self.target
        b = player.board
        if pc.x == tx and pc.rot == trot:
            if self.hard_drop and player.m.rules.hard_drop:
                inp.hard = True
            elif self.soft_drop:
                inp.down = True
            return
        self.cool -= 1
        if self.cool > 0:
            return
        path = plan_inputs(b, pc.x, pc.y, pc.rot, tx, trot, pc.armed)
        if path is None:
            # cannot get there from here (e.g. the stack rose): settle for where the piece is
            self.failed = True
            self.target = (pc.x, pc.rot)
            return
        act = path[0]
        if act == "L":
            inp.left = True
        elif act == "R":
            inp.right = True
        elif act == "B":
            inp.cw = True
        else:
            inp.ccw = True
        self.cool = self.interval


def fits_tetris(p):
    """True while a falling-block piece can still move down."""
    from ..tetris import core as tc
    pc = p.piece
    return tc.fits(p.board, pc.type, pc.rot, pc.x, pc.y - 1)


class AIController:
    """Plays one side of a real-time match with an agent."""

    def __init__(self, agent, idx, interval=3, think_ms=None, soft_drop=True, kind="puyo"):
        self.agent = agent
        self.idx = idx
        self.think_ms = think_ms
        self.kind = kind
        if kind == "tetris":
            from ..tetris.steer import TSteer
            self.steer = TSteer(interval=interval)
        else:
            self.steer = Steer(interval=interval, soft_drop=soft_drop)
        self.turn = -1
        self.job = None
        self.decision = None         # decision for the piece in play
        self.new_decision = False    # set when a decision arrives; the UI clears it after logging

    def reset(self):
        if self.job is not None:
            self.job.cancel()
        self.job = None
        self.turn = -1
        self.steer.clear()

    def wants_hold(self, match):
        """True while the piece should hover: still thinking and about to be hemmed in or to land."""
        p = match.players[self.idx]
        if p.phase != PH_FALL or p.piece is None or self.job is None or self.job.done:
            return False
        pc = p.piece
        if p.kind == "tetris":
            # falling blocks fall slowly; only a piece about to lock waits for the decision
            return p.gravity is not None and not fits_tetris(p)
        core.get_heights(p.board, p.hs)
        # below this row a tall column could block the way to the target
        return pc.y <= max(int(p.hs.max()) + 1, 6) or not fits(p.board, pc.x, pc.y - 1, pc.rot)

    def update(self, match):
        p = match.players[self.idx]
        p.inp.clear()
        if p.phase != PH_FALL or p.piece is None:
            return
        if p.turn_id != self.turn:
            self.turn = p.turn_id
            if self.job is not None:
                self.job.cancel()
            budget = self.think_ms if self.think_ms is not None else getattr(self.agent, "think_ms", 150)
            self.job = ThinkJob(self.agent, match.observe(self.idx), budget)
            self.steer.clear()
            self.decision = None
        if self.kind == "tetris":
            # reaction time of the AI's level plus the timing's AI delay
            wait = int(getattr(self.agent, "delay_frames", 0))
            job = self.job
            if job is not None and job.done and job.decision is not None \
                    and (getattr(job.decision, "extra", None) or {}).get("fast"):
                # a placement it knows without thinking (an opener's next piece, a 4-wide side): a player
                # building a pattern they know places faster than one reading the field
                wait = min(wait, int(getattr(self.agent, "fast_delay_frames", wait)))
            wait += int(match.ttiming.ai_delay)
            if match.frame - getattr(p, "spawn_frame", 0) < wait:
                return
        if self.steer.target is None:
            if self.job is None or not self.job.done:
                return
            d = self.job.decision
            self.decision = d
            self.new_decision = True
            if self.kind == "tetris":
                self.steer.set_target(d.move)
            else:
                self.steer.set_target(d.x, d.rot)
        self.steer.update(p)
