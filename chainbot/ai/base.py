"""Shared agent interface.

An agent turns an observation into a ``Decision``. Thinking is incremental: ``start(obs)`` returns
a session whose ``step()`` does one bounded unit of work and whose ``best()`` can be read at any
time, so the UI can bound thinking time and hints can improve while the player waits.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .. import core
from ..rules import MOVE_X, MOVE_ROT, W

INTENTS = ("build", "fire", "counter", "kill", "survive", "harass", "fallback")


@dataclass
class Decision:
    move: int                       # move index 0..21
    intent: str = "build"
    chain: int = 0                  # chain this move fires, or the chain being built
    score: int = 0                  # score of that chain
    garbage: int = 0                # garbage it would send (before offsetting)
    plan: list = field(default_factory=list)   # move indices for the visible pairs, this move first
    value: float = 0.0
    win: float | None = None        # neural bots: estimated win probability
    confidence: float | None = None  # neural bots: policy probability of the chosen move
    note: str = ""
    candidates: list = field(default_factory=list)   # [(move, value, label)]
    work: int = 0                   # units of thinking done so far
    source: str = ""
    extra: dict = field(default_factory=dict)   # agent-specific detail (neural bots: what it weighed)

    @property
    def x(self) -> int:
        return int(MOVE_X[self.move])

    @property
    def rot(self) -> int:
        return int(MOVE_ROT[self.move])

    def summary(self) -> str:
        s = self.intent.upper()
        if self.chain:
            s += f"  {self.chain}-chain"
        if self.score:
            s += f"  {self.score:,} pts"
        if self.garbage:
            s += f"  {self.garbage} garbage"
        if self.win is not None:
            s += f"  win {self.win * 100:.0f}%"
        return s


def legal_list(board, pair) -> list:
    hs = np.zeros(W, dtype=np.int32)
    out = np.zeros(22, dtype=np.int8)
    core.get_heights(board, hs)
    core.legal_moves(hs, pair[0] == pair[1], out)
    return [int(m) for m in np.flatnonzero(out)]


def fallback_decision(obs, note="fallback") -> Decision:
    """A safe legal move without any search: the lowest reachable column, away from the spawn column."""
    legal = legal_list(obs.board, obs.pairs[0])
    if not legal:
        return Decision(move=2, intent="fallback", note="no legal move")
    hs = np.zeros(W, dtype=np.int32)
    core.get_heights(obs.board, hs)

    def cost(m):
        x = int(MOVE_X[m])
        r = int(MOVE_ROT[m])
        x2 = x + (0, 1, 0, -1)[r]
        return max(hs[x], hs[x2]) * 10 + (30 if 2 in (x, x2) else 0) + (0 if r in (0, 2) else 1)

    return Decision(move=min(legal, key=cost), intent="fallback", note=note)


class Session:
    """One thinking process about one position."""

    def step(self) -> bool:
        """Do one unit of work. Returns False when there is nothing left to improve."""
        return False

    def best(self) -> Decision:
        raise NotImplementedError


class Agent:
    name = "agent"
    kind = "agent"
    think_ms = 100

    def start(self, obs, deep=False) -> Session:
        """deep=True asks for a longer, more thorough session (used for hints)."""
        raise NotImplementedError

    def decide(self, obs, budget_ms: float | None = None) -> Decision:
        """Think for at most budget_ms (at least one step) and never raise."""
        budget = self.think_ms if budget_ms is None else budget_ms
        t_end = time.perf_counter() + budget / 1000.0
        try:
            s = self.start(obs)
            while s.step():
                if time.perf_counter() >= t_end:
                    break
            d = s.best()
            if d is None:
                raise RuntimeError("no decision")
            legal = legal_list(obs.board, obs.pairs[0])
            if legal and d.move not in legal:
                raise RuntimeError(f"illegal move {d.move}")
            return d
        except Exception as e:  # a failed search must never stop the game
            return fallback_decision(obs, note=f"fallback after error: {e}")

    def choose(self, obs):
        d = self.decide(obs)
        return d.x, d.rot


class RandomAgent(Agent):
    name = "Random"
    kind = "random"

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def start(self, obs, deep=False):
        legal = legal_list(obs.board, obs.pairs[0])
        d = Decision(move=int(self.rng.choice(legal)) if legal else 2, intent="build", note="random")

        class _S(Session):
            def best(self_inner):
                return d
        return _S()
