"""Turning "put the pair in column x with rotation r" into timed button presses.

The order of presses comes from ChainBot's own movement rules (``plan_inputs`` knows wall kicks,
floor kicks and quick turns) applied to the board the bot believes in. The console's movement
rules are close to those but not verified to be identical, which is why the bot checks every
placement against the next board it reads.

Taps on the d-pad and on the rotation buttons run on two channels. When the order cannot matter
(both "rotate first" and "move first" reach the target on the believed board) the channels run at
the same time; otherwise the presses go out one after another in planned order. Once all taps are
out, down is held until the caller says the piece has landed, or a timeout passes.
"""
from __future__ import annotations

import threading

from chainbot.engine import plan_inputs, try_shift, try_rotate, fits
from chainbot.rules import SPAWN_X, SPAWN_Y

ACTION_OF = {"L": "left", "R": "right", "B": "cw", "A": "ccw"}


def simulate(board, path, x=SPAWN_X, y=SPAWN_Y, rot=0):
    """Where a press sequence leaves the pair on the believed board: (x, rot) or None."""
    armed = False
    for act in path:
        if act in ("L", "R"):
            nx = try_shift(board, x, y, rot, -1 if act == "L" else 1)
            if nx is None:
                return None
            x, armed = nx, False
        else:
            r = try_rotate(board, x, y, rot, 1 if act == "B" else -1, armed)
            if r is None:
                return None
            x, y, rot, armed = r
    return x, rot


def plan(board, tx, trot):
    """(press sequence, True if moves and rotations may be sent at the same time) or (None, False)."""
    path = plan_inputs(board, SPAWN_X, SPAWN_Y, 0, int(tx), int(trot))
    if path is None:
        return None, False
    moves = [a for a in path if a in ("L", "R")]
    rots = [a for a in path if a in ("A", "B")]
    free = (simulate(board, rots + moves) == (tx, trot)) and (simulate(board, moves + rots) == (tx, trot))
    return path, bool(free and moves and rots)


def press_times(path, parallel, t0, tap, gap):
    """[(time the press registers, action)] for a sequence, as the sequencer will send it."""
    period = tap + gap
    if parallel:
        out = []
        for group in (("L", "R"), ("A", "B")):
            out += [(t0 + i * period, a) for i, a in enumerate(a for a in path if a in group)]
        # same instant: the console is assumed to turn before it shifts, as ChainBot's engine does
        return sorted(out, key=lambda e: (e[0], e[1] in ("L", "R")))
    return [(t0 + i * period, a) for i, a in enumerate(path)]


def timed_result(board, events, fall_s, lock_s, x=SPAWN_X, y=SPAWN_Y, rot=0):
    """Where presses at given times (seconds after the pair appeared) leave it, with gravity.

    The pair drops one row every ``fall_s`` seconds and locks after resting ``lock_s`` seconds; a
    press that comes after the lock, or into a wall or a column that is by then too tall, is lost.
    Returns (x, rot). This is a model of the console's timing, to be measured (see HANDOFF.md).
    """
    armed = False
    next_fall = fall_s
    rest = 0.0
    for when, act in list(events) + [(None, None)]:
        # let gravity act up to this press
        while when is not None and next_fall <= when:
            if fits(board, x, y - 1, rot):
                y -= 1
            else:
                rest += fall_s
                if rest >= lock_s:
                    return x, rot
            next_fall += fall_s
        if when is None:
            break
        if act in ("L", "R"):
            nx = try_shift(board, x, y, rot, -1 if act == "L" else 1)
            if nx is not None:
                x, armed = nx, False
        else:
            r = try_rotate(board, x, y, rot, 1 if act == "B" else -1, armed)
            if r is not None:
                x, y, rot, armed = r
    return x, rot


class _Channel:
    """A queue of taps: each held for tap seconds, then released for gap seconds."""

    def __init__(self, tap, gap):
        self.tap = tap
        self.gap = gap
        self.queue = []
        self.t0 = None

    def load(self, actions, now):
        self.queue = list(actions)
        self.t0 = now

    def held(self, now):
        if not self.queue or now < self.t0:        # nothing queued, or the start delay is still running
            return None
        period = self.tap + self.gap
        i = int((now - self.t0) // period)
        if i >= len(self.queue):
            self.queue = []
            return None
        return self.queue[i] if (now - self.t0) - i * period < self.tap else None

    def done(self):
        return not self.queue


class InputSequencer:
    def __init__(self, cfg: dict):
        self.tap = cfg.get("tap_ms", 50) / 1000.0
        self.gap = cfg.get("gap_ms", 34) / 1000.0
        self.parallel = bool(cfg.get("parallel", True))
        self.soft_drop = bool(cfg.get("soft_drop", True))
        self.drop_timeout = cfg.get("drop_timeout_ms", 2500) / 1000.0
        self.start_delay = cfg.get("start_delay_ms", 0) / 1000.0
        self.fall_s = cfg.get("fall_ms_per_row", 400) / 1000.0
        self.lock_s = cfg.get("lock_ms", 500) / 1000.0
        self.latency = cfg.get("latency_ms", 80) / 1000.0
        self.soft_s = cfg.get("soft_ms_per_row", 34) / 1000.0
        self.drop_extra = cfg.get("drop_extra_ms", 80) / 1000.0
        self.drop_cap = self.drop_timeout
        self.a = _Channel(self.tap, self.gap)
        self.b = _Channel(self.tap, self.gap)
        self.phase = "idle"              # idle | taps | drop
        self._lock = threading.RLock()     # start() and update() may run on different threads
        self.drop_t0 = 0.0
        self.path = []

    def start(self, path, parallel_ok, now, drop_rows=None):
        """Begin sending a press sequence (list of 'L','R','A','B'). `drop_rows` is how far the pair
        has to fall afterwards: down is held only about that long, because a button still held when
        the next pair appears would drag that pair down before it can be steered."""
        with self._lock:
            self.drop_cap = self.drop_timeout if drop_rows is None else min(
                self.drop_timeout, max(0, drop_rows) * self.soft_s + self.drop_extra)
            now += self.start_delay
            self.path = list(path)
            acts = [ACTION_OF[a] for a in path]
            if self.parallel and parallel_ok:
                self.a.load([a for a in acts if a in ("left", "right")], now)
                self.b.load([a for a in acts if a in ("cw", "ccw")], now)
            else:
                self.a.load(acts, now)
                self.b.load([], now)
            self.phase = "taps"

    def landed(self):
        """The piece is down (a new one spawned): stop holding anything."""
        with self._lock:
            self.phase = "idle"
            self.a.queue = []
            self.b.queue = []

    cancel = landed

    def update(self, now):
        """The set of actions to hold at time ``now``."""
        if self.phase == "idle":
            return frozenset()
        if self.phase == "taps":
            held = {h for h in (self.a.held(now), self.b.held(now)) if h}
            if self.a.done() and self.b.done():
                self.phase = "drop" if self.soft_drop else "idle"
                self.drop_t0 = now
            return frozenset(held)
        if now - self.drop_t0 > self.drop_cap:
            self.phase = "idle"
            return frozenset()
        # leave one gap after the last tap so the press before it is seen as released
        return frozenset({"down"}) if now - self.drop_t0 >= self.gap else frozenset()

    def landing(self, board, path, parallel_ok, since_spawn):
        """(x, rot) the pair is expected to end at if `path` is started now, `since_spawn` seconds
        after the pair was noticed. Accounts for the delay of seeing and pressing, and for gravity."""
        t0 = since_spawn + self.latency + self.start_delay
        events = press_times(path, self.parallel and parallel_ok, t0, self.tap, self.gap)
        return timed_result(board, events, self.fall_s, self.lock_s)

    def busy(self):
        return self.phase != "idle"

    def duration(self, path, parallel_ok):
        """Seconds the taps of a sequence take (without the drop)."""
        period = self.tap + self.gap
        if self.parallel and parallel_ok:
            n = max(sum(a in ("L", "R") for a in path), sum(a in ("A", "B") for a in path))
        else:
            n = len(path)
        return n * period
