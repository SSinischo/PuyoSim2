"""Measuring the console's timing by pressing buttons and watching what happens.

The bot needs three numbers that cannot be known in advance (they depend on the game, the capture
path and the controller):

  latency_ms       from our press to seeing its effect on screen
  fall_ms_per_row  how fast a pair drops by itself
  soft_ms_per_row  how fast it drops while down is held

``TimingProbe`` takes over a few turns of a real (or simulated) game: on one turn it watches the
pair fall untouched, on the next it taps left once and times the reaction, on the next it holds
down. The medians go into the "inputs" section of the config.
"""
from __future__ import annotations

import statistics

import numpy as np

from chainbot.rules import W, VIS

STAGES = ("gravity", "latency", "soft")


def falling_cells(cells):
    """[(x, y)] of coloured blobs with an empty cell somewhere below them: the pair in the air."""
    out = []
    for x in range(W):
        y = 0
        while y < VIS and cells[x, y] > 0:
            y += 1
        for yy in range(y, VIS):
            if 1 <= cells[x, yy] <= 5:
                out.append((x, yy))
    return out


class TimingProbe:
    def __init__(self, press_after=0.15, tap=0.06):
        self.press_after = press_after
        self.tap = tap
        self.stage_i = 0
        self.turn_t = None
        self.samples = {s: [] for s in STAGES}
        self.turns = 0
        self._last_row = None
        self._last_row_t = None
        self._col0 = None
        self._pressed_t = None
        self._done = False
        self._seen_step = False

    @property
    def stage(self):
        return STAGES[self.stage_i % len(STAGES)]

    def on_spawn(self, now):
        if self.turn_t is not None:
            self.stage_i += 1
        self.turns += 1
        self.turn_t = now
        self._last_row = None
        self._last_row_t = None
        self._col0 = None
        self._pressed_t = None
        self._done = False

    def update(self, cells, now):
        """Feed the believed cells of our field; returns the set of actions to hold."""
        if self.turn_t is None:
            return frozenset()
        pair = falling_cells(np.asarray(cells))
        since = now - self.turn_t
        stage = self.stage
        row = min((y for _x, y in pair), default=None)
        col = min((x for x, y in pair if y == row), default=None) if row is not None else None
        if stage in ("gravity", "soft") and row is not None:
            if self._last_row is not None and row < self._last_row:
                # skip the first step: it started before we were watching
                if self._last_row_t is not None and self._seen_step:
                    self.samples[stage].append((now - self._last_row_t) / (self._last_row - row))
                self._seen_step = True
                self._last_row_t = now
            if self._last_row is None:
                self._seen_step = False
            self._last_row = row
        if stage == "soft":
            return frozenset({"down"}) if since >= self.press_after and pair else frozenset()
        if stage == "latency":
            if self._pressed_t is None:
                if since >= self.press_after and col is not None:
                    self._col0 = col
                    self._pressed_t = now
                    return frozenset({"left"})
                return frozenset()
            if not self._done and col is not None and col < self._col0:
                self.samples["latency"].append(now - self._pressed_t)
                self._done = True
            return frozenset({"left"}) if now - self._pressed_t < self.tap else frozenset()
        return frozenset()

    def result(self):
        """{key: milliseconds} for the measurements that have at least two samples."""
        keys = {"gravity": "fall_ms_per_row", "latency": "latency_ms", "soft": "soft_ms_per_row"}
        out = {}
        for stage, vals in self.samples.items():
            if len(vals) >= 2:
                out[keys[stage]] = round(1000.0 * statistics.median(vals), 1)
        return out

    def counts(self):
        return {s: len(v) for s, v in self.samples.items()}
