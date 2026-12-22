"""A stand-in console: a ChainBot match drawn as video frames and driven by pad buttons.

It lets the whole link be tested without hardware: the bot sees only pixels (optionally through a
skewed, blurred, noisy, delayed "camera") and can only press buttons, which the simulated game
polls once per frame the way a console does. It is NOT the real game: its look, timings and
movement rules are ChainBot's. Passing here says the plumbing is right, not that the real game
will be read correctly.
"""
from __future__ import annotations

import collections

import cv2
import numpy as np

from chainbot.engine import Match, PH_FALL, PH_POP
from chainbot.rules import Rules, Timing, W, VIS, GARBAGE
from chainbot.ai.controller import AIController

from . import CANON_W, CANON_H
from .controller import Backend

CELL = 44
FIELD_Y = 96
FIELD_X = (140, 876)
NEXT_X = ((452, 500), (828, 780))       # x of next-1 and next-2 blobs, per player
NEXT_Y = ((150, 194), (260, 294))       # y of partner and axis blob, for next-1 and next-2
NEXT_R = (20, 15)
SAMPLE = 10                              # half-size in pixels of the patch read from a next blob

BGR = {1: (60, 60, 230), 2: (80, 200, 80), 3: (230, 120, 50), 4: (40, 210, 240), 5: (200, 70, 170),
       GARBAGE: (170, 170, 170)}
FIELD_BG = (26, 22, 20)
LINK_FRAMES = Timing.tsu().link_frames()  # the simulated console runs at the original game's pace
PRE_START_FRAMES = 90                    # the queue is shown before the first piece appears


def _rect(x0, y0, x1, y1):
    return [x0 / CANON_W, y0 / CANON_H, x1 / CANON_W, y1 / CANON_H]


def sim_layout_dict() -> dict:
    players = []
    for i in range(2):
        fx = FIELD_X[i]
        nxt = []
        for k in range(2):
            cx = NEXT_X[i][k]
            nxt.append({"partner": _rect(cx - SAMPLE, NEXT_Y[k][0] - SAMPLE, cx + SAMPLE, NEXT_Y[k][0] + SAMPLE),
                        "axis": _rect(cx - SAMPLE, NEXT_Y[k][1] - SAMPLE, cx + SAMPLE, NEXT_Y[k][1] + SAMPLE)})
        players.append({"field": _rect(fx, FIELD_Y, fx + W * CELL, FIELD_Y + VIS * CELL), "next": nxt})
    return {"name": "sim", "verified": True, "note": "Layout of the simulated console in switchlink.sim.",
            "players": players}


class SimBackend(Backend):
    name = "simulated console"

    def __init__(self, game):
        self.game = game

    def send(self, buttons):
        self.game.held = frozenset(buttons)


class SimGame:
    """One simulated versus match. ``tick()`` advances a frame; ``render()`` draws the screen."""

    def __init__(self, seed=1, opponent=None, colors=4, button_map=None, timing: Timing | None = None,
                 solo=False):
        self.rules = Rules(colors=colors)
        self.timing = timing or Timing.tsu()
        self.match = Match(self.rules, self.timing, n_players=1 if solo else 2, seed=seed, record_locks=True)
        self.solo = solo
        self.map = button_map or {"left": "DPAD_LEFT", "right": "DPAD_RIGHT", "down": "DPAD_DOWN", "cw": "A", "ccw": "B"}
        self.held = frozenset()
        self._prev = frozenset()
        self.pre = PRE_START_FRAMES
        self.opp = None if solo or opponent is None else AIController(opponent, 1, interval=self.timing.ai_input_interval)
        self.locks = []                   # (x, rot) of every piece player 0 locked
        self.frame_no = 0
        self._bg = self._background()

    def backend(self):
        return SimBackend(self)

    # -- game
    def tick(self):
        self.frame_no += 1
        if self.pre > 0:
            self.pre -= 1
            self._prev = self.held
            return
        m = self.match
        if m.over:
            return
        p = m.players[0]
        held, prev = self.held, self._prev
        self._prev = held
        inp = p.inp
        inp.clear()
        if p.phase == PH_FALL and p.piece is not None:
            def pressed(action):
                b = self.map[action]
                return b in held and b not in prev
            inp.left = pressed("left")
            inp.right = pressed("right")
            inp.cw = pressed("cw")
            inp.ccw = pressed("ccw")
            inp.down = self.map["down"] in held
        if self.opp is not None:
            if self.opp.wants_hold(m):
                m.players[1].gravity = False
            else:
                m.players[1].gravity = True
            self.opp.update(m)
        m.tick()
        for frame, idx, kind, data in m.events:
            if kind == "lock" and idx == 0:
                self.locks.append((int(data[0]), int(data[1])))
        m.events.clear()

    # -- picture
    def _background(self):
        img = np.zeros((CANON_H, CANON_W, 3), np.uint8)
        ramp = np.linspace(0, 1, CANON_H, dtype=np.float32)[:, None]
        img[:] = (np.array([70, 52, 44], np.float32) * (1 - ramp)[..., None] + np.array([40, 30, 60], np.float32) * ramp[..., None])
        for i in range(2 if not self.solo else 1):
            fx = FIELD_X[i]
            cv2.rectangle(img, (fx - 6, FIELD_Y - 6), (fx + W * CELL + 6, FIELD_Y + VIS * CELL + 6), (90, 80, 70), -1)
            cv2.rectangle(img, (fx, FIELD_Y), (fx + W * CELL, FIELD_Y + VIS * CELL), FIELD_BG, -1)
            for k in range(2):
                cx = NEXT_X[i][k]
                cv2.rectangle(img, (cx - 26, NEXT_Y[k][0] - 26), (cx + 26, NEXT_Y[k][1] + 26), FIELD_BG, -1)
        return img

    @staticmethod
    def _blob(img, cx, cy, r, colour, flash=False):
        col = (245, 245, 245) if flash else BGR[colour]
        cv2.circle(img, (int(cx), int(cy)), int(r), col, -1, cv2.LINE_AA)
        if colour != GARBAGE and not flash:
            cv2.circle(img, (int(cx - r * 0.3), int(cy - r * 0.3)), max(1, int(r * 0.22)), (255, 255, 255), -1, cv2.LINE_AA)

    def render(self):
        img = self._bg.copy()
        m = self.match
        for i, p in enumerate(m.players):
            fx = FIELD_X[i]
            flash = p.phase == PH_POP and (m.frame // 4) % 2 == 0
            for x in range(W):
                for y in range(VIS):
                    c = int(p.board[x, y])
                    if c:
                        self._blob(img, fx + x * CELL + CELL / 2, FIELD_Y + (VIS - 1 - y) * CELL + CELL / 2, CELL * 0.44, c,
                                   flash and p.mark[x, y] == 1)
            in_play = self.pre == 0 and p.phase == PH_FALL and p.piece is not None
            if in_play:
                for cx, cy, c in p.piece.cells():
                    if 0 <= cy < VIS:
                        self._blob(img, fx + cx * CELL + CELL / 2, FIELD_Y + (VIS - 1 - cy) * CELL + CELL / 2, CELL * 0.44, c)
            # the queue moves up when a piece enters the field, not when the last one locks
            first = p.pair_idx + 1 if in_play else p.pair_idx
            for k in range(2):
                a, c = m.pair(first + k)
                self._blob(img, NEXT_X[i][k], NEXT_Y[k][0], NEXT_R[k], c)        # partner on top
                self._blob(img, NEXT_X[i][k], NEXT_Y[k][1], NEXT_R[k], a)        # axis below
        return img


class Camera:
    """What a camera pointed at the screen would deliver: the screen as a skewed quadrilateral inside
    a larger frame, slightly blurred and noisy, a few frames late."""

    def __init__(self, corners=None, size=(1280, 720), blur=1.2, noise=4.0, gain=0.92, latency=3, seed=0):
        self.size = size
        self.corners = corners or [[0.07, 0.06], [0.93, 0.10], [0.95, 0.92], [0.05, 0.88]]
        self.blur = blur
        self.noise = noise
        self.gain = gain
        cv2.setRNGSeed(int(seed))
        self._noise = None
        self.queue = collections.deque(maxlen=max(1, latency + 1))
        w, h = size
        src = np.float32([[0, 0], [CANON_W - 1, 0], [CANON_W - 1, CANON_H - 1], [0, CANON_H - 1]])
        dst = np.float32([[x * (w - 1), y * (h - 1)] for x, y in self.corners])
        self.m = cv2.getPerspectiveTransform(src, dst)

    def shoot(self, screen):
        w, h = self.size
        img = cv2.warpPerspective(screen, self.m, (w, h), flags=cv2.INTER_LINEAR, borderValue=(18, 20, 24))
        if self.blur > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.blur)
        img = cv2.convertScaleAbs(img, alpha=self.gain)
        if self.noise > 0:
            if self._noise is None or self._noise.shape != img.shape:
                self._noise = np.empty(img.shape, np.int16)
            cv2.randn(self._noise, 0, self.noise)
            img = cv2.add(img, self._noise, dtype=cv2.CV_8U)
        self.queue.append(img)
        return self.queue[0]
