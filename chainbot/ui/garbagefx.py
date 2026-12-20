"""Attacks in flight between the fields, drawn as in Puyo Puyo Tetris 2: a glowing orb in the sender's
colour gathers where the chain popped or the lines cleared (or at the gauge of a falling-block player whose
stored attack goes out), streaks in an arc to the garbage tray it changes (the opponent's when it attacks,
the sender's own when it offsets) and bursts there in rings while the tray's icons change. The session holds
the shots and their timing (session.SHOT_*) and keeps the tray unchanged until each one lands
(GameSession.tray_shown)."""
from __future__ import annotations

import math

from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QRadialGradient

from ..rules import H as PH
from ..tetris.rules import W as TW, VIS as TVIS
from ..session import SHOT_CHARGE, SHOT_FLY, SHOT_ARRIVE, SHOT_END
from .tboard import SCALE

SENDER = [QColor("#5fd4ff"), QColor("#ff6fb0")]       # player 1 cyan, player 2 pink (as in the video)
TRAIL = 7


def _alpha(c: QColor, a: float) -> QColor:
    out = QColor(c)
    out.setAlphaF(max(0.0, min(1.0, a)))
    return out


def source_point(kind: str, x0: float, top: float, cell: float, col, row, gauge_x=None) -> QPointF:
    """Pixel centre of a pop (Puyo cell col/row, row 0 at the bottom), of the cleared lines (Tetris row;
    col None) or of the bottom of a Tetris gauge (col "gauge", drawn at gauge_x) in a field whose
    hidden-row strip starts at `top`."""
    if col == "gauge":
        b = cell * SCALE
        x = gauge_x if gauge_x is not None else x0
        return QPointF(x, top + cell + (TVIS - 0.5 - float(row)) * b)
    if kind == "tetris":
        b = cell * SCALE
        return QPointF(x0 + TW * b / 2, top + cell + (TVIS - 0.5 - float(row)) * b)
    if col is None:
        col, row = 2.5, 6.0
    return QPointF(x0 + (float(col) + 0.5) * cell, top + (PH - float(row) - 0.5) * cell)


def _bezier(a: QPointF, c: QPointF, b: QPointF, u: float) -> QPointF:
    v = 1.0 - u
    return QPointF(v * v * a.x() + 2 * v * u * c.x() + u * u * b.x(),
                   v * v * a.y() + 2 * v * u * c.y() + u * u * b.y())


def _glow(p: QPainter, pt: QPointF, r: float, col: QColor, a: float):
    if r <= 0.5 or a <= 0.01:
        return
    g = QRadialGradient(pt, r)
    g.setColorAt(0.0, _alpha(QColor("#ffffff"), a))
    g.setColorAt(0.28, _alpha(col.lighter(130), a * 0.95))
    g.setColorAt(0.6, _alpha(col, a * 0.45))
    g.setColorAt(1.0, _alpha(col, 0.0))
    p.setBrush(g)
    p.drawEllipse(pt, r, r)


def _ease(s: float) -> float:
    """Slow off the mark, fast into the tray (the video's orbs streak in)."""
    return s * s * (1.6 - 0.6 * s)


def draw_shots(p: QPainter, shots, now: float, src_of, tray_of, cell: float):
    """src_of(shot) -> QPointF where it starts; tray_of(player) -> QPointF of that player's tray."""
    if not shots:
        return
    p.save()
    p.setCompositionMode(QPainter.CompositionMode_Plus)       # glows add up like light
    p.setPen(Qt.NoPen)
    for s in shots:
        t = now - s["t0"]
        if t < 0 or t >= SHOT_END:
            continue
        col = SENDER[s["src"] % 2]
        size = 1.0 + 0.16 * min(6.0, math.log2(1 + abs(s["delta"])))
        r = cell * 0.42 * size
        a = src_of(s)
        b = tray_of(s["dst"])
        # arc over the top: control point above both ends, leaning toward the tray
        lift = cell * (1.2 if s["dst"] == s["src"] else 2.6)
        c = QPointF(a.x() * 0.35 + b.x() * 0.65, min(a.y(), b.y()) - lift)
        if t < SHOT_CHARGE:
            k = t / SHOT_CHARGE
            _glow(p, a, r * (0.4 + 1.1 * k), col, 0.5 + 0.5 * k)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(_alpha(col, 0.8 * (1 - k)), max(1.0, cell * 0.08)))
            p.drawEllipse(a, r * (2.4 - 1.6 * k), r * (2.4 - 1.6 * k))      # light drawn in to the orb
            p.setPen(Qt.NoPen)
        elif t < SHOT_ARRIVE:
            u = _ease((t - SHOT_CHARGE) / SHOT_FLY)
            for j in range(TRAIL, 0, -1):                        # fading streak behind it
                uj = u - j * 0.035
                if uj <= 0:
                    continue
                f = 1.0 - j / (TRAIL + 1)
                _glow(p, _bezier(a, c, b, uj), r * (0.45 + 0.55 * f), col, 0.55 * f)
            _glow(p, _bezier(a, c, b, u), r * 1.5, col, 1.0)
        else:
            k = (t - SHOT_ARRIVE) / (SHOT_END - SHOT_ARRIVE)
            _glow(p, b, r * (1.6 + 0.8 * k), col, (1 - k) ** 1.5)
            for w, grow in ((0.16, 3.2), (0.07, 4.6)):          # two rings spreading out of the tray
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(_alpha(col.lighter(120), 0.9 * (1 - k)), max(1.0, cell * w * (1 - 0.5 * k))))
                rr = r * (0.8 + grow * (1 - (1 - k) ** 2))
                p.drawEllipse(b, rr, rr * 0.7)
            p.setPen(Qt.NoPen)
    p.restore()
