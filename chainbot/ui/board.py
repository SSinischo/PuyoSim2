"""Drawing of boards: fields, blobs, the active piece, ghosts, garbage indicators and popups."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QFont, QPainterPath

from .. import core
from ..engine import PH_FALL, PH_SETTLE, PH_POP, PH_DROP, PH_GARBAGE, DX
from ..rules import W, H, VIS, MOVE_X, MOVE_ROT, SPAWN_X, SPLIT_DELAY, garbage_fall_cells, free_fall_cells
from . import theme

# the pop animation as fractions of the pop phase (measured on Puyo Puyo Tetris 2, 47 frames: the group
# blinks for ~16 frames, stays lit for ~18, bursts, and is gone ~7 frames before the blobs above fall)
POP_BLINK, POP_BURST, POP_GONE = 0.34, 0.72, 0.86


def font(size, bold=False):
    f = QFont("Segoe UI")
    f.setPixelSize(max(8, int(size)))
    f.setBold(bold)
    return f


def with_alpha(c: QColor, a: float) -> QColor:
    q = QColor(c)
    q.setAlphaF(max(0.0, min(1.0, a)))
    return q


class FieldPainter:
    """Draws one 6x12 field (plus the dim hidden row) inside a rectangle."""

    def __init__(self, p: QPainter, x0: float, y0: float, cell: float):
        self.p = p
        self.x0 = x0
        self.y0 = y0            # top of the hidden row strip
        self.c = cell

    # geometry: row 0 at the bottom; the hidden row (12) is the strip on top
    def cx(self, col):
        return self.x0 + (col + 0.5) * self.c

    def cy(self, row):
        return self.y0 + (H - row - 0.5) * self.c

    def rect(self):
        return QRectF(self.x0, self.y0 + self.c, W * self.c, VIS * self.c)

    def background(self):
        p, c = self.p, self.c
        r = self.rect()
        p.setPen(Qt.NoPen)
        p.setBrush(theme.FIELD)
        p.drawRoundedRect(r.adjusted(-4, -4, 4, 4), 8, 8)
        p.setPen(QPen(theme.GRID, 1))
        for i in range(1, W):
            x = self.x0 + i * c
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        for j in range(1, VIS):
            y = r.top() + j * c
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        # the spawn cell: filling it loses the game
        p.setPen(QPen(with_alpha(theme.BAD, 0.45), 1.5))
        m = c * 0.3
        sx, sy = self.cx(SPAWN_X), self.cy(VIS - 1)
        p.drawLine(QPointF(sx - m, sy - m), QPointF(sx + m, sy + m))
        p.drawLine(QPointF(sx - m, sy + m), QPointF(sx + m, sy - m))

    def blob(self, col, row, colour, alpha=1.0, scale=1.0, glow=0.0):
        """A blob centred on a (possibly fractional) cell; glow (0-1) washes it towards white."""
        p, c = self.p, self.c
        x, y = self.cx(col), self.cy(row)
        r = c * 0.44 * scale
        base = theme.BLOB.get(int(colour), theme.MUTED)
        if row >= VIS - 0.01:
            alpha *= 0.4                      # hidden row
        p.setPen(Qt.NoPen)
        if colour == 6:
            p.setBrush(with_alpha(base.darker(170), alpha))
            p.drawEllipse(QPointF(x, y), r, r)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(with_alpha(base, alpha), max(1.5, c * 0.07)))
            p.drawEllipse(QPointF(x, y), r * 0.62, r * 0.62)
            return
        p.setBrush(with_alpha(base, alpha))
        p.drawRoundedRect(QRectF(x - r, y - r, 2 * r, 2 * r), r * 0.72, r * 0.72)
        p.setBrush(with_alpha(base.lighter(135), alpha * 0.9))
        p.drawEllipse(QPointF(x - r * 0.3, y - r * 0.32), r * 0.3, r * 0.22)
        if glow > 0:
            p.setBrush(with_alpha(QColor("#ffffff"), alpha * glow))
            p.drawRoundedRect(QRectF(x - r, y - r, 2 * r, 2 * r), r * 0.72, r * 0.72)

    def link(self, col, row, col2, row2, colour, alpha=1.0):
        """A bridge between two touching blobs of one colour."""
        p, c = self.p, self.c
        base = theme.BLOB.get(int(colour), theme.MUTED)
        x1, y1, x2, y2 = self.cx(col), self.cy(row), self.cx(col2), self.cy(row2)
        t = c * 0.26
        p.setPen(Qt.NoPen)
        p.setBrush(with_alpha(base, alpha))
        p.drawRect(QRectF(min(x1, x2) - (t if x1 == x2 else 0), min(y1, y2) - (t if y1 == y2 else 0),
                          abs(x2 - x1) + (2 * t if x1 == x2 else 0), abs(y2 - y1) + (2 * t if y1 == y2 else 0)))

    def cells(self, board, mark=None, fall=None, fall_prog=1.0, pop_prog=None, offset=None):
        """All settled blobs. fall/fall_prog animate drops (linearly), or offset[x, y] gives each
        blob's remaining fall in cells directly; mark/pop_prog animate a pop."""
        b = board
        if offset is None and fall is not None and fall_prog < 1.0:
            offset = fall * (1.0 - fall_prog)
        moving = offset is not None
        # bridges first, only between blobs that are at rest
        for x in range(W):
            for y in range(VIS):
                col = b[x, y]
                if col == 0 or col == 6:
                    continue
                if moving and offset[x, y] > 0:
                    continue
                a = 1.0
                if mark is not None and mark[x, y] and pop_prog is not None:
                    a = self._pop_alpha(pop_prog)
                if x + 1 < W and b[x + 1, y] == col and not (moving and offset[x + 1, y] > 0):
                    self.link(x, y, x + 1, y, col, a)
                if y + 1 < VIS and b[x, y + 1] == col and not (moving and offset[x, y + 1] > 0):
                    self.link(x, y, x, y + 1, col, a)
        for x in range(W):
            for y in range(H):
                col = b[x, y]
                if col == 0:
                    continue
                yy = float(y)
                if moving and offset[x, y] > 0:
                    yy = y + float(offset[x, y])
                    if yy > H - 0.4:
                        continue
                a, s, g = 1.0, 1.0, 0.0
                if mark is not None and mark[x, y] and pop_prog is not None:
                    a = self._pop_alpha(pop_prog)
                    s, g = self._pop_look(pop_prog)
                if a > 0:
                    self.blob(x, yy, col, a, s, g)

    @staticmethod
    def _pop_alpha(t):
        if t < POP_BLINK:
            return 1.0 if int(t * 24) % 2 == 0 else 0.25        # on/off every ~2 frames
        if t < POP_BURST:
            return 1.0
        return max(0.0, 1.0 - (t - POP_BURST) / (POP_GONE - POP_BURST))

    @staticmethod
    def _pop_look(t):
        """(scale, glow) of a popping blob: lit and slightly swollen after the blinking, then bursting."""
        if t < POP_BLINK:
            return 1.0, 0.0
        if t < POP_BURST:
            return 1.06, 0.45
        k = min(1.0, (t - POP_BURST) / (POP_GONE - POP_BURST))
        return 1.06 + 0.4 * k, 0.45 + 0.4 * k

    def ghost(self, col, row, colour, label=None, alpha=0.9):
        p, c = self.p, self.c
        if row >= H:
            return
        x, y = self.cx(col), self.cy(row)
        r = c * 0.40
        base = theme.BLOB.get(int(colour), theme.MUTED)
        p.setBrush(with_alpha(base, 0.16 * alpha))
        pen = QPen(with_alpha(base.lighter(125), alpha), max(1.5, c * 0.06))
        pen.setStyle(Qt.DashLine)
        p.setPen(pen)
        p.drawRoundedRect(QRectF(x - r, y - r, 2 * r, 2 * r), r * 0.7, r * 0.7)
        if label:
            p.setPen(with_alpha(theme.INK, alpha))
            p.setFont(font(c * 0.36, True))
            p.drawText(QRectF(x - r, y - r, 2 * r, 2 * r), Qt.AlignCenter, label)

    def outline(self, col, row, colour: QColor, width=2.5):
        p, c = self.p, self.c
        x, y = self.cx(col), self.cy(row)
        r = c * 0.47
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(colour, width))
        p.drawRoundedRect(QRectF(x - r, y - r, 2 * r, 2 * r), r * 0.6, r * 0.6)


def draw_header(p: QPainter, x0, y, width, cell, name, score, active=True):
    """A field's header line: the player's name at the left (elided to the room the score leaves) and
    the score at the right. Shared by the play and replay screens."""
    h = cell * 0.8
    p.setPen(theme.INK if active else theme.INK2)
    p.setFont(font(cell * 0.62, True))
    score_text = f"{score:,}"
    score_w = p.fontMetrics().horizontalAdvance(score_text) + cell * 0.3
    p.drawText(QRectF(x0, y, width, h), Qt.AlignRight | Qt.AlignVCenter, score_text)
    p.setFont(font(cell * 0.44, True))
    room = int(max(0, width - score_w))
    p.drawText(QRectF(x0, y, room, h), Qt.AlignLeft | Qt.AlignVCenter,
               p.fontMetrics().elidedText(name, Qt.ElideRight, room))


def plan_cells(board, pairs, moves):
    """Where the blobs of a planned sequence of placements would rest.

    Returns [[(col, row, colour), (col, row, colour)], ...] one entry per move; later moves are
    placed on the board left by the earlier ones (including any chain they set off).
    """
    b = np.ascontiguousarray(board, dtype=np.int8).copy()
    hs = np.zeros(W, dtype=np.int32)
    mark = np.zeros((W, H), dtype=np.int8)
    fall = np.zeros((W, H), dtype=np.int8)
    info = np.zeros(4, dtype=np.int32)
    out = []
    for (ca, cc), m in zip(pairs, moves):
        if m is None or m < 0 or ca == 0:
            break
        x, rot = int(MOVE_X[m]), int(MOVE_ROT[m])
        core.get_heights(b, hs)
        x2 = x + DX[rot]
        if rot == 0:
            cells = [(x, int(hs[x]), ca), (x, int(hs[x]) + 1, cc)]
        elif rot == 2:
            cells = [(x, int(hs[x]) + 1, ca), (x, int(hs[x]), cc)]
        else:
            cells = [(x, int(hs[x]), ca), (x2, int(hs[x2]), cc)]
        out.append(cells)
        core.place(b, hs, x, rot, ca, cc)
        core.resolve(b, mark, fall, info, 0)
    return out


def draw_pair(p: QPainter, x, y, cell, pair, alpha=1.0):
    """A next-pair preview: partner on top, axis below; (x, y) is the top-left corner."""
    fp = FieldPainter(p, x, y - (H - 2) * cell, cell)
    a, c = pair
    if a:
        fp.blob(0, 0, a, alpha)
    if c:
        fp.blob(0, 1, c, alpha)


def draw_next_queue(p: QPainter, nx, top, cell, first, second, toward=1):
    """The NEXT column: the pair that spawns next, boxed and full size, and the one after it
    smaller and dimmer, nudged ``toward`` the middle of the screen (+1 right, -1 left)."""
    c = cell
    p.setPen(theme.INK2)
    p.setFont(font(c * 0.32, True))
    p.drawText(QRectF(nx - c * 0.5, top + c * 0.9, c * 2, c * 0.5), Qt.AlignCenter, "NEXT")
    box = QRectF(nx - c * 0.2, top + c * 1.4, c * 1.4, c * 2.4)
    p.setPen(QPen(with_alpha(theme.INK, 0.6), max(1.5, c * 0.05)))
    p.setBrush(theme.PANEL)
    p.drawRoundedRect(box, c * 0.22, c * 0.22)
    draw_pair(p, nx, top + 1.6 * c, c, first)
    s = 0.6
    draw_pair(p, nx + (1 - s) * c / 2 + toward * 0.35 * c, top + 4.05 * c, c * s, second, 0.5)


# Puyo Puyo 2's nuisance tray: the pending total shown greedily with these icons, at most six of them
GARBAGE_ICONS = ((720, "crown"), (360, "moon"), (180, "star"), (30, "rock"), (6, "large"), (1, "small"))
TRAY_SLOTS = 6
GOLD = QColor("#f4c542")
ROCK = QColor("#b4473c")


def garbage_icons(total: int):
    """[(value, kind)] for a pending total, largest first, at most TRAY_SLOTS icons."""
    out = []
    for val, kind in GARBAGE_ICONS:
        while total >= val and len(out) < TRAY_SLOTS:
            out.append((val, kind))
            total -= val
    return out


def _star_path(x, y, r, points=5, inner=0.45):
    path = QPainterPath()
    for k in range(points * 2):
        a = -np.pi / 2 + k * np.pi / points
        rr = r if k % 2 == 0 else r * inner
        pt = QPointF(x + rr * np.cos(a), y + rr * np.sin(a))
        path.moveTo(pt) if k == 0 else path.lineTo(pt)
    path.closeSubpath()
    return path


def draw_garbage_icon(p: QPainter, kind: str, x: float, y: float, r: float, alpha: float = 1.0):
    """One tray icon centred on (x, y), r = half the slot size."""
    p.setPen(Qt.NoPen)
    if kind in ("small", "large"):
        rr = r * (0.55 if kind == "small" else 0.92)
        base = theme.BLOB[6]
        p.setBrush(with_alpha(base.darker(150), alpha))
        p.drawEllipse(QPointF(x, y), rr, rr)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(with_alpha(base.lighter(115), alpha), max(1.2, rr * 0.16)))
        p.drawEllipse(QPointF(x, y), rr * 0.6, rr * 0.6)
    elif kind == "rock":
        pts = [(-0.9, 0.55), (-0.75, -0.35), (-0.25, -0.85), (0.45, -0.75), (0.9, -0.15), (0.8, 0.6), (0.1, 0.85)]
        path = QPainterPath()
        path.moveTo(QPointF(x + pts[0][0] * r, y + pts[0][1] * r))
        for px, py in pts[1:]:
            path.lineTo(QPointF(x + px * r, y + py * r))
        path.closeSubpath()
        p.setBrush(with_alpha(ROCK, alpha))
        p.drawPath(path)
        p.setBrush(with_alpha(ROCK.lighter(150), alpha * 0.9))
        p.drawEllipse(QPointF(x - r * 0.3, y - r * 0.35), r * 0.28, r * 0.18)
    elif kind == "star":
        p.setBrush(with_alpha(GOLD, alpha))
        p.drawPath(_star_path(x, y, r * 0.98))
    elif kind == "moon":
        full = QPainterPath()
        full.addEllipse(QPointF(x, y), r * 0.88, r * 0.88)
        bite = QPainterPath()
        bite.addEllipse(QPointF(x + r * 0.42, y - r * 0.22), r * 0.72, r * 0.72)
        p.setBrush(with_alpha(GOLD, alpha))
        p.drawPath(full.subtracted(bite))
    elif kind == "crown":
        pts = [(-0.85, 0.6), (-0.95, -0.55), (-0.45, -0.05), (0.0, -0.8), (0.45, -0.05), (0.95, -0.55), (0.85, 0.6)]
        path = QPainterPath()
        path.moveTo(QPointF(x + pts[0][0] * r, y + pts[0][1] * r))
        for px, py in pts[1:]:
            path.lineTo(QPointF(x + px * r, y + py * r))
        path.closeSubpath()
        p.setBrush(with_alpha(GOLD, alpha))
        p.drawPath(path)
        p.setBrush(with_alpha(theme.BLOB[1], alpha))
        p.drawEllipse(QPointF(x, y + r * 0.22), r * 0.16, r * 0.16)


def draw_garbage_indicator(p: QPainter, rect: QRectF, ready: int, incoming: int, cell: float):
    """Pending garbage above a field as a Puyo Puyo 2 style tray (small 1, large 6, rock 30, star 180,
    moon 360, crown 720; at most six icons). Icons covering garbage that can fall now are solid; the
    part still being sent by a running chain is faded. The exact total is printed at the right."""
    total = ready + incoming
    if total <= 0:
        return
    count_w = cell * 0.85
    slot = min((rect.width() - count_w) / TRAY_SLOTS, rect.height())
    r = slot * 0.46
    cy = rect.center().y()
    acc = 0
    for k, (val, kind) in enumerate(garbage_icons(total)):
        acc += val
        a = 1.0 if acc <= ready else 0.45
        draw_garbage_icon(p, kind, rect.left() + (k + 0.5) * slot, cy, r, a)
    p.setPen(theme.BAD if ready else theme.INK2)
    p.setFont(font(cell * 0.32, True))
    p.drawText(QRectF(rect.right() - count_w, rect.top(), count_w, rect.height()),
               Qt.AlignRight | Qt.AlignVCenter, str(total))


def garbage_offsets(player, frame):
    """Remaining fall (cells) of every garbage blob that is still dropping in.

    Each column follows its own accelerating curve from the frame tables, sped up by
    Timing.garbage_speed, so short drops land first and everything lands when the phase ends."""
    t = player.m.timing
    fall = player.fall
    off = np.zeros(fall.shape, dtype=np.float32)
    elapsed = max(0, frame - player.phase_start)
    if not t.use_tables:
        span = max(1, player.phase_end - player.phase_start)
        prog = min(1.0, elapsed / span)
        return fall * (1.0 - prog * prog)
    speed = t.garbage_speed if t.garbage_speed > 0 else 1.0
    for x in range(W):
        n = int(fall[x].max())
        if n <= 0:
            continue
        left = max(0.0, n - garbage_fall_cells(x, elapsed * speed))
        off[x][fall[x] > 0] = left
    return off


def drop_offsets(player, frame):
    """Remaining fall (cells) of every blob dropping after a pop: all start together at the measured
    constant speed (Timing.chain_fall frames per row), then rest through the pause after landing."""
    t = player.m.timing
    fall = player.fall.astype(np.float32)
    elapsed = max(0, frame - player.phase_start)
    if not t.use_tables:
        span = max(1, player.phase_end - player.phase_start)
        return fall * (1.0 - min(1.0, elapsed / span))
    if t.chain_fall > 0:
        return np.maximum(0.0, fall - elapsed / t.chain_fall)
    return np.maximum(0.0, fall - free_fall_cells(elapsed))


def settle_offsets(player, frame):
    """Remaining fall (cells) of a split pair's loose blob: Tsu's free-fall curve (sped up by
    Timing.split_speed), then the blob rests through the bounce."""
    t = player.m.timing
    fall = player.fall.astype(np.float32)
    elapsed = max(0, frame - player.phase_start)
    if not t.use_tables:
        span = max(1, player.phase_end - player.phase_start)
        return fall * (1.0 - min(1.0, elapsed / span))
    speed = t.split_speed if t.split_speed > 0 else 1.0
    return np.maximum(0.0, fall - free_fall_cells(elapsed * speed - SPLIT_DELAY))


def draw_player(p: QPainter, x0, y0, cell, player, frame, name="", tag=None, tag_color=None, ghost=None,
                trigger=None, popup=None, result=None, show_piece=True, timing_fall=24):
    """One player's whole field from live engine state."""
    fp = FieldPainter(p, x0, y0, cell)
    fp.background()
    ph = player.phase
    span = max(1, player.phase_end - player.phase_start)
    prog = min(1.0, max(0.0, (frame - player.phase_start) / span))
    if ph == PH_POP:
        fp.cells(player.board, mark=player.mark, pop_prog=prog)
    elif ph == PH_GARBAGE:
        fp.cells(player.board, offset=garbage_offsets(player, frame))
    elif ph == PH_DROP:
        fp.cells(player.board, offset=drop_offsets(player, frame))
    elif ph == PH_SETTLE:
        fp.cells(player.board, offset=settle_offsets(player, frame))
    else:
        fp.cells(player.board)
    if trigger:
        for cx_, cy_ in trigger["cells"]:
            fp.outline(cx_, cy_, with_alpha(theme.INK, 0.9), max(2.0, cell * 0.07))
        core_h = int((player.board[trigger["x"]] != 0).sum())
        for k in range(trigger["need"]):
            if core_h + k < VIS:
                fp.ghost(trigger["x"], core_h + k, trigger["color"], "+", 0.75)
    if ghost:
        for i, cells in enumerate(ghost):
            for col, row, colour in cells:
                fp.ghost(col, row, colour, str(i + 1) if len(ghost) > 1 else None, 0.95 if i == 0 else 0.55)
    pc = player.piece
    if show_piece and ph == PH_FALL and pc is not None:
        for cx_, cy_, colour in pc.cells():
            if cy_ <= H:
                fp.blob(cx_, cy_, colour)
        fp.outline(pc.x, pc.y, with_alpha(theme.INK, 0.5), 1.5)
    if popup:
        text, f0 = popup
        age = frame - f0
        if 0 <= age < 70:
            a = 1.0 if age < 45 else 1.0 - (age - 45) / 25.0
            p.setFont(font(cell * 0.85, True))
            r = fp.rect()
            rr = QRectF(r.left(), r.top() + r.height() * 0.3 - age * 0.3, r.width(), cell * 1.4)
            p.setPen(with_alpha(QColor("#000000"), a * 0.6))
            p.drawText(rr.translated(2, 2), Qt.AlignCenter, text)
            p.setPen(with_alpha(theme.WARN, a))
            p.drawText(rr, Qt.AlignCenter, text)
    if result:
        r = fp.rect()
        p.setPen(Qt.NoPen)
        p.setBrush(with_alpha(QColor("#000000"), 0.62))
        p.drawRoundedRect(r, 6, 6)
        text, colour = result
        p.setPen(colour)
        p.setFont(font(cell * 1.1, True))
        p.drawText(r, Qt.AlignCenter, text)
    return fp
