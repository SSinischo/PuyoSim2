"""Drawing of boards: fields, blobs, the active piece, ghosts, garbage indicators and popups."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QFont, QPainterPath, QRadialGradient, QLinearGradient

from .. import core
from ..engine import PH_FALL, PH_SETTLE, PH_POP, PH_DROP, PH_GARBAGE, DX
from ..rules import W, H, VIS, MOVE_X, MOVE_ROT, SPAWN_X, SPLIT_DELAY, garbage_fall_cells, free_fall_cells
from . import theme

# the pop animation as fractions of the pop phase (measured on Puyo Puyo Tetris 2, 47 frames: the group
# blinks for ~16 frames, stays lit for ~18, bursts, and is gone ~7 frames before the blobs above fall)
POP_BLINK, POP_BURST, POP_GONE = 0.34, 0.72, 0.86

# smooth pop-preview pulse period in 60 fps frames (~0.53 s per cycle)
POP_PREVIEW_PERIOD = 32.0


def font(size, bold=False):
    f = QFont("Segoe UI")
    f.setPixelSize(max(8, int(size)))
    f.setBold(bold)
    return f


def with_alpha(c: QColor, a: float) -> QColor:
    q = QColor(c)
    q.setAlphaF(max(0.0, min(1.0, a)))
    return q


def mix_color(c1: QColor, c2: QColor, k: float) -> QColor:
    """Linearly blend two opaque colours without introducing semi-transparent overlays."""
    k = max(0.0, min(1.0, k))
    return QColor(
        int(round(c1.red() + (c2.red() - c1.red()) * k)),
        int(round(c1.green() + (c2.green() - c1.green()) * k)),
        int(round(c1.blue() + (c2.blue() - c1.blue()) * k)),
    )


class FieldPainter:
    """Draws one 6x12 field (plus the dim hidden row) inside a rectangle."""

    def __init__(self, p: QPainter, x0: float, y0: float, cell: float):
        self.p = p
        self.x0 = x0
        self.y0 = y0            # top of the hidden row strip
        self.c = cell
        self.nuisance_blocks = False    # nuisance drawn as blocks (sent by a falling-block opponent)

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
        outer = r.adjusted(-5, -5, 5, 5)
        # subtle outer frame
        p.setPen(QPen(QColor("#2c374c"), 1.5))
        p.setBrush(QColor("#141a26"))
        p.drawRoundedRect(outer, 10, 10)
        # rich vertical well gradient
        grad = QLinearGradient(r.left(), r.top(), r.left(), r.bottom())
        grad.setColorAt(0.0, QColor("#080c13"))
        grad.setColorAt(1.0, QColor("#0e1420"))
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(r.adjusted(-2, -2, 2, 2), 7, 7)
        # subtle danger tint on the top visible row
        top_row = QRectF(r.left(), r.top(), r.width(), c)
        p.setBrush(with_alpha(theme.BAD, 0.05))
        p.drawRect(top_row)
        # crisp subtle grid
        p.setPen(QPen(with_alpha(theme.GRID, 0.75), 1))
        for i in range(1, W):
            x = self.x0 + i * c
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        for j in range(1, VIS):
            y = r.top() + j * c
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        # the spawn cell: filling it loses the game
        m = c * 0.28
        sx, sy = self.cx(SPAWN_X), self.cy(VIS - 1)
        p.setPen(QPen(with_alpha(theme.BAD, 0.22), max(4.0, c * 0.14), Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(sx - m, sy - m), QPointF(sx + m, sy + m))
        p.drawLine(QPointF(sx - m, sy + m), QPointF(sx + m, sy - m))
        p.setPen(QPen(with_alpha(theme.BAD, 0.72), max(1.8, c * 0.065), Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(sx - m, sy - m), QPointF(sx + m, sy + m))
        p.drawLine(QPointF(sx - m, sy + m), QPointF(sx + m, sy - m))

    def _blob_rim(self, col, row, colour, alpha=1.0, scale=1.0, glow=0.0):
        """Dark outer outline pass for a blob (drawn before bridges/bodies so groups fuse cleanly)."""
        p, c = self.p, self.c
        x, y = self.cx(col), self.cy(row)
        r = c * 0.455 * scale + max(1.0, c * 0.035)
        if row >= VIS - 0.01:
            alpha *= 0.4
        base = theme.BLOB.get(int(colour), theme.MUTED)
        rim = mix_color(base.darker(240), base.lighter(135), glow * 0.65) if glow > 0 else base.darker(240)
        p.setPen(Qt.NoPen)
        p.setBrush(with_alpha(rim, alpha * 0.92))
        p.drawEllipse(QPointF(x, y), r, r * 0.97)

    def _link_rim(self, col, row, col2, row2, colour, alpha=1.0, glow=0.0):
        """Dark outer outline pass for a bridge between two touching same-color blobs."""
        p, c = self.p, self.c
        base = theme.BLOB.get(int(colour), theme.MUTED)
        rim = mix_color(base.darker(240), base.lighter(135), glow * 0.65) if glow > 0 else base.darker(240)
        x1, y1, x2, y2 = self.cx(col), self.cy(row), self.cx(col2), self.cy(row2)
        t = c * 0.30 + max(1.0, c * 0.035)
        p.setPen(Qt.NoPen)
        p.setBrush(with_alpha(rim, alpha * 0.92))
        if x1 == x2:
            p.drawRect(QRectF(x1 - t, min(y1, y2), 2 * t, abs(y2 - y1)))
        else:
            p.drawRect(QRectF(min(x1, x2), y1 - t, abs(x2 - x1), 2 * t))

    def blob(self, col, row, colour, alpha=1.0, scale=1.0, glow=0.0, outlined=True):
        """A glossy jelly Puyo centred on a (possibly fractional) cell; glow (0-1) brightens it solidly."""
        p, c = self.p, self.c
        x, y = self.cx(col), self.cy(row)
        rx = c * 0.455 * scale
        ry = c * 0.44 * scale
        base = theme.BLOB.get(int(colour), theme.MUTED)
        if row >= VIS - 0.01:
            alpha *= 0.4                      # hidden row
        p.setPen(Qt.NoPen)
        if colour == 6 and self.nuisance_blocks:
            # as in Puyo Puyo Tetris 2, garbage from a falling-block player lands as blocks
            draw_block_cell(p, x, y, c * 0.47 * scale, alpha, glow)
            return
        if colour == 6:
            # clean translucent crystal/glass nuisance puyo
            white = QColor("#ffffff")
            c0 = mix_color(QColor("#e8f1fb"), white, glow * 0.75)
            c1 = mix_color(QColor("#92a6bf"), white, glow * 0.65)
            c2 = mix_color(QColor("#526378"), QColor("#c8ddf2"), glow * 0.65)
            c3 = mix_color(QColor("#364354"), QColor("#9cb8d6"), glow * 0.65)
            grad = QRadialGradient(x - rx * 0.25, y - ry * 0.28, rx * 1.35)
            grad.setColorAt(0.0, with_alpha(c0, alpha * 0.88))
            grad.setColorAt(0.45, with_alpha(c1, alpha * 0.75))
            grad.setColorAt(0.85, with_alpha(c2, alpha * 0.90))
            grad.setColorAt(1.0, with_alpha(c3, alpha * 0.96))
            p.setBrush(grad)
            p.setPen(QPen(with_alpha(mix_color(QColor("#c7d8ed"), white, glow * 0.6), alpha * 0.82),
                          max(1.2, c * 0.045)))
            p.drawEllipse(QPointF(x, y), rx * 0.96, ry * 0.96)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(with_alpha(QColor("#dce8f6"), alpha * 0.45), max(1.0, c * 0.035)))
            p.drawEllipse(QPointF(x, y), rx * 0.60, ry * 0.60)
            p.setPen(Qt.NoPen)
            p.setBrush(with_alpha(white, alpha * 0.75))
            p.drawEllipse(QPointF(x - rx * 0.30, y - ry * 0.32), rx * 0.26, ry * 0.17)
            return

        if outlined:
            self._blob_rim(col, row, colour, alpha, scale, glow)

        # glossy 3D jelly body (glow blends solidly toward white with zero transparency overlay)
        white = QColor("#ffffff")
        lit = mix_color(base, white, glow * 0.78) if glow > 0 else base
        hi = mix_color(base.lighter(152), white, glow * 0.85) if glow > 0 else base.lighter(152)
        mid = mix_color(base.darker(132), white, glow * 0.62) if glow > 0 else base.darker(132)
        deep = mix_color(base.darker(162), white, glow * 0.48) if glow > 0 else base.darker(162)

        grad = QRadialGradient(x - rx * 0.28, y - ry * 0.30, rx * 1.38)
        grad.setColorAt(0.0, with_alpha(hi, alpha))
        grad.setColorAt(0.42, with_alpha(lit, alpha))
        grad.setColorAt(0.84, with_alpha(mid, alpha))
        grad.setColorAt(1.0, with_alpha(deep, alpha))
        p.setBrush(grad)
        p.drawEllipse(QPointF(x, y), rx, ry)

        # subtle bottom bounce-light for jelly depth
        p.setBrush(with_alpha(hi, alpha * 0.28))
        p.drawEllipse(QPointF(x, y + ry * 0.52), rx * 0.50, ry * 0.19)

        # top-left glossy specular shine + tiny sparkle dot
        p.setBrush(with_alpha(white, alpha * 0.62))
        p.drawEllipse(QPointF(x - rx * 0.30, y - ry * 0.34), rx * 0.27, ry * 0.17)
        p.setBrush(with_alpha(white, alpha * 0.88))
        p.drawEllipse(QPointF(x - rx * 0.43, y - ry * 0.20), rx * 0.08, ry * 0.08)

    def _draw_pop_burst(self, col, row, colour, k: float):
        """Crisp burst ring + shrinking core + flying droplets for a popping blob (k in 0..1)."""
        p, c = self.p, self.c
        x, y = self.cx(col), self.cy(row)
        r = c * 0.45
        base = theme.BLOB.get(int(colour), theme.MUTED)
        bright = QColor("#e8f4ff") if colour == 6 else base.lighter(145)
        white = QColor("#ffffff")
        fade = max(0.0, 1.0 - k)

        # shrinking bright core in the first half of the burst
        if k < 0.55:
            ck = 1.0 - k / 0.55
            cr = r * 0.72 * ck
            p.setPen(Qt.NoPen)
            p.setBrush(mix_color(bright, white, 0.55))
            p.drawEllipse(QPointF(x, y), cr, cr)

        # single clean expanding shockwave ring
        ring_r = r * (0.55 + 0.85 * k)
        ring_w = max(0.8, c * 0.085 * fade)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(with_alpha(bright, fade * 0.92), ring_w))
        p.drawEllipse(QPointF(x, y), ring_r, ring_r)

        # 6 crisp outward droplets that shrink to zero
        drop_r = r * 0.22 * fade
        if drop_r >= 0.6:
            dist = r * (0.30 + 1.02 * k)
            p.setPen(Qt.NoPen)
            p.setBrush(mix_color(base, white, 0.35))
            for i in range(6):
                ang = i * (np.pi / 3.0) + np.pi / 6.0
                dx = x + dist * np.cos(ang)
                dy = y + dist * np.sin(ang)
                p.drawEllipse(QPointF(dx, dy), drop_r, drop_r)

    def link(self, col, row, col2, row2, colour, alpha=1.0, glow=0.0):
        """A shaded jelly bridge between two touching blobs of one colour."""
        p, c = self.p, self.c
        base = theme.BLOB.get(int(colour), theme.MUTED)
        white = QColor("#ffffff")
        hi = mix_color(base.lighter(115), white, glow * 0.78) if glow > 0 else base.lighter(115)
        lit = mix_color(base, white, glow * 0.72) if glow > 0 else base
        lo = mix_color(base.darker(145), white, glow * 0.55) if glow > 0 else base.darker(145)
        x1, y1, x2, y2 = self.cx(col), self.cy(row), self.cx(col2), self.cy(row2)
        t = c * 0.30
        p.setPen(Qt.NoPen)
        if x1 == x2:
            r = QRectF(x1 - t, min(y1, y2), 2 * t, abs(y2 - y1))
            grad = QLinearGradient(r.left(), r.top(), r.right(), r.top())
            grad.setColorAt(0.0, with_alpha(lo, alpha))
            grad.setColorAt(0.35, with_alpha(hi, alpha))
            grad.setColorAt(0.70, with_alpha(lit, alpha))
            grad.setColorAt(1.0, with_alpha(lo, alpha))
        else:
            r = QRectF(min(x1, x2), y1 - t, abs(x2 - x1), 2 * t)
            grad = QLinearGradient(r.left(), r.top(), r.left(), r.bottom())
            grad.setColorAt(0.0, with_alpha(hi, alpha))
            grad.setColorAt(0.55, with_alpha(lit, alpha))
            grad.setColorAt(1.0, with_alpha(lo, alpha))
        p.setBrush(grad)
        p.drawRect(r)

    def cells(self, board, mark=None, fall=None, fall_prog=1.0, pop_prog=None, offset=None,
              preview=None, preview_glow=0.0):
        """All settled blobs. fall/fall_prog animate drops (linearly), or offset[x, y] gives each
        blob's remaining fall in cells directly; mark/pop_prog animate a pop; preview/preview_glow
        smoothly highlight groups about to pop from the falling piece."""
        b = board
        if offset is None and fall is not None and fall_prog < 1.0:
            offset = fall * (1.0 - fall_prog)
        moving = offset is not None
        bursting = pop_prog is not None and pop_prog >= POP_BURST
        has_preview = preview is not None and preview_glow > 0.0

        def is_marked(x, y):
            return mark is not None and bool(mark[x, y]) and pop_prog is not None

        def cell_look(x, y, mk):
            if mk:
                return self._pop_look(pop_prog)
            if has_preview and bool(preview[x, y]):
                return 1.0, preview_glow
            return 1.0, 0.0

        # Pass 1: outer dark silhouette for resting blobs and their bridges so connected groups fuse cleanly
        for x in range(W):
            for y in range(VIS):
                col = b[x, y]
                if col == 0 or col == 6:
                    continue
                if moving and offset[x, y] > 0:
                    continue
                mk = is_marked(x, y)
                if mk and bursting:
                    continue
                s, g = cell_look(x, y, mk)
                self._blob_rim(x, y, col, 1.0, s, g)
                if x + 1 < W and b[x + 1, y] == col and not (moving and offset[x + 1, y] > 0):
                    if not (bursting and is_marked(x + 1, y)):
                        self._link_rim(x, y, x + 1, y, col, 1.0, g)
                if y + 1 < VIS and b[x, y + 1] == col and not (moving and offset[x, y + 1] > 0):
                    if not (bursting and is_marked(x, y + 1)):
                        self._link_rim(x, y, x, y + 1, col, 1.0, g)

        # Pass 2: shaded jelly bridges between resting same-colour blobs
        for x in range(W):
            for y in range(VIS):
                col = b[x, y]
                if col == 0 or col == 6:
                    continue
                if moving and offset[x, y] > 0:
                    continue
                mk = is_marked(x, y)
                if mk and bursting:
                    continue
                _, g = cell_look(x, y, mk)
                if x + 1 < W and b[x + 1, y] == col and not (moving and offset[x + 1, y] > 0):
                    if not (bursting and is_marked(x + 1, y)):
                        self.link(x, y, x + 1, y, col, 1.0, g)
                if y + 1 < VIS and b[x, y + 1] == col and not (moving and offset[x, y + 1] > 0):
                    if not (bursting and is_marked(x, y + 1)):
                        self.link(x, y, x, y + 1, col, 1.0, g)

        # Pass 3: glossy blob bodies (or crisp burst particles for bursting pops)
        for x in range(W):
            for y in range(H):
                col = b[x, y]
                if col == 0:
                    continue
                yy = float(y)
                is_moving = moving and offset[x, y] > 0
                if is_moving:
                    yy = y + float(offset[x, y])
                    if yy > H - 0.4:
                        continue
                mk = is_marked(x, y)
                if mk and bursting:
                    if pop_prog < POP_GONE:
                        k = (pop_prog - POP_BURST) / (POP_GONE - POP_BURST)
                        self._draw_pop_burst(x, yy, col, k)
                    continue
                s, g = cell_look(x, y, mk)
                already_rimmed = (col != 6) and (y < VIS) and (not is_moving)
                self.blob(x, yy, col, 1.0, s, g, outlined=not already_rimmed)

    @staticmethod
    def _pop_look(t):
        """(scale, glow) of a popping blob before the burst: solid bright flash, then luminous swell."""
        if t < POP_BLINK:
            lit = int(t * 24) % 2 == 0
            return (1.04, 0.58) if lit else (1.0, 0.0)
        u = min(1.0, (t - POP_BLINK) / (POP_BURST - POP_BLINK))
        return 1.0 + 0.12 * u, 0.35 + 0.52 * u

    def ghost(self, col, row, colour, label=None, alpha=0.9):
        p, c = self.p, self.c
        if row >= H:
            return
        x, y = self.cx(col), self.cy(row)
        r = c * 0.41
        base = theme.BLOB.get(int(colour), theme.MUTED)
        p.setBrush(with_alpha(base, 0.18 * alpha))
        pen = QPen(with_alpha(base.lighter(135), alpha), max(1.6, c * 0.065))
        pen.setStyle(Qt.DashLine)
        p.setPen(pen)
        p.drawEllipse(QPointF(x, y), r, r)
        if label:
            p.setPen(with_alpha(theme.INK, alpha))
            p.setFont(font(c * 0.36, True))
            p.drawText(QRectF(x - r, y - r, 2 * r, 2 * r), Qt.AlignCenter, label)

    def landing_hint(self, col, row, colour, alpha=0.45, glow=0.0):
        """Subtle translucent landing ring showing where an active falling blob will settle."""
        p, c = self.p, self.c
        if row >= VIS:
            return
        x, y = self.cx(col), self.cy(row)
        r = c * 0.36
        base = theme.BLOB.get(int(colour), theme.MUTED)
        lit = mix_color(base.lighter(130), QColor("#ffffff"), glow * 0.65) if glow > 0 else base.lighter(130)
        fill = mix_color(base, QColor("#ffffff"), glow * 0.5) if glow > 0 else base
        a = min(1.0, alpha + glow * 0.45)
        p.setBrush(with_alpha(fill, (0.12 + 0.22 * glow) * a))
        p.setPen(QPen(with_alpha(lit, a), max(1.2, c * (0.045 + 0.025 * glow))))
        p.drawEllipse(QPointF(x, y), r, r)

    def outline(self, col, row, colour: QColor, width=2.5):
        p, c = self.p, self.c
        x, y = self.cx(col), self.cy(row)
        r = c * 0.48
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(colour, width))
        p.drawEllipse(QPointF(x, y), r, r)


def draw_name_header(p: QPainter, x0, y, width, cell, name, active=True):
    """A field's name header: full board width, wrapped onto multiple lines instead of elided."""
    h = cell * 1.0
    p.setPen(theme.INK if active else theme.INK2)
    p.setFont(font(cell * 0.42, True))
    p.drawText(QRectF(x0, y, width, h), Qt.AlignLeft | Qt.AlignBottom | Qt.TextWordWrap, name)


def draw_score_footer(p: QPainter, x0, y, width, cell, score, active=True, accent: QColor | None = None):
    """A field's score plate directly below the board: muted label left, bold score right-aligned."""
    h = cell * 0.82
    r = QRectF(x0, y, width, h)
    border = accent if accent is not None else QColor("#283347")
    p.setPen(QPen(border, max(1.0, cell * (0.045 if accent is not None else 0.035))))
    p.setBrush(QColor("#111722"))
    p.drawRoundedRect(r, cell * 0.16, cell * 0.16)

    pad = cell * 0.22
    inner = r.adjusted(pad, 0, -pad, 0)
    p.setPen(theme.INK2)
    p.setFont(font(cell * 0.29, True))
    p.drawText(inner, Qt.AlignLeft | Qt.AlignVCenter, "SCORE")

    p.setPen(theme.INK if active else theme.INK2)
    p.setFont(font(cell * 0.54, True))
    p.drawText(inner, Qt.AlignRight | Qt.AlignVCenter, f"{score:,}")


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


NEXT_PAIR_RIGHT = 0.65          # the queue stands this far right of a field, in cells
NEXT_PAIR_PITCH = 1.62          # distance between its smaller pairs


def draw_next_queue(p: QPainter, nx, top, cell, pairs, toward=1, now=False):
    """The NEXT column of the VS page, the replays and the Puyo Lab: the pair that spawns next, boxed and full size, and
    the later ones smaller and dimmer below it, nudged ``toward`` the middle of the screen (+1 right, -1 left).
    ``now`` marks the first pair as the one in play (the lab's editor). Returns the pairs' boxes."""
    c = cell
    if not pairs:
        return []
    box = QRectF(nx - c * 0.2, top + c * 1.4, c * 1.4, c * 2.4)
    p.setPen(theme.ACCENT if now else theme.INK2)
    p.setFont(font(c * 0.31, True))
    p.drawText(QRectF(box.left(), top + c * 0.9, box.width(), c * 0.45), Qt.AlignCenter, "NOW" if now else "NEXT")
    grad = QLinearGradient(box.left(), box.top(), box.left(), box.bottom())
    grad.setColorAt(0.0, QColor("#171e2b"))
    grad.setColorAt(1.0, QColor("#101520"))
    p.setPen(QPen(theme.ACCENT if now else QColor("#334159"), max(1.4, c * 0.048)))
    p.setBrush(grad)
    p.drawRoundedRect(box, c * 0.24, c * 0.24)
    draw_pair(p, nx, top + 1.6 * c, c, pairs[0])
    boxes = [box]
    s = 0.64
    sx = nx + (1 - s) * c / 2 + toward * 0.24 * c
    for k, pair in enumerate(pairs[1:]):
        y = top + c * (4.02 + k * NEXT_PAIR_PITCH)
        sub_box = QRectF(sx - c * 0.12, y, c * s + c * 0.24, c * s * 2 + c * 0.24)
        p.setPen(QPen(QColor("#232d3f"), max(1.0, c * 0.035)))
        p.setBrush(with_alpha(QColor("#111622"), 0.85))
        p.drawRoundedRect(sub_box, c * 0.18, c * 0.18)
        draw_pair(p, sx, y + 0.12 * c, c * s, pair, 0.72)
        boxes.append(sub_box)
    return boxes


def next_queue_height(n: int) -> float:
    """Height of a queue of n pairs in cells, from the field's hidden row down."""
    return 3.85 if n <= 1 else 4.02 + (n - 2) * NEXT_PAIR_PITCH + 1.55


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


BLOCK = QColor("#9aa3b0")          # garbage sent by a falling-block player, as blocks


def draw_block_cell(p: QPainter, x: float, y: float, half: float, alpha: float = 1.0, glow: float = 0.0):
    """A bevelled grey block centred on (x, y): a nuisance blob that a falling-block player sent."""
    r = QRectF(x - half, y - half, 2 * half, 2 * half)
    base = mix_color(BLOCK, QColor("#ffffff"), glow * 0.7) if glow > 0 else BLOCK
    p.setPen(QPen(with_alpha(base.darker(210), alpha * 0.9), max(1.0, half * 0.08)))
    p.setBrush(with_alpha(base, alpha))
    p.drawRoundedRect(r, half * 0.22, half * 0.22)
    p.setPen(Qt.NoPen)
    p.setBrush(with_alpha(base.lighter(135), alpha * 0.85))
    p.drawRect(QRectF(r.left() + half * 0.12, r.top() + half * 0.1, r.width() - half * 0.24, half * 0.3))
    p.setBrush(with_alpha(base.darker(135), alpha * 0.75))
    p.drawRect(QRectF(r.left() + half * 0.12, r.bottom() - half * 0.36, r.width() - half * 0.24, half * 0.26))
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(with_alpha(base.darker(150), alpha * 0.6), max(1.0, half * 0.07)))
    p.drawRoundedRect(r.adjusted(half * 0.42, half * 0.42, -half * 0.42, -half * 0.42), half * 0.1, half * 0.1)


def draw_garbage_icon(p: QPainter, kind: str, x: float, y: float, r: float, alpha: float = 1.0,
                      blocks: bool = False):
    """One tray icon centred on (x, y), r = half the slot size; blocks: small and large drawn as blocks
    (garbage from a falling-block opponent)."""
    p.setPen(Qt.NoPen)
    if blocks and kind in ("small", "large"):
        draw_block_cell(p, x, y, r * (0.5 if kind == "small" else 0.8), alpha, glow=0.25 if kind == "large" else 0.0)
    elif kind in ("small", "large"):
        rr = r * (0.58 if kind == "small" else 0.92)
        grad = QRadialGradient(x - rr * 0.25, y - rr * 0.25, rr * 1.35)
        grad.setColorAt(0.0, with_alpha(QColor("#e8f1fb"), alpha * 0.85))
        grad.setColorAt(0.55, with_alpha(QColor("#8ea3bd"), alpha * 0.78))
        grad.setColorAt(1.0, with_alpha(QColor("#435266"), alpha * 0.95))
        p.setBrush(grad)
        p.setPen(QPen(with_alpha(QColor("#c7d8ed"), alpha * 0.85), max(1.1, rr * 0.14)))
        p.drawEllipse(QPointF(x, y), rr, rr)
        p.setPen(Qt.NoPen)
        p.setBrush(with_alpha(QColor("#ffffff"), alpha * 0.72))
        p.drawEllipse(QPointF(x - rr * 0.28, y - rr * 0.28), rr * 0.24, rr * 0.16)
    elif kind == "rock":
        pts = [(-0.9, 0.55), (-0.75, -0.35), (-0.25, -0.85), (0.45, -0.75), (0.9, -0.15), (0.8, 0.6), (0.1, 0.85)]
        path = QPainterPath()
        path.moveTo(QPointF(x + pts[0][0] * r, y + pts[0][1] * r))
        for px, py in pts[1:]:
            path.lineTo(QPointF(x + px * r, y + py * r))
        path.closeSubpath()
        grad = QRadialGradient(x - r * 0.25, y - r * 0.25, r * 1.4)
        grad.setColorAt(0.0, with_alpha(ROCK.lighter(145), alpha))
        grad.setColorAt(0.6, with_alpha(ROCK, alpha))
        grad.setColorAt(1.0, with_alpha(ROCK.darker(150), alpha))
        p.setBrush(grad)
        p.setPen(QPen(with_alpha(ROCK.darker(190), alpha * 0.9), max(1.0, r * 0.08)))
        p.drawPath(path)
        p.setPen(Qt.NoPen)
        p.setBrush(with_alpha(ROCK.lighter(165), alpha * 0.8))
        p.drawEllipse(QPointF(x - r * 0.28, y - r * 0.34), r * 0.26, r * 0.16)
    elif kind == "star":
        p.setBrush(with_alpha(GOLD, alpha))
        p.setPen(QPen(with_alpha(GOLD.darker(155), alpha * 0.85), max(1.0, r * 0.08)))
        p.drawPath(_star_path(x, y, r * 0.98))
    elif kind == "moon":
        full = QPainterPath()
        full.addEllipse(QPointF(x, y), r * 0.88, r * 0.88)
        bite = QPainterPath()
        bite.addEllipse(QPointF(x + r * 0.42, y - r * 0.22), r * 0.72, r * 0.72)
        p.setBrush(with_alpha(GOLD, alpha))
        p.setPen(QPen(with_alpha(GOLD.darker(155), alpha * 0.85), max(1.0, r * 0.08)))
        p.drawPath(full.subtracted(bite))
    elif kind == "crown":
        pts = [(-0.85, 0.6), (-0.95, -0.55), (-0.45, -0.05), (0.0, -0.8), (0.45, -0.05), (0.95, -0.55), (0.85, 0.6)]
        path = QPainterPath()
        path.moveTo(QPointF(x + pts[0][0] * r, y + pts[0][1] * r))
        for px, py in pts[1:]:
            path.lineTo(QPointF(x + px * r, y + py * r))
        path.closeSubpath()
        p.setBrush(with_alpha(GOLD, alpha))
        p.setPen(QPen(with_alpha(GOLD.darker(155), alpha * 0.85), max(1.0, r * 0.08)))
        p.drawPath(path)
        p.setPen(Qt.NoPen)
        p.setBrush(with_alpha(theme.BLOB[1], alpha))
        p.drawEllipse(QPointF(x, y + r * 0.22), r * 0.16, r * 0.16)


def draw_garbage_indicator(p: QPainter, rect: QRectF, ready: int, incoming: int, cell: float,
                           blocks: bool = False, anim=None):
    """Pending garbage above a field as a Puyo Puyo 2 style tray (small 1, large 6, rock 30, star 180,
    moon 360, crown 720; at most six icons). On a falling-block field the same icons count lines, as in
    Puyo Puyo Tetris (seven lines at most rise at once: one large and one small). Icons covering garbage
    that can fall now are solid; the part still being sent by a running chain is faded. The exact total is
    printed at the right. blocks: small and large icons drawn as blocks (sent by a falling-block player).
    anim (progress 0..1, (ready, incoming) before): the tray is changing, as in Puyo Puyo Tetris 2 the old
    icons slide in to the centre, then the new ones slide out of it."""
    squeeze = 0.0
    if anim is not None:
        k, before = anim
        if k < 0.5:
            ready, incoming = before
            squeeze = k / 0.5
        else:
            squeeze = 1.0 - (k - 0.5) / 0.5
        squeeze = squeeze * squeeze * (3 - 2 * squeeze)
    total = ready + incoming
    if total <= 0:
        return
    count_w = cell * 0.85
    slot = min((rect.width() - count_w) / TRAY_SLOTS, rect.height())
    r = slot * 0.46
    cy = rect.center().y()
    icons = garbage_icons(total)
    mid = rect.left() + len(icons) * slot / 2
    acc = 0
    for k, (val, kind) in enumerate(icons):
        acc += val
        a = 1.0 if acc <= ready else 0.45
        x = rect.left() + (k + 0.5) * slot
        draw_garbage_icon(p, kind, x + (mid - x) * squeeze, cy, r * (1.0 - 0.25 * squeeze), a, blocks)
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


def pop_preview(board, pc):
    """Mark array (W, H) of coloured blobs (1 = popping) that would pop if ``pc`` dropped from its
    current column and rotation, or None when dropping now would not pop any group."""
    if pc is None:
        return None
    x, rot = int(pc.x), int(pc.rot)
    x2 = x + DX[rot]
    if not (0 <= x < W and 0 <= x2 < W):
        return None
    b = np.ascontiguousarray(board, dtype=np.int8).copy()
    hs = np.zeros(W, dtype=np.int32)
    core.get_heights(b, hs)
    core.place(b, hs, x, rot, pc.ca, pc.cc)
    mark = np.zeros((W, H), dtype=np.int8)
    _, popped = core.find_pops(b, mark, 1)
    if popped == 0:
        return None
    return (mark == 1).astype(np.int8)


def draw_styled_text(p: QPainter, cx: float, cy: float, text: str, f: QFont, fill: QColor,
                     outline: QColor = QColor("#070a10"), outline_w: float = 3.0, alpha: float = 1.0,
                     scale: float = 1.0, angle: float = 0.0, max_width: float | None = None,
                     top_color: QColor | None = None, shadow_offset: float = 2.0):
    """Draw centred, outlined, optionally gradient-filled arcade text with scale/rotation."""
    if not text or alpha <= 0.0:
        return
    path = QPainterPath()
    path.addText(0.0, 0.0, f, text)
    br = path.boundingRect()
    if br.isEmpty():
        return
    fit = min(1.0, max_width / br.width()) if (max_width and br.width() > max_width) else 1.0
    path.translate(-br.center().x(), -br.center().y())
    p.save()
    p.translate(cx, cy)
    if angle:
        p.rotate(angle)
    s = scale * fit
    if s != 1.0:
        p.scale(s, s)
    if shadow_offset:
        p.save()
        p.translate(shadow_offset / max(0.25, s), shadow_offset / max(0.25, s))
        p.setPen(Qt.NoPen)
        p.setBrush(with_alpha(QColor("#000000"), alpha * 0.58))
        p.drawPath(path)
        p.restore()
    if outline_w > 0:
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(with_alpha(outline, alpha), outline_w / max(0.5, fit),
                      Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(path)
    if top_color is not None:
        grad = QLinearGradient(0.0, -br.height() * 0.5, 0.0, br.height() * 0.5)
        grad.setColorAt(0.0, with_alpha(top_color, alpha))
        grad.setColorAt(1.0, with_alpha(fill, alpha))
        p.setBrush(grad)
    else:
        p.setBrush(with_alpha(fill, alpha))
    p.setPen(Qt.NoPen)
    p.drawPath(path)
    p.restore()


def draw_countdown(p: QPainter, rect: QRectF, cell: float, text: str, prog: float):
    """One step of the countdown ("3", "2", "1", "GO!") over a field; prog runs from 0 to 1 within the step."""
    go = text == "GO!"
    scale = 1.3 - 0.3 * min(1.0, prog * 4)            # each number lands big, then settles
    alpha = 1.0 if prog < 0.7 else max(0.0, 1.0 - (prog - 0.7) / 0.3)
    if not go:
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 110))
        p.drawRoundedRect(rect.adjusted(-4, -4, 4, 4), 8, 8)
    p.setFont(font(cell * (1.55 if go else 2.8) * scale, True))
    p.setPen(QColor(0, 0, 0, int(150 * alpha)))
    p.drawText(rect.translated(3, 3), Qt.AlignCenter, text)
    p.setPen(with_alpha(theme.GOOD if go else theme.WARN, alpha))
    p.drawText(rect, Qt.AlignCenter, text)


STILL_AGE = 44          # a popup of this age has stopped growing and has not begun to fade


def popup_frame(popup, frame: int, still: bool) -> int:
    """The frame to draw a popup at. Without animations it stands still while the session shows it."""
    if not still:
        return frame
    return int(popup["frame"] if isinstance(popup, dict) else popup[1]) + STILL_AGE


def puyo_popup_state(fp: FieldPainter, popup, frame: int):
    """Compute Puyo popup geometry, color, scale, and alpha for ``frame`` (or None if expired)."""
    if isinstance(popup, dict):
        text = popup.get("text", "")
        f0 = int(popup.get("frame", 0))
        col = popup.get("col")
        row = popup.get("row")
        color_id = popup.get("color")
        chain = int(popup.get("chain", 1) or 1)
    else:
        text, f0 = popup
        col = row = color_id = None
        chain = 1
    age = frame - f0
    if not text or age < 0 or age >= 70:
        return None
    alpha = 1.0 if age < 45 else 1.0 - (age - 45) / 25.0
    t = min(1.0, age / 70.0)
    ease_out = 1.0 - (1.0 - t) * (1.0 - t)
    pop_scale = 1.22 - 0.22 * min(1.0, age / 8.0)
    cell = fp.c
    r = fp.rect()
    size_mult = min(0.86, 0.72 + 0.03 * max(0, chain - 1))
    f = font(cell * size_mult, True)
    path = QPainterPath()
    path.addText(0.0, 0.0, f, text)
    br = path.boundingRect()
    max_w = r.width() * 0.92
    fit = min(1.0, max_w / br.width()) if (br.width() > max_w and br.width() > 0) else 1.0
    half_w = br.width() * fit * 0.5
    half_h = br.height() * fit * 0.5
    pad = cell * 0.16
    if col is not None and row is not None:
        # Puyo Puyo 2 style: originate at the popped group's centroid and float upward
        cx = fp.cx(float(col))
        cy = fp.cy(float(row)) - cell * 1.65 * ease_out
    else:
        cx = r.center().x()
        cy = r.top() + r.height() * 0.35 - cell * 0.9 * ease_out
    if half_w * 2.0 + 2.0 * pad >= r.width():
        cx = r.center().x()
    else:
        cx = max(r.left() + half_w + pad, min(r.right() - half_w - pad, cx))
    cy = max(r.top() + half_h + pad, min(r.bottom() - half_h - pad, cy))
    base = theme.BLOB.get(int(color_id), theme.WARN) if color_id is not None else theme.WARN
    return {
        "text": text,
        "cx": cx,
        "cy": cy,
        "font": f,
        "scale": pop_scale,
        "alpha": alpha,
        "color": base,
        "top_color": base.lighter(155),
        "outline": mix_color(base.darker(320), QColor("#070a10"), 0.55),
        "max_width": max_w,
    }


def draw_puyo_popup(p: QPainter, fp: FieldPainter, popup, frame: int):
    st = puyo_popup_state(fp, popup, frame)
    if st is None:
        return
    draw_styled_text(
        p, st["cx"], st["cy"], st["text"], st["font"], st["color"],
        outline=st["outline"], outline_w=max(2.6, fp.c * 0.13),
        alpha=st["alpha"], scale=st["scale"], max_width=st["max_width"],
        top_color=st["top_color"], shadow_offset=max(1.5, fp.c * 0.06),
    )


def pop_preview_glow(frame: int) -> float:
    """Smooth pulsing glow intensity (0..1) for groups about to pop."""
    pulse = 0.5 - 0.5 * float(np.cos(2.0 * np.pi * frame / POP_PREVIEW_PERIOD))
    return 0.06 + 0.52 * pulse


def draw_player(p: QPainter, x0, y0, cell, player, frame, name="", tag=None, ghost=None,
                trigger=None, popup=None, result=None, show_piece=True, nuisance_blocks=False):
    """One player's whole field from live engine state. nuisance_blocks: its nuisance came from a
    falling-block opponent and is drawn as blocks, as in Puyo Puyo Tetris 2."""
    fp = FieldPainter(p, x0, y0, cell)
    fp.nuisance_blocks = nuisance_blocks
    fp.background()
    ph = player.phase
    pc = player.piece
    preview = pop_preview(player.board, pc) if (show_piece and ph == PH_FALL and pc is not None) else None
    still = player.m.timing.instant
    pglow = pop_preview_glow(POP_PREVIEW_PERIOD // 2 if still else frame) if preview is not None else 0.0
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
        fp.cells(player.board, preview=preview, preview_glow=pglow)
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
    if show_piece and ph == PH_FALL and pc is not None:
        # subtle landing shadow for the falling pair
        hs = np.zeros(W, dtype=np.int32)
        core.get_heights(player.board, hs)
        px2 = pc.x + DX[pc.rot]
        if pc.rot == 0:
            land = [(pc.x, int(hs[pc.x]), pc.ca), (pc.x, int(hs[pc.x]) + 1, pc.cc)]
        elif pc.rot == 2:
            land = [(pc.x, int(hs[pc.x]) + 1, pc.ca), (pc.x, int(hs[pc.x]), pc.cc)]
        else:
            land = [(pc.x, int(hs[pc.x]), pc.ca), (px2, int(hs[px2]), pc.cc)]
        for lx, ly, lcol in land:
            if 0 <= lx < W and ly < pc.y - 0.6:
                lg = pglow if (preview is not None and 0 <= ly < VIS and preview[lx, ly]) else 0.0
                fp.landing_hint(lx, ly, lcol, 0.42, glow=lg)
        for cx_, cy_, colour in pc.cells():
            if cy_ <= H:
                fp.blob(cx_, cy_, colour)
        fp.outline(pc.x, pc.y, with_alpha(QColor("#ffffff"), 0.72), max(1.6, cell * 0.055))
    if popup:
        draw_puyo_popup(p, fp, popup, popup_frame(popup, frame, still))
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
