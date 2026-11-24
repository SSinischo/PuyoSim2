"""Drawing of falling-block (Tetris) fields: blocks, the active piece and its landing shadow, the clear
animation, hint ghosts, the hold box, the queue and the attack gauge.

A falling-block field is drawn in the same rectangle as a 6x12 Puyo field: its 20 visible rows take
the height of 12 Puyo rows, so a block is 0.6 of a Puyo cell and the 10 columns are as wide as 6.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen

from ..tetris import core as tc
from ..tetris.engine import PH_FALL, PH_CLEAR, describe_clear
from ..tetris.rules import W, H, VIS, CELLS, GARBAGE_COLOR
from . import theme
from .board import font, with_alpha

SCALE = 12.0 / 20.0          # block size relative to a Puyo cell
HIDDEN_SHOWN = 1.5           # rows above the field shown dimmed (where pieces spawn)


def block_color(c: int) -> QColor:
    return theme.TETRO.get(int(c), theme.MUTED)


class TFieldPainter:
    """Draws one 10x20 field; (x0, y0) is the top-left of the visible field."""

    def __init__(self, p: QPainter, x0: float, y0: float, block: float):
        self.p = p
        self.x0 = x0
        self.y0 = y0
        self.b = block

    def cx(self, col):
        return self.x0 + col * self.b

    def cy(self, row):                      # top edge of a row
        return self.y0 + (VIS - 1 - row) * self.b

    def rect(self):
        return QRectF(self.x0, self.y0, W * self.b, VIS * self.b)

    def background(self):
        p, b = self.p, self.b
        r = self.rect()
        p.setPen(Qt.NoPen)
        p.setBrush(theme.FIELD)
        p.drawRoundedRect(r.adjusted(-4, -4, 4, 4), 8, 8)
        p.setPen(QPen(theme.GRID, 1))
        for i in range(1, W):
            x = self.x0 + i * b
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        for j in range(1, VIS):
            y = r.top() + j * b
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))

    def block(self, col, row, color, alpha=1.0, glow=0.0):
        p, b = self.p, self.b
        if row >= VIS + HIDDEN_SHOWN:
            return
        if row >= VIS:
            alpha *= 0.45
        x, y = self.cx(col), self.cy(row)
        base = block_color(color)
        inset = max(0.5, b * 0.04)
        r = QRectF(x + inset, y + inset, b - 2 * inset, b - 2 * inset)
        p.setPen(Qt.NoPen)
        p.setBrush(with_alpha(base, alpha))
        p.drawRoundedRect(r, b * 0.12, b * 0.12)
        # bevel: light top-left, dark bottom
        p.setBrush(with_alpha(base.lighter(140), alpha * 0.85))
        p.drawRect(QRectF(r.left(), r.top(), r.width(), r.height() * 0.18))
        p.setBrush(with_alpha(base.darker(150), alpha * 0.7))
        p.drawRect(QRectF(r.left(), r.bottom() - r.height() * 0.16, r.width(), r.height() * 0.16))
        if color == GARBAGE_COLOR:
            p.setBrush(with_alpha(base.darker(170), alpha))
            d = b * 0.13
            p.drawEllipse(QPointF(r.center().x() - b * 0.17, r.center().y()), d, d)
            p.drawEllipse(QPointF(r.center().x() + b * 0.17, r.center().y()), d, d)
        if glow > 0:
            p.setBrush(with_alpha(QColor("#ffffff"), alpha * glow))
            p.drawRoundedRect(r, b * 0.12, b * 0.12)

    def outline(self, col, row, color, alpha=0.9, dashed=False, label=None, width=None):
        p, b = self.p, self.b
        if row >= VIS + HIDDEN_SHOWN:
            return
        x, y = self.cx(col), self.cy(row)
        r = QRectF(x + b * 0.08, y + b * 0.08, b * 0.84, b * 0.84)
        base = block_color(color)
        p.setBrush(with_alpha(base, 0.14 * alpha))
        pen = QPen(with_alpha(base.lighter(125), alpha), width or max(1.2, b * 0.08))
        if dashed:
            pen.setStyle(Qt.DashLine)
        p.setPen(pen)
        p.drawRoundedRect(r, b * 0.12, b * 0.12)
        if label:
            p.setPen(with_alpha(theme.INK, alpha))
            p.setFont(font(b * 0.55, True))
            p.drawText(r, Qt.AlignCenter, label)

    def cells(self, colors, flash_rows=(), flash=0.0):
        for x in range(W):
            for y in range(min(H, int(VIS + HIDDEN_SHOWN) + 1)):
                c = int(colors[x, y])
                if c:
                    if y in flash_rows:
                        self.block(x, y, c, 1.0 - max(0.0, flash - 0.6) / 0.4, glow=min(1.0, flash * 2.0))
                    else:
                        self.block(x, y, c)


def piece_preview(p: QPainter, cx, cy, block, piece, alpha=1.0):
    """A piece centred on (cx, cy) for the queue and the hold box."""
    if piece is None or piece < 0:
        return
    cells = [(int(CELLS[piece, 0, k, 0]), int(CELLS[piece, 0, k, 1])) for k in range(4)]
    xs = [c[0] for c in cells]
    ys = [c[1] for c in cells]
    w = (max(xs) - min(xs) + 1) * block
    h = (max(ys) - min(ys) + 1) * block
    fp = TFieldPainter(p, 0, 0, block)
    for x, y in cells:
        px = cx - w / 2 + (x - min(xs)) * block
        py = cy - h / 2 + (max(ys) - y) * block
        fp.x0 = px
        fp.y0 = py - (VIS - 1) * block
        fp.block(0, 0, piece + 1, alpha)


def tplan_cells(player, plan):
    """Where the pieces of a planned line would rest, one list of (col, row, colour) per move, each
    placed on the board left by the ones before (with their clears)."""
    if player.piece is None or not plan:
        return []
    b = player.board.copy()
    pieces = [player.piece.type] + player.queue(6)
    hold = player.hold_piece
    out = []
    qi = 0
    for k, mv in enumerate(plan):
        if qi >= len(pieces):
            break
        cur = pieces[qi]
        if mv.hold:
            if k == 0 and player.turn_held:
                # already held this turn: the piece in play is the one the plan places
                p, qi = cur, qi + 1
            elif hold < 0:
                if qi + 1 >= len(pieces):
                    break
                p, hold, qi = pieces[qi + 1], cur, qi + 2
            else:
                p, hold, qi = hold, cur, qi + 1
        else:
            p, qi = cur, qi + 1
        if not tc.fits(b, p, mv.rot, mv.x, mv.y):
            break
        out.append([(mv.x + int(CELLS[p, mv.rot, j, 0]), mv.y + int(CELLS[p, mv.rot, j, 1]), p + 1)
                    for j in range(4)])
        tc.lock(b, p, mv.rot, mv.x, mv.y)
    return out


def draw_tetris_player(p: QPainter, x0, top, cell, player, frame, ghost=None, popup=None, result=None,
                       shadow=True, target=None, chip=None):
    """A falling-block field in the area of a Puyo field whose hidden-row strip starts at `top`.
    target: [(piece, [(x, y)])], the slots an opener still has to fill (drawn faintly); chip: a label at the
    top of the field (the opener or pattern being built)."""
    block = cell * SCALE
    fp = TFieldPainter(p, x0, top + cell, block)
    fp.background()
    ph = player.phase
    if ph == PH_CLEAR and getattr(player, "clear_colors_before", None) is not None:
        span = max(1, player.phase_end - player.phase_start)
        prog = min(1.0, max(0.0, (frame - player.phase_start) / span))
        fp.cells(player.clear_colors_before, flash_rows=set(player.clear_rows), flash=prog)
    else:
        fp.cells(player.colors)
    if target:
        taken = {(c, r) for cells in (ghost or []) for c, r, _ in cells}
        for piece, cells in target:
            for col, row in cells:
                if (col, row) not in taken and 0 <= row < H and not (int(player.board[row]) >> col) & 1:
                    fp.outline(col, row, int(piece) + 1, 0.32, width=max(1.0, block * 0.05))
    if ghost:
        for i, cells in enumerate(ghost):
            for col, row, colour in cells:
                fp.outline(col, row, colour, 0.95 if i == 0 else 0.5, dashed=True,
                           label=str(i + 1) if len(ghost) > 1 and (col, row) == max(cells, key=lambda c: c[1])[:2]
                           else None)
    if chip:
        draw_chip(p, fp, cell, chip)          # under the falling piece, which passes over it
    pc = player.piece
    if ph == PH_FALL and pc is not None:
        if shadow:
            ly = tc.drop_y(player.board, pc.type, pc.rot, pc.x, pc.y)
            if ly < pc.y:
                for cx_, cy_ in tc.piece_cells(pc.type, pc.rot, pc.x, ly):
                    fp.outline(cx_, cy_, pc.type + 1, 0.55, width=max(1.0, block * 0.06))
        for cx_, cy_ in pc.cells():
            fp.block(cx_, cy_, pc.type + 1)
    if popup:
        text, f0 = popup
        age = frame - f0
        if 0 <= age < 80:
            a = 1.0 if age < 50 else 1.0 - (age - 50) / 30.0
            r = fp.rect()
            p.setFont(font(cell * 0.5, True))
            text = p.fontMetrics().elidedText(text, Qt.ElideRight, int(r.width()))
            rr = QRectF(r.left(), r.top() + r.height() * 0.32 - age * 0.25, r.width(), cell * 1.0)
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


def draw_chip(p: QPainter, fp: TFieldPainter, cell: float, text: str):
    """A small rounded label at the top of the field (the opener or pattern being built)."""
    r = fp.rect()
    p.save()
    p.setFont(font(cell * 0.27, True))
    fm = p.fontMetrics()
    h = cell * 0.46
    w = min(r.width() - cell * 0.2, fm.horizontalAdvance(text) + cell * 0.55)
    box = QRectF(r.center().x() - w / 2, r.top() + cell * 0.12, w, h)
    p.setPen(QPen(with_alpha(theme.ACCENT, 0.55), 1.0))
    p.setBrush(with_alpha(QColor("#0a0f1a"), 0.78))
    p.drawRoundedRect(box, h / 2, h / 2)
    p.setPen(theme.ACCENT)
    p.drawText(box, Qt.AlignCenter, fm.elidedText(text, Qt.ElideRight, int(w - cell * 0.3)))
    p.restore()


def draw_tetris_side(p: QPainter, nx, hx, top, cell, player):
    """NEXT (the queue) at the field's upper right (column x ``nx``) and HOLD at its upper left (``hx``)."""
    c = cell
    blk = c * 0.36
    p.setPen(theme.INK2)
    p.setFont(font(c * 0.32, True))
    p.drawText(QRectF(nx - c * 0.5, top + c * 0.9, c * 2.2, c * 0.5), Qt.AlignCenter, "NEXT")
    q = player.queue()
    if player.piece is None and player.phase != PH_FALL:
        q = [player.m.piece(player.piece_idx + k) for k in range(len(q))]
    else:
        q = player.queue()
    box = QRectF(nx - c * 0.15, top + c * 1.4, c * 1.9, c * 1.25)
    p.setPen(QPen(with_alpha(theme.INK, 0.6), max(1.5, c * 0.05)))
    p.setBrush(theme.PANEL)
    p.drawRoundedRect(box, c * 0.2, c * 0.2)
    for k, piece in enumerate(q):
        if k == 0:
            piece_preview(p, box.center().x(), box.center().y(), blk * 1.15, piece)
        else:
            cy = top + c * 3.35 + (k - 1) * c * 0.95
            piece_preview(p, box.center().x(), cy, blk * 0.85, piece, 0.8)
    p.setPen(theme.INK2)
    p.setFont(font(c * 0.32, True))
    p.drawText(QRectF(hx - c * 0.35, top + c * 0.9, c * 2.6, c * 0.5), Qt.AlignCenter, "HOLD")
    hb = QRectF(hx, top + c * 1.4, c * 1.9, c * 1.25)
    p.setPen(QPen(with_alpha(theme.INK, 0.35), max(1.0, c * 0.04)))
    p.setBrush(theme.PANEL)
    p.drawRoundedRect(hb, c * 0.2, c * 0.2)
    if player.hold_piece >= 0:
        piece_preview(p, hb.center().x(), hb.center().y(), blk * 1.15, player.hold_piece,
                      1.0 if player.can_hold or player.phase != PH_FALL else 0.4)


def draw_gauge(p: QPainter, x, top, cell, gauge, h_rows=12):
    """The attack stored against a Puyo opponent: a bar beside the field (full at 20) and the number."""
    if gauge <= 0:
        return
    hgt = h_rows * cell
    y1 = top + cell + hgt
    frac = min(1.0, gauge / 20.0)
    col = theme.GOOD if gauge < 20 else (theme.WARN if gauge < 40 else theme.BAD)
    p.setPen(Qt.NoPen)
    p.setBrush(with_alpha(theme.LINE, 0.8))
    p.drawRoundedRect(QRectF(x, top + cell, cell * 0.16, hgt), 3, 3)
    p.setBrush(col)
    p.drawRoundedRect(QRectF(x, y1 - hgt * frac, cell * 0.16, hgt * frac), 3, 3)
    p.setPen(col)
    p.setFont(font(cell * 0.3, True))
    p.drawText(QRectF(x - cell * 0.4, y1 + cell * 0.05, cell * 0.96, cell * 0.4), Qt.AlignCenter, str(gauge))


def tetris_stats_line(player) -> str:
    bits = [f"{player.lines} lines"]
    if player.tspins:
        bits.append(f"{player.tspins} T-spin{'s' if player.tspins != 1 else ''}")
    if player.tetrises:
        bits.append(f"{player.tetrises} Tetris{'es' if player.tetrises != 1 else ''}")
    if player.pcs:
        bits.append(f"{player.pcs} PC")
    if player.b2b:
        bits.append("B2B")
    if player.combo >= 1:
        bits.append(f"{player.combo} combo")
    return " · ".join(bits)
