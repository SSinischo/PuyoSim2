"""Drawing of falling-block (Tetris) fields: blocks, the active piece and its landing shadow, the clear
animation, hint ghosts, the hold box, the queue and the attack gauge.

A falling-block field is drawn in the same rectangle as a 6x12 Puyo field: its 20 visible rows take
the height of 12 Puyo rows, so a block is 0.6 of a Puyo cell and the 10 columns are as wide as 6.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QLinearGradient, QRadialGradient, QPainterPath

from ..tetris import core as tc
from ..tetris.engine import PH_FALL, PH_CLEAR
from ..tetris.rules import W, H, VIS, CELLS, GARBAGE_COLOR, TS_NONE, TS_MINI, TS_FULL
from . import theme
from .board import font, with_alpha, draw_styled_text, popup_frame

SCALE = 12.0 / 20.0          # block size relative to a Puyo cell
HIDDEN_SHOWN = 1.5           # rows above the field shown dimmed (where pieces spawn)


def block_color(c: int) -> QColor:
    return theme.TETRO.get(int(c), theme.MUTED)


def _nuisance_cell(p: QPainter, x, y, r, alpha=1.0, glow=0.0):
    """A glassy nuisance blob filling one block cell, with the garbage block's two eyes."""
    white = QColor("#ffffff")
    g = QRadialGradient(x - r * 0.25, y - r * 0.28, r * 1.35)
    g.setColorAt(0.0, with_alpha(QColor("#eef4fb"), alpha * 0.95))
    g.setColorAt(0.5, with_alpha(QColor("#a9b9cc"), alpha * 0.9))
    g.setColorAt(1.0, with_alpha(QColor("#4b5a6e"), alpha))
    p.setBrush(g)
    p.setPen(QPen(with_alpha(QColor("#c7d8ed"), alpha * 0.85), max(1.0, r * 0.1)))
    p.drawRoundedRect(QRectF(x - r, y - r, 2 * r, 2 * r), r * 0.55, r * 0.55)
    p.setPen(Qt.NoPen)
    p.setBrush(with_alpha(QColor("#2b3442"), alpha * 0.85))
    for dx in (-0.36, 0.36):
        p.drawEllipse(QPointF(x + dx * r, y + 0.05 * r), r * 0.2, r * 0.24)
    p.setBrush(with_alpha(white, alpha * 0.7))
    p.drawEllipse(QPointF(x - r * 0.42, y - r * 0.5), r * 0.26, r * 0.13)
    if glow > 0:
        p.setBrush(with_alpha(white, alpha * glow))
        p.drawRoundedRect(QRectF(x - r, y - r, 2 * r, 2 * r), r * 0.55, r * 0.55)


class TFieldPainter:
    """Draws one 10x20 field; (x0, y0) is the top-left of the visible field."""

    def __init__(self, p: QPainter, x0: float, y0: float, block: float):
        self.p = p
        self.x0 = x0
        self.y0 = y0
        self.b = block
        self.nuisance_garbage = False   # garbage drawn as nuisance blobs (sent by a Puyo opponent)

    def cx(self, col):
        return self.x0 + col * self.b

    def cy(self, row):                      # top edge of a row
        return self.y0 + (VIS - 1 - row) * self.b

    def rect(self):
        return QRectF(self.x0, self.y0, W * self.b, VIS * self.b)

    def background(self):
        p, b = self.p, self.b
        r = self.rect()
        outer = r.adjusted(-5, -5, 5, 5)
        p.setPen(QPen(QColor("#2c374c"), 1.5))
        p.setBrush(QColor("#141a26"))
        p.drawRoundedRect(outer, 10, 10)
        grad = QLinearGradient(r.left(), r.top(), r.left(), r.bottom())
        grad.setColorAt(0.0, QColor("#080c13"))
        grad.setColorAt(1.0, QColor("#0e1420"))
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(r.adjusted(-2, -2, 2, 2), 7, 7)
        p.setPen(QPen(with_alpha(theme.GRID, 0.75), 1))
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
        if color == GARBAGE_COLOR and self.nuisance_garbage:
            # as in Puyo Puyo Tetris 2, a Puyo opponent's garbage rises as nuisance
            _nuisance_cell(p, x + b / 2, y + b / 2, b * 0.47, alpha, glow)
            return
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
    placed on the board left by the ones before (with their clears). Rows are those of the field as it is now: after
    a planned clear a piece is shown beside the blocks it will touch, never on top of filled cells."""
    if player.piece is None or not plan:
        return []
    b = player.board.copy()
    pieces = [player.piece.type] + player.queue(max(6, len(plan) + 1))
    hold = player.hold_piece
    out = []
    qi = 0
    now = list(range(len(b)))                # the present row of each row of b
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
        out.append([(mv.x + int(CELLS[p, mv.rot, j, 0]), now[mv.y + int(CELLS[p, mv.rot, j, 1])], p + 1)
                    for j in range(4)])
        cleared = int(tc.lock(b, p, mv.rot, mv.x, mv.y))
        now = [r for y, r in enumerate(now) if not (cleared >> y) & 1]
        now += range(len(b), 2 * len(b) - len(now))
    return out


def tetris_popup_parts(popup) -> dict:
    """Split a Tetris clear popup into separate title, combo, B2B/PC flags, and effect kind."""
    if not isinstance(popup, dict):
        text, f0 = popup
        return dict(title=str(text), combo_text="", combo=-1, b2b=False, pc=False, effect="normal", frame=int(f0))
    lines = int(popup.get("lines", 0))
    spin = int(popup.get("spin", TS_NONE))
    combo = int(popup.get("combo", -1))
    b2b = bool(popup.get("b2b", False))
    pc = bool(popup.get("pc", False))
    f0 = int(popup.get("frame", 0))
    words = ("", "SINGLE", "DOUBLE", "TRIPLE", "TETRIS")
    if spin == TS_FULL:
        title = "T-SPIN " + ("ZERO", "SINGLE", "DOUBLE", "TRIPLE")[min(max(lines, 0), 3)]
        effect = "tspin"
    elif spin == TS_MINI:
        title = "MINI T-SPIN" + (" " + words[lines] if 0 < lines < len(words) else "")
        effect = "tspin"
    else:
        title = words[lines] if 0 <= lines < len(words) else "TETRIS"
        effect = "tetris" if lines == 4 else "normal"
    combo_text = f"{combo} COMBO" if combo >= 1 else ""
    return dict(title=title, combo_text=combo_text, combo=combo, b2b=b2b, pc=pc, effect=effect, frame=f0)


def _draw_tspin_fx(p: QPainter, cx: float, cy: float, r: QRectF, cell: float, age: int, alpha: float):
    """Purple radial aura and spinning spark burst behind T-spin text."""
    k = min(1.0, age / 32.0)
    if k >= 1.0:
        return
    fx_a = (1.0 - k) * alpha
    rad = cell * (1.35 + 1.30 * k)
    grad = QRadialGradient(cx, cy, rad)
    grad.setColorAt(0.0, with_alpha(QColor("#d58cff"), fx_a * 0.52))
    grad.setColorAt(0.45, with_alpha(QColor("#a962eb"), fx_a * 0.24))
    grad.setColorAt(1.0, with_alpha(QColor("#a962eb"), 0.0))
    p.save()
    p.setClipRect(r)
    p.setPen(Qt.NoPen)
    p.setBrush(grad)
    p.drawEllipse(QPointF(cx, cy), rad, rad * 0.62)
    # spinning ring + 6 outward violet sparks
    ring_r = cell * (0.55 + 1.45 * k)
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(with_alpha(QColor("#e8c4ff"), fx_a * 0.72), max(1.2, cell * 0.07 * (1.0 - k))))
    p.drawEllipse(QPointF(cx, cy), ring_r, ring_r * 0.52)
    spin_ang = age * 0.14
    dist = cell * (0.45 + 1.65 * k)
    spark_r = max(1.0, cell * 0.11 * (1.0 - k))
    p.setPen(Qt.NoPen)
    p.setBrush(with_alpha(QColor("#f3dcff"), fx_a * 0.9))
    for i in range(6):
        ang = spin_ang + i * (np.pi / 3.0)
        sx = cx + dist * np.cos(ang)
        sy = cy + dist * 0.55 * np.sin(ang)
        p.drawEllipse(QPointF(sx, sy), spark_r, spark_r)
    p.restore()


def _draw_tetris_fx(p: QPainter, cx: float, cy: float, r: QRectF, cell: float, age: int, alpha: float):
    """Cyan glow aura and horizontal shockwave flare bars behind Tetris text."""
    k = min(1.0, age / 30.0)
    if k >= 1.0:
        return
    fx_a = (1.0 - k) * alpha
    rad = cell * (1.55 + 1.40 * k)
    grad = QRadialGradient(cx, cy, rad)
    grad.setColorAt(0.0, with_alpha(QColor("#c4f7ff"), fx_a * 0.55))
    grad.setColorAt(0.45, with_alpha(QColor("#38cbe8"), fx_a * 0.28))
    grad.setColorAt(1.0, with_alpha(QColor("#38cbe8"), 0.0))
    p.save()
    p.setClipRect(r)
    p.setPen(Qt.NoPen)
    p.setBrush(grad)
    p.drawEllipse(QPointF(cx, cy), rad, rad * 0.58)
    # expanding horizontal shockwave bars above and below the text
    bar_w = r.width() * (0.35 + 0.65 * min(1.0, k * 1.6))
    bar_h = max(1.2, cell * 0.075 * (1.0 - k))
    spread = cell * (0.46 + 0.34 * k)
    for sign in (-1.0, 1.0):
        by = cy + sign * spread
        bgrad = QLinearGradient(cx - bar_w * 0.5, by, cx + bar_w * 0.5, by)
        bgrad.setColorAt(0.0, with_alpha(QColor("#38cbe8"), 0.0))
        bgrad.setColorAt(0.5, with_alpha(QColor("#e8fcff"), fx_a * 0.92))
        bgrad.setColorAt(1.0, with_alpha(QColor("#38cbe8"), 0.0))
        p.setBrush(bgrad)
        p.drawRect(QRectF(cx - bar_w * 0.5, by - bar_h * 0.5, bar_w, bar_h))
    p.restore()


def draw_tetris_popup(p: QPainter, fp: TFieldPainter, cell: float, popup, frame: int):
    parts = tetris_popup_parts(popup)
    age = frame - parts["frame"]
    if age < 0 or age >= 85:
        return
    alpha = 1.0 if age < 55 else 1.0 - (age - 55) / 30.0
    r = fp.rect()
    cx = r.center().x()
    max_w = r.width() * 0.92
    base_y = r.top() + r.height() * 0.31 - age * 0.18
    effect = parts["effect"]
    title = parts["title"]
    combo_text = parts["combo_text"]
    combo = parts["combo"]

    if parts["b2b"]:
        draw_styled_text(
            p, cx, base_y - cell * 0.62, "B2B", font(cell * 0.34, True),
            fill=theme.WARN, top_color=QColor("#fff2b2"), outline=QColor("#1e1204"),
            outline_w=max(2.0, cell * 0.09), alpha=alpha,
            scale=1.12 - 0.12 * min(1.0, age / 7.0), max_width=max_w,
            shadow_offset=max(1.0, cell * 0.04),
        )

    if title:
        if effect == "tspin":
            _draw_tspin_fx(p, cx, base_y, r, cell, age, alpha)
            angle = -18.0 * float(np.exp(-age / 4.2) * np.cos(age * 0.65)) if age < 24 else 0.0
            scale = 1.36 - 0.36 * min(1.0, age / 10.0)
            draw_styled_text(
                p, cx, base_y, title, font(cell * 0.64, True),
                fill=theme.TETRO[3], top_color=QColor("#f0ccff"), outline=QColor("#1c0933"),
                outline_w=max(2.6, cell * 0.13), alpha=alpha, scale=scale, angle=angle,
                max_width=max_w, shadow_offset=max(1.5, cell * 0.06),
            )
        elif effect == "tetris":
            _draw_tetris_fx(p, cx, base_y, r, cell, age, alpha)
            bounce = 0.08 * float(np.sin(min(1.0, age / 14.0) * np.pi)) if age < 14 else 0.0
            scale = 1.46 - 0.46 * min(1.0, age / 7.0) + bounce
            draw_styled_text(
                p, cx, base_y, title, font(cell * 0.78, True),
                fill=theme.TETRO[1], top_color=QColor("#e6fcff"), outline=QColor("#062136"),
                outline_w=max(2.8, cell * 0.14), alpha=alpha, scale=scale,
                max_width=max_w, shadow_offset=max(1.5, cell * 0.06),
            )
        else:
            scale = 1.12 - 0.12 * min(1.0, age / 7.0)
            draw_styled_text(
                p, cx, base_y, title, font(cell * 0.56, True),
                fill=QColor("#d6e2f5"), top_color=QColor("#ffffff"), outline=QColor("#070a10"),
                outline_w=max(2.2, cell * 0.11), alpha=alpha, scale=scale,
                max_width=max_w, shadow_offset=max(1.5, cell * 0.05),
            )

    next_y = base_y + cell * 0.78
    if combo_text:
        if combo <= 2:
            c_fill, c_top = theme.WARN, QColor("#fff0b3")
        elif combo <= 5:
            c_fill, c_top = QColor("#f28d35"), QColor("#ffe0a8")
        else:
            c_fill, c_top = theme.BAD, QColor("#ffd1c2")
        c_boost = min(1.18, 1.0 + 0.025 * max(0, combo - 1))
        c_scale = (1.18 - 0.18 * min(1.0, age / 8.0)) * c_boost
        draw_styled_text(
            p, cx, next_y, combo_text, font(cell * 0.46, True),
            fill=c_fill, top_color=c_top, outline=QColor("#1c0d04"),
            outline_w=max(2.2, cell * 0.10), alpha=alpha, scale=c_scale,
            max_width=max_w, shadow_offset=max(1.2, cell * 0.05),
        )
        next_y += cell * 0.66

    if parts["pc"]:
        draw_styled_text(
            p, cx, next_y, "PERFECT CLEAR", font(cell * 0.50, True),
            fill=theme.WARN, top_color=QColor("#ffffff"), outline=QColor("#241502"),
            outline_w=max(2.4, cell * 0.11), alpha=alpha,
            scale=1.20 - 0.20 * min(1.0, age / 9.0), max_width=max_w,
            shadow_offset=max(1.5, cell * 0.06),
        )


def draw_tetris_player(p: QPainter, x0, top, cell, player, frame, ghost=None, popup=None, result=None,
                       shadow=True, target=None, chip=None, nuisance_garbage=False):
    """A falling-block field in the area of a Puyo field whose hidden-row strip starts at `top`.
    target: [(piece, [(x, y)])], the slots an opener still has to fill (drawn faintly); chip: a label at the
    top of the field (the opener or pattern being built)."""
    block = cell * SCALE
    fp = TFieldPainter(p, x0, top + cell, block)
    fp.nuisance_garbage = nuisance_garbage      # a Puyo opponent's garbage, drawn as nuisance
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
        draw_tetris_popup(p, fp, cell, popup, popup_frame(popup, frame, player.m.ttiming.instant))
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


HOLD_LEFT = 2.35         # HOLD starts this far left of a field, in cells (a field is 6 wide)
NEXT_RIGHT = 0.60        # NEXT stands this far right of it


def _side_box(p: QPainter, box, top, c, label, line, line_w):
    p.setPen(theme.INK2)
    p.setFont(font(c * 0.31, True))
    p.drawText(QRectF(box.left(), top + c * 0.9, box.width(), c * 0.45), Qt.AlignCenter, label)
    grad = QLinearGradient(box.left(), box.top(), box.left(), box.bottom())
    grad.setColorAt(0.0, QColor("#171e2b"))
    grad.setColorAt(1.0, QColor("#101520"))
    p.setPen(QPen(QColor(line), line_w))
    p.setBrush(grad)
    p.drawRoundedRect(box, c * 0.22, c * 0.22)


def draw_tetris_next(p: QPainter, nx, top, cell, queue):
    """NEXT at the field's upper right (column x ``nx``), on the VS page and in the Tetris Lab: the next piece boxed, the
    later ones smaller below it. Returns each piece's area."""
    c = cell
    blk = c * 0.36
    box = QRectF(nx - c * 0.15, top + c * 1.4, c * 1.9, c * 1.25)
    _side_box(p, box, top, c, "NEXT", "#334159", max(1.4, c * 0.048))
    areas = []
    for k, piece in enumerate(queue):
        if k == 0:
            piece_preview(p, box.center().x(), box.center().y(), blk * 1.15, piece)
            areas.append(box)
        else:
            cy = top + c * 3.35 + (k - 1) * c * 0.95
            piece_preview(p, box.center().x(), cy, blk * 0.85, piece, 0.82)
            areas.append(QRectF(box.left(), cy - c * 0.475, box.width(), c * 0.95))
    return areas


def draw_tetris_hold(p: QPainter, hx, top, cell, piece, usable=True):
    """HOLD at the field's upper left (``hx``), dimmed while the piece can't be swapped. Returns its box."""
    c = cell
    hb = QRectF(hx, top + c * 1.4, c * 1.9, c * 1.25)
    _side_box(p, hb, top, c, "HOLD", "#293448", max(1.1, c * 0.04))
    if piece >= 0:
        piece_preview(p, hb.center().x(), hb.center().y(), c * 0.36 * 1.15, piece, 1.0 if usable else 0.4)
    return hb


def draw_tetris_side(p: QPainter, nx, hx, top, cell, player):
    """A VS player's NEXT (column x ``nx``) and HOLD (``hx``)."""
    draw_tetris_next(p, nx, top, cell, player.queue())
    draw_tetris_hold(p, hx, top, cell, player.hold_piece, player.can_hold or player.phase != PH_FALL)


GAUGE_W = 0.34          # width of the attack bar, in cells
GAUGE_LAYER = 20        # gauge points per lap of the bar, one per segment (PPT2: green, then yellow, then red)
LAYER_COLORS = (QColor("#45d65c"), QColor("#f2d335"), QColor("#f0504c"))


def draw_gauge(p: QPainter, x, top, cell, gauge, frame=0, last_clear=-10 ** 9, h_rows=12):
    """The attack bar of a falling-block player against a Puyo opponent, as in Puyo Puyo Tetris 2: twenty
    segments, one per gauge point; its clears fill it from the bottom in green, a second lap fills over that
    in yellow and a third in red (the cap is 60), and it empties when the attack goes out (a piece that clears
    nothing). Drawn wide and glowing on the side facing the Puyo player, flaring at each clear that charges
    it, so it can be followed from the corner of the eye. x: left edge."""
    hgt = h_rows * cell
    y0 = top + cell
    y1 = y0 + hgt
    w = cell * GAUGE_W
    seg = hgt / GAUGE_LAYER
    p.setPen(QPen(QColor("#2c3649"), max(1.0, cell * 0.04)))
    p.setBrush(QColor("#0b0f17"))
    p.drawRoundedRect(QRectF(x, y0, w, hgt).adjusted(-1.5, -1.5, 1.5, 1.5), w * 0.35, w * 0.35)
    gauge = max(0, int(gauge))
    layer = min(len(LAYER_COLORS) - 1, (gauge - 1) // GAUGE_LAYER) if gauge > 0 else -1
    top_lit = gauge - layer * GAUGE_LAYER if gauge > 0 else 0          # segments of the newest lap
    flare = max(0.0, 1.0 - (frame - last_clear) / 24.0) if gauge > 0 else 0.0
    if gauge > 0:
        # glow around the lit part, stronger the more laps it has and at each charging clear
        lit_top = y0 if layer > 0 else y1 - top_lit * seg
        col = LAYER_COLORS[layer]
        halo = QRectF(x, lit_top, w, y1 - lit_top).adjusted(-w * 0.9, -w * 0.6, w * 0.9, w * 0.6)
        g = QLinearGradient(halo.left(), 0, halo.right(), 0)
        a = 0.28 + 0.12 * layer + 0.35 * flare
        g.setColorAt(0.0, with_alpha(col, 0.0))
        g.setColorAt(0.5, with_alpha(col, a))
        g.setColorAt(1.0, with_alpha(col, 0.0))
        p.setPen(Qt.NoPen)
        p.setBrush(g)
        p.drawRoundedRect(halo, w, w)
    gap = max(1.0, seg * 0.12)
    for k in range(GAUGE_LAYER):
        r = QRectF(x + w * 0.14, y1 - (k + 1) * seg + gap / 2, w * 0.72, seg - gap)
        if k < top_lit:
            col = LAYER_COLORS[layer]
        elif layer > 0:
            col = LAYER_COLORS[layer - 1]
        else:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#161c28"))
            p.drawRoundedRect(r, w * 0.12, w * 0.12)
            continue
        hot = flare if (k == top_lit - 1) else 0.0
        body = QLinearGradient(r.left(), 0, r.right(), 0)
        body.setColorAt(0.0, col.darker(125))
        body.setColorAt(0.45, mix(col.lighter(125), QColor("#ffffff"), hot * 0.7))
        body.setColorAt(1.0, col.darker(115))
        p.setPen(QPen(col.darker(180), max(1.0, cell * 0.025)))
        p.setBrush(body)
        p.drawRoundedRect(r, w * 0.12, w * 0.12)


def mix(a: QColor, b: QColor, k: float) -> QColor:
    k = max(0.0, min(1.0, k))
    return QColor(int(a.red() + (b.red() - a.red()) * k), int(a.green() + (b.green() - a.green()) * k),
                  int(a.blue() + (b.blue() - a.blue()) * k))


def draw_warning(p: QPainter, cx, cy, size, alpha=1.0):
    """PPT2's warning sign beside a Puyo field when the opposing Tetris attack bar grows strong: a yellow
    triangle with '!' over a small red WARNING label, centred on (cx, cy)."""
    h = size * 0.87
    path = QPainterPath()
    path.moveTo(QPointF(cx, cy - h * 0.62))
    path.lineTo(QPointF(cx + size * 0.5, cy + h * 0.38))
    path.lineTo(QPointF(cx - size * 0.5, cy + h * 0.38))
    path.closeSubpath()
    ink = with_alpha(QColor("#1a1206"), alpha)
    p.setPen(QPen(with_alpha(QColor("#ffffff"), alpha), max(2.0, size * 0.14), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)
    p.setPen(QPen(ink, max(1.5, size * 0.06), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    g = QLinearGradient(cx, cy - h * 0.6, cx, cy + h * 0.4)
    g.setColorAt(0.0, with_alpha(QColor("#fff27a"), alpha))
    g.setColorAt(1.0, with_alpha(QColor("#f2c200"), alpha))
    p.setBrush(g)
    p.drawPath(path)
    # the '!' drawn as shapes (no font needed): a tapered bar and a dot
    p.setPen(Qt.NoPen)
    p.setBrush(ink)
    bar = QPainterPath()
    bar.moveTo(QPointF(cx - size * 0.07, cy - h * 0.33))
    bar.lineTo(QPointF(cx + size * 0.07, cy - h * 0.33))
    bar.lineTo(QPointF(cx + size * 0.035, cy + h * 0.08))
    bar.lineTo(QPointF(cx - size * 0.035, cy + h * 0.08))
    bar.closeSubpath()
    p.drawPath(bar)
    p.drawEllipse(QPointF(cx, cy + h * 0.22), size * 0.055, size * 0.055)
    p.setPen(with_alpha(QColor("#ff3b3b"), alpha))
    p.setFont(font(size * 0.24, True))
    p.drawText(QRectF(cx - size, cy + h * 0.42, size * 2, size * 0.3), Qt.AlignCenter, "WARNING")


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
