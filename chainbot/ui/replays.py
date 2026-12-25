"""Replay browser: step through recorded games move by move."""
from __future__ import annotations

from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QListWidget, QListWidgetItem, QPushButton,
                               QLabel, QSlider, QMessageBox, QSizePolicy)

from ..paths import replays_dir
import numpy as np

from ..replay import list_replays, load_replay, board_from_str, rows_from_str
from ..rules import H, move_index
from ..tetris import core as tc
from ..tetris.rules import W as TW, H as TH, CELLS, PIECE_NAMES
from ..tetris.engine import describe_clear
from . import theme
from .board import (FieldPainter, plan_cells, draw_next_queue, draw_name_header,
                    draw_score_footer, draw_garbage_indicator, font, NEXT_PAIR_RIGHT)
from .tboard import TFieldPainter, SCALE, piece_preview


def game_of(d, i) -> str:
    kinds = d.get("kinds")
    if kinds and i < len(kinds):
        return kinds[i]
    return d.get("players", [{}] * (i + 1))[i].get("game", "puyo")


def rows_colors(rows):
    """Display colours for a recorded falling-block board: garbage rows grey, the rest one stack colour."""
    col = np.zeros((TW, TH), dtype=np.int8)
    for y in range(TH):
        r = int(rows[y])
        if not r:
            continue
        garbage = bin(r).count("1") == TW - 1
        for x in range(TW):
            if (r >> x) & 1:
                col[x, y] = 8 if garbage else 9
    return col


def tmove_piece(mv) -> int:
    hold, *_ = mv["m"]
    if hold:
        return mv["h"] if mv["h"] >= 0 else mv["q"][0]
    return mv["pc"]


def tmove_outcome(mv) -> str:
    """What a recorded falling-block placement did ('T-spin double', 'Tetris', ...)."""
    b = rows_from_str(mv["b"])
    hold, x, y, rot, spin = mv["m"]
    lines = tc.count_bits(tc.lock(b, tmove_piece(mv), rot, x, y))
    pc = lines > 0 and bool(tc.is_empty(b))
    return describe_clear(dict(lines=lines, spin=spin, b2b=False, combo=-1, pc=pc)) if (lines or spin) else ""


def replay_geo(w, h, kinds):
    """(cell size, top of the hidden row, left edge of each field) for players of these kinds in a w x h view.

    As on the VS page, a Tetris player's HOLD is at its field's upper left and NEXT at its upper right, and a Puyo
    player's NEXT is on the side facing the other player, so the outer sides need room for a Tetris player only."""
    if len(kinds) == 2:
        outer_l = 2.45 if kinds[0] == "tetris" else 0.4
        outer_r = 2.7 if kinds[1] == "tetris" else 0.4
        bay = 4.6
        total = outer_l + 6.0 + bay + 6.0 + outer_r
    else:
        outer_l, bay, total = 2.0, 0.0, 11.4
    # vertically: header (wrapped name, garbage tray), 13 rows, score footer
    cell = max(12.0, min(w / (total + (0.4 if len(kinds) == 2 else 0.6)), h / 17.0))
    left = (w - total * cell) / 2 + outer_l * cell
    return cell, (h - 16.4 * cell) / 2 + 2.2 * cell, [left + i * (6.0 + bay) * cell for i in range(len(kinds))]


class ReplayView(QWidget):
    def __init__(self):
        super().__init__()
        self.data = None
        self.k = 0
        self.setMinimumSize(520, 440)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set(self, data, k):
        self.data = data
        self.k = k
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), theme.BG)
        d = self.data
        if not d or not d.get("moves"):
            p.setPen(theme.MUTED)
            p.setFont(font(14))
            p.drawText(self.rect(), Qt.AlignCenter, "No replay to show")
            p.end()
            return
        mv = d["moves"][self.k]
        n = len(d["players"])
        cell, top, xs = replay_geo(self.width(), self.height(), [game_of(d, i) for i in range(n)])
        fw = 6 * cell
        score_y = max(top + H * cell + 9.0, top + (H + 0.24) * cell)
        mover = mv["p"]
        tetris_move = mv.get("k") == "t"
        boards = {mover: rows_from_str(mv["b"]) if tetris_move else board_from_str(mv["b"])}
        if n == 2:
            other = 1 - mover
            if tetris_move:
                if mv.get("ob"):
                    boards[other] = rows_from_str(mv["ob"]) if mv.get("ok") == "tetris" else board_from_str(mv["ob"])
            elif mv.get("ot"):
                boards[other] = rows_from_str(mv["ot"])
            else:
                boards[other] = board_from_str(mv["o"])
        scores = {mover: mv["sc"], 1 - mover: mv.get("os", 0)}
        pend = {mover: mv["pd"], 1 - mover: mv["op"]}
        for i in range(n):
            if game_of(d, i) == "tetris":
                self._paint_tetris(p, d, mv, i, mover, boards.get(i), xs[i], top, cell, fw, scores, pend, score_y)
                continue
            if i not in boards:
                continue
            fp = FieldPainter(p, xs[i], top, cell)
            fp.background()
            fp.cells(boards[i])
            pl = d["players"][i]
            draw_name_header(p, xs[i], top - 2.05 * cell, fw, cell, pl.get("name", "?"), active=i == mover)
            if pend.get(i, 0):
                draw_garbage_indicator(p, QRectF(xs[i], top - 1.0 * cell, fw, cell * 0.8), pend[i], 0, cell)
            draw_score_footer(p, xs[i], score_y, fw, cell, scores.get(i, 0), active=i == mover)
            if i == mover:
                mi = move_index(mv["x"], mv["r"])
                pair = tuple(mv["q"][0])
                for cells in plan_cells(boards[i], [pair], [mi]):
                    for col, row, colour in cells:
                        if row < H:
                            fp.blob(col, row, colour, 0.95)
                            fp.outline(col, row, theme.INK, max(2.0, cell * 0.08))
                nx = xs[i] + fw + NEXT_PAIR_RIGHT * cell if i == 0 else xs[i] - (1.0 + NEXT_PAIR_RIGHT) * cell
                draw_next_queue(p, nx, top, cell, [tuple(mv["q"][1]), tuple(mv["q"][2])], toward=1 if i == 0 else -1)
        p.end()

    def _paint_tetris(self, p, d, mv, i, mover, rows, x0, top, cell, fw, scores, pend, score_y):
        fp = TFieldPainter(p, x0, top + cell, cell * SCALE)
        fp.background()
        if rows is not None:
            fp.cells(rows_colors(rows))
        pl = d["players"][i]
        draw_name_header(p, x0, top - 2.05 * cell, fw, cell, pl.get("name", "?"), active=i == mover)
        if pend.get(i, 0):
            draw_garbage_indicator(p, QRectF(x0, top - 1.0 * cell, fw, cell * 0.8), pend[i], 0, cell)
        draw_score_footer(p, x0, score_y, fw, cell, scores.get(i, 0), active=i == mover)
        if i != mover or mv.get("k") != "t":
            return
        hold, x, y, rot, spin = mv["m"]
        piece = tmove_piece(mv)
        for k in range(4):
            cx, cy = x + int(CELLS[piece, rot, k, 0]), y + int(CELLS[piece, rot, k, 1])
            fp.block(cx, cy, piece + 1, 0.95)
            fp.outline(cx, cy, piece + 1, 1.0)
        nx, hx = x0 + fw + 0.7 * cell, x0 - 2.0 * cell
        p.setPen(theme.INK2)                                # both labels first: drawing a piece changes the pen
        p.setFont(font(cell * 0.32, True))
        p.drawText(QRectF(nx - cell * 0.3, top - cell * 0.1, cell * 2.2, cell * 0.5), Qt.AlignCenter, "NEXT")
        p.drawText(QRectF(hx - cell * 0.3, top - cell * 0.1, cell * 2.2, cell * 0.5), Qt.AlignCenter, "HOLD")
        for k, q in enumerate(mv["q"]):
            piece_preview(p, nx + cell * 0.8, top + cell * (0.9 + 0.9 * k), cell * 0.32, q, 1.0 if k == 0 else 0.75)
        held = mv["pc"] if hold else mv["h"]
        if held is not None and held >= 0:
            piece_preview(p, hx + cell * 0.8, top + cell * 0.9, cell * 0.36, held)


SHOWN = 300          # newest replays listed


def summary(path, d):
    """(list text, whether a person played) of a loaded replay."""
    players = d.get("players", [])
    names = " vs ".join(pl.get("name", "?") for pl in players)
    w = d.get("winner")
    if len(players) == 1:
        res = f"{(d.get('scores') or [0])[0]:,} pts"
    else:
        res = "draw" if w == -1 else (f"{players[w].get('name', '?')} won" if w in (0, 1) else "unfinished")
    return (f"{d.get('time', path.name)}\n{names}\n{res} - {len(d.get('moves', []))} moves",
            any(pl.get("kind") == "human" for pl in players))


class ReplaysPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.data = None
        self.path = None
        self._seen = {}              # {path: (modified, summary)}: reading 300 replays takes 0.2 s
        self.list = QListWidget()
        self.list.setFixedWidth(theme.LIST_WIDTH)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setTextElideMode(Qt.ElideRight)
        self.list.setToolTip("Every game is recorded when \"Record every game as a replay\" is on in Settings.\n"
                             "Bots that learn from your games use the ones with your moves.")
        self.view = ReplayView()
        self.view.setToolTip("The highlighted pair is the move being shown; its NEXT queue is beside it")
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.RichText)
        self.info.setMinimumHeight(70)
        self.info.setAlignment(Qt.AlignTop)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setToolTip("Move through the game (Left / Right keys while focused)")
        self.btn_prev = QPushButton("‹  Previous")
        self.btn_next = QPushButton("Next  ›")
        self.btn_del = QPushButton("Delete")
        self.btn_del.setToolTip("Delete the selected replay (bots will no longer learn from it)")
        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.setToolTip("Look for new replays")
        self.count = QLabel("")
        self.count.setProperty("role", "muted")
        self.count.setToolTip("Replays with your moves are the training data for bots that learn from your games")

        left = QVBoxLayout()
        left.addWidget(self.list, 1)
        left.addWidget(self.count)
        row = QHBoxLayout()
        row.addWidget(self.btn_refresh)
        row.addWidget(self.btn_del)
        left.addLayout(row)
        nav = QHBoxLayout()
        nav.addWidget(self.btn_prev)
        nav.addWidget(self.slider, 1)
        nav.addWidget(self.btn_next)
        right = QVBoxLayout()
        right.addWidget(self.view, 1)
        right.addLayout(nav)
        right.addWidget(self.info)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(10)
        lay.addLayout(left)
        lay.addLayout(right, 1)

        self.list.currentItemChanged.connect(self.on_select)
        self.slider.valueChanged.connect(self.show_move)
        self.btn_prev.clicked.connect(lambda: self.slider.setValue(self.slider.value() - 1))
        self.btn_next.clicked.connect(lambda: self.slider.setValue(self.slider.value() + 1))
        self.btn_del.clicked.connect(self.delete)
        self.btn_refresh.clicked.connect(self.reload)

    def showEvent(self, e):
        super().showEvent(e)
        self.reload()

    def reload(self):
        cur = self.path
        self.list.blockSignals(True)
        self.list.clear()
        paths = list_replays(replays_dir())
        human = 0
        for path in paths[:SHOWN]:
            try:
                when = path.stat().st_mtime_ns
                if self._seen.get(path, (None,))[0] != when:
                    self._seen[path] = (when, summary(path, load_replay(path)))
            except Exception:
                continue
            text, played = self._seen[path][1]
            human += played
            it = QListWidgetItem(text)
            it.setData(Qt.UserRole, str(path))
            self.list.addItem(it)
            if cur is not None and str(path) == str(cur):
                self.list.setCurrentItem(it)
        self.list.blockSignals(False)
        self.count.setText(f"{len(paths)} replays · {human} with your moves" if len(paths) <= SHOWN else
                           f"Newest {SHOWN} of {len(paths)} · {human} with your moves")
        if self.list.currentItem() is None and self.list.count():
            self.list.setCurrentRow(0)                   # the newest
        elif self.list.currentItem() is None:
            self.data = None
            self.path = None
            self.view.set(None, 0)
            self.info.setText("")

    def on_select(self, cur, _prev=None):
        if cur is None:
            return
        self.path = cur.data(Qt.UserRole)
        try:
            self.data = load_replay(self.path)
        except Exception as e:
            self.data = None
            self.info.setText(f"Could not read replay: {e}")
            return
        n = len(self.data.get("moves", []))
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, n - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.show_move(0)

    def show_move(self, k):
        d = self.data
        if not d or not d.get("moves"):
            return
        k = max(0, min(len(d["moves"]) - 1, k))
        mv = d["moves"][k]
        self.view.set(d, k)
        pl = d["players"][mv["p"]]
        if mv.get("k") == "t":
            hold, x, y, rot, spin = mv["m"]
            what = tmove_outcome(mv)
            text = (f"<b>Move {k + 1} of {len(d['moves'])}</b> · {mv['f'] // 60}s · "
                    f"<b>{pl.get('name', '?')}</b> {'holds, then ' if hold else ''}places "
                    f"{PIECE_NAMES[tmove_piece(mv)]} ({('spawn', 'right', 'flipped', 'left')[rot]}) "
                    f"at column {x + 1}" + (f" · <b>{what}</b>" if what else ""))
        else:
            rot = ("up", "right", "down", "left")[mv["r"]]
            text = (f"<b>Move {k + 1} of {len(d['moves'])}</b> · {mv['f'] // 60}s · "
                    f"<b>{pl.get('name', '?')}</b> places in column {mv['x'] + 1}, partner {rot}")
        if mv.get("in"):
            text += " · " + theme.span(f"{mv['in']} garbage incoming", theme.BAD)
        if mv.get("n"):
            text += "<br>" + theme.span(mv["n"], theme.INK2)
        stats = d.get("stats")
        if stats:
            parts = []
            for i, st in enumerate(stats):
                keep = [f"{k.lower()} {v}" for k, v in st.items()
                        if k in ("Pieces", "Pairs", "Attack", "T-spins", "Tetrises", "Best combo", "Best chain",
                                 "Average chain", "Perfect clears", "All clears")]
                parts.append(f"<b>{d['players'][i].get('name', '?')}</b>: " + ", ".join(keep))
            text += "<br>" + theme.span("Final: " + " | ".join(parts), theme.INK2)
        chains = d.get("chains")
        if chains and not any(game_of(d, i) == "tetris" for i in range(len(d["players"]))):
            text += "<br>" + theme.span("chains fired: " + " | ".join(
                f"{d['players'][i].get('name', '?')}: {', '.join(map(str, c)) or 'none'}"
                for i, c in enumerate(chains)), theme.INK2)
        self.info.setText(text)

    def delete(self):
        if not self.path:
            return
        if QMessageBox.question(self, "Delete replay", "Delete this replay? Bots will no longer learn from it.") \
                != QMessageBox.Yes:
            return
        try:
            import os
            os.remove(self.path)
        except OSError:
            pass
        self.path = None
        self.reload()
