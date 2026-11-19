"""Replay browser: step through recorded games move by move."""
from __future__ import annotations

from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QListWidget, QListWidgetItem, QPushButton,
                               QLabel, QSlider, QMessageBox, QSizePolicy)

from ..paths import replays_dir
from ..replay import list_replays, load_replay, board_from_str
from ..rules import H, move_index
from . import theme
from .board import FieldPainter, plan_cells, draw_next_queue, draw_header, draw_garbage_indicator, font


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
            p.drawText(self.rect(), Qt.AlignCenter, "Select a replay")
            p.end()
            return
        mv = d["moves"][self.k]
        n = len(d["players"])
        w, h = self.width(), self.height()
        # the same header layout as the play screen: name and score, then the garbage tray
        cell = max(12.0, min(w / (20.0 if n == 2 else 12.0), h / 16.4))
        top = (h - 15.4 * cell) / 2 + 2.0 * cell
        fw = 6 * cell
        total = 18.0 * cell if n == 2 else 9.4 * cell
        left = (w - total) / 2
        xs = [left, left + total - fw] if n == 2 else [left]
        mover = mv["p"]
        boards = {mover: board_from_str(mv["b"])}
        if n == 2:
            boards[1 - mover] = board_from_str(mv["o"])
        scores = {mover: mv["sc"], 1 - mover: mv["os"]}
        pend = {mover: mv["pd"], 1 - mover: mv["op"]}
        for i in range(n):
            fp = FieldPainter(p, xs[i], top, cell)
            fp.background()
            fp.cells(boards[i])
            pl = d["players"][i]
            draw_header(p, xs[i], top - 1.85 * cell, fw, cell, pl.get("name", "?"), scores.get(i, 0),
                        active=i == mover)
            if pend.get(i, 0):
                draw_garbage_indicator(p, QRectF(xs[i], top - 1.0 * cell, fw, cell * 0.8), pend[i], 0, cell)
            if i == mover:
                mi = move_index(mv["x"], mv["r"])
                pair = tuple(mv["q"][0])
                for cells in plan_cells(boards[i], [pair], [mi]):
                    for col, row, colour in cells:
                        if row < H:
                            fp.blob(col, row, colour, 0.95)
                            fp.outline(col, row, theme.INK, max(2.0, cell * 0.08))
                nx = xs[i] + fw + 0.7 * cell if (i == 0) else xs[i] - 1.7 * cell
                draw_next_queue(p, nx, top, cell, tuple(mv["q"][1]), tuple(mv["q"][2]), toward=1 if i == 0 else -1)
        p.end()


class ReplaysPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.data = None
        self.path = None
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
        for path in paths[:300]:
            try:
                d = load_replay(path)
            except Exception:
                continue
            names = " vs ".join(pl.get("name", "?") for pl in d.get("players", []))
            w = d.get("winner")
            if len(d.get("players", [])) == 1:
                res = f"{(d.get('scores') or [0])[0]:,} pts"
            else:
                res = "draw" if w == -1 else (f"{d['players'][w].get('name', '?')} won" if w in (0, 1) else "unfinished")
            if any(pl.get("kind") == "human" for pl in d.get("players", [])):
                human += 1
            it = QListWidgetItem(f"{d.get('time', path.name)}\n{names}\n{res} - {len(d.get('moves', []))} moves")
            it.setData(Qt.UserRole, str(path))
            self.list.addItem(it)
            if cur is not None and str(path) == str(cur):
                self.list.setCurrentItem(it)
        self.list.blockSignals(False)
        self.count.setText(f"{len(paths)} replays · {human} with your moves")
        if self.list.currentItem() is None:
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
        rot = ("up", "right", "down", "left")[mv["r"]]
        text = (f"<b>Move {k + 1} of {len(d['moves'])}</b> · {mv['f'] // 60}s · "
                f"<b>{pl.get('name', '?')}</b> places in column {mv['x'] + 1}, partner {rot}")
        if mv.get("in"):
            text += " · " + theme.span(f"{mv['in']} garbage incoming", theme.BAD)
        if mv.get("n"):
            text += "<br>" + theme.span(mv["n"], theme.INK2)
        chains = d.get("chains")
        if chains:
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
