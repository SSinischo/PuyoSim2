"""Desktop PySide6 tabs for Puyo Lab and Tetris Lab.

Provides full parity with the web/mobile Labs:
- Puyo Lab: Live/Paused/Edit modes, custom board sizes (Classic 6x12, Tiny Puyo 10x18, or arbitrary 4..12 x 6..20),
  link-by-link chain breakdowns, undo/redo, incoming garbage practice, 6x12 AI hints/move, 6 Challenge Modes and
  strict modifier-scoped high-score leaderboards.
- Tetris Lab: Live/Paused/Edit/Opening Trainer modes, board editor, Opening Trainer (20 community openers with
  Smart Bag, Guided/Blind modes, Peek, Auto-Step and mastery tracking), Tetris AI hints/move, 7 Challenge Modes,
  clear history breakdown and strict modifier-scoped high-score leaderboards.
"""
from __future__ import annotations

import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from PySide6.QtCore import Qt, QTimer, QRectF, QPointF
from PySide6.QtGui import QKeySequence, QPainter, QShortcut, QColor, QPen, QLinearGradient, QRadialGradient
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QFormLayout, QPushButton, QComboBox,
    QSpinBox, QCheckBox, QLabel, QScrollArea, QDialog, QDialogButtonBox, QTextBrowser,
    QSizePolicy, QFrame,
)

from ..engine import Match, PH_FALL, PH_POP, DX
from ..rules import MOVE_X, MOVE_ROT
from ..ai.search import SearchAI, PRESETS as PUYO_PRESETS
from ..session import HumanInput, countdown_step, COUNTDOWN_FRAMES, GO_FRAMES
from ..settings import DEFAULTS, PLAY_ACTIONS
from ..tetris import core as tc, openbook
from ..tetris.rules import W as TW, VIS as TVIS, CELLS, TetrisTiming
from ..tetris.search import TetrisSearchAI, PRESETS as TPRESETS
from ..tetris.engine import PH_CLEAR
from ..lab.highscores import (
    HighScoreStore, RecordResult, ScoreBucket, format_metric, format_time_ms,
)
from ..lab.challenges import (
    PUYO_CHALLENGES, TETRIS_CHALLENGES, puyo_challenge_meta, puyo_challenge_name, puyo_modifier_scope,
    tetris_challenge_meta, tetris_challenge_name, tetris_modifier_scope,
)
from ..lab.puyo_lab import (
    PuyoLabGame, PuyoLabSettings, BOARD_PRESETS, MIN_COLS, MAX_COLS, MIN_ROWS, MAX_ROWS,
    spawn_col, get_heights, first_pops_dims, analyze_chain_dims,
)
from ..lab.tetris_lab import TetrisLabGame, TetrisLabSettings
from . import theme
from .board import NEXT_PAIR_RIGHT, draw_countdown, draw_next_queue, font, mix_color, next_queue_height, with_alpha
from .controls import build_keymap, display_name
from .tboard import HOLD_LEFT, NEXT_RIGHT, SCALE, TFieldPainter, draw_tetris_hold, draw_tetris_next
from .widgets import Section


def _bucket_html(bucket: ScoreBucket, highlight_date: float | None = None) -> str:
    rows = []
    for i, e in enumerate(bucket.entries, 1):
        hl = " style='background:rgba(63,209,139,0.18);'" if (highlight_date is not None and abs(e.date - highlight_date) < 0.01) else ""
        sec = f" <span style='color:#8fa0bc;'>({int(round(e.secondary)):,} {e.secondary_label})</span>" if e.secondary is not None and e.secondary_label else ""
        dt = time.strftime("%b %d", time.localtime(e.date)) if e.date else ""
        rows.append(
            f"<tr{hl}><td>{i}</td><td><b>{format_metric(e.value, bucket.metric)}</b>{sec}</td>"
            f"<td style='color:#8fa0bc;'>{e.summary}</td><td style='color:#5d6b82;'>{dt}</td></tr>"
        )
    return (
        f"<div style='margin-bottom:10px;'>"
        f"<div style='font-weight:700;color:#ecf0f7;'>{bucket.mode_name}</div>"
        f"<div style='font-size:11px;color:#8fa0bc;margin-bottom:4px;'>{bucket.mod_label}</div>"
        f"<table width='100%' cellspacing='0' cellpadding='3' style='font-size:12px;'>"
        f"<tr style='color:#5d6b82;text-align:left;'><th>#</th><th>Result</th><th>Details</th><th>Date</th></tr>"
        + "".join(rows)
        + "</table></div>"
    )


def _show_all_highscores_dialog(parent: QWidget, store: HighScoreStore, game: str, title: str):
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    dlg.resize(580, 480)
    lay = QVBoxLayout(dlg)
    view = QTextBrowser()
    buckets = store.list_buckets(game)
    if not buckets:
        view.setHtml("<p style='color:#8fa0bc;'>No high scores recorded yet. Play any challenge mode to start recording!</p>")
    else:
        view.setHtml("".join(_bucket_html(b) for b in buckets))
    lay.addWidget(view)
    bb = QDialogButtonBox(QDialogButtonBox.Close)
    bb.rejected.connect(dlg.reject)
    bb.accepted.connect(dlg.accept)
    lay.addWidget(bb)
    dlg.exec()


def _show_summary_dialog(
    parent: QWidget,
    *,
    title: str,
    won: bool,
    reason: str,
    metric: str,
    value: float,
    elapsed_ms: float,
    mod_label: str,
    stats_html: str,
    record: RecordResult | None,
    on_retry,
    on_free,
    retry_keys=(),
):
    dlg = QDialog(parent)
    dlg.setWindowTitle(f"{title} — Summary")
    dlg.resize(480, 440)
    lay = QVBoxLayout(dlg)
    badge = ""
    if record is not None and record.is_new_best:
        badge = "<div style='color:#f5bc47;font-weight:800;font-size:15px;'>★ NEW HIGH SCORE!</div>"
    elif record is not None and record.rank > 0:
        badge = f"<div style='color:#4f8ff7;font-weight:700;'>Ranked #{record.rank}</div>"
    col = "#3fd18b" if won else "#f5bc47"
    html = (
        f"<div style='text-align:center;padding:8px;'>"
        f"{badge}"
        f"<div style='color:{col};font-weight:700;margin-top:4px;'>{reason}</div>"
        f"<div style='font-size:28px;font-weight:800;color:#ecf0f7;margin:6px 0;'>{format_metric(value, metric)}</div>"
        f"<div style='color:#8fa0bc;font-size:12px;'>Time {format_time_ms(elapsed_ms)} · {mod_label}</div>"
        f"</div>"
        f"<div style='margin:6px 0;'>{stats_html}</div>"
    )
    if record is not None:
        hl = record.bucket.entries[record.rank - 1].date if 1 <= record.rank <= len(record.bucket.entries) else None
        html += "<hr/>" + _bucket_html(record.bucket, highlight_date=hl)
    view = QTextBrowser()
    view.setHtml(html)
    lay.addWidget(view)
    row = QHBoxLayout()
    b_retry = QPushButton("Play Again")
    b_free = QPushButton("Back to Free Play")
    b_close = QPushButton("Close")
    row.addWidget(b_retry)
    row.addWidget(b_free)
    row.addWidget(b_close)
    lay.addLayout(row)
    b_retry.clicked.connect(lambda: (dlg.accept(), on_retry()))
    for code in retry_keys:
        QShortcut(QKeySequence(code), dlg, b_retry.click)
    b_free.clicked.connect(lambda: (dlg.accept(), on_free()))
    b_close.clicked.connect(dlg.reject)
    dlg.exec()


FRAME_MS = 1000.0 / 60.0
# keys for what only the labs can do; a key bound in the Controls window keeps the action it has there
LAB_KEYS = {int(Qt.Key_E): "edit", int(Qt.Key_Y): "redo", int(Qt.Key_B): "bot", int(Qt.Key_O): "opener"}


class LabCanvas(QWidget):
    """The board of a lab; its keys go to the page."""

    def __init__(self, page, min_width):
        super().__init__()
        self.page = page
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(min_width, 520)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def keyPressEvent(self, e):
        if not e.isAutoRepeat() and self.page.on_key(e.key(), True):
            return
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if not e.isAutoRepeat():
            self.page.on_key(e.key(), False)

    def focusNextPrevChild(self, nxt):
        return False            # Tab is a game key (Controls)

    def focusOutEvent(self, e):
        self.page.keys.reset()
        super().focusOutEvent(e)


class LabPage(QWidget):
    """What the two labs share: a clock in real time, the user's own keys with auto-repeat, hints worked out in the
    background, and challenges that are set up without touching the game being played. A lab adds its panels, its
    canvas and _piece_in_play, _hint_task, _play_hint, _moves and _refresh_after_move."""

    def __init__(self, main_win, store: HighScoreStore, game):
        super().__init__()
        self.main_win = main_win
        self.store = store
        self.game = game
        self.game.on_challenge_end = lambda st: QTimer.singleShot(0, lambda: self._on_challenge_end(st))
        self.ch_setup = replace(game.s.challenge)      # as chosen in the list; the game gets it on Start
        self.keys = HumanInput()
        self._down_pressed = False
        self.reload_controls()
        self.current_hint = None
        self._hint_ai = None
        self._hint_for = None                          # the piece the hint was last worked out for
        self._hint_job = None
        self._hint_pool = ThreadPoolExecutor(1)
        self._last_t = time.perf_counter()
        self._behind_ms = 0.0                          # time the game still has to catch up with
        self.countdown = 0                             # frames of "3, 2, 1" left; the game stands still meanwhile
        self._since_go = GO_FRAMES                     # frames since the countdown ended ("GO!" shows at first)
        self._not_started = True                       # no countdown yet and no piece placed in this game
        if main_win is not None:
            self.game.set_no_animations(main_win.settings["no_animations"])

    def _start_clock(self):
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._tick)
        self.timer.start()

    # ------------------------------------------------------------------ keys
    def _key_repeat(self, settings) -> tuple:
        return (settings["das_delay"], settings["das_repeat"])

    def reload_controls(self):
        """Take over the key bindings and the key repeat of the Controls and Settings windows."""
        s = self.main_win.settings if self.main_win is not None else None
        self.keymap = build_keymap(s.d.get("controls") if s is not None else None)
        self.keys = HumanInput(*self._key_repeat(s if s is not None else DEFAULTS))

    def reload_animations(self):
        """Take over "No animations" of the Settings window. Free play goes on; a running challenge starts again,
        because its record counts for the pace it was played at."""
        on = bool(self.main_win.settings["no_animations"]) if self.main_win is not None else False
        if on == self.game.s.no_animations:
            return
        self.game.set_no_animations(on)
        if self._challenge_running():
            self.new_game()
        self.refresh_all()

    def keys_help(self) -> str:
        def key(action):
            return " or ".join(display_name(n) for n in names.get(action, ())) or "-"
        names = {}
        for code, action in list(self.keymap.items()) + [(k, a) for k, a in LAB_KEYS.items() if k not in self.keymap]:
            names.setdefault(action, []).append(QKeySequence(code).toString(QKeySequence.PortableText))
        rows = "".join(f"<tr><td><b>{key(a)}</b></td><td>{label}</td></tr>" for a, label in self.KEY_HELP)
        return ("<p>The keys are the ones of the Play page (<b>Controls</b> changes them), plus a few for the lab:</p>"
                f"<table cellpadding='3'>{rows}</table>")

    def _key_actions(self) -> dict:
        g = self.game
        return dict(
            pause=lambda: self.set_mode("paused" if g.s.mode == "live" else "live"),
            edit=lambda: self.set_mode("paused" if g.s.mode == "edit" else "edit"),
            undo=lambda: (g.undo(), self.refresh_all()), redo=lambda: (g.redo(), self.refresh_all()),
            new_game=self.new_game, bot=self.play_bot_move, hint=self.play_bot_move,
            toggle_hints=self.chk_hints.toggle,
            help=lambda: self.main_win.show_help() if self.main_win is not None else None)

    def on_key(self, key: int, down: bool) -> bool:
        action = self.keymap.get(int(key)) or LAB_KEYS.get(int(key))
        if action in PLAY_ACTIONS:
            if down:
                self.keys.press(action)
                self._down_pressed = self._down_pressed or action == "down"
            else:
                self.keys.release(action)
            return True
        do = self._key_actions().get(action)
        if do is None:
            return False
        if down:
            do()
            self.canvas.update()
        return True

    def keyPressEvent(self, e):
        """Keys that the focused part of the side panel has no use for: "new game" works from there too."""
        if not e.isAutoRepeat() and self.keymap.get(int(e.key())) == "new_game":
            self.new_game()
            return
        super().keyPressEvent(e)

    def _new_game_keys(self) -> list:
        return [code for code, action in self.keymap.items() if action == "new_game"]

    def _feed_keys(self, inp, in_play: bool):
        """The keys of one frame. Paused, "down" counts once per press (it moves or drops the piece at once)."""
        if in_play:
            self.keys.apply(inp)
            if self.game.s.mode != "live" and not self.game.is_challenge:
                inp.down = self._down_pressed
        else:                                           # between two pieces only a rotation is kept for the next one
            self.keys.queue = [a for a in self.keys.queue if a in ("cw", "ccw")]
        self._down_pressed = False

    # ------------------------------------------------------------------ clock
    def _tick(self):
        now = time.perf_counter()
        dt, self._last_t = (now - self._last_t) * 1000.0, now
        if self.isVisible():
            self.advance(dt)

    def advance(self, ms: float):
        """Let the game run for this long, in whole frames (a long stall is not made up for)."""
        self._behind_ms = min(self._behind_ms + ms, 100.0)
        moves = self._moves()
        while self._behind_ms >= FRAME_MS:
            self._behind_ms -= FRAME_MS
            if self.countdown > 0:
                self.countdown -= 1
                self._not_started = self.countdown > 0
                self._since_go = 0
                self.keys.queue.clear()                 # taps during the countdown don't carry into the game
                self._down_pressed = False
                continue
            self._since_go = min(self._since_go + 1, GO_FRAMES)
            self._feed_keys(*self._inputs())
            self.game.update(FRAME_MS)
        if self._moves() != moves:
            self._not_started = False
            self._refresh_after_move()
        elif self.game.ch.active:
            self._update_ch_hud()
        if self._piece_in_play() != self._hint_for:     # the next piece only comes once the last one has settled
            self._compute_hint()
        self._take_hint()
        self.canvas.update()

    def _start_countdown(self):
        """3, 2, 1 before a new game that runs by itself (live or a challenge). In the other modes the piece waits
        for the player anyway; a game that is still untouched then gets its countdown when it goes live."""
        wanted = self.game.s.mode == "live" and self._not_started and self._moves() == 0
        self.countdown = COUNTDOWN_FRAMES if wanted else 0
        self._since_go = GO_FRAMES

    def countdown_text(self):
        return countdown_step(self.countdown, self._since_go)

    # ------------------------------------------------------------------ hints
    def _compute_hint(self):
        """Start working out the hint for the piece in play (Strong takes 0.15 s: too long for the drawing thread)."""
        self._hint_for = self._piece_in_play()
        self.current_hint = None
        self._ask_hint(self.chk_hints.isChecked())

    def _ask_hint(self, wanted=True):
        if self._hint_job is not None:
            self._hint_job.cancel()
        task = self._hint_task() if wanted else None
        self._hint_job = self._hint_pool.submit(task) if task is not None else None

    def _take_hint(self, wait=False):
        job = self._hint_job
        if job is None or not (wait or job.done()):
            return
        self._hint_job = None
        try:
            self.current_hint = job.result()
        except Exception:
            traceback.print_exc()                       # no hint for this piece, but the reason must not be lost

    def play_bot_move(self):
        if self.countdown > 0:
            return
        if self.current_hint is None:
            if self._hint_job is None:
                self._ask_hint()
            self._take_hint(wait=True)
        if self.current_hint is not None and self._hint_task() is not None:
            mv, self.current_hint = self.current_hint, None
            self._play_hint(mv)
            self.refresh_all()

    # ------------------------------------------------------------------ games and challenges
    def set_mode(self, m: str):
        before = self.game.s.mode
        self.game.set_mode(m)
        if self.game.s.mode != before:
            self._start_countdown()
        self.refresh_all()
        self.canvas.setFocus()

    def new_game(self):
        self.game.new_game()
        self.keys.reset()
        self._not_started = True
        self._start_countdown()
        self._compute_hint()
        self.refresh_all()
        self.canvas.setFocus()

    def _start_challenge(self):
        self._sync_ch_params()
        if self.ch_setup.id != "free":
            self.game.s.challenge = replace(self.ch_setup)
            self.new_game()

    def _exit_challenge(self):
        self.cb_ch.setCurrentIndex(0)
        self.game.s.challenge.id = "free"
        self.new_game()

    def _challenge_running(self) -> bool:
        return self.game.ch.active and not self.game.ch.finished

    def _shown_challenge(self):
        """The challenge whose high scores are shown: the one being played, else the one chosen in the list."""
        return self.game.s.challenge if self.game.is_challenge else self.ch_setup

    @staticmethod
    def _set_form_row_visible(form: QFormLayout, widget: QWidget, visible: bool):
        widget.setVisible(visible)
        lab = form.labelForField(widget)
        if lab is not None:
            lab.setVisible(visible)


# ============================================================================= PUYO LAB CANVAS & PAGE
PUYO_SIDE = NEXT_PAIR_RIGHT + 1.3               # room for the queue right of a Puyo field, in cells
TETRIS_SIDE = (HOLD_LEFT + 0.1) / SCALE         # room for HOLD and NEXT on each side of a Tetris field, in blocks


def puyo_lab_geo(w, h, cols, vis):
    """Left edge, top of the hidden row and cell size of a Puyo Lab field with its queue in a w x h canvas."""
    cell = max(10.0, min((w - 40) / (cols + PUYO_SIDE), (h - 40) / (vis + 1.6)))
    return (w - (cols + PUYO_SIDE) * cell) / 2.0, (h - (vis + 1) * cell) / 2.0, cell


def tetris_lab_geo(w, h):
    """Left edge, top of the visible rows and block size of a Tetris Lab field with HOLD and NEXT in a w x h canvas."""
    b = max(10.0, min((w - 40) / (TW + 2 * TETRIS_SIDE), (h - 36) / (TVIS + 2.0)))
    return (w - TW * b) / 2.0, (h - TVIS * b) / 2.0 + b * 0.4, b


def draw_puyo_lab_queue(p: QPainter, x0, y0, cell, cols, vis, pairs, now=False):
    """The queue where the VS page has it; smaller only where a low board could not hold all its pairs."""
    c = cell * min(1.0, vis / (next_queue_height(len(pairs)) - 1.0))
    return draw_next_queue(p, x0 + cols * cell + NEXT_PAIR_RIGHT * c, y0 + cell - c, c, pairs, now=now)


class PuyoLabCanvas(LabCanvas):
    """Variable-size Puyo Lab field + next queue painter with keyboard and mouse-edit input."""

    def __init__(self, page: "PuyoLabPage"):
        super().__init__(page, 460)
        self._geo = (0.0, 0.0, 20.0, 6, 12)  # x0, y0, cell, cols, vis
        self._painting = False
        self._erase_stroke = False

    def _cell_at(self, px: float, py: float):
        x0, y0, c, cols, vis = self._geo
        h = vis + 1
        col = int((px - x0) // c)
        row = h - 1 - int((py - y0) // c)
        if 0 <= col < cols and 0 <= row < h:
            return col, row
        return None

    def mousePressEvent(self, e):
        self.setFocus()
        g = self.page.game
        if g.halted:
            g.resume()
            self.update()
            return
        if g.s.mode == "edit" and not g.is_challenge and e.button() == Qt.LeftButton:
            pos = self._cell_at(e.position().x(), e.position().y())
            if pos is not None:
                self._painting = True
                col, row = pos
                self._erase_stroke = g.brush != 0 and int(g.edit_board[col, row]) == g.brush
                g.edit_paint(col, row, 0 if self._erase_stroke else g.brush)
                self.page.refresh_info()
                self.update()

    def mouseMoveEvent(self, e):
        if self._painting:
            g = self.page.game
            pos = self._cell_at(e.position().x(), e.position().y())
            if pos is not None:
                g.edit_paint(pos[0], pos[1], 0 if self._erase_stroke else g.brush)
                self.page.refresh_info()
                self.update()

    def mouseReleaseEvent(self, e):
        self._painting = False

    def _draw_blob(self, p: QPainter, cx: float, cy: float, c: float, colour: int, alpha: float = 1.0, glow: float = 0.0):
        rx, ry = c * 0.44, c * 0.43
        base = theme.BLOB.get(int(colour), theme.MUTED)
        if colour == 6:
            grad = QRadialGradient(cx - rx * 0.25, cy - ry * 0.28, rx * 1.35)
            grad.setColorAt(0.0, with_alpha(QColor("#e8f1fb"), alpha * 0.9))
            grad.setColorAt(0.6, with_alpha(QColor("#8aa0bc"), alpha * 0.85))
            grad.setColorAt(1.0, with_alpha(QColor("#364354"), alpha * 0.96))
            p.setPen(QPen(with_alpha(QColor("#c7d8ed"), alpha * 0.85), max(1.0, c * 0.045)))
            p.setBrush(grad)
            p.drawEllipse(QPointF(cx, cy), rx * 0.95, ry * 0.95)
            return
        lit = mix_color(base, QColor("#ffffff"), glow * 0.72) if glow > 0 else base
        grad = QRadialGradient(cx - rx * 0.28, cy - ry * 0.3, rx * 1.38)
        grad.setColorAt(0.0, with_alpha(lit.lighter(150), alpha))
        grad.setColorAt(0.45, with_alpha(lit, alpha))
        grad.setColorAt(1.0, with_alpha(lit.darker(160), alpha))
        p.setPen(QPen(with_alpha(lit.darker(220), alpha * 0.9), max(1.0, c * 0.05)))
        p.setBrush(grad)
        p.drawEllipse(QPointF(cx, cy), rx, ry)
        p.setPen(Qt.NoPen)
        p.setBrush(with_alpha(QColor("#ffffff"), alpha * 0.55))
        p.drawEllipse(QPointF(cx - rx * 0.28, cy - ry * 0.32), rx * 0.26, ry * 0.17)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        bg = QRadialGradient(w * 0.5, h * 0.42, max(w, h) * 0.72)
        bg.setColorAt(0.0, QColor("#151c29"))
        bg.setColorAt(1.0, theme.BG)
        p.fillRect(self.rect(), bg)

        g = self.page.game
        cols, vis = g.cols, g.vis
        rows_h = vis + 1
        x0, y0, cell = puyo_lab_geo(w, h, cols, vis)
        self._geo = (x0, y0, cell, cols, vis)

        def cx(col):
            return x0 + (col + 0.5) * cell

        def cy(row):
            return y0 + (rows_h - row - 0.5) * cell

        rect = QRectF(x0, y0 + cell, cols * cell, vis * cell)
        p.setPen(QPen(QColor("#2c374c"), 1.5))
        p.setBrush(QColor("#141a26"))
        p.drawRoundedRect(rect.adjusted(-5, -5, 5, 5), 10, 10)
        grad = QLinearGradient(rect.left(), rect.top(), rect.left(), rect.bottom())
        grad.setColorAt(0.0, QColor("#080c13"))
        grad.setColorAt(1.0, QColor("#0e1420"))
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(rect.adjusted(-2, -2, 2, 2), 7, 7)
        p.setPen(QPen(with_alpha(theme.GRID, 0.7), 1))
        for i in range(1, cols):
            p.drawLine(QPointF(x0 + i * cell, rect.top()), QPointF(x0 + i * cell, rect.bottom()))
        for j in range(1, vis):
            p.drawLine(QPointF(rect.left(), rect.top() + j * cell), QPointF(rect.right(), rect.top() + j * cell))

        # Spawn X
        sx, sy = cx(spawn_col(cols)), cy(vis - 1)
        m = cell * 0.26
        p.setPen(QPen(with_alpha(theme.BAD, 0.72), max(1.6, cell * 0.065), Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(sx - m, sy - m), QPointF(sx + m, sy + m))
        p.drawLine(QPointF(sx - m, sy + m), QPointF(sx + m, sy - m))

        edit = g.s.mode == "edit" and not g.is_challenge
        board = g.edit_board if edit else g.board
        if edit:
            p.setPen(QPen(with_alpha(theme.GRID, 0.6), 1, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(x0, y0, cols * cell, cell))

        preview = first_pops_dims(board, vis) if (edit or g.halted) else None
        # Draw links + blobs
        for x in range(cols):
            for y in range(rows_h):
                col = int(board[x, y])
                if col == 0:
                    continue
                alpha = 0.42 if y >= vis else 1.0
                glow = 0.55 if (preview is not None and preview[x, y]) else 0.0
                if not edit and g.phase == PH_POP and g.mark[x, y]:
                    glow = 0.85
                self._draw_blob(p, cx(x), cy(y), cell, col, alpha=alpha, glow=glow)

        # Bot hint ghost on 6x12
        hint = self.page.current_hint
        if not edit and hint is not None and g.phase == PH_FALL and g.piece is not None and g.is_classic:
            hx, hrot = int(MOVE_X[hint]), int(MOVE_ROT[hint])
            hs = get_heights(g.board)
            pairs = [(hx, int(hs[hx]), g.piece.ca), (hx, int(hs[hx]) + 1, g.piece.cc)] if hrot == 0 else (
                [(hx, int(hs[hx]) + 1, g.piece.ca), (hx, int(hs[hx]), g.piece.cc)] if hrot == 2
                else [(hx, int(hs[hx]), g.piece.ca), (hx + DX[hrot], int(hs[hx + DX[hrot]]), g.piece.cc)]
            )
            for gx, gy, gc in pairs:
                if 0 <= gx < cols and gy < rows_h:
                    base = theme.BLOB.get(gc, theme.ACCENT)
                    p.setPen(QPen(base.lighter(135), max(1.6, cell * 0.07), Qt.DashLine))
                    p.setBrush(with_alpha(base, 0.2))
                    p.drawEllipse(QPointF(cx(gx), cy(gy)), cell * 0.4, cell * 0.4)

        # Active piece & ghost
        if not edit and g.phase == PH_FALL and g.piece is not None:
            pc = g.piece
            if g.s.ghost:
                hs = get_heights(g.board)
                land = [(pc.x, int(hs[pc.x]), pc.ca), (pc.x, int(hs[pc.x]) + 1, pc.cc)] if pc.rot == 0 else (
                    [(pc.x, int(hs[pc.x]) + 1, pc.ca), (pc.x, int(hs[pc.x]), pc.cc)] if pc.rot == 2
                    else [(pc.x, int(hs[pc.x]), pc.ca), (pc.x + DX[pc.rot], int(hs[pc.x + DX[pc.rot]]), pc.cc)]
                )
                for lx, ly, lcol in land:
                    if 0 <= lx < cols and ly < pc.y - 0.5 and ly < vis:
                        base = theme.BLOB.get(lcol, theme.MUTED)
                        p.setPen(QPen(with_alpha(base.lighter(130), 0.55), max(1.2, cell * 0.05)))
                        p.setBrush(with_alpha(base, 0.14))
                        p.drawEllipse(QPointF(cx(lx), cy(ly)), cell * 0.35, cell * 0.35)
            for bx, by, bcol in pc.cells():
                if by <= rows_h:
                    self._draw_blob(p, cx(bx), cy(by), cell, bcol)
            p.setPen(QPen(with_alpha(QColor("#ffffff"), 0.72), max(1.5, cell * 0.055)))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(cx(pc.x), cy(pc.y)), cell * 0.47, cell * 0.47)

        # Pending garbage badge
        if g.pending > 0:
            p.setPen(theme.BAD)
            p.setFont(font(max(11, cell * 0.4), True))
            p.drawText(QRectF(x0, y0, cols * cell, cell), Qt.AlignCenter, f"Incoming: {g.pending}")

        # The queue, as on the VS page; the editor's starts with the pair in play
        draw_puyo_lab_queue(p, x0, y0, cell, cols, vis, g.queue_pairs(max(1, g.s.next_visible)), now=edit)

        # Popup / banner
        if g.popup is not None and g.frame - g.popup.get("frame", 0) < 70:
            p.setPen(theme.WARN)
            p.setFont(font(max(16, cell * 0.72), True))
            p.drawText(rect, Qt.AlignCenter, str(g.popup.get("text", "")))
        if g.over:
            p.setBrush(with_alpha(QColor("#0a0e16"), 0.68))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(rect, 7, 7)
            msg = "COMPLETE!" if (g.ch.active and g.ch.won) else (g.ch.reason.upper() if g.ch.active else "GAME OVER")
            p.setPen(theme.GOOD if (g.ch.active and g.ch.won) else theme.BAD)
            p.setFont(font(max(18, cell * 0.75), True))
            p.drawText(rect, Qt.AlignCenter, msg)
        cd = self.page.countdown_text()
        if cd is not None:
            draw_countdown(p, rect, rect.width() / 6, *cd)      # as large as on the VS page, whatever the board size
        p.end()


class PuyoLabPage(LabPage):
    KEY_HELP = (("left", "move left"), ("right", "move right"), ("cw", "rotate right"), ("ccw", "rotate left"),
                ("down", "soft drop; paused: drop and lock"), ("hard", "drop and lock"), ("pause", "live / paused"),
                ("undo", "undo"), ("redo", "redo"), ("edit", "board editor"), ("new_game", "new game"),
                ("bot", "the AI plays this pair"), ("toggle_hints", "hint on / off"),
                ("step", "next link of a chain that is being stepped"))

    def __init__(self, main_win, store: HighScoreStore):
        super().__init__(main_win, store, PuyoLabGame(PuyoLabSettings(), store))

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(12)
        self.canvas = PuyoLabCanvas(self)
        root.addWidget(self.canvas, 3)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setMinimumWidth(340)
        scroll.setMaximumWidth(420)
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 6, 0)
        sl.setSpacing(10)

        # Mode & actions
        g_mode = Section("Puyo Lab Mode", self.keys_help(), "The keys of the lab")
        ml = QVBoxLayout(g_mode)
        r_m = QHBoxLayout()
        self.btn_modes: dict[str, QPushButton] = {}
        for mid, lab in (("live", "Live"), ("paused", "Paused"), ("edit", "Edit")):
            b = QPushButton(lab)
            b.setCheckable(True)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, m=mid: self.set_mode(m))
            self.btn_modes[mid] = b
            r_m.addWidget(b)
        ml.addLayout(r_m)
        r_a = QHBoxLayout()
        self.b_new = QPushButton("New Game")
        self.b_undo = QPushButton("Undo")
        self.b_redo = QPushButton("Redo")
        self.b_bot = QPushButton("Bot Move")
        for b in (self.b_new, self.b_undo, self.b_redo, self.b_bot):
            b.setFocusPolicy(Qt.NoFocus)
            r_a.addWidget(b)
        self.b_new.clicked.connect(self.new_game)
        self.b_undo.clicked.connect(lambda: (self.game.undo(), self.refresh_all()))
        self.b_redo.clicked.connect(lambda: (self.game.redo(), self.refresh_all()))
        self.b_bot.clicked.connect(self.play_bot_move)
        ml.addLayout(r_a)
        self.chk_hints = QCheckBox("Show 6×12 AI Hint")
        self.chk_hints.setFocusPolicy(Qt.NoFocus)
        self.chk_hints.toggled.connect(lambda _: self._compute_hint())
        ml.addWidget(self.chk_hints)
        sl.addWidget(g_mode)

        # Edit tools
        self.g_edit = Section("Board Editor")
        el = QVBoxLayout(self.g_edit)
        self.palette_row = QHBoxLayout()
        el.addLayout(self.palette_row)
        er = QHBoxLayout()
        b_drop = QPushButton("Drop All")
        b_sim = QPushButton("Simulate")
        b_clr = QPushButton("Clear")
        b_play = QPushButton("Play")
        for b in (b_drop, b_sim, b_clr, b_play):
            b.setFocusPolicy(Qt.NoFocus)
            er.addWidget(b)
        b_drop.clicked.connect(lambda: (self.game.edit_drop_all(), self.refresh_all()))
        b_sim.clicked.connect(lambda: (self.game.edit_simulate_chain(), self.refresh_all()))
        b_clr.clicked.connect(lambda: (self.game.edit_clear(), self.refresh_all()))
        b_play.clicked.connect(lambda: self.set_mode("paused"))
        el.addLayout(er)
        sl.addWidget(self.g_edit)

        # Board size (Tiny Puyo & Custom)
        self.g_rules = g_size = Section("Board Size (Tiny Puyo & Custom)")
        sf = QFormLayout(g_size)
        self.cb_preset = QComboBox()
        self.cb_preset.setFocusPolicy(Qt.NoFocus)
        for lab, c, r in BOARD_PRESETS:
            self.cb_preset.addItem(lab, (c, r))
        self.cb_preset.addItem("Custom", None)
        self.cb_preset.currentIndexChanged.connect(self._on_preset_changed)
        self.sp_cols = QSpinBox()
        self.sp_cols.setRange(MIN_COLS, MAX_COLS)
        self.sp_cols.setValue(6)
        self.sp_rows = QSpinBox()
        self.sp_rows.setRange(MIN_ROWS, MAX_ROWS)
        self.sp_rows.setValue(12)
        self.sp_cols.valueChanged.connect(self._on_size_spin)
        self.sp_rows.valueChanged.connect(self._on_size_spin)
        self.sp_colors = QSpinBox()
        self.sp_colors.setRange(3, 5)
        self.sp_colors.setValue(4)
        self.sp_colors.valueChanged.connect(lambda v: self._change_rule("colors", v, restart=True))
        self.sp_fall = QSpinBox()
        self.sp_fall.setRange(2, 60)
        self.sp_fall.setValue(16)
        self.sp_fall.setSuffix(" f")
        self.sp_fall.valueChanged.connect(lambda v: self._change_rule("fall_interval", v, restart=False))
        self.chk_fever = QCheckBox("Fever garbage rule")
        self.chk_fever.setFocusPolicy(Qt.NoFocus)
        self.chk_fever.toggled.connect(lambda v: self._change_rule("fever", v, restart=False))
        sf.addRow("Preset", self.cb_preset)
        sf.addRow("Width (cols)", self.sp_cols)
        sf.addRow("Height (rows)", self.sp_rows)
        sf.addRow("Colours", self.sp_colors)
        sf.addRow("Fall speed", self.sp_fall)
        sf.addRow(self.chk_fever)
        gr = QHBoxLayout()
        for n, lab in ((6, "+6 Gb"), (18, "+18"), (30, "+30"), (0, "Clear")):
            b = QPushButton(lab)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, amt=n: self._add_garbage(amt))
            gr.addWidget(b)
        sf.addRow("Garbage", gr)
        sl.addWidget(g_size)

        # Challenges & High Scores
        g_ch = Section("Challenge Modes")
        cf = QVBoxLayout(g_ch)
        self.cb_ch = QComboBox()
        self.cb_ch.setFocusPolicy(Qt.NoFocus)
        for ch in PUYO_CHALLENGES:
            self.cb_ch.addItem(f"{ch.name} — {ch.tagline}", ch.id)
        self.cb_ch.currentIndexChanged.connect(self._on_ch_selected)
        cf.addWidget(self.cb_ch)
        self.lbl_ch_desc = QLabel()
        self.lbl_ch_desc.setWordWrap(True)
        self.lbl_ch_desc.setStyleSheet("color:#8fa0bc;font-size:12px;")
        cf.addWidget(self.lbl_ch_desc)
        self.ch_form = QFormLayout()
        self.sp_ch_time = QSpinBox()
        self.sp_ch_time.setRange(15, 3600)
        self.sp_ch_time.setSingleStep(15)
        self.sp_ch_time.setValue(120)
        self.sp_ch_time.setSuffix(" s")
        self.sp_ch_time.valueChanged.connect(self._sync_ch_params)
        self.sp_ch_blobs = QSpinBox()
        self.sp_ch_blobs.setRange(20, 5000)
        self.sp_ch_blobs.setSingleStep(10)
        self.sp_ch_blobs.setValue(150)
        self.sp_ch_blobs.valueChanged.connect(self._sync_ch_params)
        self.cb_ch_lstyle = QComboBox()
        self.cb_ch_lstyle.addItem("Timed (sec)", "timed")
        self.cb_ch_lstyle.addItem("Pairs per rung", "pieces")
        self.cb_ch_lstyle.currentIndexChanged.connect(self._sync_ch_params)
        self.sp_ch_lbudget = QSpinBox()
        self.sp_ch_lbudget.setRange(6, 300)
        self.sp_ch_lbudget.setValue(45)
        self.sp_ch_lbudget.valueChanged.connect(self._sync_ch_params)
        self.cb_ch_int = QComboBox()
        for k in ("gentle", "normal", "intense"):
            self.cb_ch_int.addItem(k.capitalize(), k)
        self.cb_ch_int.setCurrentIndex(1)
        self.cb_ch_int.currentIndexChanged.connect(self._sync_ch_params)
        self.sp_ch_garb = QSpinBox()
        self.sp_ch_garb.setRange(0, 1000)
        self.sp_ch_garb.setSingleStep(10)
        self.sp_ch_garb.setValue(30)
        self.sp_ch_garb.setSpecialValueText("Endless")
        self.sp_ch_garb.valueChanged.connect(self._sync_ch_params)
        self.ch_form.addRow("Time limit", self.sp_ch_time)
        self.ch_form.addRow("Target blobs", self.sp_ch_blobs)
        self.ch_form.addRow("Ladder limit", self.cb_ch_lstyle)
        self.ch_form.addRow("Ladder budget", self.sp_ch_lbudget)
        self.ch_form.addRow("Intensity", self.cb_ch_int)
        self.ch_form.addRow("Target garbage", self.sp_ch_garb)
        cf.addLayout(self.ch_form)
        ch_btns = QHBoxLayout()
        self.b_start_ch = QPushButton("Start Challenge")
        self.b_free_ch = QPushButton("Free Play")
        self.b_all_hs = QPushButton("All High Scores")
        for b in (self.b_start_ch, self.b_free_ch, self.b_all_hs):
            b.setFocusPolicy(Qt.NoFocus)
            ch_btns.addWidget(b)
        self.b_start_ch.clicked.connect(self._start_challenge)
        self.b_free_ch.clicked.connect(self._exit_challenge)
        self.b_all_hs.clicked.connect(lambda: _show_all_highscores_dialog(self, self.store, "puyo", "Puyo Lab High Scores"))
        cf.addLayout(ch_btns)
        self.lbl_ch_hud = QLabel()
        self.lbl_ch_hud.setWordWrap(True)
        self.lbl_ch_hud.setStyleSheet("padding:6px;border-radius:6px;background:#1a2438;border:1px solid #354c73;color:#ecf0f7;")
        cf.addWidget(self.lbl_ch_hud)
        sl.addWidget(g_ch)

        # Info & High Scores
        g_info = Section("Chain Breakdown & High Scores")
        il = QVBoxLayout(g_info)
        self.info_view = QTextBrowser()
        self.info_view.setMinimumHeight(210)
        il.addWidget(self.info_view)
        sl.addWidget(g_info)

        sl.addStretch(1)
        scroll.setWidget(side)
        root.addWidget(scroll, 2)

        self._rebuild_palette()
        self._on_ch_selected()
        self.refresh_all()

        self._start_clock()

    def _rebuild_palette(self):
        while self.palette_row.count():
            it = self.palette_row.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        items = list(range(1, self.game.s.colors + 1)) + [6, 0]
        labels = {1: "R", 2: "G", 3: "B", 4: "Y", 5: "P", 6: "Gb", 0: "×"}
        for c in items:
            b = QPushButton(labels[c])
            b.setFocusPolicy(Qt.NoFocus)
            b.setCheckable(True)
            b.setChecked(self.game.brush == c)
            if c in theme.BLOB:
                col = theme.BLOB[c].name()
                b.setStyleSheet(f"QPushButton{{background:{col};color:#08101c;font-weight:700;}} QPushButton:checked{{border:2px solid #fff;}}")
            b.clicked.connect(lambda _=False, v=c: self._pick_brush(v))
            self.palette_row.addWidget(b)

    def _pick_brush(self, v: int):
        self.game.brush = v
        self._rebuild_palette()

    def _add_garbage(self, n: int):
        if self.game.is_challenge:
            return
        self.game.pending = 0 if n <= 0 else self.game.pending + n
        self.canvas.update()

    def _on_preset_changed(self):
        data = self.cb_preset.currentData()
        if data is None:
            return
        c, r = data
        self.sp_cols.blockSignals(True)
        self.sp_rows.blockSignals(True)
        self.sp_cols.setValue(c)
        self.sp_rows.setValue(r)
        self.sp_cols.blockSignals(False)
        self.sp_rows.blockSignals(False)
        self.game.s.cols, self.game.s.rows = c, r
        self.new_game()

    def _on_size_spin(self):
        c, r = self.sp_cols.value(), self.sp_rows.value()
        self.game.s.cols, self.game.s.rows = c, r
        idx = self.cb_preset.findData((c, r))
        self.cb_preset.blockSignals(True)
        self.cb_preset.setCurrentIndex(idx if idx >= 0 else self.cb_preset.count() - 1)
        self.cb_preset.blockSignals(False)
        self.new_game()

    def _change_rule(self, attr: str, val, restart: bool):
        setattr(self.game.s, attr, val)
        if restart:
            self.new_game()
            self._rebuild_palette()
        else:
            self.game.timing.fall_interval = self.game.s.fall_interval
            self.game.rules.fever_garbage = self.game.s.fever
            self.refresh_info()

    def _on_ch_selected(self):
        cid = self.cb_ch.currentData()
        self.ch_setup.id = cid
        meta = puyo_challenge_meta(self.ch_setup)
        self.lbl_ch_desc.setText(meta.description)
        self._set_form_row_visible(self.ch_form, self.sp_ch_time, cid in ("score_rush", "chain_crucible", "fever_frenzy"))
        self._set_form_row_visible(self.ch_form, self.sp_ch_blobs, cid == "pop_blitz")
        self._set_form_row_visible(self.ch_form, self.cb_ch_lstyle, cid == "chain_ladder")
        self._set_form_row_visible(self.ch_form, self.sp_ch_lbudget, cid == "chain_ladder")
        self._set_form_row_visible(self.ch_form, self.cb_ch_int, cid == "fever_frenzy")
        self._set_form_row_visible(self.ch_form, self.sp_ch_garb, cid == "garbage_gauntlet")
        self.b_start_ch.setEnabled(cid != "free")
        self.refresh_info()

    def _sync_ch_params(self):
        c = self.ch_setup
        c.time_limit = self.sp_ch_time.value()
        c.target_blobs = self.sp_ch_blobs.value()
        c.ladder_style = self.cb_ch_lstyle.currentData()
        c.ladder_budget = self.sp_ch_lbudget.value()
        c.intensity = self.cb_ch_int.currentData()
        c.target_garbage = self.sp_ch_garb.value()
        self.refresh_info()

    def _piece_in_play(self):
        """Changes with every new pair, also after an undo; None between two pairs."""
        g = self.game
        return None if g.piece is None else (g.moves, g.pair_idx)

    def _hint_task(self):
        """A function that works out the hint for the pair in play, or None where there are no hints."""
        g = self.game
        if g.is_challenge or not g.is_classic or g.s.mode == "edit" or g.over or g.piece is None:
            return None
        if self._hint_ai is None:
            self._hint_ai = SearchAI(PUYO_PRESETS["strong"])
        m = Match(rules=g.rules, timing=g.timing, seed=g.seed, kinds=("puyo",))
        m.seq = g.seq.copy()
        pl = m.players[0]
        pl.board[:] = g.board
        pl.pair_idx = g.pair_idx
        pl.pending = g.pending
        pl.leftover = g.leftover
        pl.all_clear = g.all_clear
        obs = m.observe(0)
        return lambda: int(self._hint_ai.decide(obs).move)

    def _play_hint(self, mv):
        self.game.play_move_6x12(int(MOVE_X[mv]), int(MOVE_ROT[mv]))

    def _key_actions(self) -> dict:
        g = self.game
        return {**super()._key_actions(), "step": g.resume,
                "hint": lambda: g.resume() if g.halted else self.play_bot_move()}

    def _inputs(self):
        return self.game.inp, self.game.phase == PH_FALL

    def _moves(self) -> int:
        return self.game.moves

    def _refresh_after_move(self):
        self.refresh_info()

    def _on_challenge_end(self, st):
        c = self.game.s.challenge
        meta = puyo_challenge_meta(c)
        _, mod_label, _ = puyo_modifier_scope(
            c, cols=self.game.cols, rows=self.game.vis, colors=self.game.s.colors,
            first3=self.game.s.first3, target_points=self.game.s.target_points,
            fever=self.game.s.fever, fall_interval=self.game.s.fall_interval,
            no_animations=self.game.s.no_animations,
        )
        val = float(self.game.score)
        if c.id == "chain_crucible":
            val = float(st.best_chain)
        elif c.id == "pop_blitz":
            val = st.elapsed_ms
        elif c.id == "chain_ladder":
            val = float(st.ladder_cleared)
        elif c.id == "garbage_gauntlet":
            val = st.elapsed_ms if c.target_garbage > 0 else float(st.garbage_cleared)
        stats = f"<b>Score:</b> {self.game.score:,} &nbsp; <b>Max chain:</b> {self.game.max_chain} &nbsp; <b>Pairs:</b> {self.game.moves} &nbsp; <b>Blobs:</b> {st.blobs_popped}"
        _show_summary_dialog(
            self, title=puyo_challenge_name(c), won=st.won, reason=st.reason, metric=meta.metric,
            value=val, elapsed_ms=st.elapsed_ms, mod_label=mod_label, stats_html=stats,
            record=st.record, on_retry=self.new_game, on_free=self._exit_challenge, retry_keys=self._new_game_keys(),
        )
        self.refresh_all()

    def _update_ch_hud(self):
        g = self.game
        if not g.ch.active:
            self.lbl_ch_hud.setVisible(False)
            return
        self.lbl_ch_hud.setVisible(True)
        c = g.s.challenge
        meta = puyo_challenge_meta(c)
        _, _, key = puyo_modifier_scope(
            c, cols=g.cols, rows=g.vis, colors=g.s.colors, first3=g.s.first3,
            target_points=g.s.target_points, fever=g.s.fever, fall_interval=g.s.fall_interval,
            no_animations=g.s.no_animations,
        )
        best = self.store.get_best(key)
        is_cd = meta.timed or (c.id == "chain_ladder" and c.ladder_style == "timed")
        clk = format_time_ms(g.ch.remaining_ms) if is_cd else (
            f"{g.ch.ladder_moves_left} pairs left" if c.id == "chain_ladder" else format_time_ms(g.ch.elapsed_ms)
        )
        best_s = f"Best: {format_metric(best.value, meta.metric)}" if best else "No record yet for these exact settings"
        self.lbl_ch_hud.setText(f"{puyo_challenge_name(c)}  |  {clk}\n{g.challenge_goal_text()}\n{best_s}")

    def refresh_all(self):
        g = self.game
        for mid, b in self.btn_modes.items():
            b.setChecked(g.s.mode == mid)
            b.setEnabled(not (g.is_challenge and mid != "live"))
        self.g_edit.setVisible(g.s.mode == "edit" and not g.is_challenge)
        self.b_undo.setEnabled(g.can_undo())
        self.b_redo.setEnabled(g.can_redo())
        self.b_bot.setEnabled(g.is_classic and not g.is_challenge and g.s.mode != "edit" and not g.over)
        self.g_rules.setEnabled(not self._challenge_running())     # a record counts for the rules it was made with
        self._update_ch_hud()
        self.refresh_info()
        self.canvas.update()

    def refresh_info(self):
        g = self.game
        secs = max(0.001, g.play_ms / 1000.0)
        pps = f"{g.moves / secs:.2f}" if g.play_ms >= 400 else "0.00"
        big = [c for c in g.chains if c >= 2]
        avg = f"{sum(big) / len(big):.1f}" if big else "—"
        parts = [
            f"<div style='font-size:15px;font-weight:700;'>Score: {g.score:,} <span style='color:#8fa0bc;font-size:12px;'>({g.cols}×{g.vis})</span></div>",
            f"<div style='color:#8fa0bc;font-size:12px;margin-bottom:6px;'>Pairs: <b>{g.moves}</b> ({pps}/s) · Time: <b>{format_time_ms(g.play_ms)}</b><br/>"
            f"Max chain: <b>{g.max_chain}</b> · Avg (2+): <b>{avg}</b> · Chains 2+: <b>{len(big)}</b><br/>"
            f"Popped: <b>{g.total_blobs_popped}</b> · Sent: <b>{g.sent}</b> · All clears: <b>{g.all_clears}</b></div>",
        ]
        rep = analyze_chain_dims(g.edit_board, g.vis, g.s.target_points) if g.s.mode == "edit" else g.report
        if rep and rep.links:
            hdr = "Edit Chain Prediction" if g.s.mode == "edit" else "Last Chain"
            parts.append(f"<div style='font-weight:700;color:#f5bc47;'>{hdr}: {rep.chain}-chain · {rep.score:,} pts · {rep.garbage} garbage</div>")
            rows = []
            for lk in rep.links:
                grps = "+".join(str(sz) for _, sz in lk.groups)
                if lk.garbage_cleared:
                    grps += f"+{lk.garbage_cleared}g"
                rows.append(f"<tr><td>{lk.n}</td><td>{grps}</td><td>{lk.bonus}</td><td>{lk.score:,}</td><td>{lk.garbage}</td></tr>")
            parts.append(
                "<table width='100%' cellspacing='0' cellpadding='2' style='font-size:11.5px;margin-top:4px;'>"
                "<tr style='color:#5d6b82;text-align:left;'><th>#</th><th>Pop</th><th>Bonus</th><th>Pts</th><th>Gb</th></tr>"
                + "".join(rows) + "</table>"
            )
        c = self._shown_challenge()
        if c.id != "free":
            _, mod_label, key = puyo_modifier_scope(
                c, cols=g.cols, rows=g.vis, colors=g.s.colors, first3=g.s.first3,
                target_points=g.s.target_points, fever=g.s.fever, fall_interval=g.s.fall_interval,
                no_animations=g.s.no_animations,
            )
            bucket = self.store.get_bucket(key)
            parts.append("<hr/>")
            if bucket and bucket.entries:
                parts.append(_bucket_html(bucket))
            else:
                parts.append(f"<div style='color:#8fa0bc;font-size:12px;'>No high scores yet for: {mod_label}</div>")
        self.info_view.setHtml("".join(parts))


# ============================================================================= TETRIS LAB CANVAS & PAGE
class TetrisLabCanvas(LabCanvas):
    def __init__(self, page: "TetrisLabPage"):
        super().__init__(page, 460)
        self._geo = (0.0, 0.0, 20.0)
        self._painting = False
        self._erase_stroke = False

    def _cell_at(self, px: float, py: float):
        x0, y0, b = self._geo
        col = int((px - x0) // b)
        row = TVIS - 1 - int((py - y0) // b)
        if 0 <= col < TW and 0 <= row < TVIS + 2:
            return col, row
        return None

    def mousePressEvent(self, e):
        self.setFocus()
        g = self.page.game
        if g.s.mode == "edit" and not g.is_challenge and e.button() == Qt.LeftButton:
            pos = self._cell_at(e.position().x(), e.position().y())
            if pos is not None:
                self._painting = True
                col, row = pos
                self._erase_stroke = g.brush != 0 and int(g.edit_colors[col, row]) == g.brush
                g.edit_paint(col, row, 0 if self._erase_stroke else g.brush)
                self.update()

    def mouseMoveEvent(self, e):
        if self._painting:
            pos = self._cell_at(e.position().x(), e.position().y())
            if pos is not None:
                self.page.game.edit_paint(pos[0], pos[1], 0 if self._erase_stroke else self.page.game.brush)
                self.update()

    def mouseReleaseEvent(self, e):
        self._painting = False

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        bg = QRadialGradient(w * 0.5, h * 0.42, max(w, h) * 0.72)
        bg.setColorAt(0.0, QColor("#151c29"))
        bg.setColorAt(1.0, theme.BG)
        p.fillRect(self.rect(), bg)

        g = self.page.game
        pl = g.p
        x0, y0, b = tetris_lab_geo(w, h)
        self._geo = (x0, y0, b)

        fp = TFieldPainter(p, x0, y0, b)
        fp.background()
        r = fp.rect()

        # HOLD and NEXT, as on the VS page
        c = b / SCALE
        if g.s.hold:
            draw_tetris_hold(p, x0 - HOLD_LEFT * c, y0 - c, c, pl.hold_piece, pl.can_hold or pl.phase != PH_FALL)
        draw_tetris_next(p, x0 + TW * b + NEXT_RIGHT * c, y0 - c, c, pl.queue(g.s.next_count))

        # Incoming garbage gauge
        if pl.pending > 0:
            gh = min(TVIS, pl.pending) * b
            p.setPen(Qt.NoPen)
            p.setBrush(with_alpha(theme.BAD, 0.85))
            p.drawRoundedRect(QRectF(r.left() - 6, r.bottom() - gh, 4, gh), 2, 2)

        edit = g.s.mode == "edit" and not g.is_challenge
        if edit:
            fp.cells(g.edit_colors)
        else:
            # Opener Trainer target slots
            show_op = g.s.mode == "opener" and (g.s.opener_guided or g.opener.peek)
            if show_op and g.opener.plan is not None:
                for pt, cells in g.opener.plan.target_cells():
                    for cx, cy in cells:
                        fp.outline(cx, cy, pt + 1, alpha=0.55)
            # Settled blocks
            if pl.phase == PH_CLEAR and pl.clear_colors_before is not None:
                span = max(1, pl.phase_end - pl.phase_start)
                prog = min(1.0, max(0.0, (g.m.frame - pl.phase_start) / span))
                fp.cells(pl.clear_colors_before, flash_rows=set(pl.clear_rows), flash=prog)
            else:
                fp.cells(pl.colors)
            # Opener recommended next placement
            if show_op and pl.phase == PH_FALL:
                nxt = g.opener_next_cells()
                if nxt is not None:
                    cells, need_hold = nxt
                    for cx, cy, col in cells:
                        fp.outline(cx, cy, col, alpha=0.95, dashed=True, label="H" if need_hold else "★")
            # Bot hint
            hint = self.page.current_hint
            if hint is not None and g.s.mode != "opener" and not g.is_challenge and pl.phase == PH_FALL and pl.piece is not None:
                pt = (pl.hold_piece if pl.hold_piece >= 0 else g.m.piece(pl.piece_idx)) if hint.hold else pl.piece.type
                for k in range(4):
                    cx = hint.x + int(CELLS[pt, hint.rot, k, 0])
                    cy = hint.y + int(CELLS[pt, hint.rot, k, 1])
                    fp.outline(cx, cy, pt + 1, alpha=0.92, dashed=True, label="H" if hint.hold else None)
            # Active piece + ghost
            if pl.phase == PH_FALL and pl.piece is not None:
                pc = pl.piece
                if g.s.ghost:
                    gy = int(tc.drop_y(pl.board, pc.type, pc.rot, pc.x, pc.y))
                    if gy < pc.y:
                        for k in range(4):
                            fp.outline(pc.x + int(CELLS[pc.type, pc.rot, k, 0]), gy + int(CELLS[pc.type, pc.rot, k, 1]), pc.type + 1, alpha=0.42)
                for k in range(4):
                    fp.block(pc.x + int(CELLS[pc.type, pc.rot, k, 0]), pc.y + int(CELLS[pc.type, pc.rot, k, 1]), pc.type + 1)

        if g.popup is not None and g.m.frame - g.popup.get("frame", 0) < 70:
            p.setPen(theme.WARN)
            p.setFont(font(max(15, b * 0.9), True))
            from ..lab.tetris_lab import _clear_label
            p.drawText(r, Qt.AlignCenter, _clear_label(g.popup))

        if g.m.over:
            p.setBrush(with_alpha(QColor("#0a0e16"), 0.68))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(r, 7, 7)
            msg = "COMPLETE!" if (g.ch.active and g.ch.won) else (g.ch.reason.upper() if g.ch.active else "GAME OVER")
            p.setPen(theme.GOOD if (g.ch.active and g.ch.won) else theme.BAD)
            p.setFont(font(max(16, b * 0.95), True))
            p.drawText(r, Qt.AlignCenter, msg)
        cd = self.page.countdown_text()
        if cd is not None:
            draw_countdown(p, r, c, *cd)
        p.end()


class TetrisLabPage(LabPage):
    KEY_HELP = (("left", "move left"), ("right", "move right"), ("cw", "rotate right"), ("ccw", "rotate left"),
                ("down", "soft drop; paused: one row down"), ("hard", "hard drop"), ("hold", "hold"),
                ("pause", "live / paused"), ("undo", "undo"), ("redo", "redo"), ("edit", "board editor"),
                ("opener", "opening trainer"), ("new_game", "new game"),
                ("bot", "the AI plays this piece; opening trainer: the opener's next piece"),
                ("toggle_hints", "hint on / off"))

    def __init__(self, main_win, store: HighScoreStore):
        super().__init__(main_win, store, TetrisLabGame(TetrisLabSettings(), store))
        self._hint_style = ""

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(12)
        self.canvas = TetrisLabCanvas(self)
        root.addWidget(self.canvas, 3)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setMinimumWidth(340)
        scroll.setMaximumWidth(420)
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 6, 0)
        sl.setSpacing(10)

        # Mode & controls
        g_mode = Section("Tetris Lab Mode", self.keys_help(), "The keys of the lab")
        ml = QVBoxLayout(g_mode)
        r_m = QHBoxLayout()
        self.btn_modes: dict[str, QPushButton] = {}
        for mid, lab in (("live", "Live"), ("paused", "Paused"), ("edit", "Edit"), ("opener", "Opener")):
            b = QPushButton(lab)
            b.setCheckable(True)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, m=mid: self.set_mode(m))
            self.btn_modes[mid] = b
            r_m.addWidget(b)
        ml.addLayout(r_m)
        r_a = QHBoxLayout()
        self.b_new = QPushButton("New Game")
        self.b_undo = QPushButton("Undo")
        self.b_redo = QPushButton("Redo")
        self.b_bot = QPushButton("Bot Move")
        for b in (self.b_new, self.b_undo, self.b_redo, self.b_bot):
            b.setFocusPolicy(Qt.NoFocus)
            r_a.addWidget(b)
        self.b_new.clicked.connect(self.new_game)
        self.b_undo.clicked.connect(lambda: (self.game.undo(), self.refresh_all()))
        self.b_redo.clicked.connect(lambda: (self.game.redo(), self.refresh_all()))
        self.b_bot.clicked.connect(self.play_bot_move)
        ml.addLayout(r_a)
        rb = QHBoxLayout()
        self.chk_hints = QCheckBox("AI Hint")
        self.chk_hints.setFocusPolicy(Qt.NoFocus)
        self.chk_hints.toggled.connect(lambda _: self._compute_hint())
        self.cb_bot_style = QComboBox()
        self.cb_bot_style.setFocusPolicy(Qt.NoFocus)
        for k, lab in (("strong", "Strong"), ("tspin", "T-Spin"), ("tetris", "Tetris"), ("pc", "PC Hunter"), ("fourwide", "4-Wide"), ("openers", "Opener Master")):
            self.cb_bot_style.addItem(lab, k)
        self.cb_bot_style.currentIndexChanged.connect(lambda _: self._compute_hint())
        rb.addWidget(self.chk_hints)
        rb.addWidget(self.cb_bot_style)
        ml.addLayout(rb)
        sl.addWidget(g_mode)

        # Opening Trainer
        self.g_opener = Section("Opening Trainer")
        of = QVBoxLayout(self.g_opener)
        self.cb_opener = QComboBox()
        self.cb_opener.setFocusPolicy(Qt.NoFocus)
        self.cb_opener.addItem("Any Classic Opener (Random)", "any")
        for name in openbook.NAMES:
            self.cb_opener.addItem(name, name)
        self.cb_opener.setCurrentIndex(max(0, self.cb_opener.findData("TKI")))
        self.cb_opener.currentIndexChanged.connect(self._on_opener_changed)
        of.addWidget(self.cb_opener)
        or1 = QHBoxLayout()
        self.chk_guided = QCheckBox("Guided overlays")
        self.chk_guided.setChecked(True)
        self.chk_guided.setFocusPolicy(Qt.NoFocus)
        self.chk_guided.toggled.connect(self._on_guided_toggled)
        self.chk_smart_bag = QCheckBox("Smart bag")
        self.chk_smart_bag.setChecked(True)
        self.chk_smart_bag.setFocusPolicy(Qt.NoFocus)
        self.chk_smart_bag.toggled.connect(self._on_smart_bag_toggled)
        or1.addWidget(self.chk_guided)
        or1.addWidget(self.chk_smart_bag)
        of.addLayout(or1)
        self.lbl_opener = QLabel()
        self.lbl_opener.setWordWrap(True)
        self.lbl_opener.setStyleSheet("padding:6px;border-radius:6px;background:#221833;border:1px solid #593578;color:#ebd4ff;")
        of.addWidget(self.lbl_opener)
        or2 = QHBoxLayout()
        b_drill = QPushButton("Next Drill")
        b_peek = QPushButton("Peek Hint")
        b_step = QPushButton("Auto Step")
        for b in (b_drill, b_peek, b_step):
            b.setFocusPolicy(Qt.NoFocus)
            or2.addWidget(b)
        b_drill.clicked.connect(lambda: (self.set_mode("opener"), self.new_game()))
        b_peek.clicked.connect(self._toggle_peek)
        b_step.clicked.connect(self.play_bot_move)
        of.addLayout(or2)
        sl.addWidget(self.g_opener)

        # Edit tools
        self.g_edit = Section("Board Editor")
        el = QVBoxLayout(self.g_edit)
        self.palette_row = QHBoxLayout()
        el.addLayout(self.palette_row)
        er = QHBoxLayout()
        b_garb = QPushButton("+Garbage")
        b_full = QPushButton("Clear Full")
        b_clr = QPushButton("Clear All")
        b_play = QPushButton("Play")
        for b in (b_garb, b_full, b_clr, b_play):
            b.setFocusPolicy(Qt.NoFocus)
            er.addWidget(b)
        b_garb.clicked.connect(lambda: (self.game.edit_add_garbage_row(), self.refresh_all()))
        b_full.clicked.connect(lambda: (self.game.edit_clear_full_rows(), self.refresh_all()))
        b_clr.clicked.connect(lambda: (self.game.edit_clear_all(), self.refresh_all()))
        b_play.clicked.connect(lambda: self.set_mode("paused"))
        el.addLayout(er)
        sl.addWidget(self.g_edit)

        # Challenges & High Scores
        g_ch = Section("Challenge Modes")
        cf = QVBoxLayout(g_ch)
        self.cb_ch = QComboBox()
        self.cb_ch.setFocusPolicy(Qt.NoFocus)
        for ch in TETRIS_CHALLENGES:
            self.cb_ch.addItem(f"{ch.name} — {ch.tagline}", ch.id)
        self.cb_ch.currentIndexChanged.connect(self._on_ch_selected)
        cf.addWidget(self.cb_ch)
        self.lbl_ch_desc = QLabel()
        self.lbl_ch_desc.setWordWrap(True)
        self.lbl_ch_desc.setStyleSheet("color:#8fa0bc;font-size:12px;")
        cf.addWidget(self.lbl_ch_desc)
        self.ch_form = QFormLayout()
        self.sp_ch_time = QSpinBox()
        self.sp_ch_time.setRange(15, 3600)
        self.sp_ch_time.setSingleStep(15)
        self.sp_ch_time.setValue(120)
        self.sp_ch_time.setSuffix(" s")
        self.sp_ch_time.valueChanged.connect(self._sync_ch_params)
        self.sp_ch_lines = QSpinBox()
        self.sp_ch_lines.setRange(0, 2000)
        self.sp_ch_lines.setSingleStep(5)
        self.sp_ch_lines.setValue(40)
        self.sp_ch_lines.setSpecialValueText("Endless")
        self.sp_ch_lines.valueChanged.connect(self._sync_ch_params)
        self.sp_ch_cheese = QSpinBox()
        self.sp_ch_cheese.setRange(3, 12)
        self.sp_ch_cheese.setValue(6)
        self.sp_ch_cheese.valueChanged.connect(self._sync_ch_params)
        self.ch_form.addRow("Time limit", self.sp_ch_time)
        self.ch_form.addRow("Target lines", self.sp_ch_lines)
        self.ch_form.addRow("Cheese height", self.sp_ch_cheese)
        cf.addLayout(self.ch_form)
        ch_btns = QHBoxLayout()
        self.b_start_ch = QPushButton("Start Challenge")
        self.b_free_ch = QPushButton("Free Play")
        self.b_all_hs = QPushButton("All High Scores")
        for b in (self.b_start_ch, self.b_free_ch, self.b_all_hs):
            b.setFocusPolicy(Qt.NoFocus)
            ch_btns.addWidget(b)
        self.b_start_ch.clicked.connect(self._start_challenge)
        self.b_free_ch.clicked.connect(self._exit_challenge)
        self.b_all_hs.clicked.connect(lambda: _show_all_highscores_dialog(self, self.store, "tetris", "Tetris Lab High Scores"))
        cf.addLayout(ch_btns)
        self.lbl_ch_hud = QLabel()
        self.lbl_ch_hud.setWordWrap(True)
        self.lbl_ch_hud.setStyleSheet("padding:6px;border-radius:6px;background:#1a2438;border:1px solid #354c73;color:#ecf0f7;")
        cf.addWidget(self.lbl_ch_hud)
        sl.addWidget(g_ch)

        # Rules & Garbage Practice
        self.g_rules = g_rules = Section("Rules & Practice")
        rf = QFormLayout(g_rules)
        self.cb_rand = QComboBox()
        self.cb_rand.addItem("7-bag", "bag")
        self.cb_rand.addItem("Random", "random")
        self.cb_rand.currentIndexChanged.connect(lambda _: self._change_rule("randomizer", self.cb_rand.currentData(), True))
        self.chk_hold = QCheckBox("Allow Hold")
        self.chk_hold.setChecked(True)
        self.chk_hold.toggled.connect(lambda v: self._change_rule("hold", v, False))
        self.sp_next = QSpinBox()
        self.sp_next.setRange(1, 6)
        self.sp_next.setValue(5)
        self.sp_next.valueChanged.connect(lambda v: self._change_rule("next_count", v, False))
        self.sp_grav = QSpinBox()
        self.sp_grav.setRange(1, 120)
        self.sp_grav.setValue(36)
        self.sp_grav.setSuffix(" f/row")
        self.sp_grav.valueChanged.connect(lambda v: self._change_rule("gravity", float(v), False))
        rf.addRow("Randomizer", self.cb_rand)
        rf.addRow(self.chk_hold)
        rf.addRow("Next shown", self.sp_next)
        rf.addRow("Fall speed", self.sp_grav)
        gr = QHBoxLayout()
        for n, lab in ((1, "+1L"), (2, "+2L"), (4, "+4L"), (7, "+7L"), (0, "Clear")):
            b = QPushButton(lab)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, amt=n: (self.game.add_garbage(amt), self.canvas.update()))
            gr.addWidget(b)
        rf.addRow("Garbage", gr)
        sl.addWidget(g_rules)

        # Info & High Scores
        g_info = Section("Stats, Clears & High Scores")
        il = QVBoxLayout(g_info)
        self.info_view = QTextBrowser()
        self.info_view.setMinimumHeight(210)
        il.addWidget(self.info_view)
        sl.addWidget(g_info)

        sl.addStretch(1)
        scroll.setWidget(side)
        root.addWidget(scroll, 2)

        self._rebuild_palette()
        self._on_ch_selected()
        self.refresh_all()

        self._start_clock()

    def _rebuild_palette(self):
        while self.palette_row.count():
            it = self.palette_row.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        items = [1, 2, 3, 4, 5, 6, 7, 8, 0]
        labels = {1: "I", 2: "O", 3: "T", 4: "S", 5: "Z", 6: "J", 7: "L", 8: "G", 0: "×"}
        for c in items:
            b = QPushButton(labels[c])
            b.setFocusPolicy(Qt.NoFocus)
            b.setCheckable(True)
            b.setChecked(self.game.brush == c)
            b.setMaximumWidth(34)
            if c in theme.TETRO:
                col = theme.TETRO[c].name()
                b.setStyleSheet(f"QPushButton{{background:{col};color:#08101c;font-weight:700;}} QPushButton:checked{{border:2px solid #fff;}}")
            b.clicked.connect(lambda _=False, v=c: self._pick_brush(v))
            self.palette_row.addWidget(b)

    def _pick_brush(self, v: int):
        self.game.brush = v
        self._rebuild_palette()

    def _on_opener_changed(self):
        self.game.s.opener_target = self.cb_opener.currentData()
        if self.game.s.mode == "opener":
            self.new_game()
        else:
            self.refresh_all()

    def _on_guided_toggled(self, v: bool):
        self.game.s.opener_guided = v
        self.game.opener.peek = False
        self.refresh_all()

    def _on_smart_bag_toggled(self, v: bool):
        self.game.s.opener_smart_bag = v
        if self.game.s.mode == "opener":
            self.new_game()

    def _toggle_peek(self):
        self.game.opener.peek = not self.game.opener.peek
        self.canvas.update()

    def _change_rule(self, attr: str, val, restart: bool):
        setattr(self.game.s, attr, val)
        if restart:
            self.new_game()
        else:
            self.game.p.rules.hold = self.game.s.hold
            self.game.p.rules.next_count = self.game.s.next_count
            if self.game.s.challenge.id != "marathon_ascent":
                self.game.m.ttiming.gravity = self.game.s.gravity
            self.refresh_all()

    def _on_ch_selected(self):
        cid = self.cb_ch.currentData()
        self.ch_setup.id = cid
        if cid == "flash_sprint" and self.sp_ch_lines.value() == 0:
            self.sp_ch_lines.setValue(40)
        elif cid == "cheese_carver" and (self.sp_ch_lines.value() == 0 or self.sp_ch_lines.value() > 200):
            self.sp_ch_lines.setValue(20)
        elif cid == "marathon_ascent" and 0 < self.sp_ch_lines.value() < 100:
            self.sp_ch_lines.setValue(150)
        meta = tetris_challenge_meta(self.ch_setup)
        self.lbl_ch_desc.setText(meta.description)
        self._set_form_row_visible(self.ch_form, self.sp_ch_time, cid in ("ultra_surge", "line_harvest", "spin_doctor", "combo_tower"))
        self._set_form_row_visible(self.ch_form, self.sp_ch_lines, cid in ("flash_sprint", "cheese_carver", "marathon_ascent"))
        self._set_form_row_visible(self.ch_form, self.sp_ch_cheese, cid == "cheese_carver")
        self.b_start_ch.setEnabled(cid != "free")
        self.refresh_info()

    def _sync_ch_params(self):
        c = self.ch_setup
        c.time_limit = self.sp_ch_time.value()
        c.target_lines = self.sp_ch_lines.value()
        c.cheese_height = self.sp_ch_cheese.value()
        self.refresh_info()

    def _piece_in_play(self):
        """Changes with every new piece, also after a hold or an undo; None between two pieces."""
        p = self.game.p
        return None if p.piece is None else (p.moves, p.turn_id, int(p.piece.type))

    def _hint_task(self):
        """A function that works out the hint for the piece in play, or None where there are no hints."""
        g = self.game
        if g.is_challenge or g.s.mode in ("edit", "opener") or g.m.over or g.p.piece is None:
            return None
        st = self.cb_bot_style.currentData() or "strong"
        if self._hint_ai is None or self._hint_style != st:
            self._hint_ai = TetrisSearchAI(TPRESETS[st])
            self._hint_style = st
        ai, obs = self._hint_ai, g.p.observe()
        return lambda: ai.decide(obs).move

    def _play_hint(self, mv):
        self.game.play_move(mv)

    def play_bot_move(self):
        g = self.game
        if g.s.mode == "opener" and not g.is_challenge:
            if g.opener.plan is not None and g.opener.plan.moves:
                g.play_move(g.opener.plan.moves[0])
                self.refresh_all()
        else:
            super().play_bot_move()

    def _key_repeat(self, settings) -> tuple:
        t = settings.ttiming() if self.main_win is not None else TetrisTiming()
        return t.das, t.arr

    def _key_actions(self) -> dict:
        return {**super()._key_actions(), "opener": lambda: self.set_mode("opener")}

    def _inputs(self):
        return self.game.p.inp, True

    def _moves(self) -> int:
        return self.game.p.moves

    def _refresh_after_move(self):
        self.refresh_all()

    def _on_challenge_end(self, st):
        c = self.game.s.challenge
        meta = tetris_challenge_meta(c)
        _, mod_label, _ = tetris_modifier_scope(
            c, randomizer=self.game.s.randomizer, hold=self.game.s.hold, next_count=self.game.s.next_count,
            gravity=self.game.s.gravity, tspin_minis=self.game.s.tspin_minis, b2b_bonus=self.game.s.b2b_bonus,
            combo_table=self.game.s.combo_table, no_animations=self.game.s.no_animations,
        )
        p = self.game.p
        val = float(p.score)
        if c.id in ("flash_sprint", "cheese_carver"):
            val = st.elapsed_ms
        elif c.id == "line_harvest":
            val = float(p.lines)
        elif c.id == "spin_doctor":
            val = float(st.total_attack)
        elif c.id == "combo_tower":
            val = float(st.max_combo)
        pps = p.moves / (st.elapsed_ms / 1000.0) if st.elapsed_ms > 500 else 0.0
        stats = f"<b>Score:</b> {p.score:,} &nbsp; <b>Lines:</b> {p.lines} &nbsp; <b>Pieces:</b> {p.moves} ({pps:.2f} PPS) &nbsp; <b>Attack:</b> {st.total_attack}"
        _show_summary_dialog(
            self, title=tetris_challenge_name(c), won=st.won, reason=st.reason, metric=meta.metric,
            value=val, elapsed_ms=st.elapsed_ms, mod_label=mod_label, stats_html=stats,
            record=st.record, on_retry=self.new_game, on_free=self._exit_challenge, retry_keys=self._new_game_keys(),
        )
        self.refresh_all()

    def _update_ch_hud(self):
        g = self.game
        if not g.ch.active:
            self.lbl_ch_hud.setVisible(False)
            return
        self.lbl_ch_hud.setVisible(True)
        c = g.s.challenge
        meta = tetris_challenge_meta(c)
        _, _, key = tetris_modifier_scope(
            c, randomizer=g.s.randomizer, hold=g.s.hold, next_count=g.s.next_count,
            gravity=g.s.gravity, tspin_minis=g.s.tspin_minis, b2b_bonus=g.s.b2b_bonus, combo_table=g.s.combo_table,
            no_animations=g.s.no_animations,
        )
        best = self.store.get_best(key)
        clk = format_time_ms(g.ch.remaining_ms) if meta.timed else format_time_ms(g.ch.elapsed_ms)
        best_s = f"Best: {format_metric(best.value, meta.metric)}" if best else "No record yet for these exact settings"
        self.lbl_ch_hud.setText(f"{tetris_challenge_name(c)}  |  {clk}\n{g.challenge_goal_text()}\n{best_s}")

    def refresh_all(self):
        g = self.game
        for mid, b in self.btn_modes.items():
            b.setChecked(g.s.mode == mid)
            b.setEnabled(not (g.is_challenge and mid != "live"))
        self.g_edit.setVisible(g.s.mode == "edit" and not g.is_challenge)
        self.g_opener.setVisible(not g.is_challenge)
        self.b_undo.setEnabled(g.can_undo())
        self.b_redo.setEnabled(g.can_redo())
        self.b_bot.setEnabled(not g.is_challenge and g.s.mode != "edit" and not g.m.over)
        op = g.opener
        prog = f" ({op.placed}/{op.total})" if op.total > 0 else ""
        m = g.mastery.data.get(op.target)
        mast = f"\nMastery: {m['clean']}/{m['drills']} clean · streak {m['streak']}" if m else ""
        self.lbl_opener.setText(f"{op.stage_title}{prog}\n{op.message or 'Select Opener mode to begin.'}{mast}")
        self.g_rules.setEnabled(not self._challenge_running())     # a record counts for the rules it was made with
        self._update_ch_hud()
        self.refresh_info()
        self.canvas.update()

    def refresh_info(self):
        g = self.game
        p = g.p
        secs = max(0.001, g.play_ms / 1000.0)
        pps = f"{p.moves / secs:.2f}" if g.play_ms >= 400 else "0.00"
        apm = f"{(g.total_attack / secs) * 60.0:.1f}" if g.play_ms >= 1000 else "0.0"
        app = f"{g.total_attack / p.moves:.2f}" if p.moves > 0 else "0.00"
        parts = [
            f"<div style='font-size:15px;font-weight:700;'>Score: {p.score:,}</div>",
            f"<div style='color:#8fa0bc;font-size:12px;margin-bottom:6px;'>"
            f"Lines: <b>{p.lines}</b> · Pieces: <b>{p.moves}</b> · PPS: <b>{pps}</b> · Time: <b>{format_time_ms(g.play_ms)}</b><br/>"
            f"Attack: <b>{g.total_attack}L</b> · APM: <b>{apm}</b> · APP: <b>{app}</b> · Max Combo: <b>{g.best_combo}</b><br/>"
            f"T-Spins: <b>{p.tspins}</b> · Tetrises: <b>{p.tetrises}</b> · B2B: <b>{p.b2b}</b> · PC: <b>{p.pcs}</b></div>",
        ]
        if g.history:
            rows = []
            for it in g.history[:10]:
                atk = f"{it['attack']}L / {it['gauge_nuisance']}N" if it["attack"] > 0 else "0"
                rows.append(f"<tr><td><b>{it['label']}</b></td><td style='text-align:right;color:#8fa0bc;'>{atk}</td></tr>")
            parts.append(
                "<div style='font-weight:700;color:#8fa0bc;font-size:11px;text-transform:uppercase;'>Recent Clears</div>"
                "<table width='100%' cellspacing='0' cellpadding='2' style='font-size:12px;'>" + "".join(rows) + "</table>"
            )
        c = self._shown_challenge()
        if c.id != "free":
            _, mod_label, key = tetris_modifier_scope(
                c, randomizer=g.s.randomizer, hold=g.s.hold, next_count=g.s.next_count,
                gravity=g.s.gravity, tspin_minis=g.s.tspin_minis, b2b_bonus=g.s.b2b_bonus, combo_table=g.s.combo_table,
                no_animations=g.s.no_animations,
            )
            bucket = self.store.get_bucket(key)
            parts.append("<hr/>")
            if bucket and bucket.entries:
                parts.append(_bucket_html(bucket))
            else:
                parts.append(f"<div style='color:#8fa0bc;font-size:12px;'>No high scores yet for: {mod_label}</div>")
        self.info_view.setHtml("".join(parts))
