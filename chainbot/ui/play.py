"""The play screen: the boards, game controls, training aids, analysis and the decision log."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, QElapsedTimer, QRectF
from PySide6.QtGui import QPainter, QColor
from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QComboBox, QPushButton, QCheckBox,
                               QLabel, QPlainTextEdit, QGridLayout, QSizePolicy, QTextEdit, QFrame, QScrollArea)

from ..ai.search import PRESETS, PRESET_ORDER
from ..ai import personality
from ..engine import PH_FALL
from ..rules import H, VIS
from ..session import GameSession
from ..settings import (SPEEDS, PLAY_ACTIONS, DEFAULTS, HUMAN, NOBODY, GAMES, GAME_LABELS, seats, fix_seats,
                        spec_game, fallback_ai)
from ..tetris.search import PRESETS as TPRESETS, PRESET_ORDER as TPRESET_ORDER, move_label
from ..tetris import tpersonality
from ..tetris import openbook
from .tboard import draw_tetris_player, draw_tetris_side, draw_gauge, tplan_cells, tetris_stats_line
from . import theme
from .board import draw_player, draw_next_queue, draw_garbage_indicator, draw_header, plan_cells, font
from .controls import build_keymap, normalize, display_name
from .insight import BotInsight
from .stats import stats_html
from .widgets import Section

GAME_HELP = """
<p><b>Player 1 / Player 2.</b> First choose what the seat plays, <b>Puyo</b> (the chain puzzle) or <b>Tetris</b>
(falling blocks), then who plays it: you, any AI or neural bot of that game, or None for a solo game. Puyo and
Tetris players can play each other: Tetris attacks reach a Puyo field as nuisance and Puyo attacks reach a Tetris
field as garbage lines, converted as in Puyo Puyo Tetris 2. Only one seat can be human (there is one keyboard);
if you pick a combination that cannot be played, the other seat changes and says so.</p>
<p>Falling blocks: hold with C or Shift, hard drop with Space, rotate with Up/X and Z.</p>
<p><b>Speed</b> scales the whole game. <b>Untimed</b> stops your pieces from falling on their own, so the game
waits for you (it starts a new game).</p>
<p><b>Pause</b>, then <b>Step</b> to advance one move at a time. <b>Undo</b> takes back your last placement
(games with a human only). Every key can be changed in Controls.</p>
"""

AIDS_HELP = """
<p><b>Hints</b> show where the chosen AI would place your current pair, as a dashed outline. The suggestion keeps
improving for a few seconds (Settings: "Hints keep improving for").</p>
<p><b>Plan preview</b> also shows the AI's planned follow-up placements, numbered in order.</p>
<p><b>Chain trigger view</b> outlines the chain that is ready in your field and the blobs it still needs (marked
+). The line under the field gives the chain length, its score, the blobs it needs and how many of the equally
likely next pairs would fire it.</p>
<p><b>Play suggestion</b> places your pair where the hint shows.</p>
<p><b>Playing Tetris:</b> hints come from a Tetris AI (Hints from); the dashed outline shows where it would put
the piece (holding first if the plan says so), numbered through the queue with plan preview on. The faint outline
under your piece is where it would land. The chain trigger view is for Puyo only.</p>
"""

ANALYSIS_HELP = """
<p>What each AI player is doing right now, and the suggestion for you when hints are on.</p>
<p>The coloured first line is its intent: <b style='color:#5b9df5'>build</b> (grow a chain),
<b style='color:#f0b74a'>fire</b> or <b style='color:#f0b74a'>harass</b> (send garbage),
<b style='color:#4fc48a'>counter</b> (answer incoming garbage) and <b style='color:#ef6464'>kill</b> or
<b style='color:#ef6464'>survive</b>. Then the placement (column and rotation), the neural bot's instinct for that
move, and the AI's own note on why.</p>
<p>The decision log below keeps a history; its detail level is set in the box above it.</p>
"""


SHORT_KEYS = {"Backspace": "Bksp", "Return": "Enter", "Escape": "Esc", "Delete": "Del", "Insert": "Ins",
              "PgUp": "PgUp", "Space": "Space"}

STATS_HELP = """
<p>Live statistics of the game, one column per player.</p>
<p><b>Tetris:</b> pieces placed and pieces per second; lines cleared; attack (lines sent against Tetris before
offsetting, per minute and per piece); T-spins (and triples among them); Tetrises; back-to-back clears (Tetrises and
T-spins right after another); the best combo; perfect clears; garbage sent (lines against Tetris, nuisance against
Puyo) and received.</p>
<p><b>Puyo:</b> pairs placed and pairs per second; chains of two or more; the best and the average chain; all clears;
nuisance sent and received; score.</p>
<p>For comparison, the top player measured on the Puyo Puyo Tetris 2 replay placed 1.48 pieces per second (2.07 in
their fastest round) and sent about 0.2-0.35 lines per piece.</p>
"""


def player_choices(store, game="puyo"):
    """[(spec, label)] for every AI of a game that can be chosen as a player or hint source."""
    if game == "tetris":
        out = [(f"tsearch:{k}", f"Tetris AI - {TPRESETS[k].label}") for k in TPRESET_ORDER]
        out += [(f"tcustom:{p.id}", f"Custom Tetris AI - {p.name}") for p in tpersonality.load_all()]
    else:
        out = [(f"search:{k}", f"Search AI - {PRESETS[k].label}") for k in PRESET_ORDER]
        out += [(f"custom:{p.id}", f"Custom AI - {p.name}") for p in personality.load_all()]
    if store is not None:
        for meta in store.list():
            if meta.get("game", "puyo") == game:
                out.append((f"bot:{meta['id']}", f"Bot - {meta['name']} (v{meta['best']})"))
    return out


def seat_choices(store, game="puyo"):
    """Choices for a player seat: you, any AI of the seat's game, or nobody (a solo game)."""
    return [(HUMAN, "Human (you)")] + player_choices(store, game) + [(NOBODY, "None (solo game)")]


class GameView(QWidget):
    def __init__(self, page):
        super().__init__()
        self.page = page
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(560, 480)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def keyPressEvent(self, e):
        if not e.isAutoRepeat() and self.page.on_key(e.key(), True):
            return
        if e.key() in (Qt.Key_Tab,):
            return
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if not e.isAutoRepeat():
            self.page.on_key(e.key(), False)

    def focusNextPrevChild(self, nxt):
        return False            # keep Tab for "play hint"

    def focusOutEvent(self, e):
        s = self.page.session
        if s is not None:
            s.keys.reset()
        super().focusOutEvent(e)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), theme.BG)
        s = self.page.session
        if s is None:
            return
        m = s.match
        n = len(m.players)
        w, h = self.width(), self.height()
        units_w = 23.0 if n == 2 else 14.0
        # vertical budget in cells: 2.6 header, 13 field (hidden row + 12), 0.7 trigger line, 1.0 result
        cell = max(12.0, min(w / units_w, h / 17.7))
        top = (h - 17.3 * cell) / 2 + 2.6 * cell          # y of the hidden-row strip
        field_w = 6 * cell
        # every field has HOLD to its upper left and NEXT to its upper right, whichever side it is on
        has_t = any(pl.kind == "tetris" for pl in m.players)
        lead = 2.4 * cell if has_t else 0.3 * cell
        trail = 2.8 * cell
        span = lead + field_w + trail
        if n == 2:
            total = 2 * span + 0.4 * cell
            left = (w - total) / 2
            xs = [left + lead, left + span + 0.4 * cell + lead]
            next_x = [x + field_w + 0.9 * cell for x in xs]
            # the clock and rule lines sit centred between the two NEXT columns, below them
            info = QRectF(w / 2 - 2.2 * cell, 0, 4.4 * cell, 0)
            info_align = Qt.AlignHCenter
        else:
            total = span + 2.0 * cell                         # HOLD column, field, NEXT column and a side column
            left = (w - total) / 2
            xs = [left + lead]
            next_x = [xs[0] + field_w + 0.9 * cell]
            info = QRectF(next_x[0] - 0.2 * cell, 0, left + total - (next_x[0] - 0.2 * cell), 0)
            info_align = Qt.AlignLeft
        st = self.page.settings
        for i, pl in enumerate(m.players):
            x0 = xs[i]
            if pl.kind == "tetris":
                self._paint_tetris(p, s, m, i, pl, x0, top, cell, field_w, next_x[i], n)
                continue
            ghost = None
            trig = s.trigger[i] if st["trigger_view"] and pl.phase == PH_FALL else None
            if i == s.human and st["hints"] and pl.phase == PH_FALL and pl.piece is not None:
                d = s.hint_decision()
                if d is not None:
                    moves = d.plan if st["hint_plan"] and d.plan else [d.move]
                    if not moves or moves[0] != d.move:
                        moves = [d.move]
                    pairs = [m.pair(pl.pair_idx + k) for k in range(len(moves))]
                    ghost = plan_cells(pl.board, pairs, moves)
            result = None
            if m.over:
                if n == 1:
                    result = ("GAME OVER", theme.INK)
                elif m.winner == -1:
                    result = ("DRAW", theme.INK)
                else:
                    result = ("WIN", theme.GOOD) if m.winner == i else ("LOSE", theme.BAD)
            fp = draw_player(p, x0, top, cell, pl, m.frame, ghost=ghost, trigger=trig, popup=s.popups[i],
                             result=result)
            # header: name and score, then the AI's intent (left) and the all-clear flag (right)
            draw_header(p, x0, top - 2.45 * cell, field_w, cell, s.names[i], pl.score)
            d = s.analysis[i] if i != s.human else None
            p.setFont(font(cell * 0.34, True))
            line = QRectF(x0, top - 1.7 * cell, field_w, cell * 0.5)
            room = field_w
            if pl.all_clear:
                ac = "ALL CLEAR" if d is not None else "ALL CLEAR BONUS"
                p.setPen(theme.WARN)
                p.drawText(line, Qt.AlignRight | Qt.AlignVCenter, ac)
                room -= p.fontMetrics().horizontalAdvance(ac) + cell * 0.3
            if d is not None and room > cell:
                p.setPen(theme.INTENT_COLOR.get(d.intent, theme.INK2))
                p.drawText(QRectF(x0, line.top(), room, line.height()), Qt.AlignLeft | Qt.AlignVCenter,
                           p.fontMetrics().elidedText(d.summary(), Qt.ElideRight, int(room)))
            draw_garbage_indicator(p, QRectF(x0, top - 1.1 * cell, field_w, cell * 0.85), pl.pending, pl.incoming, cell)
            if trig:
                p.setPen(theme.INK2)
                p.setFont(font(cell * 0.3))
                need = trig["need"]
                text = f"{trig['chain']}-chain {trig['score']:,} pts - needs {need}"
                if trig.get("pair_types"):
                    text += f" - {trig['outs']}/{trig['pair_types']} pairs"
                p.drawText(QRectF(x0, top + (H + 0.15) * cell, field_w, cell * 0.6), Qt.AlignLeft | Qt.AlignVCenter,
                           p.fontMetrics().elidedText(text, Qt.ElideRight, int(field_w)))
            # next pairs. pair_idx moves on as soon as a piece locks, but the queue only advances
            # once the following piece is actually in play (being steered in the field).
            k0 = pl.pair_idx + (1 if pl.phase == PH_FALL and pl.piece is not None else 0)
            draw_next_queue(p, next_x[i], top, cell, m.pair(k0), m.pair(k0 + 1), toward=1)
            del fp
        cd = s.countdown_text()
        if cd is not None:
            text, prog = cd
            go = text == "GO!"
            scale = 1.35 - 0.35 * min(1.0, prog * 4)          # each number lands big, then settles
            alpha = 1.0 if prog < 0.7 else max(0.0, 1.0 - (prog - 0.7) / 0.3)
            for x0 in xs:
                r = QRectF(x0, top + cell, field_w, VIS * cell)
                if not go:
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(0, 0, 0, 110))
                    p.drawRoundedRect(r.adjusted(-4, -4, 4, 4), 8, 8)
                p.setFont(font(cell * (1.8 if go else 3.2) * scale, True))
                p.setPen(QColor(0, 0, 0, int(150 * alpha)))
                p.drawText(r.translated(3, 3), Qt.AlignCenter, text)
                c = QColor(theme.GOOD if go else theme.WARN)
                c.setAlphaF(alpha)
                p.setPen(c)
                p.drawText(r, Qt.AlignCenter, text)
        # centre / side info
        secs = m.frame // 60
        lines = [f"{secs // 60}:{secs % 60:02d}"]
        kinds = {pl.kind for pl in m.players}
        if not m.rules.score_battle:
            if "puyo" in kinds:
                lines.append(f"{m.target_points()} pts / garbage")
                if m.rules.fever_garbage:
                    lines.append("fever garbage")
            if kinds == {"puyo", "tetris"}:
                lines.append(f"{m.trules.nuisance_per_line} nuisance = 1 line")
        else:
            lines.append(f"score battle +{m.rules.score_battle_margin:,}")
        if s.untimed:
            lines.append("untimed")
        if s.paused:
            lines.append("PAUSED")
        # below the NEXT columns; a falling-block player's HOLD box sits where Puyo's column ends
        y = top + (8.8 if "tetris" in kinds else 7.2) * cell
        for k, text in enumerate(lines):
            p.setPen(theme.INK if k == 0 else (theme.WARN if text in ("PAUSED",) else theme.INK2))
            p.setFont(font(cell * (0.6 if k == 0 else 0.32), k == 0 or text == "PAUSED"))
            p.drawText(QRectF(info.left(), y, info.width(), cell * 0.8), info_align | Qt.AlignVCenter,
                       p.fontMetrics().elidedText(text, Qt.ElideRight, int(info.width())))
            y += cell * (0.9 if k == 0 else 0.5)
        if m.over:
            key = self.page.first_key("new_game")
            text = s.result + (f"   ·   {key} for a new game" if key else "")
            p.setPen(theme.INK)
            p.setFont(font(cell * 0.5, True))
            p.drawText(QRectF(0, top + (H + 0.8) * cell, w, cell * 0.8), Qt.AlignCenter,
                       p.fontMetrics().elidedText(text, Qt.ElideRight, int(w - 16)))
        p.end()


def _result_for(m, i, n):
    if not m.over:
        return None
    if n == 1:
        return ("GAME OVER", theme.INK)
    if m.winner == -1:
        return ("DRAW", theme.INK)
    return ("WIN", theme.GOOD) if m.winner == i else ("LOSE", theme.BAD)


def _paint_tetris(self, p, s, m, i, pl, x0, top, cell, field_w, nx, n):
    """One falling-block player: field, header, garbage tray, queue/hold and the attack gauge."""
    st = self.page.settings
    ghost = None
    target = None
    d = s.hint_decision() if i == s.human else (s.ctrl[i].decision if s.ctrl[i] is not None else None)
    ex = (getattr(d, "extra", None) or {}) if d is not None else {}
    if i == s.human and st["hints"] and pl.phase == PH_FALL and pl.piece is not None:
        if d is not None and hasattr(d, "move") and hasattr(d.move, "hold"):
            plan = d.plan if st["hint_plan"] and d.plan else [d.move]
            if not plan or plan[0] != d.move:
                plan = [d.move]
            ghost = tplan_cells(pl, plan)
            if st["hint_plan"]:
                target = ex.get("target")          # the rest of the opener's shape, faintly
    # the pattern being built: an AI's own, or (with hints on) the one the hints follow for the human
    chip = None
    if (i != s.human or st["hints"]) and not m.over:
        # an AI's decision is cleared while it decides the next piece: keep showing its last one meanwhile
        last = d if (d is not None or i == s.human) else s.analysis[i]
        chip = pattern_text((getattr(last, "extra", None) or {}) if last is not None else {})
    draw_tetris_player(p, x0, top, cell, pl, m.frame, ghost=ghost, popup=s.popups[i], result=_result_for(m, i, n),
                       target=target, chip=chip)
    draw_header(p, x0, top - 2.45 * cell, field_w, cell, s.names[i], pl.score)
    d = s.analysis[i] if i != s.human else None
    p.setFont(font(cell * 0.34, True))
    line = QRectF(x0, top - 1.7 * cell, field_w, cell * 0.5)
    room = field_w
    if pl.b2b:
        p.setPen(theme.WARN)
        p.drawText(line, Qt.AlignRight | Qt.AlignVCenter, "B2B")
        room -= p.fontMetrics().horizontalAdvance("B2B") + cell * 0.3
    if d is not None and room > cell:
        p.setPen(theme.INTENT_COLOR.get(d.intent, theme.INK2))
        p.drawText(QRectF(x0, line.top(), room, line.height()), Qt.AlignLeft | Qt.AlignVCenter,
                   p.fontMetrics().elidedText(d.summary(), Qt.ElideRight, int(room)))
    draw_garbage_indicator(p, QRectF(x0, top - 1.1 * cell, field_w, cell * 0.85), pl.pending, pl.incoming, cell)
    p.setPen(theme.INK2)
    p.setFont(font(cell * 0.3))
    p.drawText(QRectF(x0, top + (H + 0.15) * cell, field_w, cell * 0.6), Qt.AlignLeft | Qt.AlignVCenter,
               p.fontMetrics().elidedText(tetris_stats_line(pl), Qt.ElideRight, int(field_w)))
    draw_tetris_side(p, nx, x0 - 2.35 * cell, top, cell, pl)
    opp = m.opponent(pl)
    if opp is not None and opp.kind == "puyo" and pl.gauge > 0:
        gx = x0 + field_w + 0.1 * cell if i == 0 else x0 - 0.26 * cell
        draw_gauge(p, gx, top, cell, int(pl.gauge))


GameView._paint_tetris = _paint_tetris


def pattern_text(extra) -> str | None:
    """'TKI 3, Fonzie 4/7' while an opener is being followed, '4-wide build' while the towers go up."""
    if extra.get("opener"):
        name = str(extra["opener"]).replace(" (mirrored)", "")
        done, total = extra.get("progress", (0, 0))
        return f"{name}  {done}/{total}" if total else name
    return extra.get("pattern") or None


class PlayPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.settings = win.settings
        self.store = win.store
        self.session = None
        self.acc = 0.0
        self.clock = QElapsedTimer()
        self.view = GameView(self)
        self._log_len = -1
        self._log_frame = None
        self.keymap = build_keymap(self.settings.d.get("controls"))

        # the side panel scrolls when the window is short, so its controls never overlap
        side = QWidget()
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 8, 8)
        side_scroll = QScrollArea()
        side_scroll.setWidget(side)
        side_scroll.setWidgetResizable(True)
        side_scroll.setFrameShape(QFrame.NoFrame)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side_scroll.setFixedWidth(theme.SIDE_WIDTH)
        side_scroll.setFocusPolicy(Qt.NoFocus)
        side.setFixedWidth(theme.SIDE_WIDTH - 12)   # leave room for the vertical scroll bar; nothing scrolls sideways

        g = Section("Game", help_html=GAME_HELP, help_tip="Seats, speed and the game buttons")
        gl = QGridLayout(g)
        self.p1 = QComboBox()
        self.p2 = QComboBox()
        for c in (self.p1, self.p2):
            c.setToolTip("Human (you), any AI or neural bot of the seat's game, or None for a solo game.\n"
                         "Only one seat can be human (one keyboard).")
        self.g1 = QComboBox()
        self.g2 = QComboBox()
        for c in (self.g1, self.g2):
            for game in GAMES:
                c.addItem(GAME_LABELS[game], game)
            c.setToolTip("What this seat plays: Puyo (chain puzzle) or Tetris (falling blocks).\n"
                         "Puyo and Tetris players can play each other.")
            c.setFixedWidth(96)
        # the opener a Tetris seat's AI follows (a human seat: the opener its hints follow)
        self.o1 = QComboBox()
        self.o2 = QComboBox()
        for c in (self.o1, self.o2):
            for val, label in openbook.choice_items():
                c.addItem(label, val)
            c.setToolTip("Tetris opener for this seat (Hard Drop wiki openers: TKI, DT Cannon, PCO, MKO...).\n"
                         "Bot's choice: the AI's own (Opener master always opens with one, Strong when the\n"
                         "first bag suits one). Picking an opener makes any Tetris AI build it whenever the\n"
                         "pieces allow. For a human seat, the hints follow it.")
        self.speed = QComboBox()
        for v in SPEEDS:
            self.speed.addItem(f"{v:g}x", v)
        self.speed.setToolTip("Game speed (keys + and - change it while playing)")
        self.seat_note = QLabel()
        self.seat_note.setStyleSheet(f"color:{theme.WARN_HEX}")
        self.seat_note.setWordWrap(True)
        self.seat_note.setVisible(False)
        self.untimed = QCheckBox("Untimed")
        self.untimed.setToolTip("Your pieces do not fall on their own: the game waits for you.\n"
                                "Changing it starts a new game.")
        self.btn_new = QPushButton("New game  (F2)")
        self.btn_new.setProperty("primary", True)
        self.btn_pause = QPushButton("Pause  (P)")
        self.btn_step = QPushButton("Step  (N)")
        self.btn_undo = QPushButton("Undo  (U)")
        # each seat on two lines: its game, then who plays it at full width (long bot names fit)
        for row, (lab, gc, oc, pc) in enumerate((("Player 1", self.g1, self.o1, self.p1),
                                                 ("Player 2", self.g2, self.o2, self.p2))):
            gl.addWidget(QLabel(lab), 2 * row, 0)
            line = QHBoxLayout()
            line.setContentsMargins(0, 0, 0, 0)
            line.setSpacing(6)
            line.addWidget(gc)
            line.addWidget(oc, 1)
            gl.addLayout(line, 2 * row, 1, 1, 2)
            gl.addWidget(pc, 2 * row + 1, 0, 1, 3)
        gl.addWidget(self.seat_note, 4, 0, 1, 3)
        gl.addWidget(QLabel("Speed"), 5, 0)
        gl.addWidget(self.speed, 5, 1, 1, 2)
        gl.addWidget(self.untimed, 6, 0, 1, 3)
        gl.addWidget(self.btn_new, 7, 0, 1, 3)
        gl.addWidget(self.btn_pause, 8, 0)
        gl.addWidget(self.btn_step, 8, 1)
        gl.addWidget(self.btn_undo, 8, 2)
        gl.setVerticalSpacing(8)
        gl.setColumnStretch(1, 1)
        for b in (self.btn_new, self.btn_pause, self.btn_step, self.btn_undo):
            b.setMinimumHeight(30)
        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        sv.addWidget(g)

        self.insight = BotInsight(self)          # shown while a neural bot plays
        self.insight.setVisible(False)
        sv.addWidget(self.insight)

        g = Section("Training aids", help_html=AIDS_HELP, help_tip="What the hints and views show")
        gl = QGridLayout(g)
        self.hints = QCheckBox("Hints  (H)")
        self.plan = QCheckBox("Plan preview  (G)")
        self.trigger = QCheckBox("Chain trigger view  (T)")
        self.hint_src = QComboBox()
        self.btn_hint = QPushButton("Play suggestion  (Enter)")
        self.hints.setToolTip("Show where the chosen AI would place your current pair (dashed outline)")
        self.plan.setToolTip("Also show the AI's planned follow-up placements, numbered")
        self.trigger.setToolTip("Outline the chain that is ready to fire and the blobs it still needs.\n"
                                "The line under the field ends with how many of the equally likely\n"
                                "next pairs would fire it.")
        self.hint_src.setToolTip("Which AI the hints come from")
        self.btn_hint.setToolTip("Place your pair where the hint shows")
        gl.addWidget(self.hints, 0, 0)
        gl.addWidget(self.plan, 0, 1)
        gl.addWidget(self.trigger, 1, 0, 1, 2)
        gl.addWidget(QLabel("Hints from"), 2, 0)
        gl.addWidget(self.hint_src, 2, 1)
        gl.addWidget(self.btn_hint, 3, 0, 1, 2)
        self.btn_hint.setMinimumHeight(30)
        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        sv.addWidget(g)

        g = Section("Analysis", help_html=ANALYSIS_HELP, help_tip="What the analysis lines mean")
        gv = QVBoxLayout(g)
        self.analysis = QTextEdit()
        self.analysis.setReadOnly(True)
        self.analysis.setFocusPolicy(Qt.NoFocus)
        self.analysis.setFrameShape(QFrame.NoFrame)
        self.analysis.setStyleSheet("background: transparent; border: 0;")
        self.analysis.setFixedHeight(178)
        gv.addWidget(self.analysis)
        sv.addWidget(g)
        self._analysis_html = None

        g = Section("Statistics", help_html=STATS_HELP, help_tip="What the statistics count")
        gv = QVBoxLayout(g)
        self.stats = QLabel()
        self.stats.setTextFormat(Qt.RichText)
        self.stats.setWordWrap(True)
        self.stats.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        gv.addWidget(self.stats)
        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        sv.addWidget(g)
        self._stats_html = None

        g = Section("Decision log")
        gv = QVBoxLayout(g)
        self.detail = QComboBox()
        for i, lab in enumerate(["Off", "Key events", "Every decision", "Decisions + candidates"]):
            self.detail.addItem(lab, i)
        self.detail.setToolTip("How much the log records (key L cycles through the levels)")
        self.logbox = QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setFocusPolicy(Qt.NoFocus)
        self.logbox.setMinimumHeight(140)
        gv.addWidget(self.detail)
        gv.addWidget(self.logbox)
        sv.addWidget(g, 1)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.view, 1)
        lay.addWidget(side_scroll)

        for b in (self.btn_new, self.btn_pause, self.btn_step, self.btn_undo, self.btn_hint, self.hints, self.plan,
                  self.trigger, self.untimed):
            b.setFocusPolicy(Qt.NoFocus)
        for c in (self.p1, self.p2, self.speed, self.hint_src, self.detail, self.g1, self.g2, self.o1, self.o2):
            c.setMinimumHeight(30)
            c.setFocusPolicy(Qt.ClickFocus)
            # long bot names must not widen the panel: the closed box elides, the list shows them whole
            c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumContentsLength(8)
            c.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            c.activated.connect(lambda _=0: self.view.setFocus())

        self.reload_choices()
        self.load_from_settings()

        self.p1.activated.connect(lambda: self.on_seat(1))
        self.p2.activated.connect(lambda: self.on_seat(2))
        self.g1.activated.connect(lambda: self.on_game(1))
        self.g2.activated.connect(lambda: self.on_game(2))
        self.o1.activated.connect(lambda: self.on_opener(1))
        self.o2.activated.connect(lambda: self.on_opener(2))
        self.speed.activated.connect(lambda: self.set_opt("speed", self.speed.currentData()))
        self.untimed.toggled.connect(lambda v: self.set_opt("untimed", v, restart=True))
        self.hints.toggled.connect(self.on_hints)
        self.plan.toggled.connect(lambda v: self.set_opt("hint_plan", v))
        self.trigger.toggled.connect(lambda v: self.set_opt("trigger_view", v))
        self.hint_src.activated.connect(self.on_hint_src)
        self.detail.activated.connect(self.on_detail)
        self.btn_new.clicked.connect(self.new_game)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_step.clicked.connect(self.do_step)
        self.btn_undo.clicked.connect(self.do_undo)
        self.btn_hint.clicked.connect(self.do_hint)

        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.on_frame)
        self.timer.start(16)
        self.ui_tick = 0
        self.new_game()

    # ------------------------------------------------------------------ settings <-> widgets
    def human_game(self) -> str:
        """The game of the human seat (for hint sources); Puyo when nobody is human."""
        st = self.settings
        for seat in (1, 2):
            if st[f"p{seat}"] == HUMAN:
                return st.game(seat)
        return "puyo"

    def hint_key(self) -> str:
        return "t_hint_source" if self.human_game() == "tetris" else "hint_source"

    def reload_choices(self):
        st = self.settings
        hkey = self.hint_key()
        hgame = self.human_game()
        for combo, key, choices in ((self.p1, "p1", seat_choices(self.store, st.game(1))),
                                    (self.p2, "p2", seat_choices(self.store, st.game(2))),
                                    (self.hint_src, hkey, player_choices(self.store, hgame))):
            cur = self.settings[key]
            combo.blockSignals(True)
            combo.clear()
            for spec, label in choices:
                combo.addItem(label, spec)
            i = combo.findData(cur)
            if i < 0:                       # e.g. the bot was deleted, or the seat's game changed
                game = st.game(int(key[1])) if key in ("p1", "p2") else hgame
                fallback = DEFAULTS[key] if combo.findData(DEFAULTS[key]) >= 0 else fallback_ai(game)
                i = combo.findData(fallback)
                self.settings[key] = fallback
            combo.setCurrentIndex(i)
            combo.blockSignals(False)

    def load_from_settings(self):
        s = self.settings
        for w, val in ((self.o1, s.opener(1)), (self.o2, s.opener(2))):
            w.blockSignals(True)
            i = w.findData(val)
            w.setCurrentIndex(i if i >= 0 else 0)
            w.blockSignals(False)
        for w, val in ((self.p1, s["p1"]), (self.p2, s["p2"]), (self.speed, s["speed"]),
                       (self.detail, s["log_detail"]), (self.g1, s.game(1)), (self.g2, s.game(2)),
                       (self.hint_src, s[self.hint_key()])):
            w.blockSignals(True)
            i = w.findData(val)
            w.setCurrentIndex(i if i >= 0 else 0)
            w.blockSignals(False)
        for w, key in ((self.untimed, "untimed"), (self.hints, "hints"), (self.plan, "hint_plan"),
                       (self.trigger, "trigger_view")):
            w.blockSignals(True)
            w.setChecked(bool(s[key]))
            w.blockSignals(False)
        self.update_enabled()

    def update_enabled(self):
        human = HUMAN in seats(self.settings["p1"], self.settings["p2"])
        for w in (self.hints, self.plan, self.hint_src, self.btn_hint, self.btn_undo, self.untimed):
            w.setEnabled(human)
        self.trigger.setEnabled(human and self.human_game() == "puyo")
        for seat, oc in ((1, self.o1), (2, self.o2)):
            oc.setVisible(self.settings.game(seat) == "tetris" and self.settings[f"p{seat}"] != NOBODY)

    def set_opt(self, key, value, restart=False):
        self.settings[key] = value
        self.settings.save()
        if restart:
            self.new_game()

    def on_seat(self, seat):
        """A player seat changed: two humans or two empty seats are not playable, so the other seat
        gives way (and says so)."""
        s = self.settings
        want = (self.p1 if seat == 1 else self.p2).currentData()
        old_other = s["p2"] if seat == 1 else s["p1"]
        p1, p2 = fix_seats(want if seat == 1 else s["p1"], want if seat == 2 else s["p2"], seat)
        s["p1"], s["p2"] = p1, p2
        s.save()
        other_combo = self.p2 if seat == 1 else self.p1
        new_other = p2 if seat == 1 else p1
        note = ""
        if new_other != old_other:
            label = other_combo.itemText(max(0, other_combo.findData(new_other)))
            why = "only one seat can be human (one keyboard)" if want == HUMAN else "a game needs a player"
            note = f"Player {3 - seat} changed to {label}: {why}."
        self.seat_note.setText(note)
        self.seat_note.setVisible(bool(note))
        self.reload_choices()
        self.load_from_settings()
        self.new_game()

    def on_game(self, seat):
        """A seat's game changed: its player list changes to that game's (an AI becomes the same
        level of the other game's AI where it has one)."""
        s = self.settings
        combo = self.g1 if seat == 1 else self.g2
        game = combo.currentData()
        if game == s.game(seat):
            return
        s[f"p{seat}_game"] = game
        cur = s[f"p{seat}"]
        if cur not in (HUMAN, NOBODY) and spec_game(cur, self.store) != game:
            kind, _, arg = cur.partition(":")
            if game == "tetris":
                s[f"p{seat}"] = f"tsearch:{arg}" if arg in TPRESETS else fallback_ai(game)
            else:
                s[f"p{seat}"] = f"search:{arg}" if arg in PRESETS else fallback_ai(game)
        s.save()
        self.reload_choices()
        self.load_from_settings()
        self.new_game()

    def on_opener(self, seat):
        """A seat's Tetris opener changed: its AI (or the human's hints) follows it from the next piece."""
        val = (self.o1 if seat == 1 else self.o2).currentData()
        self.settings[f"p{seat}_opener"] = val
        self.settings.save()
        s = self.session
        if s is not None and seat in getattr(s, "seat_no", []):
            s.set_opener(s.seat_no.index(seat), val)

    def on_hints(self, v):
        self.settings["hints"] = bool(v)
        self.settings.save()
        if self.session is not None:
            self.session.set_hints(bool(v))

    def on_hint_src(self):
        self.settings[self.hint_key()] = self.hint_src.currentData()
        self.settings.save()
        if self.session is not None:
            self.session.set_hint_source(self.hint_src.currentData())

    def on_detail(self):
        self.settings["log_detail"] = self.detail.currentData()
        self.settings.save()
        self._log_len = -1

    # ------------------------------------------------------------------ actions
    def new_game(self):
        if self.session is not None:
            self.session.close()
        self.session = GameSession(self.settings, self.store)
        self.acc = 0.0
        self.clock.restart()
        self._log_len = -1
        self.logbox.clear()
        self.update_key_labels()
        self.view.setFocus()
        self.view.update()

    def toggle_pause(self):
        if self.session is None:
            return
        self.session.toggle_pause()
        self.update_key_labels()

    def do_step(self):
        if self.session is not None:
            self.session.step()
            self.update_key_labels()

    def do_undo(self):
        if self.session is not None and self.session.human is not None:
            self.session.undo()

    def do_hint(self):
        if self.session is not None:
            self.session.play_hint()
        self.view.setFocus()

    def change_speed(self, step):
        i = max(0, min(self.speed.count() - 1, self.speed.currentIndex() + step))
        self.speed.setCurrentIndex(i)
        self.set_opt("speed", self.speed.currentData())

    def first_key(self, action) -> str:
        """Display name of the first key bound to an action ('' when it has none)."""
        keys = normalize(self.settings.d.get("controls")).get(action) or []
        return display_name(keys[0]) if keys else ""

    def key_hint(self, action) -> str:
        """'  (P)' for the first key bound to an action, for button captions (long key names shortened)."""
        k = self.first_key(action)
        k = SHORT_KEYS.get(k, k)
        return f"  ({k})" if k else ""

    def update_key_labels(self):
        self.btn_new.setText("New game" + self.key_hint("new_game"))
        paused = self.session is not None and self.session.paused
        self.btn_pause.setText(("Resume" if paused else "Pause") + self.key_hint("pause"))
        self.btn_step.setText("Step" + self.key_hint("step"))
        self.btn_undo.setText("Undo" + self.key_hint("undo"))
        self.hints.setText("Hints" + self.key_hint("toggle_hints"))
        self.plan.setText("Plan preview" + self.key_hint("toggle_plan"))
        self.trigger.setText("Chain trigger view" + self.key_hint("toggle_trigger"))
        self.untimed.setText("Untimed" + self.key_hint("untimed"))
        self.btn_hint.setText("Play suggestion" + self.key_hint("hint"))

    def reload_controls(self):
        self.keymap = build_keymap(self.settings.d.get("controls"))
        if self.session is not None:
            self.session.keys.reset()
        self.update_key_labels()

    def on_key(self, key, down) -> bool:
        s = self.session
        if s is None:
            return False
        action = self.keymap.get(int(key))
        if action is None:
            return False
        if action in PLAY_ACTIONS:
            (s.press if down else s.release)(action)
            return True
        if not down:
            return True
        if action == "hint":
            s.play_hint()
        elif action == "toggle_hints":
            self.hints.setChecked(not self.hints.isChecked())
        elif action == "toggle_plan":
            self.plan.setChecked(not self.plan.isChecked())
        elif action == "toggle_trigger":
            self.trigger.setChecked(not self.trigger.isChecked())
        elif action == "pause":
            self.toggle_pause()
        elif action == "step":
            self.do_step()
        elif action == "undo":
            self.do_undo()
        elif action == "new_game":
            self.new_game()
        elif action == "faster":
            self.change_speed(1)
        elif action == "slower":
            self.change_speed(-1)
        elif action == "untimed":
            self.untimed.setChecked(not self.untimed.isChecked())
        elif action == "log_detail":
            self.detail.setCurrentIndex((self.detail.currentIndex() + 1) % self.detail.count())
            self.on_detail()
        elif action == "help":
            self.win.show_help()
        else:
            return False
        return True

    # ------------------------------------------------------------------ frame loop
    def on_frame(self):
        if self.session is None or not self.isVisible():
            self.clock.restart()
            return
        dt = min(100, self.clock.restart())
        self.acc += dt * 60.0 / 1000.0 * float(self.settings["speed"])
        frames = int(self.acc)
        self.acc -= frames
        if frames:
            self.session.update(min(frames, 600))
        self.view.update()
        self.ui_tick += 1
        if self.ui_tick % 6 == 0:
            self.refresh_side()

    def refresh_side(self):
        s = self.session
        parts = []
        for i, pl in enumerate(s.match.players):
            if i == s.human:
                d = s.hint_decision() if self.settings["hints"] else None
                head = "Suggestion for you"
                if d is not None and s.hint_job is not None:
                    head += f" - {'final' if s.hint_job.done else 'thinking'} ({d.work} pass{'es' if d.work != 1 else ''})"
            else:
                d = s.analysis[i]
                head = s.names[i]
            if d is None:
                body = theme.span("-", theme.MUTED)
            else:
                col = theme.INTENT_COLOR.get(d.intent, theme.INK2).name()
                body = f"<span style='color:{col}'><b>{d.summary()}</b></span>"
                if hasattr(d.move, "hold"):
                    o = s.ctrl[i].job.obs if (i != s.human and s.ctrl[i] is not None and s.ctrl[i].job) else \
                        (s.hint_job.obs if s.hint_job is not None else None)
                    body += "<br>" + (move_label(o, d.move) if o is not None else f"column {d.x + 1}")
                else:
                    body += f"<br>column {d.x + 1}, rotation {('up', 'right', 'down', 'left')[d.rot]}"
                if d.confidence is not None:
                    body += f" - instinct {d.confidence * 100:.0f}%"
                if d.note:
                    body += "<br>" + theme.span(d.note, theme.INK2)
            parts.append(f"<b>{head}</b><br>{body}")
        html = "<br><br>".join(parts)
        if html != self._analysis_html:
            self._analysis_html = html
            self.analysis.setHtml(html)
        self.insight.refresh(s)
        sh = stats_html(s)
        if sh != self._stats_html:
            self._stats_html = sh
            self.stats.setText(sh)
        level = int(self.settings["log_detail"])
        last = s.log[-1][0] if s.log else None
        if len(s.log) != self._log_len or last != self._log_frame:
            self._log_len = len(s.log)
            self._log_frame = last
            lines = []
            for frame, player, lv, text in s.log:
                if lv <= level:
                    who = "  " if player < 0 else f"P{player + 1}"
                    lines.append(f"{frame // 60:3d}s {who} {text}")
            self.logbox.setPlainText("\n".join(lines[-200:]))
            sb = self.logbox.verticalScrollBar()
            sb.setValue(sb.maximum())

    def shutdown(self):
        self.timer.stop()
        if self.session is not None:
            self.session.close()
