"""The play screen: the boards, game controls, training aids, analysis and the decision log."""
from __future__ import annotations

import math

from PySide6.QtCore import Qt, QTimer, QElapsedTimer, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QRadialGradient, QLinearGradient
from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QComboBox, QPushButton, QCheckBox,
                               QLabel, QPlainTextEdit, QGridLayout, QSizePolicy, QTextEdit, QFrame, QScrollArea)

from ..ai.search import SCALE
from ..ai import personality
from ..engine import PH_FALL
from ..rules import H, VIS
from ..session import GameSession, split_level
from ..settings import (SPEEDS, UNTIMED_RATIOS, UNTIMED_POP_MODES, untimed_ratio_tag, PLAY_ACTIONS, DEFAULTS,
                        HUMAN, NOBODY, GAMES, GAME_LABELS, seats, fix_seats, spec_game, fallback_ai)
from ..tetris.search import SCALE as TSCALE, move_label
from ..tetris import tpersonality
from ..tetris import openbook
from .tboard import (draw_tetris_player, draw_tetris_side, draw_gauge, draw_warning, tplan_cells, tetris_stats_line,
                     GAUGE_W)
from . import theme
from .board import (draw_player, draw_next_queue, draw_garbage_indicator,
                    draw_name_header, draw_score_footer, plan_cells, font)
from .controls import build_keymap, normalize, display_name
from .garbagefx import draw_shots, source_point
from .insight import BotInsight
from .picker import PlayerPicker, level_choices
from .stats import stats_html
from .widgets import Section

GAME_HELP = """
<p><b>Player 1 / Player 2.</b> First choose what the seat plays, <b>Puyo</b> (the chain puzzle) or <b>Tetris</b>
(falling blocks), then who plays it: you, any AI or neural bot of that game, or None for a solo game. <b>Difficulty</b>
sets how strong a search AI plays, from 1 to 10; it can be changed during a game and counts from the AI's next piece.
Every step is about the same gain in strength, and the styles (Aggressive, T-spin...) have it too. Puyo and
Tetris players can play each other: Tetris attacks reach a Puyo field as nuisance and Puyo attacks reach a Tetris
field as garbage lines, converted as in Puyo Puyo Tetris 2. Only one seat can be human (there is one keyboard);
if you pick a combination that cannot be played, the other seat changes and says so.</p>
<p>Falling blocks: hold with C or Shift, hard drop with Space, rotate with Up/X and Z.</p>
<p><b>Speed</b> scales the whole game. <b>Untimed</b> stops your pieces from falling on their own, so the game
waits for you (it starts a new game). <b>Turn ratio</b> sets how many pieces the AI places per piece you place in
untimed mode (e.g. 1:1 for Puyo vs Puyo or Tetris vs Tetris, 1:2 for Puyo vs Tetris). <b>On pop</b> sets how many
extra moves the AI gets per Puyo chain pop, or lets it build at full speed while your puyos are popping.</p>
<p><b>Pause</b>, then <b>Step</b> to advance one move at a time. <b>Undo</b> takes back your last placement
(games with a human only). Every key can be changed in Controls.</p>
"""

AIDS_HELP = """
<p><b>Hints</b> show where the AI would place the current piece as a dashed outline — for you (from the chosen
hint AI, which keeps improving for a few seconds) and for any bot playing in the match.</p>
<p><b>Plan preview</b> also shows the AI's planned follow-up placements, numbered in order, for both you and bots.</p>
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


def player_choices(store, game="puyo", include_cheat=True):
    """[(spec, label)] for every AI of a game that can be chosen as a player or hint source; a spec ending in ":"
    still needs a difficulty (PlayerPicker adds it)."""
    out = level_choices(game, include_cheat)
    if game == "tetris":
        out += [(f"tcustom:{p.id}", f"Custom Tetris AI - {p.name}") for p in tpersonality.load_all()
                if include_cheat or not p.base_preset().cheat]
    else:
        out += [(f"custom:{p.id}", f"Custom AI - {p.name}") for p in personality.load_all()
                if include_cheat or not p.base_preset().cheat]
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
        w, h = self.width(), self.height()
        bg = QRadialGradient(w * 0.5, h * 0.42, max(w, h) * 0.72)
        bg.setColorAt(0.0, QColor("#151c29"))
        bg.setColorAt(1.0, theme.BG)
        p.fillRect(self.rect(), bg)
        s = self.page.session
        if s is None:
            p.end()
            return
        m = s.match
        n = len(m.players)
        # compute exact horizontal footprint in cell units so no elements ever overlap
        if n == 2:
            t0 = m.players[0].kind == "tetris"
            t1 = m.players[1].kind == "tetris"
            outer_l = 2.45 if t0 else 0.4
            outer_r = 2.45 if t1 else 0.4
            center_bay = 5.4 if (t0 and t1) else (5.0 if (t0 or t1) else 4.6)
            total_u = outer_l + 6.0 + center_bay + 6.0 + outer_r
            units_w = total_u + 0.8
        else:
            t0 = m.players[0].kind == "tetris"
            outer_l = 2.45 if t0 else 0.4
            outer_r = 3.2 if t0 else 3.4
            total_u = outer_l + 6.0 + outer_r
            units_w = total_u + 0.8

        # vertical budget in cells: 3.15 header (wrapped name + 2-line AI status + garbage),
        # 13 field (hidden row + 12), 1.08 score footer, 0.85 trigger/stats, optional 1.20 score battle bar, 0.80 result
        show_sb = bool(m.rules.score_battle and n == 2)
        v_units = 20.4 if show_sb else 19.2
        header_u = 3.15
        cell = max(11.0, min(w / units_w, h / v_units))
        top = (h - (v_units - 0.4) * cell) / 2 + header_u * cell          # y of the hidden-row strip
        field_w = 6.0 * cell
        left = (w - total_u * cell) / 2
        score_y = max(top + H * cell + 9.0, top + (H + 0.24) * cell)
        sub_y = score_y + 0.90 * cell

        if n == 2:
            x0 = left + outer_l * cell
            x1 = x0 + field_w + center_bay * cell
            xs = [x0, x1]
            # P0 NEXT sits to P0's right; P1 Puyo NEXT sits to P1's inner-left (classic symmetric layout),
            # while P1 Tetris has HOLD on its inner-left and NEXT on its outer-right.
            nx0 = x0 + field_w + (0.80 if t0 else 0.65) * cell      # (a Tetris P1's attack bar sits between)
            nx1 = (x1 + field_w + 0.60 * cell) if t1 else (x1 - 1.65 * cell)
            next_x = [nx0, nx1]
            next_toward = [1, 1 if t1 else -1]
            # center HUD sits strictly inside the center bay, padded away from both fields and gauges
            info = QRectF(x0 + field_w + 0.45 * cell, 0, (center_bay - 0.90) * cell, 0)
            # (lower against a Tetris player: a Puyo player's warning sign goes beside its field at mid-height)
            info_y = top + (8.5 if (t0 or t1) else 6.5) * cell
        else:
            x0 = left + outer_l * cell
            xs = [x0]
            nx0 = x0 + field_w + (0.60 if t0 else 0.75) * cell
            next_x = [nx0]
            next_toward = [1]
            info_left = x0 + field_w + 0.45 * cell
            info = QRectF(info_left, 0, (outer_r - 0.55) * cell, 0)
            info_y = top + (8.5 if t0 else 6.5) * cell

        sb_leader = None
        if show_sb:
            diff = m.players[0].score - m.players[1].score
            if diff > 0:
                sb_leader = 0
            elif diff < 0:
                sb_leader = 1

        st = self.page.settings
        for i, pl in enumerate(m.players):
            x0 = xs[i]
            score_accent = theme.ACCENT if sb_leader == i else None
            if pl.kind == "tetris":
                self._paint_tetris(p, s, m, i, pl, x0, top, cell, field_w, next_x[i], n,
                                   score_y, sub_y, score_accent)
                continue
            ghost = None
            trig = s.trigger[i] if st["trigger_view"] and pl.phase == PH_FALL else None
            if st["hints"] and pl.phase == PH_FALL and pl.piece is not None:
                d = s.hint_decision() if i == s.human else (s.ctrl[i].decision if s.ctrl[i] is not None else None)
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
            # garbage from a falling-block opponent is drawn as blocks, as in Puyo Puyo Tetris 2
            opp = m.opponent(pl)
            from_blocks = opp is not None and opp.kind == "tetris"
            fp = draw_player(p, x0, top, cell, pl, m.frame, ghost=ghost, trigger=trig, popup=s.popups[i],
                             result=result, nuisance_blocks=from_blocks)
            # header: wrapped player name, then 2-line aligned AI status, then garbage tray
            draw_name_header(p, x0, top - 3.00 * cell, field_w, cell, s.names[i])
            d = s.analysis[i] if i != s.human else None
            ac = ("ALL CLEAR" if d is not None else "ALL CLEAR BONUS") if pl.all_clear else ""
            _draw_ai_status(p, x0, top - 1.96 * cell, field_w, cell, d, flag_text=ac)
            # (attacks still flying to the tray are added when they land; as in Puyo Puyo Tetris 2, what a
            # Tetris opponent's combo charges shows on its attack bar, not here, until the combo ends)
            draw_garbage_indicator(p, QRectF(x0, top - 1.05 * cell, field_w, cell * 0.85), *s.tray_shown(i), cell,
                                   blocks=from_blocks, anim=s.tray_anim(i))
            # score footer directly beneath the board, then wrapped trigger info
            draw_score_footer(p, x0, score_y, field_w, cell, pl.score, accent=score_accent)
            if trig:
                p.setPen(theme.INK2)
                p.setFont(font(cell * 0.28))
                need = trig["need"]
                text = f"{trig['chain']}-chain {trig['score']:,} pts - needs {need}"
                if trig.get("pair_types"):
                    text += f" - {trig['outs']}/{trig['pair_types']} pairs"
                p.drawText(QRectF(x0, sub_y, field_w, cell * 0.85), Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap, text)
            # next pairs. pair_idx moves on as soon as a piece locks, but the queue only advances
            # once the following piece is actually in play (being steered in the field).
            k0 = pl.pair_idx + (1 if pl.phase == PH_FALL and pl.piece is not None else 0)
            draw_next_queue(p, next_x[i], top, cell, m.pair(k0), m.pair(k0 + 1), toward=next_toward[i])
            del fp
            if s.warn_since[i] is not None:
                # PPT2: a warning sign beside the Puyo field, on the side facing the Tetris player, once its
                # attack bar grows strong; it pops in and then pulses until the attack goes out
                t = s.fx_now - s.warn_since[i]
                k = min(1.0, t / 10.0)
                size = cell * 1.15 * (1.0 + 0.35 * (1 - k) * (1 - k) + 0.05 * math.sin(t * 0.22) * k)
                wx = x0 + field_w + 0.62 * cell if i == 0 else x0 - 0.62 * cell
                draw_warning(p, wx, top + 6.7 * cell, size, min(1.0, t / 4.0))
        if s.shots:
            kinds = [pl.kind for pl in m.players]
            tray_x = field_w - 0.85 * cell                  # the icons' part of the tray (the count is at the right)
            draw_shots(p, s.shots, s.fx_now,
                       lambda sh: source_point(kinds[sh["src"]], xs[sh["src"]], top, cell, sh["col"], sh["row"],
                                               _gauge_x(sh["src"], xs[sh["src"]], field_w, cell) + GAUGE_W * cell / 2),
                       lambda i: QPointF(xs[i] + tray_x * 0.35, top - 0.625 * cell), cell)
        cd = s.countdown_text()
        if cd is not None:
            text, prog = cd
            go = text == "GO!"
            scale = 1.3 - 0.3 * min(1.0, prog * 4)            # each number lands big, then settles
            alpha = 1.0 if prog < 0.7 else max(0.0, 1.0 - (prog - 0.7) / 0.3)
            for x0 in xs:
                r = QRectF(x0, top + cell, field_w, VIS * cell)
                if not go:
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(0, 0, 0, 110))
                    p.drawRoundedRect(r.adjusted(-4, -4, 4, 4), 8, 8)
                p.setFont(font(cell * (1.55 if go else 2.8) * scale, True))
                p.setPen(QColor(0, 0, 0, int(150 * alpha)))
                p.drawText(r.translated(3, 3), Qt.AlignCenter, text)
                c = QColor(theme.GOOD if go else theme.WARN)
                c.setAlphaF(alpha)
                p.setPen(c)
                p.drawText(r, Qt.AlignCenter, text)
        # centre / side HUD: clean match clock pill + active status badges only
        secs = m.frame // 60
        clock_text = f"{secs // 60}:{secs % 60:02d}"
        pill_w = min(info.width(), 2.6 * cell)
        pill_h = 0.92 * cell
        pill_x = info.center().x() - pill_w / 2
        clock_rect = QRectF(pill_x, info_y, pill_w, pill_h)
        p.setPen(QPen(QColor("#283347"), max(1.0, cell * 0.04)))
        p.setBrush(QColor("#121824"))
        p.drawRoundedRect(clock_rect, pill_h * 0.35, pill_h * 0.35)
        p.setPen(theme.INK)
        p.setFont(font(cell * 0.54, True))
        p.drawText(clock_rect, Qt.AlignCenter, clock_text)

        badges = []
        if m.rules.score_battle:
            badges.append((f"+{m.rules.score_battle_margin:,}\nTO WIN", theme.ACCENT))
        if s.untimed:
            tag = f"UNTIMED\n{untimed_ratio_tag(s.untimed_ai_moves)}" if len(m.players) == 2 else "UNTIMED"
            badges.append((tag, theme.INK2))
        if s.paused:
            badges.append(("PAUSED", theme.WARN))
        y = clock_rect.bottom() + 0.25 * cell
        for text, col in badges:
            lines = text.count("\n") + 1
            bh = (0.42 * lines + 0.20) * cell
            br = QRectF(info.left(), y, info.width(), bh)
            p.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 110), 1.0))
            p.setBrush(QColor(col.red(), col.green(), col.blue(), 26))
            p.drawRoundedRect(br, cell * 0.22, cell * 0.22)
            p.setPen(col)
            p.setFont(font(cell * 0.28, True))
            p.drawText(br.adjusted(4, 2, -4, -2), Qt.AlignCenter | Qt.TextWordWrap, text)
            y += bh + 0.18 * cell
        if show_sb:
            sb_y = sub_y + 0.92 * cell
            _draw_score_battle_bar(p, xs[0], sb_y, xs[1] + field_w - xs[0], cell, m, s.names)
            result_y = sb_y + 1.24 * cell
        else:
            result_y = sub_y + 0.92 * cell
        if m.over:
            key = self.page.first_key("new_game")
            text = s.result + (f"   ·   {key} for a new game" if key else "")
            p.setPen(theme.INK)
            p.setFont(font(cell * 0.46, True))
            p.drawText(QRectF(8, result_y, w - 16, cell * 0.9), Qt.AlignCenter | Qt.TextWordWrap, text)
        p.end()


def _fit_font(p: QPainter, texts, max_w: float, base_px: float, min_px: float = 8.0, gap: float = 0.0):
    """Return a bold font sized at base_px, stepping down only if combined texts exceed max_w."""
    px = max(min_px, base_px)
    while px > min_px:
        f = font(px, True)
        p.setFont(f)
        fm = p.fontMetrics()
        total = sum(fm.horizontalAdvance(t) for t in texts if t) + (gap if sum(bool(t) for t in texts) > 1 else 0.0)
        if total <= max_w:
            return f
        px -= 0.5
    f = font(min_px, True)
    p.setFont(f)
    return f


def _draw_ai_status(p: QPainter, x0, y, width, cell, d, flag_text=""):
    """Two-line aligned AI status above the garbage tray so nothing is truncated or overlapping."""
    row_h = cell * 0.44
    r1 = QRectF(x0, y, width, row_h)
    r2 = QRectF(x0, y + row_h, width, row_h)
    gap = cell * 0.25

    primary = ""
    col = theme.INK2
    if d is not None:
        col = theme.INTENT_COLOR.get(d.intent, theme.INK2)
        primary = d.intent.upper()
        if getattr(d, "chain", 0):
            primary += f"  {d.chain}-chain"
        elif hasattr(d, "clear_text") and d.clear_text():
            primary += f"  {d.clear_text()}"

    if primary or flag_text:
        _fit_font(p, (primary, flag_text), width, cell * 0.32, min_px=max(8.0, cell * 0.20), gap=gap)
        if primary:
            p.setPen(col)
            p.drawText(r1, Qt.AlignLeft | Qt.AlignVCenter, primary)
        if flag_text:
            p.setPen(theme.WARN)
            p.drawText(r1, Qt.AlignRight | Qt.AlignVCenter, flag_text)

    if d is None:
        return

    left_val = f"{d.score:,} pts" if getattr(d, "score", 0) else ""
    right_parts = []
    if getattr(d, "garbage", 0):
        right_parts.append(f"{d.garbage:,} garbage")
    elif getattr(d, "attack", 0):
        right_parts.append(f"{d.attack} line{'s' if d.attack != 1 else ''}")
    if d.win is not None:
        right_parts.append(f"win {d.win * 100:.0f}%")
    right_val = " · ".join(right_parts)

    if left_val or right_val:
        _fit_font(p, (left_val, right_val), width, cell * 0.28, min_px=max(8.0, cell * 0.19), gap=gap)
        p.setPen(col)
        if left_val:
            p.drawText(r2, Qt.AlignLeft | Qt.AlignVCenter, left_val)
        if right_val:
            p.drawText(r2, Qt.AlignRight | Qt.AlignVCenter, right_val)


def _draw_score_battle_bar(p: QPainter, x_left, y, total_w, cell, m, names):
    """Dynamic center-out tug-of-war bar showing who leads and by how much toward score_battle_margin."""
    margin = max(1, m.rules.score_battle_margin)
    diff = m.players[0].score - m.players[1].score
    frac = min(1.0, abs(diff) / margin)
    pct = int(round(frac * 100))

    label_r = QRectF(x_left, y, total_w, cell * 0.56)
    if diff > 0:
        lead_text = f"◀  {names[0]} leads by +{diff:,} / {margin:,} pts ({pct}%)"
        lead_col = theme.GOOD if frac >= 1.0 else (theme.WARN if frac >= 0.75 else theme.ACCENT)
    elif diff < 0:
        lead_text = f"{names[1]} leads by +{-diff:,} / {margin:,} pts ({pct}%)  ▶"
        lead_col = theme.GOOD if frac >= 1.0 else (theme.WARN if frac >= 0.75 else theme.ACCENT)
    else:
        lead_text = f"TIED  ·  0 / {margin:,} pts to win"
        lead_col = theme.INK2
    _fit_font(p, (lead_text,), total_w, cell * 0.34, min_px=max(8.0, cell * 0.22))
    p.setPen(lead_col)
    p.drawText(label_r, Qt.AlignCenter, lead_text)

    bar_h = cell * 0.50
    bar = QRectF(x_left, y + cell * 0.60, total_w, bar_h)
    rad = bar_h * 0.45
    p.setPen(QPen(QColor("#2c374c"), max(1.0, cell * 0.035)))
    p.setBrush(QColor("#111722"))
    p.drawRoundedRect(bar, rad, rad)

    cx = bar.center().x()
    half_w = bar.width() / 2.0 - 2.0
    fill_w = half_w * frac
    if fill_w > 1.0:
        if diff > 0:
            fill_r = QRectF(cx - fill_w, bar.top() + 2.0, fill_w, bar_h - 4.0)
            grad = QLinearGradient(fill_r.right(), fill_r.top(), fill_r.left(), fill_r.top())
        else:
            fill_r = QRectF(cx, bar.top() + 2.0, fill_w, bar_h - 4.0)
            grad = QLinearGradient(fill_r.left(), fill_r.top(), fill_r.right(), fill_r.top())
        grad.setColorAt(0.0, QColor(lead_col.red(), lead_col.green(), lead_col.blue(), 170))
        grad.setColorAt(1.0, lead_col)
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(fill_r, rad * 0.7, rad * 0.7)

    # subtle quarter ticks on each side for quick visual gauging
    p.setPen(QPen(QColor(255, 255, 255, 40), 1.0))
    for k in (0.25, 0.5, 0.75):
        tx_l = cx - half_w * k
        tx_r = cx + half_w * k
        p.drawLine(QPointF(tx_l, bar.top() + 3), QPointF(tx_l, bar.bottom() - 3))
        p.drawLine(QPointF(tx_r, bar.top() + 3), QPointF(tx_r, bar.bottom() - 3))

    # center 0-point divider
    p.setPen(QPen(theme.INK, max(1.5, cell * 0.05)))
    p.drawLine(QPointF(cx, bar.top() - 2), QPointF(cx, bar.bottom() + 2))

    # endpoint margin labels
    p.setFont(font(cell * 0.25, True))
    p.setPen(theme.INK2)
    inset = bar.adjusted(cell * 0.24, 0, -cell * 0.24, 0)
    p.drawText(inset, Qt.AlignLeft | Qt.AlignVCenter, f"+{margin:,}")
    p.drawText(inset, Qt.AlignRight | Qt.AlignVCenter, f"+{margin:,}")


def _result_for(m, i, n):
    if not m.over:
        return None
    if n == 1:
        return ("GAME OVER", theme.INK)
    if m.winner == -1:
        return ("DRAW", theme.INK)
    return ("WIN", theme.GOOD) if m.winner == i else ("LOSE", theme.BAD)


def _paint_tetris(self, p, s, m, i, pl, x0, top, cell, field_w, nx, n, score_y, sub_y, score_accent=None):
    """One falling-block player: field, header, garbage tray, queue/hold, bottom score and stats."""
    st = self.page.settings
    ghost = None
    target = None
    d = s.hint_decision() if i == s.human else (s.ctrl[i].decision if s.ctrl[i] is not None else None)
    ex = (getattr(d, "extra", None) or {}) if d is not None else {}
    if st["hints"] and pl.phase == PH_FALL and pl.piece is not None:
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
    opp = m.opponent(pl)
    draw_tetris_player(p, x0, top, cell, pl, m.frame, ghost=ghost, popup=s.popups[i], result=_result_for(m, i, n),
                       target=target, chip=chip, nuisance_garbage=opp is not None and opp.kind == "puyo")
    draw_name_header(p, x0, top - 3.00 * cell, field_w, cell, s.names[i])
    d = s.analysis[i] if i != s.human else None
    _draw_ai_status(p, x0, top - 1.96 * cell, field_w, cell, d, flag_text="B2B" if pl.b2b else "")
    # (block icons for a Tetris opponent's lines, nuisance icons for a Puyo opponent's, as in PPT2)
    draw_garbage_indicator(p, QRectF(x0, top - 1.05 * cell, field_w, cell * 0.85), *s.tray_shown(i), cell,
                           blocks=opp is not None and opp.kind == "tetris", anim=s.tray_anim(i))
    draw_score_footer(p, x0, score_y, field_w, cell, pl.score, accent=score_accent)
    p.setPen(theme.INK2)
    p.setFont(font(cell * 0.28))
    p.drawText(QRectF(x0, sub_y, field_w, cell * 0.85), Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap,
               tetris_stats_line(pl))
    # HOLD at the upper left; a right-hand player's HOLD moves out a little to leave room for its attack bar
    draw_tetris_side(p, nx, x0 - (2.35 if i == 0 else 2.55) * cell, top, cell, pl)
    if opp is not None and opp.kind == "puyo":
        draw_gauge(p, _gauge_x(i, x0, field_w, cell), top, cell, int(pl.gauge), m.frame, pl.last_chain_frame)


GameView._paint_tetris = _paint_tetris


def _gauge_x(i, x0, field_w, cell):
    """Left edge of a falling-block player's attack bar: beside the field on the side facing the middle,
    where the Puyo player can see it."""
    return x0 + field_w + 0.14 * cell if i == 0 else x0 - (0.14 + GAUGE_W) * cell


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
        sv.setContentsMargins(6, 6, 10, 10)
        sv.setSpacing(6)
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
        tip = ("Human (you), any AI or neural bot of the seat's game, or None for a solo game.\n"
               "Only one seat can be human (one keyboard).")
        self.p1 = PlayerPicker(tip)
        self.p2 = PlayerPicker(tip)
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
                         "Bot's choice: the AI's own (Opener master always opens with one, strong levels when the\n"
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
        self.untimed_ratio_lbl = QLabel("Turn ratio")
        self.untimed_ratio = QComboBox()
        for val, _, label in UNTIMED_RATIOS:
            self.untimed_ratio.addItem(label, val)
        self.untimed_ratio.setToolTip("You : AI pieces per turn in untimed mode.\n"
                                      "1:1 for Puyo vs Puyo or Tetris vs Tetris; try 1:2 for Puyo vs Tetris.")
        self.untimed_pop_lbl = QLabel("On pop")
        self.untimed_pop = QComboBox()
        for val, label in UNTIMED_POP_MODES:
            self.untimed_pop.addItem(label, val)
        self.untimed_pop.setToolTip("Extra AI moves per Puyo chain pop in untimed mode,\n"
                                    "or let the AI build at full speed while your puyos are popping.")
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
        gl.addWidget(self.untimed_ratio_lbl, 7, 0)
        gl.addWidget(self.untimed_ratio, 7, 1, 1, 2)
        gl.addWidget(self.untimed_pop_lbl, 8, 0)
        gl.addWidget(self.untimed_pop, 8, 1, 1, 2)
        gl.addWidget(self.btn_new, 9, 0, 1, 3)
        gl.addWidget(self.btn_pause, 10, 0)
        gl.addWidget(self.btn_step, 10, 1)
        gl.addWidget(self.btn_undo, 10, 2)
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
        self.hint_src = PlayerPicker("Which AI the hints come from")
        self.btn_hint = QPushButton("Play suggestion  (Enter)")
        self.hints.setToolTip("Show where the AI would place the current piece (for you and for bots)")
        self.plan.setToolTip("Also show the AI's planned follow-up placements, numbered (for you and for bots)")
        self.trigger.setToolTip("Outline the chain that is ready to fire and the blobs it still needs.\n"
                                "The line under the field ends with how many of the equally likely\n"
                                "next pairs would fire it.")
        self.btn_hint.setToolTip("Place your pair where the hint shows")
        gl.addWidget(self.hints, 0, 0)
        gl.addWidget(self.plan, 0, 1)
        gl.addWidget(self.trigger, 1, 0, 1, 2)
        gl.addWidget(QLabel("Hints from"), 2, 0, 1, 2)
        gl.addWidget(self.hint_src, 3, 0, 1, 2)
        gl.addWidget(self.btn_hint, 4, 0, 1, 2)
        gl.setHorizontalSpacing(14)
        gl.setVerticalSpacing(8)
        gl.setColumnStretch(1, 1)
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
        for c in (self.speed, self.untimed_ratio, self.untimed_pop,
                  self.detail, self.g1, self.g2, self.o1, self.o2):
            c.setMinimumHeight(30)
            c.setFocusPolicy(Qt.ClickFocus)
            # long names must not widen the panel: the closed box elides, the list shows them whole
            c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumContentsLength(8)
            c.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            c.activated.connect(lambda _=0: self.view.setFocus())

        self.reload_choices()
        self.load_from_settings()

        for w in (self.p1, self.p2, self.hint_src):
            w.picked.connect(self.view.setFocus)
            w.slider.sliderReleased.connect(self.view.setFocus)
            w.box.editingFinished.connect(self.view.setFocus)
        self.p1.picked.connect(lambda: self.on_seat(1))
        self.p2.picked.connect(lambda: self.on_seat(2))
        self.p1.level_changed.connect(lambda: self.on_level(1))
        self.p2.level_changed.connect(lambda: self.on_level(2))
        self.g1.activated.connect(lambda: self.on_game(1))
        self.g2.activated.connect(lambda: self.on_game(2))
        self.o1.activated.connect(lambda: self.on_opener(1))
        self.o2.activated.connect(lambda: self.on_opener(2))
        self.speed.activated.connect(lambda: self.set_opt("speed", self.speed.currentData()))
        self.untimed.toggled.connect(lambda v: self.set_opt("untimed", v, restart=True))
        self.untimed_ratio.activated.connect(self.on_untimed_ratio)
        self.untimed_pop.activated.connect(self.on_untimed_pop)
        self.hints.toggled.connect(self.on_hints)
        self.plan.toggled.connect(lambda v: self.set_opt("hint_plan", v))
        self.trigger.toggled.connect(lambda v: self.set_opt("trigger_view", v))
        self.hint_src.picked.connect(self.on_hint_src)
        self.hint_src.level_changed.connect(self.on_hint_src)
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
        for picker, key, choices in ((self.p1, "p1", seat_choices(self.store, st.game(1))),
                                     (self.p2, "p2", seat_choices(self.store, st.game(2))),
                                     (self.hint_src, hkey, player_choices(self.store, hgame))):
            picker.set_choices(choices)
            if not picker.set_spec(st[key]):        # e.g. the bot was deleted, or the seat's game changed
                game = st.game(int(key[1])) if key in ("p1", "p2") else hgame
                if not picker.set_spec(DEFAULTS[key]):
                    picker.set_spec(fallback_ai(game))
            st[key] = picker.spec()                 # (a named level becomes its number)

    def load_from_settings(self):
        s = self.settings
        for w, val in ((self.o1, s.opener(1)), (self.o2, s.opener(2))):
            w.blockSignals(True)
            i = w.findData(val)
            w.setCurrentIndex(i if i >= 0 else 0)
            w.blockSignals(False)
        for w, val in ((self.p1, s["p1"]), (self.p2, s["p2"]), (self.hint_src, s[self.hint_key()])):
            w.set_spec(val)
        for w, val in ((self.speed, s["speed"]), (self.detail, s["log_detail"]), (self.g1, s.game(1)),
                       (self.g2, s.game(2))):
            w.blockSignals(True)
            i = w.findData(val)
            w.setCurrentIndex(i if i >= 0 else 0)
            w.blockSignals(False)
        self.untimed_ratio.blockSignals(True)
        try:
            ratio = float(s["untimed_ai_moves"])
        except (KeyError, TypeError, ValueError):
            ratio = 1.0
        idx = next((j for j in range(self.untimed_ratio.count())
                    if abs(float(self.untimed_ratio.itemData(j)) - ratio) < 1e-6),
                   self.untimed_ratio.findData(1.0))
        self.untimed_ratio.setCurrentIndex(idx if idx >= 0 else 0)
        self.untimed_ratio.blockSignals(False)
        self.untimed_pop.blockSignals(True)
        pop_val = s["untimed_pop_moves"]
        if isinstance(pop_val, str) and pop_val.strip().lower() == "full":
            pidx = self.untimed_pop.findData("full")
        else:
            try:
                pv = float(pop_val)
            except (TypeError, ValueError):
                pv = 0.0
            pidx = next((j for j in range(self.untimed_pop.count())
                         if isinstance(self.untimed_pop.itemData(j), (int, float))
                         and abs(float(self.untimed_pop.itemData(j)) - pv) < 1e-6),
                        0)
        self.untimed_pop.setCurrentIndex(pidx if pidx >= 0 else 0)
        self.untimed_pop.blockSignals(False)
        for w, key in ((self.untimed, "untimed"), (self.hints, "hints"), (self.plan, "hint_plan"),
                       (self.trigger, "trigger_view")):
            w.blockSignals(True)
            w.setChecked(bool(s[key]))
            w.blockSignals(False)
        self.update_enabled()

    def update_enabled(self):
        seats_ = seats(self.settings["p1"], self.settings["p2"])
        human = HUMAN in seats_
        has_ai_opp = human and len(seats_) == 2
        self.hints.setEnabled(True)
        self.plan.setEnabled(True)
        for w in (self.hint_src, self.btn_hint, self.btn_undo, self.untimed):
            w.setEnabled(human)
        ratio_on = has_ai_opp and bool(self.settings["untimed"])
        self.untimed_ratio_lbl.setEnabled(ratio_on)
        self.untimed_ratio.setEnabled(ratio_on)
        pop_on = ratio_on and self.human_game() == "puyo"
        self.untimed_pop_lbl.setEnabled(pop_on)
        self.untimed_pop.setEnabled(pop_on)
        self.trigger.setEnabled(human and self.human_game() == "puyo")
        for seat, oc in ((1, self.o1), (2, self.o2)):
            oc.setVisible(self.settings.game(seat) == "tetris" and self.settings[f"p{seat}"] != NOBODY)

    def set_opt(self, key, value, restart=False):
        self.settings[key] = value
        self.settings.save()
        self.update_enabled()
        if restart:
            self.new_game()

    def on_untimed_ratio(self):
        val = self.untimed_ratio.currentData()
        self.settings["untimed_ai_moves"] = val
        self.settings.save()
        if self.session is not None:
            self.session.set_untimed_ai_moves(val)
            self.view.update()

    def on_untimed_pop(self):
        val = self.untimed_pop.currentData()
        self.settings["untimed_pop_moves"] = val
        self.settings.save()
        if self.session is not None:
            self.session.set_untimed_pop_moves(val)

    def on_seat(self, seat):
        """A player seat changed: two humans or two empty seats are not playable, so the other seat
        gives way (and says so)."""
        s = self.settings
        want = (self.p1 if seat == 1 else self.p2).spec()
        old_other = s["p2"] if seat == 1 else s["p1"]
        p1, p2 = fix_seats(want if seat == 1 else s["p1"], want if seat == 2 else s["p2"], seat)
        s["p1"], s["p2"] = p1, p2
        s.save()
        other = self.p2 if seat == 1 else self.p1
        new_other = p2 if seat == 1 else p1
        note = ""
        self.reload_choices()
        self.load_from_settings()
        if new_other != old_other:
            why = "only one seat can be human (one keyboard)" if want == HUMAN else "a game needs a player"
            note = f"Player {3 - seat} changed to {other.label()}: {why}."
        self.seat_note.setText(note)
        self.seat_note.setVisible(bool(note))
        self.new_game()

    def on_level(self, seat):
        """A seat's difficulty changed: the game goes on, and the AI plays at it from its next piece."""
        spec = (self.p1 if seat == 1 else self.p2).spec()
        self.settings[f"p{seat}"] = spec
        self.settings.save()
        s = self.session
        if s is not None and seat in s.seat_no:
            s.set_level(s.seat_no.index(seat), spec)
            self.view.update()

    def on_game(self, seat):
        """A seat's game changed: its player list changes to that game's (an AI keeps its difficulty, and its
        style where the other game's AI has it)."""
        s = self.settings
        combo = self.g1 if seat == 1 else self.g2
        game = combo.currentData()
        if game == s.game(seat):
            return
        s[f"p{seat}_game"] = game
        cur = s[f"p{seat}"]
        if cur not in (HUMAN, NOBODY) and spec_game(cur, self.store) != game:
            kind, scale = ("tsearch", TSCALE) if game == "tetris" else ("search", SCALE)
            arg = cur.partition(":")[2]
            got = split_level(cur)
            if got and scale.find(arg) is None:             # a style the other game does not have
                arg = f"{got[1]:g}"
            s[f"p{seat}"] = f"{kind}:{arg}" if scale.find(arg) else fallback_ai(game)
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
        self.settings[self.hint_key()] = self.hint_src.spec()
        self.settings.save()
        if self.session is not None:
            self.session.set_hint_source(self.hint_src.spec())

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
        if not self.session.paused or self.session.stepping:
            self.session.advance_fx(dt * 60.0 / 1000.0 * float(self.settings["speed"]))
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
