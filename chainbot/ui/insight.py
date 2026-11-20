"""The "Bot insight" panel of the play screen: what a neural bot thinks while it plays, and what it
will learn from the game being played."""
from __future__ import annotations

import time

from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QPainter, QPen, QPainterPath
from PySide6.QtWidgets import QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QWidget, QSizePolicy

from ..rules import MOVE_X, MOVE_ROT
from . import theme
from .board import font
from .widgets import Section

PARTNER = ("above", "to the right", "below", "to the left")
MUTED = theme.INK2_HEX

INSIGHT_HELP = """
<p>What the neural bot in this game thinks while it plays, and what it will learn from the game.</p>
<p><b>Win estimate.</b> After every move the bot estimates its chance of winning (its value network). Watch it drop
when your garbage lands or rise when its chain is ready: a bot that is surprised a lot has not learned that
situation yet.</p>
<p><b>Options it weighed.</b> <i>Instinct</i> is how much its policy network likes a move at a glance (the shares
add up to 100%). <i>Win</i> is its value network's estimate of the position after the move (after looking a move
or two ahead, or after the search facts for that move). It plays the move with the best mix of both. Training
improves the instinct by teaching it what the deeper look found, and the win estimate by showing it who actually
won.</p>
<p><b>Learning from this game.</b> A bot learns only from games with you in them, and only when "Learn from my
games" is on for it and games are recorded (Settings). Your moves become examples to copy; its own moves are
judged by the result: a loss teaches it to rate those positions lower, a win higher. The game is used the next
time it trains; while training runs, finished games are picked up within a round. A new version replaces the one
playing only after beating it clearly in a test.</p>
<p><b>My games share</b> (Bots &amp; Training page) is how much of every training batch comes from your games;
10-30% is a good range.</p>
"""


def move_words(m: int) -> str:
    return f"column {int(MOVE_X[m]) + 1}, partner {PARTNER[int(MOVE_ROT[m])]}"


def pct(x) -> str:
    return f"{x * 100:.0f}%"


class WinGraph(QWidget):
    """The bot's own estimate of its chance to win, after each of its moves."""

    def __init__(self):
        super().__init__()
        self.pts = []
        self.setFixedHeight(70)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setToolTip("Its own estimate of its chance to win, after each of its moves (its value network)")

    def set_points(self, pts):
        if pts != self.pts:
            self.pts = list(pts)
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(theme.FIELD)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0, 0, -1, -1), 6, 6)
        r = QRectF(8, 18, self.width() - 16, self.height() - 24)
        p.setFont(font(10))
        p.setPen(theme.MUTED)
        p.drawText(QRectF(8, 2, r.width(), 14), Qt.AlignLeft | Qt.AlignVCenter, "its win estimate this game")
        p.setPen(QPen(theme.GRID, 1, Qt.DashLine))
        mid = r.top() + r.height() / 2
        p.drawLine(QPointF(r.left(), mid), QPointF(r.right(), mid))
        if not self.pts:
            p.end()
            return
        n = len(self.pts)
        sx = lambda i: r.left() + (i / max(1, n - 1)) * r.width()          # noqa: E731
        sy = lambda w: r.bottom() - w * r.height()                         # noqa: E731
        path = QPainterPath()
        for i, w in enumerate(self.pts):
            pt = QPointF(sx(i), sy(w))
            path.moveTo(pt) if i == 0 else path.lineTo(pt)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(theme.ACCENT, 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(path)
        last = self.pts[-1]
        p.setPen(QPen(theme.FIELD, 2))
        p.setBrush(theme.GOOD if last >= 0.5 else theme.BAD)
        p.drawEllipse(QPointF(sx(n - 1), sy(last)), 4, 4)
        p.setPen(theme.INK2)
        p.setFont(font(10, True))
        p.drawText(QRectF(8, 2, r.width(), 14), Qt.AlignRight | Qt.AlignVCenter, pct(last))
        p.end()


class BotInsight(Section):
    def __init__(self, page):
        super().__init__("Bot insight", help_html=INSIGHT_HELP, help_tip="What the bot insight shows")
        self.page = page
        self.win = page.win
        self.bot_id = None
        self._meta = None
        self._prog = {}
        self._t_meta = 0.0
        self._html = (None, None, None)

        self.head = QLabel()
        self.graph = WinGraph()
        self.thought = QLabel()
        self.learn = QLabel()
        for lab in (self.head, self.thought, self.learn):
            lab.setTextFormat(Qt.RichText)
            lab.setWordWrap(True)
            lab.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.thought.setToolTip(
            "Instinct: how much its policy network likes the move at a glance.\n"
            "Win: its value network's estimate of the position after the move.")
        learn_title = QLabel("Learning from this game")
        learn_title.setProperty("role", "section")
        self.btn_enable = QPushButton("Learn from my games")
        self.btn_enable.setToolTip("Turn on \"Learn from my games\" for this bot (and use 20% of each "
                                   "training batch for your games)")
        self.btn_mix = QPushButton("Use 20% my games")
        self.btn_mix.setToolTip("Make your games 20% of every training batch")
        self.btn_train = QPushButton("Train now")
        self.btn_open = QPushButton("Training page")
        # two rows: the settings fixes, then the training actions (one row cut the labels off)
        fixes, actions = QHBoxLayout(), QHBoxLayout()
        for row, bs in ((fixes, (self.btn_enable, self.btn_mix)), (actions, (self.btn_train, self.btn_open))):
            row.setSpacing(6)
            for b in bs:
                b.setFocusPolicy(Qt.NoFocus)
                row.addWidget(b)
            row.addStretch(1)
        self.btn_enable.clicked.connect(self.enable_learning)
        self.btn_mix.clicked.connect(self.set_mix)
        self.btn_train.clicked.connect(self.train_now)
        self.btn_open.clicked.connect(self.open_training)

        lay = QVBoxLayout(self)
        lay.setSpacing(6)
        lay.addWidget(self.head)
        lay.addWidget(self.graph)
        lay.addWidget(self.thought)
        lay.addWidget(learn_title)
        lay.addWidget(self.learn)
        lay.addLayout(fixes)
        lay.addLayout(actions)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

    # ------------------------------------------------------------------ data
    def _refresh_meta(self, force=False):
        now = time.monotonic()
        if force or now - self._t_meta > 1.0 or self._meta is None or self._meta.get("id") != self.bot_id:
            self._t_meta = now
            self._meta = self.win.store.load_meta(self.bot_id) if self.bot_id else None
            self._prog = self.win.manager.status(self.bot_id) if self.bot_id else {}

    def refresh(self, s):
        """Called a few times a second by the play page."""
        idx = s.bot_seat() if s is not None else None
        if idx is None:
            self.bot_id = None
            self.setVisible(False)
            return
        self.setVisible(True)
        agent = s.ctrl[idx].agent
        self.bot_id = agent.bot_id
        self._refresh_meta()
        meta = self._meta or {}
        hist = s.win_hist[idx]
        self.graph.set_points([w for _, _, w in hist])
        head = self._head_html(agent, meta, hist)
        thought = self._thought_html(s.analysis[idx])
        learn, buttons, tip = self._learn_html(s, idx, meta, self._prog)
        if (head, thought, learn) != self._html:
            self._html = (head, thought, learn)
            self.head.setText(head)
            self.thought.setText(thought)
            self.thought.setVisible(bool(thought))
            self.learn.setText(learn)
        self.learn.setToolTip(tip)
        for b, key in ((self.btn_enable, "enable"), (self.btn_mix, "mix"), (self.btn_train, "train"),
                       (self.btn_open, "open")):
            b.setVisible(key in buttons)
        self.btn_train.setText("Resume training" if self._prog.get("status") in ("paused", "pausing") else "Train now")

    # ------------------------------------------------------------------ text
    def _head_html(self, agent, meta, hist):
        name = meta.get("name", agent.name)
        v = getattr(agent, "version", meta.get("best", 0))
        newest = meta.get("best", v)
        line = f"<b>{name}</b> v{v} &nbsp;<span style='color:{MUTED}'>rating {meta.get('rating', 0):.0f}</span>"
        if newest != v:
            line += "<br>" + theme.span(f"v{newest} is ready: the next game uses it", theme.WARN)
        if hist:
            w = hist[-1][2]
            col = theme.GOOD_HEX if w >= 0.5 else theme.BAD_HEX
            line += f"<br>Win estimate <b style='color:{col}'>{pct(w)}</b>" + self._swing(hist)
        else:
            line += "<br>" + theme.span("Waiting for its first move", theme.INK2)
        return line

    @staticmethod
    def _swing(hist):
        if len(hist) < 2:
            return ""
        d = hist[-1][2] - hist[-2][2]
        if abs(d) < 0.08:
            return ""
        arrow, col = ("▲", theme.GOOD) if d > 0 else ("▼", theme.BAD)
        return " " + theme.span(f"{arrow} {abs(d) * 100:.0f} pts since its last move", col)

    @staticmethod
    def _thought_html(d):
        if d is None or not d.extra.get("cands"):
            return ""
        depth = d.extra.get("depth", 1)
        if "futures" in d.extra:
            rows = [f"<b>Options it weighed</b> <span style='color:{MUTED}'>(search facts over "
                    f"{d.extra['futures']} random futures)</span>"]
        else:
            rows = [f"<b>Options it weighed</b> <span style='color:{MUTED}'>(looked {depth} "
                    f"move{'s' if depth > 1 else ''} ahead)</span>"]
        for c in d.extra["cands"]:
            chosen = c["move"] == d.move
            mark = "&#9654; " if chosen else "&nbsp;&nbsp;&nbsp;&nbsp;"
            fire = f", pops a {c['chain']}-chain" if c.get("chain", 0) >= 2 else (", pops" if c.get("chain") else "")
            fact = f" &middot; {c['fact']}" if c.get("fact") else ""
            text = f"{mark}{c.get('words') or move_words(c['move'])}{fire}<br>&nbsp;&nbsp;&nbsp;&nbsp;" \
                   f"<span style='color:{MUTED}'>instinct {pct(c['prior'])} &middot; win {pct(c['win'])}{fact}</span>"
            rows.append(f"<b>{text}</b>" if chosen else text)
        top = max(d.extra["cands"], key=lambda c: c["prior"])
        mine = next((c for c in d.extra["cands"] if c["move"] == d.move), None)
        if mine is not None and top["prior"] > mine["prior"] + 0.05:
            what = "Win estimate" if "futures" in d.extra else "Lookahead"
            rows.append(theme.span(f"{what} overruled its instinct ({pct(top['prior'])} for "
                                   f"{top.get('words') or move_words(top['move'])})", theme.WARN))
        return "<br>".join(rows)

    def _learn_html(self, s, idx, meta, prog):
        """(status lines, buttons to show, tooltip with the explanation)."""
        st = meta.get("settings", {})
        buttons = set()
        lines = []
        over = s.match.over
        if s.human is None:
            lines.append(theme.span("Not learning: no human in this game", theme.INK2))
            tip = "It learns only from games with you in them; its practice comes from self-play training."
        elif not self.page.settings["save_replays"]:
            lines.append(theme.span("Not learning: game recording is off in Settings", theme.WARN))
            tip = "Turn on \"Record every game as a replay\" in Settings so games can be learned from."
        elif not st.get("learn_user"):
            lines.append(theme.span("Not learning: \"My games\" is off for this bot", theme.WARN))
            tip = "Turn on learning from your games (the button below also sets your games' share to 20%)."
            buttons.add("enable")
        else:
            n_you, n_bot = s.moves_by(s.human), s.moves_by(idx)
            if over and s.match.winner in (0, 1):
                lost = s.match.winner != idx
                result = theme.span("lost: rates them lower", theme.BAD) if lost else \
                    theme.span("won: rates them higher", theme.GOOD)
            else:
                result = theme.span("judged by the result", theme.INK2)
            lines.append(("Saved. " if over else "") +
                         f"Teaches it your <b>{n_you}</b> move{'s' if n_you != 1 else ''} (to copy) "
                         f"and its <b>{n_bot}</b> ({result})")
            mix = float(st.get("user_mix", 0.0))
            if mix <= 0.0:
                lines.append(theme.span("My games share is 0%: your games are hardly used", theme.WARN))
                buttons.add("mix")
            else:
                lines.append(theme.span(f"Your games: {mix * 100:.0f}% of each training batch", theme.INK2))
            tip = ("Next time it trains, your moves become examples to copy and its own moves are judged by\n"
                   "who won. 10-30% for your games' share is a good range.")
        status = prog.get("status", "idle")
        if prog.get("alive") and status not in ("paused", "pausing"):
            stage = prog.get("stage", "")
            lines.append(theme.span("Training running", theme.GOOD) + " " + theme.span(f"({stage})", theme.INK2))
            tip += "\nWhile training runs, finished games are picked up within a round."
        else:
            if status in ("paused", "pausing"):
                lines.append(theme.span("Training paused", theme.WARN))
            else:
                lines.append(theme.span("Training not running: nothing is learned until it starts", theme.INK2))
            buttons.add("train")
        buttons.add("open")
        return "<br>".join(lines), buttons, tip

    # ------------------------------------------------------------------ actions
    def _update_settings(self, **vals):
        if not self.bot_id:
            return
        self.win.store.update_meta(self.bot_id, lambda m: m["settings"].update(vals))
        self._refresh_meta(force=True)
        self.page.view.setFocus()

    def enable_learning(self):
        st = (self._meta or {}).get("settings", {})
        self._update_settings(learn_user=True, user_mix=max(0.2, float(st.get("user_mix", 0.0))))

    def set_mix(self):
        self._update_settings(user_mix=0.2)

    def train_now(self):
        if not self.bot_id:
            return
        m = self.win.manager
        if m.is_paused(self.bot_id):
            m.resume(self.bot_id)
        else:
            m.start(self.bot_id)
        self.win.remember_training()
        self._refresh_meta(force=True)
        self.page.view.setFocus()

    def open_training(self):
        if self.bot_id:
            self.win.open_bot(self.bot_id)
