"""Bot management and training screen: create/select bots, run training, monitor it, and see versions,
ratings and learning curves."""
from __future__ import annotations

import math
import re
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QRectF, QPointF
from PySide6.QtGui import QPainter, QPen, QPainterPath, QColor
from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QListWidget, QListWidgetItem, QPushButton, QLabel,
                               QProgressBar, QSpinBox, QCheckBox, QSlider, QComboBox, QTableWidget, QTableWidgetItem,
                               QInputDialog, QMessageBox, QFileDialog, QDialog, QLineEdit, QDialogButtonBox,
                               QFormLayout, QAbstractItemView, QHeaderView, QScrollArea, QFrame)

from ..ai.search import PRESETS, PRESET_ORDER, SCALE
from ..tetris.search import PRESETS as TPRESETS, PRESET_ORDER as TPRESET_ORDER, SCALE as TSCALE
from ..nn import HAVE_TORCH
from ..paths import replays_dir
from ..replay import list_replays
from . import theme
from .board import font
from .widgets import Section, ElideLabel, StatTile, FlowGrid, BarRow

try:
    from ..nn.train import DEFAULT_OPTS as TRAIN_OPTS, HARASSERS
except Exception:            # no PyTorch: training is unavailable, the explanation uses the defaults below
    TRAIN_OPTS = {}
    HARASSERS = ("rush", "rush3", "aggressive")

STATUS_TEXT = {"training": "Training", "paused": "Paused", "pausing": "Pausing...", "idle": "Idle",
               "stopped": "Stopped", "interrupted": "Interrupted", "error": "Error", "": "Idle"}
STATUS_TIP = {"stopped": "Stopped; a checkpoint was saved, so Resume continues where it left off.",
              "interrupted": "The app (or the training process) closed mid-run; the checkpoint is kept, so "
                             "Resume continues where it left off."}
STATUS_COLOR = {"training": theme.GOOD, "paused": theme.WARN, "pausing": theme.WARN, "interrupted": theme.WARN,
                "error": theme.BAD}
STALE_SECONDS = 180          # a running trainer that has not reported for this long is flagged

MUTED = theme.INK2_HEX


def _opt(key, default):
    return TRAIN_OPTS.get(key, default)


# key -> (title, value format, y_min, y_max, better (+1 higher, -1 lower, 0 neither), reference line,
#         always shown, explanation)
CHARTS = {
    "rating": ("Rating", "{:.0f}", None, None, +1, None, True,
               "Strength against search-AI presets with fixed ratings (Beginner 500, Easy 800, Normal 950, "
               "Hard 1490, Strong 1630). Measured each time a new version is made."),
    "ladder": ("Ladder vs earlier versions", "{:.0f}", None, None, +1, None, False,
               "Each new version adds the margin by which it beat the previous one, so this keeps climbing as "
               "long as versions keep improving on each other (it is not comparable between bots)."),
    "sp_win": ("Wins vs others", "{:.0%}", 0.0, 1.0, +1, 0.5, True,
               "Share of practice games won against past versions and search AIs (games against itself and "
               "against harassers are not counted)."),
    "harass_win": ("Wins vs harassers", "{:.0%}", 0.0, 1.0, +1, 0.5, True,
                   "Share of practice games won against harassers: opponents that fire small chains early and "
                   "often. Rising means it is learning to defend against quick attacks."),
    "eval_wr": ("Test vs current version", "{:.0%}", 0.0, 1.0, +1, 0.5, True,
                "The trainee's score in the latest test against the current version, on identical piece "
                "sequences. It becomes a new version only when this is clearly above 50%."),
    "chain": ("Best chain per game", "{:.1f}", 0.0, None, +1, None, True,
              "Average of the biggest chain it fired in each practice game."),
    "length": ("Moves per game", "{:.0f}", 0.0, None, 0, None, False,
               "Average number of pieces placed (both players) in a practice game. Longer games usually mean "
               "bigger chains are being built before anyone fires."),
    "loss_p": ("Policy loss", "{:.2f}", None, None, -1, None, True,
               "How far its instinct (policy) is from its training targets. Lower means it has absorbed more "
               "of what its targets teach; it never reaches 0."),
    "loss_v": ("Value loss", "{:.2f}", 0.0, None, -1, None, True,
               "How wrong its win estimates (value) are on training positions. Lower is better calibrated."),
    "value_acc": ("Value sign accuracy", "{:.0%}", None, 1.0, +1, 0.5, False,
                  "Share of training positions with a clear outcome where its win estimate points the right way "
                  "(above 50% for a win, below for a loss). 50% is guessing."),
    "entropy": ("Policy entropy", "{:.2f}", 0.0, None, 0, None, False,
                "How spread out its instinct is over the legal moves, in nats. It falls as the policy becomes "
                "decisive; a collapse to near 0 early on can mean it stopped exploring."),
    "grad_norm": ("Gradient norm", "{:.2f}", 0.0, None, 0, None, False,
                  "Average size of the weight updates before clipping (clipped at 2). Spikes that stay high point "
                  "to unstable training."),
    "gps": ("Games per second", "{:.2f}", 0.0, None, +1, None, False,
            "Speed of the practice rounds. A sudden drop with nothing else running can mean the GPU fell back "
            "to the CPU."),
    "app": ("Attack per piece", "{:.2f}", 0.0, None, +1, None, False,
            "Tetris bots: lines of attack it sent per piece placed in practice games (search AIs reach 0.5-0.75)."),
    "pvt_win": ("Wins vs Puyo AIs", "{:.0%}", 0.0, 1.0, +1, 0.5, False,
                "Tetris bots: share of practice games won against Puyo search AIs."),
    "search_flip": ("Moves changed by deep search", "{:.0%}", 0.0, 1.0, 0, None, False,
                    "Share of the deeply searched positions where the deeper search picked a different move "
                    "than its quick look. It falls as the instinct learns what the search finds."),
}

CHART_WINDOWS = (("All games", 0), ("Last 10,000 games", 10_000), ("Last 2,000 games", 2_000),
                 ("Last 500 games", 500))

OPP_NAMES = {"best": "Current version", "old": "Earlier versions", "planner": "Planner (teacher)",
             "rush": "Rush", "rush3": "Rush 3"}
OPP_ORDER = ["best", "old", "planner"] + PRESET_ORDER + ["rush", "rush3"]


def level_label(scale, key):
    """'Strong (9.7)': a named level with the difficulty it stands at on the Play page."""
    label = scale.presets[key].label if key in scale.presets else key
    return f"{label} ({scale.number(key):g})" if key in scale.ladder else label


def opp_label(key):
    kind, _, arg = key.partition(":")
    if kind == "tsearch":
        return f"Tetris AI {level_label(TSCALE, arg)}"
    if kind == "search":
        return f"Puyo AI {level_label(SCALE, arg)}"
    name = OPP_NAMES.get(key) or (level_label(SCALE, key) if key in PRESETS else key.capitalize())
    return name + (" (harasser)" if key in HARASSERS else "")


def preset_label(key):
    """Label of a rating opponent: Puyo presets by key, Tetris levels as 't:<key>'."""
    if key.startswith("t:"):
        k = key[2:]
        return f"Tetris {level_label(TSCALE, k)}" if k in TPRESETS else key
    return level_label(SCALE, key)


def preset_order(keys):
    order = PRESET_ORDER + [f"t:{k}" for k in TPRESET_ORDER]
    return [k for k in order if k in keys] + [k for k in keys if k not in order]


def fmt_dur(s):
    """12s, 4m 05s, 1h 20m, 2d 3h."""
    if s is None or s < 0 or not math.isfinite(s):
        return "-"
    s = int(s)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    if s < 86400:
        return f"{s // 3600}h {s % 3600 // 60:02d}m"
    return f"{s // 86400}d {s % 86400 // 3600}h"


def pct(x):
    return "-" if x is None else f"{x * 100:.0f}%"


# ---------------------------------------------------------------------------------------- explanations
def _stage_step(stage: str) -> int:
    """Which step of the explanation the trainer is on (0 = none)."""
    s = (stage or "").lower()
    if s.startswith(("bootstrap", "imitation", "reading your replays")):
        return 1
    if s.startswith(("self-play", "learning from self-play")):
        return 2
    if s.startswith("evaluation"):
        return 3
    if s.startswith(("rating games", "promoted")):
        return 4
    return 0


def tetris_pipeline_steps(meta, prog, n_replays):
    """The training explanation for a falling-block (Tetris) bot."""
    from ..tetris.train import DEFAULT_OPTS as TO
    st = meta["settings"]
    alive = prog.get("alive") and prog.get("status") not in ("paused", "pausing")
    now = _stage_step(prog.get("stage", "")) if alive else 0
    exp_n, usr_n = int(prog.get("expert_samples", 0) or 0), int(prog.get("user_samples", 0) or 0)
    teacher = st.get("teacher", "strong")
    tl = TPRESETS[teacher].label if teacher in TPRESETS else teacher
    s1 = "It copies the placements of its teachers to get a sensible style before practising."
    if st["learn_search"]:
        s1 += (f"<br>From the search AI: {exp_n:,} positions." if exp_n else
               f"<br>From the search AI: {TO['bootstrap_games']} games of the Tetris AI ({tl}) against Tetris and "
               f"Puyo opponents are recorded first.")
    if st["learn_user"]:
        s1 += (f"<br>From you: {n_replays} saved replays" + (f", {usr_n:,} placements read" if usr_n else "")
               + ". Your Tetris placements are copied.")
    s2 = (f"It plays rounds of {TO['games_per_cycle']} games: {TO['mirror_frac'] * 100:.0f}% against itself, "
          f"{float(st.get('pvt_share', 0.25)) * 100:.0f}% against Puyo search AIs, and the rest against its current "
          f"version and Tetris search AIs. Every game's result trains its win estimate; its instinct learns the "
          f"placements its win estimate rates highest, and on {TO['teacher_frac'] * 100:.0f}% of the positions it "
          f"reaches the teacher shows it its own placement.")
    if prog.get("sp_win") is not None:
        s2 += (f"<br>Last round: won {pct(prog.get('sp_win'))} against Tetris opponents, "
               f"{pct(prog.get('pvt_win'))} against Puyo AIs; {prog.get('app') or 0:.2f} attack per piece.")
    s3 = (f"Every {TO['eval_every']} rounds the trainee plays the current version on identical piece sequences "
          f"({TO['eval_games']} games). It becomes a new version only with at least {TO['gate'] * 100:.0f}%.")
    if prog.get("eval_wr") is not None and prog.get("eval_n"):
        s3 += f"<br>Last test: the trainee scored {pct(prog['eval_wr'])} over {prog['eval_n']} games."
    s4 = (f"Each new version plays the Tetris AI levels (Easy, Normal, Hard, Strong); those results give its "
          f"rating (now {meta.get('rating', 0):.0f}).")
    intro = ("A Tetris bot scores every placement it can make (with and without hold): the rules simulate each "
             "one, and the network sees the board it leaves, the queue, back-to-back, combo, the garbage on its "
             "way, the opponent, and facts about the placement (lines, T-spin, attack, holes, T-slots and the "
             "search AI's evaluation). It learns an <b>instinct</b> for the right placement and a <b>win "
             "estimate</b>, and plays the placement that combines them best.")
    steps = [(1, "Learn from examples", "Examples", st["learn_search"] or st["learn_user"], s1),
             (2, "Practice", "Practice", st["selfplay"], s2),
             (3, "Test against the current version", "Test", st["selfplay"], s3),
             (4, "Measure the rating", "Rating", True, s4)]
    return intro, steps, now


def pipeline_steps(meta, prog, n_replays):
    """(intro, [(number, title, short title, enabled, body)], step running now) for this bot's training."""
    if meta.get("game") == "tetris":
        return tetris_pipeline_steps(meta, prog, n_replays)
    o = {**dict(games_per_cycle=64, mirror_frac=0.35, harass_frac=0.2, search_frac=0.3, search_depth=3,
                eval_every=4, eval_games=64, eval_max_games=256, bootstrap_games=600, teacher_frac=0.2),
         **TRAIN_OPTS}
    st = meta["settings"]
    alive = prog.get("alive") and prog.get("status") not in ("paused", "pausing")
    now = _stage_step(prog.get("stage", "")) if alive else 0

    exp_n, usr_n = int(prog.get("expert_samples", 0) or 0), int(prog.get("user_samples", 0) or 0)
    teach = []
    facts = int(meta.get("arch", {}).get("feat", 1)) >= 2
    if st["learn_search"] and facts:
        teach.append(f"<br>From the search AI: {exp_n:,} positions." if exp_n else
                     f"<br>From the search AI: {o['bootstrap_games']} games of its teacher (Strong's judgement on "
                     f"an efficiency-aware search) against itself, Strong, Hard and harassers are recorded first.")
    elif st["learn_search"]:
        teach.append(f"<br>From the search AI: {exp_n:,} positions." if exp_n else
                     f"<br>From the search AI: {o['bootstrap_games']} games between Hard search AIs are recorded "
                     f"first.")
    if st["learn_user"]:
        teach.append(f"<br>From you: {n_replays} saved replays" + (f", {usr_n:,} positions read" if usr_n else "")
                     + ". Your moves are copied; in games against you, its own moves are judged by who won.")
    s1 = "It copies the moves of its teachers to get a sensible style before practising." + "".join(teach)
    if facts:
        s1 += (" This only gives it a starting style: it does not keep the search AI's rules for when to build, "
               "fire or defend.")
    mix = float(st["user_mix"]) if st["learn_user"] else 0.0
    s2 = (f"It plays rounds of {o['games_per_cycle']} games: {o['mirror_frac'] * 100:.0f}% against itself, "
          f"{o['harass_frac'] * 100:.0f}% against harassers that fire small chains early, and the rest against "
          f"its past versions and search AIs (the ones that beat it are picked more often). ")
    if facts:
        s2 += ("Every game's result trains its win estimate; its estimates of the positions that followed "
               "smooth the signal, so a good move is credited even in a game lost later. Its instinct learns to "
               "prefer the moves its win estimate rates highest.")
    else:
        s2 += (f"On {o['search_frac'] * 100:.0f}% of its moves it looks {o['search_depth']} moves deeper into "
               f"random futures, and its instinct learns to prefer what that deeper look found. Every game's "
               f"result trains its win estimate.")
    if mix > 0:
        s2 += f" {mix * 100:.0f}% of every training batch comes from your games."
    if st["learn_search"] and meta.get("rating", 0) < 1500 and not facts:
        s2 += (f" While it is weaker than the search AI, the search AI also corrects "
               f"{o['teacher_frac'] * 100:.0f}% of its quick decisions.")
    if st["learn_search"] and facts and meta.get("rating", 0) < o.get("teacher_until", 1350):
        s2 += (f" Until its rating reaches {o.get('teacher_until', 1350):.0f}, its teacher also shows it the "
               f"move it would make in {o['teacher_frac'] * 100:.0f}% of the positions it reaches; after that it "
               f"learns from results alone.")
    if prog.get("sp_win") is not None or prog.get("search_flip") is not None:
        s2 += (f"<br>Last round: won {pct(prog.get('sp_win'))} vs others, {pct(prog.get('harass_win'))} vs "
               f"harassers; best chain {prog.get('chain', 0):.1f} on average"
               + (f"; deeper search changed {pct(prog.get('search_flip'))} of the moves it checked."
                  if prog.get("search_flip") is not None else "."))
    s3 = (f"Every {o['eval_every']} rounds the trainee plays the current version on identical piece sequences "
          f"({o['eval_games']}-{o['eval_max_games']} games, stopping once the result is clear). Only a clearly "
          f"stronger trainee becomes a new version, so versions do not change every round.")
    if prog.get("eval_wr") is not None and prog.get("eval_n"):
        s3 += f"<br>Last test: the trainee scored {pct(prog['eval_wr'])} over {prog['eval_n']} games."
    s4 = (f"Each new version plays the search-AI presets; those results give its rating "
          f"(now {meta.get('rating', 0):.0f}).")
    intro = ("The network learns two things: an <b>instinct</b> for which move looks right (its policy) and a "
             "<b>win estimate</b> for who is ahead (its value). When it plays, it combines both with a short "
             "lookahead.")
    if facts:
        intro = ("The network learns two things: an <b>instinct</b> for which move looks right (its policy) and a "
                 "<b>win estimate</b> for who is ahead (its value). For every move it can make, an exact search "
                 "first reports <b>facts</b>: the chain it fires now, the best chain it could fire with the pairs "
                 "it can see, how big a chain it can grow over random futures, how many blobs that chain wastes, "
                 "and what the opponent can fire. The network weighs those facts against the whole game and picks "
                 "the move with the best win estimate: when to build, fire, counter or harass is learned, not "
                 "ruled.")
    steps = [(1, "Learn from examples", "Examples", st["learn_search"] or st["learn_user"], s1),
             (2, "Practice", "Practice", st["selfplay"], s2),
             (3, "Test against the current version", "Test", st["selfplay"], s3),
             (4, "Measure the rating", "Rating", True, s4)]
    return intro, steps, now


def pipeline_html(meta, prog, n_replays) -> str:
    """The training pipeline in plain words, with the bot's settings and live numbers."""
    intro, steps, now = pipeline_steps(meta, prog, n_replays)
    out = [f"<p style='color:{MUTED}'>{intro}</p>"]
    for n, title, _short, on, body in steps:
        if not on:
            mark, col, title = "&#9675;", theme.MUTED_HEX, title + " (off)"
        elif n == now:
            mark, col, title = "&#9654;", theme.ACCENT_HEX, title + " (running now)"
        else:
            mark, col = "&#9679;", theme.INK_HEX
        out.append(f"<p style='margin:10px 0 0 0'><span style='color:{col}'>{mark} <b>{n}. {title}</b></span><br>"
                   f"<span style='color:{MUTED if on else theme.MUTED_HEX}'>{body}</span></p>")
    return "".join(out)


SETUP_HELP = """
<p><b>Learn from: search AI.</b> Before practising, it records games of the search AI and copies its moves:
a sensible starting style. While it is weaker, the search AI also corrects some of its practice moves.</p>
<p><b>Learn from: my games.</b> Learn from saved games you played (live play and saved replays): your moves
become examples to copy, and in games against this bot its own moves are judged by who won. New games are
picked up while training runs. Needs "Record every game as a replay" in Settings.</p>
<p><b>Keep my opening style.</b> Keep copying your first 12 moves of a game during practice, so it opens your
way.</p>
<p><b>Practice: self-play.</b> The main training: play many games and learn from them (see the Training
section's help).</p>
<p><b>Practice: search-AI opponents.</b> Include search-AI presets and harassers (quick small chains) among the
practice opponents.</p>
<p><b>Budget.</b> How many practice games this run plays before it stops. A stopped or interrupted run resumes
with what is left.</p>
<p><b>My games share.</b> Share of every training batch taken from your games. At 0% your games are hardly used;
10-30% is a good range.</p>
<p><b>When playing.</b> How far it looks ahead (or over how many random futures its search facts are averaged)
when it plays a game. It does not change training.</p>
"""

STRENGTH_HELP = """
<p><b>Rating</b> is anchored to the search-AI presets (Beginner 500, Easy 800, Normal 950, Hard 1490,
Strong 1630): each new version plays them, and its win rates give the rating. Stronger presets are only tried
once it wins at least half of its games against the one below.</p>
<p><b>Ladder</b> adds up the margins by which each version beat the one before. It shows steady progress
between versions, but is not comparable between bots.</p>
<p><b>vs search AI</b> bars show the latest version's win rate against each preset (games in brackets). The
tick marks 50%.</p>
<p><b>vs you</b> counts the games it played against you on the Play page.</p>
"""

OPP_HELP = """
<p>Its recent practice score against each opponent (a win counts 1, a draw 1/2), smoothed over the last
games against that opponent. Opponents it scores low against are picked more often, so weak spots get more
practice.</p>
<p>The tick marks 50%. <b>Current version</b> is the version the trainee is trying to beat; harassers fire small
chains early and often.</p>
"""

VERSIONS_HELP = """
<p>A new version is saved each time the trainee clearly beats the current one in a test on identical piece
sequences. The current version is the one that plays on the Play page.</p>
<p><b>Roll back</b> makes the selected version current; training continues from it and later versions are
kept. <b>Reset</b> starts over from an untrained network; old versions stay available for rollback.</p>
"""


def curves_help():
    parts = ["<p>One point per practice round. The thin faint line is the raw value, the bold line a running "
             "average. Dashed green lines mark new versions; a dashed grey line marks 50% where that is the "
             "break-even point. The arrow at the top right compares the latest rounds with the rounds before "
             "(green when that is the good direction). Hover a chart to read any point.</p>"]
    for title, _f, _a, _b, _g, _r, _s, tip in CHARTS.values():
        parts.append(f"<p><b>{title}.</b> {tip}</p>")
    return "".join(parts)


# ---------------------------------------------------------------------------------------- chart
def nice_ticks(lo, hi, n=4):
    """Round tick values covering [lo, hi]: (ticks, step, decimals of the step)."""
    span = hi - lo
    if span <= 0 or not math.isfinite(span):
        return [lo], 1.0, 0
    raw = span / max(1, n - 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = mag
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if step >= raw * 0.999:
            break
    dec = max(0, -int(math.floor(math.log10(step) + 1e-9))) + (1 if abs(step / mag - 2.5) < 1e-6 else 0)
    first = math.ceil(lo / step - 1e-9) * step
    ticks = []
    v = first
    while v <= hi + step * 1e-6 and len(ticks) < 12:
        ticks.append(v)
        v += step
    return ticks, step, dec


class Chart(QWidget):
    """One measure over training games: raw values faint, a running average bold, version marks,
    a recessive grid, a trend arrow and a hover readout."""

    def __init__(self, title, fmt="{:.2f}", y_min=None, y_max=None, better=0, ref=None):
        super().__init__()
        self.title = title
        self.fmt = fmt
        self.y_min = y_min
        self.y_max = y_max
        self.better = better
        self.ref = ref
        self.xs, self.ys, self.sm, self.marks = [], [], [], []
        self.hover = None
        self.setMinimumSize(200, 150)
        self.setMouseTracking(True)

    def set_data(self, xs, ys, marks=()):
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None and math.isfinite(y)]
        self.xs = [p[0] for p in pts]
        self.ys = [p[1] for p in pts]
        n = len(self.ys)
        k = max(1, round(n / 12)) if n > 12 else 1
        if k > 1:
            a, s, self.sm = 2.0 / (k + 1), self.ys[0], []
            for y in self.ys:
                s = a * y + (1 - a) * s
                self.sm.append(s)
        else:
            self.sm = list(self.ys)
        self.marks = list(marks)
        self.update()

    def has_data(self):
        return bool(self.ys)

    def _value(self, v):
        return self.fmt.format(v)

    def _trend(self):
        """(text, colour) comparing the latest rounds with the ones before, or None."""
        n = len(self.ys)
        k = max(2, min(8, n // 4))
        if n < 2 * k:
            return None
        recent = sum(self.ys[-k:]) / k
        before = sum(self.ys[-2 * k:-k]) / k
        d = recent - before
        if "%" in self.fmt:
            text = f"{abs(d) * 100:.0f} pts"
            tiny = abs(d) < 0.005
        else:
            m = re.search(r"\.(\d)f", self.fmt)
            dec = int(m.group(1)) if m else 0
            text = f"{abs(d):,.{dec}f}"
            tiny = abs(d) < 0.5 * 10 ** -dec
        if tiny:
            return "=", theme.INK2
        up = d > 0
        good = (up and self.better > 0) or (not up and self.better < 0)
        col = theme.INK2 if self.better == 0 else (theme.GOOD if good else theme.BAD)
        return ("▲ " if up else "▼ ") + text, col

    def _plot_rect(self):
        return QRectF(48, 32, self.width() - 60, self.height() - 56)

    def _range(self):
        lo = min(self.ys) if self.y_min is None else self.y_min
        hi = max(self.ys) if self.y_max is None else self.y_max
        if self.ref is not None and self.y_min is None:
            lo = min(lo, self.ref)
        if self.y_min is None or self.y_max is None:
            pad = (hi - lo) * 0.08 or max(abs(hi) * 0.1, 0.5 if "%" not in self.fmt else 0.05)
            if self.y_min is None:
                lo -= pad
            if self.y_max is None:
                hi += pad
        ticks, step, dec = nice_ticks(lo, hi)
        if self.y_min is None:
            lo = math.floor(lo / step + 1e-9) * step
        if self.y_max is None:
            hi = math.ceil(hi / step - 1e-9) * step
        ticks, step, dec = nice_ticks(lo, hi)
        x0, x1 = min(self.xs), max(self.xs)
        if x1 == x0:
            x1 = x0 + 1
        return x0, x1, lo, hi, ticks, dec

    def _tick_label(self, v, dec):
        if "%" in self.fmt:
            return f"{v * 100:.{max(0, dec - 2)}f}%"
        return f"{v:,.{dec}f}"

    def mouseMoveEvent(self, e):
        self.hover = e.position().x()
        self.update()

    def leaveEvent(self, _):
        self.hover = None
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(theme.FIELD)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0, 0, -1, -1), 8, 8)
        r = self._plot_rect()
        head = QRectF(12, 6, self.width() - 24, 20)
        if not self.ys:
            p.setPen(theme.INK)
            p.setFont(font(12, True))
            p.drawText(head, Qt.AlignLeft | Qt.AlignVCenter,
                       p.fontMetrics().elidedText(self.title, Qt.ElideRight, int(head.width())))
            p.setPen(theme.MUTED)
            p.setFont(font(11))
            p.drawText(r, Qt.AlignCenter, "no data yet")
            p.end()
            return
        x0, x1, lo, hi, ticks, dec = self._range()
        sx = lambda x: r.left() + (x - x0) / (x1 - x0) * r.width()          # noqa: E731
        sy = lambda y: r.bottom() - (min(hi, max(lo, y)) - lo) / (hi - lo) * r.height()   # noqa: E731
        p.setFont(font(10))
        for v in ticks:
            y = sy(v)
            p.setPen(QPen(theme.GRID, 1))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(theme.MUTED)
            p.drawText(QRectF(0, y - 8, 44, 16), Qt.AlignRight | Qt.AlignVCenter, self._tick_label(v, dec))
        if self.ref is not None and lo < self.ref < hi:
            p.setPen(QPen(theme.MUTED, 1, Qt.DashLine))
            p.drawLine(QPointF(r.left(), sy(self.ref)), QPointF(r.right(), sy(self.ref)))
        mark_col = QColor(theme.GOOD)
        mark_col.setAlphaF(0.45)
        for mx, _label in self.marks:
            if x0 < mx <= x1:
                p.setPen(QPen(mark_col, 1, Qt.DashLine))
                p.drawLine(QPointF(sx(mx), r.top()), QPointF(sx(mx), r.bottom()))
        p.setPen(theme.MUTED)
        p.drawText(QRectF(r.left(), r.bottom() + 4, 80, 16), Qt.AlignLeft, f"{int(x0):,}")
        p.drawText(QRectF(r.right() - 120, r.bottom() + 4, 120, 16), Qt.AlignRight, f"{int(x1):,} games")

        def line(vals, pen):
            path = QPainterPath()
            for i, (x, y) in enumerate(zip(self.xs, vals)):
                pt = QPointF(sx(x), sy(y))
                path.moveTo(pt) if i == 0 else path.lineTo(pt)
            p.setBrush(Qt.NoBrush)
            p.setPen(pen)
            p.drawPath(path)

        smoothed = self.sm is not self.ys and self.sm != self.ys
        if smoothed:
            faint = QColor(theme.ACCENT)
            faint.setAlphaF(0.35)
            line(self.ys, QPen(faint, 1.2))
        line(self.sm, QPen(theme.ACCENT, 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        if len(self.xs) == 1:
            p.setBrush(theme.ACCENT)
            p.drawEllipse(QPointF(sx(self.xs[0]), sy(self.ys[0])), 4, 4)
        # readout: hovered point, otherwise the latest value
        i = len(self.xs) - 1
        if self.hover is not None:
            i = min(range(len(self.xs)), key=lambda k: abs(sx(self.xs[k]) - self.hover))
            hx = sx(self.xs[i])
            p.setPen(QPen(theme.MUTED, 1, Qt.DashLine))
            p.drawLine(QPointF(hx, r.top()), QPointF(hx, r.bottom()))
        pt = QPointF(sx(self.xs[i]), sy(self.ys[i]))
        p.setPen(QPen(theme.FIELD, 2))
        p.setBrush(theme.ACCENT)
        p.drawEllipse(pt, 4.5, 4.5)
        # header: title at the left, value (and trend) at the right, never overlapping
        p.setFont(font(11, True))
        if self.hover is not None:
            parts = [(self._value(self.ys[i]), theme.INK), (f"  at {int(self.xs[i]):,} games", theme.INK2)]
        else:
            parts = [(self._value(self.ys[i]), theme.INK)]
            tr = self._trend()
            if tr:
                parts.append(("  " + tr[0], tr[1]))
        fm = p.fontMetrics()
        widths = [fm.horizontalAdvance(t) for t, _ in parts]
        x = head.right() - sum(widths)
        for (t, c), wdt in zip(parts, widths):
            p.setPen(c)
            p.drawText(QRectF(x, head.top(), wdt + 2, head.height()), Qt.AlignLeft | Qt.AlignVCenter, t)
            x += wdt
        p.setPen(theme.INK)
        p.setFont(font(12, True))
        room = int(head.width() - sum(widths) - 8)
        p.drawText(QRectF(head.left(), head.top(), max(0, room), head.height()), Qt.AlignLeft | Qt.AlignVCenter,
                   p.fontMetrics().elidedText(self.title, Qt.ElideRight, max(0, room)))
        p.end()


# ---------------------------------------------------------------------------------------- dialogs
class NewBotDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("New neural bot")
        self.setMinimumWidth(380)
        self.name = QLineEdit("My bot")
        self.size = QComboBox()
        for label, key, tip in (("Small", "small", "Fastest; learns quickly, lower ceiling."),
                                ("Medium (recommended)", "medium", "A good balance of speed and strength."),
                                ("Large", "large", "Strongest in the long run, slow to train.")):
            self.size.addItem(label, key)
            self.size.setItemData(self.size.count() - 1, tip, Qt.ToolTipRole)
        self.size.setCurrentIndex(1)
        self.size.setToolTip("Small: fastest, lower ceiling. Medium: recommended. Large: strongest in the long "
                             "run, slow to train.")
        self.name.setToolTip("The bot starts untrained. Choose what it learns from in Training setup, then "
                             "press Start training.")
        self.game = QComboBox()
        self.game.addItem("Puyo (chain puzzle)", "puyo")
        self.game.addItem("Tetris (falling blocks)", "tetris")
        self.game.setToolTip("What the bot plays. Either kind can play against Puyo and Tetris players.")
        self.teacher = QComboBox()
        for k in ("strong", "tspin", "tetris", "pc", "fourwide", "aggressive", "defensive", "openers", "max"):
            self.teacher.addItem(f"Tetris AI - {TPRESETS[k].label}", k)
            self.teacher.setItemData(self.teacher.count() - 1, TPRESETS[k].about, Qt.ToolTipRole)
        self.teacher.setToolTip("The search AI whose games a Tetris bot copies first: its style is where the bot "
                                "starts from.")
        self.teacher.setEnabled(False)
        self.game.currentIndexChanged.connect(lambda _: self.teacher.setEnabled(self.game.currentData() == "tetris"))
        form = QFormLayout(self)
        form.addRow("Name", self.name)
        form.addRow("Game", self.game)
        form.addRow("Network size", self.size)
        form.addRow("Teacher (Tetris)", self.teacher)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Create")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)


# ---------------------------------------------------------------------------------------- page
class BotsPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.store = win.store
        self.manager = win.manager
        self.bot_id = None
        self._metrics_sig = None
        self._loading = False
        self._replays = (0.0, 0)
        self._meta = None
        self._prog = {}

        # ---- list of bots
        self.list = QListWidget()
        self.list.setFixedWidth(theme.LIST_WIDTH)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setTextElideMode(Qt.ElideRight)
        self.btn_new = QPushButton("New bot...")
        self.btn_new.setProperty("primary", True)
        self.btn_import = QPushButton("Import...")
        self.btn_import.setToolTip("Add a bot from an exported .zip archive")
        left = QVBoxLayout()
        left.addWidget(self.list, 1)
        row = QHBoxLayout()
        row.addWidget(self.btn_new)
        row.addWidget(self.btn_import)
        left.addLayout(row)

        # ---- header
        self.title = ElideLabel("No bot selected")
        self.title.setProperty("role", "title")
        self.arch = QLabel("")
        self.arch.setProperty("role", "muted")
        self.btn_rename = QPushButton("Rename")
        self.btn_export = QPushButton("Export...")
        self.btn_export.setToolTip("Save this bot (all versions) as a .zip archive")
        self.btn_delete = QPushButton("Delete")
        head = QHBoxLayout()
        head.addWidget(self.title, 1)
        head.addWidget(self.arch)
        head.addSpacing(8)
        for b in (self.btn_rename, self.btn_export, self.btn_delete):
            head.addWidget(b)

        # ---- training: status, controls and live measures
        g_train = Section("Training", help_html=self._pipeline_help,
                          help_tip="How this bot learns (click for the full explanation with its current numbers)")
        self.status = QLabel("Idle")
        self.status.setTextFormat(Qt.RichText)
        self.btn_start = QPushButton("Start training")
        self.btn_start.setProperty("primary", True)
        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setToolTip("Pause after the current small unit of work (a checkpoint is saved)")
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setToolTip("Stop and save a checkpoint; Resume continues with what is left of the budget")
        self.stage = ElideLabel("")
        self.stage.setProperty("role", "muted")
        self.bar = QProgressBar()
        self.bar.setTextVisible(True)
        self.chips = []
        chip_row = QHBoxLayout()
        chip_row.setSpacing(6)
        for _ in range(4):
            c = QLabel()
            c.setProperty("role", "chip")
            self.chips.append(c)
            chip_row.addWidget(c)
        chip_row.addStretch(1)
        self.tiles = FlowGrid(min_w=126, row_h=60, spacing=8)
        self.t = {}
        for key, cap, tip in (
                ("run", "This run", "Practice games played in this run, out of its budget"),
                ("elapsed", "Elapsed", "Time since this run started (or resumed)"),
                ("eta", "Time left", "Estimated from the pace of the practice rounds so far in this run"),
                ("gps", "Games / s", "Speed of the latest practice round"),
                ("sps", "Steps / s", "Training steps (batches) per second in the latest learning phase"),
                ("cycle", "Round", "Practice rounds so far; the trainee is tested against the current version "
                                   "every few rounds"),
                ("buffer", "Memory", "Positions from recent practice games kept for training, and how full the "
                                     "memory is"),
                ("beat", "Last report", "Time since the trainer last reported. A running trainer that stays "
                                        "silent for minutes may be stuck.")):
            self.t[key] = self.tiles.add(StatTile(cap, tip))
        tl = QVBoxLayout(g_train)
        tl.setSpacing(8)
        r1 = QHBoxLayout()
        r1.addWidget(self.status)
        r1.addStretch(1)
        for b in (self.btn_start, self.btn_pause, self.btn_stop):
            b.setMinimumWidth(96)
            r1.addWidget(b)
        tl.addLayout(r1)
        tl.addWidget(self.bar)
        tl.addWidget(self.stage)
        tl.addLayout(chip_row)
        tl.addWidget(self.tiles)

        # ---- setup
        g_set = Section("Training setup", help_html=SETUP_HELP,
                        help_tip="What each training option does (click for details)")
        self.learn_search = QCheckBox("Search AI")
        self.learn_user = QCheckBox("My games")
        self.keep_open = QCheckBox("Keep my opening style")
        self.selfplay = QCheckBox("Self-play")
        self.search_opp = QCheckBox("Search-AI opponents")
        self.tetris_opp = QCheckBox("Tetris opponents")
        self.t_openers = QCheckBox("Play named openers")
        self.t_openers.setToolTip("Tetris bots: open with a named opener from the opening book (TKI, DT Cannon, PCO, MKO,\n"
                                  "Albatross...) when the first bag suits one, placing each piece where the opener puts it,\n"
                                  "then the network plays. The Play page's opener box overrides this for a seat.\n"
                                  "Off by default (with the earlier template openers the bots measured 43.8% and 47.7%\n"
                                  "against themselves without).")
        self.tetris_opp.setToolTip("Puyo bots: include Tetris search AIs among practice opponents (about 10% of the\n"
                                   "games) and in the first examples, so the bot learns to defend against\n"
                                   "fast, frequent small attacks.")
        self.budget = QSpinBox()
        self.budget.setRange(16, 5_000_000)
        self.budget.setSingleStep(500)
        self.budget.setGroupSeparatorShown(True)
        self.budget.setSuffix(" games")
        self.mix = QSlider(Qt.Horizontal)
        self.mix.setRange(0, 90)
        self.mix_label = QLabel()
        self.mix_label.setMinimumWidth(36)
        self.play_mode = QComboBox()
        self.play_mode.addItem("Fast", "fast")
        self.play_mode.addItem("Balanced", "balanced")
        self.play_mode.addItem("Strong", "strong")
        self.play_mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.play_mode.setMinimumContentsLength(10)
        self.teacher = QComboBox()
        for k in ("strong", "tspin", "tetris", "pc", "fourwide", "aggressive", "defensive", "openers", "max"):
            self.teacher.addItem(TPRESETS[k].label, k)
            self.teacher.setItemData(self.teacher.count() - 1, TPRESETS[k].about, Qt.ToolTipRole)
        self.teacher.setToolTip("Tetris bots: the search AI it copies in its first games and that corrects some\n"
                                "the facts it decides from. A change takes effect at the next Reset.")
        self.teacher.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.teacher.setMinimumContentsLength(10)
        self.learn_search.setToolTip("Before practising, copy the moves of recorded search-AI games:\n"
                                     "a sensible starting style.")
        self.learn_user.setToolTip("Learn from games you played (live play and saved replays).\n"
                                   "Your moves are copied; its own moves against you are judged by who won.")
        self.keep_open.setToolTip("Keep copying your first 12 moves of a game during practice,\n"
                                  "so it opens your way.")
        self.selfplay.setToolTip("The main training: play many games and learn from them.")
        self.search_opp.setToolTip("Include search-AI presets and harassers (quick small chains)\n"
                                   "among practice opponents.")
        self.budget.setToolTip("How many practice games this run plays before it stops.")
        self.mix.setToolTip("Share of every training batch taken from your games.\n"
                            "At 0% your games are hardly used; 10-30% is a good range.")
        self.mix_label.setToolTip(self.mix.toolTip())
        f = QFormLayout(g_set)
        f.setLabelAlignment(Qt.AlignLeft)
        f.setVerticalSpacing(8)
        learn_box = QVBoxLayout()
        learn_box.setSpacing(4)
        for w in (self.learn_search, self.learn_user, self.keep_open):
            learn_box.addWidget(w)
        practice_box = QVBoxLayout()
        practice_box.setSpacing(4)
        for w in (self.selfplay, self.search_opp, self.tetris_opp):
            practice_box.addWidget(w)
        mix_row = QHBoxLayout()
        mix_row.addWidget(self.mix, 1)
        mix_row.addWidget(self.mix_label)
        f.addRow("Learn from", learn_box)
        f.addRow("Practice", practice_box)
        f.addRow("Budget", self.budget)
        f.addRow("My games share", mix_row)
        f.addRow("When playing", self.play_mode)
        f.addRow("Teacher", self.teacher)
        f.addRow("Openers", self.t_openers)
        self.setup_form = f

        # ---- strength
        g_str = Section("Strength", help_html=STRENGTH_HELP, help_tip="What the strength numbers mean")
        self.s_tiles = FlowGrid(min_w=104, row_h=60, spacing=8)
        self.s = {}
        for key, cap, tip in (("rating", "Rating", CHARTS["rating"][7]),
                              ("ladder", "Ladder", CHARTS["ladder"][7]),
                              ("version", "Version", "The version that plays on the Play page"),
                              ("games", "Experience", "Practice games played and training steps taken, all runs")):
            self.s[key] = self.s_tiles.add(StatTile(cap, tip))
        self.vs_prev = QLabel("")
        self.vs_head = QLabel("vs search AI")
        self.vs_head.setProperty("role", "section")
        self.vs_bars = FlowGrid(min_w=200, row_h=20, spacing=3, max_cols=1)
        self.vs_user = QLabel("")
        self.vs_user.setToolTip("Pick this bot as an opponent on the Play page to play it.")
        self.data_line = QLabel("")
        self.data_line.setProperty("role", "muted")
        for lab in (self.vs_prev, self.vs_user, self.data_line):
            lab.setWordWrap(True)
            lab.setTextFormat(Qt.RichText)
        sl = QVBoxLayout(g_str)
        sl.setSpacing(6)
        sl.addWidget(self.s_tiles)
        sl.addWidget(self.vs_prev)
        sl.addWidget(self.vs_head)
        sl.addWidget(self.vs_bars)
        sl.addWidget(self.vs_user)
        sl.addWidget(self.data_line)
        sl.addStretch(1)

        # ---- learning curves
        g_cur = Section("Learning curves", help_html=curves_help, help_tip="What each chart measures")
        self.span_combo = QComboBox()
        for label, n in CHART_WINDOWS:
            self.span_combo.addItem(label, n)
        self.span_combo.setToolTip("How much of the training history the charts show")
        self.curve_note = QLabel("")
        self.curve_note.setProperty("role", "muted")
        self.chart_grid = FlowGrid(min_w=230, row_h=170, spacing=10)
        self.charts = {}
        for key, (title, fmt, lo, hi, better, ref, _always, tip) in CHARTS.items():
            c = Chart(title, fmt, lo, hi, better, ref)
            c.setToolTip(tip)
            self.charts[key] = self.chart_grid.add(c)
        cv = QVBoxLayout(g_cur)
        cr = QHBoxLayout()
        cr.addWidget(QLabel("Show"))
        cr.addWidget(self.span_combo)
        cr.addSpacing(12)
        cr.addWidget(self.curve_note, 1)
        cv.addLayout(cr)
        cv.addWidget(self.chart_grid)

        # ---- practice opponents
        g_opp = Section("Practice opponents", help_html=OPP_HELP, help_tip="What the opponent scores mean")
        self.opp_grid = FlowGrid(min_w=280, row_h=20, spacing=4, hspacing=32)
        self.opp_rows = {}
        self.opp_empty = QLabel("No practice games yet")
        self.opp_empty.setProperty("role", "muted")
        ol = QVBoxLayout(g_opp)
        ol.addWidget(self.opp_empty)
        ol.addWidget(self.opp_grid)
        self.g_opp = g_opp

        # ---- versions
        g_ver = Section("Versions", help_html=VERSIONS_HELP, help_tip="How versions are made and rolled back")
        self.versions = QTableWidget(0, 5)
        self.versions.setHorizontalHeaderLabels(["Version", "Created", "Games", "Rating", "Note"])
        self.versions.verticalHeader().setVisible(False)
        self.versions.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.versions.setSelectionMode(QAbstractItemView.SingleSelection)
        self.versions.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.versions.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.versions.setMinimumHeight(140)
        self.btn_rollback = QPushButton("Roll back to selected")
        self.btn_rollback.setToolTip("Make the selected version current; training continues from it")
        self.btn_reset = QPushButton("Reset...")
        self.btn_reset.setToolTip("Start over from an untrained network (old versions stay for rollback)")
        vr = QHBoxLayout()
        vr.addWidget(self.btn_rollback)
        vr.addWidget(self.btn_reset)
        vr.addStretch(1)
        vl = QVBoxLayout(g_ver)
        vl.addWidget(self.versions)
        vl.addLayout(vr)

        # ---- page
        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(0, 0, 10, 10)
        bl.setSpacing(6)
        bl.addLayout(head)
        if not HAVE_TORCH:
            warn = QLabel("PyTorch is not available: neural bots cannot be trained.")
            warn.setToolTip("Existing bots play with the search AI as a stand-in until PyTorch is installed.")
            warn.setStyleSheet(f"color:{theme.WARN_HEX}")
            bl.addWidget(warn)
        bl.addWidget(g_train)
        mid = QHBoxLayout()
        mid.setSpacing(10)
        mid.addWidget(g_set, 1)
        mid.addWidget(g_str, 1)
        bl.addLayout(mid)
        bl.addWidget(g_cur)
        bl.addWidget(g_opp)
        bl.addWidget(g_ver)
        bl.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        self.body = body

        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 8, 0, 0)
        lay.setSpacing(10)
        lay.addLayout(left)
        lay.addWidget(scroll, 1)

        self.list.currentItemChanged.connect(self.on_select)
        self.btn_new.clicked.connect(self.new_bot)
        self.btn_import.clicked.connect(self.import_bot)
        self.btn_rename.clicked.connect(self.rename_bot)
        self.btn_export.clicked.connect(self.export_bot)
        self.btn_delete.clicked.connect(self.delete_bot)
        self.btn_start.clicked.connect(self.start_training)
        self.btn_pause.clicked.connect(self.pause_training)
        self.btn_stop.clicked.connect(self.stop_training)
        self.btn_rollback.clicked.connect(self.rollback)
        self.btn_reset.clicked.connect(self.reset_bot)
        for w in (self.learn_user, self.learn_search, self.selfplay, self.search_opp, self.keep_open, self.tetris_opp,
                  self.t_openers):
            w.toggled.connect(self.save_settings)
        self.budget.valueChanged.connect(self.save_settings)
        self.mix.valueChanged.connect(self.save_settings)
        self.play_mode.activated.connect(self.save_settings)
        self.teacher.activated.connect(self.save_settings)
        self.span_combo.activated.connect(self._window_changed)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(1000)
        self.reload_list()

    # ------------------------------------------------------------------ list
    def reload_list(self, select=None):
        select = select or self.bot_id
        self.list.blockSignals(True)
        self.list.clear()
        row = -1
        for i, meta in enumerate(self.store.list()):
            it = QListWidgetItem(self._item_text(meta))
            it.setData(Qt.UserRole, meta["id"])
            self.list.addItem(it)
            if meta["id"] == select:
                row = i
        self.list.blockSignals(False)
        if self.list.count():
            self.list.setCurrentRow(row if row >= 0 else 0)
        else:
            self.bot_id = None
            self.show_bot()
        self.win.bots_changed()

    def _item_text(self, meta):
        st = self.manager.status(meta["id"]).get("status", "idle")
        tag = {"training": "● training", "paused": "‖ paused", "pausing": "‖ pausing",
               "interrupted": "interrupted", "error": "⚠ error"}.get(st, "")
        line2 = f"rating {meta.get('rating', 0):.0f}  ·  v{meta['best']}  ·  {meta.get('games', 0):,} games"
        game = "Tetris · " if meta.get("game") == "tetris" else ""
        return f"{game}{meta['name']}" + (f"   {tag}" if tag else "") + f"\n{line2}"

    def on_select(self, cur, _prev=None):
        self.bot_id = cur.data(Qt.UserRole) if cur is not None else None
        self._metrics_sig = None
        self.show_bot()

    # ------------------------------------------------------------------ detail
    def show_bot(self):
        meta = self.store.load_meta(self.bot_id) if self.bot_id else None
        self.body.setEnabled(meta is not None)
        self._meta = meta
        if meta is None:
            self.title.setText("No bot selected: create one to begin")
            self.arch.setText("")
            return
        self._loading = True
        st = meta["settings"]
        feat = int(meta["arch"].get("feat", 1))
        facts = feat >= 2
        tetris = meta.get("game") == "tetris"
        self.title.setText(meta["name"])
        self.arch.setText(f"{meta['arch']['channels']} ch × {meta['arch']['blocks']} blocks · "
                          + ("Tetris, placement facts" if tetris else
                             "search + survival facts" if feat >= 3 else "search facts" if facts else "own lookahead"))
        for w in (self.play_mode, self.keep_open, self.tetris_opp):
            w.setVisible(not tetris)
        lab = self.setup_form.labelForField(self.play_mode)
        if lab is not None:
            lab.setVisible(not tetris)
        for w in (self.teacher, self.t_openers):
            w.setVisible(tetris)
            lab = self.setup_form.labelForField(w)
            if lab is not None:
                lab.setVisible(tetris)
        self.t_openers.setChecked(bool(st.get("openers", False)))
        self.teacher.setCurrentIndex(max(0, self.teacher.findData(st.get("teacher", "strong"))))
        self.arch.setToolTip("Network size (channels x residual blocks) and how it looks ahead:\n"
                             + ("search facts: an exact search reports facts about every move, the network weighs "
                                "them" if facts else "own lookahead: the network looks a move or two ahead itself")
                             + ("\nsurvival facts: the search lets incoming garbage fall where it is due, so the "
                                "bot sees whether waiting gets its chain buried" if feat >= 3 else ""))
        self.budget.setValue(int(st["budget_games"]))
        self.learn_user.setChecked(bool(st["learn_user"]))
        self.learn_search.setChecked(bool(st["learn_search"]))
        self.selfplay.setChecked(bool(st["selfplay"]))
        self.search_opp.setChecked(bool(st["search_opponents"]))
        self.tetris_opp.setChecked(bool(st.get("tetris_opponents", True)))
        self.keep_open.setChecked(bool(st["keep_opening"]))
        self.mix.setValue(int(round(float(st["user_mix"]) * 100)))
        if facts:
            from ..nn.facts import PLAY_FUTURES
            labels = {k: k.capitalize() for k in PLAY_FUTURES}
            tips = {k: f"Search facts averaged over {n} random futures" for k, n in PLAY_FUTURES.items()}
            tip = ("How many random futures its search facts are averaged over when it plays (more: steadier "
                   "facts, slower moves). It trains with 3. Does not change training.")
        else:
            labels = {"fast": "Fast", "balanced": "Balanced", "strong": "Strong"}
            tips = {"fast": "1 move ahead", "balanced": "2 moves ahead, best candidates",
                    "strong": "2 moves ahead, all candidates"}
            tip = "How far ahead it looks when it plays a game (does not change training)."
        for i in range(self.play_mode.count()):
            k = self.play_mode.itemData(i)
            self.play_mode.setItemText(i, labels.get(k, self.play_mode.itemText(i)))
            self.play_mode.setItemData(i, tips.get(k, ""), Qt.ToolTipRole)
        self.play_mode.setCurrentIndex(max(0, self.play_mode.findData(st["play_mode"])))
        k = self.play_mode.currentData()
        self.play_mode.setToolTip(f"{labels.get(k, '')}: {tips.get(k, '')}\n\n{tip}")
        self._loading = False
        self._mix_text()
        self.fill_versions(meta)
        self.poll()

    def _mix_text(self):
        self.mix_label.setText(f"{self.mix.value()}%")

    def _window_changed(self):
        self._metrics_sig = None
        self.poll()

    def _pipeline_help(self):
        meta = self.store.load_meta(self.bot_id) if self.bot_id else None
        if meta is None:
            return "<p>Select a bot to see how it learns.</p>"
        return pipeline_html(meta, self.manager.status(self.bot_id), self._replay_count())

    def save_settings(self, *_):
        self._mix_text()
        if self._loading or not self.bot_id:
            return
        vals = dict(budget_games=self.budget.value(), learn_user=self.learn_user.isChecked(),
                    learn_search=self.learn_search.isChecked(), selfplay=self.selfplay.isChecked(),
                    search_opponents=self.search_opp.isChecked(), keep_opening=self.keep_open.isChecked(),
                    tetris_opponents=self.tetris_opp.isChecked(),
                    user_mix=self.mix.value() / 100.0, play_mode=self.play_mode.currentData())
        if self._meta is not None and self._meta.get("game") == "tetris":
            vals["teacher"] = self.teacher.currentData()
            vals["openers"] = self.t_openers.isChecked()
        self.store.update_meta(self.bot_id, lambda m: m["settings"].update(vals))

    def fill_versions(self, meta):
        vs = list(reversed(meta["versions"]))
        self.versions.setRowCount(len(vs))
        for r, e in enumerate(vs):
            cur = e["v"] == meta["best"]
            cells = [f"v{e['v']}" + ("  (current)" if cur else ""),
                     time.strftime("%Y-%m-%d %H:%M", time.localtime(e.get("time", 0))),
                     f"{e.get('games', 0):,}", f"{e.get('rating', 0):.0f}" if e.get("rating") else "-",
                     e.get("note", "")]
            for c, text in enumerate(cells):
                it = QTableWidgetItem(text)
                it.setData(Qt.UserRole, e["v"])
                if c == 4:
                    it.setToolTip(text)
                if cur:
                    it.setForeground(theme.ACCENT)
                self.versions.setItem(r, c, it)
        self.versions.resizeColumnsToContents()
        hh = self.versions.horizontalHeader()
        hh.setSectionResizeMode(4, QHeaderView.Stretch)

    def _replay_count(self):
        t, n = self._replays
        if time.monotonic() - t > 5.0:
            try:
                n = len(list_replays(replays_dir()))
            except OSError:
                n = 0
            self._replays = (time.monotonic(), n)
        return n

    def poll(self):
        if not self.isVisible() and self.sender() is self.timer:
            return
        for i in range(self.list.count()):
            it = self.list.item(i)
            meta = self.store.load_meta(it.data(Qt.UserRole))
            if meta:
                text = self._item_text(meta)
                if text != it.text():
                    it.setText(text)
        if not self.bot_id:
            return
        meta = self.store.load_meta(self.bot_id)
        if meta is None:
            return
        self._meta = meta
        prog = self.manager.status(self.bot_id)
        self._prog = prog
        rows = self.store.read_metrics(self.bot_id)
        self._show_training(meta, prog, rows)
        self._show_strength(meta, prog)
        if len(meta["versions"]) != self.versions.rowCount() or \
                (self.versions.rowCount() and not self.versions.item(0, 0).text().startswith(f"v{meta['versions'][-1]['v']}")):
            self.fill_versions(meta)
        sig = (self.bot_id, len(rows), self.span_combo.currentData())
        if sig != self._metrics_sig:
            self._metrics_sig = sig
            self._show_curves(meta, rows)
            self._show_opponents(rows)

    # ------------------------------------------------------------------ training status
    def _show_training(self, meta, prog, rows):
        st = prog.get("status", "idle") or "idle"
        running = bool(prog.get("alive", False))
        paused = st in ("paused", "pausing")
        now = time.time()
        col = STATUS_COLOR.get(st, theme.INK2)
        dev = f"  {theme.span('on ' + str(prog.get('device', '')), theme.INK2)}" if running and prog.get("device") else ""
        self.status.setText(f"{theme.span('&#9679;', col)} <b>{STATUS_TEXT.get(st, st)}</b>{dev}")
        self.status.setToolTip(STATUS_TIP.get(st, ""))
        stage = prog.get("stage", "") or ""
        if st == "error":
            err = (prog.get("error") or "").strip()
            first = err.splitlines()[0] if err else "training failed"
            self.stage.setText(f"Error: {first}", tip=err[-2000:] or None)
            self.stage.setStyleSheet(f"color:{theme.BAD_HEX}")
        else:
            self.stage.setText(stage[:1].upper() + stage[1:] if stage else "")
            self.stage.setStyleSheet("")
        budget = max(1, int(prog.get("budget", meta["settings"]["budget_games"]) or 1))
        run_games = int(prog.get("run_games", 0) or 0)
        self.bar.setMaximum(budget)
        self.bar.setValue(min(budget, run_games) if st != "idle" or stage == "finished" else 0)
        self.bar.setFormat(f"{run_games:,} / {budget:,} practice games this run  (%p%)")
        self.btn_start.setEnabled(HAVE_TORCH and (not running or paused))
        self.btn_start.setText("Resume" if paused or st in ("interrupted", "stopped") else "Start training")
        self.btn_pause.setEnabled(running and not paused)
        self.btn_stop.setEnabled(running)
        for w in (self.btn_rollback, self.btn_reset, self.btn_delete):
            w.setEnabled(not running)
        for w in (self.btn_rollback, self.btn_reset):
            w.setToolTip(w.toolTip().split("\n")[0] + ("\n(not while training runs)" if running else ""))

        # pipeline chips
        _intro, steps, now_step = pipeline_steps(meta, prog, self._replay_count())
        for chip, (n, title, short, on, body) in zip(self.chips, steps):
            state = "off" if not on else ("now" if n == now_step else "done")
            chip.setText(f"{n}  {short}" + ("  ▶" if state == "now" else ""))
            chip.setToolTip(f"<b>{n}. {title}</b>" + (" (off)" if not on else "") + f"<br>{body}")
            if chip.property("state") != state:
                chip.setProperty("state", state)
                chip.style().unpolish(chip)
                chip.style().polish(chip)

        # live measures
        started = prog.get("started")
        live = running and started
        self.t["run"].set(f"{run_games:,}", f"of {budget:,} games ({run_games / budget * 100:.0f}%)")
        self.t["elapsed"].set(fmt_dur(now - started) if live else "-",
                              "since start / resume" if live else "not running")
        eta, rate = None, None
        if live:
            mine = [r for r in rows if r.get("t", 0) >= started - 1]
            if len(mine) >= 2 and mine[-1]["t"] > mine[0]["t"] and mine[-1].get("games", 0) > mine[0].get("games", 0):
                rate = (mine[-1]["games"] - mine[0]["games"]) / (mine[-1]["t"] - mine[0]["t"])
            elif run_games > 0 and now > started:
                rate = run_games / (now - started)
            if rate:
                eta = max(0, budget - run_games) / rate
        self.t["eta"].set(fmt_dur(eta) if eta is not None else "-",
                          f"{rate * 3600:,.0f} games/h" if rate else ("measuring..." if live else ""))
        gps = prog.get("gps")
        self.t["gps"].set(f"{gps:.2f}" if gps else "-", "last practice round" if gps else "")
        sps = prog.get("sps")
        self.t["sps"].set(f"{sps:.1f}" if sps else "-", f"{int(prog.get('steps', meta.get('steps', 0)) or 0):,} steps total")
        cycle = int(prog.get("cycle", 0) or 0)
        every = int(prog.get("eval_every") or _opt("eval_every", 4))
        if stage.startswith("evaluation"):
            sub = "testing now"
        elif stage.startswith("rating games"):
            sub = "rating a new version"
        else:
            left = every - cycle % every if every else 0
            sub = f"test in {left} round{'s' if left != 1 else ''}" if every else ""
        self.t["cycle"].set(f"{cycle:,}", sub)
        buf = int(prog.get("buffer", 0) or 0)
        cap = int(prog.get("buffer_cap") or _opt("buffer", 80_000))
        self.t["buffer"].set(f"{buf:,}", f"{buf / max(1, cap) * 100:.0f}% of {cap:,} positions")
        age = now - float(prog.get("time", now) or now)
        if running and not paused and age > STALE_SECONDS:
            self.t["beat"].set(fmt_dur(age) + " ago", "no news: may be stuck", theme.WARN)
        elif running:
            self.t["beat"].set("just now" if age < 5 else fmt_dur(age) + " ago", "trainer is alive", theme.GOOD)
        else:
            self.t["beat"].set(fmt_dur(age) + " ago" if prog.get("time") else "-", "not running")

    # ------------------------------------------------------------------ strength
    def _show_strength(self, meta, prog):
        self.s["rating"].set(f"{meta.get('rating', 0):.0f}" if meta.get("rating") else "-",
                             "vs search AI" if meta.get("rating") else "not measured yet")
        self.s["ladder"].set(f"{meta.get('ladder', 1000):.0f}", "vs earlier versions")
        self.s["version"].set(f"v{meta['best']}", f"{len(meta['versions'])} saved")
        self.s["games"].set(f"{meta.get('games', 0):,}", f"games · {meta.get('steps', 0):,} steps")
        vp = meta.get("vs_prev")
        self.vs_prev.setVisible(bool(vp))
        if vp:
            self.vs_prev.setText(f"Beat the previous version {theme.span(pct(vp['wr']), theme.GOOD, True)} "
                                 f"over {vp['games']} games")
        pres = meta.get("presets") or {}
        keys = preset_order(list(pres))
        self.vs_head.setText("vs search AI" if keys else "vs search AI: not measured yet")
        role = "section" if keys else "muted"
        if self.vs_head.property("role") != role:
            self.vs_head.setProperty("role", role)
            self.vs_head.style().unpolish(self.vs_head)
            self.vs_head.style().polish(self.vs_head)
        rows = self.vs_bars.items
        while len(rows) < len(keys):
            self.vs_bars.add(BarRow())
        for i, row in enumerate(self.vs_bars.items):
            if i < len(keys):
                r = pres[keys[i]]
                wr = r["w"] / max(1, r["n"])
                row.set(preset_label(keys[i]), wr, f"{wr * 100:.0f}%  ({r['n']})",
                        f"Won {r['w']:g} of {r['n']} games against {preset_label(keys[i])}")
            self.vs_bars.set_visible(row, i < len(keys))
        vu = meta.get("vs_user", dict(w=0, l=0))
        n_user = vu["w"] + vu["l"]
        if n_user:
            self.vs_user.setText(f"vs you: bot won <b>{vu['w']}</b> of {n_user} games ({vu['w'] / n_user * 100:.0f}%)")
        else:
            self.vs_user.setText(theme.span("vs you: no games yet", theme.INK2))
        show_data = prog.get("alive") or prog.get("user_samples") or prog.get("expert_samples")
        self.data_line.setVisible(bool(show_data))
        if show_data:
            self.data_line.setText(f"Examples: {int(prog.get('user_samples', 0) or 0):,} of your moves, "
                                   f"{int(prog.get('expert_samples', 0) or 0):,} search-AI moves")

    # ------------------------------------------------------------------ curves and opponents
    def _show_curves(self, meta, rows):
        n_win = self.span_combo.currentData() or 0
        if n_win and rows:
            last = rows[-1].get("games", 0)
            rows = [r for r in rows if r.get("games", 0) >= last - n_win]
        xs = [r.get("games", 0) for r in rows]
        marks, prev = [], None
        for r in rows:
            b = r.get("best")
            if prev is not None and b is not None and b > prev:
                marks.append((r.get("games", 0), f"v{b}"))
            prev = b if b is not None else prev
        for key, chart in self.charts.items():
            ys = [r.get(key) for r in rows]
            if key == "rating":
                ys = [y if y else None for y in ys]       # 0 = not measured yet
            chart.set_data(xs, ys, marks)
            always = CHARTS[key][6]
            if key == "search_flip" and int(meta["arch"].get("feat", 1)) >= 2:
                show = False
            elif meta.get("game") == "tetris" and key in ("chain", "harass_win"):
                show = False
            else:
                show = always or chart.has_data()
            self.chart_grid.set_visible(chart, show)
        if rows:
            span_games = xs[-1] - xs[0]
            self.curve_note.setText(f"{len(rows):,} rounds · {span_games:,} games · "
                                    f"{len(marks)} new version{'s' if len(marks) != 1 else ''} in view")
        else:
            self.curve_note.setText("")

    def _show_opponents(self, rows):
        opp = {}
        for r in reversed(rows):
            if r.get("opp"):
                opp = r["opp"]
                break
        keys = sorted(opp, key=lambda k: (OPP_ORDER.index(k) if k in OPP_ORDER else len(OPP_ORDER), k))
        self.opp_empty.setVisible(not keys)
        for k in keys:
            row = self.opp_rows.get(k)
            if row is None:
                row = self.opp_rows[k] = BarRow()
            v = float(opp[k])
            row.set(opp_label(k), v, f"{v * 100:.0f}%",
                    f"Recent practice score against {opp_label(k)}: {v * 100:.0f}%")
        # keep the grid in the display order
        order = [self.opp_rows[k] for k in keys]
        if [w for w in self.opp_grid.items if not w.isHidden()] != order:
            for w in self.opp_grid.items:
                w.hide()
            self.opp_grid.items = []
            for w in order:
                w.show()
                self.opp_grid.add(w)
            for k, w in self.opp_rows.items():
                if w not in order:
                    w.hide()
        self.opp_grid.setVisible(bool(keys))

    # ------------------------------------------------------------------ actions
    def new_bot(self):
        if not HAVE_TORCH:
            QMessageBox.warning(self, "New bot", "PyTorch is not installed, so neural bots cannot be created.")
            return
        dlg = NewBotDialog(self)
        if dlg.exec() != QDialog.Accepted:
            return
        name = dlg.name.text().strip() or "Bot"
        game = dlg.game.currentData()
        settings = dict(teacher=dlg.teacher.currentData()) if game == "tetris" else None
        meta = self.store.create(name, dlg.size.currentData(), settings=settings, game=game)
        self.reload_list(select=meta["id"])

    def rename_bot(self):
        meta = self.store.load_meta(self.bot_id) if self.bot_id else None
        if not meta:
            return
        name, ok = QInputDialog.getText(self, "Rename bot", "Name", text=meta["name"])
        if ok and name.strip():
            self.store.rename(self.bot_id, name.strip())
            self.reload_list()

    def delete_bot(self):
        meta = self.store.load_meta(self.bot_id) if self.bot_id else None
        if not meta:
            return
        if QMessageBox.question(self, "Delete bot", f"Delete '{meta['name']}' and all of its versions? "
                                                    "This cannot be undone.") != QMessageBox.Yes:
            return
        self.manager.stop(self.bot_id)
        self.store.delete(self.bot_id)
        self.bot_id = None
        self.reload_list()

    def export_bot(self):
        meta = self.store.load_meta(self.bot_id) if self.bot_id else None
        if not meta:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export bot", f"{meta['id']}.zip", "Bot archive (*.zip)")
        if path:
            try:
                self.store.export(self.bot_id, Path(path))
            except OSError as e:
                QMessageBox.warning(self, "Export", f"Could not export: {e}")

    def import_bot(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import bot", "", "Bot archive (*.zip)")
        if not path:
            return
        try:
            meta = self.store.import_(Path(path))
        except Exception as e:
            QMessageBox.warning(self, "Import", f"Could not import: {e}")
            return
        self.reload_list(select=meta["id"])

    def start_training(self):
        if not self.bot_id:
            return
        if self.manager.is_paused(self.bot_id):
            self.manager.resume(self.bot_id)
        else:
            meta = self.store.load_meta(self.bot_id)
            st = meta["settings"]
            if not (st["learn_user"] or st["learn_search"] or st["selfplay"]):
                QMessageBox.information(self, "Training", "Select at least one thing to learn from.")
                return
            self.manager.start(self.bot_id)
        self.win.remember_training()
        self.poll()

    def pause_training(self):
        if self.bot_id:
            self.manager.pause(self.bot_id)
            self.poll()

    def stop_training(self):
        if self.bot_id:
            self.setCursor(Qt.WaitCursor)
            self.manager.stop(self.bot_id)
            self.unsetCursor()
            self.win.remember_training()
            self.show_bot()
            self.win.bots_changed()

    def rollback(self):
        items = self.versions.selectedItems()
        meta = self.store.load_meta(self.bot_id) if self.bot_id else None
        if not items or not meta:
            return
        v = items[0].data(Qt.UserRole)
        if v == meta["best"]:
            return
        if QMessageBox.question(self, "Roll back", f"Make v{v} the current version? Training will continue "
                                                   f"from it. Later versions are kept.") != QMessageBox.Yes:
            return
        self.store.rollback(self.bot_id, v)
        self.show_bot()
        self.win.bots_changed()

    def reset_bot(self):
        if not self.bot_id:
            return
        meta = self.store.load_meta(self.bot_id) or {}
        feat = int(meta.get("arch", {}).get("feat", 1))
        upgrade = ("\n\nThis bot plans with its own short lookahead. The new network will use search facts "
                   "instead (it sees what exact search finds for every move), which trains to a much "
                   "stronger level." if feat < 2 else
                   "\n\nThe new network also gets survival facts: its search lets incoming garbage fall on the "
                   "boards it looks at, so it sees when waiting gets its chain buried." if feat < 3 else "")
        if QMessageBox.question(self, "Reset bot", "Start over from an untrained network? Its training data and "
                                                   "learning curves are cleared; old versions stay available "
                                                   "for rollback." + upgrade) != QMessageBox.Yes:
            return
        self.store.reset(self.bot_id)
        self._metrics_sig = None
        self.show_bot()
        self.win.bots_changed()

    def showEvent(self, e):
        super().showEvent(e)
        self.reload_list()
