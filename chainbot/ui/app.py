"""Main window, settings dialog and application start-up."""
from __future__ import annotations

import sys

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QMainWindow, QTabWidget, QDialog, QFormLayout, QSpinBox, QCheckBox,
                               QLineEdit, QDoubleSpinBox, QComboBox, QDialogButtonBox, QVBoxLayout,
                               QHBoxLayout, QLabel, QWidget, QPushButton)

from .. import APP_NAME, __version__
from ..rules import Rules, Timing
from ..tetris.rules import TetrisRules, TetrisTiming
from ..settings import Settings, DEFAULTS
from ..nn.store import BotStore
from ..nn.manager import TrainingManager
from . import theme
from .play import PlayPage
from .controls import ControlsDialog
from .bots import BotsPage
from .replays import ReplaysPage
from .personalities import PersonalitiesTabs
from .lab import PuyoLabPage, TetrisLabPage
from .widgets import Section
from ..lab.highscores import HighScoreStore


# Falling-block settings: (source r=rules / t=timing, key, label, kind, lo, hi, step, suffix, tip).
# Keys "clear_delay[n]" edit one entry of TetrisTiming.clear_delay.
_COMBOS = [("ppt", "Puyo Puyo Tetris"), ("guideline", "Guideline (0,0,1,1,1,2,...)"), ("none", "None")]
TETRIS_FIELDS = [
    ("r", "next_count", "Next pieces shown", "int", 1, 6, 1, "", "How many pieces of the queue are shown."),
    ("r", "hold", "Hold", "bool", 0, 0, 0, "", "Allow holding a piece (once per piece)."),
    ("r", "randomizer", "Randomizer", "choice", [("bag", "7-bag"), ("random", "Random")], 0, 0, "",
     "7-bag deals every piece once per seven; random can repeat."),
    ("r", "combo_table", "Combo table", "choice", _COMBOS, 0, 0, "", "Extra lines for consecutive clears."),
    ("r", "b2b_bonus", "Back-to-back bonus", "int", 0, 5, 1, " lines",
     "Extra lines for a Tetris or T-spin right after another one."),
    ("r", "pc_attack", "Perfect clear", "int", 0, 30, 1, " lines", "Lines sent by a perfect clear (PPT: 10)."),
    ("r", "pc_combo", "Perfect clear adds the combo bonus", "bool", 0, 0, 0, "", ""),
    ("r", "tspin_minis", "Mini T-spins", "bool", 0, 0, 0, "",
     "Recognise mini T-spins (otherwise a twisted T without both front corners scores as a plain clear)."),
    ("r", "lock_out", "Lock out", "bool", 0, 0, 0, "", "Locking a piece entirely above the field loses."),
    ("r", "garbage_cap", "Garbage per piece", "int", 0, 40, 1, " lines",
     "Most garbage lines that rise after one piece (0 = all). Measured on PPT2: 7."),
    ("r", "hole_change_attack", "Hole moves between attacks", "float", 0, 1, 0.05, "",
     "Chance the garbage hole column changes between two attacks."),
    ("r", "hole_change_line", "Hole moves within an attack", "float", 0, 1, 0.05, "",
     "Chance it changes between the lines of one attack."),
    ("r", "pvt_gauge", "Attack gauge against Puyo", "bool", 0, 0, 0, "",
     "Against a Puyo player, attacks are stored and sent (as nuisance) only when a piece clears nothing, as "
     "in Puyo Puyo Tetris 2. Off: sent with every clear."),
    ("r", "nuisance_per_line", "Nuisance per garbage line", "int", 1, 12, 1, "",
     "How many nuisance puyo of a Puyo attack make one garbage line (measured on PPT2: 4)."),
    ("r", "pvt_margin", "Margin time boosts Tetris attacks", "bool", 0, 0, 0, "",
     "After Puyo margin time, Tetris attacks on Puyo grow as the Puyo target points shrink."),
    ("t", "are", "Entry delay", "int", 0, 60, 1, " frames", "Lock to next piece (measured: 7)."),
    ("t", "clear_delay[1]", "Single clear", "int", 0, 120, 1, " frames", "Line clear animation (measured: 36)."),
    ("t", "clear_delay[2]", "Double clear", "int", 0, 120, 1, " frames", "Measured: 41."),
    ("t", "clear_delay[3]", "Triple clear", "int", 0, 120, 1, " frames", "Measured: 41."),
    ("t", "clear_delay[4]", "Tetris clear", "int", 0, 120, 1, " frames", "Measured: 46."),
    ("t", "gravity", "Fall speed", "float", 0.5, 600, 1, " frames/row",
     "Frames a piece takes to fall one row on its own (measured: about 36)."),
    ("t", "soft_drop", "Soft drop speed", "float", 1, 100, 1, "x",
     "Soft drop multiplies the fall speed (measured: 20, 1.8 frames per row)."),
    ("t", "lock_delay", "Lock delay", "int", 1, 240, 1, " frames",
     "Frames a grounded piece waits before locking (Guideline: 30)."),
    ("t", "move_resets", "Lock resets", "int", 0, 100, 1, "",
     "Moves or rotations on the ground that restart the lock delay (Guideline: 15)."),
    ("t", "das", "Key repeat delay", "int", 1, 60, 1, " frames", "Held left/right: frames before repeating."),
    ("t", "arr", "Key repeat rate", "int", 1, 30, 1, " frames", "Frames between repeats (measured: 2)."),
    ("t", "ai_input_interval", "AI input speed", "int", 1, 30, 1, " frames", "Frames between the AIs' presses."),
    ("t", "ai_delay", "AI piece delay", "int", 0, 240, 1, " frames",
     "Extra frames every Tetris AI waits before moving a new piece, on top of its level's reaction time "
     "(Hard plays at a top human's ~1.5 pieces/s). Against Puyo the pace decides the match."),
]


def _tget(obj, key):
    if key.startswith("clear_delay["):
        return obj.clear_delay[int(key[12:-1])]
    return getattr(obj, key)


def _tset(obj, key, val):
    if key.startswith("clear_delay["):
        cd = list(obj.clear_delay)
        cd[int(key[12:-1])] = int(val)
        obj.clear_delay = tuple(cd)
    else:
        cur = getattr(obj, key)
        setattr(obj, key, type(cur)(val) if not isinstance(cur, bool) else bool(val))


def _wget(w):
    if isinstance(w, QCheckBox):
        return w.isChecked()
    if isinstance(w, QComboBox):
        return w.currentData()
    return w.value()


def _wset(w, v):
    if isinstance(w, QCheckBox):
        w.setChecked(bool(v))
    elif isinstance(w, QComboBox):
        w.setCurrentIndex(max(0, w.findData(v)))
    elif isinstance(w, QSpinBox):
        w.setValue(int(v))
    else:
        w.setValue(float(v))


class SettingsDialog(QDialog):
    def __init__(self, parent, settings: Settings):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.s = settings
        r, t = settings.rules(), settings.timing()

        def spin(lo, hi, val, step=1, suffix=""):
            w = QSpinBox()
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.setValue(int(val))
            if suffix:
                w.setSuffix(suffix)
            w.setGroupSeparatorShown(True)
            w.setMinimumWidth(140)          # room for the largest value and its unit
            return w

        def row(form, label, w, tip):
            lab = QLabel(label)
            for x in (lab, w):
                x.setToolTip(tip)
            form.addRow(lab, w)

        restart = "\n\nChanging it starts a new game."
        g_rules = Section("Rules")
        f = QFormLayout(g_rules)
        self.colors = spin(3, 5, r.colors)
        self.target = spin(1, 999, r.target_points, suffix=" pts")
        self.margin = spin(0, 3600, r.margin_time, 8, " s")
        self.margin.setSpecialValueText("off")
        self.allclear = spin(0, 20000, r.all_clear_bonus, 70, " pts")
        self.fever = QCheckBox("Fever garbage rule")
        self.fever.setChecked(r.fever_garbage)
        self.fever.setToolTip("Off (Tsu rules): garbage that is due falls after your next placement; a chain "
                              "offsets what it can first and the rest falls when it ends.\n"
                              "On (Fever rules): garbage is held back as long as each placement pops "
                              "something, and falls only after one that pops nothing." + restart)
        self.hard = QCheckBox("Allow instant drop (Puyo)")
        self.hard.setChecked(r.hard_drop)
        self.hard.setToolTip("Let players drop a piece straight down with one key (Space by default)." + restart)
        self.sb = QCheckBox("Score battle")
        self.sb.setChecked(r.score_battle)
        self.sb.setToolTip("No garbage is sent: the first player to lead by the margin wins." + restart)
        self.sbm = spin(500, 1_000_000, r.score_battle_margin, 1000, " pts")
        self.seed = QLineEdit(str(settings["seed"]))
        self.seed.setPlaceholderText("random")
        self.seed.setMinimumWidth(140)
        row(f, "Colours", self.colors, "How many blob colours are dealt (3-5)." + restart)
        row(f, "Garbage rate", self.target, "Points needed to send one garbage blob." + restart)
        row(f, "Margin time", self.margin, "After this many seconds the points needed per garbage blob start "
                                           "shrinking, so attacks hit harder and games end sooner (off = never)."
                                           + restart)
        row(f, "All-clear bonus", self.allclear, "Points added to the next chain after clearing the whole field."
                                                 + restart)
        f.addRow(self.fever)
        f.addRow(self.hard)
        f.addRow(self.sb)
        row(f, "Score margin", self.sbm, "Lead needed to win a score battle." + restart)
        row(f, "Pair seed", self.seed, "Fixes the sequence of pairs: the same text gives the same pairs every "
                                       "game. Leave blank for a random sequence each game." + restart)

        g_time = Section("Timing and controls")
        f = QFormLayout(g_time)
        self.fall = spin(2, 240, t.fall_interval, suffix=" frames")
        self.lock = spin(1, 240, t.lock_delay, suffix=" frames")
        self.ai_int = spin(1, 30, t.ai_input_interval, suffix=" frames")
        self.das = spin(1, 60, settings["das_delay"], suffix=" frames")
        self.arr = spin(1, 30, settings["das_repeat"], suffix=" frames")
        row(f, "Fall speed", self.fall, "Frames a piece takes to fall one row (60 frames = 1 second)." + restart)
        row(f, "Lock delay", self.lock, "Frames a landed piece can still be moved before it locks." + restart)
        row(f, "AI input speed", self.ai_int, "Frames between the AI's button presses: lower is faster." + restart)
        row(f, "Key repeat delay", self.das, "Frames a held left/right key waits before repeating.")
        row(f, "Key repeat rate", self.arr, "Frames between repeats of a held left/right key.")

        g_anim = Section("Animations")
        f = QFormLayout(g_anim)
        self.no_anim = QCheckBox("No animations")
        self.no_anim.setChecked(bool(settings["no_animations"]))
        self.no_anim.setToolTip("Chains pop, lines clear, garbage lands and the next piece appears at once, on the Play "
                                "page and in the labs.\nPieces still fall at the speed set for them. The AIs are not "
                                "adjusted for the faster pace, and the labs\nkeep separate high scores for it."
                                + restart)
        f.addRow(self.no_anim)

        g_misc = Section("Hints, recording and hardware")
        f = QFormLayout(g_misc)
        self.hint_s = QDoubleSpinBox()
        self.hint_s.setRange(0.2, 30.0)
        self.hint_s.setSingleStep(0.5)
        self.hint_s.setValue(float(settings["hint_seconds"]))
        self.hint_s.setSuffix(" s")
        self.replays = QCheckBox("Record every game as a replay")
        self.replays.setChecked(bool(settings["save_replays"]))
        self.replays.setToolTip("Recorded games appear on the Replays page; bots that learn from your games "
                                "train on them.")
        self.device = QComboBox()
        self.device.addItem("Automatic (GPU if available)", "auto")
        self.device.addItem("CPU only", "cpu")
        self.device.setCurrentIndex(max(0, self.device.findData(settings["device"])))
        row(f, "Hint thinking time", self.hint_s, "How long a hint keeps improving after a new pair appears.")
        f.addRow(self.replays)
        row(f, "Neural bots play on", self.device, "Where neural bots run while they play (training picks its "
                                                   "own device).")

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        bb.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self.defaults)
        bb.button(QDialogButtonBox.Ok).setToolTip("Save the settings. A new game starts only if a rule or a timing changed.")
        # falling blocks (Tetris): rules and timing, built from TETRIS_FIELDS
        tr, tt = settings.trules(), settings.ttiming()
        self.t_widgets = {}
        g_trules = Section("Tetris rules")
        g_ttime = Section("Tetris timing and controls")
        forms = {"r": QFormLayout(g_trules), "t": QFormLayout(g_ttime)}
        for src, key, label, kind, lo, hi, step, suffix, tip in TETRIS_FIELDS:
            obj = tr if src == "r" else tt
            val = _tget(obj, key)
            if kind == "bool":
                w = QCheckBox(label)
                w.setChecked(bool(val))
                w.setToolTip(tip + restart)
                forms[src].addRow(w)
            elif kind == "choice":
                w = QComboBox()
                for data, text in lo:
                    w.addItem(text, data)
                w.setCurrentIndex(max(0, w.findData(val)))
                row(forms[src], label, w, tip + restart)
            elif kind == "float":
                w = QDoubleSpinBox()
                w.setRange(lo, hi)
                w.setSingleStep(step)
                w.setDecimals(2)
                w.setValue(float(val))
                if suffix:
                    w.setSuffix(suffix)
                w.setMinimumWidth(170)
                row(forms[src], label, w, tip + restart)
            else:
                w = spin(lo, hi, val, step, suffix)
                row(forms[src], label, w, tip + restart)
            self.t_widgets[(src, key)] = w

        tabs = QTabWidget()
        page = QWidget()
        cols = QHBoxLayout(page)
        cols.addWidget(g_rules)
        cols.addWidget(g_time)
        tabs.addTab(page, "Puyo")
        page = QWidget()
        cols = QHBoxLayout(page)
        cols.addWidget(g_trules)
        cols.addWidget(g_ttime)
        tabs.addTab(page, "Tetris")
        page = QWidget()
        cols = QHBoxLayout(page)
        cols.addWidget(g_misc)
        cols.addWidget(g_anim)
        cols.addStretch(1)
        tabs.addTab(page, "General")
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(bb)

    def defaults(self):
        r, t = Rules(), Timing()
        self.colors.setValue(r.colors)
        self.target.setValue(r.target_points)
        self.margin.setValue(r.margin_time)
        self.allclear.setValue(r.all_clear_bonus)
        self.fever.setChecked(r.fever_garbage)
        self.hard.setChecked(r.hard_drop)
        self.sb.setChecked(r.score_battle)
        self.sbm.setValue(r.score_battle_margin)
        self.seed.setText("")
        self.fall.setValue(t.fall_interval)
        self.lock.setValue(t.lock_delay)
        self.ai_int.setValue(t.ai_input_interval)
        self.das.setValue(DEFAULTS["das_delay"])
        self.arr.setValue(DEFAULTS["das_repeat"])
        self.no_anim.setChecked(DEFAULTS["no_animations"])
        self.hint_s.setValue(DEFAULTS["hint_seconds"])
        self.replays.setChecked(True)
        self.device.setCurrentIndex(0)
        tr, tt = TetrisRules(), TetrisTiming()
        for (src, key), w in self.t_widgets.items():
            _wset(w, _tget(tr if src == "r" else tt, key))

    def apply(self) -> bool:
        """Save; True if the change needs a new game (rules, timing, seed, device)."""
        s = self.s

        def in_game():
            return (s.rules().to_dict(), s.timing().to_dict(), s.trules().to_dict(), s.ttiming().to_dict(),
                    s["no_animations"], s["seed"], s["device"])

        before = in_game()
        r = s.rules()
        r.colors = self.colors.value()
        r.target_points = self.target.value()
        r.margin_time = self.margin.value()
        r.all_clear_bonus = self.allclear.value()
        r.fever_garbage = self.fever.isChecked()
        r.hard_drop = self.hard.isChecked()
        r.score_battle = self.sb.isChecked()
        r.score_battle_margin = self.sbm.value()
        t = s.timing()
        t.fall_interval = self.fall.value()
        t.lock_delay = self.lock.value()
        t.ai_input_interval = self.ai_int.value()
        s["rules"] = r.to_dict()
        s["timing"] = t.to_dict()
        s["no_animations"] = self.no_anim.isChecked()
        s["seed"] = self.seed.text().strip()
        s["das_delay"] = self.das.value()
        s["das_repeat"] = self.arr.value()
        s["hint_seconds"] = self.hint_s.value()
        s["save_replays"] = self.replays.isChecked()
        s["device"] = self.device.currentData()
        tr, tt = s.trules(), s.ttiming()
        for (src, key), w in self.t_widgets.items():
            _tset(tr if src == "r" else tt, key, _wget(w))
        s["trules"] = tr.to_dict()
        s["ttiming"] = tt.to_dict()
        s.save()
        return in_game() != before


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.settings = Settings()
        self.store = BotStore()
        self.manager = TrainingManager()
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.play = PlayPage(self)
        self.lab_scores = HighScoreStore()
        self.puyo_lab = PuyoLabPage(self, self.lab_scores)
        self.tetris_lab = TetrisLabPage(self, self.lab_scores)
        self.bots = BotsPage(self)
        self.replays = ReplaysPage(self)
        self.personalities = PersonalitiesTabs(self)
        self.tabs.addTab(self.play, "Play")
        self.tabs.addTab(self.puyo_lab, "Puyo Lab")
        self.tabs.addTab(self.tetris_lab, "Tetris Lab")
        self.tabs.addTab(self.personalities, "AI Personalities")
        self.tabs.addTab(self.bots, "Bots && Training")
        self.tabs.addTab(self.replays, "Replays")
        corner = QWidget()
        cl = QHBoxLayout(corner)
        cl.setContentsMargins(0, 2, 8, 2)
        b_set = QPushButton("Settings")
        b_set.setToolTip("Rules, timing, hints, recording and hardware (Ctrl+,)")
        self.b_controls = b_help = QPushButton("Controls")
        b_help.setToolTip("See and change every key binding")
        for b in (b_set, b_help):
            b.setFocusPolicy(Qt.NoFocus)
            cl.addWidget(b)
        b_set.clicked.connect(self.show_settings)
        b_help.clicked.connect(self.show_help)
        self.tabs.setCornerWidget(corner)
        self.setCentralWidget(self.tabs)
        self.tabs.currentChanged.connect(self.on_tab)
        act = QAction("Settings", self)
        act.setShortcut(QKeySequence("Ctrl+,"))
        act.triggered.connect(self.show_settings)
        self.addAction(act)
        self.update_controls_button()
        w, h = self.settings["window"]
        self.setMinimumSize(1100, 760)
        self.resize(int(w), int(h))
        # training that was running when the app closed continues from its checkpoint
        resume = [b for b in self.settings.d.get("resume_training", []) if self.store.load_meta(b)]
        if resume:
            QTimer.singleShot(1500, lambda: self._resume(resume))

    def _resume(self, bot_ids):
        for b in bot_ids:
            try:
                self.manager.start(b)
            except Exception:
                pass

    def remember_training(self):
        self.settings.d["resume_training"] = [b for b in self.manager.jobs if self.manager.is_running(b)]
        self.settings.save()

    def on_tab(self, i):
        w = self.tabs.widget(i)
        if w is self.play:
            self.focus_board()
        else:
            if self.play.session is not None and not self.play.session.paused and self.play.session.human is not None \
                    and not self.play.session.match.over:
                self.play.toggle_pause()          # do not let a human game run unattended
            self.focus_board()

    def focus_board(self):
        """Give the keys to the game of the page that is open."""
        w = self.tabs.currentWidget()
        if w is self.play:
            self.play.view.setFocus()
        elif w in (self.puyo_lab, self.tetris_lab):
            w.canvas.setFocus()

    def open_bot(self, bot_id):
        """Show a bot on the Bots & Training page."""
        self.bots.bot_id = bot_id
        if self.tabs.currentWidget() is self.bots:
            self.bots.reload_list(select=bot_id)
        else:
            self.tabs.setCurrentWidget(self.bots)        # its showEvent selects bots.bot_id

    def bots_changed(self):
        if hasattr(self, "play"):
            self.play.reload_choices()

    def _dialog(self, dlg) -> bool:
        """Run a dialog with the user's own game paused behind it; True if it was accepted."""
        s = self.play.session
        was_running = s is not None and not s.paused and s.human is not None and not s.match.over
        if was_running:
            self.play.toggle_pause()
        ok = dlg.exec() == QDialog.Accepted
        if was_running and self.play.session is s and s.paused:
            self.play.toggle_pause()
        return ok

    def show_settings(self):
        dlg = SettingsDialog(self, self.settings)
        if self._dialog(dlg):
            if dlg.apply():
                self.play.new_game()
            else:
                self.play.session.reload_key_repeat()
            for page in (self.puyo_lab, self.tetris_lab):
                page.reload_controls()
                page.reload_animations()
        self.focus_board()

    def update_controls_button(self):
        self.b_controls.setText("Controls" + self.play.key_hint("help"))

    def show_help(self):
        """The controls window: every key binding, remappable."""
        dlg = ControlsDialog(self, self.settings)
        if self._dialog(dlg):
            dlg.apply()
            for page in (self.play, self.puyo_lab, self.tetris_lab):
                page.reload_controls()
            self.update_controls_button()
        self.focus_board()

    def closeEvent(self, e):
        self.settings["window"] = [self.width(), self.height()]
        self.settings.d["resume_training"] = [b for b in self.manager.jobs if self.manager.is_running(b)]
        self.settings.save()
        self.play.shutdown()
        if self.manager.jobs:
            self.setCursor(Qt.WaitCursor)
            self.manager.stop_all()           # trainers checkpoint before exiting
        super().closeEvent(e)


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyleSheet(theme.STYLE)
    # compile (or load the cached) rules and search kernels before the first frame
    from ..ai import search
    from ..tetris import search as tsearch
    search.warmup()
    tsearch.warmup()
    win = MainWindow()
    win.show()
    return app.exec()
