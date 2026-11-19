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
from ..settings import Settings, DEFAULTS
from ..nn.store import BotStore
from ..nn.manager import TrainingManager
from . import theme
from .play import PlayPage
from .controls import ControlsDialog
from .bots import BotsPage
from .replays import ReplaysPage
from .personalities import PersonalitiesPage
from .widgets import Section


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
        self.hard = QCheckBox("Allow instant drop")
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
        bb.button(QDialogButtonBox.Ok).setToolTip("Save the settings and start a new game")
        cols = QHBoxLayout()
        cols.addWidget(g_rules)
        right = QVBoxLayout()
        right.addWidget(g_time)
        right.addWidget(g_misc)
        cols.addLayout(right)
        lay = QVBoxLayout(self)
        lay.addLayout(cols)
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
        self.hint_s.setValue(DEFAULTS["hint_seconds"])
        self.replays.setChecked(True)
        self.device.setCurrentIndex(0)

    def apply(self):
        s = self.s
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
        s["seed"] = self.seed.text().strip()
        s["das_delay"] = self.das.value()
        s["das_repeat"] = self.arr.value()
        s["hint_seconds"] = self.hint_s.value()
        s["save_replays"] = self.replays.isChecked()
        s["device"] = self.device.currentData()
        s.save()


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
        self.bots = BotsPage(self)
        self.replays = ReplaysPage(self)
        self.personalities = PersonalitiesPage(self)
        self.tabs.addTab(self.play, "Play")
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
        if self.tabs.widget(i) is self.play:
            self.play.view.setFocus()
        elif self.play.session is not None and not self.play.session.paused and self.play.session.human is not None \
                and not self.play.session.match.over:
            self.play.toggle_pause()          # do not let a human game run unattended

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

    def show_settings(self):
        dlg = SettingsDialog(self, self.settings)
        if dlg.exec() == QDialog.Accepted:
            dlg.apply()
            self.play.load_from_settings()
            self.play.new_game()

    def update_controls_button(self):
        self.b_controls.setText("Controls" + self.play.key_hint("help"))

    def show_help(self):
        """The controls window: every key binding, remappable."""
        s = self.play.session
        was_running = s is not None and not s.paused and s.human is not None and not s.match.over
        if was_running:
            self.play.toggle_pause()
        dlg = ControlsDialog(self, self.settings)
        if dlg.exec() == QDialog.Accepted:
            dlg.apply()
            self.play.reload_controls()
            self.update_controls_button()
        if was_running and self.play.session is s and s.paused:
            self.play.toggle_pause()
        self.play.view.setFocus()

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
