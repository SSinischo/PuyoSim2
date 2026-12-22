"""The AI Personalities page: make search AIs with your own tactics, firing judgement and style."""
from __future__ import annotations

from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QListWidget, QListWidgetItem, QPushButton,
                               QLabel, QLineEdit, QComboBox, QFormLayout, QSpinBox, QDoubleSpinBox, QCheckBox,
                               QScrollArea, QMessageBox, QGridLayout, QFrame)

from PySide6.QtWidgets import QTabWidget

from ..ai import personality as pers
from ..tetris import tpersonality as tpers
from ..settings import HUMAN
from .picker import PlayerPicker, level_choices
from .widgets import ElideCombo, Section

PAGE_HELP_HEAD = """
<p>A <b>personality</b> is a search AI with your own settings. It starts from the search AI at a
difficulty you choose (how much it thinks) and you change any of its tactics, its judgement of when to fire and its building style. Settings
you leave alone follow the base level; changed ones are shown in <b>bold</b>.</p>
<p>The built-in personalities are examples and cannot be changed: <b>Duplicate</b> one to make your own. Every
personality can be picked as Player 1 or 2, or as the hint source, on the Play page.</p>
<p>Strength: more search width, depth and sampled futures make any personality stronger and slower. Tactics
change how it plays more than how strong it is; the README lists what was measured.</p>
"""


def _widget(prm: pers.Param):
    if prm.kind == "bool":
        return QCheckBox()
    if prm.kind == "choice":
        w = ElideCombo(10)
        for value, label in prm.options:
            w.addItem(label, value)
        w.setMinimumWidth(104)
        return w
    if prm.kind == "int":
        w = QSpinBox()
        w.setRange(int(prm.lo), int(prm.hi))
        w.setSingleStep(int(prm.step))
        w.setGroupSeparatorShown(True)
    else:
        w = QDoubleSpinBox()
        dec = 2 if prm.step < 0.1 else (1 if prm.step < 1 else 0)
        w.setDecimals(dec)
        w.setRange(prm.lo, prm.hi)
        w.setSingleStep(prm.step)
    if prm.suffix:
        w.setSuffix(prm.suffix)
    w.setMinimumWidth(104)
    return w


def _get(w):
    if isinstance(w, QComboBox):
        return w.currentData()
    return w.isChecked() if isinstance(w, QCheckBox) else w.value()


def _set(w, v):
    w.blockSignals(True)
    if isinstance(w, QCheckBox):
        w.setChecked(bool(v))
    elif isinstance(w, QComboBox):
        w.setCurrentIndex(max(0, w.findData(v)))
    elif isinstance(w, QSpinBox):
        w.setValue(int(round(float(v))))
    else:
        w.setValue(float(v))
    w.blockSignals(False)


def _shown(w, v):
    """The number the widget shows for v (rounded, within its range)."""
    v = round(float(v), w.decimals() if isinstance(w, QDoubleSpinBox) else 0)
    return min(max(v, w.minimum()), w.maximum())


class PersonalitiesTabs(QTabWidget):
    """The AI Personalities tab: Puyo and Tetris personalities on their own sub-tabs."""

    def __init__(self, win):
        super().__init__()
        self.setDocumentMode(True)
        self.puyo = PersonalitiesPage(win, pers)
        self.tetris = PersonalitiesPage(win, tpers)
        self.addTab(self.puyo, "Puyo")
        self.addTab(self.tetris, "Tetris")


class PersonalitiesPage(QWidget):
    def __init__(self, win, mod=pers):
        super().__init__()
        self.win = win
        self.mod = mod
        self.kind = "tsearch" if mod.GAME == "tetris" else "search"
        self.items = []
        self.cur = None
        self._loading = False

        # -- list
        left = QVBoxLayout()
        self.list = QListWidget()
        self.list.setMinimumWidth(200)
        self.list.setMaximumWidth(240)
        self.list.currentRowChanged.connect(self.pick)
        left.addWidget(self.list, 1)
        row = QHBoxLayout()
        self.b_new = QPushButton("New")
        self.b_dup = QPushButton("Duplicate")
        self.b_del = QPushButton("Delete")
        self.b_new.setToolTip("A new personality starting from the all-round search AI")
        pers = self.mod
        self.b_dup.setToolTip("A copy of the selected personality that you can change")
        self.b_del.setToolTip("Delete the selected personality (built-in ones cannot be deleted)")
        for b in (self.b_new, self.b_dup, self.b_del):
            row.addWidget(b)
        self.b_new.clicked.connect(self.new)
        self.b_dup.clicked.connect(self.duplicate)
        self.b_del.clicked.connect(self.delete)
        left.addLayout(row)

        # -- editor
        head = Section("Personality", PAGE_HELP_HEAD + pers.TACTICS,
                       "What personalities are and where the tactics come from")
        f = QFormLayout(head)
        self.name = QLineEdit()
        self.base = PlayerPicker("The search AI it starts from: every setting you do not change follows it.")
        self.base.set_choices(level_choices(pers.GAME))
        self.about = QLineEdit()
        self.about.setPlaceholderText("a short description (optional)")
        self.lock = QLabel("")
        self.lock.setWordWrap(True)
        f.addRow("Name", self.name)
        f.addRow("Based on", self.base)
        f.addRow("About", self.about)
        f.addRow(self.lock)
        self.name.textEdited.connect(self.changed)
        self.about.textEdited.connect(self.changed)
        self.base.picked.connect(self.base_changed)
        self.base.level_changed.connect(self.base_changed)

        self.widgets = {}
        self.labels = {}
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        for c, groups in enumerate(pers.COLUMNS):
            colw = QVBoxLayout()
            for g in groups:
                sec = Section(g)
                fl = QFormLayout(sec)
                for prm in [p for p in pers.PARAMS if p.group == g]:
                    w = _widget(prm)
                    lab = QLabel(prm.label)
                    tip = prm.tip
                    for x in (w, lab):
                        x.setToolTip(tip)
                    if isinstance(w, QCheckBox):
                        w.toggled.connect(self.changed)
                    elif isinstance(w, QComboBox):
                        w.currentIndexChanged.connect(self.changed)
                    else:
                        w.valueChanged.connect(self.changed)
                    fl.addRow(lab, w)
                    self.widgets[prm.key] = w
                    self.labels[prm.key] = lab
                colw.addWidget(sec)
            colw.addStretch(1)
            grid.addLayout(colw, 0, c)

        btns = QHBoxLayout()
        self.b_reset = QPushButton("Reset to base level")
        self.b_reset.setToolTip("Every setting back to the base level's value")
        self.b_save = QPushButton("Save")
        self.b_save.setProperty("primary", True)
        self.b_play = QPushButton("Play against it")
        self.b_play.setToolTip("Save, then start a game: you as Player 1 against this personality")
        self.b_watch = QPushButton("Watch vs search AI")
        self.b_watch.setToolTip("Save, then start a game between this personality and the all-round search AI "
                                "of its game")
        self.b_reset.clicked.connect(self.reset_values)
        self.b_save.clicked.connect(self.save)
        self.b_play.clicked.connect(lambda: self.play(HUMAN))
        self.b_watch.clicked.connect(lambda: self.play(pers.WATCH_SPEC))
        self.status = QLabel("")
        btns.addWidget(self.status, 1)
        for b in (self.b_reset, self.b_save, self.b_play, self.b_watch):
            btns.addWidget(b)

        inner = QWidget()
        v = QVBoxLayout(inner)
        v.addWidget(head)
        v.addLayout(grid)
        v.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(inner)
        right = QVBoxLayout()
        right.addWidget(scroll, 1)
        right.addLayout(btns)

        lay = QHBoxLayout(self)
        lay.addLayout(left)
        lay.addLayout(right, 1)
        self.reload()

    # ------------------------------------------------------------------ list
    def reload(self, select=None):
        pers = self.mod
        self.items = pers.load_all()
        self.list.blockSignals(True)
        self.list.clear()
        for p in self.items:
            it = QListWidgetItem(p.name + ("  (built-in)" if p.builtin else ""))
            it.setToolTip(p.about or p.name)
            self.list.addItem(it)
        self.list.blockSignals(False)
        ids = [p.id for p in self.items]
        row = ids.index(select) if select in ids else (0 if self.items else -1)
        self.list.blockSignals(True)
        self.list.setCurrentRow(row)
        self.list.blockSignals(False)
        self.select(row)

    def unsaved(self) -> bool:
        return self.cur is not None and self.b_save.isEnabled()

    def keep_edits(self):
        """Ask what to do with unsaved changes before another personality takes their place."""
        if not self.unsaved():
            return
        if QMessageBox.question(self, "Unsaved changes", f"Save the changes to '{self.cur.name}'?",
                                QMessageBox.Save | QMessageBox.Discard, QMessageBox.Save) == QMessageBox.Save:
            self.save()
        else:
            self.reload(select=self.cur.id)

    def pick(self, row):
        """The user chose a row of the list."""
        if 0 <= row < len(self.items) and self.unsaved():
            target = self.items[row].id
            self.keep_edits()                 # saving reloads the list
            self.reload(select=target)
        else:
            self.select(row)

    def select(self, row):
        if row < 0 or row >= len(self.items):
            self.cur = None
            return
        import copy
        self.cur = copy.deepcopy(self.items[row])
        self.show_current()

    def show_current(self):
        p = self.cur
        self._loading = True
        self.name.setText(p.name)
        self.about.setText(p.about)
        self.base.set_spec(f"{self.kind}:{p.base}")
        for k, w in self.widgets.items():
            _set(w, p.value(k))
        self._loading = False
        ro = p.builtin
        for w in list(self.widgets.values()) + [self.name, self.about, self.base]:
            w.setEnabled(not ro)
        self.b_del.setEnabled(not ro)
        self.b_save.setEnabled(False)
        self.b_reset.setEnabled(not ro)
        self.lock.setText("Built-in: duplicate it to make a version you can change." if ro else "")
        self.mark_changed()
        self.status.setText("")

    def mark_changed(self):
        for k, lab in self.labels.items():
            lab.setStyleSheet("font-weight: 700;" if k in self.cur.values else "")

    # ------------------------------------------------------------------ editing
    def base_changed(self):
        if self._loading or self.cur is None:
            return
        self.cur.base = self.base.spec().partition(":")[2]
        self._loading = True
        for k, w in self.widgets.items():
            _set(w, self.cur.value(k))
        self._loading = False
        self.changed()

    def changed(self, *_):
        pers = self.mod
        if self._loading or self.cur is None or self.cur.builtin:
            return
        p = self.cur
        p.name = self.name.text().strip() or "Unnamed"
        p.about = self.about.text().strip()
        vals = {}
        for k, w in self.widgets.items():
            v = _get(w)
            d = pers.default_value(p.base, k)
            kind = pers.PARAM_BY_KEY[k].kind
            if kind == "bool":
                same = bool(v) == bool(d)
            elif kind == "choice":
                same = v == d
            else:
                same = abs(float(v) - _shown(w, d)) < 1e-9      # a rounded default is not a change
            if not same:
                vals[k] = v
        p.values = vals
        self.mark_changed()
        self.b_save.setEnabled(True)
        self.status.setText("unsaved changes")

    def reset_values(self):
        if self.cur is None or self.cur.builtin:
            return
        self.cur.values = {}
        self._loading = True
        for k, w in self.widgets.items():
            _set(w, self.cur.value(k))
        self._loading = False
        self.changed()

    def _user(self):
        return [p for p in self.mod.load_all() if not p.builtin]

    def save(self):
        if self.cur is None or self.cur.builtin:
            return True
        mine = self._user()
        ids = [p.id for p in mine]
        if self.cur.id in ids:
            mine[ids.index(self.cur.id)] = self.cur
        else:
            mine.append(self.cur)
        try:
            self.mod.save_user(mine)
        except OSError as e:
            QMessageBox.warning(self, "Save failed", str(e))
            return False
        self.reload(select=self.cur.id)
        self.win.play.reload_choices()
        self.status.setText("saved")
        return True

    def new(self):
        pers = self.mod
        self.keep_edits()
        p = pers.Personality(pers.new_id(), "My personality", "strong")
        self._add(p)

    def duplicate(self):
        if self.cur is None:
            return
        pers = self.mod
        self.keep_edits()
        p = pers.Personality(pers.new_id(), f"{self.cur.name} (copy)", self.cur.base, self.cur.about,
                             dict(self.cur.values))
        self._add(p)

    def _add(self, p):
        mine = self._user() + [p]
        self.mod.save_user(mine)
        self.reload(select=p.id)
        self.win.play.reload_choices()

    def delete(self):
        if self.cur is None or self.cur.builtin:
            return
        if QMessageBox.question(self, "Delete personality", f"Delete '{self.cur.name}'?") != QMessageBox.Yes:
            return
        self.mod.save_user([p for p in self._user() if p.id != self.cur.id])
        self.reload()
        self.win.play.reload_choices()

    def play(self, other):
        if self.cur is None or not self.save():
            return
        s = self.win.settings
        s["p1"], s["p2"] = other, f"{self.mod.SPEC}:{self.cur.id}"
        s["p2_game"] = self.mod.GAME
        if other != HUMAN:
            s["p1_game"] = self.mod.GAME          # watching: the same game's search AI
        s.save()
        self.win.play.reload_choices()
        self.win.play.load_from_settings()
        self.win.play.new_game()
        self.win.tabs.setCurrentWidget(self.win.play)
