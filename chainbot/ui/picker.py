"""Choosing a player: a list of players and, for the AIs that have one, a difficulty from 1 to 10."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QSizePolicy, QSlider, QVBoxLayout, QWidget

from ..ai.levels import HIGHEST, LOWEST
from ..ai.search import SCALE
from ..session import split_level
from ..tetris.search import SCALE as TSCALE

LEVEL_TIP = ("Difficulty, from 1 (beginner) to 10 (the strongest). Every step is about the same gain in strength.\n"
             "The slider moves in halves; type a number for anything between, such as 4.3.")


def level_choices(game="puyo", include_cheat=True):
    """[(spec, label)] of a game's search AI: all-round and in each style (with a difficulty), then the fixed ones."""
    kind, name, scale = ("tsearch", "Tetris AI", TSCALE) if game == "tetris" else ("search", "Search AI", SCALE)
    out = [(f"{kind}:", name)]
    out += [(f"{kind}:{k}:", f"{name} - {scale.presets[k].label}") for k in scale.styles]
    out += [(f"{kind}:{k}", f"{name} - {p.label}") for k, p in scale.presets.items()
            if k not in scale.ladder and k not in scale.styles and (include_cheat or not p.cheat)]
    return out


class PlayerPicker(QWidget):
    """``spec()`` is the chosen player as a spec ("search:6.5", "bot:<id>"). A list entry whose spec ends in ":" is
    an AI with a difficulty: the slider under the list completes it."""

    picked = Signal()           # another player was chosen
    level_changed = Signal()    # the same player at another difficulty (sent while the slider is dragged)

    def __init__(self, tip=""):
        super().__init__()
        self.combo = QComboBox()
        self.combo.setToolTip(tip)
        # long bot names must not widen the panel: the closed box elides, the list shows them whole
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(8)
        self.combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.combo.setMinimumHeight(30)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(int(LOWEST * 2), int(HIGHEST * 2))
        self.slider.setPageStep(2)
        self.box = QDoubleSpinBox()
        self.box.setRange(LOWEST, HIGHEST)
        self.box.setDecimals(1)
        self.box.setSingleStep(0.5)
        self.box.setFixedWidth(84)
        self.box.setKeyboardTracking(False)
        self.row = QWidget()
        line = QHBoxLayout(self.row)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(8)
        lab = QLabel("Difficulty")
        for w in (lab, self.slider, self.box):
            w.setToolTip(LEVEL_TIP)
        line.addWidget(lab)
        line.addWidget(self.slider, 1)
        line.addWidget(self.box)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(self.combo)
        lay.addWidget(self.row)
        for w in (self.combo, self.slider, self.box):
            w.setFocusPolicy(Qt.ClickFocus)
        self.combo.activated.connect(self._picked)
        self.slider.valueChanged.connect(lambda v: self.box.setValue(v / 2))
        self.box.valueChanged.connect(self._level)
        self._show_level()

    def set_choices(self, choices):
        """[(spec, label)]; keeps the choice when it is still there."""
        cur = self.combo.currentData()
        self.combo.blockSignals(True)
        self.combo.clear()
        for spec, label in choices:
            self.combo.addItem(label, spec)
        self.combo.setCurrentIndex(max(0, self.combo.findData(cur)))
        self.combo.blockSignals(False)
        self._show_level()

    def spec(self) -> str:
        data = self.combo.currentData() or ""
        return data + f"{round(self.box.value(), 1):g}" if data.endswith(":") else data

    def label(self) -> str:
        return self.combo.currentText() + (f", {self.box.value():g}" if self.has_level() else "")

    def has_level(self) -> bool:
        return (self.combo.currentData() or "").endswith(":")

    def set_spec(self, spec) -> bool:
        """Show a player without sending signals; False (and no change) if it is not in the list."""
        got = split_level(spec) if self.combo.findData(spec) < 0 else None
        i = self.combo.findData(got[0] if got else spec)
        if i < 0:
            return False
        self.combo.setCurrentIndex(i)
        if got:
            self._set_box(got[1])
        self._show_level()
        return True

    def _set_box(self, level):
        for w, v in ((self.box, level), (self.slider, int(round(level * 2)))):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)

    def _show_level(self):
        self.row.setVisible(self.has_level())

    def _picked(self):
        self._show_level()
        self.picked.emit()

    def _level(self, v):
        self._set_box(v)
        self.level_changed.emit()
