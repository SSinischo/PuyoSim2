"""Remappable keyboard controls: key name helpers and the controls window."""
from __future__ import annotations

from PySide6.QtCore import Qt, QEvent, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (QDialog, QPushButton, QGridLayout, QLabel, QDialogButtonBox, QVBoxLayout, QGroupBox,
                               QHBoxLayout, QToolButton)

from ..settings import CONTROLS, CONTROL_SLOTS, PLAY_ACTIONS

LABELS = {a: label for a, label, _ in CONTROLS}
ACTION_TIPS = {
    "hard": "Tetris: hard drop. Puyo: works only when instant drop is allowed in Settings.",
    "hold": "Tetris: put the piece in the hold box (once per piece), or swap it with the held one.",
    "toggle_trigger": "Outlines the chain that is ready to fire. The line under the field ends with how many\n"
                      "of the equally likely next pairs would fire the chain.",
    "hint": "Places your pair where the hint shows.",
    "step": "Advances the game by one move while it is paused.",
    "untimed": "Untimed: your pieces wait for you. Starts a new game.",
    "log_detail": "Cycles the decision log through off, key events, every decision and candidates.",
}
DEFAULT_KEYS = {a: list(keys) for a, _, keys in CONTROLS}
_IGNORED = {0, int(Qt.Key_unknown)}


def _as_int(k) -> int:
    return int(k.value) if hasattr(k, "value") else int(k)


def key_name(key: int) -> str:
    """Portable, saveable name of a Qt key code, e.g. 'Left', 'A', 'Esc', '+'."""
    return QKeySequence(_as_int(key)).toString(QKeySequence.PortableText)


def key_code(name: str) -> int | None:
    seq = QKeySequence.fromString(str(name), QKeySequence.PortableText)
    if seq.count() != 1:
        return None
    k = _as_int(seq[0].key())
    return None if k in _IGNORED else k


def display_name(name: str) -> str:
    k = key_code(name)
    return QKeySequence(k).toString(QKeySequence.NativeText) if k is not None else str(name)


def normalize(controls: dict | None) -> dict:
    """Every action with a list of at most CONTROL_SLOTS valid key names; no key used twice."""
    out, used = {}, set()
    for a, _, _ in CONTROLS:
        keys = (controls or {}).get(a, DEFAULT_KEYS[a])
        clean = []
        for n in keys if isinstance(keys, (list, tuple)) else []:
            k = key_code(n)
            if k is not None and k not in used and len(clean) < CONTROL_SLOTS:
                used.add(k)
                clean.append(key_name(k))
        out[a] = clean
    return out


def build_keymap(controls: dict | None) -> dict:
    """{Qt key code: action}. Keypad Enter follows Return unless it has its own binding."""
    km = {}
    for a, keys in normalize(controls).items():
        for n in keys:
            km[key_code(n)] = a
    ret, ent = _as_int(Qt.Key_Return), _as_int(Qt.Key_Enter)
    if ret in km and ent not in km:
        km[ent] = km[ret]
    return km


class KeyCaptureButton(QPushButton):
    """Shows a key; click it, then press any key to bind that key."""
    captured = Signal(int)

    def __init__(self):
        super().__init__()
        self.capturing = False
        self.name = ""
        self.setAutoDefault(False)
        self.setDefault(False)
        self.setMinimumWidth(110)
        self.setCheckable(True)
        self.setToolTip("Click, then press the key to use. Click again to cancel.")
        self.clicked.connect(self._start)

    def set_key(self, name: str):
        self.name = name
        self._show()

    def _show(self):
        self.setChecked(self.capturing)
        self.setText("Press a key..." if self.capturing else (display_name(self.name) if self.name else "-"))

    def _start(self):
        self.capturing = True
        self._show()
        self.setFocus()
        self.grabKeyboard()

    def _stop(self):
        if self.capturing:
            self.capturing = False
            self.releaseKeyboard()
        self._show()

    def event(self, e):
        if self.capturing:
            t = e.type()
            if t == QEvent.ShortcutOverride:
                e.accept()                # keep window shortcuts from firing while a key is captured
                return True
            if t == QEvent.KeyPress:
                k = e.key()
                if k not in _IGNORED:
                    self._stop()
                    self.captured.emit(int(k))
                return True
            if t == QEvent.KeyRelease:
                return True
        return super().event(e)

    def focusOutEvent(self, e):
        self._stop()
        super().focusOutEvent(e)

    def mousePressEvent(self, e):
        if self.capturing:            # a second click cancels
            self._stop()
            return
        super().mousePressEvent(e)


class ControlsDialog(QDialog):
    """Separate window for remapping every keyboard control."""

    def __init__(self, parent, settings):
        super().__init__(parent)
        self.setWindowTitle("Controls")
        self.s = settings
        self.binds = normalize(settings.d.get("controls"))
        self.buttons = {}

        groups = (("Play", [a for a, _, _ in CONTROLS if a in PLAY_ACTIONS]),
                  ("Training and game", [a for a, _, _ in CONTROLS if a not in PLAY_ACTIONS]))
        cols = QHBoxLayout()
        for title, actions in groups:
            g = QGroupBox(title)
            grid = QGridLayout(g)
            grid.setColumnStretch(0, 1)
            for row, a in enumerate(actions):
                lab = QLabel(LABELS[a])
                if a in ACTION_TIPS:
                    lab.setToolTip(ACTION_TIPS[a])
                grid.addWidget(lab, row, 0)
                btns = []
                for slot in range(CONTROL_SLOTS):
                    b = KeyCaptureButton()
                    b.captured.connect(lambda k, a=a, slot=slot: self.assign(a, slot, k))
                    grid.addWidget(b, row, 1 + slot)
                    btns.append(b)
                clr = QToolButton()
                clr.setText("Clear")
                clr.setToolTip("Remove both keys from this action")
                clr.clicked.connect(lambda _=False, a=a: self.clear(a))
                grid.addWidget(clr, row, 1 + CONTROL_SLOTS)
                self.buttons[a] = btns
            if title == "Play":
                grid.setRowStretch(len(actions), 1)
            cols.addWidget(g)

        # what the last change did; empty until something changes
        self.status = QLabel("")
        self.status.setProperty("role", "muted")
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(self.status.fontMetrics().height() + 4)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        for b in bb.buttons():
            b.setAutoDefault(False)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        bb.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self.defaults)

        lay = QVBoxLayout(self)
        lay.addLayout(cols)
        lay.addWidget(self.status)
        lay.addWidget(bb)
        self.refresh()

    def refresh(self):
        for a, btns in self.buttons.items():
            keys = self.binds.get(a, [])
            for slot, b in enumerate(btns):
                b.set_key(keys[slot] if slot < len(keys) else "")

    def assign(self, action, slot, key):
        name = key_name(key)
        moved = None
        for a, keys in self.binds.items():
            if name in keys and not (a == action and keys.index(name) == slot):
                keys.remove(name)
                if a != action:
                    moved = a
        keys = self.binds.setdefault(action, [])
        if slot < len(keys):
            keys[slot] = name
        else:
            keys.append(name)
        self.binds[action] = keys[:CONTROL_SLOTS]
        shown = display_name(name)
        self.status.setText(f"{shown} now does \"{LABELS[action]}\"" +
                            (f" (removed from \"{LABELS[moved]}\")." if moved else "."))
        self.refresh()

    def clear(self, action):
        self.binds[action] = []
        self.status.setText(f"\"{LABELS[action]}\" has no keys.")
        self.refresh()

    def defaults(self):
        self.binds = normalize(DEFAULT_KEYS)
        self.status.setText("Default keys restored (press OK to keep them).")
        self.refresh()

    def apply(self):
        self.s["controls"] = normalize(self.binds)
        self.s.save()
