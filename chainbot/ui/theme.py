"""Colours, shared sizes and the application style sheet."""
from pathlib import Path

from PySide6.QtGui import QColor

BG = QColor("#12151c")
PANEL = QColor("#1b2029")
FIELD = QColor("#0c0f14")
GRID = QColor("#1f2530")
LINE = QColor("#323b4c")
INK = QColor("#e8ecf3")
INK2 = QColor("#9aa5b8")
MUTED = QColor("#5d6779")
ACCENT = QColor("#5b9df5")
GOOD = QColor("#4fc48a")
WARN = QColor("#f0b74a")
BAD = QColor("#ef6464")

# the same colours as "#rrggbb" for rich text
INK_HEX, INK2_HEX, MUTED_HEX = INK.name(), INK2.name(), MUTED.name()
ACCENT_HEX, GOOD_HEX, WARN_HEX, BAD_HEX = ACCENT.name(), GOOD.name(), WARN.name(), BAD.name()

LIST_WIDTH = 280          # the item lists at the left of the Bots and Replays pages
SIDE_WIDTH = 372          # the play screen's side panel

# blob colours 1..5, garbage 6
BLOB = {
    1: QColor("#ef5d5d"),
    2: QColor("#4fc48a"),
    3: QColor("#4f9cf0"),
    4: QColor("#f2c84b"),
    5: QColor("#a97be8"),
    6: QColor("#7c8696"),
}

# falling-block colours: 1 + piece type (I O T S Z J L), 8 = garbage
TETRO = {
    1: QColor("#3cc7e6"),
    2: QColor("#f2c94c"),
    3: QColor("#a768e0"),
    4: QColor("#5ccd62"),
    5: QColor("#ec5a58"),
    6: QColor("#4277e6"),
    7: QColor("#f0913a"),
    8: QColor("#a7aebb"),
    9: QColor("#6c7a90"),        # stack cells of a replayed board (their piece is not recorded)
}

INTENT_COLOR = {"build": ACCENT, "fire": WARN, "counter": GOOD, "kill": BAD, "survive": BAD, "harass": WARN,
                "fallback": MUTED}


def span(text, color: QColor | str, bold=False) -> str:
    """Rich-text run in one colour."""
    c = color if isinstance(color, str) else color.name()
    body = f"<b>{text}</b>" if bold else text
    return f"<span style='color:{c}'>{body}</span>"


_ICONS = (Path(__file__).resolve().parent / "icons").as_posix()

STYLE = """
QWidget { background: #12151c; color: #e8ecf3; font-family: 'Segoe UI', sans-serif; font-size: 13px; }
QMainWindow, QDialog { background: #12151c; }
QTabWidget::pane { border: 0; }
QTabBar::tab { background: #12151c; color: #9aa5b8; padding: 8px 18px; border: 0; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #e8ecf3; border-bottom: 2px solid #5b9df5; }
QTabBar::tab:hover { color: #e8ecf3; }
QGroupBox { border: 1px solid #262d3a; border-radius: 8px; margin-top: 16px; padding: 12px 10px 10px 10px; background: #1b2029; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #9aa5b8; background: transparent; }
QGroupBox QWidget { background: transparent; }
QPushButton, QToolButton { background: #262d3a; border: 1px solid #323b4c; border-radius: 6px; padding: 6px 12px; color: #e8ecf3; }
QToolButton { padding: 4px 10px; }
QPushButton:hover, QToolButton:hover { background: #303949; }
QPushButton:pressed, QToolButton:pressed, QPushButton:checked { background: #3a4558; }
QPushButton:disabled, QToolButton:disabled { color: #5d6779; background: #1b2029; border-color: #262d3a; }
QPushButton[primary="true"] { background: #2f6fd6; border-color: #3d7de4; color: white; }
QPushButton[primary="true"]:hover { background: #3d7de4; }
QPushButton[primary="true"]:disabled { background: #1b2029; color: #5d6779; border-color: #262d3a; }
QToolButton[role="help"] { background: transparent; color: #9aa5b8; border: 1px solid #323b4c; border-radius: 9px;
    padding: 0; min-width: 16px; max-width: 16px; min-height: 16px; max-height: 16px; font-size: 11px; font-weight: 600; }
QToolButton[role="help"]:hover { color: #e8ecf3; border-color: #5b9df5; background: #24344f; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { background: #0c0f14; border: 1px solid #323b4c; border-radius: 6px; padding: 4px 8px; min-height: 20px; }
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover { border-color: #46526a; }
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus { border-color: #5b9df5; }
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled { color: #5d6779; border-color: #262d3a; }
QGroupBox QComboBox, QGroupBox QSpinBox, QGroupBox QDoubleSpinBox, QGroupBox QLineEdit { background: #0c0f14; }
QComboBox { padding-right: 24px; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: center right; border: 0; width: 22px; background: transparent; }
QComboBox::down-arrow { image: url(ICONS/down.svg); width: 10px; height: 10px; }
QComboBox QAbstractItemView { background: #1b2029; selection-background-color: #2f6fd6; border: 1px solid #323b4c; outline: 0; }
QSpinBox, QDoubleSpinBox { padding-right: 22px; }
QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-origin: border; subcontrol-position: top right; width: 20px;
    border: 0; border-left: 1px solid #262d3a; border-top-right-radius: 6px; background: transparent; }
QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-origin: border; subcontrol-position: bottom right; width: 20px;
    border: 0; border-left: 1px solid #262d3a; border-bottom-right-radius: 6px; background: transparent; }
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover { background: #262d3a; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url(ICONS/up.svg); width: 9px; height: 9px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url(ICONS/down.svg); width: 9px; height: 9px; }
QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #46526a; border-radius: 4px; background: #0c0f14; }
QCheckBox::indicator:hover { border-color: #5b9df5; }
QCheckBox::indicator:checked { background: #2f6fd6; border-color: #3d7de4; image: url(ICONS/check.svg); }
QCheckBox::indicator:disabled { border-color: #3a4354; background: #161a22; }
QCheckBox::indicator:checked:disabled { background: #262d3a; }
QCheckBox:disabled { color: #5d6779; }
QPlainTextEdit, QTextEdit, QTextBrowser, QListWidget, QTableWidget { background: #0c0f14; border: 1px solid #262d3a; border-radius: 6px; }
QGroupBox QPlainTextEdit, QGroupBox QListWidget, QGroupBox QTableWidget { background: #0c0f14; }
QListWidget { outline: 0; }
QListWidget::item { padding: 8px; border-bottom: 1px solid #1b2029; }
QListWidget::item:hover { background: #161b24; }
QListWidget::item:selected { background: #24344f; color: #e8ecf3; }
QHeaderView::section { background: #1b2029; color: #9aa5b8; border: 0; padding: 5px; }
QTableWidget { gridline-color: #1f2530; }
QTableWidget::item:selected { background: #24344f; }
QProgressBar { background: #0c0f14; border: 1px solid #262d3a; border-radius: 5px; text-align: center; min-height: 18px; color: #e8ecf3; }
QProgressBar::chunk { background: #2f6fd6; border-radius: 4px; }
QSlider::groove:horizontal { height: 4px; background: #323b4c; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #2f6fd6; border-radius: 2px; }
QSlider::handle:horizontal { background: #5b9df5; width: 14px; margin: -6px 0; border-radius: 7px; }
QSlider::handle:horizontal:disabled { background: #5d6779; }
QScrollBar:vertical { background: transparent; width: 10px; }
QScrollBar::handle:vertical { background: #323b4c; border-radius: 5px; min-height: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QScrollBar:horizontal { background: transparent; height: 10px; }
QScrollBar::handle:horizontal { background: #323b4c; border-radius: 5px; min-width: 24px; }
QMenuBar { background: #12151c; }
QMenuBar::item:selected { background: #262d3a; }
QMenu { background: #1b2029; border: 1px solid #323b4c; }
QMenu::item { padding: 6px 24px; }
QMenu::item:selected { background: #2f6fd6; }
QToolTip { background: #1b2029; color: #e8ecf3; border: 1px solid #323b4c; padding: 6px; }
QLabel[role="muted"] { color: #9aa5b8; }
QLabel[role="title"] { font-size: 16px; font-weight: 600; }
QLabel[role="section"] { color: #9aa5b8; font-weight: 600; }
QFrame[role="tile"] { background: #0c0f14; border: 1px solid #1f2530; border-radius: 8px; }
QFrame[role="tile"] QLabel { background: transparent; }
QLabel[role="chip"] { background: #0c0f14; border: 1px solid #262d3a; border-radius: 10px; padding: 3px 10px; color: #5d6779; }
QLabel[role="chip"][state="done"] { color: #9aa5b8; }
QLabel[role="chip"][state="now"] { color: #e8ecf3; border-color: #5b9df5; background: #1c2a40; }
QLabel[role="chip"][state="off"] { color: #3e4757; border-style: dashed; }
QSplitter::handle { background: #12151c; }
""".replace("ICONS", _ICONS)
