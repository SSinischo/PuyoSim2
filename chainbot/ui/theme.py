"""Colours, shared sizes and the application style sheet."""
from pathlib import Path

from PySide6.QtGui import QColor

BG = QColor("#0f131b")
PANEL = QColor("#171c26")
FIELD = QColor("#0a0e16")
GRID = QColor("#1c2433")
LINE = QColor("#2c3649")
INK = QColor("#ecf0f7")
INK2 = QColor("#94a3bc")
MUTED = QColor("#5d6b82")
ACCENT = QColor("#4f8ff7")
GOOD = QColor("#3fd18b")
WARN = QColor("#f5bc47")
BAD = QColor("#f05a5e")

# the same colours as "#rrggbb" for rich text
INK_HEX, INK2_HEX, MUTED_HEX = INK.name(), INK2.name(), MUTED.name()
ACCENT_HEX, GOOD_HEX, WARN_HEX, BAD_HEX = ACCENT.name(), GOOD.name(), WARN.name(), BAD.name()

LIST_WIDTH = 280          # the item lists at the left of the Bots and Replays pages
SIDE_WIDTH = 376          # the play screen's side panel

# blob colours 1..5, garbage 6
BLOB = {
    1: QColor("#f04854"),
    2: QColor("#34c769"),
    3: QColor("#3b8df5"),
    4: QColor("#f5c531"),
    5: QColor("#a55eea"),
    6: QColor("#9cb0c9"),
}

# falling-block colours: 1 + piece type (I O T S Z J L), 8 = garbage
TETRO = {
    1: QColor("#38cbe8"),
    2: QColor("#f5cb42"),
    3: QColor("#a962eb"),
    4: QColor("#4fd466"),
    5: QColor("#f05458"),
    6: QColor("#4078f2"),
    7: QColor("#f28d35"),
    8: QColor("#9aa6b8"),
    9: QColor("#677790"),        # stack cells of a replayed board (their piece is not recorded)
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
QWidget { background: #0f131b; color: #ecf0f7; font-family: 'Segoe UI', sans-serif; font-size: 13px; }
QMainWindow, QDialog { background: #0f131b; }
QTabWidget::pane { border: 0; border-top: 1px solid #1e2636; }
QTabBar { background: #0f131b; }
QTabBar::tab { background: transparent; color: #8fa0bc; padding: 9px 20px; border: 0;
    border-bottom: 2px solid transparent; font-weight: 500; }
QTabBar::tab:selected { color: #ecf0f7; border-bottom: 2px solid #4f8ff7; font-weight: 600; }
QTabBar::tab:hover { color: #ecf0f7; background: #151b26; }
QGroupBox { border: 1px solid #242d3e; border-radius: 10px; margin-top: 24px; padding: 14px 12px 12px 12px;
    background: #171c26; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; top: 3px; left: 4px;
    padding: 0 2px; color: #8fa0bc; background: transparent; font-size: 12px; font-weight: 600; }
QGroupBox QWidget { background: transparent; }
QPushButton, QToolButton { background: #222a38; border: 1px solid #303b4f; border-radius: 7px;
    padding: 6px 12px; color: #ecf0f7; font-weight: 500; }
QToolButton { padding: 4px 10px; }
QPushButton:hover, QToolButton:hover { background: #2b3547; border-color: #41506b; }
QPushButton:pressed, QToolButton:pressed, QPushButton:checked { background: #344056; border-color: #4f8ff7; }
QPushButton:disabled, QToolButton:disabled { color: #566378; background: #141922; border-color: #202836; }
QPushButton[primary="true"] {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3e7ff0, stop:1 #2b66d4);
    border: 1px solid #5290f7; color: #ffffff; font-weight: 600;
}
QPushButton[primary="true"]:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #4d8cf7, stop:1 #3672e0);
    border-color: #6ba2fa;
}
QPushButton[primary="true"]:pressed { background: #265bc0; }
QPushButton[primary="true"]:disabled { background: #141922; color: #566378; border-color: #202836; }
QToolButton[role="help"] { background: #171c26; color: #8fa0bc; border: 1px solid #2e394d; border-radius: 9px;
    padding: 0; min-width: 18px; max-width: 18px; min-height: 18px; max-height: 18px; font-size: 11px; font-weight: 700; }
QToolButton[role="help"]:hover { color: #ecf0f7; border-color: #4f8ff7; background: #20314d; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { background: #0b0f16; border: 1px solid #2a3447; border-radius: 7px;
    padding: 4px 9px; min-height: 20px; }
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover { border-color: #42526e; }
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus { border-color: #4f8ff7; }
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled { color: #566378; border-color: #1f2634; }
QGroupBox QComboBox, QGroupBox QSpinBox, QGroupBox QDoubleSpinBox, QGroupBox QLineEdit { background: #0b0f16; }
QComboBox { padding-right: 26px; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: center right; border: 0; width: 22px; background: transparent; }
QComboBox::down-arrow { image: url(ICONS/down.svg); width: 10px; height: 10px; }
QComboBox QAbstractItemView { background: #171c26; selection-background-color: #2b66d4; border: 1px solid #303b4f;
    border-radius: 6px; padding: 3px; outline: 0; }
QSpinBox, QDoubleSpinBox { padding-right: 22px; }
QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-origin: border; subcontrol-position: top right; width: 20px;
    border: 0; border-left: 1px solid #242d3e; border-top-right-radius: 7px; background: transparent; }
QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-origin: border; subcontrol-position: bottom right; width: 20px;
    border: 0; border-left: 1px solid #242d3e; border-bottom-right-radius: 7px; background: transparent; }
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover { background: #222a38; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url(ICONS/up.svg); width: 9px; height: 9px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url(ICONS/down.svg); width: 9px; height: 9px; }
QCheckBox { spacing: 8px; padding: 2px 0; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #3e4c66; border-radius: 4px; background: #0b0f16; }
QCheckBox::indicator:hover { border-color: #4f8ff7; }
QCheckBox::indicator:checked { background: #2f6fd6; border-color: #4f8ff7; image: url(ICONS/check.svg); }
QCheckBox::indicator:disabled { border-color: #2f3848; background: #131822; }
QCheckBox::indicator:checked:disabled { background: #242d3e; }
QCheckBox:disabled { color: #566378; }
QPlainTextEdit, QTextEdit, QTextBrowser, QListWidget, QTableWidget { background: #0b0f16; border: 1px solid #242d3e; border-radius: 7px; }
QGroupBox QPlainTextEdit, QGroupBox QListWidget, QGroupBox QTableWidget { background: #0b0f16; }
QListWidget { outline: 0; }
QListWidget::item { padding: 8px 10px; border-bottom: 1px solid #171c26; }
QListWidget::item:hover { background: #141a24; }
QListWidget::item:selected { background: #21324f; color: #ecf0f7; }
QHeaderView::section { background: #171c26; color: #8fa0bc; border: 0; padding: 6px; font-weight: 600; }
QTableWidget { gridline-color: #1c2433; }
QTableWidget::item:selected { background: #21324f; }
QProgressBar { background: #0b0f16; border: 1px solid #242d3e; border-radius: 6px; text-align: center; min-height: 18px; color: #ecf0f7; }
QProgressBar::chunk { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2b66d4, stop:1 #4f8ff7); border-radius: 5px; }
QSlider::groove:horizontal { height: 4px; background: #2c3649; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #4f8ff7; border-radius: 2px; }
QSlider::handle:horizontal { background: #649ef9; width: 14px; margin: -5px 0; border-radius: 7px; }
QSlider::handle:horizontal:disabled { background: #566378; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 2px 0; }
QScrollBar::handle:vertical { background: #2c3649; border-radius: 4px; min-height: 28px; }
QScrollBar::handle:vertical:hover { background: #3e4c66; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QScrollBar:horizontal { background: transparent; height: 8px; margin: 0 2px; }
QScrollBar::handle:horizontal { background: #2c3649; border-radius: 4px; min-width: 28px; }
QScrollBar::handle:horizontal:hover { background: #3e4c66; }
QMenuBar { background: #0f131b; border-bottom: 1px solid #1b2230; padding: 2px 4px; }
QMenuBar::item { padding: 4px 10px; border-radius: 4px; }
QMenuBar::item:selected { background: #222a38; }
QMenu { background: #171c26; border: 1px solid #303b4f; border-radius: 6px; padding: 4px; }
QMenu::item { padding: 6px 24px; border-radius: 4px; }
QMenu::item:selected { background: #2b66d4; }
QToolTip { background: #171c26; color: #ecf0f7; border: 1px solid #36445c; border-radius: 6px; padding: 6px 8px; }
QLabel[role="muted"] { color: #8fa0bc; }
QLabel[role="title"] { font-size: 16px; font-weight: 600; }
QLabel[role="section"] { color: #8fa0bc; font-weight: 600; }
QFrame[role="tile"] { background: #0b0f16; border: 1px solid #1e2636; border-radius: 8px; }
QFrame[role="tile"] QLabel { background: transparent; }
QLabel[role="chip"] { background: #0b0f16; border: 1px solid #242d3e; border-radius: 10px; padding: 3px 10px; color: #5d6b82; }
QLabel[role="chip"][state="done"] { color: #8fa0bc; }
QLabel[role="chip"][state="now"] { color: #ecf0f7; border-color: #4f8ff7; background: #192944; }
QLabel[role="chip"][state="off"] { color: #3e4757; border-style: dashed; }
QSplitter::handle { background: #0f131b; }
""".replace("ICONS", _ICONS)
