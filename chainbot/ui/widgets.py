"""Small shared widgets: help buttons and windows, sections, stat tiles, a reflowing grid, bar rows
and a label that elides instead of widening its parent."""
from __future__ import annotations

import math

from PySide6.QtCore import Qt, QRectF, QSize, QPointF
from PySide6.QtGui import QPainter, QColor
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFrame, QGroupBox, QLabel, QSizePolicy, QTextBrowser,
                               QToolButton, QVBoxLayout, QWidget)

from . import theme
from .board import font


class HelpDialog(QDialog):
    """A window of explanation text (rich text), opened from a help button."""

    def __init__(self, parent, title, html):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(620, 520)
        view = QTextBrowser()
        view.setOpenExternalLinks(False)
        view.setFrameShape(QFrame.NoFrame)
        view.setHtml(f"<div style='line-height:135%'>{html}</div>")
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(view, 1)
        lay.addWidget(bb)


class HelpButton(QToolButton):
    """A small round "?" button: hovering shows a short tip, clicking opens the full help.

    ``html`` is the help text or a callable returning it (for help that includes live numbers)."""

    def __init__(self, title, html, tip=None, parent=None):
        super().__init__(parent)
        self.title = title
        self.html = html
        self.setText("?")
        self.setProperty("role", "help")
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)
        self.setToolTip(tip or f"About {title.lower()} (click for details)")
        self.clicked.connect(self.open)

    def open(self):
        html = self.html() if callable(self.html) else self.html
        HelpDialog(self.window(), self.title, html).exec()


class Section(QGroupBox):
    """A group box with an optional "?" help button in its top-right corner, on the title line."""

    def __init__(self, title, help_html=None, help_tip=None):
        super().__init__(title.replace("&", "&&"))      # Qt would read a single "&" as a keyboard mnemonic
        self.help = None
        if help_html is not None:
            self.set_help(help_html, help_tip)

    def set_help(self, html, tip=None):
        if self.help is None:
            self.help = HelpButton(self.title().replace("&&", "&"), html, tip, self)
        else:
            self.help.html = html
            if tip:
                self.help.setToolTip(tip)
        self._place()

    def _place(self):
        if self.help is not None:
            self.help.adjustSize()
            # sit cleanly inside the 24px top margin strip above the card border
            self.help.move(self.width() - self.help.width() - 4, 2)
            self.help.raise_()

    def showEvent(self, e):
        super().showEvent(e)
        self._place()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._place()


class ElideCombo(QComboBox):
    """A drop-down for long names: the closed box elides instead of widening its panel, the open list is as wide as
    its longest entry (Qt makes it as narrow as the box)."""

    def __init__(self, chars=8):
        super().__init__()
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(chars)

    def showPopup(self):
        v = self.view()
        v.setMinimumWidth(max(self.width(), v.sizeHintForColumn(0) + v.verticalScrollBar().sizeHint().width() + 12))
        super().showPopup()


class ElideLabel(QLabel):
    """One line of plain text that elides at the right instead of forcing its parent wider. The
    whole text is in the tooltip whenever it does not fit (or ``tip``, when one is given)."""

    def __init__(self, text=""):
        super().__init__()
        self._full = ""
        self._tip = None
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.setMinimumWidth(40)
        self.setText(text)

    def setText(self, text, tip=None):
        self._full = text or ""
        self._tip = tip
        self._update()

    def text(self):
        return self._full

    def _update(self):
        fm = self.fontMetrics()
        shown = fm.elidedText(self._full, Qt.ElideRight, max(10, self.width()))
        if shown != super().text():
            super().setText(shown)
        self.setToolTip(self._tip if self._tip else (self._full if shown != self._full else ""))

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() in (e.Type.FontChange, e.Type.StyleChange):
            self._update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._update()

    def minimumSizeHint(self):
        return QSize(40, super().minimumSizeHint().height())


class StatTile(QFrame):
    """A labelled number: small caption, the value, and an optional sub-line."""

    def __init__(self, caption, tip=""):
        super().__init__()
        self.setProperty("role", "tile")
        self.cap = QLabel(caption.upper())
        self.cap.setStyleSheet(f"color:{theme.MUTED_HEX}; font-size:10px; font-weight:600; letter-spacing:0.5px;")
        self.val = QLabel("-")
        self.val.setStyleSheet("font-size:17px; font-weight:600;")
        self.sub = QLabel("")
        self.sub.setStyleSheet(f"color:{theme.INK2_HEX}; font-size:11px;")
        for lab in (self.cap, self.val, self.sub):
            lab.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 4, 10, 4)       # (more would cut the letters below the line)
        lay.setSpacing(0)
        lay.addWidget(self.cap)
        lay.addWidget(self.val)
        lay.addWidget(self.sub)
        if tip:
            self.setToolTip(tip)

    def set(self, value, sub="", color: QColor | None = None):
        self.val.setText(str(value))
        self.val.setStyleSheet("font-size:17px; font-weight:600;" + (f" color:{color.name()};" if color else ""))
        self.sub.setText(sub)


class FlowGrid(QWidget):
    """Children of equal size in as many columns as fit (at least ``min_w`` wide each). Rows are
    balanced, so 8 tiles in a width for 6 become two rows of 4."""

    def __init__(self, min_w, row_h, spacing=8, max_cols=None, hspacing=None):
        super().__init__()
        self.min_w = min_w
        self.row_h = row_h
        self.spacing = spacing                 # between rows
        self.hspacing = spacing if hspacing is None else hspacing   # between columns
        self.max_cols = max_cols
        self.items = []
        sp = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        sp.setHeightForWidth(True)
        self.setSizePolicy(sp)

    def add(self, w):
        w.setParent(self)
        self.items.append(w)
        self._relayout()
        return w

    def visible_items(self):
        return [w for w in self.items if not w.isHidden()]

    def _cols(self, width):
        n = len(self.visible_items())
        if n == 0:
            return 1
        fit = max(1, (width + self.hspacing) // (self.min_w + self.hspacing))
        if self.max_cols:
            fit = min(fit, self.max_cols)
        fit = min(fit, n)
        rows = math.ceil(n / fit)
        return math.ceil(n / rows)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        n = len(self.visible_items())
        if n == 0:
            return 0
        rows = math.ceil(n / self._cols(width))
        return rows * self.row_h + (rows - 1) * self.spacing

    def sizeHint(self):
        w = self.min_w * 3 + self.hspacing * 2
        return QSize(w, self.heightForWidth(w))

    def minimumSizeHint(self):
        return QSize(self.min_w, self.row_h)

    def _relayout(self):
        width = max(1, self.width())
        vis = self.visible_items()
        cols = self._cols(width)
        cw = (width - (cols - 1) * self.hspacing) / cols
        for k, w in enumerate(vis):
            r, c = divmod(k, cols)
            w.setGeometry(int(round(c * (cw + self.hspacing))), r * (self.row_h + self.spacing),
                          int(round(cw)), self.row_h)
        self.updateGeometry()

    def set_visible(self, w, on):
        if w.isHidden() == (not on):
            return
        w.setVisible(on)
        self._relayout()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._relayout()


class BarRow(QWidget):
    """label  [=====      ]  62% (32): a share drawn as a bar, coloured by how good it is."""

    def __init__(self):
        super().__init__()
        self.label = ""
        self.value = None
        self.text = ""
        self.setMinimumHeight(20)

    def set(self, label, value, text="", tip=""):
        if (label, value, text) != (self.label, self.value, self.text):
            self.label, self.value, self.text = label, value, text
            self.update()
        self.setToolTip(tip)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        lab_w = min(130, w * 0.38)
        p.setFont(font(11))
        txt_w = max(34, p.fontMetrics().horizontalAdvance(self.text) + 4)
        p.setFont(font(12))
        p.setPen(theme.INK)
        p.drawText(QRectF(0, 0, lab_w - 6, h), Qt.AlignLeft | Qt.AlignVCenter,
                   p.fontMetrics().elidedText(self.label, Qt.ElideRight, int(lab_w - 6)))
        bar = QRectF(lab_w, h / 2 - 4, max(10, w - lab_w - txt_w - 8), 8)
        p.setPen(Qt.NoPen)
        p.setBrush(theme.GRID)
        p.drawRoundedRect(bar, 4, 4)
        if self.value is not None:
            v = max(0.0, min(1.0, float(self.value)))
            col = theme.GOOD if v >= 0.6 else (theme.WARN if v >= 0.4 else theme.BAD)
            p.setBrush(col)
            if v > 0:
                p.drawRoundedRect(QRectF(bar.left(), bar.top(), max(8.0, bar.width() * v), bar.height()), 4, 4)
            mid = bar.left() + bar.width() / 2           # the 50% mark
            p.setPen(QColor(theme.MUTED))
            p.drawLine(QPointF(mid, bar.top() - 2), QPointF(mid, bar.bottom() + 2))
        p.setPen(theme.INK2)
        p.setFont(font(11))
        p.drawText(QRectF(w - txt_w, 0, txt_w, h), Qt.AlignRight | Qt.AlignVCenter, self.text)
        p.end()
