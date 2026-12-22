"""The console-link window: live picture with what was recognised drawn over it, calibration by
clicking, a controller test, and the bot's controls. Runs beside the ChainBot app, not inside it.

    .venv\\Scripts\\python run_switch.py
"""
from __future__ import annotations

import sys
import threading
import time

import cv2
from PySide6.QtCore import Qt, QTimer, QRectF, QPointF, Signal
from PySide6.QtGui import QImage, QPainter, QColor, QPen, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QGridLayout, QGroupBox,
                               QLabel, QPushButton, QComboBox, QSpinBox, QLineEdit, QPlainTextEdit, QCheckBox,
                               QFileDialog, QScrollArea)

from chainbot.ai import search
from chainbot.nn.store import BotStore
from chainbot.rules import W, VIS
from chainbot.session import make_agent
from chainbot.ui import theme
from chainbot.ui.picker import PlayerPicker
from chainbot.ui.play import player_choices

from . import CANON_W, CANON_H
from .bot import SwitchBot
from .capture import Grabber, make_source, SimSource
from .sim import LINK_FRAMES as SIM_LINK_FRAMES
from .config import Config, DEFAULTS
from .controller import make_controller, ACTIONS
from .layout import Layout, square

# the app's own blob colours; magenta marks a cell that could not be recognised
KIND_COLOR = {0: QColor(theme.GRID), **{k: QColor(c) for k, c in theme.BLOB.items()}, -1: QColor(255, 0, 255)}
KIND_NAMES = ["empty", "red", "green", "blue", "yellow", "purple", "garbage"]
SOURCES = [("sim", "Simulated console"), ("simcam", "Simulated console through a camera"),
           ("camera", "Camera / capture card"), ("video", "Video file")]
MODES = [("watch", "Watch (read the screen only)"), ("advise", "Advise (show the AI's move)"),
         ("play", "Play (press the buttons)"), ("probe", "Measure timing (presses buttons)")]


class VideoView(QWidget):
    """Shows a frame and reports clicks in fractions of the frame."""
    clicked = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(640, 360)
        self.image = None
        self.overlay = None            # callable(painter, rect) drawing in widget coordinates
        self._rect = QRectF()

    def set_frame(self, bgr):
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), theme.BG)
        if self.image is None:
            p.setPen(theme.INK2)
            p.drawText(self.rect(), Qt.AlignCenter, "No picture yet. Choose a source and press Connect.")
            return
        iw, ih = self.image.width(), self.image.height()
        s = min(self.width() / iw, self.height() / ih)
        self._rect = QRectF((self.width() - iw * s) / 2, (self.height() - ih * s) / 2, iw * s, ih * s)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(self._rect, self.image)
        if self.overlay:
            p.setRenderHint(QPainter.Antialiasing)
            self.overlay(p, self._rect)

    def mousePressEvent(self, e):
        r = self._rect
        if r.width() > 0 and r.contains(e.position()):
            self.clicked.emit((e.position().x() - r.x()) / r.width(), (e.position().y() - r.y()) / r.height())


class PumpThread(threading.Thread):
    """Keeps button timing independent of the camera's frame rate."""

    def __init__(self, window):
        super().__init__(name="pad-pump", daemon=True)
        self.window = window
        self.stop = False

    def run(self):
        while not self.stop:
            bot = self.window.bot
            if bot is not None and self.window.armed:
                try:
                    bot.pump()
                except Exception:
                    pass
            time.sleep(0.002)


class LinkWindow(QMainWindow):
    def __init__(self, cfg: Config | None = None):
        super().__init__()
        self.setWindowTitle("ChainBot console link")
        self.cfg = cfg or Config.load()
        self.store = BotStore()
        self.grabber = None
        self.source = None
        self.controller = None
        self.bot = None
        self.armed = False
        self.click_mode = None           # (name, points collected)
        self.raw = None
        self.show_raw = False
        self._log_len = 0
        self._build()
        w, h = self.cfg["ui"].get("window", [1380, 860])
        self.resize(w, h)
        self.pump = PumpThread(self)
        self.pump.start()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(4)
        QShortcut(QKeySequence(Qt.Key_F9), self, activated=self.toggle_armed)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=lambda: self.set_armed(False))

    # ------------------------------------------------------------------ layout of the window
    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        lay = QHBoxLayout(root)
        left = QVBoxLayout()
        self.view = VideoView()
        self.view.overlay = self.draw_overlay
        self.view.clicked.connect(self.on_click)
        left.addWidget(self.view, 1)
        self.status = QLabel("Not connected")
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(40)
        left.addWidget(self.status)
        self.hint = QLabel("")
        self.hint.setStyleSheet(f"color:{theme.WARN_HEX}")
        self.hint.setWordWrap(True)
        left.addWidget(self.hint)
        lay.addLayout(left, 1)

        side = QWidget()
        sl = QVBoxLayout(side)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(side)
        scroll.setFixedWidth(440)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sl.setContentsMargins(0, 0, 14, 0)
        scroll.setFrameShape(QScrollArea.NoFrame)
        lay.addWidget(scroll)

        # -- source
        g = QGroupBox("1  Picture")
        gl = QGridLayout(g)
        self.src = QComboBox()
        for key, label in SOURCES:
            self.src.addItem(label, key)
        self.dev = QSpinBox()
        self.dev.setRange(0, 16)
        self.dev.setValue(int(self.cfg["capture"]["device"]))
        self.backend = QComboBox()
        self.backend.addItems(["any", "dshow", "msmf"])
        self.backend.setCurrentText(self.cfg["capture"]["backend"])
        self.path = QLineEdit(self.cfg["capture"]["path"])
        browse = QPushButton("...")
        browse.setFixedWidth(34)
        browse.clicked.connect(self.browse_video)
        connect = QPushButton("Connect")
        connect.setProperty("primary", True)
        connect.clicked.connect(self.connect_source)
        self.src.setToolTip("Where the picture comes from: the built-in simulator, a capture device or a video")
        self.dev.setToolTip("Capture device number (Camera source)")
        self.backend.setToolTip("Capture backend: try dshow or msmf if 'any' gives no picture")
        self.path.setToolTip("Recorded game to play back (Video file source)")
        browse.setToolTip("Choose a video file")
        gl.addWidget(QLabel("Source"), 0, 0)
        gl.addWidget(self.src, 0, 1, 1, 3)
        gl.addWidget(QLabel("Device"), 1, 0)
        gl.addWidget(self.dev, 1, 1)
        gl.addWidget(self.backend, 1, 2, 1, 2)
        gl.addWidget(QLabel("File"), 2, 0)
        gl.addWidget(self.path, 2, 1, 1, 2)
        gl.addWidget(browse, 2, 3)
        gl.addWidget(connect, 3, 0, 1, 4)
        kind = self.cfg["capture"]["kind"]
        self.src.setCurrentIndex(max(0, self.src.findData(kind)))
        sl.addWidget(g)

        # -- calibration
        g = QGroupBox("2  Calibration")
        gl = QGridLayout(g)
        b = QPushButton("Screen corners")
        b.setToolTip("Click the four corners of the console's screen in the raw picture\n"
                     "(top-left, top-right, bottom-right, bottom-left)")
        b.clicked.connect(lambda: self.begin_clicks("corners"))
        gl.addWidget(b, 0, 0, 1, 2)
        b = QPushButton("Whole frame")
        b.setToolTip("The picture is the console's screen already: use the whole frame")
        b.clicked.connect(self.reset_corners)
        gl.addWidget(b, 0, 2, 1, 2)
        for i in range(2):
            b = QPushButton(f"Field {i + 1}")
            b.setToolTip(f"Click the top-left and bottom-right corners of field {i + 1}'s visible 6x12 cells")
            b.clicked.connect(lambda _=False, i=i: self.begin_clicks(f"field{i}"))
            gl.addWidget(b, 1, i * 2, 1, 2)
            b = QPushButton(f"Next {i + 1}")
            b.setToolTip(f"Click the upper and lower blob of player {i + 1}'s first waiting pair,\n"
                         "then of the second waiting pair (4 clicks)")
            b.clicked.connect(lambda _=False, i=i: self.begin_clicks(f"next{i}"))
            gl.addWidget(b, 2, i * 2, 1, 2)
        self.kind = QComboBox()
        self.kind.addItems(KIND_NAMES)
        self.kind.setCurrentIndex(1)
        self.kind.setToolTip("The colour that samples teach")
        self.sample = QCheckBox("Click to sample this colour")
        self.sample.setToolTip("While on, every click on the picture teaches the chosen colour\n"
                               "(click the middle of a blob, or of an empty cell)")
        self.sample.toggled.connect(lambda on: self.begin_clicks("sample") if on else self.end_clicks())
        clear = QPushButton("Forget samples")
        clear.setToolTip("Forget every sample taught for the chosen colour")
        clear.clicked.connect(self.clear_kind)
        gl.addWidget(self.kind, 3, 0, 1, 2)
        gl.addWidget(clear, 3, 2, 1, 2)
        gl.addWidget(self.sample, 4, 0, 1, 4)
        self.grid_box = QCheckBox("Draw recognition")
        self.grid_box.setChecked(bool(self.cfg["ui"].get("show_grid", True)))
        self.raw_box = QCheckBox("Show raw camera")
        self.raw_box.toggled.connect(self.set_raw)
        gl.addWidget(self.grid_box, 5, 0, 1, 2)
        gl.addWidget(self.raw_box, 5, 2, 1, 2)
        save = QPushButton("Save settings")
        save.clicked.connect(self.save)
        gl.addWidget(save, 6, 0, 1, 4)
        sl.addWidget(g)

        # -- controller
        g = QGroupBox("3  Controller")
        gl = QGridLayout(g)
        self.ckind = QComboBox()
        for key, label in (("null", "None (dry run)"), ("sim", "Simulated console"), ("serial", "Serial adapter"),
                           ("tcp", "Network bridge")):
            self.ckind.addItem(label, key)
        self.ckind.setCurrentIndex(max(0, self.ckind.findData(self.cfg["controller"]["kind"])))
        self.port = QLineEdit(self.cfg["controller"]["port"])
        self.host = QLineEdit(f"{self.cfg['controller']['host']}:{self.cfg['controller']['tcp_port']}")
        cc = QPushButton("Connect")
        cc.setProperty("primary", True)
        cc.clicked.connect(self.connect_controller)
        self.ckind.setToolTip("How button presses reach the console (None: a dry run that presses nothing)")
        self.port.setToolTip("Serial port of the adapter, e.g. COM5")
        self.host.setToolTip("host:port of the network bridge")
        gl.addWidget(self.ckind, 0, 0, 1, 3)
        gl.addWidget(cc, 0, 3, 1, 2)
        gl.addWidget(QLabel("Port"), 1, 0)
        gl.addWidget(self.port, 1, 1, 1, 1)
        gl.addWidget(QLabel("Host"), 1, 2)
        gl.addWidget(self.host, 1, 3, 1, 2)
        tests = QHBoxLayout()               # equal widths, independent of the Port/Host columns
        tests.setSpacing(6)
        for a in ACTIONS:
            b = QPushButton(a)
            b.setToolTip(f"Test: press {a} once")
            b.clicked.connect(lambda _=False, a=a: self.test_action(a))
            tests.addWidget(b, 1)
        gl.addLayout(tests, 2, 0, 1, 5)
        self.cstatus = QLabel("not connected")
        self.cstatus.setWordWrap(True)
        gl.addWidget(self.cstatus, 3, 0, 1, 5)
        sl.addWidget(g)

        # -- bot
        g = QGroupBox("4  Bot")
        gl = QGridLayout(g)
        self.player = PlayerPicker("The AI that reads the screen and decides")
        self.player.set_choices(player_choices(self.store, include_cheat=False))
        self.player.set_spec(self.cfg["bot"]["spec"])
        self.player.slider.setTracking(False)        # one new bot when the slider is let go, not one per step
        self.player.picked.connect(self.rebuild_bot)
        self.player.level_changed.connect(self.rebuild_bot)
        self.mode = QComboBox()
        for key, label in MODES:
            self.mode.addItem(label, key)
        self.mode.setCurrentIndex(max(0, self.mode.findData(self.cfg["bot"]["mode"])))
        self.mode.currentIndexChanged.connect(self.mode_changed)
        self.side = QComboBox()
        self.side.addItems(["We are the left field", "We are the right field"])
        self.side.setCurrentIndex(int(self.cfg["bot"]["side"]))
        self.side.currentIndexChanged.connect(self.rebuild_bot)
        self.think = QSpinBox()
        self.think.setRange(20, 2000)
        self.think.setSuffix(" ms")
        self.think.setToolTip("How long the AI may think about each pair")
        self.mode.setToolTip("Watch and Advise never press buttons. Play and Measure timing press them\n"
                             "only while armed (F9; F9 or Esc disarms).")
        self.side.setToolTip("Which field on the console is ours")
        self.think.setValue(int(self.cfg["bot"]["think_ms"]))
        self.think.valueChanged.connect(lambda v: self.cfg["bot"].__setitem__("think_ms", int(v)))
        self.arm = QPushButton("Buttons are NOT being pressed  (F9)")
        self.arm.setCheckable(True)
        self.arm.setMinimumHeight(38)
        self.arm.toggled.connect(self.set_armed)
        self.use_timing = QPushButton("Use the measured timing")
        self.use_timing.setToolTip("Apply the input timing measured in 'Measure timing' mode\n"
                                   "(let it press buttons for about ten pairs first)")
        self.use_timing.clicked.connect(self.apply_timing)
        for row, (label, w) in enumerate((("Player", self.player), ("Mode", self.mode), ("Side", self.side),
                                          ("Think", self.think))):
            lab = QLabel(label)
            lab.setToolTip(w.toolTip())
            gl.addWidget(lab, row, 0)
            gl.addWidget(w, row, 1)
        gl.setColumnStretch(1, 1)
        gl.addWidget(self.arm, 4, 0, 1, 2)
        gl.addWidget(self.use_timing, 5, 0, 1, 2)
        self.stats = QLabel("")
        self.stats.setWordWrap(True)
        self.stats.setProperty("role", "muted")
        gl.addWidget(self.stats, 6, 0, 1, 2)
        sl.addWidget(g)

        self.logbox = QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setMinimumHeight(150)
        sl.addWidget(self.logbox, 1)

    # ------------------------------------------------------------------ connecting things
    def note(self, text):
        self.logbox.appendPlainText(text)

    def browse_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Recorded game", "", "Video (*.mp4 *.mkv *.avi *.mov);;All files (*)")
        if path:
            self.path.setText(path)

    def connect_source(self):
        kind = self.src.currentData()
        c = self.cfg["capture"]
        c["kind"] = "sim" if kind in ("sim", "simcam") else kind
        c["device"] = self.dev.value()
        c["backend"] = self.backend.currentText()
        c["path"] = self.path.text()
        self.set_armed(False)
        if self.grabber is not None:
            self.grabber.close()
            self.grabber = None
        try:
            opponent = make_agent("search:hard", self.store) if kind in ("sim", "simcam") else None
            self.source = make_source(c, opponent=opponent, sim_camera=(kind == "simcam"),
                                      button_map=self.cfg["controller"]["map"])
        except Exception as e:
            self.source = None
            self.status.setText(f"Could not open the source: {e}")
            self.note(f"source: {e}")
            return
        if isinstance(self.source, SimSource):
            # the simulated console has its own layout, pace and, through its camera, its own corners
            self.cfg["layout"] = "sim"
            self.cfg["tracker"]["link_frames"] = SIM_LINK_FRAMES
            self.cfg["screen"]["corners"] = [list(p) for p in self.source.corners()]
            self.ckind.setCurrentIndex(self.ckind.findData("sim"))
        elif self.cfg["layout"] == "sim":
            # coming from the simulator to a real picture: its layout, pace and corners do not apply
            self.cfg["layout"] = "versus_guess"
            self.cfg["tracker"]["link_frames"] = DEFAULTS["tracker"]["link_frames"]
            self.cfg["screen"]["corners"] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
            if self.ckind.currentData() == "sim":
                self.ckind.setCurrentIndex(self.ckind.findData("null"))
            self.note("layout set to 'versus_guess', which is only a guess: calibrate the fields, the next "
                      "displays and the colours before trusting what is read")
        self.grabber = Grabber(self.source)
        self.note(f"picture: {self.source.name}")
        self.connect_controller()

    def connect_controller(self):
        c = self.cfg["controller"]
        c["kind"] = self.ckind.currentData()
        c["port"] = self.port.text().strip()
        host, _, port = self.host.text().partition(":")
        c["host"] = host.strip()
        if port.strip().isdigit():
            c["tcp_port"] = int(port)
        self.set_armed(False)
        if self.controller is not None:
            self.controller.close()
        self.controller = make_controller(c, sim=self.source if isinstance(self.source, SimSource) else None)
        if self.controller.error:
            self.note(f"controller: {self.controller.error} - using a dry run instead")
        self.cstatus.setText(self.controller.status())
        self.rebuild_bot()

    def rebuild_bot(self):
        if self.controller is None:
            return
        self.cfg["bot"]["spec"] = self.player.spec()
        self.cfg["bot"]["side"] = self.side.currentIndex()
        self.cfg["bot"]["mode"] = self.mode.currentData()
        if self.bot is not None:
            self.bot.close()
        agent = make_agent(self.cfg["bot"]["spec"], self.store)
        if getattr(getattr(agent, "preset", None), "cheat", False):
            agent = make_agent("search:strong", self.store)
        self.bot = SwitchBot(self.cfg, self.controller, agent)
        self._log_len = 0

    def mode_changed(self):
        mode = self.mode.currentData()
        self.cfg["bot"]["mode"] = mode
        if self.bot is not None:
            self.bot.set_mode(mode)
        if mode not in ("play", "probe"):
            self.set_armed(False)

    def toggle_armed(self):
        self.set_armed(not self.armed)

    def set_armed(self, on):
        on = bool(on) and self.bot is not None and self.mode.currentData() in ("play", "probe")
        self.armed = on
        if self.arm.isChecked() != on:
            self.arm.blockSignals(True)
            self.arm.setChecked(on)
            self.arm.blockSignals(False)
        self.arm.setText("Buttons ARE being pressed  (F9 or Esc stops)" if on else "Buttons are NOT being pressed  (F9)")
        self.arm.setStyleSheet(f"background:#8a2b2b; border-color:{theme.BAD_HEX}" if on else "")
        if not on and self.controller is not None:
            self.controller.release_all()

    def test_action(self, action):
        if self.controller is None:
            return
        self.set_armed(False)
        self.controller.set_actions({action})
        QTimer.singleShot(80, lambda: self.controller.set_actions(()))
        self.note(f"pressed {action} ({self.cfg['controller']['map'].get(action)})")

    def apply_timing(self):
        if self.bot is None:
            return
        res = self.bot.probe.result()
        if not res:
            self.note("no timing measured yet: choose 'Measure timing', let it press buttons for about ten pairs")
            return
        self.cfg["inputs"].update(res)
        self.note(f"timing now {res}")
        self.rebuild_bot()

    def save(self):
        self.cfg["ui"]["show_grid"] = self.grid_box.isChecked()
        self.cfg["ui"]["window"] = [self.width(), self.height()]
        if self.bot is not None:
            self.cfg["colors"] = self.bot.colors.to_cfg()
        self.cfg.save()
        self.note(f"saved {self.cfg.path}")

    # ------------------------------------------------------------------ calibration by clicking
    PROMPTS = {
        "corners": ["top-left corner of the console's screen", "top-right corner", "bottom-right corner", "bottom-left corner"],
        "field": ["top-left corner of the 6x12 field (the visible cells only)", "bottom-right corner of the field"],
        "next": ["upper blob of the first waiting pair", "lower blob of the first waiting pair",
                 "upper blob of the second waiting pair", "lower blob of the second waiting pair"],
        "sample": ["a spot that is plainly the chosen colour (the middle of a blob, or of an empty cell)"],
    }

    def begin_clicks(self, name):
        self.click_mode = (name, [])
        if name == "corners":
            self.raw_box.setChecked(True)
        elif self.show_raw:
            self.raw_box.setChecked(False)
        if name != "sample" and self.sample.isChecked():
            self.sample.blockSignals(True)
            self.sample.setChecked(False)
            self.sample.blockSignals(False)
        self._prompt()

    def end_clicks(self):
        self.click_mode = None
        self.hint.setText("")

    def _prompt(self):
        name, pts = self.click_mode
        key = "field" if name.startswith("field") else "next" if name.startswith("next") else name
        self.hint.setText(f"Click the {self.PROMPTS[key][min(len(pts), len(self.PROMPTS[key]) - 1)]}.")

    def set_raw(self, on):
        self.show_raw = bool(on)

    def reset_corners(self):
        self.cfg["screen"]["corners"] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        self._vision_changed()

    def clear_kind(self):
        if self.bot is not None:
            self.bot.colors.clear_kind(self.kind.currentIndex())
            self.cfg["colors"] = self.bot.colors.to_cfg()
            self.note(f"forgot the samples for {self.kind.currentText()}")

    def _layout_dict(self):
        """The layout as an editable dict stored in the config (a named layout is copied first)."""
        if not isinstance(self.cfg["layout"], dict):
            d = Layout.load(self.cfg["layout"]).to_dict()
            d["name"] = "custom"
            d["verified"] = False
            d["note"] = "Calibrated by clicking in the console-link window."
            self.cfg["layout"] = d
        return self.cfg["layout"]

    def _vision_changed(self):
        if self.bot is not None:
            self.bot.reload_vision()

    def on_click(self, x, y):
        if self.click_mode is None:
            return
        name, pts = self.click_mode
        if name == "sample":
            if self.bot is None or self.bot.canon is None or self.show_raw:
                return
            px, py = int(x * CANON_W), int(y * CANON_H)
            patch = self.bot.canon[max(0, py - 4):py + 5, max(0, px - 4):px + 5].reshape(-1, 3).mean(axis=0)
            self.bot.colors.add_sample(self.kind.currentIndex(), patch)
            self.cfg["colors"] = self.bot.colors.to_cfg()
            self.note(f"sample for {self.kind.currentText()}: BGR {[int(v) for v in patch]}")
            return
        pts.append([round(x, 5), round(y, 5)])
        need = {"corners": 4, "field": 2, "next": 4}["field" if name.startswith("field") else "next" if name.startswith("next") else name]
        if len(pts) < need:
            self._prompt()
            return
        if name == "corners":
            self.cfg["screen"]["corners"] = pts
            self.raw_box.setChecked(False)
        elif name.startswith("field"):
            i = int(name[-1])
            (x0, y0), (x1, y1) = pts
            self._layout_dict()["players"][i]["field"] = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
        else:
            i = int(name[-1])
            d = self._layout_dict()["players"][i]
            fx0, _, fx1, _ = d["field"]
            half = (fx1 - fx0) / W * 0.16            # a small patch in the middle of the blob
            d["next"] = [{"partner": square(*pts[0], half), "axis": square(*pts[1], half)},
                         {"partner": square(*pts[2], half * 0.8), "axis": square(*pts[3], half * 0.8)}]
        self.note(f"{name} set")
        self.end_clicks()
        self._vision_changed()

    # ------------------------------------------------------------------ every few milliseconds
    def tick(self):
        if self.grabber is None or self.bot is None:
            return
        frame, t = self.grabber.latest()
        if frame is None:
            if self.grabber.error:
                self.status.setText(f"Picture source error: {self.grabber.error}")
            return
        self.raw = frame
        bot = self.bot
        if not self.armed and bot.mode in ("play", "probe"):
            # read and think, but never press while not armed
            saved = bot.mode
            bot.mode = "advise" if saved == "play" else "watch"
            bot.process(frame, t)
            bot.mode = saved
        else:
            bot.process(frame, t)
        self.view.set_frame(frame if self.show_raw else bot.canon)
        st = bot.stats
        acc = st.accuracy()
        self.status.setText(f"{self.source.name}   {self.grabber.fps:.0f} frames/s   |   {bot.status}")
        text = (f"turns {st.turns}   decisions {st.decided}   placed as planned "
                f"{'-' if acc is None else f'{st.matched}/{st.checked}'}   rerouted {st.rerouted}   too late {st.late}\n"
                f"boards no move explains {st.unexplained}   spawns without a clean board {bot.tracker.me.stale}")
        if bot.mode == "probe":
            text += f"\nmeasured: {bot.probe.result() or 'nothing yet'}  samples {bot.probe.counts()}"
        self.stats.setText(text)
        if len(bot.lines) != self._log_len:
            for line in bot.lines[self._log_len:]:
                self.logbox.appendPlainText(line)
            self._log_len = len(bot.lines)

    # ------------------------------------------------------------------ drawing over the picture
    def draw_overlay(self, p, r):
        bot = self.bot
        if self.show_raw:
            pts = [QPointF(r.x() + x * r.width(), r.y() + y * r.height()) for x, y in self.cfg["screen"]["corners"]]
            p.setPen(QPen(theme.ACCENT, 2))
            for i in range(4):
                p.drawLine(pts[i], pts[(i + 1) % 4])
            if self.click_mode and self.click_mode[0] == "corners":
                p.setPen(QPen(theme.WARN, 2))
                for x, y in self.click_mode[1]:
                    p.drawEllipse(QPointF(r.x() + x * r.width(), r.y() + y * r.height()), 6, 6)
            return
        if bot is None or bot.reading is None or not self.grid_box.isChecked():
            return

        def rect(n):
            return QRectF(r.x() + n[0] * r.width(), r.y() + n[1] * r.height(), (n[2] - n[0]) * r.width(), (n[3] - n[1]) * r.height())

        for i, pl in enumerate(bot.layout.players):
            if i >= len(bot.reading.players):
                break
            pr = bot.reading.players[i]
            ours = i == bot.tracker.side
            p.setPen(QPen(theme.ACCENT if ours else theme.INK2, 1.5))
            p.setBrush(Qt.NoBrush)
            p.drawRect(rect(pl.field))
            for x in range(W):                      # the raw reading of this frame, unknowns included
                for y in range(VIS):
                    k = int(pr.cells[x, y])
                    if k == 0:
                        continue
                    c = rect(pl.cell_rect(x, y))
                    p.setPen(QPen(QColor(0, 0, 0), 1))
                    p.setBrush(KIND_COLOR.get(k, KIND_COLOR[-1]))
                    d = c.width() * 0.16
                    p.drawEllipse(c.center(), d, d)
            for pair, kinds in zip(pl.next, pr.next):
                for key, k in zip(("axis", "partner"), kinds):
                    p.setPen(QPen(KIND_COLOR.get(k, KIND_COLOR[-1]), 2))
                    p.setBrush(Qt.NoBrush)
                    p.drawRect(rect(pair[key]).adjusted(-3, -3, 3, 3))
            if ours and bot.decision is not None and bot.aim is not None and bot.board is not None and bot.obs is not None:
                # where the AI wants this pair: dashed cells at the landing position
                x, rot = bot.aim
                x2 = x + (0, 1, 0, -1)[rot]
                hs = [int((bot.board[c] != 0).sum()) for c in range(W)]
                if x == x2:
                    cells = [(x, hs[x] + (1 if rot == 2 else 0)), (x, hs[x] + (0 if rot == 2 else 1))]
                else:
                    cells = [(x, hs[x]), (x2, hs[x2])]
                pen = QPen(QColor(255, 255, 255), 2, Qt.DashLine)
                for (cx, cy), k in zip(cells, bot.obs.pairs[0]):
                    if cy < VIS:
                        vis_kind = next((v for v, a in bot.tracker.ids.items() if a == k), -1)
                        p.setPen(pen)
                        col = QColor(KIND_COLOR.get(vis_kind, KIND_COLOR[-1]))
                        col.setAlpha(120)
                        p.setBrush(col)
                        p.drawRoundedRect(rect(pl.cell_rect(cx, cy)).adjusted(3, 3, -3, -3), 6, 6)
        p.setPen(QColor(255, 255, 255))
        p.setFont(QFont("Segoe UI", 10))
        if bot.decision is not None:
            p.drawText(QRectF(r.x() + 8, r.y() + 6, r.width() - 16, 22), Qt.AlignLeft, bot.decision.summary())

    def closeEvent(self, e):
        self.set_armed(False)
        self.pump.stop = True
        self.timer.stop()
        if self.bot is not None:
            self.bot.close()
        if self.grabber is not None:
            self.grabber.close()
        if self.controller is not None:
            self.controller.close()
        e.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(theme.STYLE)
    search.warmup()
    win = LinkWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
