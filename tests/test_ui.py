"""The main window: what its dialogs and pages do with a game in progress and with unsaved work."""
import subprocess
import sys
from pathlib import Path

import pytest

from chainbot.ai import personality as pers

pytest.importorskip("PySide6")


@pytest.fixture
def win(tmp_path, monkeypatch, qapp):
    monkeypatch.setenv("CHAINBOT_DATA", str(tmp_path))
    from chainbot.ui.app import MainWindow
    w = MainWindow()
    w.settings["save_replays"] = False
    yield w
    w.play.shutdown()
    w.deleteLater()


def test_settings_restart_the_game_only_when_a_rule_or_timing_changed(win):
    from chainbot.ui.app import SettingsDialog
    assert SettingsDialog(win, win.settings).apply() is False                 # nothing touched
    d = SettingsDialog(win, win.settings)
    d.das.setValue(d.das.value() + 1)                                          # key repeat: takes effect at once
    assert d.apply() is False
    d = SettingsDialog(win, win.settings)
    d.colors.setValue(5)
    assert d.apply() is True
    assert win.settings.rules().colors == 5


def test_unsaved_personality_edits_are_saved_or_dropped_as_asked(win, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    pers.save_user([pers.Personality("a", "A", "strong"), pers.Personality("b", "B", "strong")])
    page = win.personalities.widget(0)
    page.reload(select="a")
    asked = []

    def answer(button):
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or button)

    def row(pid):
        return [p.id for p in page.items].index(pid)

    answer(QMessageBox.Discard)
    page.list.setCurrentRow(row("b"))                      # nothing changed: no question
    assert not asked and page.cur.id == "b"
    page.widgets["w4"].setValue(50)
    page.list.setCurrentRow(row("a"))
    assert len(asked) == 1 and page.cur.id == "a" and not pers.find("b").values
    page.widgets["w4"].setValue(60)
    answer(QMessageBox.Save)
    page.list.setCurrentRow(row("b"))
    assert len(asked) == 2 and page.cur.id == "b" and pers.find("a").values == {"w4": 60.0}
    page.widgets["w4"].setValue(70)
    answer(QMessageBox.Discard)
    page.duplicate()                                       # copies what is saved, not the dropped edits
    assert page.cur.name == "B (copy)" and not page.cur.values


def test_the_replays_page_opens_on_the_newest_replay(win, tmp_path):
    from chainbot.paths import replays_dir
    from chainbot.replay import save_replay
    page = win.replays
    page.reload()
    assert page.data is None
    replays_dir().mkdir(parents=True, exist_ok=True)
    for k in (1, 2):
        save_replay(dict(seed=k, time=f"day {k}", players=[dict(name="You", kind="human")], scores=[k * 100], moves=[]),
                    replays_dir() / f"2026010{k}-000000-0001.json.gz")
    page.reload()
    assert page.list.count() == 2 and page.data["seed"] == 2
    assert "2 with your moves" in page.count.text()
    page.list.setCurrentRow(1)
    page.reload()                                          # coming back to the page keeps the choice
    assert page.data["seed"] == 1 and page.list.currentRow() == 1


def test_the_app_starts_without_loading_pytorch():
    """PyTorch takes over a second and 470 MB; only neural bots need it."""
    code = "import sys, chainbot.ui.app; sys.exit('torch' in sys.modules)"
    root = Path(__file__).resolve().parents[1]
    assert subprocess.run([sys.executable, "-c", code], cwd=root).returncode == 0


def test_a_bots_opponents_appear_inside_the_page(win, qapp):
    from PySide6.QtCore import QEvent, QObject
    windows = []

    class Watch(QObject):
        def eventFilter(self, o, e):
            if e.type() == QEvent.Show and o.isWidgetType() and o.isWindow():
                windows.append(type(o).__name__)
            return False

    watch = Watch()
    qapp.installEventFilter(watch)
    try:
        win.bots._show_opponents([dict(opp=dict(easy=0.5, strong=0.25))])
    finally:
        qapp.removeEventFilter(watch)
    assert len(win.bots.opp_rows) == 2 and windows == []


@pytest.mark.parametrize("kinds", [("puyo",), ("tetris",), ("puyo", "puyo"), ("tetris", "puyo"), ("puyo", "tetris"),
                                   ("tetris", "tetris")])
def test_replays_show_the_whole_queue_and_hold_of_whoever_moves(kinds, qapp, monkeypatch):
    import numpy as np
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor
    from chainbot import core
    from chainbot.replay import board_to_str, rows_to_str
    from chainbot.tetris.rules import H as TH
    from chainbot.ui import replays, theme

    boards = {"puyo": board_to_str(core.new_board()), "tetris": rows_to_str(np.zeros(TH, np.uint16))}
    drawn = []
    pairs, piece = replays.draw_next_queue, replays.piece_preview

    def next_queue(*a, **k):
        boxes = pairs(*a, **k)
        drawn.extend(boxes)
        return boxes

    def preview(p, cx, cy, block, kind, alpha=1.0):
        drawn.append(QRectF(cx - 2 * block, cy - block, 4 * block, 2 * block))        # room for an I piece
        piece(p, cx, cy, block, kind, alpha)

    monkeypatch.setattr(replays, "draw_next_queue", next_queue)
    monkeypatch.setattr(replays, "piece_preview", preview)
    view = replays.ReplayView()
    for mover, kind in enumerate(kinds):
        other = kinds[1 - mover] if len(kinds) == 2 else "puyo"
        mv = dict(p=mover, b=boards[kind], pd=0, op=0, sc=0, os=0)
        if kind == "tetris":
            mv.update(k="t", m=[0, 3, 0, 0, 0], pc=1, q=[0, 2, 3, 4, 5], h=0, ok=other, ob=boards[other])
        else:
            mv.update(x=2, r=0, q=[[1, 2], [3, 4], [1, 1]], o=boards["puyo"])
            if other == "tetris":
                mv["ot"] = boards["tetris"]
        view.set(dict(kinds=list(kinds), players=[dict(name="A")] * len(kinds), moves=[mv]), 0)
        for w, h in ((520, 440), (1000, 800), (700, 1000), (1700, 700)):
            drawn.clear()
            view.resize(w, h)
            img = view.grab().toImage()
            cell, top, xs = replays.replay_geo(w, h, kinds)
            fields = [QRectF(x, top + cell, 6 * cell, 12 * cell) for x in xs]
            assert len(drawn) == (6 if kind == "tetris" else 2)
            for r in drawn:
                assert QRectF(0, 0, w, h).contains(r), (kinds, mover, w, h, r)
                assert not any(f.intersects(r) for f in fields), (kinds, mover, w, h, r)
            if kind == "tetris":                    # both labels are there
                for x in (xs[mover] - 2.3 * cell, xs[mover] + 6.4 * cell):
                    label = img.copy(QRectF(x, top - 0.1 * cell, 2.2 * cell, 0.5 * cell).toRect())
                    assert any(label.pixelColor(a, b).name() != QColor(theme.BG).name()
                               for a in range(label.width()) for b in range(label.height())), (kinds, mover, w, h, x)
            # nothing, labels included, runs into the sides of the view
            edge = {img.pixelColor(x, y).name() for x in (0, img.width() - 1) for y in range(img.height())}
            assert edge == {QColor(theme.BG).name()}, (kinds, mover, w, h)


def test_no_animations_reaches_the_play_page_and_the_labs(win, qapp):
    from PySide6.QtGui import QPixmap
    from chainbot.ui.app import SettingsDialog
    d = SettingsDialog(win, win.settings)
    assert not d.no_anim.isChecked()                                           # off by default
    d.no_anim.setChecked(True)
    assert d.apply() is True and win.settings["no_animations"] is True
    assert win.settings.timing().pop == 47                                     # the saved timing keeps its values
    win.play.new_game()
    s = win.play.session
    assert s.match.timing.instant and s.match.ttiming.instant
    s.popups[0] = {"text": "5-chain!", "frame": 0, "chain": 5, "col": None, "row": None, "color": None, "shown": 0.0}
    win.play.view.resize(900, 700)
    win.play.view.render(QPixmap(900, 700))
    lab = win.puyo_lab
    lab.reload_animations()
    win.tetris_lab.reload_animations()
    assert lab.game.timing.instant and win.tetris_lab.game.m.ttiming.instant
    d = SettingsDialog(win, win.settings)
    d.defaults()
    assert d.apply() is True and win.settings["no_animations"] is False
    lab.game.s.challenge.id = "score_rush"                                     # a running challenge starts again
    lab.new_game()
    lab.game.moves = 3
    lab.reload_animations()
    assert not lab.game.timing.instant and lab.game.moves == 0 and lab.game.ch.active
