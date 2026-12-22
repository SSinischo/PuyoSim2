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
