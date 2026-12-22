"""Tests for Puyo Lab, Tetris Lab, custom board sizes, Opening Trainer, challenge modes, and high scores."""
from __future__ import annotations

import numpy as np

from chainbot.engine import PH_FALL
from chainbot.lab.challenges import (
    PuyoChallengeConfig, TetrisChallengeConfig, puyo_modifier_scope, tetris_modifier_scope,
)
from chainbot.lab.highscores import HighScoreStore, ScoreEntry, canonical_key
from chainbot.lab.puyo_lab import (
    PuyoLabGame, PuyoLabSettings, analyze_chain_dims, new_board,
)
from chainbot.lab.tetris_lab import (
    OpenerMasteryStore, TetrisLabGame, TetrisLabSettings,
)
from chainbot.tetris.rules import GARBAGE_COLOR, W as TW


def test_tiny_puyo_10x18_chain_analysis():
    cols, vis = 10, 18
    h = vis + 1
    b = new_board(cols, h)
    # 2-chain in columns 8 and 9 (beyond classic 6-wide!)
    b[8, 0] = 2
    b[8, 1] = 1
    b[8, 2] = 1
    b[8, 3] = 1
    b[8, 4] = 2
    b[9, 0] = 2
    b[9, 1] = 2
    b[9, 2] = 1
    rep = analyze_chain_dims(b, vis, target=70)
    assert rep.chain == 2
    assert rep.links[0].popped == 4
    assert rep.links[1].popped == 4
    assert rep.all_clear is True


def test_puyo_lab_custom_board_and_edit_undo(tmp_path):
    hs = HighScoreStore(tmp_path / "hs.json")
    s = PuyoLabSettings(cols=10, rows=18, mode="paused")
    g = PuyoLabGame(s, hs)
    assert g.cols == 10 and g.vis == 18
    assert g.piece is not None and g.piece.x == 4 and g.piece.y == 17
    g.set_mode("edit")
    g.brush = 3
    g.edit_paint(9, 0)
    assert int(g.edit_board[9, 0]) == 3
    assert g.can_undo()
    g.undo()
    assert int(g.edit_board[9, 0]) == 0
    g.redo()
    assert int(g.edit_board[9, 0]) == 3


def test_modifier_scoped_highscores_isolation(tmp_path):
    hs = HighScoreStore(tmp_path / "hs.json")
    m2, l2, k2 = puyo_modifier_scope(
        PuyoChallengeConfig(id="score_rush", time_limit=120),
        cols=6, rows=12, colors=4, first3=2, target_points=70, fever=False, fall_interval=16,
    )
    m5, l5, k5 = puyo_modifier_scope(
        PuyoChallengeConfig(id="score_rush", time_limit=300),
        cols=6, rows=12, colors=4, first3=2, target_points=70, fever=False, fall_interval=16,
    )
    assert k2 != k5
    hs.record(
        game="puyo", mode_id="score_rush", mode_name="Score Rush", mods=m5, mod_label=l5,
        metric="score", lower_is_better=False,
        entry=ScoreEntry(value=88888, elapsed_ms=300000, pieces=100, date=1.0, summary="5m"),
    )
    # 2-minute bucket must NOT contain the 5-minute score!
    assert hs.get_bucket(k2) is None
    assert hs.get_best(k5).value == 88888

    # Reload from disk preserves strict isolation
    hs2 = HighScoreStore(tmp_path / "hs.json")
    assert hs2.get_bucket(k2) is None
    assert hs2.get_best(k5).value == 88888

    # Sprint lower_is_better ranking
    tm, tl, tk = tetris_modifier_scope(
        TetrisChallengeConfig(id="flash_sprint", target_lines=40),
        randomizer="bag", hold=True, next_count=5, gravity=36, tspin_minis=True, b2b_bonus=1, combo_table="ppt",
    )
    r1 = hs2.record(
        game="tetris", mode_id="flash_sprint", mode_name="40-Line Flash", mods=tm, mod_label=tl,
        metric="time_ms", lower_is_better=True,
        entry=ScoreEntry(value=62000, elapsed_ms=62000, pieces=105, date=1.0, summary="s1"),
    )
    r2 = hs2.record(
        game="tetris", mode_id="flash_sprint", mode_name="40-Line Flash", mods=tm, mod_label=tl,
        metric="time_ms", lower_is_better=True,
        entry=ScoreEntry(value=45000, elapsed_ms=45000, pieces=101, date=2.0, summary="s2"),
    )
    assert r1.is_new_best and r2.is_new_best and r2.rank == 1
    assert [e.value for e in hs2.get_bucket(tk).entries] == [45000, 62000]
    assert canonical_key("tetris", "flash_sprint", {"a": 1, "b": 2}) == canonical_key("tetris", "flash_sprint", {"b": 2, "a": 1})


def test_puyo_score_rush_challenge_completion(tmp_path):
    hs = HighScoreStore(tmp_path / "hs.json")
    s = PuyoLabSettings(challenge=PuyoChallengeConfig(id="score_rush", time_limit=15))
    g = PuyoLabGame(s, hs)
    assert g.ch.active
    g.inp.hard = True
    g.update(50)
    assert g.score > 0
    g.update(16000)
    assert g.ch.finished
    assert g.ch.record is not None
    assert g.ch.record.is_new_best


def test_tetris_lab_opener_trainer_and_challenges(tmp_path):
    hs = HighScoreStore(tmp_path / "hs.json")
    ms = OpenerMasteryStore(tmp_path / "mastery.json")
    g = TetrisLabGame(
        TetrisLabSettings(mode="opener", opener_target="TKI", opener_smart_bag=True, opener_guided=True),
        hs, ms,
    )
    assert g.opener.plan is not None
    assert g.opener.plan.stage.opener == "TKI"
    steps = 0
    while g.opener.plan is not None and g.opener.plan.moves and steps < 10:
        assert g.play_move(g.opener.plan.moves[0])
        for _ in range(60):
            if g.p.phase == PH_FALL:
                break
            g.update(20)
        steps += 1
    assert steps >= 5
    assert g.opener.mistakes == 0

    # Cheese Carver + Edit
    cheese = TetrisLabGame(
        TetrisLabSettings(challenge=TetrisChallengeConfig(id="cheese_carver", target_lines=10, cheese_height=5)),
        hs, ms,
    )
    assert cheese.ch.active and cheese.ch.cheese_spawned == 5

    ed = TetrisLabGame(TetrisLabSettings(mode="edit"), hs, ms)
    ed.brush = 2
    for x in range(TW):
        ed.edit_paint(x, 0)
    assert int(ed.edit_colors[0, 0]) == 2
    ed.edit_clear_full_rows()
    assert int(ed.edit_colors[0, 0]) == 0
    ed.edit_add_garbage_row()
    assert int(np.sum(ed.edit_colors[:, 0] == GARBAGE_COLOR)) == TW - 1


def test_lab_ui_pages_smoke(tmp_path):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from chainbot.ui.lab import PuyoLabPage, TetrisLabPage

    app = QApplication.instance() or QApplication([])
    hs = HighScoreStore(tmp_path / "ui_hs.json")
    puyo_page = PuyoLabPage(None, hs)
    tetris_page = TetrisLabPage(None, hs)
    # Switch Puyo Lab to Tiny Puyo 10x18 and render offscreen
    puyo_page.cb_preset.setCurrentIndex(1)
    assert puyo_page.game.cols == 10 and puyo_page.game.vis == 18
    puyo_page.canvas.grab()
    # Switch Tetris Lab to Opening Trainer and render offscreen
    tetris_page.set_mode("opener")
    assert tetris_page.game.s.mode == "opener"
    tetris_page.canvas.grab()
    puyo_page.timer.stop()
    tetris_page.timer.stop()
    app.processEvents()


def test_every_tetris_lab_hint_style_gives_a_move(tmp_path):
    import os
    import time
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from chainbot.ui.lab import TetrisLabPage
    page = TetrisLabPage(None, HighScoreStore(tmp_path / "hs.json"))

    def until_next_piece():
        end = time.time() + 5
        while page.game.p.piece is None and time.time() < end:
            page.timer.timeout.emit()
            time.sleep(0.002)
        page.timer.timeout.emit()
        assert page.game.p.piece is not None

    try:
        page.show()
        page.chk_hints.setChecked(True)
        styles = page.cb_bot_style
        for i in range(styles.count()):
            styles.setCurrentIndex(i)
            assert page.current_hint is not None, styles.itemText(i)
        # the user's own piece is followed by a new hint for the next one
        page.on_key(Qt.Key_W, True)
        page.timer.timeout.emit()
        page.on_key(Qt.Key_W, False)
        until_next_piece()
        assert page.game.p.moves == 1 and page.current_hint is not None
        # played by the bot button, the 4-Wide style builds beside an empty 4-wide well
        page.new_game()
        styles.setCurrentIndex(styles.findText("4-Wide"))
        for _ in range(14):
            until_next_piece()
            assert page.current_hint is not None
            page.play_bot_move()
        assert page.game.p.moves == 14
        rows = [int(r) for r in page.game.p.board if r]
        well = max(sum((r >> x) & 0xF == 0 for r in rows) for x in range(TW - 3))
        assert len(rows) >= 6 and well >= len(rows) - 2
    finally:
        page.timer.stop()
        page.close()
    del app


def test_puyo_lab_ticks_and_hints_every_pair(tmp_path):
    import os
    import time
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from chainbot.ui.lab import PuyoLabPage
    page = PuyoLabPage(None, HighScoreStore(tmp_path / "hs.json"))
    page.timer.stop()                                     # (the test ticks: an error in a tick must fail it)

    def until_next_pair():
        end = time.time() + 10
        page._tick()
        while (page.game.piece is None or page.game.phase != PH_FALL) and time.time() < end:
            time.sleep(0.002)
            page._tick()
        assert page.game.piece is not None

    try:
        page.show()
        page.chk_hints.setChecked(True)
        for n in range(6):
            until_next_pair()
            assert page.game.moves == n and page.current_hint is not None
            if n % 2:
                page.play_bot_move()
            else:                                         # the user's own drop
                x = page.game.piece.x
                page.on_key(Qt.Key_A, True)
                page._tick()
                assert page.game.piece.x == x - 1
                page.on_key(Qt.Key_W, True)
                page._tick()
        until_next_pair()
        page.game.undo()
        page._tick()
        assert page.game.moves < 6 and page.current_hint is not None
        # live: a pair falls by itself at the game's pace
        page.new_game()
        page.set_mode("live")
        y = page.game.piece.y
        for _ in range(3 * page.game.timing.fall_interval):
            page.game.tick_frame()
        assert page.game.piece.y == y - 3
    finally:
        page.close()
    del app
