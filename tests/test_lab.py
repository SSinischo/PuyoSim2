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
from chainbot.tetris.engine import legal_moves
from chainbot.tetris.rules import CELLS, GARBAGE_COLOR, W as TW

FRAME = 1000.0 / 60.0          # one frame of the labs' clock, in ms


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


def test_lab_ui_pages_smoke(tmp_path, qapp):
    from chainbot.ui.lab import PuyoLabPage, TetrisLabPage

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
    qapp.processEvents()


def test_labs_place_hold_and_queue_as_on_the_vs_page(tmp_path, qapp, monkeypatch):
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QImage, QPainter
    from chainbot.ui import lab, tboard
    from chainbot.ui.board import NEXT_PAIR_RIGHT, draw_next_queue

    img = QImage(1600, 1300, QImage.Format_ARGB32)
    p = QPainter(img)
    for w, h in ((1100, 950), (620, 700), (460, 520), (1500, 600)):
        x0, y0, b = lab.tetris_lab_geo(w, h)
        c = b * 10 / 6                                          # a VS field is 6 cells wide
        assert abs(c - b / tboard.SCALE) < 1e-9
        hold = tboard.draw_tetris_hold(p, x0 - tboard.HOLD_LEFT * c, y0 - c, c, 1)
        nexts = tboard.draw_tetris_next(p, x0 + 6 * c + tboard.NEXT_RIGHT * c, y0 - c, c, [0, 1, 2, 3, 4, 5])
        assert 0 <= hold.left() and hold.right() < x0 and len(nexts) == 6
        for r in nexts:
            assert x0 + 6 * c < r.left() and r.right() <= w and r.bottom() < y0 + 12 * c
        for cols in range(4, 13):
            for vis in range(6, 21):
                px, py, pc = lab.puyo_lab_geo(w, h, cols, vis)
                boxes = lab.draw_puyo_lab_queue(p, px, py, pc, cols, vis, [(1, 2)] * 6)
                assert len(boxes) == 6
                for r in boxes:
                    assert px + cols * pc < r.left() and r.right() <= w and r.bottom() <= py + (vis + 1) * pc + 0.01
    x0, y0, c = lab.puyo_lab_geo(1100, 950, 6, 12)
    assert lab.draw_puyo_lab_queue(p, x0, y0, c, 6, 12, [(1, 2), (3, 4)]) == \
        draw_next_queue(p, x0 + (6 + NEXT_PAIR_RIGHT) * c, y0, c, [(1, 2), (3, 4)])
    p.end()

    # the pages draw them there, and no HOLD where it is not allowed
    drawn = []
    monkeypatch.setattr(lab, "draw_tetris_hold", lambda p, *a: drawn.append(("hold", a[0])) or QRectF())
    monkeypatch.setattr(lab, "draw_tetris_next", lambda p, *a: drawn.append(("next", a[0])) or [])
    page = lab.TetrisLabPage(None, HighScoreStore(tmp_path / "hs.json"))
    page.timer.stop()
    page.canvas.resize(900, 900)
    page.canvas.grab()
    assert [k for k, _ in drawn] == ["hold", "next"] and drawn[0][1] < page.canvas._geo[0] < drawn[1][1]
    drawn.clear()
    page.game.s.hold = False
    page.canvas.grab()
    assert [k for k, _ in drawn] == ["next"]


def test_every_tetris_lab_hint_style_gives_a_move(tmp_path, qapp):
    import time
    from PySide6.QtCore import Qt
    from chainbot.ui.lab import TetrisLabPage
    page = TetrisLabPage(None, HighScoreStore(tmp_path / "hs.json"))

    def until_next_piece():
        end = time.time() + 5
        while (page.game.p.piece is None or (page._hint_job is not None and not page._hint_job.done())) \
                and time.time() < end:
            page.advance(FRAME)
            time.sleep(0.002)
        page.advance(FRAME)
        assert page.game.p.piece is not None

    try:
        page.timer.stop()                                 # (the test runs the clock)
        page.show()
        page.chk_hints.setChecked(True)
        styles = page.cb_bot_style
        for i in range(styles.count()):
            styles.setCurrentIndex(i)
            until_next_piece()
            assert page.current_hint is not None, styles.itemText(i)
        # the user's own piece is followed by a new hint for the next one
        page.on_key(Qt.Key_W, True)
        page.advance(FRAME)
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


def test_puyo_lab_ticks_and_hints_every_pair(tmp_path, qapp):
    import time
    from PySide6.QtCore import Qt
    from chainbot.ui.lab import PuyoLabPage
    page = PuyoLabPage(None, HighScoreStore(tmp_path / "hs.json"))
    page.timer.stop()                                     # (the test ticks: an error in a tick must fail it)

    def until_next_pair():
        end = time.time() + 10
        page.advance(FRAME)
        while (page.game.piece is None or page.game.phase != PH_FALL
               or (page._hint_job is not None and not page._hint_job.done())) and time.time() < end:
            time.sleep(0.002)
            page.advance(FRAME)
        page.advance(FRAME)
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
                page.advance(FRAME)
                page.on_key(Qt.Key_A, False)
                assert page.game.piece.x == x - 1
                page.on_key(Qt.Key_W, True)
                page.advance(FRAME)
        until_next_pair()
        page.game.undo()
        until_next_pair()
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


def test_choosing_a_challenge_leaves_the_running_game_alone(tmp_path, qapp):
    from chainbot.ui.lab import PuyoLabPage, TetrisLabPage
    for cls, pick in ((PuyoLabPage, "score_rush"), (TetrisLabPage, "ultra_surge")):
        page = cls(None, HighScoreStore(tmp_path / "hs.json"))
        page.timer.stop()
        try:
            page.play_bot_move()
            for _ in range(80):
                page.advance(FRAME)
            assert page._moves() == 1
            page.cb_ch.setCurrentIndex(page.cb_ch.findData(pick))
            page.sp_ch_time.setValue(60)
            assert not page.game.is_challenge and page.game.can_undo() and page.game.s.mode == "paused"
            assert "No high scores yet" in page.info_view.toPlainText()         # of the chosen challenge
            page._start_challenge()
            assert page.game.is_challenge and page.game.ch.remaining_ms == 60_000 and not page.g_rules.isEnabled()
            # changing the setup while it runs is for the next start
            page.sp_ch_time.setValue(15)
            assert page.game.s.challenge.time_limit == 60
            page._exit_challenge()
            assert not page.game.is_challenge and page.g_rules.isEnabled()
        finally:
            page.close()


def test_lab_clock_runs_at_60_frames_whatever_the_timer_does(tmp_path, qapp):
    from chainbot.ui.lab import PuyoLabPage
    counts = []
    for step in (5.0, 15.6, 33.0):
        page = PuyoLabPage(None, HighScoreStore(tmp_path / "hs.json"))
        page.timer.stop()
        page.set_mode("live")
        page.countdown = 0
        start = page.game.frame
        t = 0.0
        while t < 1000.0:
            page.advance(step)
            t += step
        counts.append((page.game.frame - start) * 1000.0 / t)
        page.close()
    assert all(58.5 <= c <= 60.5 for c in counts), counts


def test_labs_count_down_before_a_game_in_real_time(tmp_path, qapp):
    from PySide6.QtCore import Qt
    from chainbot.session import COUNTDOWN_FRAMES, GO_FRAMES
    from chainbot.ui.lab import PuyoLabPage, TetrisLabPage

    def run(page, frames):
        for _ in range(frames):
            page.advance(FRAME + 1e-6)

    for cls, pick in ((PuyoLabPage, "score_rush"), (TetrisLabPage, "ultra_surge")):
        page = cls(None, HighScoreStore(tmp_path / "hs.json"))
        page.timer.stop()
        page.canvas.resize(700, 800)
        frame = (lambda: page.game.frame) if cls is PuyoLabPage else (lambda: page.game.m.frame)
        piece = (lambda: page.game.piece) if cls is PuyoLabPage else (lambda: page.game.p.piece)
        try:
            assert page.countdown_text() is None                # paused: the piece waits anyway
            page.set_mode("live")
            assert page.countdown_text() == ("3", 0.0)
            start, x = frame(), piece().x
            run(page, 70)
            assert page.countdown_text()[0] == "2" and frame() == start
            page.canvas.grab()
            page.play_bot_move()                                # neither the AI nor a tap gets in early
            page.on_key(Qt.Key_A, True)
            page.on_key(Qt.Key_A, False)
            page.on_key(Qt.Key_W, True)
            run(page, COUNTDOWN_FRAMES - 70)
            assert page.countdown_text() == ("GO!", 0.0) and frame() == start
            page.canvas.grab()
            run(page, GO_FRAMES)
            assert page.countdown_text() is None and frame() == start + GO_FRAMES
            assert page._moves() == 0 and piece().x == x
            # a pause in the middle of a game is not a new start
            page.set_mode("paused")
            page.set_mode("live")
            assert page.countdown == 0
            # a restart is, also during the countdown; leaving live ends it
            page.on_key(Qt.Key_F2, True)
            run(page, 30)
            page.on_key(Qt.Key_F2, True)
            assert page.countdown == COUNTDOWN_FRAMES
            page.set_mode("paused")
            assert page.countdown_text() is None
            # the clock of a challenge starts with the game
            page.cb_ch.setCurrentIndex(page.cb_ch.findData(pick))
            page._start_challenge()
            left = page.game.ch.remaining_ms
            run(page, COUNTDOWN_FRAMES)
            assert page.game.ch.remaining_ms == left and page.game.ch.elapsed_ms == 0
            run(page, 2)
            assert page.game.ch.remaining_ms < left
        finally:
            page.close()


def test_new_game_key_works_wherever_the_focus_is(tmp_path, qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QScrollArea
    from chainbot.ui.lab import PuyoLabPage, TetrisLabPage
    for cls in (PuyoLabPage, TetrisLabPage):
        page = cls(None, HighScoreStore(tmp_path / "hs.json"))
        page.timer.stop()
        try:
            page.show()
            for w in (page.canvas, page.sp_ch_time, page.info_view, page.findChild(QScrollArea)):
                before = page.game.seed if cls is PuyoLabPage else page.game.m
                QTest.keyClick(w, Qt.Key_F2)
                assert (page.game.seed if cls is PuyoLabPage else page.game.m) != before, type(w).__name__
        finally:
            page.close()


def test_new_game_key_plays_a_finished_challenge_again(qapp):
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QWidget
    from chainbot.ui import lab
    parent, calls = QWidget(), []

    def press():
        dlg = QApplication.activeModalWidget()
        QTest.keyClick(dlg, Qt.Key_F2)
        if dlg.isVisible():
            dlg.reject()                                        # (do not hang the tests)

    QTimer.singleShot(50, press)
    lab._show_summary_dialog(
        parent, title="T", won=True, reason="", metric="score", value=1.0, elapsed_ms=1.0, mod_label="", stats_html="",
        record=None, on_retry=lambda: calls.append("retry"), on_free=lambda: calls.append("free"),
        retry_keys=[int(Qt.Key_F2), int(Qt.Key_R)])
    assert calls == ["retry"]


def test_lab_keys_follow_the_controls_and_repeat(tmp_path, qapp):
    from types import SimpleNamespace
    from PySide6.QtCore import Qt
    from chainbot.settings import Settings
    from chainbot.ui.lab import PuyoLabPage, TetrisLabPage
    settings = Settings(tmp_path / "settings.json")
    settings.d["controls"] = {**settings.d["controls"], "left": ["J"]}
    win = SimpleNamespace(settings=settings)
    puyo = PuyoLabPage(win, HighScoreStore(tmp_path / "hs.json"))
    tetris = TetrisLabPage(win, HighScoreStore(tmp_path / "hs.json"))
    try:
        for page in (puyo, tetris):
            page.timer.stop()
            piece = (lambda: puyo.game.piece) if page is puyo else (lambda: tetris.game.p.piece)
            x = piece().x
            page.on_key(Qt.Key_J, True)
            page.advance(FRAME)
            assert piece().x == x - 1
            for _ in range(40):                            # held: it repeats up to the wall
                page.advance(FRAME)
            pc = piece()
            left = pc.x if page is puyo else min(pc.x + int(c) for c in CELLS[pc.type, pc.rot, :, 0])
            assert left == 0
            page.on_key(Qt.Key_J, False)
        # paused, one press of down is one row, however long it is held
        y = tetris.game.p.piece.y
        tetris.on_key(Qt.Key_S, True)
        for _ in range(20):
            tetris.advance(FRAME)
        assert tetris.game.p.piece.y == y - 1
        # Space drops the piece here too
        tetris.on_key(Qt.Key_Space, True)
        tetris.advance(FRAME)
        assert tetris.game.p.moves == 1
    finally:
        puyo.close()
        tetris.close()


def test_garbage_gauntlet_can_always_be_finished(tmp_path):
    """Garbage offset by a chain never lands and does not count as cleared, so it has to be sent again."""
    game = PuyoLabGame(PuyoLabSettings(challenge=PuyoChallengeConfig(id="garbage_gauntlet", target_garbage=30)),
                       HighScoreStore(tmp_path / "hs.json"))
    for turn in range(100):
        landed = int((game.board == 6).sum())
        game.board[game.board == 6] = 0                    # the player clears what is on the field ...
        game.ch.garbage_cleared += landed
        if game.ch.garbage_cleared >= 30:
            break
        game._tick_challenge_clock(5000.0)
        assert 0 < game.pending <= 30 - game.ch.garbage_cleared
        if turn % 2:                                       # ... offsets every second drop, and lets the others land
            game.board[:game.pending, 0] = 6
        game.pending = 0
    assert game.ch.garbage_cleared == 30


def test_an_opener_build_that_needed_an_undo_is_not_clean(tmp_path):
    game = TetrisLabGame(TetrisLabSettings(mode="opener", opener_target="TKI"), HighScoreStore(tmp_path / "hs.json"),
                         OpenerMasteryStore(tmp_path / "m.json"))
    for mv in legal_moves(game.p.observe()):               # the first placement that leaves the book
        game.play_move(mv)
        while game.p.piece is None or game.p.phase != PH_FALL:
            game.update(FRAME)
        if game.opener.status == "off_book":
            break
        game.undo()
    assert game.opener.status == "off_book" and game.opener.mistakes == 1
    game.undo()
    assert game.opener.status == "building" and game.opener.mistakes == 1


def test_no_animations_in_the_labs(tmp_path):
    """The next piece is there in the frame after a lock at the latest, in challenges too, and records are kept apart."""
    import numpy as np
    from chainbot.engine import PH_FALL
    hs = HighScoreStore(tmp_path / "hs.json")
    for challenge in ("free", "score_rush"):
        g = PuyoLabGame(PuyoLabSettings(mode="live", no_animations=True), hs)
        g.s.challenge.id = challenge
        g.new_game(5)
        a = g.piece.ca
        g.piece.cc = a % 4 + 1
        g.board[0, 0:3] = a
        g.piece.x, g.piece.rot = 0, 0
        g.inp.hard = True
        g.update(1000 / 60)
        assert g.chains == [1] and g.phase == PH_FALL and g.piece is not None and g.pair_idx == 1
    t = TetrisLabGame(TetrisLabSettings(mode="paused", no_animations=True), hs)
    t.new_game(5)
    t.p.inp.hard = True
    t.update(1000 / 60)
    assert t.p.moves == 1 and t.p.phase == PH_FALL and t.p.piece is not None
    t.set_no_animations(False)
    t.undo()                                            # a restored game follows the setting as it is now
    assert t.m.ttiming.are == 7

    puyo = dict(cols=6, rows=12, colors=4, first3=2, target_points=70, fever=False, fall_interval=16)
    cfg = PuyoChallengeConfig(id="score_rush", time_limit=120)
    mods, label, key = puyo_modifier_scope(cfg, **puyo)
    fast, flabel, fkey = puyo_modifier_scope(cfg, **puyo, no_animations=True)
    assert "no_animations" not in mods and key != fkey and flabel == label + " · No animations"
