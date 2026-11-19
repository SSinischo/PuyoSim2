"""The GUI-free game session: human input, hints, undo, pause/step, untimed mode, replays."""
import time

import pytest

from chainbot.ai import search
from chainbot.engine import PH_FALL
from chainbot.replay import list_replays, load_replay
from chainbot.paths import replays_dir
from chainbot.session import GameSession, HumanInput
from chainbot.engine import Inputs
from chainbot.settings import Settings


@pytest.fixture(scope="module", autouse=True)
def _warm():
    search.warmup()


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAINBOT_DATA", str(tmp_path))
    s = Settings(tmp_path / "settings.json")
    s["p2"] = "search:beginner"
    s["p1"] = "search:easy"
    s["hint_source"] = "search:easy"
    s["seed"] = "7"
    return s


def run(sess, cond, limit=40000):
    for _ in range(limit):
        if cond():
            return True
        sess.tick()
        if sess.holding or (sess.hint_job is not None and not sess.hint_job.done):
            time.sleep(0.0005)          # give thinking threads the time a real frame would
    return cond()


def test_settings_persist(tmp_path):
    s = Settings(tmp_path / "s.json")
    s["speed"] = 2.0
    s["rules"]["colors"] = 5
    s["hint_source"] = "search:max"
    s.save()
    t = Settings(tmp_path / "s.json")
    assert t["speed"] == 2.0 and t.rules().colors == 5 and t["hint_source"] == "search:max"
    assert t["p1"] == "human"                         # untouched keys keep their defaults
    (tmp_path / "s.json").write_text("{broken")
    assert Settings(tmp_path / "s.json")["speed"] == 1.0


def test_old_mode_setting_becomes_seat_choices(tmp_path):
    import json
    for mode, p1, p2 in (("human_vs_ai", "human", "search:hard"), ("solo_human", "human", "none"),
                         ("solo_ai", "search:max", "none"), ("ai_vs_ai", "search:max", "search:hard")):
        (tmp_path / "s.json").write_text(json.dumps({"mode": mode, "p1": "search:max", "p2": "search:hard"}))
        s = Settings(tmp_path / "s.json")
        assert (s["p1"], s["p2"]) == (p1, p2) and "mode" not in s.d


def test_seats_allow_one_human_and_at_least_one_player():
    from chainbot.settings import seats, fix_seats
    assert seats("human", "bot:x") == ["human", "bot:x"]
    assert seats("search:easy", "human") == ["search:easy", "human"]
    assert seats("none", "search:easy") == ["search:easy"]
    assert seats("human", "human") == ["human", "search:normal"]
    assert seats("none", "none") == ["human"]
    assert fix_seats("human", "human", changed=2) == ("search:normal", "human")      # the other seat gives way
    assert fix_seats("none", "none", changed=1) == ("none", "human")
    assert fix_seats("bot:x", "human", changed=1) == ("bot:x", "human")


def test_human_can_take_the_second_seat(settings):
    sess = GameSession(settings, None, players=["search:beginner", "human"])
    assert sess.human == 1 and sess.names[1] == "You" and sess.ctrl[1] is None and sess.ctrl[0] is not None
    p = sess.match.players[1]
    assert run(sess, lambda: p.phase == PH_FALL)
    sess.press("left")
    sess.tick()
    sess.release("left")
    assert p.piece.x == 1
    sess.close()
    settings["p1"], settings["p2"] = "none", "search:easy"            # empty first seat: a solo AI game
    sess = GameSession(settings, None)
    assert len(sess.match.players) == 1 and sess.human is None and sess.mode == "solo"
    sess.close()


def test_human_input_repeats_after_delay():
    hi = HumanInput(das_delay=5, das_repeat=2)
    inp = Inputs()
    hi.press("left")
    moves = []
    for f in range(12):
        hi.apply(inp)
        moves.append(inp.left)
    assert moves[0] and not any(moves[1:5]) and moves[5] and not moves[6] and moves[7]
    hi.release("left")
    hi.apply(inp)
    assert not inp.left
    hi.press("cw")
    hi.apply(inp)
    assert inp.cw
    hi.apply(inp)
    assert not inp.cw


def test_human_moves_hint_plays_and_undo_restores(settings):
    sess = GameSession(settings, None, players=["human", "search:beginner"])
    p = sess.match.players[0]
    assert run(sess, lambda: p.phase == PH_FALL)
    sess.press("left")
    sess.tick()
    sess.release("left")
    assert p.piece.x == 1
    # the hint arrives, keeps a legal suggestion, and one key plays it
    assert run(sess, lambda: sess.hint_decision() is not None)
    sess.play_hint()
    assert run(sess, lambda: sess.auto.target is not None)
    target = sess.auto.target                    # the suggestion at the moment the key was pressed
    assert run(sess, lambda: p.moves == 1)
    rec = sess.recorder.data["moves"]
    mine = [m for m in rec if m["p"] == 0]
    assert len(mine) == 1
    assert (mine[0]["x"], mine[0]["r"]) == target
    assert run(sess, lambda: p.phase == PH_FALL and p.moves == 1)
    board_before = p.board.copy()
    sess.press("down")
    assert run(sess, lambda: p.moves == 2)
    sess.release("down")
    assert run(sess, lambda: p.phase == PH_FALL and p.moves == 2)
    assert sess.undo()
    p = sess.match.players[0]
    assert p.moves == 1 and (p.board == board_before).all() and p.phase == PH_FALL
    assert len([m for m in sess.recorder.data["moves"] if m["p"] == 0]) == 1
    sess.close()


def test_countdown_before_a_human_game(settings):
    sess = GameSession(settings, None, players=["human", "search:beginner"])
    assert sess.countdown_text() == ("3", 0.0)
    sess.press("left")                               # pressed early: ignored, the clock has not started
    for _ in range(60):
        sess.tick()
    assert sess.countdown_text()[0] == "2" and sess.match.frame == 0
    for _ in range(119):
        sess.tick()
    assert sess.countdown_text()[0] == "1" and sess.match.frame == 0
    sess.tick()
    assert sess.countdown == 0 and sess.countdown_text()[0] == "GO!"
    sess.tick()
    assert sess.match.frame == 1 and sess.keys.queue == []
    sess.close()
    ai = GameSession(settings, None, players=["search:easy", "search:beginner"])
    assert ai.countdown == 0 and ai.countdown_text() is None
    ai.close()


def test_pause_and_step(settings):
    sess = GameSession(settings, None, players=["search:easy", "search:beginner"])
    sess.update(30)
    sess.toggle_pause()
    f = sess.match.frame
    sess.update(100)
    assert sess.match.frame == f
    sess.step()
    for _ in range(400):
        sess.update(5)
        if not sess.stepping:
            break
        time.sleep(0.001)
    assert sess.match.frame > f and not sess.stepping and sess.paused
    sess.toggle_pause()
    sess.update(5)
    assert sess.match.frame > f + 1
    sess.close()


def test_untimed_mode_waits_for_the_human(settings):
    settings["untimed"] = True
    sess = GameSession(settings, None, players=["human", "search:beginner"])
    p = sess.match.players[0]
    assert run(sess, lambda: p.phase == PH_FALL)
    f, y = sess.match.frame, p.piece.y
    opp_moves = sess.match.players[1].moves
    for _ in range(500):
        sess.tick()
    assert sess.match.frame == f and p.piece.y == y and sess.match.players[1].moves == opp_moves
    sess.press("right")
    sess.tick()
    sess.release("right")
    assert p.piece.x == 3 and sess.match.frame == f       # steering does not start the clock
    sess.press("down")
    assert run(sess, lambda: p.moves == 1)
    assert sess.match.frame > f
    sess.close()


def test_ai_game_finishes_saves_replay_and_logs_decisions(settings):
    sess = GameSession(settings, None)                    # the fixture seats two search AIs
    assert run(sess, lambda: sess.match.over, limit=2_000_000)
    assert sess.finished and sess.result
    assert any(lv == 2 for _, _, lv, _ in sess.log) and any(lv == 1 for _, _, lv, _ in sess.log)
    files = list_replays(replays_dir())
    assert len(files) == 1
    data = load_replay(files[0])
    assert data["winner"] == sess.match.winner and data["moves"]
    assert all("i" in m for m in data["moves"])            # AI moves carry their analysis
    sess.close()


def test_solo_modes(settings):
    sess = GameSession(settings, None, players=["search:easy"])
    assert len(sess.match.players) == 1 and sess.human is None
    assert run(sess, lambda: sess.match.players[0].moves >= 5)
    sess.close()
    sess = GameSession(settings, None, players=["human"])
    assert sess.human == 0 and len(sess.match.players) == 1
    assert run(sess, lambda: sess.match.players[0].phase == PH_FALL)
    sess.close()
