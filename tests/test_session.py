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


def _wait_untimed_idle(sess, human_idx=0, ai_idx=1, settle_ticks=150):
    """Run until both players are in PH_FALL and the untimed clock has frozen."""
    h, a = sess.match.players[human_idx], sess.match.players[ai_idx]
    assert run(sess, lambda: h.phase == PH_FALL and a.phase == PH_FALL and not sess._ai_busy())
    f = sess.match.frame
    for _ in range(settle_ticks):
        sess.tick()
    assert sess.match.frame == f
    return f


def test_untimed_ai_moves_per_user_move_1_to_1(settings):
    settings["untimed"] = True
    settings["untimed_ai_moves"] = 1.0
    sess = GameSession(settings, None, players=["human", "search:beginner"], kinds=["puyo", "puyo"])
    h, a = sess.match.players[0], sess.match.players[1]
    _wait_untimed_idle(sess)
    assert h.moves == 0 and a.moves == 0

    # 1st human move -> AI plays exactly 1 move, then clock freezes again
    sess.press("down")
    assert run(sess, lambda: h.moves == 1)
    sess.release("down")
    _wait_untimed_idle(sess)
    assert h.moves == 1 and a.moves == 1

    # 2nd human move -> AI plays 2nd move, then clock freezes again
    sess.press("down")
    assert run(sess, lambda: h.moves == 2)
    sess.release("down")
    _wait_untimed_idle(sess)
    assert h.moves == 2 and a.moves == 2

    # Undo restores both boards and the move budget
    assert sess.undo()
    h, a = sess.match.players[0], sess.match.players[1]
    assert h.moves == 1 and a.moves == 1
    _wait_untimed_idle(sess)
    assert h.moves == 1 and a.moves == 1
    sess.close()


def test_untimed_puyo_vs_tetris_1_to_2(settings):
    settings["untimed"] = True
    settings["untimed_ai_moves"] = 2.0
    sess = GameSession(settings, None, players=["human", "tsearch:beginner"], kinds=["puyo", "tetris"])
    h, a = sess.match.players[0], sess.match.players[1]
    _wait_untimed_idle(sess)
    assert h.moves == 0 and a.moves == 0

    sess.press("down")
    assert run(sess, lambda: h.moves == 1)
    sess.release("down")
    _wait_untimed_idle(sess)
    assert h.moves == 1 and a.moves == 2
    sess.close()


def test_untimed_tetris_vs_puyo_fractional_2_to_1(settings):
    settings["untimed"] = True
    settings["untimed_ai_moves"] = 0.5
    sess = GameSession(settings, None, players=["human", "search:beginner"], kinds=["tetris", "puyo"])
    h, a = sess.match.players[0], sess.match.players[1]
    _wait_untimed_idle(sess)
    assert h.moves == 0 and a.moves == 0

    # 1st human move -> budget 0.5, AI waits
    sess.press("hard")
    assert run(sess, lambda: h.moves == 1)
    sess.release("hard")
    _wait_untimed_idle(sess)
    assert h.moves == 1 and a.moves == 0

    # 2nd human move -> budget 1.0, AI makes 1 move
    sess.press("hard")
    assert run(sess, lambda: h.moves == 2)
    sess.release("hard")
    _wait_untimed_idle(sess)
    assert h.moves == 2 and a.moves == 1
    sess.close()


def _setup_two_chain(player):
    """Put a ready 2-chain on a Puyo board that fires when the current piece drops in col 2."""
    player.board[:] = 0
    player.board[0, 0:3] = 2       # 3 blues
    player.board[1, 0:3] = 1       # 3 reds
    player.board[1, 3] = 2         # 1 blue drops onto (1, 0) after reds pop -> 2-chain
    player.piece.x = 2
    player.piece.rot = 0
    player.piece.ca = 1            # axis red lands at (2, 0) -> triggers 1st pop
    player.piece.cc = 3            # partner does not pop


def test_untimed_ai_moves_per_puyo_pop(settings):
    settings["untimed"] = True
    settings["untimed_ai_moves"] = 1.0
    settings["untimed_pop_moves"] = 1.0
    sess = GameSession(settings, None, players=["human", "search:beginner"], kinds=["puyo", "puyo"])
    h, a = sess.match.players[0], sess.match.players[1]
    _wait_untimed_idle(sess)

    _setup_two_chain(h)
    sess.press("down")
    assert run(sess, lambda: h.moves == 1)
    sess.release("down")
    _wait_untimed_idle(sess)
    # 1 move for the human placement + 1 move per pop across a 2-chain = 3 AI moves
    assert h.max_chain == 2 and a.moves == 3
    sess.close()


def test_untimed_full_speed_while_puyos_popping(settings):
    settings["untimed"] = True
    settings["untimed_ai_moves"] = 1.0
    settings["untimed_pop_moves"] = "full"
    sess = GameSession(settings, None, players=["human", "search:beginner"], kinds=["puyo", "puyo"])
    h, a = sess.match.players[0], sess.match.players[1]
    _wait_untimed_idle(sess)

    # Build a 5-chain in cols 1..5, triggered by dropping red in col 0
    h.board[:] = 0
    cols = (1, 2, 3, 4, 1)
    for i, col in enumerate(cols):
        h.board[i + 1, 0:3] = col
    for i in range(4):
        h.board[i + 1, 3] = cols[i + 1]
    h.piece.x = 0
    h.piece.rot = 0
    h.piece.ca = 1
    h.piece.cc = 3

    sess.press("down")
    assert run(sess, lambda: h.moves == 1)
    sess.release("down")
    _wait_untimed_idle(sess)
    # During a 5-chain (~200+ frames), full-speed AI places multiple pieces, then freezes once idle
    assert h.max_chain == 5 and a.moves >= 2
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


def test_attacks_fly_to_the_tray_before_it_shows_them(settings):
    from chainbot.session import SHOT_LAND, SHOT_END, TRAY_SLIDE
    sess = GameSession(settings, players=["search:strong", "search:strong"], seed=11)
    sess.countdown = 0

    def shot():
        sess.advance_fx(1.0)
        return bool(sess.shots)
    assert run(sess, shot, limit=60 * 300)
    sh = sess.shots[0]
    real = sum(sess.tray(sh["dst"]))
    shown = sum(sess.tray_shown(sh["dst"]))
    if sh["delta"] > 0:                 # an attack: not in the opponent's tray until it lands
        assert sh["dst"] != sh["src"] and shown == max(0, real - sh["delta"])
    else:                               # an offset: the garbage it cancels stays shown until it lands
        assert sh["dst"] == sh["src"] and shown == real - sh["delta"]
    sess.advance_fx(SHOT_LAND)
    assert sum(sess.tray_shown(sh["dst"])) == sum(sess.tray(sh["dst"])) or len(sess.shots) > 1
    # the tray's icons slide to the new total: in to the centre from the old one, then out
    k, before = sess.tray_anim(sh["dst"])
    assert 0 <= k < 1 and sum(before) == shown
    sess.advance_fx(max(SHOT_END, TRAY_SLIDE))
    assert sh not in sess.shots
    assert sess.tray_anim(sh["dst"]) is None


def test_a_tetris_combo_shows_on_its_bar_not_in_the_puyo_tray(settings):
    """As in Puyo Puyo Tetris 2: a Tetris player's combo charges its attack bar, the Puyo player's tray stays
    as it was until the attack is sent (a piece that clears nothing), and then it flies there from the bar."""
    sess = GameSession(settings, players=["tsearch:hard", "search:beginner"], seed=3)
    sess.countdown = 0
    m = sess.match
    t, pz = m.players

    def charged():
        sess.advance_fx(1.0)
        return t.gauge > 0
    assert run(sess, charged, limit=60 * 120)
    assert m.stored_attack(pz) > 0
    assert sum(sess.tray(1)) == pz.pending + pz.incoming          # the charge is not in the tray

    def sent():
        sess.advance_fx(1.0)
        return any(sh["col"] == "gauge" for sh in sess.shots)
    assert run(sess, sent, limit=60 * 120)
    sh = next(sh for sh in sess.shots if sh["col"] == "gauge")
    assert sh["src"] == 0 and sh["dst"] == 1 and sh["delta"] > 0


def test_no_animations_in_a_whole_game(settings):
    """Popups stand for a moment and go, also while an untimed game waits; no orbs fly; every phase is over at once."""
    settings["no_animations"] = True
    s = GameSession(settings)
    seen = 0
    for _ in range(60000):
        if s.match.over or seen > 40:
            break
        s.tick()
        s.advance_fx(1.0)
        if s.holding:
            time.sleep(0.0005)
        seen += any(p is not None for p in s.popups)
        assert not s.shots and s.tray_change == [None, None]
        assert all(p.phase == PH_FALL or not p.alive for p in s.match.players)
    assert seen
    popup = next((p for p in s.popups if p is not None), None) or {"text": "1-chain", "frame": 0, "shown": s.fx_now}
    s.popups = [popup, None]
    s.advance_fx(100.0)                                 # the match clock stands still, the popup leaves all the same
    assert s.popups == [None, None]
    s.close()
