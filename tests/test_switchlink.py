"""The console link, tested against the simulated console: pixels in, button presses out.

These tests prove the plumbing. They say nothing about the real game's picture or timing.
"""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from chainbot import core
from chainbot.ai import search
from chainbot.ai.search import SearchAI
from chainbot.rules import W, H, VIS, GARBAGE, MOVE_X, MOVE_ROT
from switchlink import CANON_W, CANON_H
from switchlink.bot import infer_move
from switchlink.config import Config, DEFAULTS
from switchlink.controller import (Controller, NullBackend, TcpBackend, encode_state, decode_state, hat_value,
                                   ALL_BUTTONS, BUTTON_BITS)
from switchlink.inputs import InputSequencer, plan, simulate, press_times, timed_result
from switchlink.layout import Layout
from switchlink.probe import falling_cells
from switchlink.selftest import run_closed_loop, sim_config
from switchlink.sim import SimGame, Camera, sim_layout_dict
from switchlink.tracker import GameTracker, settled_part
from switchlink.vision import Rectifier, ColorModel, Reader, UNKNOWN


@pytest.fixture(scope="module", autouse=True)
def _warm():
    search.warmup()


def fill(game, rng, player=0, height=8, garbage=0.15):
    b = game.match.players[player].board
    b[:] = 0
    for x in range(W):
        for y in range(int(rng.integers(0, height + 1))):
            b[x, y] = GARBAGE if rng.random() < garbage else int(rng.integers(1, 5))
    return b


# ----------------------------------------------------------------------------- configuration, layout
def test_sim_layout_file_matches_the_simulated_console():
    on_disk = Layout.load("sim").to_dict()["players"]
    for a, b in zip(on_disk, sim_layout_dict()["players"]):
        assert a["field"] == pytest.approx(b["field"])
        for pa, pb in zip(a["next"], b["next"]):
            assert pa["axis"] == pytest.approx(pb["axis"]) and pa["partner"] == pytest.approx(pb["partner"])
    guess = Layout.load("versus_guess")
    assert not guess.verified and len(guess.players) == 2


def test_layout_cells_tile_the_field():
    pl = Layout.load("sim").players[0]
    x0, y0, x1, y1 = pl.field
    assert pl.cell_rect(0, 0)[0] == pytest.approx(x0) and pl.cell_rect(0, 0)[3] == pytest.approx(y1)
    assert pl.cell_rect(W - 1, VIS - 1)[2] == pytest.approx(x1) and pl.cell_rect(W - 1, VIS - 1)[1] == pytest.approx(y0)


def test_config_merges_defaults_and_round_trips(tmp_path):
    path = tmp_path / "config.json"
    cfg = Config({"capture": {"device": 3}, "controller": {"map": {"cw": "X"}}}, path)
    assert cfg["capture"]["device"] == 3 and cfg["capture"]["fps"] == DEFAULTS["capture"]["fps"]
    assert cfg["controller"]["map"] == {"cw": "X"}                 # a map replaces, it does not merge
    cfg["bot"]["mode"] = "play"
    cfg.save()
    again = Config.load(path)
    assert again["bot"]["mode"] == "play" and again["capture"]["device"] == 3
    assert Config.load(tmp_path / "missing.json")["bot"]["mode"] == DEFAULTS["bot"]["mode"]


# ----------------------------------------------------------------------------- controller
def test_serial_frame_round_trips_every_button_and_rejects_damage():
    for b in ALL_BUTTONS:
        f = encode_state({b})
        assert len(f) == 9 and f[0] == 0xA5 and decode_state(f) == frozenset({b})
    held = {"A", "ZR", "DPAD_LEFT", "DPAD_DOWN", "PLUS"}
    f = encode_state(held)
    assert decode_state(f) == frozenset(held)
    assert f[1] | (f[2] << 8) == BUTTON_BITS["A"] | BUTTON_BITS["ZR"] | BUTTON_BITS["PLUS"] and f[3] == 5
    assert encode_state(())[1:8] == bytes([0, 0, 8, 128, 128, 128, 128])        # neutral report
    bad = bytearray(f)
    bad[2] ^= 0x10
    assert decode_state(bytes(bad)) is None and decode_state(f[:8]) is None
    assert hat_value({"DPAD_LEFT", "DPAD_RIGHT"}) == 8 and hat_value({"DPAD_UP", "DPAD_RIGHT"}) == 1
    assert TcpBackend.line({"B", "A"}) == b"STATE A,B\n" and TcpBackend.line(()) == b"STATE\n"


def test_controller_maps_actions_and_sends_only_changes():
    back = NullBackend()
    c = Controller(back, {"left": "DPAD_LEFT", "cw": "A"}, keepalive_ms=0)
    c.set_actions({"left"}, 0.0)
    c.set_actions({"left"}, 0.01)
    c.set_actions({"left", "cw"}, 0.02)
    c.set_actions((), 0.03)
    assert [b for _t, b in back.history] == [frozenset({"DPAD_LEFT"}), frozenset({"DPAD_LEFT", "A"}), frozenset()]
    c.set_actions({"unknown"}, 0.04)
    assert c.buttons == frozenset()
    c.release_all()


# ----------------------------------------------------------------------------- vision
def test_reader_recovers_rendered_boards_exactly(rng):
    game = SimGame(seed=2)
    game.pre = 0
    for i in range(2):
        fill(game, rng, i)
    cfg = sim_config()
    reader = Reader(Layout.load(cfg["layout"]), ColorModel(cfg["colors"]))
    r = reader.read(game.render())
    for i in range(2):
        assert (r.players[i].cells == game.match.players[i].board[:, :VIS]).all()
        p = game.match.players[i]
        assert r.players[i].next == [game.match.pair(p.pair_idx), game.match.pair(p.pair_idx + 1)]


def test_reader_works_through_a_skewed_blurred_noisy_camera(rng):
    game = SimGame(seed=3)
    game.pre = 0
    for i in range(2):
        fill(game, rng, i)
    cam = Camera(latency=0, blur=1.5, noise=6.0)
    cfg = sim_config(cam)
    rect = Rectifier(cfg["screen"]["corners"])
    reader = Reader(Layout.load(cfg["layout"]), ColorModel(cfg["colors"]))
    shot = cam.shoot(game.render())
    assert shot.shape[:2] == (720, 1280)
    canon = rect.warp(shot)
    assert canon.shape[:2] == (CANON_H, CANON_W)
    r = reader.read(canon)
    for i in range(2):
        assert (r.players[i].cells == game.match.players[i].board[:, :VIS]).all()
        assert float(r.players[i].conf.min()) > 0.2
    # without rectifying, the same camera picture is read wrongly: the calibration matters
    wrong = Reader(Layout.load(cfg["layout"]), ColorModel(cfg["colors"])).read(cv2.resize(shot, (CANON_W, CANON_H)))
    assert not (wrong.players[0].cells == game.match.players[0].board[:, :VIS]).all()


def test_color_model_unknowns_and_samples():
    cm = ColorModel(DEFAULTS["colors"])
    kinds, conf = cm.classify(np.array([[60, 60, 230], [26, 22, 20], [255, 0, 255], [170, 170, 170]], np.float32))
    assert list(kinds[:2]) == [1, 0] and kinds[3] == 6 and conf[0] > 0.5
    orange = np.array([[0, 140, 255]], np.float32)
    before, _ = cm.classify(orange)
    cm.clear_kind(4)
    cm.add_sample(4, orange[0])
    after, _ = cm.classify(orange)
    assert after[0] == 4 and cm.to_cfg()["prototypes"][-1]["kind"] == 4
    far = ColorModel(dict(DEFAULTS["colors"], max_distance=5.0))
    assert far.classify(np.array([[120, 90, 200]], np.float32))[0][0] == UNKNOWN
    assert before[0] in (1, 4, UNKNOWN)


def test_settled_part_and_falling_cells():
    cells = np.zeros((W, VIS), np.int8)
    cells[0, 0:3] = [1, 2, 6]
    cells[2, 0] = 3
    cells[2, 9] = 4            # a pair in the air
    cells[2, 10] = 1
    board, clean = settled_part(cells)
    assert not clean and board[2, 9] == 0 and board[0, 2] == 6 and board.shape == (W, H)
    assert falling_cells(cells) == [(2, 9), (2, 10)]
    cells[2, 9:11] = 0
    assert settled_part(cells)[1] and falling_cells(cells) == []


# ----------------------------------------------------------------------------- inputs
def test_plan_reaches_every_placement_on_an_empty_board():
    b = core.new_board()
    for m in range(22):
        tx, tr = int(MOVE_X[m]), int(MOVE_ROT[m])
        path, free = plan(b, tx, tr)
        assert path is not None and simulate(b, path) == (tx, tr)
        if free:
            moves = [a for a in path if a in "LR"]
            rots = [a for a in path if a in "AB"]
            assert simulate(b, rots + moves) == (tx, tr) == simulate(b, moves + rots)


def test_sequencer_taps_then_drops_and_stops_when_told():
    seq = InputSequencer({"tap_ms": 50, "gap_ms": 30, "parallel": True, "soft_drop": True, "soft_ms_per_row": 30,
                          "drop_extra_ms": 60})
    seq.start(["L", "L", "B"], True, now=0.0, drop_rows=5)
    seen = [(round(t, 3), seq.update(t)) for t in np.arange(0.0, 0.60, 0.01)]
    held = lambda t: dict(seen)[round(t, 3)]                   # noqa: E731
    assert held(0.02) == {"left", "cw"} and held(0.06) == frozenset() and held(0.10) == {"left"}
    assert held(0.14) == frozenset()
    downs = [t for t, a in seen if a == {"down"}]
    assert downs and min(downs) >= 0.16 + 0.03 - 1e-9          # one gap after the last tap
    assert max(downs) <= 0.16 + 5 * 0.03 + 0.06 + 0.011        # only as long as the fall should take
    assert not seq.busy()
    # sequential when the order matters; nothing held once the pair has landed
    seq.start(["B", "R"], False, now=1.0)
    assert seq.update(1.01) == {"cw"} and seq.update(1.09) == {"right"}
    seq.landed()
    assert seq.update(1.10) == frozenset() and not seq.busy()


def test_timed_result_knows_a_late_press_is_blocked():
    b = core.new_board()
    b[3, 0:11] = [1, 2] * 5 + [1]                               # column 3 is eleven high
    path, free = plan(b, 4, 0)
    assert path == ["R", "R"]
    quick = press_times(path, False, 0.05, 0.05, 0.03)
    late = press_times(path, False, 0.45, 0.05, 0.03)           # after the pair has dropped a row
    assert timed_result(b, quick, 0.4, 0.5) == (4, 0)
    assert timed_result(b, late, 0.4, 0.5)[0] == 2              # stuck behind the tall column
    par = press_times(["L", "B", "L"], True, 0.0, 0.05, 0.03)
    assert [a for _t, a in par] == ["B", "L", "L"] and par[0][0] == par[1][0] == 0.0


def test_infer_move_finds_what_a_pair_did():
    prev = core.new_board()
    prev[0, 0:3] = 1
    prev[1, 0] = GARBAGE
    hs = np.zeros(W, np.int32)
    for m in (0, 6, 12, 20):
        b = prev.copy()
        core.get_heights(b, hs)
        core.place(b, hs, int(MOVE_X[m]), int(MOVE_ROT[m]), 1, 2)
        info = np.zeros(4, np.int32)
        score = core.resolve(b, np.zeros((W, H), np.int8), np.zeros((W, H), np.int8), info, 0)
        seen = b.copy()
        seen[5, int((seen[5] != 0).sum())] = GARBAGE            # garbage that fell afterwards is ignored
        got = infer_move(prev, (1, 2), seen)
        assert got is not None and got[1] == score and got[2] == info[0]
        assert (np.where(got[4] == GARBAGE, 0, got[4]) == np.where(b == GARBAGE, 0, b)).all()
    nonsense = prev.copy()
    nonsense[4, 0:3] = 3
    assert infer_move(prev, (1, 2), nonsense) is None


# ----------------------------------------------------------------------------- tracking
class _Reading:
    def __init__(self, cells_me, next_me, cells_opp, next_opp, t):
        self.t = t
        self.players = []
        for c, n in ((cells_me, next_me), (cells_opp, next_opp)):
            p = type("P", (), {})()
            p.cells, p.next = c, n
            self.players.append(p)


def test_tracker_sees_a_spawn_even_when_the_queue_does_not_change():
    game = SimGame(seed=4, solo=True)
    game.match.seq[:8] = (1, 2)                                 # eight identical pairs in a row
    cfg = sim_config(mode="watch")
    cfg["tracker"]["opponent"] = False
    from switchlink.bot import SwitchBot
    bot = SwitchBot(cfg, Controller(game.backend(), game.map, keepalive_ms=0), SearchAI("easy", seed=1), sync=True)
    extra = 0
    for frame in range(1, 60 * 40):
        game.tick()
        bot.process(game.render(), now=frame / 60.0)
        if game.match.players[0].turn_id >= 4:
            extra += 1                                          # a few frames for the bot to notice
            if extra > 15:
                break
    assert game.match.players[0].turn_id == 4
    assert bot.stats.turns == game.match.players[0].turn_id      # every spawn noticed, none twice
    assert bot.tracker.me.current == (1, 2)


def test_opponent_chain_is_projected_into_incoming_garbage():
    cfg = dict(DEFAULTS["tracker"], chain_confirm_frames=3)
    tr = GameTracker(cfg, side=0)
    empty = np.zeros((W, VIS), np.int8)
    q1, q2, q3 = [(1, 2), (3, 4)], [(3, 4), (2, 2)], [(2, 2), (1, 1)]
    opp = empty.copy()
    opp[0, 0:3] = 1
    opp[1, 0:3] = [2, 2, 2]
    t = 0.0

    def feed(cells_opp, nxt_opp, n, nxt_me=q1):
        nonlocal t
        for _ in range(n):
            t += 1 / 60
            tr.update(_Reading(empty, nxt_me, cells_opp, nxt_opp, t))

    feed(opp, q1, 5)
    assert tr.ledger.running == 0
    feed(opp, q2, 5)                                             # their next pair spawns: queue shifts
    assert tr.opp.turn == 1
    fired = opp.copy()
    fired[0, 3] = 1                                              # fourth blob lands: a 1-chain... plus
    fired[1, 3] = 2                                              # ... a second group of four
    feed(fired, q2, 12)
    assert tr.ledger.running == (40 + 40) // 70 or tr.ledger.running >= 1
    assert tr.observe().incoming_final == tr.ledger.running and tr.observe().opp_eta > 0
    feed(empty, q2, 14)                                          # the blobs are gone
    feed(empty, q3, 5)                                           # and their next pair spawns
    assert tr.ledger.running == 0 and tr.ledger.pending >= 1
    tr.we_fired(70 * 5)
    assert tr.ledger.pending == 0


def test_the_match_clock_starts_with_our_first_pair_and_drives_margin_time():
    tr = GameTracker(DEFAULTS["tracker"], side=0)
    empty = np.zeros((W, VIS), np.int8)
    a, b = [(1, 2), (3, 4)], [(3, 4), (2, 2)]
    t = 5000.0                                                   # (camera time: the seconds since the PC started)

    def feed(nxt, seconds):
        nonlocal t
        for _ in range(int(seconds * 10)):
            t += 0.1
            tr.update(_Reading(empty, nxt, empty, nxt, t))

    feed(a, 2)                                                   # the queue is shown before the match starts
    assert tr.frame() == 0
    feed(b, 1)
    assert tr.me.turn == 1 and 0 < tr.observe().frame <= 60 and tr.observe().target_points == 70
    feed(b, 97)
    assert tr.observe().target_points == 52
    assert tr.observe().link_frames == 82


# ----------------------------------------------------------------------------- closed loop
def test_closed_loop_places_every_pair_where_the_ai_chose():
    r = run_closed_loop(moves=22, seed=3, solo=True)
    assert r["turns"] == 22 and r["compared"] >= 20
    assert r["placed_right"] == r["compared"] and r["board_errors"] == 0 and r["pair_errors"] == 0
    assert r["matched"] == r["checked"] and r["unexplained"] == 0 and r["stale"] == 0


def test_closed_loop_through_the_camera_against_an_opponent():
    cam = Camera(latency=4)
    cfg = sim_config(cam)
    cfg["inputs"]["latency_ms"] = 117                            # what the timing probe measures here
    r = run_closed_loop(moves=20, seed=7, camera=cam, opponent=SearchAI("easy", seed=2), cfg=cfg)
    assert r["turns"] >= 12 or r["over"]
    assert r["board_errors"] == 0 and r["pair_errors"] == 0 and r["unexplained"] == 0
    assert r["placed_right"] >= r["compared"] - 1


def test_advise_mode_never_presses_a_button():
    r = run_closed_loop(moves=4, seed=5, solo=True, mode="advise")
    assert r["bot"].controller.sent == 0 and r["game"].held == frozenset()
    assert r["bot"].stats.decided >= 3 and r["bot"].decision is not None


def test_timing_probe_measures_the_simulated_console():
    cam = Camera(latency=5)
    r = run_closed_loop(camera=cam, solo=True, moves=22, seed=4, mode="probe")
    res = r["bot"].probe.result()
    assert res["fall_ms_per_row"] == pytest.approx(16 * 1000 / 60, abs=20)   # 16 frames a row (Tsu 2P)
    assert res["soft_ms_per_row"] == pytest.approx(33.3, abs=6)       # 2 frames a row
    assert res["latency_ms"] == pytest.approx((5 + 2) * 1000 / 60, abs=20)   # camera delay + frames to believe


def test_cheater_excluded_from_switchlink():
    from chainbot.ui.play import player_choices
    from switchlink.tracker import GameTracker
    desktop_puyo = [spec for spec, _ in player_choices(None, "puyo", include_cheat=True)]
    desktop_tetris = [spec for spec, _ in player_choices(None, "tetris", include_cheat=True)]
    switch_puyo = [spec for spec, _ in player_choices(None, "puyo", include_cheat=False)]
    assert "search:cheater" in desktop_puyo
    assert "tsearch:cheater" in desktop_tetris
    assert "search:cheater" not in switch_puyo

    # SwitchLink observations never carry cheat_pairs
    tr = GameTracker(sim_config()["tracker"])
    o = tr.observe()
    assert getattr(o, "cheat_pairs", None) is None
    assert getattr(o, "opp_cheat_pairs", None) is None

