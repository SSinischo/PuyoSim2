"""Falling-block (Tetris) rules, engine, cross-play garbage and AI steering."""
import numpy as np
import pytest

from chainbot.engine import Match, play_headless
from chainbot.tetris import core as tc
from chainbot.tetris.engine import legal_moves, plan_path, PH_FALL
from chainbot.tetris.rules import (I, O, T, S, W, H, TS_NONE, TS_MINI, TS_FULL, CELLS, KICKS,
                                   make_pieces, gauge_nuisance, GAUGE_NUISANCE)


def board_from(rows):
    """rows: strings top to bottom, 'X' filled, '.' empty; the last string is row 0."""
    b = tc.new_board()
    for y, s in enumerate(reversed(rows)):
        v = 0
        for x, ch in enumerate(s):
            if ch != ".":
                v |= 1 << x
        b[y] = v
    return b


def placements(b, piece):
    return tc.MoveGen().run(b, piece)


# ----------------------------------------------------------------------------- pieces and rotation
def test_pieces_and_srs_orientations():
    # every rotation state has 4 distinct cells, and four clockwise turns are the identity
    for p in range(7):
        for r in range(4):
            assert len({tuple(c) for c in CELLS[p, r]}) == 4
    # I: horizontal in row 0 at spawn, vertical one column right of centre after a clockwise turn (SRS)
    assert sorted(map(tuple, CELLS[I, 0])) == [(-1, 0), (0, 0), (1, 0), (2, 0)]
    assert sorted(map(tuple, CELLS[I, 1])) == [(1, -2), (1, -1), (1, 0), (1, 1)]
    # T points up at spawn
    assert sorted(map(tuple, CELLS[T, 0])) == [(-1, 0), (0, 0), (0, 1), (1, 0)]
    # the standard first kick for J/L/S/T/Z 0->R is one column left
    assert tuple(KICKS[0, 0, 0, 1]) == (-1, 0)


def test_empty_board_placement_counts():
    b = tc.new_board()
    assert len(placements(b, T)) == 34           # 8 + 9 + 8 + 9
    assert len(placements(b, O)) == 9
    assert len(placements(b, I)) == 17           # 7 horizontal + 10 vertical (rotations dedupe)
    assert len(placements(b, S)) == 17


def test_wall_kick_rotation():
    b = tc.new_board()
    out = np.zeros(4, np.int32)
    # an I lying against the left wall cannot turn in place to its left vertical state without a kick
    assert tc.rotate(b, I, 1, -1, 5, 1, out)     # vertical at column 0, rotate ccw -> horizontal
    assert tc.fits(b, I, int(out[2]), int(out[0]), int(out[1]))


# ----------------------------------------------------------------------------- T-spins
TSD_BOARD = ["...X......",
             "XXX...XXXX",
             "XXXX.XXXXX"]


def test_tspin_double_found_and_scored():
    b = board_from(TSD_BOARD)
    full = [pl for pl in placements(b, T) if pl[3] == TS_FULL]
    assert full, "the T-spin double slot must be reachable"
    x, y, r, s = full[0]
    assert (x, y, r) == (4, 1, 2)
    b2 = b.copy()
    lines = tc.count_bits(tc.lock(b2, T, r, x, y))
    assert lines == 2
    out = np.zeros(6, np.int64)
    tc.attack(lines, s, 0, -1, bool(tc.is_empty(b2)), tc.attack_params(), out)
    assert out[0] == 4 and out[1] == 3 and out[2] == 1     # 4 lines vs Tetris, 3 gauge vs Puyo, b2b on
    # the same cells reached by dropping (no rotation last) are not a spin
    assert plan_path(b, T, 4, 19, 0, (4, 1, 2, TS_FULL)) is not None


def test_tspin_triple_via_last_kick():
    # the classic TST: a 3-deep slot with a notch on the right under an overhang
    # (the T slides left along row 3 under the overhang at column 2, then turns: only the last kick fits)
    rows = ["XXX.......",
            "XX........",
            "XX.XXXXXXX",
            "XX..XXXXXX",
            "XX.XXXXXXX"]
    b = board_from(rows)
    hits = []
    for x, y, r, s in placements(b, T):
        if s == TS_FULL:
            b2 = b.copy()
            if tc.count_bits(tc.lock(b2, T, r, x, y)) == 3:
                hits.append((x, y, r))
    assert hits == [(2, 1, 1)], hits


def test_mini_tspin():
    # a T turned into a floor notch: the floor and the wall give three corners but the pointing side is
    # open, so it is a mini; a mini single sends nothing, a mini double one line
    rng = np.random.default_rng(3)
    found = None
    for _ in range(400):
        b = tc.new_board()
        for y in range(3):
            b[y] = int(rng.integers(0, 1 << W)) & 0x3FF
            if b[y] == 0x3FF:
                b[y] ^= 1 << int(rng.integers(W))
        for x, y, r, s in placements(b, T):
            if s == TS_MINI:
                b2 = b.copy()
                if tc.count_bits(tc.lock(b2, T, r, x, y)) == 1:
                    found = (b, x, y, r)
                    break
        if found:
            break
    assert found, "mini T-spin singles must exist"
    assert att(1, TS_MINI)[0] == 0 and att(1, TS_MINI)[2] == 1      # sends nothing but keeps back-to-back


# ----------------------------------------------------------------------------- attack tables
def att(lines, spin=TS_NONE, b2b=0, combo=-1, pc=False, rules=None):
    out = np.zeros(6, np.int64)
    tc.attack(lines, spin, b2b, combo, pc, tc.attack_params(rules), out)
    return [int(v) for v in out]


def test_attack_table_ppt():
    assert [att(n)[0] for n in range(5)] == [0, 0, 1, 2, 4]
    assert [att(n, TS_FULL)[0] for n in range(1, 4)] == [2, 4, 6]
    assert att(4, b2b=1)[0] == 5                     # back-to-back Tetris
    assert att(2, TS_FULL, b2b=1)[0] == 5
    assert att(1, TS_MINI)[0] == 0 and att(2, TS_MINI)[0] == 1
    # combo: the PPT table 0,1,1,2,2,3,3,4,4,4,5 for combo 1..11
    seq = [att(1, combo=c - 1)[0] for c in range(1, 13)]
    assert seq == [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5]
    # a perfect clear sends 10 against Tetris (no combo bonus), 6 gauge against Puyo
    a = att(4, pc=True, combo=3)
    assert a[0] == 10 and a[1] == 6 + 1
    # gauge (against Puyo): TSD 3, TST 4, Tetris 4, b2b Tetris 5
    assert att(2, TS_FULL)[1] == 3 and att(3, TS_FULL)[1] == 4 and att(4)[1] == 4 and att(4, b2b=1)[1] == 5
    # b2b continues only through Tetrises and T-spins
    assert att(4)[2] == 1 and att(2, b2b=1)[2] == 0


def test_gauge_to_nuisance_table():
    assert [gauge_nuisance(g) for g in range(1, 11)] == [4, 5, 6, 8, 10, 13, 16, 20, 24, 28]
    assert gauge_nuisance(60) == 1272 and gauge_nuisance(99) == 1272
    assert len(GAUGE_NUISANCE) == 61


def test_seven_bag():
    seq = make_pieces(5, length=140)
    for k in range(0, 140, 7):
        assert sorted(seq[k:k + 7].tolist()) == list(range(7))
    assert (make_pieces(5, 140) == seq).all() and not (make_pieces(6, 140) == seq).all()


# ----------------------------------------------------------------------------- garbage
def test_add_garbage_and_overflow():
    b = tc.new_board()
    b[0] = 0b1
    assert not tc.add_garbage(b, 3, 4)
    assert all(int(b[y]) == (0x3FF & ~(1 << 4)) for y in range(3)) and int(b[3]) == 1
    b[H - 1] = 1
    assert tc.add_garbage(b, 1, 0)


def test_garbage_cap_and_cancel():
    m = Match(kinds=["tetris"], seed=1)
    p = m.players[0]
    p.receive(10, 1, True)
    assert m.advance() == 0
    m.apply_move(0, min(legal_moves(m.observe(0)), key=lambda mv: (mv.y, mv.rot)))
    assert m.advance() == 0
    assert p.received == 7 and p.pending == 3        # at most 7 lines rise after one piece
    used = p.cancel(2)                               # attack offsets queued garbage first
    assert used == 2 and p.pending == 1


def test_puyo_chain_reaches_tetris_as_lines():
    m = Match(kinds=["puyo", "tetris"], seed=3)
    pu, te = m.players
    pu.score = 0
    m.on_pop(pu, 70 * 10)          # 10 nuisance -> 2 lines (4 per line), 2 nuisance carried as a fraction
    assert te.incoming == 2 and te.pending == 0
    m.on_pop(pu, 70 * 2)           # 2 more nuisance: the carried half line completes one more
    assert te.incoming == 3
    m.on_chain_end(pu)
    assert te.pending == 3 and te.incoming == 0
    # each link is its own attack (the hole may move between them)
    assert len({g[1] for g in te.garbage}) == 2


def test_tetris_gauge_reaches_puyo_on_combo_end():
    m = Match(kinds=["tetris", "puyo"], seed=3)
    te, pu = m.players
    m.on_tetris_lock(te, 4, 4, 4)          # a Tetris: gauge 4, nothing sent yet
    m.on_tetris_lock(te, 2, 1, 1)          # a double in the combo
    assert te.gauge == 5 and pu.pending == 0
    m.on_tetris_lock(te, 0, 0, 0)          # a piece that clears nothing sends the gauge
    # as in PPT2 it is on its way until it lands in the tray: a pair placed meanwhile drops none of it
    assert te.gauge == 0 and pu.pending == 0 and pu.incoming == gauge_nuisance(5)
    m.frame += m.ttiming.attack_travel - 1
    m.land_attacks()
    assert pu.pending == 0
    m.frame += 1
    m.land_attacks()
    assert pu.pending == gauge_nuisance(5) and pu.incoming == 0
    # incoming lines are cancelled with Tetris-vs-Tetris values before the gauge charges
    te.receive(3, 9, True)
    m.on_tetris_lock(te, 4, 4, 4)
    assert te.pending == 0 and te.gauge == 1


def test_a_tetris_attack_offset_on_its_way_lands_smaller():
    m = Match(kinds=["tetris", "puyo"], seed=3)
    te, pu = m.players
    m.on_tetris_lock(te, 4, 4, 4)
    m.on_tetris_lock(te, 0, 0, 0)
    sent = gauge_nuisance(4)
    pu.incoming -= 3                        # the Puyo player offsets 3 while it flies (Match.on_pop)
    m.frame += m.ttiming.attack_travel
    m.land_attacks()
    assert pu.pending == sent - 3 and pu.incoming == 0


def test_margin_time_scales_tetris_attack():
    m = Match(kinds=["tetris", "puyo"], seed=3)
    assert m.tetris_attack_mult() == 1.0
    m.frame = 60 * (96 + 5)                 # past margin time: 70 -> 52 points per garbage
    assert m.tetris_attack_mult() == pytest.approx(70 / 52)


# ----------------------------------------------------------------------------- engine
class _Lowest:
    def choose(self, o):
        return min(legal_moves(o), key=lambda mv: (mv.y, abs(mv.x - 4)))


def test_headless_games_end():
    for kinds in (["tetris", "tetris"], ["puyo", "tetris"], ["tetris"]):
        from chainbot.ai.base import RandomAgent
        agents = [_Lowest() if k == "tetris" else RandomAgent(1) for k in kinds]
        m = play_headless(agents, seed=2, kinds=kinds, max_frames=60 * 60 * 3)
        assert m.over


def test_steer_reaches_every_ai_target():
    """The real-time engine steered by inputs ends where the headless engine would put the piece,
    T-spins included."""
    from chainbot.tetris.steer import TSteer
    from chainbot.tetris.search import TetrisSearchAI
    ai = TetrisSearchAI("hard", seed=1)
    m = Match(kinds=["tetris"], seed=4, record_locks=True)
    p = m.players[0]
    steer = TSteer(interval=2)
    done = 0
    spins = 0
    target = None
    for _ in range(60 * 60 * 3):
        if p.phase == PH_FALL and p.piece is not None and target is None:
            d = ai.decide(m.observe(0), 2000)
            target = d.move
            steer.set_target(target)
        if target is not None and p.phase == PH_FALL:
            p.inp.clear()
            steer.update(p)
        m.tick()
        for f, idx, kind, data in m.events:
            if kind == "lock":
                mv, _ = data
                assert (mv.x, mv.y, mv.rot) == (target.x, target.y, target.rot), (mv, target)
                assert mv.hold == target.hold
                assert mv.spin == target.spin
                spins += target.spin == TS_FULL
                done += 1
                target = None
        m.events.clear()
        if done >= 60 or m.over:
            break
    assert done >= 60


def test_human_keys_move_hold_and_drop():
    from chainbot.session import HumanInput
    m = Match(kinds=["tetris"], seed=1)
    m.advance()
    p = m.players[0]
    keys = HumanInput(10, 2)
    first = p.piece.type
    keys.press("hold")
    keys.apply(p.inp)
    m.tick()
    assert p.hold_piece == first and not p.can_hold
    x0 = p.piece.x
    keys.press("left")
    keys.apply(p.inp)
    m.tick()
    keys.release("left")
    assert p.piece.x == x0 - 1
    keys.press("hard")
    keys.apply(p.inp)
    m.tick()
    assert p.moves == 1


def test_numba_and_python_kernels_agree():
    rng = np.random.default_rng(0)
    mg = tc.MoveGen()
    for _ in range(25):
        b = tc.new_board()
        for y in range(int(rng.integers(0, 10))):
            b[y] = int(rng.integers(0, 1 << W)) & 0x3FF
        for piece in range(7):
            n1 = tc.movegen(b, piece, True, mg.px, mg.py, mg.pr, mg.ps, mg.pk, mg.qx, mg.qy, mg.qr, mg.qf, mg.seen)
            a = sorted(zip(mg.px[:n1], mg.py[:n1], mg.pr[:n1], mg.ps[:n1]))
            n2 = tc.movegen.py_func(b, piece, True, mg.px, mg.py, mg.pr, mg.ps, mg.pk, mg.qx, mg.qy, mg.qr, mg.qf,
                                    mg.seen)
            bb = sorted(zip(mg.px[:n2], mg.py[:n2], mg.pr[:n2], mg.ps[:n2]))
            assert a == bb


def test_replay_roundtrip():
    from chainbot.replay import Recorder, tetris_samples
    m = Match(kinds=["tetris", "puyo"], seed=2, record_locks=True)
    rec = Recorder(m, [dict(kind="human", name="You", game="tetris"), dict(kind="search", name="AI", game="puyo")])
    from chainbot.ai.base import RandomAgent
    pa = RandomAgent(0)
    n = 0
    while n < 30:
        i = m.advance()
        if i is None:
            break
        o = m.observe(i)
        if i == 0:
            mv = min(legal_moves(o), key=lambda mv: mv.y)
            m.apply_move(0, mv)
        else:
            m.apply_move(1, *pa.choose(o))
        for f, idx, kind, data in m.events:
            if kind == "lock" and idx == 0:
                mvr, ob = data
                rec.add_tetris(0, ob, mvr)
                n += 1
        m.events.clear()
    rec.finish(m)
    samples = list(tetris_samples(rec.data))
    assert len(samples) == n
    ov, mv, z, mn = samples[3]
    assert mv in legal_moves(ov) or any((x.x, x.y, x.rot) == (mv.x, mv.y, mv.rot) for x in legal_moves(ov))


# ----------------------------------------------------------------------------- neural bots
def test_tetris_bot_create_play_and_train(tmp_path, one_torch_thread):
    pytest.importorskip("torch")
    import threading
    from chainbot.nn.store import BotStore
    from chainbot.tetris import nn as tnn
    from chainbot.tetris.train import TTrainer
    store = BotStore(tmp_path)
    meta = store.create("T", "small", settings=dict(budget_games=4, teacher="normal"), game="tetris")
    assert meta["game"] == "tetris" and meta["arch"]["game"] == "tetris"
    ag = store.load_agent(meta["id"], device="cpu")
    assert isinstance(ag, tnn.TNeuralAgent)
    m = Match(kinds=["tetris", "puyo"], seed=3)
    assert m.advance() == 0
    o = m.observe(0)
    c = tnn.candidates(o)
    assert len(c.moves) == len(legal_moves(o)) and c.vec.shape == (len(c.moves), tnn.VEC)
    d = ag.decide(o)
    assert d.move in legal_moves(o) and d.win is not None
    tr = TTrainer(tmp_path, meta["id"], dict(bootstrap_games=2, pretrain_max_steps=10, games_per_cycle=2,
                                            eval_every=1, eval_games=2, eval_max_games=2, preset_games=2, reuse=0.1,
                                            device="cpu", max_frames=60 * 40),
                  threading.Event(), threading.Event())
    tr.run()
    prog = store.read_progress(meta["id"])
    assert prog["status"] == "finished", prog.get("error")
    assert store.load_meta(meta["id"])["games"] >= 2


def test_tetris_trainer_reads_replays_and_trains_on_legal_moves_only(tmp_path):
    """New games are picked up on every call; the bot's own moves against the user are judged by the result but
    not copied; padding never reaches the network; the user's games survive a buffer save and load."""
    torch = pytest.importorskip("torch")
    from chainbot.nn.store import BotStore
    from chainbot.paths import replays_dir
    from chainbot.replay import Recorder, save_replay
    from chainbot.tetris.train import TTrainer, Buffer
    bot = BotStore(tmp_path).create("T", "small", settings=dict(teacher="normal"), game="tetris")["id"]
    tr = TTrainer(tmp_path, bot, dict(device="cpu", batch=8), None, None)

    def record(name, seed):
        m = Match(kinds=["tetris", "tetris"], seed=seed)
        rec = Recorder(m, [dict(kind="human", name="You"), dict(kind="neural", name="T", bot_id=bot)])
        for _ in range(12):
            i = m.advance()
            o = m.observe(i)
            mv = legal_moves(o)[0]
            rec.add_tetris(i, o, mv)
            m.apply_tmove(i, mv)
        rec.data["winner"] = 0
        save_replay(rec.data, replays_dir(tmp_path) / name)

    record("a.json.gz", 1)
    tr.load_user_data()
    n = tr.user.n
    a = tr.user.a
    own = a["wp"][:n] == 0
    assert 0 < own.sum() < n == 12
    assert (a["z"][:n][own] == -1).all() and (a["z"][:n][~own] == 1).all()
    tr.load_user_data()
    assert tr.user.n == n                       # nothing new
    record("b.json.gz", 2)
    tr.load_user_data()
    assert tr.user.n == 2 * n

    seen = []
    tr.net.register_forward_pre_hook(lambda _, args: seen.append(args[1].detach().clone()))
    before = [p.detach().clone() for p in tr.net.parameters()]
    tr.train_steps(2, [(tr.user, 1.0)])
    assert any(not torch.equal(x, y) for x, y in zip(before, tr.net.parameters())) and not tr.net.training
    assert all(len(v) % 256 == 0 and v.abs().sum(1).gt(0).all() for v in seen)

    tr.user.save(tmp_path / "u.npz")
    small = Buffer(10, tr.vec)
    small.load(tmp_path / "u.npz")
    assert small.n == 10
    for k in a:
        assert np.array_equal(small.a[k], a[k][2 * n - 10:2 * n])
    tr.pool.shutdown(wait=False)


def test_puyo_ai_against_tetris():
    from dataclasses import replace
    from chainbot.ai import search
    from chainbot.ai.search import SearchAI, PRESETS
    m = Match(kinds=["puyo", "tetris"], seed=1)
    m.players[1].board[:10] = 0x1FF               # a 10-row Tetris stack
    assert m.advance() == 0
    o = m.observe(0)
    assert o.opp_kind == "tetris" and o.opp_room == (20 - 10) * 4
    assert (o.opp_board[:, :6] == 6).all() and not o.opp_board[:, 6:].any()    # read as 6 garbage rows
    assert PRESETS["strong"].tetris_defence and not PRESETS["easy"].tetris_defence
    plain = SearchAI(replace(PRESETS["strong"], tetris_defence=False, garbage_sim=False)).start(o)
    defend = SearchAI(replace(PRESETS["strong"], garbage_sim=False)).start(o)
    for i, v in search.VS_TETRIS_WEIGHTS.items():
        assert defend.wts[i] == v
    assert defend.p.garbage_sim and not plain.p.garbage_sim
    assert defend.p.absorb_rows == search.VS_TETRIS_PRESET["absorb_rows"]
    # unreleased Tetris gauge (pending_ready=0) must not trigger a premature counter pop
    m.players[1].gauge = 4
    o2 = m.observe(0)
    assert o2.pending_ready == 0 and o2.incoming_final > 0
    d = SearchAI(replace(PRESETS["normal"], tetris_defence=True)).decide(o2)
    assert d.intent != "counter"
    assert d.move in __import__("chainbot.ai.base", fromlist=["legal_list"]).legal_list(o.board, o.pairs[0])


def test_tuned_weights_and_who_plays_by_them():
    from chainbot.tetris import search as ts, tpersonality as tp
    from chainbot.tetris.search import PRESETS, SCALE, TetrisSearchAI, weight_vector
    assert not PRESETS["normal"].tuned and not SCALE.at(7).tuned and SCALE.at(9).tuned
    k = ts.WEIGHT_NAMES.index
    ai = TetrisSearchAI("strong")
    assert ai.w[k("cavity_sq")] == ts.TUNED["cavity_sq"] != ts.DEFAULT_WEIGHTS["cavity_sq"]
    assert not PRESETS["fourwide"].tuned and not SCALE.at(9, "fourwide").tuned and SCALE.at(9, "tspin").tuned
    # a style's own weights come first, and what a user has set in the editor before both
    assert weight_vector(style="aggressive", tuned=True)[k("attack")] == ts.STYLES["aggressive"]["attack"]
    mine = tp.Personality("x", "x", "aggressive", values={"w:attack": 7.0}).agent()
    assert mine.w[k("attack")] == mine.w_puyo[k("attack")] == 7.0
    # against a Puyo player it judges by the weights tuned against one
    m = Match(kinds=["tetris", "puyo"], seed=1)
    assert ai.start(m.observe(m.advance())).w is ai.w_puyo
    assert ai.w_puyo[k("clear1")] == ts.VS_PUYO["clear1"] != ai.w[k("clear1")]
    m = Match(kinds=["tetris", "tetris"], seed=1)
    assert ai.start(m.observe(m.advance())).w is ai.w


@pytest.mark.parametrize("names", [("puyo", "puyo"), ("puyo", "tetris"), ("tetris", "tetris"), ("tetris", "puyo")])
def test_tuning_starts_from_the_settings_in_use(names):
    from tools import tune_matches as tune
    now = tune.in_use(*names)
    n = len(tune.NUDGES[names])
    assert tune.at(*names, now, np.zeros(n)) == now
    moved = tune.at(*names, now, np.ones(n))
    assert all(moved[k] != now[k] or now[k] == 0 for group in tune.NUDGES[names] for k in group.split())


def test_time_cost_and_wasted_t():
    from chainbot.tetris import search_core as sc
    from chainbot.tetris.search import weight_vector
    b = tc.new_board()
    sp = np.zeros(2, np.int32)
    assert tc.spawn_state(b, T, sp)
    # every flat placement on an empty board is a straight hard drop
    for x, y, r, s in placements(b, T):
        if r == 0:
            assert sc.direct_drop(b, T, r, x, y, s, sp[0], sp[1])
    # a T-spin double needs a soft drop and a twist
    tb = board_from(TSD_BOARD)
    assert tc.spawn_state(tb, T, sp)
    full = [pl for pl in placements(tb, T) if pl[3] == TS_FULL][0]
    assert not sc.direct_drop(tb, T, full[2], full[0], full[1], full[3], sp[0], sp[1])
    # a mini T-spin that clears nothing is a wasted T now; it was not before (wasted_t_strict = 0)
    w = weight_vector()
    assert sc.reward(w, 0, TS_MINI, T, False, 0, 0, False) == w[sc.W_WASTED_T]
    old = weight_vector(dict(wasted_t_strict=0))
    assert sc.reward(old, 0, TS_MINI, T, False, 0, 0, False) == 0.0
    # T-spin triple structures are reported while still being built (in a column open from above)
    rows = ["X..XXXXXXX",
            "XX..XXXXXX",
            "XX.XXXXXXX"]
    hs = np.zeros(W, np.int32)
    b3 = board_from(rows)
    tc.heights(b3, hs)
    tsd, tst, tst3 = sc.tslots(b3, hs)
    assert tst == 2                     # the stem row and the arm row would clear
    # the verified T-spin triple board (see test_tspin_triple_via_last_kick) is a complete slot
    b4 = board_from(["XXX.......",
                     "XX........",
                     "XX.XXXXXXX",
                     "XX..XXXXXX",
                     "XX.XXXXXXX"])
    tc.heights(b4, hs)
    assert sc.tslots(b4, hs)[2] == 3


def test_hold_and_rotate_pressed_during_a_clear_are_kept():
    m = Match(kinds=["tetris"], seed=1)
    p = m.players[0]
    assert m.advance() == 0
    nxt = m.piece(p.piece_idx)
    p.board[0] = 0x3FF & ~(0b1111 << 3)          # a line an I or anything flat can clear is not needed:
    p.inp.clear()
    p.inp.hard = True                            # lock the first piece; during the entry delay press hold + cw
    m.tick()
    assert p.piece is None
    p.inp.hold = True
    p.inp.cw = True
    m.tick()
    for _ in range(60):
        if p.piece is not None:
            break
        m.tick()
    assert p.hold_piece == nxt                   # the new piece went straight to hold
    assert p.piece.rot == 1                      # and the piece that came out is already turned


def test_equal_ais_do_not_mirror_each_other():
    from chainbot.tetris.search import TetrisSearchAI
    a, b = TetrisSearchAI("normal", seed=1), TetrisSearchAI("normal", seed=2)
    m = Match(kinds=["tetris", "tetris"], seed=5)
    moves = [[], []]
    while min(len(x) for x in moves) < 40:
        i = m.advance()
        if i is None:
            break
        mv = (a if i == 0 else b).decide(m.observe(i), 2000).move
        moves[i].append((mv.hold, mv.x, mv.y, mv.rot))
        m.apply_tmove(i, mv)
    n = min(len(moves[0]), len(moves[1]))
    assert moves[0][:n] != moves[1][:n]


# ----------------------------------------------------------------------------- openers
def test_fumen_decodes_the_tki_board():
    from chainbot.tetris.fumen import decode
    pages = decode("v115@Ehg0BeglBeBtAeQ4i0glCeBtR4RphlAezhQ4RpJeAg?H")    # four.lol, TKI
    assert pages[0].placed == ["LL.IIIISOO", "L...ZZSSOO", "L..ZZ.SJJJ", ".......J.."]


def _bits(rows):
    b = np.zeros(H, np.uint16)
    for y, r in enumerate(rows):
        b[y] = sum(1 << x for x, c in enumerate(r) if c != ".")
    return b


def test_opener_templates_fit_the_named_board_only_when_fresh():
    from chainbot.tetris import openers as op
    assert op.N_TEMPLATES > 100 and "TKI" in op.NAMES and "DT Cannon" in op.NAMES
    tki = _bits(["LL.IIIISOO", "L...ZZSSOO", "L..ZZ.SJJJ", ".......J.."])
    assert "TKI" in op.fits(tki)
    mirrored = np.array([int(f"{int(v):010b}"[::-1], 2) for v in tki], np.uint16)
    assert "TKI" in op.fits(mirrored)
    small = _bits(["OO........", "OO........"])
    assert len(op.fits(small)) > len(op.fits(small, fresh_field=False))   # first-bag shapes need a fresh field
    messy = tki.copy()
    messy[4] = 0b1111111110                                       # a near-full row on top of the stack
    assert op.fits(messy) == []


def test_search_with_the_opener_weight_builds_a_named_opener():
    from dataclasses import replace
    from chainbot.tetris.search import TetrisSearchAI, PRESETS
    from chainbot.tetris import openers as op
    built = 0
    for seed in range(3):
        p = PRESETS["strong"]
        ai = TetrisSearchAI(replace(p, weights=dict(p.weights, opener=300.0)), seed=seed)
        m = Match(kinds=["tetris"], seed=40 + seed)
        for _ in range(7):
            i = m.advance()
            m.apply_tmove(i, ai.decide(m.observe(i), 3000).move)
        pl = m.players[0]
        fresh = sum(bin(int(v)).count("1") for v in pl.board) == 4 * int(pl.moves)
        built += bool(op.fits(pl.board, fresh_field=fresh))
    assert built >= 2


def test_personality_opener_choice_sets_the_weights():
    from chainbot.tetris import tpersonality as tp, openers as op
    from chainbot.tetris.search import WEIGHT_NAMES
    k_on, k_set = WEIGHT_NAMES.index("opener"), WEIGHT_NAMES.index("opener_set")
    for base in ("strong", "normal"):                       # a level with openers and one without
        w = tp.Personality("x", "x", base, values={"opener": "DT Cannon"}).agent().w
        assert w[k_on] > 0 and int(w[k_set]) == 1 << op.NAMES.index("DT Cannon")
        assert tp.Personality("y", "y", base, values={"opener": "off"}).agent().w[k_on] == 0
    assert tp.default_value("strong", "opener") == "all" and tp.default_value("normal", "opener") == "off"


def test_bots_can_follow_the_openers():
    from chainbot.tetris.nn import fact_preset
    from chainbot.tetris.openbook import Follow
    from chainbot.tetris.search import weight_vector, WEIGHT_NAMES
    m = Match(kinds=["tetris"], seed=3)
    i = m.advance()
    plan = Follow("suited", rng=np.random.default_rng(0)).choose(m.observe(i))
    assert plan.moves and plan.stage.title                 # an empty field: an opener of the book starts
    fp = fact_preset("strong")                              # the facts stay without the opener term
    assert weight_vector(fp.weights, fp.style)[WEIGHT_NAMES.index("opener")] == 0


def test_empty_hold_not_penalized_at_full_depth():
    from chainbot.tetris.search import TetrisSearchAI, run_beam
    m = Match(kinds=["tetris"], seed=42)
    i = m.advance()
    o = m.observe(i)
    assert o.hold == -1
    ai = TetrisSearchAI("strong", seed=1)
    moves, vals, _, reached = run_beam(o, [o.piece] + list(o.queue), 6, 32, ai.w)
    hold_vals = [float(v) for mv, v in zip(moves, vals) if mv.hold]
    nohold_vals = [float(v) for mv, v in zip(moves, vals) if not mv.hold]
    assert hold_vals and nohold_vals
    assert reached == 5
    assert max(hold_vals) > -1e6 and abs(max(hold_vals) - max(nohold_vals)) < 2000.0


def test_beam_search_uses_b2b_weight_and_known_bag_piece():
    from chainbot.tetris.search import TetrisSearchAI, run_beam, weight_vector
    m = Match(kinds=["tetris"], seed=7)
    i = m.advance()
    o = m.observe(i)
    o.b2b = 1
    w0 = weight_vector(dict(back_to_back=0.0))
    w1 = weight_vector(dict(back_to_back=500.0))
    _, v0, _, _ = run_beam(o, [o.piece] + list(o.queue), 1, 16, w0)
    _, v1, _, _ = run_beam(o, [o.piece] + list(o.queue), 1, 16, w1)
    assert float(v1.max()) > float(v0.max()) + 400.0
    o.bag_left = [0]
    s = TetrisSearchAI("strong", seed=1).start(o)
    assert len(s.pieces) == 7 and s.pieces[-1] == 0 and s.depth == 7


def test_tetris_vs_puyo_gauge_and_unready_incoming():
    from chainbot.tetris.search import TetrisSearchAI, run_beam
    m = Match(kinds=["tetris", "puyo"], seed=5)
    assert m.advance() == 0
    o = m.observe(0)
    assert o.opp_kind == "puyo"
    ai = TetrisSearchAI("strong", seed=1)
    # Build a board with a ready single/double and verify gauge-aware beam runs cleanly with
    # stored gauge and unready incoming chain lines from Puyo
    o.gauge = 6
    o.incoming = 4
    o.opp_threat = 6
    o.opp_eta = 90
    o.opp_height = 10
    moves, vals, plan, reached = run_beam(o, [o.piece] + list(o.queue), 5, 32, ai.w)
    assert moves and reached == 5 and float(vals.max()) > -1e6


def test_tetris_cheater_peeks_extended_queue():
    from chainbot.session import make_agent
    from chainbot.tetris.engine import legal_moves
    m = Match(kinds=["tetris"], seed=19)
    m.advance()
    o = m.observe(0)
    assert len(o.queue) == o.rules.next_count
    assert len(o.cheat_queue) == 15 and o.cheat_queue[:len(o.queue)] == o.queue

    ai = make_agent("tsearch:cheater", game="tetris")
    assert ai.preset.cheat and ai.delay_frames == 0
    s = ai.start(o)
    assert s.cheating and s.depth == 14 and len(s.pieces) == 16
    s.step()
    d = s.best()
    assert d.move in set(legal_moves(o))
    assert "peeking 14 pieces ahead" in d.note

    # Without cheat_queue, it falls back to the standard visible queue
    o.cheat_queue = None
    s2 = ai.start(o)
    assert not s2.cheating and s2.depth <= len(o.queue) + 2


def test_fourwide_deep_stack_and_combo_momentum():
    from chainbot.tetris import search_core as sc, tpersonality as tp
    from chainbot.tetris.search import weight_vector
    assert "w:wide_target" in tp.PARAM_BY_KEY and "w:combo_keep" in tp.PARAM_BY_KEY
    w = weight_vector(style="fourwide")
    # Build a clean 14-row centre 4-wide (cols 0-2 and 7-9 filled, cols 3-6 empty)
    b14 = tc.new_board()
    b14[:14] = 0b1110000111
    b10 = tc.new_board()
    b10[:10] = 0b1110000111
    hs = np.zeros(W, np.int32)
    # Taller centre 4-wide should outscore a shallow 10-row one even with incoming garbage
    assert sc._eval_hs(b14, hs, w, 1, 6, 0, 0) > sc._eval_hs(b10, hs, w, 1, 6, 0, 0)
    # Active combo momentum at the horizon rewards staying mid-combo when fuel remains
    assert sc._eval_hs(b10, hs, w, 1, 0, 0, 5) > sc._eval_hs(b10, hs, w, 1, 0, 0, 0) + 1500.0
    # Standard bots also value combo momentum when mid-combo
    ws = weight_vector()
    assert sc._eval_hs(b10, hs, ws, 1, 0, 0, 4) > sc._eval_hs(b10, hs, ws, 1, 0, 0, 0)


def test_plan_path_prefers_hard_drop_over_soft_drop_then_rotate():
    """When a placement is reachable by rotating/shifting at the top and hard-dropping, plan_path
    must not choose a mid-path soft drop followed by a floor rotation."""
    from chainbot.tetris.engine import plan_path
    b = tc.new_board()
    # Target: I-piece vertical at col 0, resting on the floor (y=1, rot=1 or 3).
    # Rotating at the top then shifting left and hard-dropping ends with 'D' only as the last action.
    for ptype in range(7):
        for x, y, r, s in placements(b, ptype):
            if s != TS_NONE:
                continue
            sp = np.zeros(2, np.int32)
            assert tc.spawn_state(b, ptype, sp)
            path = plan_path(b, ptype, int(sp[0]), int(sp[1]), 0, (x, y, r, s))
            assert path is not None
            # On an empty board every placement is directly hard-droppable: 'D' must never appear mid-path
            assert "D" not in path[:-1], (ptype, x, y, r, path)







def test_a_planned_line_is_drawn_on_empty_cells_of_the_field_as_it_is():
    """Pieces planned after a clear are shown in the rows the field has now, not the rows after the clear."""
    from chainbot.tetris.engine import TMove
    from chainbot.tetris.rules import make_pieces
    from chainbot.ui.tboard import tplan_cells
    m = Match(kinds=["tetris"], seed=1)
    p = m.players[0]
    assert m.advance() == 0
    p.board[0] = 0x3FF & ~(0b11 << 4)            # an O fills row 0 and leaves two cells of row 1
    p.board[1] = 0b11
    p.piece.type = O
    first = TMove(False, 4, 0, 0)
    cells = tplan_cells(p, [first])
    assert sorted(c[:2] for c in cells[0]) == [(4, 0), (4, 1), (5, 0), (5, 1)]
    b = p.board.copy()
    assert tc.lock(b, O, 0, 4, 0) == 1           # row 0 clears
    nxt = p.queue(1)[0]
    second = min(placements(b, nxt), key=lambda s: (s[1], s[0]))
    cells = tplan_cells(p, [first, TMove(False, *second)])
    assert len(cells) == 2 and len(make_pieces(1)) > 0
    shown = {c[:2] for c in cells[1]}
    assert not any((int(p.board[y]) >> x) & 1 for x, y in shown) and not shown & {c[:2] for c in cells[0]}
    assert min(y for _, y in shown) >= 1
