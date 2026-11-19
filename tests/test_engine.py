"""Piece movement and rotation, the turn state machine, garbage exchange and game over."""
import numpy as np
import pytest

from chainbot import core
from chainbot.engine import (Match, Piece, try_shift, try_rotate, plan_inputs, fits, PH_FALL, PH_DEAD,
                             play_headless)
from chainbot.rules import Rules, Timing, SPAWN_X, SPAWN_Y, MOVE_X, MOVE_ROT, W, H
from chainbot.ai.controller import Steer
from chainbot.ai.base import RandomAgent
from conftest import random_board


def empty():
    return core.new_board()


# ----------------------------------------------------------------------------- movement
def test_shift_blocked_by_wall_and_blobs():
    b = empty()
    assert try_shift(b, 0, 5, 0, -1) is None
    assert try_shift(b, 5, 5, 0, 1) is None
    assert try_shift(b, 4, 5, 1, 1) is None          # partner would leave the board
    assert try_shift(b, 2, 5, 0, 1) == 3
    b[3, 6] = 1                                      # blocks the partner cell only
    assert try_shift(b, 2, 5, 0, 1) is None


def test_rotation_cycle_in_open_space():
    b = empty()
    x, y, rot, armed = 2, 5, 0, False
    for expect in (1, 2, 3, 0):
        x, y, rot, armed = try_rotate(b, x, y, rot, 1, armed)
        assert (x, y, rot) == (2, 5, expect)
    for expect in (3, 2, 1, 0):
        x, y, rot, armed = try_rotate(b, x, y, rot, -1, armed)
        assert (x, y, rot) == (2, 5, expect)


def test_wall_kick():
    b = empty()
    assert try_rotate(b, 5, 5, 0, 1, False) == (4, 5, 1, False)    # right wall pushes the axis left
    assert try_rotate(b, 0, 5, 0, -1, False) == (1, 5, 3, False)   # left wall pushes it right
    b[3, 5] = 1
    assert try_rotate(b, 2, 5, 0, 1, False) == (1, 5, 1, False)    # a blob kicks like a wall


def test_floor_kick():
    b = empty()
    assert try_rotate(b, 2, 0, 1, 1, False) == (2, 1, 2, False)    # partner swings under: axis lifts
    b[2, 0] = 1
    assert try_rotate(b, 2, 1, 3, -1, False) == (2, 2, 2, False)


def test_quick_turn_in_a_one_wide_gap():
    b = empty()
    for y in range(8):
        b[1, y] = 1 + y % 2
        b[3, y] = 3 + y % 2
    # boxed in on both sides: first press arms, second press flips the pair
    r = try_rotate(b, 2, 3, 0, 1, False)
    assert r == (2, 3, 0, True)
    r = try_rotate(b, 2, 3, 0, 1, True)
    assert r == (2, 3, 2, False)
    # at the bottom of the gap the flip needs a floor kick
    r = try_rotate(b, 2, 0, 0, 1, True)
    assert r == (2, 1, 2, False)
    # and back up again
    assert try_rotate(b, 2, 1, 2, 1, True) == (2, 1, 0, False)


def test_plan_inputs_reaches_every_legal_placement(rng):
    hs = np.zeros(W, np.int32)
    out = np.zeros(22, np.int8)
    for _ in range(60):
        b = random_board(rng, fill=rng.uniform(0.3, 0.95))
        b[SPAWN_X, SPAWN_Y] = 0
        b[SPAWN_X, SPAWN_Y + 1] = 0
        core.gravity(b, np.zeros((W, H), np.int8))
        core.get_heights(b, hs)
        core.legal_moves(hs, False, out)
        for m in np.flatnonzero(out):
            tx, trot = int(MOVE_X[m]), int(MOVE_ROT[m])
            path = plan_inputs(b, SPAWN_X, SPAWN_Y, 0, tx, trot)
            assert path is not None, f"no input path to column {tx} rot {trot}"
            x, y, rot, armed = SPAWN_X, SPAWN_Y, 0, False
            for act in path:
                if act in "LR":
                    x = try_shift(b, x, y, rot, -1 if act == "L" else 1)
                    armed = False
                else:
                    x, y, rot, armed = try_rotate(b, x, y, rot, 1 if act == "B" else -1, armed)
            assert (x, rot) == (tx, trot) and fits(b, x, y, rot)


# ----------------------------------------------------------------------------- real-time piece
def run_until(m, cond, limit=5000):
    for _ in range(limit):
        if cond():
            return True
        m.tick()
    return cond()


def test_piece_falls_locks_and_next_spawns():
    m = Match(n_players=1, seed=3)
    p = m.players[0]
    assert run_until(m, lambda: p.phase == PH_FALL)
    assert (p.piece.x, p.piece.y, p.piece.rot) == (SPAWN_X, SPAWN_Y, 0)
    a, c = m.pair(0)
    assert run_until(m, lambda: p.moves == 1)
    assert p.board[SPAWN_X, 0] == a and p.board[SPAWN_X, 1] == c
    assert run_until(m, lambda: p.phase == PH_FALL and p.pair_idx == 1)
    assert (p.piece.ca, p.piece.cc) == m.pair(1)


def test_soft_drop_scores_and_locks_immediately():
    m = Match(n_players=1, seed=3)
    p = m.players[0]
    run_until(m, lambda: p.phase == PH_FALL)
    start = m.frame
    p.inp.down = True
    assert run_until(m, lambda: p.moves == 1)
    assert p.score == SPAWN_Y                    # one point per row
    assert m.frame - start <= 2 * (SPAWN_Y + 2)


def test_hard_drop_only_when_enabled():
    for enabled in (False, True):
        m = Match(Rules(hard_drop=enabled), n_players=1, seed=3)
        p = m.players[0]
        run_until(m, lambda: p.phase == PH_FALL)
        p.inp.hard = True
        m.tick()
        assert (p.moves == 1) == enabled


def test_split_pair_falls_separately():
    m = Match(n_players=1, seed=3)
    p = m.players[0]
    p.board[3, 0] = 5
    p.board[3, 1] = 5
    run_until(m, lambda: p.phase == PH_FALL)
    p.inp.cw = True
    m.tick()
    p.inp.clear()
    p.inp.down = True
    run_until(m, lambda: p.moves == 1)
    a, c = m.pair(0)
    assert p.board[2, 0] == a and p.board[3, 2] == c


def test_engine_lock_matches_kernel_place(rng):
    """Locking a steered piece gives exactly the board core.place() predicts, for every move."""
    hs = np.zeros(W, np.int32)
    for trial in range(40):
        m = Match(n_players=1, seed=trial)
        p = m.players[0]
        b = random_board(rng, fill=0.6, garbage=0.0)
        b[SPAWN_X, SPAWN_Y] = 0
        core.gravity(b, np.zeros((W, H), np.int8))
        p.board[:] = b
        run_until(m, lambda: p.phase == PH_FALL)
        mi = int(rng.choice(np.flatnonzero(m.legal_mask(0))))
        tx, trot = int(MOVE_X[mi]), int(MOVE_ROT[mi])
        expect = b.copy()
        core.get_heights(expect, hs)
        core.place(expect, hs, tx, trot, p.piece.ca, p.piece.cc)
        steer = Steer(interval=1)
        steer.set_target(tx, trot)
        for _ in range(400):
            p.inp.clear()
            steer.update(p)
            m.tick()
            if p.moves == 1:
                break
        assert p.moves == 1 and not steer.failed
        assert (p.board == expect).all()


# ----------------------------------------------------------------------------- headless / real-time parity
def test_headless_and_realtime_agree_on_boards_and_chains():
    """The same placements give the same boards and chains in the fast simulator and the frame engine."""
    seed = 11
    agent = RandomAgent(seed=5)
    fast = Match(n_players=1, seed=seed)
    moves = []
    for _ in range(40):
        i = fast.advance()
        if i is None:
            break
        x, rot = agent.choose(fast.observe(0))
        moves.append((x, rot))
        fast.apply_move(0, x, rot)
    fast.advance()                                    # let the last placement resolve
    fp = fast.players[0]
    assert fp.moves == len(moves) >= 10
    real = Match(n_players=1, seed=seed)
    p = real.players[0]
    steer = Steer(interval=1)
    k = 0
    turn = -1
    while p.moves < len(moves) and not real.over and real.frame < 200000:
        p.inp.clear()
        if p.phase == PH_FALL:
            if p.turn_id != turn:
                turn = p.turn_id
                steer.set_target(*moves[k])
                k += 1
            steer.update(p)
        real.tick()
    run_until(real, lambda: p.phase == PH_FALL or real.over, 2000)
    assert not steer.failed
    assert p.moves == fp.moves
    assert (p.board == fp.board).all()
    assert p.chains == fp.chains


# ----------------------------------------------------------------------------- garbage
def make_versus(**kw):
    m = Match(Rules(**kw), seed=1)
    m.advance()
    return m


def test_score_converts_to_garbage_with_leftover():
    m = make_versus()
    a, b = m.players
    m.on_pop(a, 360)                # 360 / 70 = 5 rest 10
    assert b.incoming == 5 and b.pending == 0 and a.leftover == 10
    m.on_pop(a, 60)                 # 60 + 10 leftover = 1 more
    assert b.incoming == 6 and a.leftover == 0
    m.on_chain_end(a)               # only now can it fall
    assert b.pending == 6 and b.incoming == 0
    assert a.sent == 6


def test_offsetting_cancels_incoming_before_sending():
    m = make_versus()
    a, b = m.players
    a.pending = 4
    a.incoming = 3
    m.on_pop(a, 700)                # 10 garbage: 7 cancel, 3 go out
    assert a.pending == 0 and a.incoming == 0
    assert b.incoming == 3
    a.pending = 20
    m.on_pop(a, 140)                # 2 garbage: partial offset, nothing sent
    assert a.pending == 18 and b.incoming == 3


def test_all_clear_bonus_applies_to_next_chain():
    m = make_versus()
    a, b = m.players
    a.all_clear = True
    m.on_pop(a, 40)
    assert not a.all_clear
    assert b.incoming == (2100 + 40) // 70


def test_margin_time_makes_garbage_cheaper():
    m = make_versus()
    a, b = m.players
    m.frame = 97 * 60
    m.on_pop(a, 520)
    assert b.incoming == 520 // 52


def test_garbage_falls_after_a_move_without_a_chain_and_is_capped():
    m = Match(seed=2)
    assert m.advance() == 0
    a, b = m.players
    a.pending = 40
    x, rot = 0, 0
    m.apply_move(0, x, rot)
    while a.moves < 1 or a.phase != PH_FALL:
        i = m.advance()
        if i == 1:
            m.apply_move(1, 5, 0)
    assert a.received == 30 and a.pending == 10
    assert int((a.board == 6).sum()) == 30


def _pop_with_pending(rules, pending):
    m = Match(rules, seed=2)
    m.advance()
    a = m.players[0]
    ca, cc = m.pair(0)
    a.board[0, 0:3] = ca                       # the axis blob completes a group of four
    a.pending = pending
    m.apply_move(0, 0, 0)
    while a.moves < 1 or a.phase != PH_FALL:
        i = m.advance()
        if i == 1:
            m.apply_move(1, 5, 0)
    return m, a


def test_tsu_rules_drop_what_a_chain_does_not_offset():
    assert not Rules().fever_garbage            # Tsu rules are the default
    m, a = _pop_with_pending(Rules(), 12)
    sent = a.chain_sent                         # the pop's garbage offsets part of it
    assert a.chains and a.received == 12 - sent and a.pending == 0
    assert int((a.board == 6).sum()) == 12 - sent


def test_fever_rules_hold_garbage_back_while_popping():
    m, a = _pop_with_pending(Rules(fever_garbage=True), 12)
    assert a.chains and a.received == 0        # the pop offsets and nothing falls this turn
    assert a.pending == 12 - a.chain_sent
    assert int((a.board == 6).sum()) == 0
    assert m.observe(0).fever and not Match(seed=1).observe(0).fever


def test_score_battle_has_no_garbage_and_ends_on_margin():
    m = make_versus(score_battle=True, score_battle_margin=1000)
    a, b = m.players
    a.score = 500
    m.on_pop(a, 400)
    assert b.incoming == 0 and m.winner is None
    a.score = 1200
    m.on_pop(a, 400)
    assert m.winner == 0


# ----------------------------------------------------------------------------- game over
def test_blocked_spawn_cell_loses():
    m = Match(seed=4)
    a, b = m.players
    for y in range(SPAWN_Y + 1):
        a.board[SPAWN_X, y] = 1 + (y % 2) + 2 * ((y // 2) % 2)
    for _ in range(100):
        m.tick()
        if m.over:
            break
    assert m.over and m.winner == 1 and not a.alive and a.phase == PH_DEAD


def test_spawn_cell_free_keeps_playing_even_when_other_columns_are_full():
    m = Match(n_players=1, seed=4)
    p = m.players[0]
    for x in (0, 1, 3, 4, 5):
        for y in range(12):
            p.board[x, y] = 1 + ((x + y) % 2) + 2 * (((x + y) // 2) % 2)
    for _ in range(30):
        m.tick()
    assert not m.over and p.phase == PH_FALL


def test_both_players_dead_is_a_draw_and_solo_ends():
    m = Match(seed=4)
    for p in m.players:
        p.board[SPAWN_X, SPAWN_Y] = 6
    for _ in range(50):
        m.tick()
    assert m.over and m.winner == -1
    s = Match(n_players=1, seed=4)
    s.players[0].board[SPAWN_X, SPAWN_Y] = 6
    for _ in range(50):
        s.tick()
    assert s.over


def test_headless_match_finishes_with_a_winner():
    m = play_headless([RandomAgent(1), RandomAgent(2)], seed=9)
    assert m.over and m.winner in (0, 1, -1)
    with pytest.raises(ValueError):
        m2 = Match(seed=1)
        m2.advance()
        m2.players[0].board[1, :] = 1
        m2.apply_move(0, 0, 0)              # column 1 is unreachable behind a full column
