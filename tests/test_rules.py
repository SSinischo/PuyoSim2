"""Scoring, chain resolution, garbage, sequence and kernel consistency."""
import numpy as np

from chainbot import core
from chainbot.rules import W, H, Rules, make_sequence, MOVE_X, MOVE_ROT, move_index
from conftest import board_from, random_board


def resolve(b, s, start=0):
    score = core.resolve(b, s["mark"], s["fall"], s["info"], start)
    return int(score), int(s["info"][0])


def test_single_group_scores_40(scratch):
    b = board_from(["1111.."])
    assert resolve(b, scratch) == (40, 1)
    assert not b.any()
    assert scratch["info"][2] == 1          # all clear


def test_group_bonus(scratch):
    b = board_from(["11111."])
    assert resolve(b, scratch) == (10 * 5 * 2, 1)
    b = board_from(["111111", "11111."])   # 11 blobs: group bonus 10
    assert resolve(b, scratch) == (10 * 11 * 10, 1)


def test_colour_bonus_two_groups_at_once(scratch):
    b = board_from(["11..22", "11..22"])
    assert resolve(b, scratch) == (10 * 8 * 3, 1)


def test_two_chain_power(scratch):
    # popping the 1s drops the 2 onto its three partners
    b = board_from(["2...", "1...", "1...", "1...", "1222"])
    b = b.copy()
    score, chain = resolve(b, scratch)
    assert chain == 2
    assert score == 40 + 40 * 8


def test_four_chain_scores(scratch):
    # column 0 holds three of each colour, column 1 one "key" of each colour: each pop drops
    # the next key into place. 40 + 40*8 + 40*16 + 40*32
    b = core.new_board()
    for i, c in enumerate((1, 2, 3, 4)):
        b[0, 3 * i:3 * i + 3] = c
        b[1, i] = c
    score, chain = resolve(b, scratch)
    assert chain == 4
    assert score == 40 + 320 + 640 + 1280
    assert not b.any()


def test_resolve_continues_chain_numbering(scratch):
    b = board_from(["1111.."])
    score, chain = resolve(b, scratch, start=2)     # third step of a chain already running
    assert chain == 3 and score == 40 * 16


def test_hidden_row_does_not_pop(scratch):
    b = core.new_board()
    for y in range(9):
        b[0, y] = 1 + (y % 2) + (2 if y % 4 > 1 else 0)   # no groups below
    b[0, 9] = b[0, 10] = b[0, 11] = b[0, 12] = 5        # three visible + one hidden
    b[0, 8] = 4
    before = b.copy()
    assert resolve(b, scratch) == (0, 0)
    assert (b == before).all()


def test_garbage_cleared_only_when_adjacent(scratch):
    b = board_from(["G....G", "1111G."])
    score, chain = resolve(b, scratch)
    assert (score, chain) == (40, 1)
    # the garbage above column 0 and right of column 3 was adjacent; the others fall and stay
    assert int((b == 6).sum()) == 1
    assert b[5, 0] == 6


def test_gravity(scratch):
    b = core.new_board()
    b[0, 3] = 1
    b[0, 7] = 2
    mx = core.gravity(b, scratch["fall"])
    assert b[0, 0] == 1 and b[0, 1] == 2 and mx == 6
    assert scratch["fall"][0, 0] == 3 and scratch["fall"][0, 1] == 6


def test_place_all_rotations(scratch):
    hs = scratch["hs"]
    for m in range(22):
        b = core.new_board()
        core.get_heights(b, hs)
        x, rot = int(MOVE_X[m]), int(MOVE_ROT[m])
        core.place(b, hs, x, rot, 1, 2)
        assert move_index(x, rot) == m
        if rot == 0:
            assert b[x, 0] == 1 and b[x, 1] == 2
        elif rot == 2:
            assert b[x, 0] == 2 and b[x, 1] == 1
        elif rot == 1:
            assert b[x, 0] == 1 and b[x + 1, 0] == 2
        else:
            assert b[x, 0] == 1 and b[x - 1, 0] == 2


def test_blob_above_hidden_row_vanishes(scratch):
    b = core.new_board()
    hs = scratch["hs"]
    for y in range(12):
        b[0, y] = 1 + (y // 2) % 2 + 2 * (y % 2)
    core.get_heights(b, hs)
    core.place(b, hs, 0, 0, 3, 4)       # axis lands in the hidden row, partner would be row 14
    assert b[0, 12] == 3
    assert hs[0] == 13
    assert core.count_blobs(b) == 13


def test_drop_garbage_rows_and_remainder(scratch):
    b = core.new_board()
    hs = scratch["hs"]
    core.get_heights(b, hs)
    perm = np.array([3, 1, 5, 0, 2, 4], dtype=np.int8)
    core.drop_garbage(b, hs, 14, perm, scratch["fall"])
    assert int((b == 6).sum()) == 14
    assert [int(h) for h in hs] == [2, 3, 2, 3, 2, 2]


def test_legal_moves_respect_blocked_columns(scratch):
    hs = np.array([0, 12, 0, 0, 0, 0], dtype=np.int32)   # column 2 is full: column 1 unreachable
    out = np.zeros(22, dtype=np.int8)
    n = core.legal_moves(hs, False, out)
    legal = set(np.flatnonzero(out).tolist())
    for m in legal:
        x = int(MOVE_X[m])
        x2 = x + (0, 1, 0, -1)[int(MOVE_ROT[m])]
        assert x >= 2 and x2 >= 2
    assert n == len(legal) == 4 + 4 + 3 + 3
    hs[2] = 12                                            # spawn column blocked
    assert core.legal_moves(hs, False, out) == 0
    hs[:] = 0
    assert core.legal_moves(hs, True, out) == 11          # same colour: mirrored duplicates dropped
    assert core.legal_moves(hs, False, out) == 22


def test_compiled_kernel_matches_python_reference(rng, scratch):
    """The fast (numba) kernel and the plain-Python reference give identical results."""
    if not core.HAVE_NUMBA:
        return
    mark2, fall2, info2 = np.zeros((W, H), np.int8), np.zeros((W, H), np.int8), np.zeros(4, np.int32)
    hs2 = np.zeros(W, np.int32)
    for trial in range(150):
        b = random_board(rng, fill=rng.uniform(0.2, 1.0), colors=int(rng.integers(3, 6)))
        a, c = b.copy(), b.copy()
        core.gravity(a, scratch["fall"])
        core.gravity.py_func(c, fall2)
        assert (a == c).all() and (scratch["fall"] == fall2).all()
        hs = scratch["hs"]
        core.get_heights(a, hs)
        core.get_heights.py_func(c, hs2)
        assert (hs == hs2).all()
        o1, o2 = np.zeros(22, np.int8), np.zeros(22, np.int8)
        same = bool(trial % 2)
        assert core.legal_moves(hs, same, o1) == core.legal_moves.py_func(hs2, same, o2)
        assert (o1 == o2).all()
        legal = np.flatnonzero(o1)
        if len(legal):
            m = int(rng.choice(legal))
            ca, cc = int(rng.integers(1, 5)), int(rng.integers(1, 5))
            core.place(a, hs, int(MOVE_X[m]), int(MOVE_ROT[m]), ca, cc)
            core.place.py_func(c, hs2, int(MOVE_X[m]), int(MOVE_ROT[m]), ca, cc)
            assert (a == c).all()
        s1 = core.resolve(a, scratch["mark"], scratch["fall"], scratch["info"], 0)
        s2 = core.resolve.py_func(c, mark2, fall2, info2, 0)
        assert s1 == s2 and (a == c).all() and (scratch["info"] == info2).all()
        n = int(rng.integers(0, 40))
        perm = rng.permutation(W).astype(np.int8)
        core.get_heights(a, hs)
        core.get_heights(c, hs2)
        core.drop_garbage(a, hs, n, perm, scratch["fall"])
        core.drop_garbage.py_func(c, hs2, n, perm, fall2)
        assert (a == c).all()


def test_sequence_is_seeded_nearly_balanced_and_opens_with_three_colours():
    a = make_sequence(42, 4)
    b = make_sequence(42, 4)
    c = make_sequence(43, 4)
    assert (a == b).all() and not (a == c).all()
    assert a.min() >= 1 and a.max() <= 4
    assert len(set(a[:2].reshape(-1).tolist())) <= 3
    counts = np.bincount(a.reshape(-1), minlength=5)[1:]
    assert counts.max() - counts.min() <= 8       # the opening overwrites four puyos of a balanced pool
    for colors in (3, 5):
        s = make_sequence(7, colors)
        assert s.max() <= colors and len(set(s[:2].reshape(-1).tolist())) <= 3


def test_the_pairs_after_the_opening_are_not_skewed_by_it():
    # the colour left out of the opening used to be moved into the third pair (77% of its first puyo)
    seqs = np.stack([make_sequence(seed, 4)[:4] for seed in range(4000)])
    left_out = [set(range(1, 5)) - set(s[:2].reshape(-1).tolist()) for s in seqs]
    for pair in (2, 3):
        for half in (0, 1):
            share = np.bincount(seqs[:, pair, half], minlength=5)[1:] / len(seqs)
            assert np.abs(share - 0.25).max() < 0.03
            # where the opening shows all three of its colours, the fourth is no more likely than any other
            hits = [int(s[pair, half]) in out for s, out in zip(seqs, left_out) if len(out) == 1]
            assert abs(np.mean(hits) - 0.25) < 0.04


def test_margin_time_reduces_target_points():
    r = Rules()
    assert r.target_at(0) == 70
    assert r.target_at(95 * 60) == 70
    assert r.target_at(96 * 60) == 52
    assert r.target_at(3600 * 60) == 1
    # the tables of the Puyo Nexus wiki
    steps = lambda tp, n: [Rules(target_points=tp).target_at((96 + 16 * k) * 60) for k in range(n)]
    assert steps(120, 12) == [90, 60, 45, 30, 22, 15, 11, 7, 5, 3, 2, 1]
    assert steps(990, 15) == [742, 495, 371, 247, 185, 123, 92, 61, 46, 30, 23, 15, 11, 7, 7]
    assert steps(10, 5) == [7, 5, 3, 2, 1]
    assert steps(70, 11) == [52, 35, 26, 17, 13, 8, 6, 4, 3, 2, 1]
    assert Rules(margin_time=0).target_at(3600 * 60) == 70
