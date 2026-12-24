"""The bitboard search kernels (ai/bits.py, tetris/bitcore.py) follow the same rules and the same evaluation as
the plain kernels (core.py, tetris/core.py, tetris/search_core.py) they replace in the searches."""
import numpy as np
import pytest

from chainbot import core
from chainbot.ai import bits
from chainbot.ai import search_core as sc
from chainbot.rules import W, H, MOVE_X, MOVE_ROT
from chainbot.tetris import bitcore as bc
from chainbot.tetris import core as tc
from chainbot.tetris import openers as topen
from chainbot.tetris import search_core as tsc
from chainbot.tetris.rules import CELLS, W as TW, H as TH, TetrisRules
from chainbot.tetris.search import STYLES, run_beam, weight_vector
from conftest import random_board


# ------------------------------------------------------------------------------------------------ Puyo
def settled(rng, scratch, **kw):
    b = random_board(rng, **kw)
    core.resolve(b, scratch["mark"], scratch["fall"], scratch["info"], 0)
    return b


def to_words(b):
    p = np.zeros(bits.NW, np.uint64)
    bits.from_board(b, p)
    return p


def to_field(p):
    b = np.zeros((W, H), np.int8)
    bits.to_board(p, b)
    return b


@core.njit
def compiled(a, m):
    return bits.pext(a, m), bits.pdep(a, m)


def test_software_bit_deposit_and_extract(rng):
    for _ in range(300):
        a, m = (int(v) for v in rng.integers(0, 1 << 63, 2, dtype=np.uint64))
        a, m = np.uint64(a), np.uint64(m)
        assert (int(bits._software_pext(a, m)), int(bits._software_pdep(a, m))) == tuple(int(v) for v in compiled(a, m))


def test_puyo_fields_survive_the_conversion_and_chains_match(rng, scratch):
    info = scratch["info"]
    longest = 0
    for i in range(3000):
        colors = 3 + i % 3
        b = random_board(rng, fill=0.3 + 0.7 * rng.random(), colors=colors, garbage=(0.0, 0.1, 0.4)[i % 3])
        p = to_words(b)
        assert (to_field(p) == b).all()
        want = core.resolve(b, scratch["mark"], scratch["fall"], info, 0)
        score, links, popped = bits.chain(p, 0)
        assert (score, links, popped) == (want, info[0], info[1])
        assert (to_field(p) == b).all()
        longest = max(longest, links)
    assert longest >= 4


def test_puyo_placements_match(rng, scratch):
    hs = np.zeros(W, np.int32)
    legal = np.zeros(22, np.int8)
    for _ in range(300):
        b = settled(rng, scratch, fill=0.8)
        core.get_heights(b, hs)
        ca, cc = (int(v) for v in rng.integers(1, 5, 2))
        core.legal_moves(hs, ca == cc, legal)
        for m in np.flatnonzero(legal):
            b2, h2, p, h3 = b.copy(), hs.copy(), to_words(b), hs.copy()
            core.place(b2, h2, int(MOVE_X[m]), int(MOVE_ROT[m]), ca, cc)
            bits.put_pair(p, h3, int(MOVE_X[m]), int(MOVE_ROT[m]), ca, cc)
            assert (to_field(p) == b2).all() and (h2 == h3).all()


def test_puyo_potential_matches_the_plain_kernel(rng, scratch):
    hs = np.zeros(W, np.int32)
    grp = np.empty(W * H, np.int16)
    wb, mark, fall = (np.zeros((W, H), np.int8) for _ in range(3))
    seen = 0
    for _ in range(300):
        b = settled(rng, scratch, fill=0.9)
        core.get_heights(b, hs)
        o1, o2 = np.zeros(8, np.int32), np.zeros(8, np.int32)
        c1, c2 = np.zeros(16, np.int32), np.zeros(16, np.int32)
        v1 = sc.potential_by_colour(b.copy(), hs, 4, 2, grp, wb, mark, fall, scratch["info"], o1, c1)
        v2, _ = sc._potential_bits(to_words(b), hs, 4, np.empty(sc.NT, np.uint64), o2, c2)
        assert v1 == pytest.approx(v2) and (o1[:3] == o2[:3]).all() and (c1 == c2).all()
        seen += v1 > 0
    assert seen > 100


@core.njit
def hashes_of_similar_fields(p, out):
    """Hashes of every field that differs from p in one or two cells of one bit plane each."""
    n = 0
    for i in range(6 * 64):
        for j in range(i + 1):
            q = p.copy()
            q[i >> 6] ^= np.uint64(1) << np.uint64(i & 63)
            if j < i:
                q[j >> 6] ^= np.uint64(1) << np.uint64(j & 63)
            out[n] = bits.field_hash(q)
            n += 1
    return n


def test_similar_fields_have_different_hashes(rng, scratch):
    # a search takes two fields with the same hash for one: it would use a wrong value or drop a good line
    out = np.empty(6 * 64 * 6 * 64, np.uint64)
    for _ in range(4):
        n = hashes_of_similar_fields(to_words(settled(rng, scratch, fill=0.7)), out)
        assert len(np.unique(out[:n])) == n > 70000


def test_the_best_candidates_come_out_in_order(rng):
    for n in (1, 5, 200, 3000):
        vals = rng.integers(0, max(2, n // 3), n).astype(float)             # with many equal values
        for k in (1, 7, n // 2 + 1, n, 2 * n):
            thr = bits.kth_largest(vals, n, k, np.empty(n))
            assert (vals >= thr).sum() >= min(n, k) and (k >= n or (vals > thr).sum() < k)
            idx = np.flatnonzero(vals >= thr)
            order = idx.copy()
            bits.sort_best_first(order, len(order), vals)
            assert (order == idx[np.argsort(-vals[idx], kind="stable")]).all()


# ------------------------------------------------------------------------------------------------ Tetris
def tetris_field(rng):
    """Greedy random stacks, sometimes on garbage; sometimes plain noise."""
    b = np.zeros(TH, np.uint16)
    if rng.random() < 0.25:
        for y in range(int(rng.integers(0, 14))):
            b[y] = int(rng.integers(0, 1023))
        return b
    mg = tc.MoveGen()
    for _ in range(int(rng.integers(0, 40))):
        p = int(rng.integers(7))
        opts = mg.run(b, p)
        if not opts:
            break
        x, y, r, _ = min(opts, key=lambda m: m[1] + rng.random() * 3)
        tc.lock(b, p, r, x, y)
    if rng.random() < 0.4:
        tc.add_garbage(b, int(rng.integers(1, 6)), int(rng.integers(TW)))
    return b


def to_cols(b):
    c = np.zeros(TW, np.uint64)
    bc.cols_from_rows(b, c)
    return c


def cells(p, x, y, r):
    return tuple(sorted((x + int(CELLS[p, r, k, 0]), y + int(CELLS[p, r, k, 1])) for k in range(4)))


def test_tetris_moves_match(rng):
    out = [np.empty(bc.MAXP, np.int64) for _ in range(5)]
    pad, words = np.empty((5, TW + 2 * bc.PAD), np.uint64), [np.empty((4, bc.NXI), np.uint64) for _ in range(6)]
    queue, inq = np.empty(4 * bc.NXI + 1, np.int64), np.zeros(4 * bc.NXI, np.int8)
    mg = tc.MoveGen()
    spins = 0
    for i in range(700):
        b, p, minis = tetris_field(rng), int(rng.integers(7)), bool(i % 2)
        n = bc.moves(to_cols(b), p, minis, *out, pad, *words, queue, inq)
        got = sorted((cells(p, int(out[0][k]), int(out[1][k]), int(out[2][k])), int(out[3][k])) for k in range(n))
        want = sorted((cells(p, x, y, r), s) for x, y, r, s in mg.run(b, p, minis))
        assert got == want
        spins += sum(s > 0 for _, s in got)
    assert spins > 20


def test_tetris_evaluation_matches(rng):
    h1, h2 = np.zeros(TW, np.int32), np.zeros(TW, np.int64)
    weights = [weight_vector(None, s) for s in STYLES]
    for i in range(1500):
        b = tetris_field(rng)
        w = weights[i % len(weights)]
        a = (i % 2, int(rng.integers(0, 8)), int(rng.choice([0, 0, 3])), int(rng.integers(-1, 6)))
        assert bc.eval_cols(to_cols(b), h2, w, *a) == pytest.approx(tsc._eval_hs(b, h1, w, *a))


class Position:
    solo, can_hold, incoming, opp_pending, opp_threat, opp_eta = False, True, 0, 0, 0, 0
    move_no, move_frames, attack_mult, bag_left = 5, 15, 1.0, None

    def __init__(self, rng, kind):
        self.board = tetris_field(rng)
        self.piece, self.hold = int(rng.integers(7)), int(rng.integers(-1, 7))
        self.queue = [int(v) for v in rng.permutation(7)[:5]]
        self.b2b, self.combo = int(rng.integers(2)), int(rng.integers(-1, 3))
        self.pending = int(rng.choice([0, 0, 2, 9]))
        self.rules, self.opp_kind = TetrisRules(), kind
        self.opp_height, self.gauge = int(rng.integers(0, 18)), int(rng.integers(0, 8))


def test_tetris_beam_finds_the_same_moves(rng):
    """Same first moves, and the same best value nearly always (equal field, different piece rotation or a tie at
    the edge of the beam may differ)."""
    par = tc.attack_params()
    same = total = 0
    for i in range(40):
        o = Position(rng, "tetris" if i % 3 else "puyo")
        w = weight_vector(dict(opener=250.0) if i % 2 else None, list(STYLES)[i % len(STYLES)])
        pieces = [o.piece] + o.queue
        moves, vals, _, _ = run_beam(o, pieces, 4, 32, w, par, True, 0.0, 0)
        s = bc.BeamSearch(o, pieces, 4, 32, w, par, openers=(topen.ALLOW, topen.REQ, topen.IDS), fresh=topen.fresh(o))
        n = s.run()
        assert n == len(moves)
        if n:
            total += 1
            same += float(s.first_val[:n].max()) == pytest.approx(max(vals))
    assert total >= 30 and same >= 0.9 * total


def test_tetris_futures_leave_the_frontier_alone_and_grade_dropped_moves(rng):
    par, w = tc.attack_params(), weight_vector()
    o = Position(rng, "tetris")
    o.board = np.zeros(TH, np.uint16)
    s = bc.BeamSearch(o, [o.piece] + o.queue, 6, 16, w, par, openers=(topen.ALLOW, topen.REQ, topen.IDS), fresh=False)
    n = s.run()
    before = (s.front.b.copy(), s.front.n, s.first_val.copy(), s.first_gap.copy())
    a, _ = s.extend([1, 2])
    b, front = s.extend([1, 2])
    assert (a == b).all() and front.d == s.front.d + 2
    assert (before[0] == s.front.b).all() and before[1] == s.front.n
    assert (before[2] == s.first_val).all() and (before[3] == s.first_gap).all()
    alive = {int(v) for v in front.i[:front.n, bc.N_FIRST]}
    assert int(np.argmax(a[:n])) in alive
    dropped = [i for i in range(n) if s.first_gap[i] >= 0]
    assert dropped and all(np.isfinite(a[i]) and a[i] > -1e6 for i in dropped)      # graded, not thrown away
