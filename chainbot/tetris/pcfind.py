"""Perfect clears, solved exactly. The beam of ``bitcore`` keeps the boards that look best, and the way to a
perfect clear often does not; but once a low field needs only a few more pieces, every way to fill it can be tried.

``find(o)`` looks for a line of the known pieces (current, queue and hold) that empties the field, fewest pieces
first. A branch ends when a placement leaves the rows being cleared, when the empty cells on one side of a wall no
piece can cross are not a multiple of four, or when the same field was already tried with the same pieces to come.
"""
from __future__ import annotations

import numpy as np

from ..core import njit, JIT, LEAF
from ..ai.bits import U, U0, U1, popc
from . import bitcore as bc
from .engine import TMove
from .rules import W

ROWS = 4                    # highest field it tries to clear (at most 5: _solve packs a field into 50 bits)
PIECES = 5                  # most pieces it plans
NODES = 6000                # move generations it may spend on one question (about 10 ms)
_SEEN = 1 << 14             # slots of the table of failed fields (64 - 50 bits)


@njit(**LEAF)
def _splits_ok(c, h):
    """False if a wall leaves a number of empty cells on its left that pieces of four cannot fill. A piece crosses
    from one column to the next only within a row, and clearing rows never opens a wall."""
    full = (U1 << U(h)) - U1
    left = 0
    for x in range(W - 1):
        e = ~c[x] & full
        left += popc(e)
        if e & ~c[x + 1] == U0 and left & 3:
            return False
    return True


@njit(**JIT)
def _solve(cols, pieces, n, hold0, can_hold, hold_ok, minis, h0, k0, max_nodes, path):
    """Fill the lowest h0 rows with exactly k0 pieces. path[d] = (hold, x, y, rot, spin). Returns 1 if it can be
    done, 0 if not, -1 if the nodes ran out."""
    M = 2 * bc.MAXP
    c = np.zeros((k0 + 1, W), np.uint64)
    qi = np.zeros(k0 + 1, np.int64)
    hold = np.zeros(k0 + 1, np.int64)
    h = np.zeros(k0 + 1, np.int64)
    mv = np.zeros((k0, M, 6), np.int32)              # hold, x, y, rot, spin, piece
    cnt = np.zeros(k0, np.int64)
    it = np.zeros(k0, np.int64)
    ox = np.zeros(bc.MAXP, np.int64)                 # (the types of the beam: moves is compiled only once)
    oy = np.zeros(bc.MAXP, np.int64)
    orr = np.zeros(bc.MAXP, np.int64)
    os = np.zeros(bc.MAXP, np.int64)
    od = np.zeros(bc.MAXP, np.int64)
    pad = np.zeros((5, W + 2 * bc.PAD), np.uint64)
    blk = np.zeros((4, bc.NXI), np.uint64)
    R = np.zeros((4, bc.NXI), np.uint64)
    F0 = np.zeros((4, bc.NXI), np.uint64)
    F1 = np.zeros((4, bc.NXI), np.uint64)
    F2 = np.zeros((4, bc.NXI), np.uint64)
    pend = np.zeros((4, bc.NXI), np.uint64)
    queue = np.zeros(4 * bc.NXI + 1, np.int64)
    inq = np.zeros(4 * bc.NXI, np.int8)
    seen = np.zeros(_SEEN, np.uint64)
    c[0] = cols
    hold[0] = hold0
    h[0] = h0
    d = 0
    nodes = 0
    fresh = True
    while d >= 0:
        if fresh:                                    # the placements of this level
            fresh = False
            it[d] = 0
            m = 0
            cur = pieces[qi[d]] if qi[d] < n else -1
            for swap in range(2):
                if swap == 0:
                    p = cur
                else:
                    if not hold_ok or (d == 0 and not can_hold) or cur < 0:
                        break
                    p = hold[d] if hold[d] >= 0 else (pieces[qi[d] + 1] if qi[d] + 1 < n else -1)
                    if p == cur:
                        break
                if p < 0:
                    # the queue is used up: only the held piece is left
                    if swap == 0 and hold[d] >= 0 and hold_ok and (d > 0 or can_hold):
                        p = hold[d]
                    else:
                        continue
                nodes += 1
                if nodes > max_nodes:
                    return -1
                g = bc.moves(c[d], p, minis, ox, oy, orr, os, od, pad, blk, R, F0, F1, F2, pend, queue, inq)
                for i in range(g):
                    top = 0
                    for j in range(4):
                        top = max(top, oy[i] + bc._DY[p, orr[i], j])
                    if top < h[d]:
                        mv[d, m, 0] = 1 if (swap == 1 or cur < 0) else 0
                        mv[d, m, 1] = ox[i]
                        mv[d, m, 2] = oy[i]
                        mv[d, m, 3] = orr[i]
                        mv[d, m, 4] = os[i]
                        mv[d, m, 5] = p
                        m += 1
            cnt[d] = m
        if it[d] >= cnt[d]:
            d -= 1
            continue
        i = it[d]
        it[d] += 1
        p = mv[d, i, 5]
        for x in range(W):
            c[d + 1, x] = c[d, x]
        lines = bc.lock_cols(c[d + 1], p, mv[d, i, 3], mv[d, i, 1], mv[d, i, 2])
        for j in range(5):
            path[d, j] = mv[d, i, j]
        left = h[d] - lines
        if left == 0:
            return 1
        if d + 1 >= k0 or not _splits_ok(c[d + 1], left):
            continue
        if mv[d, i, 0] == 0:
            qi[d + 1] = qi[d] + 1
            hold[d + 1] = hold[d]
        elif qi[d] >= n:                             # the held piece after the last of the queue
            qi[d + 1] = qi[d]
            hold[d + 1] = -1
        else:
            qi[d + 1] = qi[d] + (1 if hold[d] >= 0 else 2)
            hold[d + 1] = pieces[qi[d]]
        h[d + 1] = left
        key = U(qi[d + 1] * 8 + hold[d + 1] + 1)     # the whole state in one word: at most ROWS bits a column
        for x in range(W):
            key = (key << U(ROWS)) | c[d + 1, x]
        s = int((key * U(0x9E3779B97F4A7C15)) >> U(50))
        if seen[s] == key:
            continue
        seen[s] = key                                # searched right away; it only comes back here if it fails
        d += 1
        fresh = True
    return 0


def find(o, use_hold=True, rows=ROWS, max_pieces=PIECES, max_nodes=NODES) -> list:
    """[TMove] that empties the field with the known pieces, or [] if there is no way (or none in the time)."""
    b = np.ascontiguousarray(o.board, dtype=np.uint16)
    if o.piece is None or o.piece < 0 or b[rows:].any():
        return []
    filled = sum(int(r).bit_count() for r in b[:rows])
    if filled == 0:
        return []
    pieces = np.array([int(o.piece)] + [int(q) for q in o.queue], np.int64)
    hold_ok = bool(use_hold and (o.rules is None or o.rules.hold))
    known = len(pieces) + (1 if hold_ok and int(o.hold) >= 0 else 0)
    cols = np.zeros(W, np.uint64)
    bc.cols_from_rows(b, cols)
    if int(getattr(o, "pending", 0) or 0) > 0:
        max_pieces = 1                               # the garbage would land on the way
    for h in range(int(np.flatnonzero(b)[-1]) + 1, rows + 1):
        cells = 10 * h - filled
        k = cells // 4
        if cells % 4 or not 1 <= k <= min(max_pieces, known) or not _splits_ok(cols, h):
            continue
        path = np.zeros((k, 5), np.int32)
        if _solve(cols, pieces, len(pieces), int(o.hold), bool(o.can_hold), hold_ok, bool(o.rules.tspin_minis), h, k,
                  int(max_nodes), path) == 1:
            return [TMove(bool(m[0]), int(m[1]), int(m[2]), int(m[3]), int(m[4])) for m in path]
    return []
