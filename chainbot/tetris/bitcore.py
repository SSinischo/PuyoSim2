"""The falling-block search on column bitboards: the rules of ``tetris.core`` and the evaluation of
``tetris.search_core``, several times faster, plus a beam that is searched once over the known pieces and
then continued into sampled futures.

A field is ten uint64 columns, row 0 in the lowest bit. Move generation handles a whole column of positions
at once: for every rotation and column a word says at which rows the piece fits, and shifts, kicks and drops
move whole words of reachable rows. Clearing lines is one extract instruction per column.

``tetris.core`` stays the reference: the tests compare every placement, board and evaluation with it.
"""
from __future__ import annotations

import numpy as np

from ..core import njit, JIT, LEAF
from ..ai.bits import U, U0, U1, popc, ctz, clz, pext, kth_largest, sort_best_first
from .rules import (W, H, VIS, T, O, I, S, Z, TS_NONE, CELLS, KICKS, SPAWN_X, SPAWN_Y, GAUGE_NUISANCE,
                    GAUGE_MAX)
from .core import attack
from .search_core import (
    W_HEIGHT, W_TOP_HALF, W_TOP_QUARTER, W_BUMP, W_BUMP_SQ, W_ROW_TRANS, W_CAVITY, W_CAVITY_SQ, W_OVERHANG,
    W_OVERHANG_SQ, W_COVERED, W_COVERED_SQ, W_WELL_DEPTH, W_MAX_WELL, W_B2B, W_TSLOT1, W_TSLOT2, W_TSLOT3,
    W_JEOPARDY, W_WIDE_WELL, W_WIDE_COL, W_WIDE_W, W_DEATH, W_GARBAGE_CANCEL, W_WELL_COL0, W_SOFTDROP,
    W_SOFTDROP_BASE, W_WIDE_INSIDE, W_TST_SHAPE, W_WIDE_TARGET, W_OPENER, W_OPENER_SET, W_COMBO_KEEP,
    W_INPUT, W_CENTRE, W_CENTRE_TOP, W_RISE, TOP_HALF, TOP_QUARTER, OP_BITS, reward, opener_mask, inputs)

_GNUIS = np.array(GAUGE_NUISANCE, dtype=np.int32)
MAXP = 192                               # placements of one piece (kept with room to spare)
PATH = 24                                # plies a path can hold
XO = 2                                   # column offset of the position words: centre x is at index x + XO
NXI = W + 4
PAD = 5                                  # wall columns on either side of the padded field
ONES = U(0xFFFFFFFFFFFFFFFF)
YMASK = U((1 << 43) - 1)                 # rows a centre can be on (as in tetris.core)
_DX = np.array([[[int(CELLS[p, r, k, 0]) for k in range(4)] for r in range(4)] for p in range(7)], dtype=np.int64)
_DY = np.array([[[int(CELLS[p, r, k, 1]) for k in range(4)] for r in range(4)] for p in range(7)], dtype=np.int64)
_KX = KICKS[..., 0].astype(np.int64)
_KY = KICKS[..., 1].astype(np.int64)


@njit(**LEAF)
def cols_from_rows(b, c):
    for x in range(W):
        v = U0
        for y in range(H):
            if (b[y] >> x) & 1:
                v |= U1 << U(y)
        c[x] = v


@njit(**LEAF)
def rows_from_cols(c, b):
    for y in range(b.shape[0]):
        r = 0
        for x in range(W):
            if (c[x] >> U(y)) & U1 != U0:
                r |= 1 << x
        b[y] = r


@njit(**LEAF)
def fit_words(c, piece, pad, blk):
    """blk[r, x + XO]: the rows at which the piece does NOT fit with its centre in column x.

    The piece's cell at (dx, dy) is blocked at centre row y if row y + dy of column x + dx is filled. Row y of
    pad[dy + 2] is row y + dy of the field (walls and floor count as filled), so all rows are tested with one OR
    per cell."""
    n = W + 2 * PAD
    for i in range(n):
        pad[2, i] = ONES
    for x in range(W):
        pad[2, x + PAD] = c[x]
    for i in range(n):
        v = pad[2, i]
        pad[0, i] = (v << U(2)) | U(3)
        pad[1, i] = (v << U1) | U1
        pad[3, i] = v >> U1
        pad[4, i] = v >> U(2)
    nr = 1 if piece == O else 4
    for r in range(nr):
        for i in range(NXI):
            blk[r, i] = U0
        for k in range(4):
            dy = _DY[piece, r, k] + 2
            off = _DX[piece, r, k] + PAD - XO
            for i in range(NXI):
                blk[r, i] |= pad[dy, i + off]


@njit(**LEAF)
def moves(c, piece, minis, ox, oy, orr, os, od, pad, blk, R, F0, F1, F2, pend, queue, inq):
    """Every placement reachable from the spawn with shifts, rotations (with kicks) and drops to the floor,
    as in core.movegen; one entry per set of cells covered and spin kind. od = 1 if turning at the spawn, a
    shift along the spawn row and a hard drop reach it. Returns the count (0 = the spawn is blocked).

    A breadth-first search over (rotation, column, row) that treats all rows of a (rotation, column) pair as one
    word: R[r, i] holds the rows reached, pend[r, i] those whose neighbours are still to be visited, and the queue
    the pairs with something pending. For a T, F0 / F1 / F2 keep how a position was entered (shift or drop /
    rotation / rotation by the last kick), which decides the kind of T-spin (docs/guide, lesson 14)."""
    fit_words(c, piece, pad, blk)
    sx = SPAWN_X
    sy = SPAWN_Y
    if (blk[0, sx + XO] >> U(sy)) & U1 != U0:
        return 0
    if (blk[0, sx + XO] >> U(sy - 1)) & U1 == U0:
        sy -= 1
    nr = 1 if piece == O else 4
    is_t = piece == T
    kind = 1 if piece == I else 0
    for r in range(nr):
        for i in range(NXI):
            R[r, i] = U0
            pend[r, i] = U0
            inq[r * NXI + i] = 0
            if is_t:
                F0[r, i] = U0
                F1[r, i] = U0
                F2[r, i] = U0
    head = 0
    tail = 0
    qn = queue.shape[0]
    b0 = U1 << U(sy)
    R[0, sx + XO] = b0
    pend[0, sx + XO] = b0
    F0[0, sx + XO] = b0
    queue[0] = sx + XO
    inq[sx + XO] = 1
    tail = 1
    while head != tail:
        s = queue[head]
        head += 1
        if head == qn:
            head = 0
        inq[s] = 0
        r = s // NXI
        xi = s - r * NXI
        N = pend[r, xi]
        pend[r, xi] = U0
        # shifts
        for d in range(-1, 2, 2):
            j = xi + d
            if j < 0 or j >= NXI:
                continue
            t = N & ~blk[r, j]
            if t == U0:
                continue
            if is_t:
                F0[r, j] |= t
            t &= ~R[r, j]
            if t != U0:
                R[r, j] |= t
                pend[r, j] |= t
                k = r * NXI + j
                if inq[k] == 0:
                    inq[k] = 1
                    queue[tail] = k
                    tail += 1
                    if tail == qn:
                        tail = 0
        # drop to the floor: a position lands on the highest blocked row below it
        m = N
        t = U0
        while m != U0:
            y = 63 - clz(m)
            below = blk[r, xi] & ((U1 << U(y)) - U1)
            land = 64 - clz(below)
            if land != y:
                t |= U1 << U(land)
            # everything between the landing row and y falls to the same place
            m &= (U1 << U(land)) - U1
            if below == U0:
                break
        if t != U0:
            if is_t:
                F0[r, xi] |= t
            t &= ~R[r, xi]
            if t != U0:
                R[r, xi] |= t
                pend[r, xi] |= t
                if inq[s] == 0:
                    inq[s] = 1
                    queue[tail] = s
                    tail += 1
                    if tail == qn:
                        tail = 0
        if piece == O:
            continue
        # rotations: the first kick test that fits is taken (rem: the rows that have not turned yet)
        for d in range(2):
            r2 = (r + 1) & 3 if d == 0 else (r + 3) & 3
            rem = N
            for kt in range(5):
                j = xi + _KX[kind, r, d, kt]
                if j < 0 or j >= NXI:
                    continue
                ky = _KY[kind, r, d, kt]
                if ky >= 0:
                    t = (rem << U(ky)) & ~blk[r2, j] & YMASK
                    rem &= ~(t >> U(ky))
                else:
                    t = (rem >> U(-ky)) & ~blk[r2, j]
                    rem &= ~(t << U(-ky))
                if t != U0:
                    if is_t:
                        if kt == 4:
                            F2[r2, j] |= t
                        else:
                            F1[r2, j] |= t
                    t &= ~R[r2, j]
                    if t != U0:
                        R[r2, j] |= t
                        pend[r2, j] |= t
                        k = r2 * NXI + j
                        if inq[k] == 0:
                            inq[k] = 1
                            queue[tail] = k
                            tail += 1
                            if tail == qn:
                                tail = 0
                if rem == U0:
                    break
    # placements reached by turning, shifting along the spawn row and one drop
    bs = U1 << U(sy)
    low = bs - U1
    n = 0
    for r in range(nr):
        for i in range(NXI):
            pend[r, i] = U0
        if blk[r, sx + XO] & bs == U0:
            for d in range(-1, 2, 2):
                i = sx + XO if d < 0 else sx + XO + 1
                while 0 <= i < NXI and blk[r, i] & bs == U0:
                    pend[r, i] = U1 << U(64 - clz(blk[r, i] & low))
                    i += d
    # a piece rests where it does not fit one row lower
    if is_t:
        for r in range(4):
            for i in range(1, NXI - 1):
                rest = R[r, i] & ((blk[r, i] << U1) | U1)
                if rest == U0:
                    continue
                x = i - XO
                a = F0[r, i] & rest
                p1 = F1[r, i] & rest
                p2 = F2[r, i] & rest
                # the 3-corner rule for all rows at once: which corners of the T's box are filled (top / bottom,
                # left / right); front = both corners on the side it points to
                cl = pad[2, x - 1 + PAD]
                cr = pad[2, x + 1 + PAD]
                tl = cl >> U1
                tr = cr >> U1
                bl = (cl << U1) | U1
                br = (cr << U1) | U1
                c3 = (tl & tr & (bl | br)) | (bl & br & (tl | tr))
                if r == 0:
                    front = tl & tr
                elif r == 1:
                    front = tr & br
                elif r == 2:
                    front = br & bl
                else:
                    front = bl & tl
                full = c3 & ((p1 & front) | p2)
                mini = c3 & p1 & ~front
                none = a | ((p1 | p2) & ~c3)
                if not minis:
                    none |= mini
                    mini = U0
                for kd in range(3):
                    m = none if kd == 0 else (mini if kd == 1 else full)
                    while m != U0 and n < MAXP:
                        y = ctz(m)
                        ox[n] = x
                        oy[n] = y
                        orr[n] = r
                        os[n] = kd
                        od[n] = 1 if (kd == 0 and (pend[r, i] >> U(y)) & U1 != U0) else 0
                        n += 1
                        m &= m - U1
        return n
    two = piece == I or piece == S or piece == Z
    for r in range(2 if two else nr):
        for i in range(NXI):
            m = R[r, i] & ((blk[r, i] << U1) | U1)
            dd = pend[r, i]
            if two:
                # the other two states cover the same cells one row lower / one column to the left
                if r == 0:
                    m |= (R[2, i] & ((blk[2, i] << U1) | U1)) >> U1
                    dd |= pend[2, i] >> U1
                elif i + 1 < NXI:
                    m |= R[3, i + 1] & ((blk[3, i + 1] << U1) | U1)
                    dd |= pend[3, i + 1]
            while m != U0 and n < MAXP:
                y = ctz(m)
                ox[n] = i - XO
                oy[n] = y
                orr[n] = r
                os[n] = TS_NONE
                od[n] = 1 if (dd >> U(y)) & U1 != U0 else 0
                n += 1
                m &= m - U1
    return n


@njit(**LEAF)
def fits_cols(c, piece, rot, x, y):
    for k in range(4):
        cx = x + _DX[piece, rot, k]
        cy = y + _DY[piece, rot, k]
        if cx < 0 or cx >= W or cy < 0:
            return False
        if (c[cx] >> U(cy)) & U1 != U0:
            return False
    return True


@njit(**LEAF)
def lock_cols(c, piece, rot, x, y):
    """Place a piece and clear full rows (set in all ten columns; pext closes the gaps they leave). Returns the
    lines cleared."""
    for k in range(4):
        c[x + _DX[piece, rot, k]] |= U1 << U(y + _DY[piece, rot, k])
    full = c[0] & c[1] & c[2] & c[3] & c[4] & c[5] & c[6] & c[7] & c[8] & c[9]
    if full == U0:
        return 0
    keep = ~full
    for i in range(W):
        c[i] = pext(c[i], keep)
    return popc(full)


# ----------------------------------------------------------------------------- evaluation
@njit(**LEAF)
def _tslots_cols(c, hs):
    """search_core.tslots on columns: (best T-spin double / single slot, triple being built, complete triple)."""
    best = 0
    tst = 0
    tst3 = 0
    # rows full but for one column: products of the columns left and right of it
    for x in range(1, W - 1):
        y = hs[x] + 1
        if y >= H - 2:
            continue
        l = c[x - 1] >> U(y - 1)             # bit 0 = row y-1, 1 = y, 2 = y+1
        r = c[x + 1] >> U(y - 1)
        if (l & U(3)) != U1 or (r & U(3)) != U1:
            continue
        tl = (l >> U(2)) & U1
        tr = (r >> U(2)) & U1
        if tl == tr:
            continue
        o = x + 1 if tl != U0 else x - 1
        if hs[o] > y:
            continue
        a = ONES
        b = ONES
        for i in range(W):
            if i != x:
                a &= c[i]
                if i != x - 1 and i != x + 1:
                    b &= c[i]
        lines = 0
        if (a >> U(y - 1)) & U1 != U0:
            lines += 1
        if (b >> U(y)) & U1 != U0:
            lines += 1
        if lines > best:
            best = lines
    for x in range(W):
        y = hs[x] + 1
        if y >= H - 3:
            continue
        for s in range(-1, 2, 2):
            nx = x + s
            if nx < 0 or nx >= W:
                continue
            if ((c[nx] >> U(y - 1)) & U(7)) != U(5):     # notch at y between filled cells at y-1 and y+1
                continue
            fx = x - s
            if fx < 0 or fx >= W or (c[fx] >> U(y + 1)) & U1 != U0:
                continue
            a = ONES
            b = ONES
            for i in range(W):
                if i != x:
                    a &= c[i]
                    if i != nx:
                        b &= c[i]
            lines = 0
            if (a >> U(y - 1)) & U1 != U0:
                lines += 1
            if (b >> U(y)) & U1 != U0:
                lines += 1
            if (a >> U(y + 1)) & U1 != U0:
                lines += 1
            if lines > tst:
                tst = lines
            if lines == 3:
                tst3 = 3
    for x in range(W):
        e = ~c[x]
        # three empty cells in the column (rows y-1..y+1) on a filled one, open above, a roof at y+3
        base = (e << U1) & e & (e >> U1) & (e >> U(2)) & (c[x] >> U(3)) & ((c[x] << U(2)) | U(2))
        base &= ~U1
        if base == U0:
            continue
        for s in range(-1, 2, 2):
            n1 = x + s
            n2 = x + 2 * s
            if n1 < 0 or n1 >= W or n2 < 0 or n2 >= W:
                continue
            f = ~c[n1]
            m = base & f & (c[n1] >> U1) & (c[n1] << U1) & (f >> U(2)) & (f >> U(3)) & (~c[n2] >> U(2))
            while m != U0:
                y = ctz(m)
                m &= m - U1
                if y >= H - 4 or y >= hs[x] + 4 or hs[n1] > y + 2 or hs[n2] > y + 2:
                    continue
                a = ONES
                b = ONES
                for i in range(W):
                    if i != x:
                        a &= c[i]
                        if i != n1:
                            b &= c[i]
                if (a >> U(y - 1)) & (b >> U(y)) & (a >> U(y + 1)) & U1 != U0:
                    tst3 = 3
    return best, tst, tst3


@njit(**LEAF)
def eval_cols(c, hs, w, t_avail, incoming, grise, combo):
    """search_core._eval_hs on columns: the transient value of a position (docs/guide, lesson 15)."""
    # heights: the whole field, the spawn columns (ch), and danger with the garbage still to come (eff)
    maxh = 0
    for x in range(W):
        h = 64 - clz(c[x])
        hs[x] = h
        if h > maxh:
            maxh = h
    eff_maxh = maxh + grise
    ch = max(hs[3], hs[4], hs[5], hs[6]) + grise
    ww = int(w[W_WIDE_W])
    c0 = int(w[W_WIDE_COL])
    centre_wide = ww > 0 and w[W_WIDE_WELL] != 0.0 and c0 <= 3 and c0 + ww >= 7
    v = w[W_HEIGHT] * eff_maxh
    if centre_wide:
        if ch > TOP_HALF:
            v += w[W_TOP_HALF] * (ch - TOP_HALF)
        if ch > TOP_QUARTER:
            v += w[W_TOP_QUARTER] * (ch - TOP_QUARTER)
        if eff_maxh > 20:
            v += w[W_TOP_QUARTER] * (eff_maxh - 20)
        eff = ch + incoming
    else:
        if eff_maxh > TOP_HALF:
            v += w[W_TOP_HALF] * (eff_maxh - TOP_HALF)
        if eff_maxh > TOP_QUARTER:
            v += w[W_TOP_QUARTER] * (eff_maxh - TOP_QUARTER)
        eff = eff_maxh + incoming
    if ch > 11:
        v += w[W_CENTRE] * (ch - 11)
    if ch > 15:
        v += w[W_CENTRE_TOP] * (ch - 15)
    if eff > TOP_HALF:
        v += w[W_JEOPARDY] * (eff - TOP_HALF) * (eff - TOP_HALF)
    if grise > 0:
        v += w[W_RISE] * grise
    # well: the lowest column; its depth = the run of rows above it that are full everywhere else
    well = 0
    for x in range(1, W):
        if hs[x] < hs[well]:
            well = x
    oth = ONES
    for x in range(W):
        if x != well:
            oth &= c[x]
    depth = ctz(~(oth >> U(hs[well])))
    if depth > 20:
        depth = 20
    md = int(w[W_MAX_WELL])
    if depth > md:
        depth = md
    v += w[W_WELL_DEPTH] * depth
    if depth > 0:
        v += w[W_WELL_COL0 + well]
    # bumpiness, skipping the well
    bump = 0
    bsq = 0
    prev = -1
    for x in range(W):
        if x == well:
            continue
        if prev >= 0:
            d = abs(hs[x] - prev)
            bump += d
            bsq += d * d
        prev = hs[x]
    v += w[W_BUMP] * bump + w[W_BUMP_SQ] * bsq
    # row transitions: changes between filled and empty along the rows; the walls count as filled
    M = (U1 << U(maxh)) - U1
    rt = popc(~c[0] & M) + popc(~c[W - 1] & M)
    for x in range(W - 1):
        rt += popc(c[x] ^ c[x + 1])
    v += w[W_ROW_TRANS] * rt
    # holes: overhangs (a neighbour column is low enough to slide in from) and cavities (closed), and the filled
    # cells in the six rows above each hole
    cav = 0
    ovh = 0
    cov = 0
    covsq = 0
    for x in range(W):
        hol = ~c[x] & ((U1 << U(hs[x])) - U1)
        if hol == U0:
            continue
        opn = U0
        if x > 0:
            opn |= ~((U1 << U(hs[x - 1])) - U1)
        if x < W - 1:
            opn |= ~((U1 << U(hs[x + 1])) - U1)
        k = popc(hol & opn)
        ovh += k
        cav += popc(hol) - k
        while hol != U0:
            y = ctz(hol)
            hol &= hol - U1
            k = popc((c[x] >> U(y + 1)) & U(63))
            cov += k
            covsq += k * k
    v += w[W_CAVITY] * cav + w[W_CAVITY_SQ] * cav * cav
    v += w[W_OVERHANG] * ovh + w[W_OVERHANG_SQ] * ovh * ovh
    v += w[W_COVERED] * cov + w[W_COVERED_SQ] * covsq
    # T-slots, worth something only when a T is coming
    if t_avail > 0:
        tsd, tst, tst3 = _tslots_cols(c, hs)
        ts = 3 if (tst3 == 3 or tst == 3) else tsd
        if tst > 0:
            v += w[W_TST_SHAPE] * tst
        if ts == 1:
            v += w[W_TSLOT1]
        elif ts == 2:
            v += w[W_TSLOT2]
        elif ts == 3:
            v += w[W_TSLOT3]
    # a wide well (combo style): rows filled everywhere outside it, above any garbage at its floor
    wide_rows = 0
    if ww > 0 and w[W_WIDE_WELL] != 0.0:
        out = ONES
        for x in range(W):
            if x < c0 or x >= c0 + ww:
                out &= c[x]
        floor = 0
        while floor < H and (out >> U(floor)) & U1 != U0:
            k = 0
            for x in range(c0, c0 + ww):
                if (c[x] >> U(floor)) & U1 != U0:
                    k += 1
            if k < ww - 1:
                break
            floor += 1
        wide_rows = ctz(~(out >> U(floor)))
        if wide_rows > H - floor:
            wide_rows = H - floor
        target = int(w[W_WIDE_TARGET]) if w[W_WIDE_TARGET] > 0 else 16
        v += w[W_WIDE_WELL] * min(wide_rows, target)
        if w[W_WIDE_INSIDE] != 0.0:
            k = 0
            for x in range(c0, c0 + ww):
                k += popc(c[x] >> U(floor))
            if k > 3:
                v += w[W_WIDE_INSIDE] * (k - 3)
    # a running combo is worth more the more rows are left to feed it
    if combo > 0 and w[W_COMBO_KEEP] > 0.0:
        if ww > 0 and w[W_WIDE_WELL] != 0.0:
            fuel = wide_rows if wide_rows < 10 else 10
            c_eff = combo if combo < 10 else 10
            v += w[W_COMBO_KEEP] * c_eff * fuel * 0.25
        else:
            fuel = maxh if maxh < 6 else 6
            c_eff = combo if combo < 6 else 6
            v += w[W_COMBO_KEEP] * c_eff * fuel / 6.0
    return v


# ----------------------------------------------------------------------------- beam
# integer state of a node: held piece, back-to-back, combo, next piece; garbage due and rows already risen; lines
# sent; against a Puyo player the gauge and the garbage still on its way; and the first move its line starts with
N_HOLD, N_B2B, N_COMBO, N_Q, N_REM, N_GRISE, N_SENT, N_GAUGE, N_UNREADY, N_FIRST = range(10)
N_INT = 10


@njit(**JIT)
def beam(nb, ni, nacc, nmask, npath, n_cur, d0, d1, pieces, npieces, can_hold, params, w, width, use_hold, minis,
         noise, first_mv, first_val, first_gap, nfirst, op_allow, op_req, op_id, fresh0, op_on, opp_eff, pvt_on,
         eta_plies, opp_puyo_h, opp_puyo_pend, att_mult):
    """Run the beam from ply d0 to d1 (exclusive) on a frontier held in nb (columns), ni (integer state), nacc
    (rewards so far), nmask (opener templates still fitting) and npath (moves), which it replaces by the new one.
    first_mv / first_val: the first moves (hold, x, y, rot, spin) and the best value found under each. A first
    move whose lines all fell out of the beam is worth first_gap (how far it was behind when that happened) less
    than the worst line still in it, so that averages over sampled futures stay meaningful.
    Returns (nodes in the frontier, first moves, plies reached)."""
    maxc = width * 2 * 96
    nwd = nmask.shape[1]
    kids = (np.empty(maxc), np.empty(maxc), np.empty((maxc, N_INT), np.int32), np.empty(maxc, np.int32),
            np.empty((maxc, 6), np.int16), np.empty((maxc if op_on else 1, nwd), np.int64))
    new = (np.empty((width, W), np.uint64), np.empty((width, N_INT), np.int32), np.empty(width), np.empty(width),
           np.empty((width if op_on else 1, nwd), np.int64), np.empty((width, PATH, 5), np.int16))
    hsize = 64
    while hsize < width * 4:
        hsize *= 2
    best = (np.empty(hsize, np.uint64), np.empty(maxc, np.int64), np.empty(maxc), np.empty(first_val.shape[0]),
            np.empty(first_val.shape[0], np.bool_))
    found = (np.empty(MAXP, np.int64), np.empty(MAXP, np.int64), np.empty(MAXP, np.int64), np.empty(MAXP, np.int64),
             np.empty(MAXP, np.int64))
    gen = (np.empty((5, W + 2 * PAD), np.uint64), np.empty((4, NXI), np.uint64), np.empty((4, NXI), np.uint64),
           np.empty((4, NXI), np.uint64), np.empty((4, NXI), np.uint64), np.empty((4, NXI), np.uint64),
           np.empty((4, NXI), np.uint64), np.empty(4 * NXI + 1, np.int64), np.zeros(4 * NXI, np.int8))
    scratch = (np.empty(W, np.uint64), np.zeros(W, np.int64), np.zeros(6, np.int64),
               np.zeros(max(H, op_allow.shape[1]), np.uint16), np.zeros(H, np.uint16), np.zeros(4, np.int64),
               np.zeros(4, np.int64))
    return _beam_loop(nb, ni, nacc, nmask, npath, n_cur, d0, d1, pieces, npieces, can_hold, params, w, width, use_hold,
                      minis, noise, first_mv, first_val, first_gap, nfirst, op_allow, op_req, op_id, fresh0, op_on,
                      opp_eff, pvt_on, eta_plies, opp_puyo_h, opp_puyo_pend, att_mult, kids, new, best, found, gen,
                      scratch)


@njit(**LEAF)
def _beam_loop(nb, ni, nacc, nmask, npath, n_cur, d0, d1, pieces, npieces, can_hold, params, w, width, use_hold, minis,
               noise, first_mv, first_val, first_gap, nfirst, op_allow, op_req, op_id, fresh0, op_on, opp_eff, pvt_on,
               eta_plies, opp_puyo_h, opp_puyo_pend, att_mult, kids, new, best, found, gen, scratch):
    """beam on working memory it is given: the children of a ply (kids), the frontier they make (new), selection
    (best), the placements of a piece (found) and move generation (gen).

    One ply, for every node of the frontier:
    1. place the current piece in every reachable way, then the held one (or the next, if nothing is held);
    2. rw = what the placement earns at once: lines, spins, combo, back-to-back, attack, openers, time;
    3. garbage: the attack cancels what is due (N_REM), then what is still on its way (N_UNREADY); the rest is sent,
       or charges the gauge against a Puyo player. Garbage left over rises, at most 7 rows a piece. Nobody knows
       its hole yet, so the field stays as it is and N_GRISE counts how much higher everything stands;
    4. value = rewards along the line + eval_cols of the field after it + back-to-back;
    5. the best `width` different children of all nodes are the next frontier.
    (docs/guide, lesson 16)"""
    k_val, k_acc, k_int, k_par, k_mv, k_mask = kids    # k_mv: hold, x, y, rot, spin, piece
    nb2, ni2, na2, na2_val, nm2, np2 = new
    table, order, tmpv, dval, kept = best
    ox, oy, orr, os, od = found
    pad, blk, R, F0, F1, F2, pend, queue, inq = gen
    c, hs, aout, rows, prow, pcx, pcy = scratch
    maxc = k_val.shape[0]
    hsize = table.shape[0]
    nwd = nmask.shape[1]
    oph = op_allow.shape[1]
    opset = np.int64(w[W_OPENER_SET]) if op_on else np.int64(0)
    timed = w[W_SOFTDROP] != 0.0 or w[W_SOFTDROP_BASE] != 0.0
    reached = d0
    for d in range(d0, d1):
        nk = 0
        for i in range(dval.shape[0]):
            dval[i] = -1e18
        for p in range(n_cur):
            q = ni[p, N_Q]
            if q >= npieces:
                continue
            cur = pieces[q]
            hold = ni[p, N_HOLD]
            if op_on:
                rows_from_cols(nb[p], prow)
            for opt in range(2):
                if opt == 0:
                    pp = cur
                    nh = hold
                    nq = q + 1
                else:
                    if not use_hold or (d == 0 and not can_hold):
                        continue
                    if hold < 0:
                        if q + 1 >= npieces:
                            continue
                        pp = pieces[q + 1]
                        nq = q + 2
                    else:
                        pp = hold
                        nq = q + 1
                    nh = cur
                    if pp == cur:
                        continue
                n = moves(nb[p], pp, minis, ox, oy, orr, os, od, pad, blk, R, F0, F1, F2, pend, queue, inq)
                if n == 0:
                    continue
                sy0 = SPAWN_Y
                if fits_cols(nb[p], pp, 0, SPAWN_X, SPAWN_Y - 1):
                    sy0 -= 1
                tav = 1 if nh == T else 0
                for k in range(nq, min(npieces, nq + 4)):
                    if pieces[k] == T:
                        tav = 1
                for j in range(n):
                    if nk >= maxc:
                        break
                    for x in range(W):
                        c[x] = nb[p, x]
                    lines = lock_cols(c, pp, orr[j], ox[j], oy[j])
                    spin = os[j]
                    pc = False
                    if lines > 0:
                        pc = True
                        for x in range(W):
                            if c[x] != U0:
                                pc = False
                                break
                    b2b = ni[p, N_B2B]
                    attack(lines, spin, b2b, ni[p, N_COMBO], pc, params, aout)
                    att = int(aout[0])
                    nb2b = int(aout[2]) if lines > 0 else b2b
                    ncombo = int(aout[3])
                    cg = params[4 + min(ncombo, 31)] if (lines > 0 and ncombo > 0) else 0
                    rw = reward(w, lines, spin, pp, pc, cg, att, aout[5] == 1 and b2b == 1)
                    if op_on:
                        for wd in range(nwd):
                            k_mask[nk, wd] = 0
                        live = False
                        for wd in range(nwd):
                            if nmask[p, wd] != 0:
                                live = True
                        if live:
                            for k in range(4):
                                pcx[k] = ox[j] + _DX[pp, orr[j], k]
                                pcy[k] = oy[j] + _DY[pp, orr[j], k]
                            credit = False
                            for wd in range(nwd):
                                m = nmask[p, wd]
                                if m == 0:
                                    continue
                                for bt in range(OP_BITS):
                                    if ((m >> np.int64(bt)) & 1) == 0:
                                        continue
                                    t = wd * OP_BITS + bt
                                    inside = True
                                    for k in range(4):
                                        if pcy[k] >= oph or ((op_allow[t, pcy[k]] >> pcx[k]) & 1) == 0:
                                            inside = False
                                            break
                                    if not inside:
                                        continue
                                    if lines == 0:
                                        k_mask[nk, wd] |= np.int64(1) << np.int64(bt)
                                    if not credit:
                                        okr = True
                                        for y in range(oph):
                                            rq = op_req[t, y]
                                            if rq == 0:
                                                continue
                                            row = np.int64(prow[y])
                                            for k in range(4):
                                                if pcy[k] == y:
                                                    row |= np.int64(1) << np.int64(pcx[k])
                                            if (row & rq) != rq:
                                                okr = False
                                                break
                                        if okr:
                                            credit = True
                            if credit:
                                rw += w[W_OPENER]
                            if lines > 0:
                                rows_from_cols(c, rows)
                                opener_mask(rows, op_allow, op_req, op_id, opset, False, k_mask[nk])
                    # placements a hard drop cannot reach cost time (soft drop, tucks, spins)
                    if timed and od[j] == 0:
                        rw += w[W_SOFTDROP_BASE] + w[W_SOFTDROP] * max(0, sy0 - oy[j])
                    if w[W_INPUT] != 0.0:
                        rw += w[W_INPUT] * inputs(pp, ox[j], orr[j], opt)
                    dead = False
                    nrem = ni[p, N_REM]
                    nunready = ni[p, N_UNREADY]
                    ngrise = ni[p, N_GRISE]
                    ngauge = ni[p, N_GAUGE]
                    if pvt_on and nunready > 0 and d >= eta_plies:
                        nrem += nunready
                        nunready = 0
                    net_att = att if lines > 0 else 0
                    used_cancel = 0
                    if nrem > 0:
                        cancel = nrem if net_att >= nrem else net_att
                        if cancel > 0:
                            rw += w[W_GARBAGE_CANCEL] * cancel
                            used_cancel += cancel
                        net_att -= cancel
                        g = nrem - cancel
                        if g > 0:
                            if op_on:
                                for wd in range(nwd):
                                    k_mask[nk, wd] = 0          # garbage under the field: no opener fits
                            rise = g if g < 7 else 7
                            ngrise += rise
                            nrem = g - rise
                        else:
                            nrem = 0
                    if pvt_on and nunready > 0 and net_att > 0:
                        cu = nunready if net_att >= nunready else net_att
                        rw += w[W_GARBAGE_CANCEL] * cu
                        used_cancel += cu
                        nunready -= cu
                        net_att -= cu
                    if pvt_on:
                        if lines > 0:
                            g_add = int(aout[1]) - used_cancel
                            if g_add > 0:
                                ng2 = ngauge + g_add
                                if ng2 > GAUGE_MAX:
                                    ng2 = GAUGE_MAX
                                rw += 26.0 * (_GNUIS[ng2] - _GNUIS[ngauge]) * att_mult
                                ngauge = ng2
                        else:
                            if ngauge > 0:
                                nuis = _GNUIS[ngauge] * att_mult
                                if opp_puyo_h >= 8 and opp_puyo_pend + nuis >= 6 * max(1, 12 - opp_puyo_h):
                                    if d == 0:
                                        rw += 450.0
                                    elif d == 1:
                                        rw += 200.0
                            ngauge = 0
                    psent = ni[p, N_SENT]
                    nsent = psent + net_att
                    if opp_eff >= 15 and net_att > 0:
                        press = (opp_eff - 14) * 20.0
                        if press > 100.0:
                            press = 100.0
                        if d == 0:
                            rw += press * net_att
                            if opp_eff + nsent >= 20 and opp_eff + psent < 20:
                                rw += 2000.0
                        elif d == 1:
                            rw += 0.6 * press * net_att
                            if opp_eff + nsent >= 20 and opp_eff + psent < 20:
                                rw += 900.0
                    if lines == 0:
                        low = H
                        for k in range(4):
                            cy = oy[j] + _DY[pp, orr[j], k]
                            if cy < low:
                                low = cy
                        if low + ni[p, N_GRISE] >= VIS:
                            dead = True
                    if not dead and nq < npieces:
                        sy = SPAWN_Y - ngrise
                        if sy < 0 or not fits_cols(c, pieces[nq], 0, SPAWN_X, sy):
                            dead = True
                    acc = nacc[p] + rw
                    val = acc + eval_cols(c, hs, w, tav, nrem + nunready, ngrise, ncombo) + w[W_B2B] * nb2b
                    if noise > 0:
                        val += np.random.normal() * noise
                    if dead:
                        val += w[W_DEATH]
                        acc += w[W_DEATH]
                    if d == 0:
                        fi = nfirst
                        if nfirst < first_mv.shape[0]:
                            first_mv[nfirst, 0] = opt
                            first_mv[nfirst, 1] = ox[j]
                            first_mv[nfirst, 2] = oy[j]
                            first_mv[nfirst, 3] = orr[j]
                            first_mv[nfirst, 4] = spin
                            nfirst += 1
                        else:
                            fi = nfirst - 1
                    else:
                        fi = ni[p, N_FIRST]
                    if val > dval[fi]:
                        dval[fi] = val
                    k_val[nk] = val
                    k_acc[nk] = acc
                    k_par[nk] = p
                    k_int[nk, N_HOLD] = nh
                    k_int[nk, N_B2B] = nb2b
                    k_int[nk, N_COMBO] = ncombo
                    k_int[nk, N_Q] = nq
                    k_int[nk, N_REM] = nrem
                    k_int[nk, N_GRISE] = ngrise
                    k_int[nk, N_SENT] = nsent
                    k_int[nk, N_GAUGE] = ngauge
                    k_int[nk, N_UNREADY] = nunready
                    k_int[nk, N_FIRST] = fi
                    k_mv[nk, 0] = opt
                    k_mv[nk, 1] = ox[j]
                    k_mv[nk, 2] = oy[j]
                    k_mv[nk, 3] = orr[j]
                    k_mv[nk, 4] = spin
                    k_mv[nk, 5] = pp
                    nk += 1
        if nk == 0:
            break
        reached = d + 1
        # keep the best `width` unique children (by field, hold, back-to-back, combo, queue position, garbage)
        n_new = 0
        want = 3 * width                             # spare ones for the duplicates; if that is not enough, more
        while True:
            thr = kth_largest(k_val, nk, want, tmpv)
            m = 0
            for i in range(nk):
                if k_val[i] >= thr:
                    order[m] = i
                    m += 1
            sort_best_first(order, m, k_val)
            for k in range(hsize):
                table[k] = U0
            n_new = 0
            for oi in range(m):
                if n_new >= width:
                    break
                i = order[oi]
                p = k_par[i]
                for x in range(W):
                    nb2[n_new, x] = nb[p, x]
                lock_cols(nb2[n_new], k_mv[i, 5], k_mv[i, 3], k_mv[i, 1], k_mv[i, 2])
                h = U(0x9E3779B97F4A7C15)
                for x in range(W):
                    h = (h ^ nb2[n_new, x]) * U(0xFF51AFD7ED558CCD)
                    h ^= h >> U(32)
                for k in range(N_FIRST):
                    if k == N_SENT:
                        continue
                    h = (h ^ U(np.int64(k_int[i, k]) + 3)) * U(0xC4CEB9FE1A85EC53)
                    h ^= h >> U(29)
                if h == U0:
                    h = U1
                slot = np.int64(h & U(hsize - 1))
                dup = False
                while table[slot] != U0:
                    if table[slot] == h:
                        dup = True
                        break
                    slot = (slot + 1) & (hsize - 1)
                if dup:
                    continue
                table[slot] = h
                for k in range(N_INT):
                    ni2[n_new, k] = k_int[i, k]
                na2[n_new] = k_acc[i]
                na2_val[n_new] = k_val[i]
                for dd in range(min(d, PATH)):
                    for e in range(5):
                        np2[n_new, dd, e] = npath[p, dd, e]
                if d < PATH:
                    for e in range(5):
                        np2[n_new, d, e] = k_mv[i, e]
                if op_on:
                    for wd in range(nwd):
                        nm2[n_new, wd] = k_mask[i, wd]
                n_new += 1
            if n_new >= width or m >= nk:
                break
            want *= 4
        # each first move's value after this ply (thr: the worst line still in the beam)
        thr = 1e18
        for k in range(n_new):
            if na2_val[k] < thr:
                thr = na2_val[k]
        for i in range(nfirst):
            kept[i] = False
        for k in range(n_new):
            kept[ni2[k, N_FIRST]] = True
        for i in range(nfirst):
            if dval[i] > -1e17:
                first_val[i] = dval[i]
                if not kept[i]:
                    first_gap[i] = max(1e-3, thr - dval[i])
            else:
                if first_gap[i] < 0.0:
                    first_gap[i] = 1e7                 # no placement left at all
                first_val[i] = thr - first_gap[i]
        n_cur = n_new
        for i in range(n_cur):
            for x in range(W):
                nb[i, x] = nb2[i, x]
            for k in range(N_INT):
                ni[i, k] = ni2[i, k]
            nacc[i] = na2[i]
            for dd in range(min(d + 1, PATH)):
                for e in range(5):
                    npath[i, dd, e] = np2[i, dd, e]
            if op_on:
                for wd in range(nwd):
                    nmask[i, wd] = nm2[i, wd]
    return n_cur, nfirst, reached


@njit(**JIT)
def seed_rng(seed):
    np.random.seed(seed)


class Front:
    """A beam frontier: fields, state, rewards, opener masks and paths of its nodes."""

    def __init__(self, width, nwd, op_on):
        self.b = np.zeros((width, W), np.uint64)
        self.i = np.zeros((width, N_INT), np.int32)
        self.acc = np.zeros(width)
        self.mask = np.zeros((width if op_on else 1, nwd), np.int64)
        self.path = np.full((width, PATH, 5), -1, np.int16)
        self.n = 0
        self.d = 0

    def copy(self):
        f = Front.__new__(Front)
        f.b, f.i, f.acc = self.b.copy(), self.i.copy(), self.acc.copy()
        f.mask, f.path = self.mask.copy(), self.path.copy()
        f.n, f.d = self.n, self.d
        return f


class BeamSearch:
    """The beam from one observation: run() searches the known pieces, extend(pieces) continues into a sampled
    future without touching the frontier it starts from. Values are per first move."""

    def __init__(self, o, pieces, depth, width, w, params, use_hold=True, noise=0.0, seed=0, openers=None, fresh=True):
        self.width = int(width)
        self.w = w
        self.params = params
        self.pieces = [int(p) for p in pieces]
        self.hold_ok = bool(use_hold and o.rules.hold)
        self.minis = bool(o.rules.tspin_minis)
        self.noise = float(noise)
        self.can_hold = bool(o.can_hold)
        self.op_allow, self.op_req, self.op_id = openers
        solo = bool(o.solo)
        self.opp_eff = 0
        if not solo and o.opp_kind == "tetris":
            self.opp_eff = int(o.opp_height or 0) + int(o.opp_pending or 0)
        pvt = bool(not solo and o.opp_kind == "puyo" and getattr(o.rules, "pvt_gauge", True))
        unready = (int(getattr(o, "incoming", 0) or 0) + int(getattr(o, "opp_threat", 0) or 0)) if pvt else 0
        mf = max(1, int(getattr(o, "move_frames", 24) or 24))
        self.pvt = pvt
        self.eta = max(1, int(getattr(o, "opp_eta", 0) or 0) // mf) if unready > 0 else 0
        self.puyo_h = int(getattr(o, "opp_height", 0) or 0) if pvt else 0
        self.puyo_pend = int(getattr(o, "opp_pending", 0) or 0) if pvt else 0
        self.mult = float(getattr(o, "attack_mult", 1.0) or 1.0) if pvt else 1.0
        nt = self.op_allow.shape[0]
        nwd = max(1, (nt + OP_BITS - 1) // OP_BITS)
        rows = np.ascontiguousarray(o.board, dtype=np.uint16)
        root = np.zeros(nwd, np.int64)
        self.op_on = bool(w[W_OPENER] != 0.0 and nt > 0
                          and opener_mask(rows, self.op_allow, self.op_req, self.op_id, np.int64(w[W_OPENER_SET]),
                                          bool(fresh), root))
        f = Front(self.width, nwd, self.op_on)
        cols_from_rows(rows, f.b[0])
        f.i[0] = (int(o.hold), int(o.b2b), int(o.combo), 0, 0 if solo else max(0, int(o.pending)), 0, 0,
                  int(getattr(o, "gauge", 0) or 0) if pvt else 0, unready, -1)
        if self.op_on:
            f.mask[0] = root
        f.n = 1
        self.front = f
        self.fresh = bool(fresh)
        self.first_mv = np.full((2 * MAXP, 5), -1, np.int32)
        self.first_val = np.full(2 * MAXP, -1e18)
        self.first_gap = np.full(2 * MAXP, -1.0)      # -1 while a first move still has lines in the beam
        self.nfirst = 0
        n = len(self.pieces)
        self.depth = min(int(depth), n)
        if int(o.hold) < 0 and self.hold_ok and n >= 2 and self.depth >= n:
            self.depth = n - 1                    # the first hold takes two pieces: keep every line comparable
        if noise > 0:
            seed_rng(int(seed))

    def _go(self, f, pieces, d1, first_val, first_gap):
        arr = np.array(pieces, dtype=np.int32)
        f.n, self.nfirst, f.d = beam(
            f.b, f.i, f.acc, f.mask, f.path, f.n, f.d, int(d1), arr, len(arr), self.can_hold, self.params, self.w,
            self.width, self.hold_ok, self.minis, self.noise, self.first_mv, first_val, first_gap, self.nfirst,
            self.op_allow, self.op_req, self.op_id, self.fresh, self.op_on, self.opp_eff, self.pvt, self.eta,
            self.puyo_h, self.puyo_pend, self.mult)

    def run(self):
        self._go(self.front, self.pieces, self.depth, self.first_val, self.first_gap)
        return self.nfirst

    def extend(self, ext):
        """Values of the first moves after the known pieces and then ext."""
        f = self.front.copy()
        vals = self.first_val.copy()
        self._go(f, self.pieces + [int(p) for p in ext], self.depth + len(ext), vals, self.first_gap.copy())
        return vals[:self.nfirst], f

    def best_paths(self, f=None):
        """{first move index: [(hold, x, y, rot, spin), ...]} of the best line under each surviving first move."""
        f = f or self.front
        out = {}
        for k in range(f.n):                      # nodes are sorted by value
            fi = int(f.i[k, N_FIRST])
            if fi not in out:
                out[fi] = [tuple(int(v) for v in f.path[k, d]) for d in range(min(f.d, PATH))]
        return out


def warmup():
    c = np.zeros(W, np.uint64)
    rows_from_cols(c, np.zeros(H, np.uint16))
    seed_rng(0)
