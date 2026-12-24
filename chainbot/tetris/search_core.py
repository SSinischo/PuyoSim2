"""Compiled parts of the falling-block search AI: the position evaluation and a beam search over the
known pieces (current, hold and the queue, optionally extended by a sampled future).

The evaluation follows Cold Clear's (MinusKelvin, built for Puyo Puyo Tetris): a transient value of
the position (heights, holes, overhangs, bumpiness, wells, row transitions, T-slots, back-to-back)
plus rewards collected on the way (line clears, T-spins, perfect clears, combos, attack, wasted Ts).
Weights live in a float vector (see WEIGHT_NAMES in search.py) so presets and personalities can
change any of them.
"""
from __future__ import annotations

import numpy as np

from ..core import njit, JIT, LEAF
from .rules import (W, H, VIS, FULL, I, S, T, Z, TS_NONE, TS_MINI, TS_FULL, CELLS, GAUGE_NUISANCE, GAUGE_MAX,
                    SPAWN_X)
from .core import (movegen, lock, attack, spawn_state, heights, count_bits, is_empty, fits,
                   drop_y, MAX_PLACEMENTS, NSTATE)

_GNUIS = np.array(GAUGE_NUISANCE, dtype=np.int32)

# weight indices
(W_HEIGHT, W_TOP_HALF, W_TOP_QUARTER, W_BUMP, W_BUMP_SQ, W_ROW_TRANS, W_CAVITY, W_CAVITY_SQ, W_OVERHANG,
 W_OVERHANG_SQ, W_COVERED, W_COVERED_SQ, W_WELL_DEPTH, W_MAX_WELL, W_B2B, W_TSLOT1, W_TSLOT2, W_TSLOT3,
 W_JEOPARDY, W_CLEAR1, W_CLEAR2, W_CLEAR3, W_CLEAR4, W_TSPIN1, W_TSPIN2, W_TSPIN3, W_MINI1, W_MINI2,
 W_PC, W_B2B_CLEAR, W_COMBO, W_WASTED_T, W_ATTACK, W_WIDE_WELL, W_WIDE_COL, W_WIDE_W, W_DEATH,
 W_GARBAGE_CANCEL, W_WELL_COL0) = range(39)
# added later (0 = the earlier behaviour)
W_SOFTDROP = W_WELL_COL0 + W          # per row a placement must be soft-dropped (it cannot be hard-dropped)
W_SOFTDROP_BASE = W_SOFTDROP + 1      # once for any such placement (and every spin)
W_WIDE_INSIDE = W_SOFTDROP + 2        # per cell inside the wide well beyond a 3-cell residual
W_TST_SHAPE = W_SOFTDROP + 3          # per line a T-spin triple structure on the field would clear
W_WASTED_STRICT = W_SOFTDROP + 4      # > 0: a T that clears no lines is wasted even when it spins
W_WIDE_TARGET = W_SOFTDROP + 5        # wide-well rows count up to this many (0 = 16): the build target
W_OPENER = W_SOFTDROP + 6             # per placement that keeps the field fitting an opener (openers.py)
W_OPENER_SET = W_SOFTDROP + 7         # which openers: 0 = all, else a bit per opener index
W_COMBO_KEEP = W_SOFTDROP + 8         # leaf value for staying mid-combo with fuel remaining
W_INPUT = W_SOFTDROP + 9              # per input (shift, rotation, hold) a placement takes: it costs time
W_CENTRE = W_SOFTDROP + 10            # per row the spawn columns (3-6) stand above 11
W_CENTRE_TOP = W_SOFTDROP + 11        # ... and above 15
W_RISE = W_SOFTDROP + 12              # per garbage line that will have risen under the field
N_WEIGHTS = W_SOFTDROP + 13
OP_BITS = 63                          # opener templates per mask word
TOP_HALF = 10
TOP_QUARTER = 15


@njit(**LEAF)
def _cell(b, x, y):
    if x < 0 or x >= W or y < 0:
        return True
    if y >= H:
        return False
    return (b[y] >> x) & 1 == 1


@njit(**LEAF)
def tslots(b, hs):
    """Best T-slots on the board: (lines a T would clear in the best T-spin double / single slot (a T
    pointing down into a notch under an overhang), lines of the best T-spin triple structure being built in
    an open column, 3 if a complete T-spin triple slot is on the field)."""
    best = 0
    tst = 0
    for x in range(1, W - 1):
        y = hs[x] + 1                       # the T's flat row; its stem rests on column x
        if y >= H - 2:
            continue
        # stem cell (x, y-1) is empty by construction; arms must be empty, the bottom corners filled
        if _cell(b, x - 1, y) or _cell(b, x, y) or _cell(b, x + 1, y):
            continue
        if not (_cell(b, x - 1, y - 1) and _cell(b, x + 1, y - 1)):
            continue
        tl = _cell(b, x - 1, y + 1)
        tr = _cell(b, x + 1, y + 1)
        if tl == tr:                        # need exactly one roof corner (the other side is the way in)
            continue
        if _cell(b, x, y + 1):
            continue
        o = x + 1 if tl else x - 1          # open side: nothing above its arm cell
        if hs[o] > y:
            continue
        lines = 0
        m = (1 << x)
        if (b[y - 1] | m) == FULL:
            lines += 1
        m3 = (1 << (x - 1)) | (1 << x) | (1 << (x + 1))
        if (b[y] | m3) == FULL:
            lines += 1
        if lines > best:
            best = lines
    # T-spin triple twist: a vertical T in a 3-deep column open from above, with a notch on one side under
    # an overhang; tst = lines it would clear (structures still being built count), tst3 = 3 when complete.
    # (Scanning for covered slots under the stack too found unreachable cavities and played worse:
    # 41% against the open-column version.)
    tst3 = 0
    for x in range(W):
        y = hs[x] + 1                       # centre of the vertical T; stem at y-1 on column x
        if y < 1 or y >= H - 3:
            continue
        for s in (-1, 1):
            nx = x + s
            if nx < 0 or nx >= W:
                continue
            if _cell(b, x, y) or _cell(b, x, y + 1) or _cell(b, nx, y):
                continue
            if not (_cell(b, nx, y + 1) and _cell(b, nx, y - 1)):
                continue
            # the T enters from above the overhang: the column above x and the far side are open
            if _cell(b, x, y + 2) or _cell(b, x - s, y + 1):
                continue
            lines = 0
            if (b[y - 1] | (1 << x)) == FULL:
                lines += 1
            if (b[y] | (1 << x) | (1 << nx)) == FULL:
                lines += 1
            if (b[y + 1] | (1 << x)) == FULL:
                lines += 1
            if lines > tst:
                tst = lines
            if lines == 3:
                tst3 = 3
    # The T-spin triple as it is really fired: the T rests flat (spawn orientation) on the overhang at
    # (c+s, y+2) and turns towards the notch; the first four kick tests are blocked (the overhang, and a roof
    # above the column at (c, y+3)) and the last kick drops it into the 3-deep column. It only marks a complete
    # slot (tst3): crediting these structures while they were built cost tempo (34-42% against the earlier
    # T-spin style, though with 1.2-1.5 triples a game against 0.05).
    for c in range(W):
        for s in (-1, 1):
            n1 = c + s
            n2 = c + 2 * s
            if n1 < 0 or n1 >= W or n2 < 0 or n2 >= W:
                continue
            for y in range(1, min(H - 4, hs[c] + 4)):
                if _cell(b, c, y - 1) or _cell(b, c, y) or _cell(b, c, y + 1) or _cell(b, n1, y):
                    continue
                if not (_cell(b, n1, y + 1) and _cell(b, n1, y - 1) and _cell(b, c, y - 2)):
                    continue
                # entry: the flat T on the overhang, reachable from above
                if _cell(b, c, y + 2) or _cell(b, n1, y + 2) or _cell(b, n2, y + 2) or _cell(b, n1, y + 3):
                    continue
                if hs[n1] > y + 2 or hs[n2] > y + 2:
                    continue
                lines = 0
                if (b[y - 1] | (1 << c)) == FULL:
                    lines += 1
                if (b[y] | (1 << c) | (1 << n1)) == FULL:
                    lines += 1
                if (b[y + 1] | (1 << c)) == FULL:
                    lines += 1
                if lines == 3 and _cell(b, c, y + 3):
                    tst3 = 3
    return best, tst, tst3


@njit(**LEAF)
def _eval_hs(b, hs, w, t_avail, incoming, grise, combo=0):
    """Transient value of a position (higher is better), reusing caller's hs scratch array."""
    heights(b, hs)
    maxh = 0
    for x in range(W):
        if hs[x] > maxh:
            maxh = hs[x]
    eff_maxh = maxh + grise
    # spawn-zone (columns 3-6) height protection against block-out
    ch = hs[3]
    if hs[4] > ch:
        ch = hs[4]
    if hs[5] > ch:
        ch = hs[5]
    if hs[6] > ch:
        ch = hs[6]
    ch += grise
    ww = int(w[W_WIDE_W])
    c0 = int(w[W_WIDE_COL])
    # a centre wide well keeps the spawn zone open, so tall outer walls up to row 18 are safe
    centre_wide = ww > 0 and w[W_WIDE_WELL] != 0.0 and c0 <= 3 and c0 + ww >= 7
    v = 0.0
    v += w[W_HEIGHT] * eff_maxh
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
    # well: the lowest column; its depth = rows above it that are full everywhere else
    well = 0
    for x in range(1, W):
        if hs[x] < hs[well]:
            well = x
    depth = 0
    for y in range(hs[well], min(H, hs[well] + 20)):
        if (b[y] | (1 << well)) == FULL:
            depth += 1
        else:
            break
    md = int(w[W_MAX_WELL])
    if depth > md:
        depth = md
    v += w[W_WELL_DEPTH] * depth
    if depth > 0:
        v += w[W_WELL_COL0 + well]
    # bumpiness, skipping the well column
    bump = 0
    bsq = 0
    prev = -1
    for x in range(W):
        if x == well:
            continue
        if prev >= 0:
            d = abs(hs[x] - hs[prev])
            bump += d
            bsq += d * d
        prev = x
    v += w[W_BUMP] * bump + w[W_BUMP_SQ] * bsq
    # row transitions
    rt = 0
    for y in range(maxh):
        row = b[y]
        last = 1
        for x in range(W):
            c = (row >> x) & 1
            if c != last:
                rt += 1
            last = c
        if last != 1:
            rt += 1
    v += w[W_ROW_TRANS] * rt
    # holes: cavities (closed from the sides too) and overhangs (reachable by sliding)
    cav = 0
    ovh = 0
    cov = 0
    covsq = 0
    for x in range(W):
        for y in range(hs[x] - 1):
            if (b[y] >> x) & 1:
                continue
            left_open = x > 0 and y >= hs[x - 1]
            right_open = x < W - 1 and y >= hs[x + 1]
            if left_open or right_open:
                ovh += 1
            else:
                cav += 1
            c = 0
            for yy in range(y + 1, min(hs[x], y + 7)):
                if (b[yy] >> x) & 1:
                    c += 1
            cov += c
            covsq += c * c
    v += w[W_CAVITY] * cav + w[W_CAVITY_SQ] * cav * cav
    v += w[W_OVERHANG] * ovh + w[W_OVERHANG_SQ] * ovh * ovh
    v += w[W_COVERED] * cov + w[W_COVERED_SQ] * covsq
    # T-slots (only worth something when a T is coming)
    if t_avail > 0:
        tsd, tst, tst3 = tslots(b, hs)
        ts = 3 if (tst3 == 3 or tst == 3) else tsd
        if tst > 0:
            v += w[W_TST_SHAPE] * tst
        if ts == 1:
            v += w[W_TSLOT1]
        elif ts == 2:
            v += w[W_TSLOT2]
        elif ts == 3:
            v += w[W_TSLOT3]
    # a wide well (combo style): rows from the bottom where everything outside the well is filled
    wide_rows = 0
    if ww > 0 and w[W_WIDE_WELL] != 0.0:
        inside = 0
        for k in range(ww):
            inside |= 1 << (c0 + k)
        outside = FULL & ~inside
        # the well's floor: garbage rows (filled outside and at least ww-1 inside) sit below the combo well
        floor = 0
        while floor < H and (b[floor] & outside) == outside and count_bits(b[floor] & inside) >= ww - 1:
            floor += 1
        for y in range(floor, H):
            if (b[y] & outside) == outside:
                wide_rows += 1
            else:
                break
        target = int(w[W_WIDE_TARGET]) if w[W_WIDE_TARGET] > 0 else 16
        v += w[W_WIDE_WELL] * min(wide_rows, target)
        if w[W_WIDE_INSIDE] != 0.0:
            cnt = 0
            for y in range(floor, H):
                r = b[y] & inside
                if r:
                    cnt += count_bits(r)
            if cnt > 3:
                v += w[W_WIDE_INSIDE] * (cnt - 3)
    # active-combo continuation value at the search horizon: values staying mid-combo with fuel left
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


@njit(**JIT)
def evaluate(b, w, t_avail, incoming):
    """Transient value of a position (higher is better)."""
    hs = np.zeros(W, np.int32)
    return _eval_hs(b, hs, w, t_avail, incoming, 0)


@njit(**LEAF)
def reward(w, lines, spin, piece, pc, combo_garbage, att, difficult_b2b):
    r = 0.0
    if lines > 0:
        if spin == TS_FULL:
            r += w[W_TSPIN1 + min(lines, 3) - 1]
        elif spin == TS_MINI:
            r += w[W_MINI1 + min(lines, 2) - 1]
        else:
            r += w[W_CLEAR1 + lines - 1]
        if difficult_b2b:
            r += w[W_B2B_CLEAR]
        if pc:
            r += w[W_PC]
        r += w[W_COMBO] * combo_garbage
        r += w[W_ATTACK] * att
    if piece == T and (spin == TS_NONE or (lines == 0 and w[W_WASTED_STRICT] > 0)):
        r += w[W_WASTED_T]
    return r


@njit(**LEAF)
def inputs(piece, x, rot, hold):
    """Presses a placement takes (as TetrisPlayer.place_frames counts them), the shorter way round for a
    piece that looks the same turned left or right."""
    n = abs(x - SPAWN_X)
    if rot == 1 and (piece == I or piece == S or piece == Z):
        n = min(n, abs(x + 1 - SPAWN_X))
    return n + (2 if rot == 2 else (rot & 1)) + hold


@njit(**LEAF)
def direct_drop(b, piece, rot, x, y, spin, sx, sy):
    """True if a placement is reached by turning at the spawn, shifting along the spawn row and hard
    dropping (no soft drop, no spin)."""
    if spin != TS_NONE:
        return False
    if not fits(b, piece, rot, sx, sy):
        return False
    step = 1 if x >= sx else -1
    xx = sx
    while xx != x:
        xx += step
        if not fits(b, piece, rot, xx, sy):
            return False
    return drop_y(b, piece, rot, x, sy) == y


@njit(**LEAF)
def opener_mask(b, op_allow, op_req, op_id, opset, fresh, out):
    """out: a bit per opener template the field fits so far (every filled cell allowed; its required cells
    may still be missing), limited to the openers in opset (0 = all). First-bag templates (nothing
    required) count only on a fresh field (no line cleared yet). Returns True if any."""
    oph = op_allow.shape[1]
    for i in range(out.shape[0]):
        out[i] = 0
    for y in range(oph, b.shape[0]):
        if b[y] != 0:
            return False
    found = False
    for t in range(op_allow.shape[0]):
        if opset != 0 and ((opset >> op_id[t]) & 1) == 0:
            continue
        if not fresh:
            free = True
            for y in range(oph):
                if op_req[t, y] != 0:
                    free = False
                    break
            if free:
                continue
        ok = True
        for y in range(oph):
            if (b[y] & ~op_allow[t, y]) != 0:
                ok = False
                break
        if ok:
            out[t // OP_BITS] |= np.int64(1) << np.int64(t % OP_BITS)
            found = True
    return found


@njit(**JIT)
def beam_search(board, pieces, npieces, hold0, can_hold, b2b0, combo0, incoming, ghole, params, w, width,
                depth, use_hold, minis, noise, seed,
                first_x, first_y, first_r, first_s, first_h, first_val, first_n, plan, result,
                op_allow, op_req, op_id, fresh0, opp_eff=0,
                pvt_on=0, gauge0=0, unready_inc=0, eta_plies=0, opp_puyo_h=0, opp_puyo_pend=0, att_mult=1.0):
    """Beam search over the known pieces. pieces[0] is the current piece, pieces[1:] the queue.
    incoming: ready garbage lines that rise after the first placement unless cancelled (hole column
    ghole). Fills the first-move arrays (every legal first move with the best value found under it),
    plan[depth, 5] (the best line: hold, x, y, rot, spin) and result = [best first-move index,
    depth reached, lines of the best first move, spin, attack, pc].
    op_allow / op_req / op_id: the opener templates (openers.py); each placement that keeps the field
    fitting one of them (with its required cells filled) earns w[W_OPENER]."""
    np.random.seed(seed)
    eff_depth = depth
    if hold0 < 0 and use_hold and npieces >= 2 and eff_depth >= npieces:
        eff_depth = npieces - 1
    maxc = width * 2 * MAX_PLACEMENTS
    # opener templates: a mask of the ones each node's field still fits
    nwd = (op_allow.shape[0] + OP_BITS - 1) // OP_BITS
    op_on = w[W_OPENER] != 0.0 and nwd > 0
    opset = np.int64(w[W_OPENER_SET]) if op_on else np.int64(0)
    oph = op_allow.shape[1]
    nw2 = max(nwd, 1)
    root = np.zeros(nw2, np.int64)
    if op_on and not opener_mask(board, op_allow, op_req, op_id, opset, fresh0, root):
        op_on = False                          # the field already fits no opener
    cmask = np.zeros((width if op_on else 1, nw2), np.int64)
    kmask = np.zeros((maxc if op_on else 1, nw2), np.int64)
    if op_on:
        cmask[0, :] = root
    pcx = np.zeros(4, np.int32)
    pcy = np.zeros(4, np.int32)
    # node storage (two layers)
    cb = np.zeros((width, H), np.uint16)
    chold = np.zeros(width, np.int32)
    cb2b = np.zeros(width, np.int32)
    ccombo = np.zeros(width, np.int32)
    cq = np.zeros(width, np.int32)
    crem = np.zeros(width, np.int32)
    cgrise = np.zeros(width, np.int32)
    csent = np.zeros(width, np.int32)
    cgauge = np.zeros(width, np.int32)
    cunready = np.zeros(width, np.int32)
    cacc = np.zeros(width, np.float64)
    cfirst = np.zeros(width, np.int32)
    cpath = np.zeros((width, 16, 5), np.int32)
    n_cur = 1
    cb[0, :] = board
    chold[0] = hold0
    cb2b[0] = b2b0
    ccombo[0] = combo0
    cq[0] = 0
    crem[0] = incoming if incoming > 0 else 0
    cgrise[0] = 0
    csent[0] = 0
    cgauge[0] = gauge0 if (pvt_on and gauge0 > 0) else 0
    cunready[0] = unready_inc if (pvt_on and unready_inc > 0) else 0
    cacc[0] = 0.0
    cfirst[0] = -1
    # children (flat) - we keep only scores and parents, then rebuild the top ones
    kb = np.zeros((maxc, H), np.uint16)
    khold = np.zeros(maxc, np.int32)
    kb2b = np.zeros(maxc, np.int32)
    kcombo = np.zeros(maxc, np.int32)
    kq = np.zeros(maxc, np.int32)
    krem = np.zeros(maxc, np.int32)
    kgrise = np.zeros(maxc, np.int32)
    ksent = np.zeros(maxc, np.int32)
    kgauge = np.zeros(maxc, np.int32)
    kunready = np.zeros(maxc, np.int32)
    kacc = np.zeros(maxc, np.float64)
    kval = np.zeros(maxc, np.float64)
    kfirst = np.zeros(maxc, np.int32)
    kpar = np.zeros(maxc, np.int32)
    kmove = np.zeros((maxc, 5), np.int32)
    hsize = 64
    while hsize < width * 4:
        hsize *= 2
    htable = np.zeros(hsize, np.int64)
    px = np.zeros(MAX_PLACEMENTS, np.int32)
    py = np.zeros(MAX_PLACEMENTS, np.int32)
    pr = np.zeros(MAX_PLACEMENTS, np.int32)
    ps = np.zeros(MAX_PLACEMENTS, np.int32)
    pk = np.zeros(MAX_PLACEMENTS, np.int64)
    qx = np.zeros(NSTATE, np.int16)
    qy = np.zeros(NSTATE, np.int16)
    qr = np.zeros(NSTATE, np.int16)
    qf = np.zeros(NSTATE, np.int16)
    seen = np.zeros(NSTATE, np.int8)
    aout = np.zeros(6, np.int64)
    sp = np.zeros(2, np.int32)
    sp0 = np.zeros(2, np.int32)
    tmp = np.zeros(H, np.uint16)
    ehs = np.zeros(W, np.int32)
    newpath = np.zeros((width, 16, 5), np.int32)
    nfirst = 0
    dval = np.zeros(first_val.shape[0], np.float64)
    for i in range(first_val.shape[0]):
        first_val[i] = -1e18
    reached = 0
    for d in range(eff_depth):
        nk = 0
        for i in range(dval.shape[0]):
            dval[i] = -1e18
        for ni in range(n_cur):
            q = cq[ni]
            if q >= npieces:
                continue
            cur = pieces[q]
            # T availability for the T-slot term: a T in hold or among the next few pieces
            for opt in range(2):
                if opt == 0:
                    pp = cur
                    nh = chold[ni]
                    nq = q + 1
                    hflag = 0
                else:
                    if not use_hold or (d == 0 and not can_hold):
                        continue
                    if chold[ni] < 0:
                        if q + 1 >= npieces:
                            continue
                        pp = pieces[q + 1]
                        nq = q + 2
                    else:
                        pp = chold[ni]
                        nq = q + 1
                    nh = cur
                    hflag = 1
                    if pp == cur:
                        continue
                n = movegen(cb[ni], pp, minis, px, py, pr, ps, pk, qx, qy, qr, qf, seen)
                timed = w[W_SOFTDROP] != 0.0 or w[W_SOFTDROP_BASE] != 0.0
                if timed:
                    if not spawn_state(cb[ni], pp, sp0):
                        timed = False
                tav = 0
                if nh == T:
                    tav = 1
                for k in range(nq, min(npieces, nq + 4)):
                    if pieces[k] == T:
                        tav = 1
                for j in range(n):
                    if nk >= maxc:
                        break
                    for r in range(H):
                        tmp[r] = cb[ni, r]
                    mask = lock(tmp, pp, pr[j], px[j], py[j])
                    lines = count_bits(mask)
                    pc = lines > 0 and is_empty(tmp)
                    attack(lines, ps[j], cb2b[ni], ccombo[ni], pc, params, aout)
                    att = int(aout[0])
                    nb2b = int(aout[2]) if lines > 0 else cb2b[ni]
                    ncombo = int(aout[3])
                    diff_b2b = aout[5] == 1 and cb2b[ni] == 1
                    cg = params[4 + min(ncombo, 31)] if (lines > 0 and ncombo > 0) else 0
                    rw = reward(w, lines, ps[j], pp, pc, cg, att, diff_b2b)
                    # openers: the placement keeps the field inside a template the parent fitted
                    if op_on:
                        for wd in range(nwd):
                            kmask[nk, wd] = 0
                        live = False
                        for wd in range(nwd):
                            if cmask[ni, wd] != 0:
                                live = True
                        if live:
                            for c in range(4):
                                pcx[c] = px[j] + CELLS[pp, pr[j], c, 0]
                                pcy[c] = py[j] + CELLS[pp, pr[j], c, 1]
                            credit = False
                            for wd in range(nwd):
                                m = cmask[ni, wd]
                                if m == 0:
                                    continue
                                for bt in range(OP_BITS):
                                    if ((m >> np.int64(bt)) & 1) == 0:
                                        continue
                                    t = wd * OP_BITS + bt
                                    inside = True
                                    for c in range(4):
                                        if pcy[c] >= oph or ((op_allow[t, pcy[c]] >> pcx[c]) & 1) == 0:
                                            inside = False
                                            break
                                    if not inside:
                                        continue
                                    if lines == 0:
                                        kmask[nk, wd] |= np.int64(1) << np.int64(bt)
                                    if not credit:
                                        full = True
                                        for y in range(oph):
                                            rq = op_req[t, y]
                                            if rq == 0:
                                                continue
                                            row = np.int64(cb[ni, y])
                                            for c in range(4):
                                                if pcy[c] == y:
                                                    row |= np.int64(1) << np.int64(pcx[c])
                                            if (row & rq) != rq:
                                                full = False
                                                break
                                        if full:
                                            credit = True
                            if credit:
                                rw += w[W_OPENER]
                            if lines > 0:
                                opener_mask(tmp, op_allow, op_req, op_id, opset, False, kmask[nk])
                    # placements a hard drop cannot reach cost time (soft drop, tucks, spins)
                    if timed and not direct_drop(cb[ni], pp, pr[j], px[j], py[j], ps[j], sp0[0], sp0[1]):
                        rw += w[W_SOFTDROP_BASE] + w[W_SOFTDROP] * max(0, sp0[1] - py[j])
                    if w[W_INPUT] != 0.0:
                        rw += w[W_INPUT] * inputs(pp, px[j], pr[j], hflag)
                    dead = False
                    # ready garbage rises after the placement (up to 7 lines per piece), minus what this one cancels;
                    # track unknown-hole rise as height offset `ngrise` rather than fabricating a fake hole column
                    nrem = crem[ni]
                    nunready = cunready[ni]
                    ngrise = cgrise[ni]
                    ngauge = cgauge[ni]
                    # against Puyo, unready chain garbage becomes ready once their chain resolves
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
                                    kmask[nk, wd] = 0          # garbage under the field: no opener fits
                            rise = g if g < 7 else 7
                            ngrise += rise
                            nrem = g - rise
                        else:
                            nrem = 0
                    # against Puyo, remaining attack also cancels unready incoming lines from their running chain
                    if pvt_on and nunready > 0 and net_att > 0:
                        cancel_u = nunready if net_att >= nunready else net_att
                        rw += w[W_GARBAGE_CANCEL] * cancel_u
                        used_cancel += cancel_u
                        nunready -= cancel_u
                        net_att -= cancel_u
                    # against Puyo, clears charge a super-linear nuisance gauge released on the next non-clearing lock
                    if pvt_on:
                        if lines > 0:
                            g_add = int(aout[1]) - used_cancel
                            if g_add > 0:
                                ng2 = ngauge + g_add
                                if ng2 > GAUGE_MAX:
                                    ng2 = GAUGE_MAX
                                dnuis = (_GNUIS[ng2] - _GNUIS[ngauge]) * att_mult
                                # value the actual marginal nuisance gained (naturally favours chaining clears
                                # into high gauge and Tetrises/PCs over isolated single TSDs)
                                rw += 26.0 * dnuis
                                ngauge = ng2
                        else:
                            if ngauge > 0:
                                nuis = _GNUIS[ngauge] * att_mult
                                # release a lethal/crushing gauge promptly when Puyo is already near top
                                if opp_puyo_h >= 8 and opp_puyo_pend + nuis >= 6 * max(1, 12 - opp_puyo_h):
                                    if d == 0:
                                        rw += 450.0
                                    elif d == 1:
                                        rw += 200.0
                            ngauge = 0
                    nsent = csent[ni] + net_att
                    # finish off a critically high Tetris opponent (height + pending >= 15) with immediate attack
                    if opp_eff >= 15 and net_att > 0:
                        press = (opp_eff - 14) * 20.0
                        if press > 100.0:
                            press = 100.0
                        if d == 0:
                            rw += press * net_att
                            if opp_eff + nsent >= 20 and opp_eff + csent[ni] < 20:
                                rw += 2000.0
                        elif d == 1:
                            rw += 0.6 * press * net_att
                            if opp_eff + nsent >= 20 and opp_eff + csent[ni] < 20:
                                rw += 900.0
                    # lock out / block out for the next piece (accounting for risen unknown-hole garbage)
                    if lines == 0:
                        low = H
                        for c in range(4):
                            cy = py[j] + CELLS[pp, pr[j], c, 1]
                            if cy < low:
                                low = cy
                        if low + cgrise[ni] >= VIS:
                            dead = True
                    if not dead and nq < npieces:
                        if ngrise == 0:
                            if not spawn_state(tmp, pieces[nq], sp):
                                dead = True
                        else:
                            sy_eff = 20 - ngrise
                            if sy_eff < 0 or not fits(tmp, pieces[nq], 0, 4, sy_eff):
                                dead = True
                    acc = cacc[ni] + rw
                    val = acc + _eval_hs(tmp, ehs, w, tav, nrem + nunready, ngrise, ncombo) + w[W_B2B] * nb2b
                    if noise > 0:
                        val += np.random.normal() * noise
                    if dead:
                        val += w[W_DEATH]
                    kb[nk, :] = tmp
                    khold[nk] = nh
                    kb2b[nk] = nb2b
                    kcombo[nk] = ncombo
                    kq[nk] = nq
                    krem[nk] = nrem
                    kgrise[nk] = ngrise
                    ksent[nk] = nsent
                    kgauge[nk] = ngauge
                    kunready[nk] = nunready
                    kacc[nk] = acc + (w[W_DEATH] if dead else 0.0)
                    kval[nk] = val
                    kpar[nk] = ni
                    kmove[nk, 0] = hflag
                    kmove[nk, 1] = px[j]
                    kmove[nk, 2] = py[j]
                    kmove[nk, 3] = pr[j]
                    kmove[nk, 4] = ps[j]
                    if d == 0:
                        if nfirst < first_x.shape[0]:
                            first_x[nfirst] = px[j]
                            first_y[nfirst] = py[j]
                            first_r[nfirst] = pr[j]
                            first_s[nfirst] = ps[j]
                            first_h[nfirst] = hflag
                            kfirst[nk] = nfirst
                            nfirst += 1
                        else:
                            kfirst[nk] = nfirst - 1
                    else:
                        kfirst[nk] = cfirst[ni]
                    fi = kfirst[nk]
                    if val > dval[fi]:
                        dval[fi] = val
                    nk += 1
        if nk == 0:
            break
        reached = d + 1
        # first moves are ranked by their best line at the deepest level reached; a first move whose
        # lines were all pruned keeps its earlier value, ranked below every surviving one
        for i in range(nfirst):
            if dval[i] > -1e17:
                first_val[i] = dval[i]
            elif first_val[i] > -1e17:
                first_val[i] = first_val[i] - 1e9
        # keep the best `width` unique children (deduplicated by board, hold, b2b, combo, queue index)
        order = np.argsort(-kval[:nk])
        for k in range(hsize):
            htable[k] = 0
        n_new = 0
        for oi in range(nk):
            if n_new >= width:
                break
            c = order[oi]
            hv = 1469598103934665603
            for r in range(H):
                rv = int(kb[c, r])
                if rv != 0:
                    hv = ((hv ^ (rv + r * 65537)) * 1099511628211) & 0x7FFFFFFFFFFFFFFF
            hv = ((hv ^ (int(khold[c]) + 2)) * 1099511628211) & 0x7FFFFFFFFFFFFFFF
            hv = ((hv ^ (int(kb2b[c]) + 1)) * 1099511628211) & 0x7FFFFFFFFFFFFFFF
            hv = ((hv ^ (int(kcombo[c]) + 2)) * 1099511628211) & 0x7FFFFFFFFFFFFFFF
            hv = ((hv ^ (int(kq[c]) + 1)) * 1099511628211) & 0x7FFFFFFFFFFFFFFF
            hv = ((hv ^ (int(krem[c]) + 1)) * 1099511628211) & 0x7FFFFFFFFFFFFFFF
            hv = ((hv ^ (int(kgrise[c]) + 1)) * 1099511628211) & 0x7FFFFFFFFFFFFFFF
            if pvt_on:
                hv = ((hv ^ (int(kgauge[c]) + 1)) * 1099511628211) & 0x7FFFFFFFFFFFFFFF
                hv = ((hv ^ (int(kunready[c]) + 1)) * 1099511628211) & 0x7FFFFFFFFFFFFFFF
            if hv == 0:
                hv = 1
            slot = hv & (hsize - 1)
            dup = False
            while htable[slot] != 0:
                if htable[slot] == hv:
                    dup = True
                    break
                slot = (slot + 1) & (hsize - 1)
            if dup:
                continue
            htable[slot] = hv
            par = kpar[c]
            for dd in range(min(d, 15)):
                for e in range(5):
                    newpath[n_new, dd, e] = cpath[par, dd, e]
            if d < 16:
                for e in range(5):
                    newpath[n_new, d, e] = kmove[c, e]
            cb[n_new, :] = kb[c]
            chold[n_new] = khold[c]
            cb2b[n_new] = kb2b[c]
            ccombo[n_new] = kcombo[c]
            cq[n_new] = kq[c]
            crem[n_new] = krem[c]
            cgrise[n_new] = kgrise[c]
            csent[n_new] = ksent[c]
            cgauge[n_new] = kgauge[c]
            cunready[n_new] = kunready[c]
            cacc[n_new] = kacc[c]
            cfirst[n_new] = kfirst[c]
            if op_on:
                for wd in range(nwd):
                    cmask[n_new, wd] = kmask[c, wd]
            n_new += 1
        for t in range(n_new):
            for dd in range(16):
                for e in range(5):
                    cpath[t, dd, e] = newpath[t, dd, e]
        n_cur = n_new
    first_n[0] = nfirst
    if nfirst == 0:
        result[0] = -1
        return
    best = 0
    for i in range(nfirst):
        if first_val[i] > first_val[best]:
            best = i
    # the plan: the best surviving line that starts with the best first move
    for dd in range(min(reached, plan.shape[0])):
        for e in range(5):
            plan[dd, e] = -1
    for t in range(n_cur):
        if cfirst[t] == best:
            for dd in range(min(reached, plan.shape[0], 16)):
                for e in range(5):
                    plan[dd, e] = cpath[t, dd, e]
            break
    result[0] = best
    result[1] = reached
