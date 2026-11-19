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

from ..core import njit, JIT
from .rules import W, H, VIS, FULL, T, TS_NONE, TS_MINI, TS_FULL, CELLS
from .core import (movegen, lock, attack, add_garbage, spawn_state, heights, count_bits, is_empty, fits,
                   MAX_PLACEMENTS, NSTATE)

# weight indices
(W_HEIGHT, W_TOP_HALF, W_TOP_QUARTER, W_BUMP, W_BUMP_SQ, W_ROW_TRANS, W_CAVITY, W_CAVITY_SQ, W_OVERHANG,
 W_OVERHANG_SQ, W_COVERED, W_COVERED_SQ, W_WELL_DEPTH, W_MAX_WELL, W_B2B, W_TSLOT1, W_TSLOT2, W_TSLOT3,
 W_JEOPARDY, W_CLEAR1, W_CLEAR2, W_CLEAR3, W_CLEAR4, W_TSPIN1, W_TSPIN2, W_TSPIN3, W_MINI1, W_MINI2,
 W_PC, W_B2B_CLEAR, W_COMBO, W_WASTED_T, W_ATTACK, W_WIDE_WELL, W_WIDE_COL, W_WIDE_W, W_DEATH,
 W_GARBAGE_CANCEL, W_WELL_COL0) = range(39)
N_WEIGHTS = W_WELL_COL0 + W
TOP_HALF = 10
TOP_QUARTER = 15


@njit(**JIT)
def _cell(b, x, y):
    if x < 0 or x >= W or y < 0:
        return True
    if y >= H:
        return False
    return (b[y] >> x) & 1 == 1


@njit(**JIT)
def tslots(b, hs):
    """Best T-slot on the board: (lines a T would clear there, 0 if none). Looks for T-spin double /
    single slots (a T pointing down into a notch under an overhang) and T-spin triple twists."""
    best = 0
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
    # T-spin triple twist: a vertical T in a 3-deep column with a notch on one side under an overhang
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
            if lines == 3 and lines > best:
                best = lines
    return best


@njit(**JIT)
def evaluate(b, w, t_avail, incoming):
    """Transient value of a position (higher is better)."""
    hs = np.zeros(W, np.int32)
    heights(b, hs)
    maxh = 0
    for x in range(W):
        if hs[x] > maxh:
            maxh = hs[x]
    v = 0.0
    v += w[W_HEIGHT] * maxh
    if maxh > TOP_HALF:
        v += w[W_TOP_HALF] * (maxh - TOP_HALF)
    if maxh > TOP_QUARTER:
        v += w[W_TOP_QUARTER] * (maxh - TOP_QUARTER)
    eff = maxh + incoming
    if eff > TOP_HALF:
        v += w[W_JEOPARDY] * (eff - TOP_HALF) * (eff - TOP_HALF)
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
        ts = tslots(b, hs)
        if ts == 1:
            v += w[W_TSLOT1]
        elif ts == 2:
            v += w[W_TSLOT2]
        elif ts == 3:
            v += w[W_TSLOT3]
    # a wide well (combo style): rows from the bottom where everything outside the well is filled
    ww = int(w[W_WIDE_W])
    if ww > 0 and w[W_WIDE_WELL] != 0.0:
        c0 = int(w[W_WIDE_COL])
        inside = 0
        for k in range(ww):
            inside |= 1 << (c0 + k)
        outside = FULL & ~inside
        rows = 0
        for y in range(H):
            if (b[y] & outside) == outside:
                rows += 1
            else:
                break
        v += w[W_WIDE_WELL] * min(rows, 16)
    return v


@njit(**JIT)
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
    if piece == T and spin == TS_NONE:
        r += w[W_WASTED_T]
    return r


@njit(**JIT)
def beam_search(board, pieces, npieces, hold0, can_hold, b2b0, combo0, incoming, ghole, params, w, width,
                depth, use_hold, minis, noise, seed,
                first_x, first_y, first_r, first_s, first_h, first_val, first_n, plan, result):
    """Beam search over the known pieces. pieces[0] is the current piece, pieces[1:] the queue.
    incoming: ready garbage lines that rise after the first placement unless cancelled (hole column
    ghole). Fills the first-move arrays (every legal first move with the best value found under it),
    plan[depth, 5] (the best line: hold, x, y, rot, spin) and result = [best first-move index,
    depth reached, lines of the best first move, spin, attack, pc]."""
    np.random.seed(seed)
    maxc = width * 2 * MAX_PLACEMENTS
    # node storage (two layers)
    cb = np.zeros((width, H), np.uint16)
    chold = np.zeros(width, np.int32)
    cb2b = np.zeros(width, np.int32)
    ccombo = np.zeros(width, np.int32)
    cq = np.zeros(width, np.int32)
    cacc = np.zeros(width, np.float64)
    cfirst = np.zeros(width, np.int32)
    cpath = np.zeros((width, 16, 5), np.int32)
    n_cur = 1
    cb[0, :] = board
    chold[0] = hold0
    cb2b[0] = b2b0
    ccombo[0] = combo0
    cq[0] = 0
    cacc[0] = 0.0
    cfirst[0] = -1
    # children (flat) - we keep only scores and parents, then rebuild the top ones
    kb = np.zeros((maxc, H), np.uint16)
    khold = np.zeros(maxc, np.int32)
    kb2b = np.zeros(maxc, np.int32)
    kcombo = np.zeros(maxc, np.int32)
    kq = np.zeros(maxc, np.int32)
    kacc = np.zeros(maxc, np.float64)
    kval = np.zeros(maxc, np.float64)
    kfirst = np.zeros(maxc, np.int32)
    kpar = np.zeros(maxc, np.int32)
    kmove = np.zeros((maxc, 5), np.int32)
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
    tmp = np.zeros(H, np.uint16)
    nfirst = 0
    dval = np.zeros(first_val.shape[0], np.float64)
    for i in range(first_val.shape[0]):
        first_val[i] = -1e18
    reached = 0
    for d in range(depth):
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
                    dead = False
                    # garbage due rises after the first placement, minus what this one cancels
                    if d == 0 and incoming > 0:
                        g = incoming - (att if lines > 0 else 0)
                        if g > 0:
                            if g < incoming:
                                rw += w[W_GARBAGE_CANCEL] * (incoming - g)
                            if add_garbage(tmp, min(g, 7), ghole):
                                dead = True
                        else:
                            rw += w[W_GARBAGE_CANCEL] * incoming
                    # lock out / block out for the next piece
                    if lines == 0:
                        low = H
                        for c in range(4):
                            cy = py[j] + CELLS[pp, pr[j], c, 1]
                            if cy < low:
                                low = cy
                        if low >= VIS:
                            dead = True
                    if not dead and nq < npieces:
                        if not spawn_state(tmp, pieces[nq], sp):
                            dead = True
                    acc = cacc[ni] + rw
                    val = acc + evaluate(tmp, w, tav, incoming if d == 0 else 0)
                    if noise > 0:
                        val += np.random.normal() * noise
                    if dead:
                        val += w[W_DEATH]
                    kb[nk, :] = tmp
                    khold[nk] = nh
                    kb2b[nk] = nb2b
                    kcombo[nk] = ncombo
                    kq[nk] = nq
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
        # keep the best `width` children (dead ones only if nothing else is left)
        order = np.argsort(-kval[:nk])
        keep = min(width, nk)
        newpath = np.zeros((keep, 16, 5), np.int32)
        for t in range(keep):
            c = order[t]
            par = kpar[c]
            for dd in range(min(d, 15)):
                for e in range(5):
                    newpath[t, dd, e] = cpath[par, dd, e]
            if d < 16:
                for e in range(5):
                    newpath[t, d, e] = kmove[c, e]
            cb[t, :] = kb[c]
            chold[t] = khold[c]
            cb2b[t] = kb2b[c]
            ccombo[t] = kcombo[c]
            cq[t] = kq[c]
            cacc[t] = kacc[c]
            cfirst[t] = kfirst[c]
        for t in range(keep):
            for dd in range(16):
                for e in range(5):
                    cpath[t, dd, e] = newpath[t, dd, e]
        n_cur = keep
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
