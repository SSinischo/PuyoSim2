"""Compiled search primitives: chain potential, board evaluation, root analysis and beam search.

Everything here simulates moves with the rules kernel in ``chainbot.core``; nothing is approximated.
"""
from __future__ import annotations

import numpy as np

from ..core import (njit, JIT, get_heights, place, resolve, resolve_fast, group_size_at, legal_moves)
from ..rules import W, H, VIS, GARBAGE, MOVE_X, MOVE_ROT, GROUP_BONUS
from .bits import (U, U0, U1, U16, U32, U48, VLO, VHI, NW, popc, from_board, to_board, bit_heights, neighbours, chain,
                   put_pair, put_garbage, pops_colour, field_hash)
from .forms import F_T, F_CELLS, F_N, F_W, F_KIND, N_KINDS

N_WTS = 37
N_POT = 8          # length of the potential/evaluation output vector
MAX_DEPTH = 24
# value of a line that the incoming garbage buries (spawn cell filled): far below any real board,
# but finite, so averaging over sampled futures says how often a move dies
DEAD_VAL = -60000.0


def default_weights() -> np.ndarray:
    w = np.zeros(N_WTS, dtype=np.float64)
    w[0] = 1.0     # chain potential score
    w[1] = 0.80    # potential that still needs 2 blobs
    w[2] = 150.0   # per link of the potential chain
    w[3] = 14.0    # same-colour neighbours
    w[4] = 14.0    # bumpiness
    w[5] = 1200.0  # spawn column height above 7 (squared)
    w[6] = 30.0    # garbage on the board
    w[7] = 120.0   # any column above 10
    w[8] = 25.0    # deep wells
    w[9] = 5.0     # edges higher than the centre
    w[10] = 0.0    # score banked by small pops (<= 0 penalises unproductive 1-chain pops while building)
    w[11] = 1.0    # how far the potential is judged by what the unseen pairs can fire before the board fills
    w[12] = 0.0    # latent links: blobs that fall next to their own colour (stairs, sandwich)
    w[13] = 30.0   # corner form (GTR), per matched template cell
    w[14] = 0.15   # decision layer: exact expected chain with the first unseen pair
    w[15] = 1.0    # decision layer: judge fire-readiness by what the coming pairs can really fire
    w[16] = 4.0    # cells kept in reserve when counting the room left for more pairs
    w[17] = 3000.0 # potential above this many points counts logarithmically (0 = off)
    w[18] = 1.0    # decision layer: a sampled future counts the chain it manages to fire
    w[19] = 0.0    # stairs and sandwich templates, per matched cell
    w[20] = 0.0    # blob count at which the form bonus has faded out (0 = never)
    w[21] = 1.0    # decision layer: check a kill against what the opponent can build while it resolves
    w[22] = 1.0    # decision layer: safety factor on the opponent's expected answer
    w[23] = 1.0    # decision layer: under attack, wait only while the sampled futures promise more
    w[24] = 250.0  # per blob the potential chain pops beyond four per link (fat links, double pops)
    w[25] = 0.0    # value of a line that clears the whole field (all clear), in points; 0 = not sought
    w[26] = 0.0    # opener: value per matched cell of the chosen opener (forms.OPENERS); 0 = none
    w[27] = -1.0   # opener: which one (index into forms.OPENERS)
    w[28] = 36.0   # opener: blob count at which its bonus has faded out (it is an opening)
    # building terms found by simulation (tools/tune_puyo.py); 0 (350 for w[35]) = the earlier evaluation
    w[29] = 0.0    # per group of three
    w[30] = 0.0    # per row the potential chain's trigger lies above the floor
    w[31] = 0.0    # per row (+2) a split pair falls: a split costs time
    w[32] = 0.0    # decision layer: how far a chain fired in a sampled future counts logarithmically
    w[33] = 0.0    # the best chain another colour would trigger (logarithmic, like w[17])
    w[34] = 0.0    # per row the columns stray from a shallow bowl
    w[35] = 350.0  # cost of an unproductive single pop while building
    w[36] = 0.0    # per blob the potential chain leaves on the field
    return w


# The building weights Hard and the stronger levels use, found by simulation (tools/tune_puyo.py)
TUNED = {
    1: 1.0, 2: 230.0, 3: 77.0, 4: 2.7, 5: 89.2, 7: 226.0, 8: 193.0, 9: 23.8, 13: 20.1, 14: 0.284,
    16: 0.0, 17: 1080.0, 24: 65.1, 29: 138.0, 30: 170.0, 31: 35.6, 34: 33.0, 35: 708.0, 36: -11.4,
}


def tuned_weights() -> np.ndarray:
    w = default_weights()
    for i, v in TUNED.items():
        w[i] = v
    return w


def classic_weights() -> np.ndarray:
    """The evaluation before forms and unseen-pair reasoning were added (kept for comparison)."""
    w = default_weights()
    w[4] = 9.0
    w[5] = 45.0
    w[11:] = 0.0
    w[35] = 350.0      # was a constant then
    return w


@njit(**JIT)
def potential(b, hs, ncolors, max_extra, grp, wb, mark, fall, info, out):
    """Biggest chain that 1..max_extra blobs of one colour dropped in one reachable column would start.

    out[0]=score, out[1]=chain length, out[2]=blobs needed, out[3]=column, out[4]=colour. Returns the
    score discounted by the number of blobs still missing.
    """
    pc = np.zeros(16, dtype=np.int32)
    return potential_by_colour(b, hs, ncolors, max_extra, grp, wb, mark, fall, info, out, pc)


@njit(**JIT)
def potential_by_colour(b, hs, ncolors, max_extra, grp, wb, mark, fall, info, out, pc):
    """potential() that also reports, per colour, what one blob (pc[c]) or two blobs (pc[8 + c]) of
    that colour would fire. A random pair can only fire the chains whose colour it contains."""
    best_v = 0.0
    best_pop = 0
    for i in range(5):
        out[i] = 0
    for i in range(16):
        pc[i] = 0
    info[3] = 0
    lo = 2
    while lo > 0 and hs[lo - 1] <= 11:
        lo -= 1
    hi = 2
    while hi < W - 1 and hs[hi + 1] <= 11:
        hi += 1
    if hs[2] > 11:
        return 0.0
    for x in range(lo, hi + 1):
        h = hs[x]
        if h >= VIS:
            continue
        # Only colours touching (x, h)..(x, h+max_extra-1) can form a group of 4 when max_extra <= 3.
        adj0 = 0
        if h > 0:
            c0 = b[x, h - 1]
            if c0 > 0 and c0 < GARBAGE:
                adj0 |= 1 << c0
        if x > 0:
            c0 = b[x - 1, h]
            if c0 > 0 and c0 < GARBAGE:
                adj0 |= 1 << c0
        if x < W - 1:
            c0 = b[x + 1, h]
            if c0 > 0 and c0 < GARBAGE:
                adj0 |= 1 << c0
        adj1 = 0
        if max_extra >= 2 and h + 1 < VIS:
            if x > 0:
                c0 = b[x - 1, h + 1]
                if c0 > 0 and c0 < GARBAGE:
                    adj1 |= 1 << c0
            if x < W - 1:
                c0 = b[x + 1, h + 1]
                if c0 > 0 and c0 < GARBAGE:
                    adj1 |= 1 << c0
        adj2 = 0
        if max_extra >= 3 and h + 2 < VIS:
            if x > 0:
                c0 = b[x - 1, h + 2]
                if c0 > 0 and c0 < GARBAGE:
                    adj2 |= 1 << c0
            if x < W - 1:
                c0 = b[x + 1, h + 2]
                if c0 > 0 and c0 < GARBAGE:
                    adj2 |= 1 << c0
        adj_all = adj0 | adj1 | adj2
        if adj_all == 0 and max_extra < 4:
            continue
        for c in range(1, ncolors + 1):
            bit = 1 << c
            if max_extra < 4 and (adj_all & bit) == 0:
                continue
            placed = 0
            for k in range(1, max_extra + 1):
                if h + k > VIS:
                    break
                b[x, h + k - 1] = c
                placed = k
                if k == 1 and (adj0 & bit) == 0:
                    continue
                if k == 2 and ((adj0 | adj1) & bit) == 0:
                    continue
                n = group_size_at(b, x, h, grp)
                if n >= 4:
                    # Link 1 pops grp[0..n-1] directly (avoids a full-board find_pops scan on every probe)
                    for xx in range(W):
                        for yy in range(H):
                            wb[xx, yy] = b[xx, yy]
                    dirty = 0
                    for j in range(n):
                        g = grp[j]
                        gx = g >> 4
                        gy = g & 15
                        wb[gx, gy] = 0
                        dirty |= 1 << gx
                    for j in range(n):
                        g = grp[j]
                        gx = g >> 4
                        gy = g & 15
                        if gx > 0 and wb[gx - 1, gy] == GARBAGE:
                            wb[gx - 1, gy] = 0
                            dirty |= 1 << (gx - 1)
                        if gx < W - 1 and wb[gx + 1, gy] == GARBAGE:
                            wb[gx + 1, gy] = 0
                            dirty |= 1 << (gx + 1)
                        if gy > 0 and wb[gx, gy - 1] == GARBAGE:
                            wb[gx, gy - 1] = 0
                        if gy < VIS - 1 and wb[gx, gy + 1] == GARBAGE:
                            wb[gx, gy + 1] = 0
                    moved = False
                    for xx in range(W):
                        if (dirty & (1 << xx)) == 0:
                            continue
                        ww = 0
                        for yy in range(H):
                            cc = wb[xx, yy]
                            if cc != 0:
                                if ww != yy:
                                    wb[xx, ww] = cc
                                    wb[xx, yy] = 0
                                    moved = True
                                ww += 1
                    gb = GROUP_BONUS[n if n < 11 else 11]
                    s1 = 10 * n * (gb if gb > 1 else 1)
                    if moved:
                        s2 = resolve_fast(wb, mark, grp, info, 1)
                        s = s1 + s2
                        ch = info[0]
                        pop = n + info[1]
                    else:
                        s = s1
                        ch = 1
                        pop = n
                    if k <= 2 and s > pc[(k - 1) * 8 + c]:
                        pc[(k - 1) * 8 + c] = s
                    v = s * (1.0 if k == 1 else (0.8 if k == 2 else 0.6))
                    if v > best_v:
                        best_v = v
                        best_pop = pop
                        out[0] = s
                        out[1] = ch
                        out[2] = k
                        out[3] = x
                        out[4] = c
                    break
            for k in range(placed):
                b[x, h + k] = 0
    info[3] = best_pop                         # blobs the best chain pops (4 per link is efficient)
    return best_v


_EXP_MAX_K = 24
_EXP_RHO = np.zeros((6, _EXP_MAX_K + 1), dtype=np.float64)
_EXP_W = np.zeros((6, _EXP_MAX_K + 1, 6), dtype=np.float64)
for _n in range(1, 6):
    for _k in range(1, _EXP_MAX_K + 1):
        _miss = ((_n - 1.0) / _n) ** _k
        _p1 = 1.0 - _miss
        _p2 = _p1 - _k * (1.0 / _n) * ((_n - 1.0) / _n) ** (_k - 1.0)
        _EXP_RHO[_n, _k] = _p2 / _p1 if _p2 > 0.0 else 0.0
        _prev = 1.0
        for _i in range(_n):
            _q = ((_n - _i - 1.0) / _n) ** _k
            _EXP_W[_n, _k, _i] = _prev - _q
            _prev = _q


@njit(**JIT)
def _expected_fire_s(pc, ncolors, w2, k, vals):
    n = ncolors
    ki = int(k)
    use_tbl = 1 <= n <= 5 and 1 <= ki <= _EXP_MAX_K and k == float(ki)
    if use_tbl:
        rho = _EXP_RHO[n, ki]
    else:
        miss = ((n - 1.0) / n) ** k
        p1 = 1.0 - miss
        p2 = p1 - k * (1.0 / n) * ((n - 1.0) / n) ** (k - 1.0)
        rho = p2 / p1 if p2 > 0.0 else 0.0
    for c in range(1, n + 1):
        v1 = float(pc[c])
        v2 = w2 * rho * pc[8 + c]
        vals[c - 1] = v1 if v1 > v2 else v2
    for i in range(1, n):                      # insertion sort, descending
        v = vals[i]
        j = i - 1
        while j >= 0 and vals[j] < v:
            vals[j + 1] = vals[j]
            j -= 1
        vals[j + 1] = v
    e = 0.0
    if use_tbl:
        for i in range(n):
            e += vals[i] * _EXP_W[n, ki, i]
    else:
        prev = 1.0
        for i in range(n):
            q = ((n - i - 1.0) / n) ** k
            e += vals[i] * (prev - q)
            prev = q
    return e


@njit(**JIT)
def expected_fire(pc, ncolors, w2, k):
    """Expected value of the best chain that k random blobs (the unseen pairs still to come before
    the board is full) have the colour for."""
    vals = np.zeros(8)
    return _expected_fire_s(pc, ncolors, w2, k, vals)


@njit(**JIT)
def latent_links(b, hs):
    """Chain links that are built but not yet connected: a blob resting on a short run of another
    colour that would land beside or on its own colour once that run pops. This is what stairs and
    sandwiches are made of. Each link counts 1.0 when the joined group reaches four, less otherwise."""
    tot = 0.0
    for x in range(W):
        h = hs[x] if hs[x] < VIS else VIS
        for y in range(1, h):
            k = b[x, y]
            a = b[x, y - 1]
            if k == a or k == GARBAGE or a == GARBAGE:
                continue
            ys = y - 1
            while ys > 0 and b[x, ys - 1] == a:
                ys -= 1
            if y - ys > 3:
                continue
            ku = 1
            while y + ku < h and b[x, y + ku] == k:
                ku += 1
            n = 0
            yy = ys - 1
            while yy >= 0 and b[x, yy] == k:      # lands on its own colour: sandwich
                n += 1
                yy -= 1
            top = y if y < ys + ku else ys + ku
            for dx in range(-1, 2, 2):            # lands beside its own colour: stairs
                nx = x + dx
                if nx < 0 or nx >= W:
                    continue
                for yy in range(ys, top):
                    if b[nx, yy] == k:
                        lo = yy
                        while lo > 0 and b[nx, lo - 1] == k:
                            lo -= 1
                        hi = yy
                        while hi + 1 < VIS and b[nx, hi + 1] == k:
                            hi += 1
                        n += hi - lo + 1
                        break
            if n == 0:
                continue
            size = ku + n
            v = 1.0 if size >= 4 else (0.6 if size == 3 else 0.3)
            na = y - ys                          # the run that has to pop first
            for dx in range(-1, 2, 2):
                nx = x + dx
                if nx >= 0 and nx < W:
                    for yy in range(ys, y):
                        if b[nx, yy] == a:
                            na += 1
            if na < 2:
                v *= 0.7
            tot += v
    return tot


@njit(**JIT)
def _form_score_s(b, out, lc):
    for k in range(out.shape[0]):
        out[k] = 0.0
    for t in range(F_T):
        if F_KIND[t] >= out.shape[0]:              # openers follow FORMS; stop early when not requested
            if out.shape[0] <= 2 and F_KIND[t] >= 2:
                break
            continue
        n = F_N[t]
        for i in range(8):
            lc[i] = 0
        filled = 0
        ok = True
        for i in range(n):
            c = b[F_CELLS[t, i, 0], F_CELLS[t, i, 1]]
            if c == 0:
                continue
            if c == GARBAGE:
                ok = False
                break
            letter = F_CELLS[t, i, 2]
            if lc[letter] == 0:
                for j in range(8):
                    if lc[j] == c:
                        ok = False
                if not ok:
                    break
                lc[letter] = c
            elif lc[letter] != c:
                ok = False
                break
            filled += 1
        if ok and filled > 1:
            if F_KIND[t] >= 2:
                s = F_W[t] * filled               # openers: every right cell counts, from the first ones
            else:
                s = F_W[t] * filled * filled / n
            if s > out[F_KIND[t]]:
                out[F_KIND[t]] = s


@njit(**JIT)
def form_score(b, out):
    """Best match among the known form templates, per family: out[0] for the corner forms (GTR),
    out[1] for stairs and sandwiches, out[2 + k] for opener k. A match scores weight * filled^2 / cells,
    0 if contradicted."""
    lc = np.zeros(8, dtype=np.int8)
    _form_score_s(b, out, lc)


@njit(**JIT)
def all_clear_reach(b, hs, ncolors, grp, wb, mark, fall, info):
    """1.0 if one blob of some colour dropped in some column would set off pops that clear the
    whole field, 0.6 if two blobs would, 0 otherwise (an all clear within reach)."""
    best = 0.0
    for x in range(W):
        h = hs[x]
        if h >= VIS - 1:
            continue
        for c in range(1, ncolors + 1):
            for k in range(1, 3):
                for j in range(k):
                    b[x, h + j] = c
                n = group_size_at(b, x, h, grp)
                if n >= 4:
                    for xx in range(W):
                        for yy in range(H):
                            wb[xx, yy] = b[xx, yy]
                    resolve_fast(wb, mark, grp, info, 0)
                    empty = True
                    for xx in range(W):
                        if wb[xx, 0] != 0:
                            empty = False
                            break
                    if empty:
                        v = 1.0 if k == 1 else 0.6
                        if v > best:
                            best = v
                for j in range(k):
                    b[x, h + j] = 0
                if n >= 4:
                    break
    return best


# ----------------------------------------------------------------------------- the same on bitboards
# Form templates as cell masks: F_MASK[t, letter, word], F_ALL[t, word], F_LET[t] letters
F_MASK = np.zeros((F_T, 8, 2), dtype=np.uint64)
F_ALL = np.zeros((F_T, 2), dtype=np.uint64)
F_LET = np.zeros(F_T, dtype=np.int32)
for _t in range(F_T):
    for _i in range(int(F_N[_t])):
        _x, _y, _l = (int(v) for v in F_CELLS[_t, _i])
        _bit = np.uint64(1 << ((_x & 3) * 16 + _y))
        F_MASK[_t, _l, _x >> 2] |= _bit
        F_ALL[_t, _x >> 2] |= _bit
        F_LET[_t] = max(F_LET[_t], _l + 1)


@njit(**JIT)
def _forms_bits(b, nc, k0, k1, op):
    """(corner form, stairs / sandwich, opener op) template scores; families not asked for give 0."""
    r0 = 0.0
    r1 = 0.0
    r2 = 0.0
    for t in range(F_T):
        kind = F_KIND[t]
        if kind == 0:
            if not k0:
                continue
        elif kind == 1:
            if not k1:
                continue
        elif kind != 2 + op:
            continue
        ma = F_ALL[t, 0]
        mb = F_ALL[t, 1]
        if ((b[0] & ma) | (b[1] & mb)) != U0:
            continue
        ok = True
        used = 0
        filled = 0
        for l in range(F_LET[t]):
            la = F_MASK[t, l, 0]
            lb = F_MASK[t, l, 1]
            col = 0
            for c in range(1, nc + 1):
                n = popc(b[2 * c] & la) + popc(b[2 * c + 1] & lb)
                if n > 0:
                    if col != 0 or (used >> c) & 1:
                        ok = False
                        break
                    col = c
                    filled += n
            if not ok:
                break
            if col:
                used |= 1 << col
        if ok and filled > 1:
            if kind >= 2:
                s = F_W[t] * filled                   # openers: every right cell counts, from the first ones
                if s > r2:
                    r2 = s
            else:
                s = F_W[t] * filled * filled / F_N[t]
                if kind == 0:
                    if s > r0:
                        r0 = s
                elif s > r1:
                    r1 = s
    return r0, r1, r2


@njit(**JIT)
def _potential_bits(b, hs, nc, tmp, out, pc):
    """potential_by_colour(max_extra=2) on a bitboard. Returns (discounted score, blobs popped)."""
    best_v = 0.0
    best_pop = 0
    for i in range(5):
        out[i] = 0
    for i in range(16):
        pc[i] = 0
    if hs[2] > 11:
        return 0.0, 0
    lo = 2
    while lo > 0 and hs[lo - 1] <= 11:
        lo -= 1
    hi = 2
    while hi < W - 1 and hs[hi + 1] <= 11:
        hi += 1
    nw = 2 * nc + 2
    for x in range(lo, hi + 1):
        h = hs[x]
        if h >= VIS:
            continue
        a0 = U0
        b0 = U0
        bit = U1 << U((x & 3) * 16 + h)
        if x < 4:
            a0 = bit
        else:
            b0 = bit
        two = h + 1 < VIS
        a2 = a0
        b2 = b0
        if two:
            a2 = a0 | (a0 << U1)
            b2 = b0 | (b0 << U1)
        n1a, n1b = neighbours(a0, b0)
        n2a, n2b = neighbours(a2, b2)
        for c in range(1, nc + 1):
            va = b[2 * c] & VLO
            vb = b[2 * c + 1] & VHI
            if (((n1a | n2a) & va) | ((n1b | n2b) & vb)) == U0:
                continue
            k = 0
            if ((n1a & va) | (n1b & vb)) != U0:
                sa = a0 | (n1a & va)
                sb = b0 | (n1b & vb)
                na, nb = neighbours(sa, sb)
                sa |= na & va
                sb |= nb & vb
                if popc(sa) + popc(sb) < 4:
                    na, nb = neighbours(sa, sb)
                    sa |= na & va
                    sb |= nb & vb
                if popc(sa) + popc(sb) >= 4:
                    k = 1
            if k == 0 and two:
                sa = a2 | (n2a & va)
                sb = b2 | (n2b & vb)
                if popc(sa) + popc(sb) < 4:
                    na, nb = neighbours(sa, sb)
                    sa |= na & va
                    sb |= nb & vb
                if popc(sa) + popc(sb) >= 4:
                    k = 2
            if k == 0:
                continue
            for i in range(nw):
                tmp[i] = b[i]
            if k == 1:
                tmp[2 * c] |= a0
                tmp[2 * c + 1] |= b0
            else:
                tmp[2 * c] |= a2
                tmp[2 * c + 1] |= b2
            s, ch, pop = chain(tmp, nc, 0)
            if s > pc[(k - 1) * 8 + c]:
                pc[(k - 1) * 8 + c] = s
            v = s * (1.0 if k == 1 else 0.8)
            if v > best_v:
                best_v = v
                best_pop = pop
                out[0] = s
                out[1] = ch
                out[2] = k
                out[3] = x
                out[4] = c
    return best_v, best_pop


@njit(**JIT)
def _all_clear_bits(b, hs, nc, tmp):
    """all_clear_reach on a bitboard."""
    best = 0.0
    for x in range(W):
        h = hs[x]
        if h >= VIS - 1:
            continue
        w = x >> 2
        bit = U1 << U((x & 3) * 16 + h)
        for c in range(1, nc + 1):
            for k in range(1, 3):
                for i in range(NW):
                    tmp[i] = b[i]
                tmp[2 * c + w] |= bit if k == 1 else (bit | (bit << U1))
                s, ch, pop = chain(tmp, nc, 0)
                if ch == 0:
                    continue
                left = U0
                for i in range(2 * nc + 2):
                    left |= tmp[i]
                if left == U0:
                    v = 1.0 if k == 1 else 0.6
                    if v > best:
                        best = v
                break
    return best


@njit(**JIT)
def _eval_bits(b, hs, wts, ncolors, tmp, pot, pc, vals):
    """Static value of a settled field, in score points (see evaluate)."""
    best_v, best_pop = _potential_bits(b, hs, ncolors, tmp, pot, pc)
    # blobs the potential chain pops beyond four per link: fat links and double pops spend blobs
    # that could have been further links
    waste = best_pop - 4 * pot[1]
    if waste < 0:
        waste = 0
    main = pot[0] * (1.0 if pot[2] <= 1 else wts[1])
    pot[6] = 0
    pot[7] = 0
    if wts[11] > 0.0 and pot[0] > 0:
        # How many more pairs fit before the board is full decides how much a trigger that waits
        # for particular colours is worth: with room to spare the right pair will come, on a full
        # board only chains that many random pairs can start are safe.
        free = 0
        x = 2
        while x >= 0 and hs[x] <= 11:
            free += 11 - hs[x]
            x -= 1
        x = 3
        while x < W and hs[x] <= 11:
            free += 11 - hs[x]
            x += 1
        k = free - wts[16]
        if k < 1.0:
            k = 1.0
        if k < 24.0:
            e = _expected_fire_s(pc, ncolors, wts[1], k, vals)
            main = (1.0 - wts[11]) * main + wts[11] * e
    pot[5] = int(main)
    if wts[17] > 0.0 and main > wts[17]:
        main = wts[17] * (1.0 + np.log(main / wts[17]))
    v = wts[0] * main + wts[2] * pot[1] - wts[24] * waste
    blobs = 0
    for x in range(W):
        blobs += hs[x]
    if pot[1] > 0:
        if wts[30] != 0.0:
            v += wts[30] * hs[pot[3]]
        if wts[36] != 0.0:
            v -= wts[36] * (blobs - popc(b[0]) - popc(b[1]) + pot[2] - best_pop)
        if wts[33] != 0.0:
            s2 = 0.0
            for c in range(1, ncolors + 1):
                if c != pot[4]:
                    e = pc[c] if pc[c] > wts[1] * pc[8 + c] else wts[1] * pc[8 + c]
                    if e > s2:
                        s2 = e
            if wts[17] > 0.0 and s2 > wts[17]:
                s2 = wts[17] * (1.0 + np.log(s2 / wts[17]))
            v += wts[33] * s2
    if wts[25] > 0.0 and 0 < blobs <= 24:
        # a small field that one trigger would clear completely: an all clear within reach
        v += 0.5 * wts[25] * _all_clear_bits(b, hs, ncolors, tmp)
    if wts[12] > 0.0:
        ib = np.empty((W, H), dtype=np.int8)
        to_board(b, ib)
        ll = latent_links(ib, hs)
        pot[6] = int(ll * 100)
        v += wts[12] * ll
    ofade = 0.0
    if wts[26] > 0.0 and wts[27] >= 0.0:
        ofade = 1.0 - blobs / wts[28] if wts[28] > 0.0 else 1.0
    if wts[13] > 0.0 or wts[19] > 0.0 or ofade > 0.0:
        # templates of a family are scored only while its weight is on (they cost time)
        f0, f1, f2 = _forms_bits(b, ncolors, wts[13] > 0.0, wts[19] > 0.0, int(wts[27]) if ofade > 0.0 else -9)
        fs = wts[13] * f0 + wts[19] * f1
        if ofade > 0.0:
            fs += wts[26] * f2 * ofade
        if wts[20] > 0.0:                      # forms matter most while the board is young
            fade = 1.0 - blobs / wts[20]
            fs = fs * fade if fade > 0.0 else 0.0
        pot[7] = int(f0 * 100 + f1 * 100)
        v += fs
    links = 0
    trip = 0
    for c in range(1, ncolors + 1):
        va = b[2 * c] & VLO
        vb = b[2 * c + 1] & VHI
        ua = va & (va << U1)
        ub = vb & (vb << U1)
        ra = va & (va << U16)
        rb = vb & ((vb << U16) | (va >> U48))
        links += popc(ua) + popc(ub) + popc(ra) + popc(rb)
        if wts[29] != 0.0:
            # a cell with two neighbours is the middle of a group of three (no larger group is standing)
            da = va & (va >> U1)
            db = vb & (vb >> U1)
            la = va & ((va >> U16) | (vb << U48))
            lb = vb & (vb >> U16)
            trip += (popc((ua & da) | (ra & la) | ((ua | da) & (ra | la)))
                     + popc((ub & db) | (rb & lb) | ((ub | db) & (rb | lb))))
    v += wts[29] * trip
    garb = popc(b[0] & VLO) + popc(b[1] & VHI)
    v += wts[3] * links - wts[6] * garb
    bump = 0
    mx = 0
    for x in range(W):
        if hs[x] > mx:
            mx = hs[x]
        if x < W - 1:
            bump += abs(hs[x] - hs[x + 1])
    v -= wts[4] * bump
    d = hs[2] - 7
    if d > 0:
        v -= wts[5] * d * d
    if mx > 10:
        v -= wts[7] * (mx - 10)
    for x in range(W):
        left = hs[x - 1] if x > 0 else 99
        right = hs[x + 1] if x < W - 1 else 99
        dep = min(left, right) - hs[x]
        if dep > 2:
            v -= wts[8] * (dep - 2)
    v += wts[9] * ((hs[0] + hs[5]) - (hs[2] + hs[3]))
    if wts[34] != 0.0:
        avg = blobs / 6.0
        v -= wts[34] * (abs(hs[0] - avg - 1.0) + abs(hs[1] - avg) + abs(hs[2] - avg + 1.0)
                        + abs(hs[3] - avg + 1.0) + abs(hs[4] - avg) + abs(hs[5] - avg - 1.0))
    return v


@njit(**JIT)
def evaluate(b, hs, wts, ncolors, grp, wb, mark, fall, info, pot):
    """Static value of a settled board, in score points.

    pot (length N_POT) receives the potential() output, then pot[5] = the potential after the
    unseen-pair discount, pot[6] = latent links x100, pot[7] = form score x100.
    """
    p = np.empty(NW, dtype=np.uint64)
    tmp = np.empty(NW, dtype=np.uint64)
    pc = np.zeros(16, dtype=np.int32)
    vals = np.zeros(8)
    from_board(b, p)
    return _eval_bits(p, hs, wts, ncolors, tmp, pot, pc, vals)


@njit(**JIT)
def root_moves(board, ca, cc, wts, ncolors, r_legal, r_score, r_chain, r_eval, r_pot, r_flags, r_boards):
    """Exact result of each placement of the current pair.

    r_pot[m] = (potential score, potential chain, blobs needed) after the move;
    r_flags[m] bit0 = the move tops out, bit1 = all clear. r_boards[m] is the resulting board.
    """
    hs0 = np.zeros(W, dtype=np.int32)
    hs = np.zeros(W, dtype=np.int32)
    grp = np.empty(W * H, dtype=np.int16)
    wb = np.empty((W, H), dtype=np.int8)
    mark = np.zeros((W, H), dtype=np.int8)
    fall = np.zeros((W, H), dtype=np.int8)
    info = np.zeros(4, dtype=np.int32)
    pot = np.zeros(N_POT, dtype=np.int32)
    get_heights(board, hs0)
    n = legal_moves(hs0, ca == cc, r_legal)
    for m in range(22):
        r_score[m] = 0
        r_chain[m] = 0
        r_eval[m] = -1e18
        r_flags[m] = 0
        r_pot[m, 0] = 0
        r_pot[m, 1] = 0
        r_pot[m, 2] = 0
        if r_legal[m] == 0:
            continue
        cb = r_boards[m]
        for x in range(W):
            hs[x] = hs0[x]
            for y in range(H):
                cb[x, y] = board[x, y]
        place(cb, hs, MOVE_X[m], MOVE_ROT[m], ca, cc)
        s = resolve(cb, mark, fall, info, 0)
        r_score[m] = s
        r_chain[m] = info[0]
        if info[2] == 1:
            r_flags[m] |= 2
        if cb[2, 11] != 0:
            r_flags[m] |= 1
        get_heights(cb, hs)
        r_eval[m] = evaluate(cb, hs, wts, ncolors, grp, wb, mark, fall, info, pot)
        r_pot[m, 0] = pot[0]
        r_pot[m, 1] = pot[1]
        r_pot[m, 2] = pot[2]
    return n


@njit(**JIT)
def _beam_steps(cur, cur_first, cur_acc, cur_acb, cur_path, n_cur,
                pairs, start_d, end_d, width, wts, ncolors,
                out_val, out_pot, out_path, out_fire, out_fchain, out_fdepth, out_fpath,
                gdrop, gperm, save_frontier,
                f_boards, f_first, f_acc, f_acb, f_path):
    """Run beam expansion from ply start_d up to end_d (exclusive), optionally exporting the frontier.
    Fields are bitboards (bits.py)."""
    ncand_max = width * 22
    nxt = np.empty((width, NW), dtype=np.uint64)
    nxt_first = np.zeros(width, dtype=np.int8)
    nxt_acc = np.zeros(width, dtype=np.int32)
    nxt_acb = np.zeros(width)
    cand_acb = np.empty(ncand_max)
    nxt_path = np.full((width, MAX_DEPTH), -1, dtype=np.int8)
    cand = np.empty((ncand_max, NW), dtype=np.uint64)
    cand_val = np.empty(ncand_max, dtype=np.float64)
    cand_par = np.empty(ncand_max, dtype=np.int32)
    cand_move = np.empty(ncand_max, dtype=np.int8)
    cand_acc = np.empty(ncand_max, dtype=np.int32)
    cand_pot = np.empty((ncand_max, 3), dtype=np.int32)
    cand_hash = np.empty(ncand_max, dtype=np.uint64)
    hsize = 64
    while hsize < width * 8:
        hsize *= 2
    table = np.zeros(hsize, dtype=np.uint64)
    ehsize = 128
    while ehsize < ncand_max * 2:
        ehsize *= 2
    e_hash = np.zeros(ehsize, dtype=np.uint64)
    e_idx = np.empty(ehsize, dtype=np.int32)
    ev_of = np.empty(ncand_max, dtype=np.float64)       # evaluation of each candidate before its path's extras
    hs0 = np.zeros(W, dtype=np.int32)
    hs = np.zeros(W, dtype=np.int32)
    legal = np.zeros(22, dtype=np.int8)
    tmp = np.empty(NW, dtype=np.uint64)
    pot = np.zeros(N_POT, dtype=np.int32)
    pc = np.zeros(16, dtype=np.int32)
    vals = np.zeros(8)

    expanded = 0
    if end_d > MAX_DEPTH:
        end_d = MAX_DEPTH
    in_beam = np.zeros(22, dtype=np.int8)
    for d in range(start_d, end_d):
        if n_cur == 0:
            break
        ca = int(pairs[d, 0])
        cc = int(pairs[d, 1])
        for fm in range(22):
            in_beam[fm] = 0
        if d > 0:
            for i in range(n_cur):
                in_beam[cur_first[i]] = 1
        for k in range(ehsize):
            e_hash[k] = U0
        n_cand = 0
        for i in range(n_cur):
            bit_heights(cur[i], ncolors, hs0)
            legal_moves(hs0, ca == cc, legal)
            pgarb = -1
            for m in range(22):
                if legal[m] == 0:
                    continue
                cb = cand[n_cand]
                for x in range(W):
                    hs[x] = hs0[x]
                for k in range(NW):
                    cb[k] = cur[i, k]
                put_pair(cb, hs, int(MOVE_X[m]), int(MOVE_ROT[m]), ca, cc)
                split = 0
                if wts[31] != 0.0 and (MOVE_ROT[m] & 1):
                    split = abs(hs0[MOVE_X[m]] - hs0[MOVE_X[m] + (1 if MOVE_ROT[m] == 1 else -1)])
                s = 0
                nch = 0
                if pops_colour(cb, ca) or (cc != ca and pops_colour(cb, cc)):
                    s, nch, popped = chain(cb, ncolors, 0)
                expanded += 1
                first = m if d == 0 else cur_first[i]
                if nch >= 2:
                    if s > out_fire[first]:
                        out_fire[first] = s
                        out_fchain[first] = nch
                        out_fdepth[first] = d
                        for k in range(d):
                            out_fpath[first, k] = cur_path[i, k]
                        out_fpath[first, d] = m
                        for k in range(d + 1, MAX_DEPTH):
                            out_fpath[first, k] = -1
                    continue
                if nch > 0:
                    bit_heights(cb, ncolors, hs)
                if hs[2] >= VIS:
                    continue
                cleared = False
                pop_pen = 0.0
                if nch > 0:
                    if wts[25] > 0.0:
                        cleared = True
                        for x in range(W):
                            if hs[x] != 0:
                                cleared = False
                    # penalise unproductive 1-chain pops that clear no garbage and do not all-clear
                    if wts[10] <= 0.0 and nch == 1 and not cleared and s <= 120:
                        if pgarb < 0:
                            pgarb = popc(cur[i, 0] & VLO) + popc(cur[i, 1] & VHI)
                        if popc(cb[0] & VLO) + popc(cb[1] & VHI) >= pgarb:
                            pop_pen = -wts[35]
                if split > 0:
                    pop_pen -= wts[31] * (split + 2)
                acc = cur_acc[i] + s
                dead = False
                if gdrop[d] > 0:
                    put_garbage(cb, hs, gdrop[d], gperm)
                    dead = hs[2] >= VIS
                if dead:
                    cand_val[n_cand] = DEAD_VAL
                    cand_hash[n_cand] = U0
                    pot[0] = 0
                    pot[1] = 0
                    pot[5] = 0
                else:
                    hv = field_hash(cb, ncolors)
                    cand_hash[n_cand] = hv
                    eslot = np.int64(hv & U(ehsize - 1))
                    hit = False
                    while e_hash[eslot] != U0:
                        if e_hash[eslot] == hv:
                            j = e_idx[eslot]
                            ev = ev_of[j]
                            pot[0] = cand_pot[j, 0]
                            pot[1] = cand_pot[j, 1]
                            pot[5] = cand_pot[j, 2]
                            hit = True
                            break
                        eslot = (eslot + 1) & (ehsize - 1)
                    if not hit:
                        ev = _eval_bits(cb, hs, wts, ncolors, tmp, pot, pc, vals)
                        e_hash[eslot] = hv
                        e_idx[eslot] = n_cand
                    ev_of[n_cand] = ev
                    cand_val[n_cand] = ev + wts[10] * acc
                acb = cur_acb[i] + (wts[25] if cleared else 0.0) + pop_pen
                if not dead:
                    cand_val[n_cand] += acb
                cand_acb[n_cand] = acb
                cand_par[n_cand] = i
                cand_move[n_cand] = m
                cand_acc[n_cand] = acc
                cand_pot[n_cand, 0] = pot[0]
                cand_pot[n_cand, 1] = pot[1]
                cand_pot[n_cand, 2] = pot[5]
                n_cand += 1
        if n_cand == 0:
            if d > 0:
                for fm in range(22):
                    if in_beam[fm] != 0:
                        out_val[fm] = DEAD_VAL
            n_cur = 0
            break
        order = np.argsort(-cand_val[:n_cand])
        for k in range(hsize):
            table[k] = U0
        seen = np.zeros(22, dtype=np.int8)
        worst_surv = 1e18
        n_new = 0
        for oi in range(n_cand):
            ci = order[oi]
            par = cand_par[ci]
            m = cand_move[ci]
            first = m if d == 0 else cur_first[par]
            if seen[first] == 0:
                # best continuation of this first move at this ply (candidates are sorted)
                seen[first] = 1
                out_val[first] = cand_val[ci]
                if cand_val[ci] < worst_surv:
                    worst_surv = cand_val[ci]
                out_pot[first, 0] = cand_pot[ci, 0]
                out_pot[first, 1] = cand_pot[ci, 1]
                out_pot[first, 2] = cand_pot[ci, 2]
                for k in range(d):
                    out_path[first, k] = cur_path[par, k]
                out_path[first, d] = m
            if n_new >= width or cand_val[ci] <= DEAD_VAL:
                continue
            hv = cand_hash[ci]
            slot = np.int64(hv & U(hsize - 1))
            dup = False
            while table[slot] != U0:
                if table[slot] == hv:
                    dup = True
                    break
                slot = (slot + 1) & (hsize - 1)
            if dup:
                continue
            table[slot] = hv
            for k in range(NW):
                nxt[n_new, k] = cand[ci, k]
            nxt_first[n_new] = first
            nxt_acc[n_new] = cand_acc[ci]
            nxt_acb[n_new] = cand_acb[ci]
            for k in range(d):
                nxt_path[n_new, k] = cur_path[par, k]
            nxt_path[n_new, d] = m
            n_new += 1
        if d > 0:
            for fm in range(22):
                if seen[fm] == 0:
                    if in_beam[fm] != 0:
                        # every continuation of this first move topped out or fired at ply d
                        out_val[fm] = DEAD_VAL
                    elif worst_surv < 1e17 and out_val[fm] > DEAD_VAL and out_val[fm] >= worst_surv:
                        # pruned at an earlier ply: never outrank a move that survived to ply d
                        out_val[fm] = worst_surv - 1.0
        cur, nxt = nxt, cur
        cur_first, nxt_first = nxt_first, cur_first
        cur_acc, nxt_acc = nxt_acc, cur_acc
        cur_acb, nxt_acb = nxt_acb, cur_acb
        cur_path, nxt_path = nxt_path, cur_path
        n_cur = n_new
    if save_frontier:
        for i in range(n_cur):
            for k in range(NW):
                f_boards[i, k] = cur[i, k]
            f_first[i] = cur_first[i]
            f_acc[i] = cur_acc[i]
            f_acb[i] = cur_acb[i]
            for k in range(MAX_DEPTH):
                f_path[i, k] = cur_path[i, k]
    return expanded, n_cur


@njit(**JIT)
def _clear_out(out_val, out_pot, out_path, out_fire, out_fchain, out_fdepth, out_fpath):
    for m in range(22):
        out_val[m] = -1e18
        out_fire[m] = 0
        out_fchain[m] = 0
        out_fdepth[m] = 0
        out_pot[m, 0] = 0
        out_pot[m, 1] = 0
        out_pot[m, 2] = 0
        for d in range(MAX_DEPTH):
            out_path[m, d] = -1
            out_fpath[m, d] = -1


@njit(**JIT)
def beam_search(board, pairs, depth, width, wts, ncolors,
                out_val, out_pot, out_path, out_fire, out_fchain, out_fdepth, out_fpath, gdrop, gperm):
    """Beam search over a pair sequence, reporting results per first move (0..21).

    A path ends when it fires a chain of 2+ (recorded in out_fire/out_fchain/out_fdepth/out_fpath,
    best score per first move); single pops are allowed and banked. For paths that keep building,
    out_val[m] is the best evaluation at the deepest ply reached, out_pot[m] its potential
    (score, chain, score after the unseen-pair discount) and out_path[m] the moves that lead there. Returns the number of boards expanded.

    gdrop[d] garbage falls after the placement of ply d on a path that has not fired (the partial
    row into the columns listed first in gperm), as in the engine: a chain fired before it lands
    offsets it, one fired later has to survive it. A line the garbage buries scores DEAD_VAL and
    is not expanded further.
    """
    cur = np.empty((width, NW), dtype=np.uint64)
    cur_first = np.zeros(width, dtype=np.int8)
    cur_acc = np.zeros(width, dtype=np.int32)
    cur_acb = np.zeros(width)
    cur_path = np.full((width, MAX_DEPTH), -1, dtype=np.int8)
    _clear_out(out_val, out_pot, out_path, out_fire, out_fchain, out_fdepth, out_fpath)
    from_board(board, cur[0])
    dummy_b = np.empty((1, NW), dtype=np.uint64)
    dummy_i8 = np.empty(1, dtype=np.int8)
    dummy_i32 = np.empty(1, dtype=np.int32)
    dummy_f64 = np.empty(1, dtype=np.float64)
    dummy_p = np.empty((1, MAX_DEPTH), dtype=np.int8)
    expanded, _ = _beam_steps(cur, cur_first, cur_acc, cur_acb, cur_path, 1,
                              pairs, 0, depth, width, wts, ncolors,
                              out_val, out_pot, out_path, out_fire, out_fchain, out_fdepth, out_fpath,
                              gdrop, gperm, False,
                              dummy_b, dummy_i8, dummy_i32, dummy_f64, dummy_p)
    return expanded


@njit(**JIT)
def beam_prefix(board, pairs, depth, width, wts, ncolors,
                out_val, out_pot, out_path, out_fire, out_fchain, out_fdepth, out_fpath,
                gdrop, gperm, f_boards, f_first, f_acc, f_acb, f_path):
    """Run beam_search for `depth` visible plies and export the frontier (bitboards) for beam_resume.
    Returns (expanded, n_frontier)."""
    cur = np.empty((width, NW), dtype=np.uint64)
    cur_first = np.zeros(width, dtype=np.int8)
    cur_acc = np.zeros(width, dtype=np.int32)
    cur_acb = np.zeros(width)
    cur_path = np.full((width, MAX_DEPTH), -1, dtype=np.int8)
    _clear_out(out_val, out_pot, out_path, out_fire, out_fchain, out_fdepth, out_fpath)
    from_board(board, cur[0])
    return _beam_steps(cur, cur_first, cur_acc, cur_acb, cur_path, 1,
                       pairs, 0, depth, width, wts, ncolors,
                       out_val, out_pot, out_path, out_fire, out_fchain, out_fdepth, out_fpath,
                       gdrop, gperm, True,
                       f_boards, f_first, f_acc, f_acb, f_path)


@njit(**JIT)
def beam_resume(f_boards, f_first, f_acc, f_acb, f_path, n_cur,
                p_val, p_pot, p_path, p_fire, p_fchain, p_fdepth, p_fpath,
                pairs, start_d, end_d, width, wts, ncolors,
                out_val, out_pot, out_path, out_fire, out_fchain, out_fdepth, out_fpath, gdrop, gperm):
    """Resume a beam search from a prefix frontier at ply start_d through end_d."""
    cur = np.empty((width, NW), dtype=np.uint64)
    cur_first = np.zeros(width, dtype=np.int8)
    cur_acc = np.zeros(width, dtype=np.int32)
    cur_acb = np.zeros(width)
    cur_path = np.full((width, MAX_DEPTH), -1, dtype=np.int8)
    for m in range(22):
        out_val[m] = p_val[m]
        out_fire[m] = p_fire[m]
        out_fchain[m] = p_fchain[m]
        out_fdepth[m] = p_fdepth[m]
        out_pot[m, 0] = p_pot[m, 0]
        out_pot[m, 1] = p_pot[m, 1]
        out_pot[m, 2] = p_pot[m, 2]
        for d in range(MAX_DEPTH):
            out_path[m, d] = p_path[m, d]
            out_fpath[m, d] = p_fpath[m, d]
    if n_cur > width:
        n_cur = width
    for i in range(n_cur):
        for k in range(NW):
            cur[i, k] = f_boards[i, k]
        cur_first[i] = f_first[i]
        cur_acc[i] = f_acc[i]
        cur_acb[i] = f_acb[i]
        for k in range(MAX_DEPTH):
            cur_path[i, k] = f_path[i, k]
    dummy_b = np.empty((1, NW), dtype=np.uint64)
    dummy_i8 = np.empty(1, dtype=np.int8)
    dummy_i32 = np.empty(1, dtype=np.int32)
    dummy_f64 = np.empty(1, dtype=np.float64)
    dummy_p = np.empty((1, MAX_DEPTH), dtype=np.int8)
    expanded, _ = _beam_steps(cur, cur_first, cur_acc, cur_acb, cur_path, n_cur,
                              pairs, start_d, end_d, width, wts, ncolors,
                              out_val, out_pot, out_path, out_fire, out_fchain, out_fdepth, out_fpath,
                              gdrop, gperm, False,
                              dummy_b, dummy_i8, dummy_i32, dummy_f64, dummy_p)
    return expanded


@njit(**JIT)
def replay(board, pairs, path, out):
    """Play a sequence of moves (path[d] for pairs[d], -1 ends it) and write the settled board."""
    hs = np.zeros(W, dtype=np.int32)
    mark = np.zeros((W, H), dtype=np.int8)
    fall = np.zeros((W, H), dtype=np.int8)
    info = np.zeros(4, dtype=np.int32)
    for x in range(W):
        for y in range(H):
            out[x, y] = board[x, y]
    n = 0
    for d in range(pairs.shape[0]):
        m = path[d]
        if m < 0:
            break
        get_heights(out, hs)
        place(out, hs, MOVE_X[m], MOVE_ROT[m], pairs[d, 0], pairs[d, 1])
        resolve(out, mark, fall, info, 0)
        n += 1
    return n


@njit(**JIT)
def pair_fires(board, ncolors, out_score, out_chain):
    """For every pair type (a <= c), the best chain any legal placement of that pair fires on this
    board: out_score[a, c] and out_chain[a, c]. Exact; this is what an unseen pair could do."""
    hs0 = np.zeros(W, dtype=np.int32)
    hs = np.zeros(W, dtype=np.int32)
    legal = np.zeros(22, dtype=np.int8)
    p = np.empty(NW, dtype=np.uint64)
    q = np.empty(NW, dtype=np.uint64)
    from_board(board, p)
    get_heights(board, hs0)
    for a in range(1, ncolors + 1):
        for c in range(a, ncolors + 1):
            best = 0
            bc = 0
            legal_moves(hs0, a == c, legal)
            for m in range(22):
                if legal[m] == 0:
                    continue
                for x in range(W):
                    hs[x] = hs0[x]
                for i in range(NW):
                    q[i] = p[i]
                put_pair(q, hs, int(MOVE_X[m]), int(MOVE_ROT[m]), a, c)
                if pops_colour(q, a) or (c != a and pops_colour(q, c)):
                    s, ch, popped = chain(q, ncolors, 0)
                    if s > best:
                        best = s
                        bc = ch
            out_score[a, c] = best
            out_chain[a, c] = bc


def warmup():
    from ..core import new_board
    b = new_board()
    w = default_weights()
    replay(b, np.array([[1, 2]], dtype=np.int8), np.array([0], dtype=np.int8), new_board())
    pair_fires(b, 4, np.zeros((6, 6), np.int32), np.zeros((6, 6), np.int32))
    pairs = np.array([[1, 2], [2, 3], [1, 1]], dtype=np.int8)
    beam_search(b, pairs, 3, 4, w, 4, np.zeros(22), np.zeros((22, 3), np.int32),
                np.zeros((22, MAX_DEPTH), np.int8), np.zeros(22, np.int32), np.zeros(22, np.int32),
                np.zeros(22, np.int32), np.zeros((22, MAX_DEPTH), np.int8), NO_GARBAGE, GPERM)
    g = NO_GARBAGE.copy()
    g[1] = 6
    beam_search(b, pairs, 3, 4, w, 4, np.zeros(22), np.zeros((22, 3), np.int32),
                np.zeros((22, MAX_DEPTH), np.int8), np.zeros(22, np.int32), np.zeros(22, np.int32),
                np.zeros(22, np.int32), np.zeros((22, MAX_DEPTH), np.int8), g, GPERM)
    fb = np.empty((4, NW), dtype=np.uint64)
    ff = np.zeros(4, dtype=np.int8)
    fa = np.zeros(4, dtype=np.int32)
    facb = np.zeros(4)
    fp = np.full((4, MAX_DEPTH), -1, dtype=np.int8)
    pv = np.zeros(22)
    pp = np.zeros((22, 3), dtype=np.int32)
    ppath = np.zeros((22, MAX_DEPTH), dtype=np.int8)
    pfire = np.zeros(22, dtype=np.int32)
    pfc = np.zeros(22, dtype=np.int32)
    pfd = np.zeros(22, dtype=np.int32)
    pfp = np.zeros((22, MAX_DEPTH), dtype=np.int8)
    _, nf = beam_prefix(b, pairs, 2, 4, w, 4, pv, pp, ppath, pfire, pfc, pfd, pfp,
                        NO_GARBAGE, GPERM, fb, ff, fa, facb, fp)
    beam_resume(fb, ff, fa, facb, fp, nf, pv, pp, ppath, pfire, pfc, pfd, pfp,
                pairs, 2, 3, 4, w, 4, np.zeros(22), np.zeros((22, 3), np.int32),
                np.zeros((22, MAX_DEPTH), np.int8), np.zeros(22, np.int32), np.zeros(22, np.int32),
                np.zeros(22, np.int32), np.zeros((22, MAX_DEPTH), np.int8), NO_GARBAGE, GPERM)
    root_moves(b, 1, 2, w, 4, np.zeros(22, np.int8), np.zeros(22, np.int32), np.zeros(22, np.int32),
               np.zeros(22), np.zeros((22, 3), np.int32), np.zeros(22, np.int8),
               np.zeros((22, W, H), np.int8))


NO_GARBAGE = np.zeros(MAX_DEPTH, dtype=np.int32)
GPERM = np.array([0, 5, 1, 4, 2, 3], dtype=np.int8)     # a spread-out partial row


def garbage_schedule(ready, incoming, eta_frames, move_frames, max_drop, depth=MAX_DEPTH):
    """Garbage falling after each of the next placements (array for beam_search): what is ready
    falls after the next placement (at most max_drop per placement); the rest becomes ready when
    the opponent's chain ends, eta_frames from now, and falls after the placement that follows."""
    g = np.zeros(MAX_DEPTH, dtype=np.int32)
    ready = max(0, int(ready))
    rest = max(0, int(incoming) - ready)
    land = int(eta_frames) // max(1, int(move_frames)) if rest > 0 else 0
    for d in range(min(depth, MAX_DEPTH)):
        if d >= land and rest > 0:
            ready += rest
            rest = 0
        n = min(ready, max_drop)
        g[d] = n
        ready -= n
    return g
