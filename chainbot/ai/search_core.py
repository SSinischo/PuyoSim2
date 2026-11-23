"""Compiled search primitives: chain potential, board evaluation, root analysis and beam search.

Everything here simulates moves with the rules kernel in ``chainbot.core``; nothing is approximated.
"""
from __future__ import annotations

import numpy as np

from ..core import (njit, JIT, get_heights, place, resolve, resolve_fast, group_size_at, legal_moves, drop_garbage)
from ..rules import W, H, VIS, GARBAGE, MOVE_X, MOVE_ROT, GROUP_BONUS
from .forms import F_T, F_CELLS, F_N, F_W, F_KIND, N_KINDS

N_WTS = 29
N_POT = 8          # length of the potential/evaluation output vector
MAX_DEPTH = 12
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
    return w


def classic_weights() -> np.ndarray:
    """The evaluation before forms and unseen-pair reasoning were added (kept for comparison)."""
    w = default_weights()
    w[4] = 9.0
    w[5] = 45.0
    w[11:] = 0.0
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


@njit(**JIT)
def _eval_s(b, hs, wts, ncolors, grp, wb, mark, fall, info, pot, pc, vals, fo2, fo_all, lc):
    potential_by_colour(b, hs, ncolors, 2, grp, wb, mark, fall, info, pot, pc)
    # blobs the potential chain pops beyond four per link: fat links and double pops spend blobs
    # that could have been further links
    waste = info[3] - 4 * pot[1]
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
    if wts[25] > 0.0:
        # a small field that one trigger would clear completely: an all clear within reach
        blobs = 0
        for x in range(W):
            blobs += hs[x]
        if 0 < blobs <= 24:
            v += 0.5 * wts[25] * all_clear_reach(b, hs, ncolors, grp, wb, mark, fall, info)
    if wts[12] > 0.0:
        ll = latent_links(b, hs)
        pot[6] = int(ll * 100)
        v += wts[12] * ll
    ofade = 0.0
    if wts[26] > 0.0 and wts[27] >= 0.0:
        ob = 0
        for x in range(W):
            ob += hs[x]
        ofade = 1.0 - ob / wts[28] if wts[28] > 0.0 else 1.0
    if wts[13] > 0.0 or wts[19] > 0.0 or ofade > 0.0:
        # the opener templates are scored only while an opener is in play (they cost time)
        fo = fo_all if ofade > 0.0 else fo2
        _form_score_s(b, fo, lc)
        fs = wts[13] * fo[0] + wts[19] * fo[1]
        if ofade > 0.0:
            fs += wts[26] * fo[2 + int(wts[27])] * ofade
        if wts[20] > 0.0:                      # forms matter most while the board is young
            blobs = 0
            for x in range(W):
                blobs += hs[x]
            fade = 1.0 - blobs / wts[20]
            fs = fs * fade if fade > 0.0 else 0.0
        pot[7] = int(fo[0] * 100 + fo[1] * 100)
        v += fs
    links = 0
    garb = 0
    for x in range(W):
        top = hs[x] if hs[x] < VIS else VIS
        for y in range(top):
            c = b[x, y]
            if c == GARBAGE:
                garb += 1
                continue
            if x + 1 < W and b[x + 1, y] == c:
                links += 1
            if y + 1 < VIS and b[x, y + 1] == c:
                links += 1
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
    return v


@njit(**JIT)
def evaluate(b, hs, wts, ncolors, grp, wb, mark, fall, info, pot):
    """Static value of a settled board, in score points.

    pot (length N_POT) receives the potential() output, then pot[5] = the potential after the
    unseen-pair discount, pot[6] = latent links x100, pot[7] = form score x100.
    """
    pc = np.zeros(16, dtype=np.int32)
    vals = np.zeros(8)
    fo2 = np.zeros(2)
    fo_all = np.zeros(N_KINDS)
    lc = np.zeros(8, dtype=np.int8)
    return _eval_s(b, hs, wts, ncolors, grp, wb, mark, fall, info, pot, pc, vals, fo2, fo_all, lc)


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
def _hash(b):
    h = 1469598103934665603
    for x in range(W):
        for y in range(H):
            h = ((h ^ (b[x, y] + 1)) * 1099511628211) & 0x7FFFFFFFFFFFFFFF
    if h == 0:
        h = 1
    return h


@njit(**JIT)
def _boards_equal(a, b):
    for x in range(W):
        for y in range(H):
            if a[x, y] != b[x, y]:
                return False
    return True


@njit(**JIT)
def _beam_steps(cur, cur_first, cur_acc, cur_acb, cur_path, n_cur,
                pairs, start_d, end_d, width, wts, ncolors,
                out_val, out_pot, out_path, out_fire, out_fchain, out_fdepth, out_fpath,
                gdrop, gperm, save_frontier,
                f_boards, f_first, f_acc, f_acb, f_path):
    """Run beam expansion from ply start_d up to end_d (exclusive), optionally exporting the frontier."""
    ncand_max = width * 22
    nxt = np.empty((width, W, H), dtype=np.int8)
    nxt_first = np.zeros(width, dtype=np.int8)
    nxt_acc = np.zeros(width, dtype=np.int32)
    nxt_acb = np.zeros(width)
    cand_acb = np.empty(ncand_max)
    nxt_path = np.full((width, MAX_DEPTH), -1, dtype=np.int8)
    cand = np.empty((ncand_max, W, H), dtype=np.int8)
    cand_val = np.empty(ncand_max, dtype=np.float64)
    cand_par = np.empty(ncand_max, dtype=np.int32)
    cand_move = np.empty(ncand_max, dtype=np.int8)
    cand_acc = np.empty(ncand_max, dtype=np.int32)
    cand_pot = np.empty((ncand_max, 3), dtype=np.int32)
    cand_hash = np.empty(ncand_max, dtype=np.int64)
    hsize = 64
    while hsize < width * 8:
        hsize *= 2
    table = np.zeros(hsize, dtype=np.int64)
    ehsize = 128
    while ehsize < ncand_max * 2:
        ehsize *= 2
    e_hash = np.zeros(ehsize, dtype=np.int64)
    e_idx = np.empty(ehsize, dtype=np.int32)
    e_val = np.empty(ehsize, dtype=np.float64)
    e_pot0 = np.empty(ehsize, dtype=np.int32)
    e_pot1 = np.empty(ehsize, dtype=np.int32)
    e_pot5 = np.empty(ehsize, dtype=np.int32)
    hs0 = np.zeros(W, dtype=np.int32)
    hs = np.zeros(W, dtype=np.int32)
    legal = np.zeros(22, dtype=np.int8)
    grp = np.empty(W * H, dtype=np.int16)
    wb = np.empty((W, H), dtype=np.int8)
    mark = np.zeros((W, H), dtype=np.int8)
    fall = np.zeros((W, H), dtype=np.int8)
    info = np.zeros(4, dtype=np.int32)
    pot = np.zeros(N_POT, dtype=np.int32)
    pc = np.zeros(16, dtype=np.int32)
    vals = np.zeros(8)
    fo2 = np.zeros(2)
    fo_all = np.zeros(N_KINDS)
    lc = np.zeros(8, dtype=np.int8)

    expanded = 0
    if end_d > MAX_DEPTH:
        end_d = MAX_DEPTH
    in_beam = np.zeros(22, dtype=np.int8)
    for d in range(start_d, end_d):
        if n_cur == 0:
            break
        ca = pairs[d, 0]
        cc = pairs[d, 1]
        for fm in range(22):
            in_beam[fm] = 0
        if d > 0:
            for i in range(n_cur):
                in_beam[cur_first[i]] = 1
        for k in range(ehsize):
            e_hash[k] = 0
        n_cand = 0
        for i in range(n_cur):
            pb = cur[i]
            get_heights(pb, hs0)
            legal_moves(hs0, ca == cc, legal)
            for m in range(22):
                if legal[m] == 0:
                    continue
                cb = cand[n_cand]
                for x in range(W):
                    hs[x] = hs0[x]
                    for y in range(H):
                        cb[x, y] = pb[x, y]
                place(cb, hs, MOVE_X[m], MOVE_ROT[m], ca, cc)
                # quick pop check on the two newly dropped blobs: ~90% of placements pop nothing
                mx0 = MOVE_X[m]
                mrot = MOVE_ROT[m]
                may_pop = False
                if mrot == 0 or mrot == 2:
                    h_top = hs[mx0]
                    if h_top >= 1 and h_top - 1 < VIS and group_size_at(cb, mx0, h_top - 1, grp) >= 4:
                        may_pop = True
                    elif h_top >= 2 and h_top - 2 < VIS and group_size_at(cb, mx0, h_top - 2, grp) >= 4:
                        may_pop = True
                else:
                    mx1 = mx0 + 1 if mrot == 1 else mx0 - 1
                    h0 = hs[mx0] - 1
                    h1 = hs[mx1] - 1
                    if h0 >= 0 and h0 < VIS and group_size_at(cb, mx0, h0, grp) >= 4:
                        may_pop = True
                    elif h1 >= 0 and h1 < VIS and group_size_at(cb, mx1, h1, grp) >= 4:
                        may_pop = True
                if may_pop:
                    s = resolve_fast(cb, mark, grp, info, 0)
                else:
                    s = 0
                    info[0] = 0
                    info[1] = 0
                    info[2] = 0
                expanded += 1
                first = m if d == 0 else cur_first[i]
                if info[0] >= 2:
                    if s > out_fire[first]:
                        out_fire[first] = s
                        out_fchain[first] = info[0]
                        out_fdepth[first] = d
                        for k in range(d):
                            out_fpath[first, k] = cur_path[i, k]
                        out_fpath[first, d] = m
                        for k in range(d + 1, MAX_DEPTH):
                            out_fpath[first, k] = -1
                    continue
                if cb[2, 11] != 0:
                    continue
                cleared = False
                popped_chain = info[0]
                pop_pen = 0.0
                if popped_chain > 0:
                    get_heights(cb, hs)
                    if wts[25] > 0.0:
                        cleared = True
                        for x in range(W):
                            if hs[x] != 0:
                                cleared = False
                    # penalise unproductive 1-chain pops that clear no garbage and do not all-clear
                    if wts[10] <= 0.0 and popped_chain == 1 and not cleared and s <= 120:
                        g_before = 0
                        g_after = 0
                        for x in range(W):
                            for y in range(VIS):
                                if pb[x, y] == GARBAGE:
                                    g_before += 1
                                if cb[x, y] == GARBAGE:
                                    g_after += 1
                        if g_after >= g_before:
                            pop_pen = -350.0
                acc = cur_acc[i] + s
                dead = False
                if gdrop[d] > 0:
                    drop_garbage(cb, hs, gdrop[d], gperm, fall)
                    get_heights(cb, hs)
                    dead = cb[2, 11] != 0
                if dead:
                    cand_val[n_cand] = DEAD_VAL
                    cand_hash[n_cand] = 0
                    pot[0] = 0
                    pot[1] = 0
                    pot[5] = 0
                else:
                    hv = _hash(cb)
                    cand_hash[n_cand] = hv
                    eslot = hv & (ehsize - 1)
                    hit = False
                    while e_hash[eslot] != 0:
                        if e_hash[eslot] == hv and _boards_equal(cand[e_idx[eslot]], cb):
                            ev = e_val[eslot]
                            pot[0] = e_pot0[eslot]
                            pot[1] = e_pot1[eslot]
                            pot[5] = e_pot5[eslot]
                            hit = True
                            break
                        eslot = (eslot + 1) & (ehsize - 1)
                    if not hit:
                        ev = _eval_s(cb, hs, wts, ncolors, grp, wb, mark, fall, info, pot, pc, vals, fo2, fo_all, lc)
                        e_hash[eslot] = hv
                        e_idx[eslot] = n_cand
                        e_val[eslot] = ev
                        e_pot0[eslot] = pot[0]
                        e_pot1[eslot] = pot[1]
                        e_pot5[eslot] = pot[5]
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
            table[k] = 0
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
            slot = hv & (hsize - 1)
            dup = False
            while table[slot] != 0:
                if table[slot] == hv:
                    dup = True
                    break
                slot = (slot + 1) & (hsize - 1)
            if dup:
                continue
            table[slot] = hv
            for x in range(W):
                for y in range(H):
                    nxt[n_new, x, y] = cand[ci, x, y]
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
            for x in range(W):
                for y in range(H):
                    f_boards[i, x, y] = cur[i, x, y]
            f_first[i] = cur_first[i]
            f_acc[i] = cur_acc[i]
            f_acb[i] = cur_acb[i]
            for k in range(MAX_DEPTH):
                f_path[i, k] = cur_path[i, k]
    return expanded, n_cur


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
    cur = np.empty((width, W, H), dtype=np.int8)
    cur_first = np.zeros(width, dtype=np.int8)
    cur_acc = np.zeros(width, dtype=np.int32)
    cur_acb = np.zeros(width)
    cur_path = np.full((width, MAX_DEPTH), -1, dtype=np.int8)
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
    for x in range(W):
        for y in range(H):
            cur[0, x, y] = board[x, y]
    dummy_b = np.empty((1, W, H), dtype=np.int8)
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
    """Run beam_search for `depth` visible plies and export the frontier for beam_resume.
    Returns (expanded, n_frontier)."""
    cur = np.empty((width, W, H), dtype=np.int8)
    cur_first = np.zeros(width, dtype=np.int8)
    cur_acc = np.zeros(width, dtype=np.int32)
    cur_acb = np.zeros(width)
    cur_path = np.full((width, MAX_DEPTH), -1, dtype=np.int8)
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
    for x in range(W):
        for y in range(H):
            cur[0, x, y] = board[x, y]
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
    cur = np.empty((width, W, H), dtype=np.int8)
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
    for i in range(n_cur):
        for x in range(W):
            for y in range(H):
                cur[i, x, y] = f_boards[i, x, y]
        cur_first[i] = f_first[i]
        cur_acc[i] = f_acc[i]
        cur_acb[i] = f_acb[i]
        for k in range(MAX_DEPTH):
            cur_path[i, k] = f_path[i, k]
    dummy_b = np.empty((1, W, H), dtype=np.int8)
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
    wb = np.empty((W, H), dtype=np.int8)
    mark = np.zeros((W, H), dtype=np.int8)
    fall = np.zeros((W, H), dtype=np.int8)
    info = np.zeros(4, dtype=np.int32)
    legal = np.zeros(22, dtype=np.int8)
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
                    for y in range(H):
                        wb[x, y] = board[x, y]
                place(wb, hs, MOVE_X[m], MOVE_ROT[m], a, c)
                s = resolve(wb, mark, fall, info, 0)
                if s > best:
                    best = s
                    bc = info[0]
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
    fb = np.empty((4, W, H), dtype=np.int8)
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
