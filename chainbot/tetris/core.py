"""Rules kernel of the falling-block game: collision, SRS rotation, T-spin detection, locking and
line clears, attack, garbage and move generation.

A board is a uint16 array of H rows (bit x = column x). These functions are the only implementation
of the rules: the frame engine, the headless simulator, the search AI and the neural bots all call
them. They are compiled with numba (cached, nogil) and keep their plain-Python form as ``.py_func``.
"""
from __future__ import annotations

import numpy as np

from .. import core as _puyo_core          # noqa: F401  (sets up the shared numba cache folder)
from ..core import njit, JIT
from .rules import (W, H, VIS, FULL, CELLS, KICKS, I, O, T, SPAWN_X, SPAWN_Y, TS_NONE, TS_MINI, TS_FULL,
                    CLEAR_ATTACK, TSPIN_ATTACK, MINI_ATTACK, GAUGE_CLEAR, GAUGE_TSPIN, GAUGE_MINI,
                    COMBO_GAUGE, SCORE_CLEAR, SCORE_TSPIN, SCORE_MINI, SCORE_PC, TetrisRules)

MAX_PLACEMENTS = 256
# BFS state space: x in -2..W+1, y in 0..H+3, 4 rotations, 3 spin flags
XOFF = 2
NX = W + 4
NY = H + 4
NSTATE = NX * NY * 4 * 3

# attack parameter vector (see attack_params)
P_B2B, P_PC, P_PC_COMBO, P_MINIS = 0, 1, 2, 3
P_COMBO = 4            # 32 entries
P_LEN = P_COMBO + 32


def new_board() -> np.ndarray:
    return np.zeros(H, dtype=np.uint16)


def attack_params(rules: TetrisRules | None = None) -> np.ndarray:
    r = rules or TetrisRules()
    p = np.zeros(P_LEN, dtype=np.int32)
    p[P_B2B] = r.b2b_bonus
    p[P_PC] = r.pc_attack
    p[P_PC_COMBO] = 1 if r.pc_combo else 0
    p[P_MINIS] = 1 if r.tspin_minis else 0
    tab = r.combo()
    for k in range(32):
        p[P_COMBO + k] = tab[min(k, len(tab) - 1)]
    return p


_CLEAR = np.array(CLEAR_ATTACK, dtype=np.int32)
_TSPIN = np.array(TSPIN_ATTACK, dtype=np.int32)
_MINI = np.array(MINI_ATTACK, dtype=np.int32)
_GCLEAR = np.array(GAUGE_CLEAR, dtype=np.int32)
_GTSPIN = np.array(GAUGE_TSPIN, dtype=np.int32)
_GMINI = np.array(GAUGE_MINI, dtype=np.int32)
_GCOMBO = np.array(COMBO_GAUGE, dtype=np.int32)
_SCLEAR = np.array(SCORE_CLEAR, dtype=np.int32)
_STSPIN = np.array(SCORE_TSPIN, dtype=np.int32)
_SMINI = np.array(SCORE_MINI, dtype=np.int32)
_SPC = np.array(SCORE_PC, dtype=np.int32)


# ----------------------------------------------------------------------------- basics
@njit(**JIT)
def fits(b, piece, rot, x, y):
    for k in range(4):
        cx = x + CELLS[piece, rot, k, 0]
        cy = y + CELLS[piece, rot, k, 1]
        if cx < 0 or cx >= W or cy < 0:
            return False
        if cy < H and (b[cy] >> cx) & 1:
            return False
    return True


@njit(**JIT)
def filled(b, x, y):
    """Walls and floor count as filled (for T-spin corners)."""
    if x < 0 or x >= W or y < 0:
        return True
    if y >= H:
        return False
    return (b[y] >> x) & 1 == 1


@njit(**JIT)
def drop_y(b, piece, rot, x, y):
    while fits(b, piece, rot, x, y - 1):
        y -= 1
    return y


@njit(**JIT)
def rotate(b, piece, rot, x, y, d, out):
    """Rotate clockwise (d=0) or counter-clockwise (d=1) with SRS kicks.
    out = [x, y, rot, kick index]; returns False if every test fails."""
    nr = (rot + 1) % 4 if d == 0 else (rot + 3) % 4
    if piece == O:
        out[0] = x
        out[1] = y
        out[2] = nr
        out[3] = 0
        return True
    kind = 1 if piece == I else 0
    for t in range(5):
        nx = x + KICKS[kind, rot, d, t, 0]
        ny = y + KICKS[kind, rot, d, t, 1]
        if fits(b, piece, nr, nx, ny):
            out[0] = nx
            out[1] = ny
            out[2] = nr
            out[3] = t
            return True
    return False


@njit(**JIT)
def tspin_kind(b, piece, rot, x, y, rotated, kick, minis):
    """T-spin rule of Puyo Puyo Tetris (Guideline 3-corner rule): the last move was a rotation and 3
    of the 4 corners around the centre are filled. Full if both corners on the pointing side are
    filled or the rotation used the last kick test (the TST kick); otherwise mini."""
    if piece != T or not rotated:
        return TS_NONE
    a = filled(b, x - 1, y + 1)      # top-left
    bb = filled(b, x + 1, y + 1)     # top-right
    c = filled(b, x + 1, y - 1)      # bottom-right
    dd = filled(b, x - 1, y - 1)     # bottom-left
    n = int(a) + int(bb) + int(c) + int(dd)
    if n < 3:
        return TS_NONE
    if rot == 0:
        front = a and bb
    elif rot == 1:
        front = bb and c
    elif rot == 2:
        front = c and dd
    else:
        front = dd and a
    if front or kick == 4:
        return TS_FULL
    return TS_MINI if minis else TS_NONE


@njit(**JIT)
def lock(b, piece, rot, x, y):
    """Place a piece and clear full rows. Returns the mask of cleared rows (bit = row index before
    clearing), so a colour board can be updated the same way (see clear_colors)."""
    for k in range(4):
        cx = x + CELLS[piece, rot, k, 0]
        cy = y + CELLS[piece, rot, k, 1]
        if 0 <= cy < H:
            b[cy] |= np.uint16(1 << cx)
    mask = 0
    w = 0
    for r in range(H):
        if b[r] == FULL:
            mask |= 1 << r
        else:
            b[w] = b[r]
            w += 1
    for r in range(w, H):
        b[r] = 0
    return mask


@njit(**JIT)
def count_bits(m):
    n = 0
    while m:
        m &= m - 1
        n += 1
    return n


@njit(**JIT)
def is_empty(b):
    for r in range(H):
        if b[r] != 0:
            return False
    return True


@njit(**JIT)
def attack(lines, spin, b2b, combo, pc, params, out):
    """Attack of one lock. combo = consecutive clearing pieces before this one (-1 or less: none).
    out = [lines sent against Tetris, gauge against Puyo, b2b after, combo after, score, difficult].
    Score is before the level multiplier."""
    if lines == 0:
        out[0] = 0
        out[1] = 0
        out[2] = b2b
        out[3] = -1
        sc = 0
        if spin == TS_FULL:
            sc = _STSPIN[0]
        elif spin == TS_MINI:
            sc = _SMINI[0]
        out[4] = sc
        out[5] = 0
        return
    ncombo = combo + 1 if combo >= 0 else 0
    difficult = lines == 4 or spin != TS_NONE
    if spin == TS_FULL:
        a = _TSPIN[min(lines, 3)]
        g = _GTSPIN[min(lines, 3)]
        sc = _STSPIN[min(lines, 3)]
    elif spin == TS_MINI:
        a = _MINI[min(lines, 2)]
        g = _GMINI[min(lines, 2)]
        sc = _SMINI[min(lines, 2)]
    else:
        a = _CLEAR[lines]
        g = _GCLEAR[lines]
        sc = _SCLEAR[lines]
    if difficult and b2b:
        a += params[P_B2B]
        g += params[P_B2B]
        sc = sc * 3 // 2
    cb = params[P_COMBO + min(ncombo, 31)]
    gcb = _GCOMBO[min(ncombo, len(_GCOMBO) - 1)]
    if pc:
        a = params[P_PC] + (cb if params[P_PC_COMBO] else 0)
        g = 6 + gcb
        sc += _SPC[lines]
    else:
        a += cb
        g += gcb
    sc += 50 * ncombo
    out[0] = a
    out[1] = g
    out[2] = 1 if difficult else (b2b if lines == 0 else 0)
    out[3] = ncombo
    out[4] = sc
    out[5] = 1 if difficult else 0


@njit(**JIT)
def add_garbage(b, n, hole):
    """Push the stack up n rows and fill the bottom with garbage rows (hole at column `hole`).
    Returns True if filled cells were pushed out of the top of the board."""
    over = False
    for r in range(H - n, H):
        if r >= 0 and b[r] != 0:
            over = True
    for r in range(H - 1, n - 1, -1):
        b[r] = b[r - n]
    row = np.uint16(FULL & ~(1 << hole))
    for r in range(min(n, H)):
        b[r] = row
    return over


@njit(**JIT)
def heights(b, hs):
    for x in range(W):
        hs[x] = 0
    for r in range(H - 1, -1, -1):
        row = b[r]
        if row == 0:
            continue
        for x in range(W):
            if hs[x] == 0 and (row >> x) & 1:
                hs[x] = r + 1


@njit(**JIT)
def spawn_state(b, piece, out):
    """Where a new piece appears: rotation centre (SPAWN_X, SPAWN_Y), then one row lower at once if
    that fits. out = [x, y]; returns False when the spawn position is blocked (block out)."""
    x = SPAWN_X
    y = SPAWN_Y
    if not fits(b, piece, 0, x, y):
        return False
    if fits(b, piece, 0, x, y - 1):
        y -= 1
    out[0] = x
    out[1] = y
    return True


@njit(**JIT)
def _sidx(x, y, rot, flag):
    return ((flag * 4 + rot) * NY + y) * NX + (x + XOFF)


@njit(**JIT)
def movegen(b, piece, minis, px, py, prot, pspin, pkey, qx, qy, qr, qf, seen):
    """Every placement reachable from the spawn with left/right, rotations and soft drop (to the
    floor). Fills px, py, prot, pspin (and a dedupe key) and returns the count (0 = blocked spawn).
    Placements that cover the same cells with the same spin kind are reported once.
    qx..qf (int16, NSTATE) and seen (int8, NSTATE, initially zeroed) are scratch arrays."""
    sx = SPAWN_X
    sy = SPAWN_Y
    if not fits(b, piece, 0, sx, sy):
        return 0
    if fits(b, piece, 0, sx, sy - 1):
        sy -= 1
    rb = np.zeros(4, np.int32)
    head = 0
    tail = 0
    qx[tail] = sx
    qy[tail] = sy
    qr[tail] = 0
    qf[tail] = 0
    tail += 1
    seen[_sidx(sx, sy, 0, 0)] = 1
    n = 0
    is_t = piece == T
    is_o = piece == O
    while head < tail:
        x = int(qx[head])
        y = int(qy[head])
        r = int(qr[head])
        f = int(qf[head])
        head += 1
        # a resting state is a placement
        if not fits(b, piece, r, x, y - 1):
            spin = TS_NONE
            if is_t and f > 0:
                spin = tspin_kind(b, piece, r, x, y, True, 4 if f == 2 else 0, minis)
            # dedupe on the 4 sorted cells covered (5-comparator network, no heap allocation)
            c0 = (y + int(CELLS[piece, r, 0, 1])) * W + x + int(CELLS[piece, r, 0, 0])
            c1 = (y + int(CELLS[piece, r, 1, 1])) * W + x + int(CELLS[piece, r, 1, 0])
            c2 = (y + int(CELLS[piece, r, 2, 1])) * W + x + int(CELLS[piece, r, 2, 0])
            c3 = (y + int(CELLS[piece, r, 3, 1])) * W + x + int(CELLS[piece, r, 3, 0])
            if c0 > c1:
                c0, c1 = c1, c0
            if c2 > c3:
                c2, c3 = c3, c2
            if c0 > c2:
                c0, c2 = c2, c0
            if c1 > c3:
                c1, c3 = c3, c1
            if c1 > c2:
                c1, c2 = c2, c1
            key = ((((c0 * 1024 + c1) * 1024 + c2) * 1024 + c3) * 4) + spin
            dup = False
            for j in range(n):
                if pkey[j] == key:
                    dup = True
                    break
            if not dup and n < MAX_PLACEMENTS:
                px[n] = x
                py[n] = y
                prot[n] = r
                pspin[n] = spin
                pkey[n] = key
                n += 1
        # successors
        for a in range(5):
            nf = 0
            if a == 0 or a == 1:
                nx = x - 1 if a == 0 else x + 1
                ny = y
                nr = r
                if not fits(b, piece, r, nx, ny):
                    continue
            elif a == 2 or a == 3:
                if is_o:
                    continue
                if not rotate(b, piece, r, x, y, a - 2, rb):
                    continue
                nx = int(rb[0])
                ny = int(rb[1])
                nr = int(rb[2])
                if is_t:
                    nf = 2 if rb[3] == 4 else 1
            else:
                ny = drop_y(b, piece, r, x, y)
                if ny == y:
                    continue
                nx = x
                nr = r
            if ny >= NY - 1:
                continue
            si = _sidx(nx, ny, nr, nf)
            if seen[si]:
                continue
            seen[si] = 1
            qx[tail] = nx
            qy[tail] = ny
            qr[tail] = nr
            qf[tail] = nf
            tail += 1
    for k in range(tail):
        seen[_sidx(int(qx[k]), int(qy[k]), int(qr[k]), int(qf[k]))] = 0
    return n


class MoveGen:
    """Scratch buffers for movegen (one per thread)."""

    def __init__(self):
        self.px = np.zeros(MAX_PLACEMENTS, np.int32)
        self.py = np.zeros(MAX_PLACEMENTS, np.int32)
        self.pr = np.zeros(MAX_PLACEMENTS, np.int32)
        self.ps = np.zeros(MAX_PLACEMENTS, np.int32)
        self.pk = np.zeros(MAX_PLACEMENTS, np.int64)
        self.qx = np.zeros(NSTATE, np.int16)
        self.qy = np.zeros(NSTATE, np.int16)
        self.qr = np.zeros(NSTATE, np.int16)
        self.qf = np.zeros(NSTATE, np.int16)
        self.seen = np.zeros(NSTATE, np.int8)

    def run(self, board, piece, minis=True):
        """[(x, y, rot, spin)] for every placement of a piece."""
        n = movegen(board, int(piece), bool(minis), self.px, self.py, self.pr, self.ps, self.pk,
                    self.qx, self.qy, self.qr, self.qf, self.seen)
        return [(int(self.px[i]), int(self.py[i]), int(self.pr[i]), int(self.ps[i])) for i in range(n)]


def piece_cells(piece, rot, x, y):
    return [(x + int(CELLS[piece, rot, k, 0]), y + int(CELLS[piece, rot, k, 1])) for k in range(4)]


def clear_colors(colors, mask):
    """Apply a cleared-row mask (from lock) to a colour board of shape (W, H)."""
    if not mask:
        return
    keep = [r for r in range(H) if not (mask >> r) & 1]
    col = colors[:, keep].copy()
    colors[:] = 0
    colors[:, :len(keep)] = col


def board_from_colors(colors) -> np.ndarray:
    b = np.zeros(H, dtype=np.uint16)
    for y in range(H):
        row = 0
        for x in range(W):
            if colors[x, y]:
                row |= 1 << x
        b[y] = row
    return b


def warmup():
    """Compile (or load from the cache) every kernel."""
    b = new_board()
    mg = MoveGen()
    mg.run(b, T)
    out = np.zeros(6, np.int64)
    attack(2, TS_FULL, 1, 0, False, attack_params(), out)
    b2 = b.copy()
    lock(b2, I, 0, 4, 0)
    add_garbage(b2, 2, 3)
    hs = np.zeros(W, np.int32)
    heights(b2, hs)
