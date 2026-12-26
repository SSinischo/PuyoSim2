"""Rules kernel: placement, pops, scoring, gravity and garbage.

Every board in the app is an int8 array of shape (W, H) indexed [column, row], row 0 at the
bottom. These functions are the single implementation of the rules: the real-time engine, the
headless simulator, the search AI and the neural bots all call them, so they cannot disagree.
They are compiled with numba when it is installed and run as plain Python otherwise (each
compiled function keeps the original as ``.py_func``; the tests compare the two).
"""
from __future__ import annotations

import numpy as np

from .rules import W, H, VIS, GARBAGE, CHAIN_POWER, COLOR_BONUS, GROUP_BONUS


def _kernel_cache_dir():
    """Compiled code is cached per version of the kernel sources. numba only notices changes in the
    file a function lives in, so a shared cache could keep stale copies of functions inlined from
    another file; a folder named after all the sources cannot."""
    import hashlib
    import os
    import shutil
    from pathlib import Path
    if os.environ.get("NUMBA_CACHE_DIR"):
        return
    try:
        pkg = Path(__file__).resolve().parent
        h = hashlib.sha1()
        for name in ("rules.py", "core.py", "ai/forms.py", "ai/bits.py", "ai/search_core.py", "tetris/rules.py",
                     "tetris/core.py", "tetris/search_core.py", "tetris/bitcore.py"):
            f = pkg / name
            if f.exists():
                h.update(f.read_bytes())
        base = pkg.parent / ".numba_cache"
        mine = base / h.hexdigest()[:12]
        mine.mkdir(parents=True, exist_ok=True)
        for old in base.iterdir():
            if old != mine and old.is_dir():
                shutil.rmtree(old, ignore_errors=True)
        os.environ["NUMBA_CACHE_DIR"] = str(mine)
    except OSError:
        pass


_kernel_cache_dir()

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:  # pragma: no cover - exercised only without numba
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        def wrap(fn):
            fn.py_func = fn
            return fn
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return wrap(args[0])
        return wrap

JIT = dict(cache=True, nogil=True)


def _leaf_options():
    """Options for kernels that allocate no memory. numba counts the references to every array a function is given,
    with atomic operations that cost far more than small kernels do themselves (placing a pair in a search: 56 ns,
    4.5 without them). A function that only works on arrays its caller holds does not need that."""
    try:
        from numba.core.options import DefaultOptions
        return dict(JIT, _nrt=False) if hasattr(DefaultOptions, "_nrt") else JIT
    except ImportError:
        return JIT


LEAF = _leaf_options()


def new_board() -> np.ndarray:
    return np.zeros((W, H), dtype=np.int8)


@njit(**LEAF)
def get_heights(b, hs):
    for x in range(W):
        h = 0
        for y in range(H - 1, -1, -1):
            if b[x, y] != 0:
                h = y + 1
                break
        hs[x] = h


@njit(**LEAF)
def drop_blob(b, hs, x, c):
    """Drop one blob into a column. A blob that would land above the hidden row vanishes."""
    h = hs[x]
    if h < H:
        b[x, h] = c
        hs[x] = h + 1
        return h
    return -1


@njit(**LEAF)
def place(b, hs, x, rot, ca, cc):
    """Lock a pair: axis colour ca in column x, partner cc placed by rotation. Blobs fall separately."""
    if rot == 0:
        drop_blob(b, hs, x, ca)
        drop_blob(b, hs, x, cc)
    elif rot == 2:
        drop_blob(b, hs, x, cc)
        drop_blob(b, hs, x, ca)
    elif rot == 1:
        drop_blob(b, hs, x, ca)
        drop_blob(b, hs, x + 1, cc)
    else:
        drop_blob(b, hs, x, ca)
        drop_blob(b, hs, x - 1, cc)


@njit(**LEAF)
def group_size_at(b, x, y, grp):
    """Size of the same-colour group containing (x, y), visible rows only. grp is int16 scratch."""
    c = b[x, y]
    if c <= 0 or c == GARBAGE or y >= VIS:
        return 0
    n = 1
    grp[0] = (x << 4) | y      # grp is the queue of the flood fill and, at the end, the list of the group's cells
    b[x, y] = -c               # a visited cell carries the negative colour, so no second array has to be cleared
    i = 0
    while i < n:
        g = grp[i]
        cx = g >> 4
        cy = g & 15
        i += 1
        if cx > 0 and b[cx - 1, cy] == c:
            b[cx - 1, cy] = -c
            grp[n] = ((cx - 1) << 4) | cy
            n += 1
        if cx < W - 1 and b[cx + 1, cy] == c:
            b[cx + 1, cy] = -c
            grp[n] = ((cx + 1) << 4) | cy
            n += 1
        if cy > 0 and b[cx, cy - 1] == c:
            b[cx, cy - 1] = -c
            grp[n] = (cx << 4) | (cy - 1)
            n += 1
        if cy < VIS - 1 and b[cx, cy + 1] == c:
            b[cx, cy + 1] = -c
            grp[n] = (cx << 4) | (cy + 1)
            n += 1
    for j in range(n):
        g = grp[j]
        b[g >> 4, g & 15] = c
    return n


@njit(**LEAF)
def _find_pops_g(b, mark, chain_no, grp):
    """find_pops reusing caller's grp scratch array (no heap allocation)."""
    # mark: 1 = pops, 2 = garbage cleared by a pop beside it, 3 = looked at, group too small (only in here)
    total = 0
    cmask = 0
    gbonus = 0
    for x in range(W):
        for y in range(H):
            mark[x, y] = 0
    for x in range(W):
        for y in range(VIS):
            c = b[x, y]
            if c <= 0 or c == GARBAGE or mark[x, y] != 0:
                continue
            # quick isolated-cell check: a cell with no same-colour neighbour has group size 1
            if not ((x > 0 and b[x - 1, y] == c) or (x < W - 1 and b[x + 1, y] == c)
                    or (y > 0 and b[x, y - 1] == c) or (y < VIS - 1 and b[x, y + 1] == c)):
                continue
            n = group_size_at(b, x, y, grp)
            if n >= 4:
                for j in range(n):
                    g = grp[j]
                    mark[g >> 4, g & 15] = 1
                total += n
                cmask |= 1 << c
                gbonus += GROUP_BONUS[min(n, 11)]
            else:
                for j in range(n):
                    g = grp[j]
                    mark[g >> 4, g & 15] = 3   # visited, not popping
    if total == 0:
        for x in range(W):
            for y in range(VIS):
                mark[x, y] = 0
        return 0, 0
    for x in range(W):
        for y in range(VIS):
            if mark[x, y] == 3:
                mark[x, y] = 0
    for x in range(W):
        for y in range(VIS):
            if mark[x, y] != 1:
                continue
            if x > 0 and b[x - 1, y] == GARBAGE:
                mark[x - 1, y] = 2
            if x < W - 1 and b[x + 1, y] == GARBAGE:
                mark[x + 1, y] = 2
            if y > 0 and b[x, y - 1] == GARBAGE:
                mark[x, y - 1] = 2
            if y < VIS - 1 and b[x, y + 1] == GARBAGE:
                mark[x, y + 1] = 2
    ncol = 0
    for c in range(1, 6):
        if cmask & (1 << c):
            ncol += 1
    # a link scores 10 x blobs x (chain power + colour bonus + group bonuses), the bracket between 1 and 999
    bonus = CHAIN_POWER[min(chain_no - 1, 23)] + COLOR_BONUS[ncol] + gbonus
    if bonus < 1:
        bonus = 1
    elif bonus > 999:
        bonus = 999
    return 10 * total * bonus, total


@njit(**JIT)
def find_pops(b, mark, chain_no):
    """Mark every group of 4+ (mark=1) and the garbage next to it (mark=2) without removing them.

    chain_no is 1 for the first step of a chain. Returns (score of this step, blobs popped).
    """
    grp = np.empty(W * H, dtype=np.int16)
    return _find_pops_g(b, mark, chain_no, grp)


@njit(**LEAF)
def remove_marked(b, mark):
    for x in range(W):
        for y in range(H):
            if mark[x, y] != 0:
                b[x, y] = 0
                mark[x, y] = 0


@njit(**LEAF)
def gravity(b, fall):
    """Let everything fall. fall[x, y] receives how far the blob now at (x, y) fell. Returns the max."""
    mx = 0
    for x in range(W):
        w = 0
        for y in range(H):
            fall[x, y] = 0
            c = b[x, y]
            if c != 0:
                if w != y:
                    b[x, w] = c
                    b[x, y] = 0
                    fall[x, w] = y - w
                    if y - w > mx:
                        mx = y - w
                w += 1
    return mx


@njit(**LEAF)
def resolve_fast(b, mark, grp, info, start_chain):
    """Allocation-free resolve for search (does not track per-cell fall distances)."""
    chain = start_chain
    total = 0
    popped = 0
    while True:
        s, n = _find_pops_g(b, mark, chain + 1, grp)
        if n == 0:
            break
        chain += 1
        total += s
        popped += n
        for x in range(W):
            w = 0
            for y in range(H):
                if mark[x, y] != 0:
                    b[x, y] = 0
                    mark[x, y] = 0
                else:
                    c = b[x, y]
                    if c != 0:
                        if w != y:
                            b[x, w] = c
                            b[x, y] = 0
                        w += 1
    info[0] = chain
    info[1] = popped
    empty = 1
    for x in range(W):
        if b[x, 0] != 0:
            empty = 0
    info[2] = empty
    return total


@njit(**JIT)
def resolve(b, mark, fall, info, start_chain):
    """Run a whole chain. info[0]=chain length reached, info[1]=blobs popped, info[2]=board empty.

    start_chain is the number of steps already done this turn (0 normally). Returns the score.
    """
    grp = np.empty(W * H, dtype=np.int16)
    chain = start_chain
    total = 0
    popped = 0
    while True:
        s, n = _find_pops_g(b, mark, chain + 1, grp)
        if n == 0:
            break
        chain += 1
        total += s
        popped += n
        remove_marked(b, mark)
        gravity(b, fall)
    info[0] = chain
    info[1] = popped
    empty = 1
    for x in range(W):
        if b[x, 0] != 0:
            empty = 0
    info[2] = empty
    return total


@njit(**LEAF)
def drop_garbage(b, hs, n, perm, fall):
    """Drop n garbage: full rows first, the remainder into the columns listed first in perm."""
    rows = n // W
    rem = n % W
    for x in range(W):
        for y in range(H):
            fall[x, y] = 0
    for i in range(W):
        x = perm[i]
        k = rows + (1 if i < rem else 0)
        for j in range(k):
            y = drop_blob(b, hs, x, GARBAGE)
            if y >= 0:
                fall[x, y] = H - y + j
    return rows + (1 if rem > 0 else 0)


@njit(**LEAF)
def count_blobs(b):
    n = 0
    for x in range(W):
        for y in range(H):
            if b[x, y] != 0:
                n += 1
    return n


@njit(**LEAF)
def legal_moves(hs, same, out):
    """Fill out[22] with 1 for every placement the piece can certainly reach. Returns the count.

    Conservative reachability: every column between the spawn column and both blobs' columns
    must leave the top visible row free. Same-colour pairs skip the mirrored duplicates.
    """
    lo = 2                              # walk outwards from the spawn column until a full column blocks the way
    while lo > 0 and hs[lo - 1] <= 11:
        lo -= 1
    hi = 2
    while hi < W - 1 and hs[hi + 1] <= 11:
        hi += 1
    n = 0
    for m in range(22):                 # out follows rules.MOVE_X / MOVE_ROT: 0-5, 6-10, 11-16, 17-21 by rotation
        out[m] = 0
    if hs[2] > 11:
        return 0
    for x in range(lo, hi + 1):
        out[x] = 1
        n += 1
        if not same:
            out[11 + x] = 1
            n += 1
        if x + 1 <= hi:
            out[6 + x] = 1
            n += 1
            if not same:
                out[16 + x + 1] = 1   # partner left of axis column x+1
                n += 1
    return n


def warmup():
    """Compile (or load from cache) every kernel function."""
    b = new_board()
    hs = np.zeros(W, dtype=np.int32)
    mark = np.zeros((W, H), dtype=np.int8)
    fall = np.zeros((W, H), dtype=np.int8)
    info = np.zeros(4, dtype=np.int32)
    get_heights(b, hs)
    place(b, hs, 2, 0, 1, 1)
    place(b, hs, 2, 1, 1, 1)
    resolve(b, mark, fall, info, 0)
    drop_garbage(b, hs, 7, np.arange(W, dtype=np.int8), fall)
    count_blobs(b)
    legal_moves(hs, False, np.zeros(22, dtype=np.int8))
