"""Bitboard form of the Puyo field for the search: the same rules as ``chainbot.core``, many times faster.

A field is twelve uint64 words. Plane p occupies words 2p and 2p + 1; plane 0 is garbage, planes 1..5
are the colours. The first word of a plane holds columns 0-3, the second columns 4-5, 16 bits per
column, row 0 in the lowest bit (13 rows are used: 12 visible and the hidden one). With that layout a
whole colour is tested for groups of four with a handful of shifts, and a column falls with one
extract / deposit instruction pair (BMI2 pext / pdep).

The rules kernel in ``chainbot.core`` stays the reference; the tests play random fields through both and
compare every board, score and chain length.
"""
from __future__ import annotations

import numpy as np

from ..core import njit, JIT, HAVE_NUMBA
from ..rules import W, H, VIS, GARBAGE, CHAIN_POWER, COLOR_BONUS, GROUP_BONUS

U = np.uint64
NW = 12                                  # words per field
U0, U1, U16, U32, U48 = U(0), U(1), U(16), U(32), U(48)
LANE = U(0xFFFF)
VLO, VHI = U(0x0FFF0FFF0FFF0FFF), U(0x0FFF0FFF)      # visible rows
ALO, AHI = U(0x1FFF1FFF1FFF1FFF), U(0x1FFF1FFF)      # every stored row


# ----------------------------------------------------------------------------- machine instructions
def _software_pext(a, m):
    r = U0
    k = U0
    while m != U0:
        b = m & (~m + U1)
        if (a & b) != U0:
            r |= U1 << k
        k += U1
        m &= m - U1
    return r


def _software_pdep(a, m):
    r = U0
    k = U0
    while m != U0:
        b = m & (~m + U1)
        if ((a >> k) & U1) != U0:
            r |= b
        k += U1
        m &= m - U1
    return r


def _has_bmi2() -> bool:
    try:
        import llvmlite.binding as llvm
        return bool(llvm.get_host_cpu_features().get("bmi2", False))
    except Exception:
        return False


HAVE_BMI2 = HAVE_NUMBA and _has_bmi2()

if HAVE_NUMBA:
    from llvmlite import ir
    from numba.core import types, cgutils
    from numba.extending import intrinsic

    @intrinsic
    def popc(typingctx, a):
        """Number of set bits (int64)."""
        def codegen(context, builder, sig, args):
            return builder.ctpop(args[0])
        return types.int64(types.uint64), codegen

    @intrinsic
    def ctz(typingctx, a):
        """Index of the lowest set bit (64 for 0)."""
        def codegen(context, builder, sig, args):
            return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))
        return types.int64(types.uint64), codegen

    @intrinsic
    def clz(typingctx, a):
        """Leading zeros (64 for 0), so 64 - clz(a) is the height of a column of cells."""
        def codegen(context, builder, sig, args):
            return builder.ctlz(args[0], ir.Constant(ir.IntType(1), 0))
        return types.int64(types.uint64), codegen

    if HAVE_BMI2:
        def _bmi(name):
            def codegen(context, builder, sig, args):
                i64 = ir.IntType(64)
                fn = cgutils.get_or_insert_function(builder.module, ir.FunctionType(i64, [i64, i64]), name)
                return builder.call(fn, args)
            return codegen

        @intrinsic
        def pext(typingctx, a, m):
            return types.uint64(types.uint64, types.uint64), _bmi("llvm.x86.bmi.pext.64")

        @intrinsic
        def pdep(typingctx, a, m):
            return types.uint64(types.uint64, types.uint64), _bmi("llvm.x86.bmi.pdep.64")
    else:
        pext = njit(**JIT)(_software_pext)
        pdep = njit(**JIT)(_software_pdep)
else:  # pragma: no cover - plain Python fallback
    pext, pdep = _software_pext, _software_pdep

    def popc(a):
        return bin(int(a)).count("1")

    def clz(a):
        return 64 - int(a).bit_length()

    def ctz(a):
        a = int(a)
        return 64 if a == 0 else (a & -a).bit_length() - 1


# ----------------------------------------------------------------------------- conversion
@njit(**JIT)
def from_board(b, out):
    """int8 (W, H) field -> words."""
    for i in range(NW):
        out[i] = U0
    for x in range(W):
        w = x >> 2
        sh = (x & 3) * 16
        for y in range(H):
            c = int(b[x, y])
            if c > 0:
                p = 0 if c == GARBAGE else c
                out[2 * p + w] |= U1 << U(sh + y)


@njit(**JIT)
def to_board(p, b):
    """Words -> int8 (W, H) field."""
    for x in range(W):
        w = x >> 2
        sh = (x & 3) * 16
        for y in range(H):
            bit = U1 << U(sh + y)
            c = 0
            for k in range(6):
                if (p[2 * k + w] & bit) != U0:
                    c = GARBAGE if k == 0 else k
            b[x, y] = c


@njit(**JIT)
def bit_heights(b, nc, hs):
    """Column heights of a settled field."""
    lo = b[0]
    hi = b[1]
    for c in range(1, nc + 1):
        lo |= b[2 * c]
        hi |= b[2 * c + 1]
    hs[0] = popc(lo & LANE)
    hs[1] = popc((lo >> U16) & LANE)
    hs[2] = popc((lo >> U(32)) & LANE)
    hs[3] = popc(lo >> U48)
    hs[4] = popc(hi & LANE)
    hs[5] = popc((hi >> U16) & LANE)


# ----------------------------------------------------------------------------- rules
@njit(**JIT)
def neighbours(lo, hi):
    """Cells next to a set of cells (mask the result with the cells that may count)."""
    a = (lo << U1) | (lo >> U1) | (lo << U16) | (lo >> U16) | (hi << U48)
    b = (hi << U1) | (hi >> U1) | (hi << U16) | (hi >> U16) | (lo >> U48)
    return a, b


@njit(**JIT)
def groups4(lo, hi):
    """The cells of one colour (visible rows) that belong to groups of four or more.

    In a group of four or more either a cell has three neighbours or two neighbouring cells have two
    each; every other cell of the group touches one of those."""
    ua = lo & (lo << U1)
    da = lo & (lo >> U1)
    ra = lo & (lo << U16)
    la = lo & ((lo >> U16) | (hi << U48))
    ub = hi & (hi << U1)
    db = hi & (hi >> U1)
    rb = hi & ((hi << U16) | (lo >> U48))
    lb = hi & (hi >> U16)
    va = ua & da
    vo = ua | da
    ha = ra & la
    ho = ra | la
    t2 = va | ha | (vo & ho)
    t3 = (va & ho) | (ha & vo)
    wa = ub & db
    wo = ub | db
    ga = rb & lb
    go = rb | lb
    s2 = wa | ga | (wo & go)
    s3 = (wa & go) | (ga & wo)
    if (t2 | s2) == U0:
        return U0, U0
    a, b = neighbours(t2, s2)
    sa = t3 | (t2 & a)
    sb = s3 | (s2 & b)
    if (sa | sb) == U0:
        return U0, U0
    a, b = neighbours(sa, sb)
    return sa | (a & lo), sb | (b & hi)


@njit(**JIT)
def split_bonus(lo, hi):
    """Group bonus of a set of popping cells that may hold several groups."""
    gb = 0
    while (lo | hi) != U0:
        if lo != U0:
            a = lo & (~lo + U1)
            b = U0
        else:
            a = U0
            b = hi & (~hi + U1)
        while True:
            na, nb = neighbours(a, b)
            na = a | (na & lo)
            nb = b | (nb & hi)
            if na == a and nb == b:
                break
            a = na
            b = nb
        n = popc(a) + popc(b)
        gb += GROUP_BONUS[n if n < 11 else 11]
        lo &= ~a
        hi &= ~b
    return gb


@njit(**JIT)
def lanes_lo(k):
    """Column masks filled from the bottom with as many cells as each column of k holds."""
    a = (U1 << U(popc(k & LANE))) - U1
    b = (U1 << U(popc((k >> U16) & LANE))) - U1
    c = (U1 << U(popc((k >> U(32)) & LANE))) - U1
    d = (U1 << U(popc(k >> U48))) - U1
    return a | (b << U16) | (c << U(32)) | (d << U48)


@njit(**JIT)
def lanes_hi(k):
    a = (U1 << U(popc(k & LANE))) - U1
    b = (U1 << U(popc((k >> U16) & LANE))) - U1
    return a | (b << U16)


@njit(**JIT)
def settle(b, nc, rlo, rhi):
    """Take the cells rlo / rhi off the field and let everything above them fall."""
    olo = b[0]
    ohi = b[1]
    for c in range(1, nc + 1):
        olo |= b[2 * c]
        ohi |= b[2 * c + 1]
    klo = olo & ~rlo
    khi = ohi & ~rhi
    if rlo != U0:
        dlo = lanes_lo(klo)
        for c in range(nc + 1):
            w = b[2 * c]
            if w != U0:
                b[2 * c] = pdep(pext(w, klo), dlo)
    if rhi != U0:
        dhi = lanes_hi(khi)
        for c in range(nc + 1):
            w = b[2 * c + 1]
            if w != U0:
                b[2 * c + 1] = pdep(pext(w, khi), dhi)


@njit(**JIT)
def settle_floating(b):
    """Let a field with gaps (one read in the middle of a chain) fall into place."""
    lo = U0
    hi = U0
    for c in range(6):
        lo |= b[2 * c]
        hi |= b[2 * c + 1]
    dlo = lanes_lo(lo)
    dhi = lanes_hi(hi)
    for c in range(6):
        b[2 * c] = pdep(pext(b[2 * c], lo), dlo)
        b[2 * c + 1] = pdep(pext(b[2 * c + 1], hi), dhi)


@njit(**JIT)
def chain(b, nc, start):
    """Run a whole chain on the field. Returns (score, chain length reached, blobs popped).

    start: links already done this turn (0 normally)."""
    n = start
    total = 0
    popped = 0
    while True:
        alo = U0
        ahi = U0
        cnt = 0
        ncol = 0
        gb = 0
        for c in range(1, nc + 1):
            lo, hi = groups4(b[2 * c] & VLO, b[2 * c + 1] & VHI)
            if (lo | hi) != U0:
                k = popc(lo) + popc(hi)
                ncol += 1
                cnt += k
                gb += GROUP_BONUS[k] if k < 8 else split_bonus(lo, hi)
                alo |= lo
                ahi |= hi
        if cnt == 0:
            break
        n += 1
        popped += cnt
        bonus = CHAIN_POWER[n - 1 if n < 25 else 23] + COLOR_BONUS[ncol] + gb
        if bonus < 1:
            bonus = 1
        elif bonus > 999:
            bonus = 999
        total += 10 * cnt * bonus
        if (b[0] | b[1]) != U0:
            nlo, nhi = neighbours(alo, ahi)
            alo |= nlo & b[0] & VLO
            ahi |= nhi & b[1] & VHI
        settle(b, nc, alo, ahi)
    return total, n, popped


@njit(**JIT)
def put(b, hs, x, c):
    """Drop one blob (plane c) into a column; above the hidden row it vanishes."""
    h = hs[x]
    if h < H:
        b[2 * c + (x >> 2)] |= U1 << U((x & 3) * 16 + h)
        hs[x] = h + 1


@njit(**JIT)
def put_pair(b, hs, x, rot, ca, cc):
    """Lock a pair (see core.place)."""
    if rot == 0:
        put(b, hs, x, ca)
        put(b, hs, x, cc)
    elif rot == 2:
        put(b, hs, x, cc)
        put(b, hs, x, ca)
    elif rot == 1:
        put(b, hs, x, ca)
        put(b, hs, x + 1, cc)
    else:
        put(b, hs, x, ca)
        put(b, hs, x - 1, cc)


@njit(**JIT)
def put_garbage(b, hs, n, perm):
    """n garbage falls: full rows, then the rest into the columns listed first in perm."""
    rows = n // W
    rem = n % W
    for i in range(W):
        x = int(perm[i])
        k = rows + (1 if i < rem else 0)
        h = hs[x]
        t = h + k
        if t > H:
            t = H
        if t > h:
            b[x >> 2] |= ((U1 << U(t)) - (U1 << U(h))) << U((x & 3) * 16)
            hs[x] = t


@njit(**JIT)
def pops_colour(b, c):
    lo, hi = groups4(b[2 * c] & VLO, b[2 * c + 1] & VHI)
    return (lo | hi) != U0


@njit(**JIT)
def field_hash(b, nc):
    """Hash of a field (never 0)."""
    h = U(0x9E3779B97F4A7C15)
    g = U(0xC2B2AE3D27D4EB4F)
    for c in range(nc + 1):
        h = (h ^ b[2 * c]) * U(0xFF51AFD7ED558CCD)
        h ^= h >> U(32)
        g = (g ^ b[2 * c + 1]) * U(0xC4CEB9FE1A85EC53)
        g ^= g >> U(29)
    h ^= (g << U(7)) ^ (g >> U(3))
    h *= U(0x9FB21C651E98DF25)
    h ^= h >> U(28)
    if h == U0:
        h = U1
    return h
