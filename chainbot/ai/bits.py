"""Bitboard form of the Puyo field for the search: the same rules as ``chainbot.core``, many times faster.

A field is six uint64 words: the three bits of every cell's value (0 empty, 1-5 the colours, 6 garbage), two words
per bit. The first word of a bit holds columns 0-3, the second columns 4-5, 16 bits per column, row 0 in the lowest
bit (13 rows are used: 12 visible and the hidden one). With that layout the groups of four of every colour are found
in one pass, without a loop over the colours, and a column falls with one extract / deposit instruction pair per bit
(BMI2 pext / pdep).

The rules kernel in ``chainbot.core`` stays the reference; the tests play random fields through both and
compare every board, score and chain length.
"""
from __future__ import annotations

import numpy as np

from ..core import njit, LEAF, HAVE_NUMBA
from ..rules import W, H, CHAIN_POWER, COLOR_BONUS, GROUP_BONUS

U = np.uint64
NW = 6                                   # words per field
# Where a cell lives. Each bit of the cells' values has two words with 16 bits per column:
#
#   b[0], b[2], b[4]:  | column 3 | column 2 | column 1 | column 0 |     in a column, row 0 is the lowest bit
#   b[1], b[3], b[5]:  |    -     |    -     | column 5 | column 4 |
#
# So one row up is << 1 and one column to the right << 16; from column 3 to column 4 the bits change words (>> 48).
# A colour is a pattern over the three planes: green = 2 = 010 has its cells in b[2:4] only. (docs/guide, lesson 11)
U0, U1, U16, U32, U48 = U(0), U(1), U(16), U(32), U(48)
LANE = U(0xFFFF)
VLO, VHI = U(0x0FFF0FFF0FFF0FFF), U(0x0FFF0FFF)      # visible rows


# ----------------------------------------------------------------------------- machine instructions
def _software_pext(a, m):
    """Extract: the bits of a that m selects, pushed together at the low end."""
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
    """Deposit, the inverse: the low bits of a, dealt out to the positions set in m."""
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

    @intrinsic
    def mulhi(typingctx, a, b):
        """The upper half of the 128-bit product."""
        def codegen(context, builder, sig, args):
            i128 = ir.IntType(128)
            p = builder.mul(builder.zext(args[0], i128), builder.zext(args[1], i128))
            return builder.trunc(builder.lshr(p, ir.Constant(i128, 64)), ir.IntType(64))
        return types.uint64(types.uint64, types.uint64), codegen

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
        pext = njit(**LEAF)(_software_pext)
        pdep = njit(**LEAF)(_software_pdep)
else:  # pragma: no cover - plain Python fallback
    pext, pdep = _software_pext, _software_pdep

    def popc(a):
        return bin(int(a)).count("1")

    def clz(a):
        return 64 - int(a).bit_length()

    def ctz(a):
        a = int(a)
        return 64 if a == 0 else (a & -a).bit_length() - 1

    def mulhi(a, b):
        return U((int(a) * int(b)) >> 64)


@njit(**LEAF)
def mix(a, b):
    """Two words -> one, every bit of either reaching all of it: both halves of the 128-bit product. For hashes; a
    chain of multiply and shift steps let similar fields collide."""
    return (a * b) ^ mulhi(a, b)


# ----------------------------------------------------------------------------- the best of many
@njit(**LEAF)
def kth_largest(vals, n, k, tmp):
    """A threshold that at least min(n, k) of vals[:n] reach (quickselect on a copy). A beam keeps a few hundred of
    several thousand candidates: finding the cut takes linear time, sorting them all would not."""
    if n <= k:
        return -1e300
    for i in range(n):
        tmp[i] = vals[i]
    lo = 0
    hi = n - 1
    kk = k - 1                              # position in descending order
    while lo < hi:
        mid = (lo + hi) >> 1
        a = tmp[lo]
        b = tmp[mid]
        c = tmp[hi]
        piv = max(min(a, b), min(max(a, b), c))
        i = lo
        j = hi
        while i <= j:
            while tmp[i] > piv:
                i += 1
            while tmp[j] < piv:
                j -= 1
            if i <= j:
                t = tmp[i]
                tmp[i] = tmp[j]
                tmp[j] = t
                i += 1
                j -= 1
        if kk <= j:
            hi = j
        elif kk >= i:
            lo = i
        else:
            break
    return tmp[kk]


@njit(**LEAF)
def sort_best_first(idx, n, vals):
    """Order the indices idx[:n] by their values, largest first; equal values keep the order of the indices."""
    gap = 1
    while gap < n // 3:
        gap = 3 * gap + 1
    while gap > 0:
        for i in range(gap, n):
            a = idx[i]
            v = vals[a]
            j = i
            while j >= gap:
                c = idx[j - gap]
                if vals[c] > v or (vals[c] == v and c < a):
                    break
                idx[j] = c
                j -= gap
            idx[j] = a
        gap //= 3


# ----------------------------------------------------------------------------- conversion
@njit(**LEAF)
def from_board(b, out):
    """int8 (W, H) field -> words."""
    for i in range(NW):
        out[i] = U0
    for x in range(W):
        for y in range(H):
            c = int(b[x, y])
            bit = U1 << U((x & 3) * 16 + y)
            for k in range(3):
                if (c >> k) & 1:
                    out[2 * k + (x >> 2)] |= bit


@njit(**LEAF)
def to_board(p, b):
    """Words -> int8 (W, H) field."""
    for x in range(W):
        for y in range(H):
            sh = U((x & 3) * 16 + y)
            c = 0
            for k in range(3):
                c |= int((p[2 * k + (x >> 2)] >> sh) & U1) << k
            b[x, y] = c


# ----------------------------------------------------------------------------- reading a field
@njit(**LEAF)
def colour(b, c):
    """The cells of colour c."""
    lo = b[0] if c & 1 else ~b[0]
    hi = b[1] if c & 1 else ~b[1]
    lo &= b[2] if c & 2 else ~b[2]
    hi &= b[3] if c & 2 else ~b[3]
    lo &= b[4] if c & 4 else ~b[4]
    hi &= b[5] if c & 4 else ~b[5]
    return lo, hi


@njit(**LEAF)
def garbage(b):
    return b[2] & b[4], b[3] & b[5]


@njit(**LEAF)
def bit_heights(b, hs):
    """Column heights of a settled field."""
    lo = b[0] | b[2] | b[4]
    hi = b[1] | b[3] | b[5]
    hs[0] = popc(lo & LANE)
    hs[1] = popc((lo >> U16) & LANE)
    hs[2] = popc((lo >> U32) & LANE)
    hs[3] = popc(lo >> U48)
    hs[4] = popc(hi & LANE)
    hs[5] = popc((hi >> U16) & LANE)


@njit(**LEAF)
def neighbours(lo, hi):
    """Cells next to a set of cells (mask the result with the cells that may count)."""
    a = (lo << U1) | (lo >> U1) | (lo << U16) | (lo >> U16) | (hi << U48)
    b = (hi << U1) | (hi >> U1) | (hi << U16) | (hi >> U16) | (lo >> U48)
    return a, b


@njit(**LEAF)
def same_colour(b):
    """The visible blobs with a blob of their own colour below them (first two words) and to their left (last two)."""
    a0, b0, a1, b1, a2, b2 = b[0], b[1], b[2], b[3], b[4], b[5]
    ca = (a0 | a1 | a2) & ~(a1 & a2) & VLO                       # coloured (garbage is 6), visible
    cb = (b0 | b1 | b2) & ~(b1 & b2) & VHI
    # x ^ (x << 1) is set where a cell's bit differs from the one below it: two cells have the same colour when that
    # is clear in all three planes. The same with << 16 for the cell to the left
    u = ca & (ca << U1) & ~((a0 ^ (a0 << U1)) | (a1 ^ (a1 << U1)) | (a2 ^ (a2 << U1)))
    v = cb & (cb << U1) & ~((b0 ^ (b0 << U1)) | (b1 ^ (b1 << U1)) | (b2 ^ (b2 << U1)))
    r = ca & (ca << U16) & ~((a0 ^ (a0 << U16)) | (a1 ^ (a1 << U16)) | (a2 ^ (a2 << U16)))
    s = cb & ((cb << U16) | (ca >> U48)) & ~((b0 ^ ((b0 << U16) | (a0 >> U48))) | (b1 ^ ((b1 << U16) | (a1 >> U48)))
                                             | (b2 ^ ((b2 << U16) | (a2 >> U48))))
    return u, v, r, s


@njit(**LEAF)
def linked(lo, hi, u, v, r, s):
    """Blobs next to one of the cells lo / hi and of its colour; u, v, r, s from same_colour."""
    a = ((lo << U1) & u) | ((lo & u) >> U1) | ((lo << U16) & r) | ((lo & r) >> U16) | ((hi & s) << U48)
    b = ((hi << U1) & v) | ((hi & v) >> U1) | (((hi << U16) | (lo >> U48)) & s) | ((hi & s) >> U16)
    return a, b


@njit(**LEAF)
def two_or_three(u, v, r, s):
    """(blobs with two or more neighbours of their own colour, blobs with three or more), two words each."""
    d, e = u >> U1, v >> U1                      # u: linked to the blob below, d: to the one above
    l, m = (r >> U16) | (s << U48), s >> U16     # r: linked to the left, l: to the right
    # both / either of the vertical links (va, vo) and of the horizontal ones (ha, ho); w and k are the second words.
    # Two or more links: both of one direction, or one of each. Three or more: both of one and one of the other
    va, vo, ha, ho = u & d, u | d, r & l, r | l
    wa, wo, ka, ko = v & e, v | e, s & m, s | m
    return va | ha | (vo & ho), wa | ka | (wo & ko), (va & ho) | (ha & vo), (wa & ko) | (ka & wo)


# ----------------------------------------------------------------------------- rules
@njit(**LEAF)
def split_bonus(lo, hi):
    """Group bonus of a set of popping cells of one colour that may hold several groups."""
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


@njit(**LEAF)
def lanes_lo(k):
    """Column masks filled from the bottom with as many cells as each column of k holds."""
    a = (U1 << U(popc(k & LANE))) - U1
    b = (U1 << U(popc((k >> U16) & LANE))) - U1
    c = (U1 << U(popc((k >> U32) & LANE))) - U1
    d = (U1 << U(popc(k >> U48))) - U1
    return a | (b << U16) | (c << U32) | (d << U48)


@njit(**LEAF)
def lanes_hi(k):
    a = (U1 << U(popc(k & LANE))) - U1
    b = (U1 << U(popc((k >> U16) & LANE))) - U1
    return a | (b << U16)


@njit(**LEAF)
def settle(b, rlo, rhi):
    """Take the cells rlo / rhi off the field and let everything above them fall."""
    # k: the cells that stay, d: where they end up, every column filled from the bottom. Extracting a plane at k lines
    # up its bits in column and row order; depositing them at d deals each column its own bits back, without the holes
    if rlo != U0:
        k = (b[0] | b[2] | b[4]) & ~rlo
        d = lanes_lo(k)
        for i in range(0, NW, 2):
            b[i] = pdep(pext(b[i], k), d)
    if rhi != U0:
        k = (b[1] | b[3] | b[5]) & ~rhi
        d = lanes_hi(k)
        for i in range(1, NW, 2):
            b[i] = pdep(pext(b[i], k), d)


@njit(**LEAF)
def chain(b, start):
    """Run a whole chain on the field. Returns (score, chain length reached, blobs popped).

    start: links already done this turn (0 normally)."""
    n = start
    total = 0
    popped = 0
    while True:
        # In a group of four or more either a blob has three neighbours or two neighbouring blobs have two each;
        # every other blob of the group touches one of those. (Without a blob of three the group is a path or a ring,
        # and a path of four has two blobs in its middle. Three blobs can never look like that: a grid has no
        # triangles.) So three passes over whole fields find every popping blob, and no flood fill is needed
        u, v, r, s = same_colour(b)
        ta, tb, qa, qb = two_or_three(u, v, r, s)
        if (ta | tb) == U0:
            break
        na, nb = linked(ta, tb, u, v, r, s)
        qa |= ta & na
        qb |= tb & nb
        if (qa | qb) == U0:
            break
        na, nb = linked(qa, qb, u, v, r, s)
        qa |= na
        qb |= nb
        cnt = popc(qa) + popc(qb)
        if cnt < 8:                              # a single group
            bonus = int(GROUP_BONUS[cnt])
        else:
            bonus = 0
            ncol = 0
            for c in range(1, 6):
                lo, hi = colour(b, c)
                lo &= qa
                hi &= qb
                k = popc(lo) + popc(hi)
                if k:
                    ncol += 1
                    bonus += GROUP_BONUS[k] if k < 8 else split_bonus(lo, hi)
            bonus += COLOR_BONUS[ncol]
        n += 1
        popped += cnt
        bonus += CHAIN_POWER[n - 1 if n < 25 else 23]
        if bonus < 1:
            bonus = 1
        elif bonus > 999:
            bonus = 999
        total += 10 * cnt * bonus
        ga, gb = garbage(b)
        if (ga | gb) != U0:
            na, nb = neighbours(qa, qb)
            qa |= na & ga & VLO
            qb |= nb & gb & VHI
        settle(b, qa, qb)
    return total, n, popped


@njit(**LEAF)
def put(b, hs, x, c):
    """Drop one blob into a column; above the hidden row it vanishes."""
    h = hs[x]
    if h < H:
        bit = U1 << U((x & 3) * 16 + h)
        for k in range(3):
            if (c >> k) & 1:
                b[2 * k + (x >> 2)] |= bit
        hs[x] = h + 1


@njit(**LEAF)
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


@njit(**LEAF)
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
            cells = ((U1 << U(t)) - (U1 << U(h))) << U((x & 3) * 16)
            b[2 + (x >> 2)] |= cells                # garbage is 6: the second and the third bit
            b[4 + (x >> 2)] |= cells
            hs[x] = t


@njit(**LEAF)
def field_hash(b):
    """Hash of a field (never 0)."""
    h = (mix(b[0] ^ U(0xA0761D6478BD642F), b[1] ^ U(0xE7037ED1A0B428DB))
         ^ mix(b[2] ^ U(0x8EBC6AF09C88C6E3), b[3] ^ U(0x589965CC75374CC3))
         ^ mix(b[4] ^ U(0x1D8E4E27C47D124F), b[5] ^ U(0xEB44ACCAB455D165)))
    return h if h != U0 else U1
