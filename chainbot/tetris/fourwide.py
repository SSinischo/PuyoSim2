"""Building a centre 4-wide the way players do, without searching.

The shape (Hard Drop wiki, "Combo Openers: Center 4 Wide"): two 3-wide towers (columns 1-3 and 8-10) and
the four centre columns empty but for a 3-cell residual at the bottom, so that every piece dropped in the
well later clears one line and leaves three cells again. Building it needs no lookahead beyond the next
piece, only the stacking rules every 4-wide player learns:

- make the residual first: the first piece that can put three cells in a bottom corner of the well (and its
  fourth on the tower beside it) does;
- stack each tower without holes: a piece goes where its underside meets the tower's surface exactly;
- keep both surfaces flat and friendly (steps of one, a surface most pieces can land on cleanly), feed the
  lower tower first, and look over the next pieces (with hold) so each of them has a clean place too.

The builder only plays while the field is such a build: no combo running, no garbage coming, the towers
below the target and clean, the well empty above its residual. Otherwise (and when no clean placement
exists) it returns None and the search plays: starting the combo, answering garbage, cleaning up.
"""
from __future__ import annotations

import numpy as np

from . import core as tc
from .rules import W, H, CELLS, I, O, T, S, Z, J, L

WELL = (3, 4, 5, 6)
LEFT = (0, 1, 2)
RIGHT = (7, 8, 9)
RESIDUAL = 3                   # cells kept in the well's bottom
TARGET = 16                    # tower height (rows) where the build is done and the search takes over


def _profiles():
    """Per piece and rotation: (columns dx, bottom dy per column, top dy per column, cells) relative to the
    rotation centre."""
    out = {}
    for p in range(7):
        for r in range(4):
            cells = [(int(CELLS[p, r, k, 0]), int(CELLS[p, r, k, 1])) for k in range(4)]
            xs = sorted({c[0] for c in cells})
            bot = {x: min(c[1] for c in cells if c[0] == x) for x in xs}
            top = {x: max(c[1] for c in cells if c[0] == x) for x in xs}
            # a column with a gap inside the piece itself would leave a hole: no tetromino has one
            out[p, r] = (xs, bot, top, cells)
    return out


PROF = _profiles()


def heights(b) -> list:
    hs = np.zeros(W, np.int32)
    tc.heights(np.ascontiguousarray(b, dtype=np.uint16), hs)
    return [int(v) for v in hs]


def clean_drops(hs, p):
    """Placements of piece p that land flush on the surface hs (no hole under any cell):
    [(rot, x, y, new heights, cells)]. y is the rotation centre's row. Orientations that cover the same
    cells are listed once."""
    out = []
    seen = set()
    for r in range(4):
        xs, bot, top, cells = PROF[p, r]
        for x in range(-min(xs), W - max(xs)):
            ys = {hs[x + dx] - bot[dx] for dx in xs}
            if len(ys) != 1:
                continue
            y = ys.pop()
            key = frozenset((x + cx, y + cy) for cx, cy in cells)
            if key in seen:
                continue
            seen.add(key)
            nh = list(hs)
            for dx in xs:
                nh[x + dx] = y + top[dx] + 1
            out.append((r, x, y, nh, key))
    return out


def tower_ok(hs, cols) -> bool:
    return max(hs[c] for c in cols) <= H - 2


def surface_cost(hs, cols) -> float:
    a, b, c = (hs[k] for k in cols)
    steps = (abs(a - b), abs(b - c))
    return sum(steps) * 1.0 + sum(max(0, s - 1) ** 2 for s in steps) * 3.0


_FIT = {}


def tower_fit(hs, cols) -> frozenset:
    """The piece types with a hole-free place on a 3-wide tower of these heights."""
    rel = tuple(min(4, max(-4, hs[k] - hs[cols[0]])) for k in cols)
    got = _FIT.get(rel)
    if got is None:
        base = 8
        hs3 = [base + v for v in rel]
        fit = set()
        for p in range(7):
            for r in range(4):
                xs, bot, top, cells = PROF[p, r]
                if max(xs) - min(xs) + 1 > 3:
                    continue
                if any(len({hs3[x + dx] - bot[dx] for dx in xs}) == 1 for x in range(-min(xs), 3 - max(xs))):
                    fit.add(p)
                    break
        got = _FIT[rel] = frozenset(fit)
    return got


def well_cells(b) -> int:
    n = 0
    for y in range(H):
        for x in WELL:
            n += (int(b[y]) >> x) & 1
    return n


def is_build(o) -> bool:
    """The field is a clean 4-wide build in progress (towers without holes, the well empty but for a residual
    in its bottom two rows) with nothing pressing: no combo running, no garbage coming."""
    if int(o.combo) >= 0 or int(o.pending) + int(o.incoming) > 0:
        return False
    if getattr(o, "opp_threat", 0):
        return False
    b = np.asarray(o.board)
    hs = heights(b)
    if min(hs[c] for c in LEFT + RIGHT) >= TARGET:
        return False
    # holes anywhere: not a clean build
    for x in range(W):
        for y in range(hs[x]):
            if not (int(b[y]) >> x) & 1:
                return False
    if well_cells(b) > RESIDUAL or any(hs[x] > 2 for x in WELL):
        return False
    return True


def _score(hs, nwell):
    """Lower is better."""
    lt = [hs[c] for c in LEFT]
    rt = [hs[c] for c in RIGHT]
    cost = surface_cost(hs, LEFT) + surface_cost(hs, RIGHT)
    # flexibility: every kind of piece should have a hole-free place on one tower or the other, and both
    # towers should take as many kinds as they can
    fl, fr = tower_fit(hs, LEFT), tower_fit(hs, RIGHT)
    cost += 9.0 * (7 - len(fl | fr)) + 1.0 * ((7 - len(fl)) + (7 - len(fr)))
    # feed the lower tower: the two rise together
    d = abs(sum(lt) - sum(rt)) / 3.0
    cost += 1.2 * d + 0.6 * max(0.0, d - 2.0) ** 2
    # the residual: three cells in the well's bottom, made as soon as a piece allows
    if nwell == RESIDUAL:
        cost -= 12.0
    return cost


def options(b, hs, p, nwell):
    """Clean placements of piece p for the build: on a tower, or the residual piece (three cells in the well's
    bottom corner and one on the tower beside it). [(cost, rot, x, y, nh, cells, nwell)]"""
    out = []
    for r, x, y, nh, cells in clean_drops(hs, p):
        inwell = [c for c in cells if c[0] in WELL]
        if inwell:
            if nwell or len(inwell) != RESIDUAL or any(c[1] > 1 for c in inwell):
                continue
            # a corner residual: its well cells against one tower, the piece's other cell on that tower
            side = LEFT if any(c[0] in LEFT for c in cells) else (RIGHT if any(c[0] in RIGHT for c in cells) else None)
            if side is None:
                continue
            nw = RESIDUAL
        else:
            nw = nwell
        if any(c[1] >= H - 2 for c in cells):
            continue
        if max(nh[c] for c in LEFT + RIGHT) > TARGET + 2:
            continue
        out.append((_score(nh, nw), r, x, y, nh, cells, nw))
    return out


def build_move(o, mg=None, use_hold=True):
    """The next piece of a 4-wide build: (TMove, plan [TMove]) or None when the field is not a build (or no
    clean placement exists)."""
    from .engine import TMove
    if not is_build(o):
        return None
    b = np.ascontiguousarray(o.board, dtype=np.uint16)
    hs = heights(b)
    nwell = well_cells(b)
    pieces = [int(o.piece)] + [int(q) for q in o.queue]
    can_hold = bool(o.can_hold) and use_hold and (o.rules is None or o.rules.hold)
    best = plan_clean(hs, nwell, pieces, int(o.hold), can_hold)
    if not best:
        return None
    mg = mg or tc.MoveGen()
    minis = bool(getattr(o.rules, "tspin_minis", True)) if o.rules is not None else True
    legal = {}
    for _, hflag, p, r, x, y in best[:12]:
        if p not in legal:
            legal[p] = {(mx, my, mr): ms for mx, my, mr, ms in mg.run(b, p, minis)}
        cells = frozenset(tc.piece_cells(p, r, x, y))
        # the move generator reports one orientation per cell set: find it
        for (mx, my, mr), ms in legal[p].items():
            if frozenset(tc.piece_cells(p, mr, mx, my)) == cells:
                mv = TMove(hflag, mx, my, mr, ms)
                return mv, [mv]
    return None


DEPTH = 4                      # pieces looked over (the current one and the queue)
BEAM = 10


def plan_clean(hs, nwell, pieces, hold, can_hold):
    """Rank the first placements by a small beam over the known pieces, every placement a clean one:
    [(cost, hold?, piece, rot, x, y)], best first. A line where some piece has no clean place costs DEAD per
    piece it cannot reach."""
    beam = [(0.0, tuple(hs), nwell, 0, hold, None)]
    depth = min(DEPTH, len(pieces))
    best = {}
    for ply in range(depth):
        nxt = []
        for cost, h, nw, qi, hd, first in beam:
            cur = pieces[qi] if qi < len(pieces) else -1
            opts = [] if cur < 0 else [(False, cur, qi + 1, hd)]
            if cur >= 0 and (can_hold or ply > 0):
                if hd >= 0 and hd != cur:
                    opts.append((True, hd, qi + 1, cur))
                elif hd < 0 and qi + 1 < len(pieces):
                    opts.append((True, pieces[qi + 1], qi + 2, cur))
            n0 = len(nxt)
            for hflag, p, nqi, nhd in opts:
                for c, r, x, y, nh, cells, nw2 in options(None, list(h), p, nw):
                    mv = first if first is not None else (hflag, p, r, x, y)
                    nxt.append((cost + c * (1.0 if ply == 0 else 0.6) + (0.2 if hflag else 0.0), tuple(nh), nw2,
                                nqi, nhd, mv))
            if len(nxt) == n0 and first is not None and cur >= 0:
                best[first] = min(best.get(first, 1e9), cost + DEAD * (depth - ply))   # a dead end
        if not nxt:
            break
        nxt.sort(key=lambda t: t[0])
        per, beam = {}, []
        for t in nxt:                          # a few lines per first move, so one start cannot crowd out others
            if per.get(t[5], 0) < 3:
                per[t[5]] = per.get(t[5], 0) + 1
                beam.append(t)
                if len(beam) >= BEAM * 3:
                    break
        for t in beam:
            best[t[5]] = min(best.get(t[5], 1e9), t[0] + DEAD * (depth - 1 - ply))
    return sorted(((c, *mv) for mv, c in best.items()), key=lambda t: t[0])


DEAD = 60.0
