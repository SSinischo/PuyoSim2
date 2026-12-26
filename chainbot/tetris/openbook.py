"""The opening book: named Tetris openers as building patterns, followed the way a player follows them.

A player who opens with TKI does not search: they look at the bag, pick the opener it suits (and the side),
put each piece in its place, hold the piece that cannot go in yet (often the T, until its slot is ready),
and switch to another opener their field still fits when the pieces come in a bad order.

Book (openbook.json, built by tools/build_openbook.py from the boards in openers.json): each opener is a set
of stages. A stage is a drawing of the field: cells marked X are what the earlier stages left (they must be
on the field) and each group of four letters is a slot, the exact cells one piece of that type fills. A
stage's rows that end up full clear as they fill (the T-spin of a TSD, the last piece of a perfect clear),
and a stage whose leftovers are another stage's X cells continues into it. Every stage was checked to be
buildable with the game's own movement (each piece resting and reachable from the spawn, the T-spins
entered by a rotation) when the book was built; mirrors are added here.

Following the book is stateless: a field fits a stage when it is the stage's X cells plus whole slots (with
the rows that filled already cleared), so the bots, the hints and a human's field all read the same way.
For the stages the field fits, a small search over the known pieces (current, hold, the queue, and the
bag's last piece when it is certain) finds the longest run of placements that each fill a slot, holding
when that helps; the best run decides the move. Every placement is checked against the real move
generator, so a planned move is always one the piece can reach.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field

import numpy as np

from . import core as tc
from .rules import W, H, I, O, T, S, Z, J, L, PIECE_NAMES, TS_NONE, TS_FULL, TS_MINI

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "openbook.json")
ROW = (1 << W) - 1
COMPLETE = 100                     # run length credited to a plan that finishes its stage
MIRROR_PIECE = {I: I, O: O, T: T, S: Z, Z: S, J: L, L: J}


# ----------------------------------------------------------------------------- masks
# A field as one Python int: bit 10*y + x for the cell at column x, row y.
def board_mask(board) -> int:
    m = 0
    for y, r in enumerate(np.asarray(board).reshape(-1)):
        if r:
            m |= int(r) << (W * y)
    return m


def mask_board(m: int) -> np.ndarray:
    b = np.zeros(H, np.uint16)
    y = 0
    while m:
        b[y] = m & ROW
        m >>= W
        y += 1
    return b


def piece_mask(p, rot, x, y) -> int:
    m = 0
    for cx, cy in tc.piece_cells(p, rot, x, y):
        if not (0 <= cx < W and 0 <= cy < H):
            return -1
        m |= 1 << (W * cy + cx)
    return m


def drop_rows(m: int, rows: int) -> int:
    """The mask with the rows in ``rows`` (bit r = row r) taken out and everything above moved down."""
    r = 0
    while rows >> r:
        if (rows >> r) & 1:
            low = m & ((1 << (W * r)) - 1)
            m = low | ((m >> (W * (r + 1))) << (W * r))
            rows = (rows & ((1 << r) - 1)) | ((rows >> (r + 1)) << r)
            continue
        r += 1
    return m


def mirror_mask(m: int) -> int:
    out = 0
    y = 0
    while m:
        row = m & ROW
        out |= int(f"{row:0{W}b}"[::-1], 2) << (W * y)
        m >>= W
        y += 1
    return out


def popcount(m: int) -> int:
    return bin(m).count("1")


def full_rows(m: int) -> int:
    rows, y = 0, 0
    while m >> (W * y):
        if (m >> (W * y)) & ROW == ROW:
            rows |= 1 << y
        y += 1
    return rows


def rows_text(m: int, slots=(), height=None) -> list:
    """Bottom-first rows of a stage drawing (X for fixed cells, piece letters for slots)."""
    allm = m
    for _, sm in slots:
        allm |= sm
    hgt = height or max(1, (allm.bit_length() + W - 1) // W)
    grid = [["X" if (m >> (W * y + x)) & 1 else "." for x in range(W)] for y in range(hgt)]
    for p, sm in slots:
        for y in range(hgt):
            for x in range(W):
                if (sm >> (W * y + x)) & 1:
                    grid[y][x] = PIECE_NAMES[p]
    return ["".join(r) for r in grid]


# ----------------------------------------------------------------------------- drawings -> slots
_SHAPES = {}


def _shapes(p):
    """Distinct cell sets of a piece, normalised to their lowest-left cell: [(cells, dx, dy, rot)]."""
    if p not in _SHAPES:
        seen, out = set(), []
        for rot in range(4):
            cells = tc.piece_cells(p, rot, 0, 0)
            mx = min(c[0] for c in cells)
            my = min(c[1] for c in cells)
            norm = tuple(sorted((c[0] - mx, c[1] - my) for c in cells))
            if norm not in seen:
                seen.add(norm)
                out.append(norm)
        _SHAPES[p] = out
    return _SHAPES[p]


def decompose(rows) -> tuple | None:
    """(fixed mask, [(piece, mask)]) for a bottom-first drawing, or None when a letter's cells do not split
    into whole pieces of that letter."""
    fixed = 0
    by_letter = {}
    for y, r in enumerate(rows):
        for x, c in enumerate(r[:W]):
            if c == ".":
                continue
            if c in ("X", "G"):
                fixed |= 1 << (W * y + x)
            elif c in PIECE_NAMES:
                by_letter.setdefault(PIECE_NAMES.index(c), set()).add((x, y))
            else:
                return None
    slots = []
    for p, cells in sorted(by_letter.items()):
        if len(cells) % 4:
            return None
        parts = _cover(p, set(cells))
        if parts is None:
            return None
        for part in parts:
            slots.append((p, sum(1 << (W * y + x) for x, y in part)))
    return fixed, slots


def _cover(p, cells):
    if not cells:
        return []
    x0, y0 = min(cells, key=lambda c: (c[1], c[0]))          # the lowest-left cell starts some piece
    for shape in _shapes(p):
        # the shape cell that lands on (x0, y0) must be the shape's own lowest-left cell
        sx, sy = min(shape, key=lambda c: (c[1], c[0]))
        part = {(x0 + cx - sx, y0 + cy - sy) for cx, cy in shape}
        if part <= cells:
            rest = _cover(p, cells - part)
            if rest is not None:
                return [part] + rest
    return None


# ----------------------------------------------------------------------------- placements
class Placer:
    """Which placement (x, y, rot, spin) fills an exact set of cells, from the real move generator."""

    def __init__(self, minis=True):
        self.mg = tc.MoveGen()
        self.minis = minis
        self.cache = {}
        self.lock = threading.Lock()          # the move generator's scratch buffers are per object

    def options(self, b: np.ndarray, p: int) -> dict:
        key = (b.tobytes(), p)
        got = self.cache.get(key)
        if got is None:
            got = {}
            with self.lock:
                found = self.mg.run(b, p, self.minis)
            for x, y, rot, spin in found:
                m = piece_mask(p, rot, x, y)
                got.setdefault(m, []).append((x, y, rot, spin))
            if len(self.cache) > 20000:
                self.cache.clear()
            self.cache[key] = got
        return got

    def find(self, b: np.ndarray, p: int, m: int, clears: bool):
        """The placement filling mask m: a T that clears lines twists in (a T-spin) when it can, any other
        piece goes in plainly when it can."""
        opts = self.options(b, p).get(m)
        if not opts:
            return None
        if p == T and clears:
            rank = {TS_FULL: 0, TS_MINI: 1, TS_NONE: 2}
        else:
            rank = {TS_NONE: 0, TS_MINI: 1, TS_FULL: 2}
        return min(opts, key=lambda o: rank.get(o[3], 3))


def spin_slots(fixed, slots) -> set:
    """The T slots of a T-spin: a T whose cells touch rows the drawing fills. That T goes in last, twisting
    in and clearing them (no other piece may complete those rows first)."""
    allm = fixed
    for _, m in slots:
        allm |= m
    rows = full_rows(allm)
    out = {}
    for i, (p, m) in enumerate(slots):
        k = sum(1 for r in range(H) if (rows >> r) & 1 and (m >> (W * r)) & ROW)
        if p == T and k:
            out[i] = k                      # rows it must clear (2 for a T-spin double)
    return out


def lines_with(bmask: int, m: int) -> int:
    return popcount(full_rows(bmask | m)) - popcount(full_rows(bmask))


def clears_with(bmask: int, m: int) -> bool:
    return full_rows(bmask | m) != full_rows(bmask)


def build_order(fixed: int, slots, placer: Placer, need_spin=True):
    """One order the slots can be placed in, each piece resting where it is drawn and reachable from the
    spawn (a T that completes rows must twist in when need_spin): [slot index], or None."""
    n = len(slots)
    seen = set()
    spin = spin_slots(fixed, slots) if need_spin else {}

    def go(bm, left, cur):
        if not left:
            return []
        key = frozenset(left)
        if key in seen:
            return None
        b = mask_board(bm)
        for i in sorted(left):
            p, m0 = slots[i]
            m = cur[i]
            if m & bm:
                continue
            cl = clears_with(bm, m)
            pl = placer.find(b, p, m, cl)
            if pl is None:
                continue
            if i in spin and (pl[3] != TS_FULL or lines_with(bm, m) < spin[i]):
                continue
            nb = bm | m
            rows = full_rows(nb)
            ncur = dict(cur)
            if rows:
                nb = drop_rows(nb, rows)
                for k in left:
                    if k != i:
                        ncur[k] = drop_rows(ncur[k], rows)
            rest = go(nb, left - {i}, ncur)
            if rest is not None:
                return [i] + rest
        seen.add(key)
        return None

    return go(fixed, frozenset(range(n)), {i: m for i, (p, m) in enumerate(slots)})


# ----------------------------------------------------------------------------- the book
@dataclass
class Stage:
    idx: int
    opener: str                    # opener name
    label: str                     # which board of the opener (its section on the source page)
    fixed: int                     # X cells
    slots: list                    # [(piece, mask)] in drawing coordinates
    first: bool                    # starts from an empty field
    mirrored: bool = False
    nxt: list = field(default_factory=list)      # stages this one continues into
    variants: list = field(default_factory=list)  # [(cleared rows, expected, required slot ids, {slot id: mask})]

    @property
    def title(self) -> str:
        side = " (mirrored)" if self.mirrored else ""
        lab = self.label
        if lab.startswith(self.opener):
            return lab + side                      # "TKI 3, Fonzie"
        return self.opener + (f" · {lab}" if lab else "") + side

    def prepare(self):
        """The looks the stage can have while it is built. Rows that fill clear at once, so there is one variant per
        subset of the drawing's full rows: with those gone, what the field must hold (the X cells and the slots
        that had a cell in them) and the slots that may be in or still open."""
        self.spin = {} if getattr(self, "plain_t", False) else spin_slots(self.fixed, self.slots)
        allm = self.fixed
        for _, m in self.slots:
            allm |= m
        rows_full = full_rows(allm)
        bits = [r for r in range(H) if (rows_full >> r) & 1]
        self.variants = []
        for k in range(1 << len(bits)):
            c = sum(1 << bits[j] for j in range(len(bits)) if (k >> j) & 1)
            exp = drop_rows(self.fixed, c)
            req, opt = [], {}
            for i, (_, m) in enumerate(self.slots):
                rest = drop_rows(m, c)
                if c and any(((m >> (W * r)) & ROW) for r in bits if (c >> r) & 1):
                    req.append(i)
                    exp |= rest
                else:
                    opt[i] = rest
            self.variants.append((c, exp, req, opt))
        self.reach = 0                         # every cell some variant of the stage can hold
        for _, exp, _, opt in self.variants:
            self.reach |= exp
            for m in opt.values():
                self.reach |= m

    def match(self, bm: int, max_extra=0):
        """How the field fits this stage: (extra cells, placed slot ids, {slot id: mask now}) with the fewest
        extra cells, or None. Extra cells are cells outside the stage (an off-book piece)."""
        if not max_extra and bm & ~self.reach:
            return None
        best = None
        for c, exp, req, opt in self.variants:
            if bm & exp != exp:
                continue
            rest = bm & ~exp
            placed = list(req)
            left = {}
            ok = True
            for i, m in opt.items():
                hit = rest & m
                if hit == m:
                    placed.append(i)
                    rest &= ~m
                elif hit:
                    ok = False
                    break
                else:
                    left[i] = m
            if not ok:
                continue
            extra = popcount(rest)
            if extra > max_extra:
                continue
            if any(m & rest for m in left.values()):
                continue
            cand = (extra, placed, left)
            if best is None or (extra, -len(placed)) < (best[0], -len(best[1])):
                best = cand
        return best


def _load():
    try:
        with open(_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return [], {}
    stages = []
    abouts = {o["name"]: o.get("about", "") for o in data.get("openers", [])}
    for s in data.get("stages", []):
        dec = decompose(s["rows"])
        if dec is None:
            continue
        fixed, slots = dec
        for mir in (False, True):
            if mir:
                fx = mirror_mask(fixed)
                sl = [(MIRROR_PIECE[p], mirror_mask(m)) for p, m in slots]
                if fx == fixed and sorted(sl) == sorted(slots):
                    continue                      # symmetric drawing
            else:
                fx, sl = fixed, slots
            st = Stage(len(stages), s["opener"], s.get("label", ""), fx, sl, not fx, mir)
            st.src = s.get("id", "")
            st.plain_t = bool(s.get("plain_t", False))
            st.prepare()
            stages.append(st)
    # continuations: the stages of the same opener whose X cells are exactly what a stage leaves
    by_fixed = {}
    for st in stages:
        if st.fixed:
            by_fixed.setdefault((st.opener, st.fixed), []).append(st.idx)
    for st in stages:
        st.residue = leftovers(st.fixed, st.slots)
        st.nxt = by_fixed.get((st.opener, st.residue), [])
    return stages, abouts


def leftovers(fixed, slots) -> int:
    """The field a stage leaves once all its pieces are in and its full rows have cleared."""
    m = fixed
    for _, s in slots:
        m |= s
    while True:
        rows = full_rows(m)
        if not rows:
            return m
        m = drop_rows(m, rows)


STAGES, ABOUT = _load()
NAMES = sorted({s.opener for s in STAGES}, key=lambda n: min(s.idx for s in STAGES if s.opener == n))


# ----------------------------------------------------------------------------- planning
@dataclass
class BookPlan:
    stage: Stage
    moves: list                    # [TMove], the planned placements (this one first)
    run: int                       # placements in the book with the known pieces (COMPLETE+ = finishes)
    placed: int                    # slots already filled
    total: int                     # slots in the stage
    extra: int                     # off-book cells on the field
    left: dict                     # {slot id: mask now} still to fill
    complete: bool = False
    inbook: int = 0                # known pieces the plan puts in the book (on into the continuation)

    @property
    def opener(self) -> str:
        return self.stage.opener

    def describe(self) -> str:
        n = len(self.moves)
        bits = [f"{self.stage.title}", f"{self.placed}/{self.total} placed"]
        if self.complete:
            bits.append("finishes it" if n else "done")
        elif n:
            bits.append(f"{n} more in the book")
        return ", ".join(bits)

    def target_cells(self) -> list:
        """[(piece, [(x, y)])] for the slots still to fill, in field coordinates now."""
        out = []
        for i, m in self.left.items():
            cells = [(b % W, b // W) for b in range(m.bit_length()) if (m >> b) & 1]
            out.append((self.stage.slots[i][0], cells))
        return out


def known_pieces(o) -> list:
    """The current piece, the queue, and the last piece of the bag when only one remains (it is certain)."""
    ps = [int(o.piece)] + [int(q) for q in o.queue]
    bl = getattr(o, "bag_left", None)
    if bl is not None and len(bl) == 1:
        ps.append(int(bl[0]))
    return ps


def plan_stage(placer, b: np.ndarray, left: dict, stage: Stage, pieces, hold, can_hold, use_hold=True):
    """Longest run of placements that each fill one of the slots in ``left`` with the known pieces: (run,
    [TMove], (board, next piece index, hold) after them). The run is COMPLETE + moves when the stage is
    finished."""
    from .engine import TMove
    memo = {}

    # depth-first over the known pieces: each goes into an open slot of its type, or is held for the next one
    def go(b, left, qi, hold, first):
        if not left:
            return COMPLETE, [], (b, qi, hold)
        if qi >= len(pieces):
            return 0, [], (b, qi, hold)
        key = (frozenset(left), qi, hold, first)
        if key in memo:
            return memo[key]
        cur = pieces[qi]
        opts = [(False, cur, qi + 1, hold)]
        if use_hold and (can_hold or not first):
            if hold < 0:
                if qi + 1 < len(pieces):
                    opts.append((True, pieces[qi + 1], qi + 2, cur))
            elif hold != cur:
                opts.append((True, hold, qi + 1, cur))
        best = (0, [], (b, qi, hold))
        bm = board_mask(b)
        for hflag, p, nqi, nhold in opts:
            for i, m in left.items():
                if stage.slots[i][0] != p:
                    continue
                cl = clears_with(bm, m)
                pl = placer.find(b, p, m, cl)
                if pl is None:
                    continue
                x, y, rot, spin = pl
                if i in stage.spin and (spin != TS_FULL or lines_with(bm, m) < stage.spin[i]):
                    continue                 # the T-spin's T goes in last, twisting in
                nb = b.copy()
                rows = tc.lock(nb, p, rot, x, y)
                nl = {k: (drop_rows(v, rows) if rows else v) for k, v in left.items() if k != i}
                r, seq, end = go(nb, nl, nqi, nhold, False)
                r = r + 1
                mv = TMove(hflag, x, y, rot, spin)
                if r > best[0] or (r == best[0] and best[1] and best[1][0].hold and not hflag):
                    best = (r, [mv] + seq, end)
        memo[key] = best
        return best

    return go(b, dict(left), 0, int(hold), True)


class Book:
    """Follows the opening book for one player. ``names``: the openers it may play (None = all);
    ``prefer``: one opener to play whenever the field allows it."""

    def __init__(self, names=None, prefer=None, max_extra=0, rng=None, minis=True):
        self.names = set(names) if names else None
        self.prefer = prefer if prefer in NAMES else None
        self.max_extra = int(max_extra)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.placer = Placer(minis)
        self.last = None               # (stage opener, mirrored) chosen last time, kept while it still works
        self.order = {}                # random preference among openers, per game

    def _rank(self, name):
        if name not in self.order:
            self.order[name] = float(self.rng.random())
        return self.order[name]

    def candidates(self, bm: int):
        for st in STAGES:
            if self.names is not None and st.opener not in self.names:
                continue
            got = st.match(bm, self.max_extra)
            if got is None:
                continue
            extra, placed, left = got
            if not left:
                continue                     # this stage is done; its continuation takes over
            yield st, extra, placed, left

    def plan(self, o, use_hold=True) -> BookPlan | None:
        """The best plan for this field and queue, or None when the field fits no stage of the book."""
        if o.piece is None or o.piece < 0:
            return None
        b = np.ascontiguousarray(o.board, dtype=np.uint16)
        bm = board_mask(b)
        if bm == 0 and int(getattr(o, "move_no", 0)) == 0:
            self.last = None
            self.order = {}
        pieces = known_pieces(o)
        hold = int(o.hold)
        can_hold = bool(o.can_hold) and use_hold and (o.rules is None or o.rules.hold)
        best, best_key = None, None
        for st, extra, placed, left in self.candidates(bm):
            run, moves, end = plan_stage(self.placer, b, left, st, pieces, hold, can_hold, use_hold)
            if run <= 0:
                continue
            complete = run >= COMPLETE
            inbook = len(moves)
            if complete:
                inbook += self._continue(st, end, pieces, use_hold)
            sticky = self.last is not None and (st.opener, st.mirrored) == self.last
            key = (st.opener == self.prefer,         # the opener asked for, when it works at all
                   inbook,                           # known pieces that go into the book (on into its continuation)
                   complete,                         # finishing the stage
                   -extra,                           # fewer off-book cells
                   sticky,                           # the opener it was already building
                   bool(st.nxt),                     # a stage that leads on
                   len(placed),                      # further along
                   -self._rank(st.opener))
            if best_key is None or key > best_key:
                best_key = key
                best = BookPlan(st, moves, run, len(placed), len(st.slots), extra, left, complete, inbook)
        if best is not None:
            self.last = (best.stage.opener, best.stage.mirrored)
        return best

    def _continue(self, st, end, pieces, use_hold) -> int:
        """Placements the pieces left after finishing a stage can make in its best continuation."""
        b, qi, hold = end
        if qi >= len(pieces) or not st.nxt:
            return 0
        bm = board_mask(b)
        best = 0
        for k in st.nxt:
            nx = STAGES[k]
            got = nx.match(bm, 0)
            if got is None or not got[2]:
                continue
            run, moves, _ = plan_stage(self.placer, b, got[2], nx, pieces[qi:], hold, True, use_hold)
            best = max(best, len(moves))
        return best

    def fits(self, o) -> list:
        """The stages the field fits (any queue), best first."""
        bm = board_mask(o.board)
        out = [(len(p), st) for st, e, p, l in self.candidates(bm)]
        out.sort(key=lambda t: -t[0])
        return [st for _, st in out]


# ----------------------------------------------------------------------------- who follows it, and how
# The openers on the Hard Drop wiki's Opener page (https://harddrop.com/wiki/Opener), the classical repertoire;
# the others come from four.lol
CLASSIC = ("TKI", "Ajanba TSD", "DT Cannon", "MKO", "Pokemino's STD", "Mr. T-Spin's STD", "Hachispin", "Albatross",
           "Number One", "Pelican", "BT Cannon", "C-Spin", "Hummingbird", "PCO")
AUTO, NONE, ANY = "", "none", "any"
MODES = ("off", "suited", "always")


def choice_items() -> list:
    """(value, label) of the opener choices: the AI's own, none, any, then each opener."""
    out = [(AUTO, "Bot's choice"), (NONE, "No opener"), (ANY, "Any opener (+ four.lol)")]
    out += [(n, n) for n in NAMES]
    return out


class Follow:
    """How one AI uses the book. mode "off": never; "suited": when its first bag suits an opener (all the known
    pieces go in the book), then on while the pieces keep fitting; "always": every game, as far as the pieces
    allow. ``choose`` gives the book's plan for the move, or None (the AI's own search plays)."""

    def __init__(self, mode="off", names=CLASSIC, rng=None, minis=True):
        self.base_mode = mode if mode in MODES else "off"
        self.base_names = tuple(names) if names else None
        self.rng = rng
        self.minis = minis
        self.choice = AUTO
        self.set_choice(AUTO)

    def set_choice(self, v):
        """The opener the user asked for: AUTO (the AI's own), NONE, ANY, or an opener name."""
        v = v or AUTO
        self.choice = v
        if v == NONE:
            self.mode, names, prefer = "off", None, None
        elif v == ANY:
            self.mode, names, prefer = ("always" if self.base_mode == "off" else self.base_mode), None, None
        elif v in NAMES:
            self.mode, names, prefer = "always", (v,), v
        else:
            self.mode, names, prefer = self.base_mode, self.base_names, None
        self.book = Book(names, prefer, rng=self.rng, minis=self.minis) if self.mode != "off" else None

    @property
    def on(self) -> bool:
        return self.book is not None

    @property
    def building(self) -> str:
        """The opener it placed pieces of last, "" if none."""
        return self.book.last[0] if self.book is not None and self.book.last else ""

    def choose(self, o, use_hold=True) -> BookPlan | None:
        if self.book is None:
            return None
        try:
            plan = self.book.plan(o, use_hold)
        except Exception:                  # the book must never stop the game
            return None
        if plan is None or not plan.moves:
            return None
        if self.mode == "suited" and plan.placed == 0 and plan.stage.first:
            # only start an opener the known pieces suit (every one of them goes in the book)
            if not plan.complete and plan.inbook < len(known_pieces(o)) - 1:
                return None
        return plan
