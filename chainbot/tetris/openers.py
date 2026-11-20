"""Tetris openers: the boards of the named openers players use (TKI, DT Cannon, PCO, MKO, Albatross...),
read from four.lol and the Hard Drop wiki by tools/build_tetris_openers.py into openers.json.

Each board is a template of one stage of an opener: its grey cells are what the earlier bags left (they must
be on the field) and its coloured cells are what the stage may add. A field "fits" a template when every
filled cell is one the template allows and every required cell is filled. The search AI earns the "opener"
weight for each placement that keeps the field fitting a template (see search_core.beam_search), so it builds
whichever opener its pieces allow, carries on through the continuations, and drops the idea as soon as the
field leaves every template (garbage, a misdrop, a bag that does not suit any of them).

Boards are mirrored, and a board another board of the same opener covers (it allows no more and requires no
less) is dropped."""
from __future__ import annotations

import json
import os

import numpy as np

from .rules import W

OPH = 16                                   # template rows (taller boards are dropped)
_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "openers.json")


def _bits(rows, pred):
    return [sum(1 << x for x, c in enumerate(r[:W]) if pred(c)) for r in rows]


def _mirror(row):
    return int(f"{row:0{W}b}"[::-1], 2)


def _before_the_spin(rows):
    """A board drawn with lines about to clear: the T that clears them (its four cells, in a full row) is
    taken out, giving the setup the opener builds. None if full rows remain (a perfect-clear solution,
    which every low field fits; the perfect-clear weights cover those)."""
    rows = [list(r[:W].ljust(W, ".")) for r in rows]
    full = [y for y, r in enumerate(rows) if "." not in r]
    if not full:
        return ["".join(r) for r in rows]
    # T cells connected to each other, in groups of four, that touch a full row
    seen = set()
    for y0 in full:
        for x0 in range(W):
            if rows[y0][x0] != "T" or (x0, y0) in seen:
                continue
            group, stack = [], [(x0, y0)]
            while stack:
                x, y = stack.pop()
                if (x, y) in seen or not (0 <= x < W and 0 <= y < len(rows)) or rows[y][x] != "T":
                    continue
                seen.add((x, y))
                group.append((x, y))
                stack += [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
            if len(group) == 4:
                for x, y in group:
                    rows[y][x] = "."
    if any("." not in r for r in rows):
        return None
    out = ["".join(r) for r in rows]
    while out and out[-1] == "." * W:
        out.pop()
    return out


MAX_NEW = 44                               # cells a stage may add (a bag and a half); larger boards are dropped


def _count(rows):
    return sum(bin(v).count("1") for v in rows)


def _stages(ts):
    """A board drawn in colour only that holds a smaller colour-only board of the same opener continues it:
    the smaller board's cells become its required cells. Boards still adding more than MAX_NEW cells are
    dropped (they would let almost any low field fit)."""
    free = [t for t in ts if not any(t[1])]
    out = []
    for a, r in ts:
        if not any(r) and _count(a) > 30:
            inner = [f for f in free if f[0] != a and _count(f[0]) >= 16
                     and all((x & ~y) == 0 for x, y in zip(f[0], a))]
            if inner:
                r = max(inner, key=lambda f: _count(f[0]))[0]
        if _count(a) - _count(r) <= MAX_NEW:
            out.append((a, tuple(r)))
    return sorted(set(out))


def _covers(a, b):
    """Template b covers template a: b allows everything a allows and requires nothing a does not."""
    return all((x & ~y) == 0 for x, y in zip(a[0], b[0])) and all((y & ~x) == 0 for x, y in zip(a[1], b[1]))


def _load():
    try:
        with open(_PATH, encoding="utf-8") as f:
            data = json.load(f)["openers"]
    except (OSError, ValueError, KeyError):
        data = []
    names, abouts, sources, temps = [], [], [], []
    for k, o in enumerate(data):
        names.append(o["name"])
        abouts.append(o.get("about", ""))
        sources.append(o.get("source", ""))
        ts = set()
        for b in o.get("boards", []):
            rows = _before_the_spin(b["rows"])
            if not rows or len(rows) > OPH:
                continue
            allow = _bits(rows, lambda c: c != ".") + [0] * (OPH - len(rows))
            req = _bits(rows, lambda c: c == "X") + [0] * (OPH - len(rows))
            if sum(bin(v).count("1") for v in allow) < 4:
                continue
            ts.add((tuple(allow), tuple(req)))
            ts.add((tuple(_mirror(v) for v in allow), tuple(_mirror(v) for v in req)))
        ts = _stages(sorted(ts))
        keep = [t for t in ts if not any(u != t and _covers(t, u) for u in ts)]
        temps += [(k, t) for t in keep]
    n = len(temps)
    allow = np.zeros((max(n, 1), OPH), np.uint16)
    req = np.zeros((max(n, 1), OPH), np.uint16)
    ids = np.full(max(n, 1), -1, np.int32)
    for i, (k, (a, r)) in enumerate(temps):
        allow[i] = a
        req[i] = r
        ids[i] = k
    return names, abouts, sources, allow[:n], req[:n], ids[:n]


NAMES, ABOUT, SOURCES, ALLOW, REQ, IDS = _load()
N_TEMPLATES = int(ALLOW.shape[0])


def set_mask(names) -> float:
    """The "opener_set" weight for a repertoire: 0 = every opener, else a bit per opener index."""
    if not names:
        return 0.0
    m = 0
    for nm in names:
        if nm in NAMES:
            m |= 1 << NAMES.index(nm)
    return float(m)


def fresh(o) -> bool:
    """No line has been cleared and no garbage has risen yet: every cell on the field is one of the
    pieces placed (the only time a first-bag shape counts)."""
    cells = sum(bin(int(v)).count("1") for v in np.asarray(o.board).reshape(-1))
    return cells == 4 * int(getattr(o, "move_no", 0))


def fits(board, names=None, fresh_field=True) -> list:
    """Openers whose templates the field fits (see the module notes), in NAMES order; [] for an empty field.
    Without a fresh field only continuation boards (with required cells) count."""
    b = [int(v) for v in np.asarray(board).reshape(-1)]
    if not any(b) or any(b[OPH:]):
        return []
    rows = b[:OPH] + [0] * max(0, OPH - len(b))
    found = set()
    for i in range(N_TEMPLATES):
        k = int(IDS[i])
        if k in found or (names and NAMES[k] not in names):
            continue
        a, r = ALLOW[i], REQ[i]
        if not fresh_field and not r.any():
            continue
        if all((rows[y] & ~int(a[y])) == 0 and (rows[y] & int(r[y])) == int(r[y]) for y in range(OPH)):
            found.add(k)
    return [NAMES[k] for k in sorted(found)]


def describe(board, names=None, limit=3, fresh_field=True) -> str:
    f = fits(board, names, fresh_field)
    if not f:
        return ""
    return ", ".join(f[:limit]) + (f" (+{len(f) - limit} more)" if len(f) > limit else "")
