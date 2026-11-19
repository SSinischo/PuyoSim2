"""Known chain forms: the shapes the evaluation rewards and the analysis display names.

A template is drawn top row first. Letters are colours: the same letter must be the same colour,
different letters different colours, '.' is anything. Every template is a real chain skeleton; the
tests complete each one and run it through the rules kernel.

  GTR       the folded tail in a bottom corner: the key colour C pops, the Bs drop and join, then
            the As drop and join.
  stairs    columns of three sitting on one blob of the next column's colour; fired from the open end.
  sandwich  one colour above and below another in the same column; popping the filling joins them.

Anchors: "corner" templates sit against a side wall, "any" templates may start in any column. Each
is also tried mirrored.
"""
from __future__ import annotations

import numpy as np

from ..rules import W, H, VIS, GARBAGE

# name, rows (top first), anchor, weight per matched cell, counts as "present" when complete
FORMS = [
    ("GTR", ["A..", "AAB", "BBC"], "corner", 1.6, True),
    ("GTR", ["..A", "A.B", "AAB", "BBC"], "corner", 1.6, False),
    ("stairs", ["AB", "AB", "AB", "BC"], "any", 1.0, True),
    ("stairs", ["AB.", "AB.", "ABC", "BCC"], "any", 1.0, False),
    ("stairs", ["ABC.", "ABC.", "ABCD", "BCDD"], "any", 1.0, False),
    ("sandwich", ["A.", "BB", "BA", "AA"], "any", 1.0, True),
]
MAX_CELLS = 16


def template_cells(rows, x0=0, mirror=False):
    """[(x, y, letter index)] of a template placed with its left edge at column x0."""
    width = max(len(r) for r in rows)
    out = []
    for i, row in enumerate(rows):
        y = len(rows) - 1 - i
        for j, ch in enumerate(row):
            if ch == ".":
                continue
            x = x0 + (width - 1 - j if mirror else j)
            out.append((x, y, ord(ch) - ord("A")))
    return out


def _placements():
    out = []
    for name, rows, anchor, weight, naming in FORMS:
        width = max(len(r) for r in rows)
        offsets = range(W - width + 1) if anchor == "any" else [0]
        for mirror in (False, True):
            for x0 in offsets:
                if anchor == "corner" and mirror:
                    x0 = W - width
                cells = template_cells(rows, x0, mirror)
                out.append((name, cells, weight, naming))
    return out


PLACEMENTS = _placements()
F_T = len(PLACEMENTS)
F_CELLS = np.zeros((F_T, MAX_CELLS, 3), dtype=np.int8)
F_N = np.zeros(F_T, dtype=np.int32)
F_W = np.zeros(F_T, dtype=np.float64)
F_KIND = np.zeros(F_T, dtype=np.int32)          # 0 = corner form (GTR), 1 = stairs / sandwich
for _t, (_name, _cells, _w, _naming) in enumerate(PLACEMENTS):
    F_N[_t] = len(_cells)
    F_W[_t] = _w
    F_KIND[_t] = 0 if _name == "GTR" else 1
    for _i, _c in enumerate(_cells):
        F_CELLS[_t, _i] = _c


def match(board, cells):
    """Number of template cells the board fills consistently, or -1 if any cell contradicts it."""
    colour = {}
    filled = 0
    for x, y, letter in cells:
        c = int(board[x, y])
        if c == 0:
            continue
        if c == GARBAGE:
            return -1
        if letter in colour:
            if colour[letter] != c:
                return -1
        else:
            if c in colour.values():
                return -1
            colour[letter] = c
        filled += 1
    return filled


def latent_links(board):
    """Blobs that would fall next to their own colour if the run beneath them popped.

    Returns [(x, y, kind, size)]: (x, y) is the lowest falling blob, kind is "sandwich" when it lands
    on its own colour and "stairs" when it lands beside it, size the blobs that would be joined.
    """
    out = []
    for x in range(W):
        h = 0
        while h < VIS and board[x, h] != 0:
            h += 1
        for y in range(1, h):
            k, a = int(board[x, y]), int(board[x, y - 1])
            if k == a or k == GARBAGE or a == GARBAGE:
                continue
            ys = y - 1
            while ys > 0 and board[x, ys - 1] == a:
                ys -= 1
            if y - ys > 3:
                continue
            ku = 1
            while y + ku < h and board[x, y + ku] == k:
                ku += 1
            below = 0
            yy = ys - 1
            while yy >= 0 and board[x, yy] == k:
                below += 1
                yy -= 1
            side = 0
            for nx in (x - 1, x + 1):
                if not 0 <= nx < W:
                    continue
                for yy in range(ys, min(y, ys + ku)):
                    if board[nx, yy] == k:
                        lo = yy
                        while lo > 0 and board[nx, lo - 1] == k:
                            lo -= 1
                        hi = yy
                        while hi + 1 < VIS and board[nx, hi + 1] == k:
                            hi += 1
                        side += hi - lo + 1
                        break
            if below + side == 0:
                continue
            out.append((x, y, "sandwich" if below else "stairs", ku + below + side))
    return out


def detect(board) -> list:
    """Names of the forms present on a board, for the analysis display (e.g. ["GTR", "stairs"])."""
    board = np.asarray(board)
    names = []
    for name, cells, _w, naming in PLACEMENTS:
        if naming and name not in names and match(board, cells) == len(cells):
            names.append(name)
    links = [l for l in latent_links(board) if l[3] >= 4]
    if "stairs" not in names and sum(1 for l in links if l[2] == "stairs") >= 2:
        names.append("stairs")
    if "sandwich" not in names and any(l[2] == "sandwich" for l in links):
        names.append("sandwich")
    return names
