"""Decoder for fumen codes (the "v115@..." board diagrams used by Tetris sites such as four.lol and Hard
Drop, from the fumen editor at fumen.zui.jp; format as in the knewjade/tetris-fumen library).

decode(code) -> list of pages; each page has the field before its piece (``field``), the piece of the
page if any (``piece``: (name, cells)), and ``placed`` (the field with that piece added, before lines
clear). Fields are lists of rows from the bottom up; each row is a string of 10 characters, "." for
empty and the piece letter (I, L, O, Z, T, J, S, or X for garbage) otherwise."""
from __future__ import annotations

B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
FIELD_TOP = 23
FW = 10
BLOCKS = (FIELD_TOP + 1) * FW           # 23 rows plus the garbage row
NAMES = ".ILOZTJSX"                      # fumen piece numbers 0..8
# cells of each piece around its centre, spawn orientation, y up (tetris-fumen's getBlocks)
SHAPES = {
    "I": [(0, 0), (-1, 0), (1, 0), (2, 0)],
    "T": [(0, 0), (-1, 0), (1, 0), (0, 1)],
    "O": [(0, 0), (1, 0), (0, 1), (1, 1)],
    "L": [(0, 0), (-1, 0), (1, 0), (1, 1)],
    "J": [(0, 0), (-1, 0), (1, 0), (-1, 1)],
    "S": [(0, 0), (-1, 0), (0, 1), (1, 1)],
    "Z": [(0, 0), (1, 0), (0, 1), (-1, 1)],
}
ROT_NAMES = ("reverse", "right", "spawn", "left")


class FumenError(ValueError):
    pass


class _Reader:
    def __init__(self, data: str):
        self.v = [B64.index(c) for c in data]
        self.i = 0

    def empty(self):
        return self.i >= len(self.v)

    def poll(self, n):
        if self.i + n > len(self.v):
            raise FumenError("truncated fumen")
        x = 0
        for k in range(n):
            x += self.v[self.i + k] * (64 ** k)
        self.i += n
        return x


def _cells(name, rot, x, y):
    out = []
    for dx, dy in SHAPES[name]:
        if rot == "right":
            dx, dy = dy, -dx
        elif rot == "reverse":
            dx, dy = -dx, -dy
        elif rot == "left":
            dx, dy = -dy, dx
        out.append((x + dx, y + dy))
    return out


def _coordinate(n, name, rot):
    x = n % FW
    y = FIELD_TOP - n // FW - 1
    if name == "O" and rot == "left":
        x, y = x + 1, y - 1
    elif name == "O" and rot == "reverse":
        x += 1
    elif name == "O" and rot == "spawn":
        y -= 1
    elif name == "I" and rot == "reverse":
        x += 1
    elif name == "I" and rot == "left":
        y -= 1
    elif name == "S" and rot == "spawn":
        y -= 1
    elif name == "S" and rot == "right":
        x -= 1
    elif name == "Z" and rot == "spawn":
        y -= 1
    elif name == "Z" and rot == "left":
        x += 1
    return x, y


class _Field:
    """23 rows (y 0..22) plus the garbage row below (y -1)."""

    def __init__(self):
        self.rows = [[0] * FW for _ in range(FIELD_TOP)]
        self.garbage = [0] * FW

    def copy(self):
        f = _Field()
        f.rows = [r[:] for r in self.rows]
        f.garbage = self.garbage[:]
        return f

    def get_index(self, i):
        y = FIELD_TOP - i // FW - 1
        return self.garbage[i % FW] if y < 0 else self.rows[y][i % FW]

    def set_index(self, i, v):
        y = FIELD_TOP - i // FW - 1
        if y < 0:
            self.garbage[i % FW] = v
        else:
            self.rows[y][i % FW] = v

    def fill(self, name, cells):
        k = NAMES.index(name)
        for x, y in cells:
            if not (0 <= x < FW and 0 <= y < FIELD_TOP) or self.rows[y][x] != 0:
                raise FumenError(f"{name} piece does not fit at {cells}")
            self.rows[y][x] = k

    def clear_lines(self):
        keep = [r for r in self.rows if not all(r)]
        self.rows = keep + [[0] * FW for _ in range(FIELD_TOP - len(keep))]

    def rise(self):
        self.rows = [self.garbage[:]] + self.rows[:-1]
        self.garbage = [0] * FW

    def mirror(self):
        self.rows = [r[::-1] for r in self.rows]

    def text(self):
        rows = ["".join(NAMES[v] for v in r) for r in self.rows]
        while rows and rows[-1] == "." * FW:
            rows.pop()
        return rows


class Page:
    __slots__ = ("field", "piece", "placed", "comment")

    def __init__(self, field, piece, placed, comment):
        self.field, self.piece, self.placed, self.comment = field, piece, placed, comment


def decode(code: str) -> list:
    code = code.strip()
    for prefix in ("v115@", "V115@", "m115@", "M115@", "d115@", "D115@"):
        if code.startswith(prefix):
            data = code[len(prefix):]
            break
    else:
        raise FumenError("only fumen version 115 codes are supported")
    rd = _Reader(data.replace("?", ""))
    prev = _Field()
    repeat = 0
    comment = ""
    pages = []
    while not rd.empty():
        if repeat > 0:
            cur = prev.copy()
            repeat -= 1
        else:
            cur = prev.copy()
            changed = True
            idx = 0
            while idx < BLOCKS:
                run = rd.poll(2)
                diff, num = run // BLOCKS, run % BLOCKS
                if diff == 8 and num == BLOCKS - 1:
                    changed = False
                for _ in range(num + 1):
                    cur.set_index(idx, cur.get_index(idx) + diff - 8)
                    idx += 1
            if not changed:
                repeat = rd.poll(1)
        v = rd.poll(3)
        kind = v % 8
        v //= 8
        rot = ROT_NAMES[v % 4]
        v //= 4
        coord = v % BLOCKS
        v //= BLOCKS
        rise = v % 2 == 1
        v //= 2
        mirror = v % 2 == 1
        v //= 2
        v //= 2                                    # colour flag (unused)
        has_comment = v % 2 == 1
        v //= 2
        lock = v % 2 != 1
        if has_comment:
            n = rd.poll(2)
            chars = []
            table = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~"
            for _ in range((n + 3) // 4):
                x = rd.poll(5)
                for _ in range(4):
                    chars.append(table[x % 96] if x % 96 < len(table) else "")
                    x //= 96
            comment = "".join(chars)[:n]
            try:
                from urllib.parse import unquote
                comment = unquote(comment.replace("%u", "\\u")).encode().decode("unicode_escape")
            except Exception:
                pass
        piece = None
        name = NAMES[kind]
        placed = cur.copy()
        if name not in (".", "X"):
            x, y = _coordinate(coord, name, rot)
            cells = _cells(name, rot, x, y)
            piece = (name, cells)
            placed.fill(name, cells)
        pages.append(Page(cur.text(), piece, placed.text(), comment))
        if lock:
            nxt = placed
            nxt.clear_lines()
            if rise:
                nxt.rise()
            if mirror:
                nxt.mirror()
        else:
            nxt = cur
        prev = nxt
    return pages
