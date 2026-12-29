"""Falling-block (Tetris) rules: pieces, rotation system, attack tables, configurable rule set, timing
and the piece sequence.

Coordinates: x is the column (0 = left), y the row (0 = bottom); a board is a uint16 array of rows,
bit x set when column x is filled. Pieces follow the Super Rotation System (SRS) used by Puyo Puyo
Tetris 2: four rotation states (0 spawn, 1 R, 2, 3 L), cells relative to the rotation centre, and the
standard wall-kick tables.

Attack values follow Puyo Puyo Tetris 2 (Hard Drop wiki, TetrisWiki, four.lol): one table for
Tetris-vs-Tetris lines and a weaker "gauge" table for attacks on a Puyo player, converted to
nuisance with the game's table. Puyo attacks on a Tetris player were measured from a PPT2 replay
(training_resources/): about 4 nuisance per garbage line, at most 7 lines per piece.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields, replace

import numpy as np

W = 10                 # columns
H = 40                 # rows stored (20 visible + 20 buffer)
VIS = 20               # visible rows
FULL = (1 << W) - 1    # a full row
FPS = 60

# piece types
I, O, T, S, Z, J, L = range(7)
PIECE_NAMES = "IOTSZJL"
N_PIECES = 7
GARBAGE_COLOR = 8      # cell colours on the display board: 1 + piece type, 8 = garbage

# cells of each piece in rotation state 0, relative to the rotation centre (y up)
_BASE = {
    I: ((-1, 0), (0, 0), (1, 0), (2, 0)),
    O: ((0, 0), (1, 0), (0, 1), (1, 1)),
    T: ((-1, 0), (0, 0), (1, 0), (0, 1)),
    S: ((-1, 0), (0, 0), (0, 1), (1, 1)),
    Z: ((-1, 1), (0, 1), (0, 0), (1, 0)),
    J: ((-1, 1), (-1, 0), (0, 0), (1, 0)),
    L: ((1, 1), (-1, 0), (0, 0), (1, 0)),
}


def _rotate_cw(piece, cells):
    if piece == I:        # SRS rotates I around the centre of its 4x4 box
        return tuple((y + 1, -x) for x, y in cells)
    if piece == O:        # O does not change
        return cells
    return tuple((y, -x) for x, y in cells)


def _build_cells():
    out = np.zeros((N_PIECES, 4, 4, 2), dtype=np.int8)
    for p in range(N_PIECES):
        c = _BASE[p]
        for r in range(4):
            out[p, r] = np.array(c, dtype=np.int8)
            c = _rotate_cw(p, c)
    return out


CELLS = _build_cells()          # CELLS[piece, rot, k] = (dx, dy)

# SRS wall kicks: KICKS[kind, from_rot, direction(0 cw, 1 ccw), test] = (dx, dy), y up.
# kind 0 = J L S T Z, kind 1 = I (O never kicks).
_JLSTZ = {
    (0, 1): ((0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)),
    (1, 0): ((0, 0), (1, 0), (1, -1), (0, 2), (1, 2)),
    (1, 2): ((0, 0), (1, 0), (1, -1), (0, 2), (1, 2)),
    (2, 1): ((0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)),
    (2, 3): ((0, 0), (1, 0), (1, 1), (0, -2), (1, -2)),
    (3, 2): ((0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)),
    (3, 0): ((0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)),
    (0, 3): ((0, 0), (1, 0), (1, 1), (0, -2), (1, -2)),
}
_I = {
    (0, 1): ((0, 0), (-2, 0), (1, 0), (-2, -1), (1, 2)),
    (1, 0): ((0, 0), (2, 0), (-1, 0), (2, 1), (-1, -2)),
    (1, 2): ((0, 0), (-1, 0), (2, 0), (-1, 2), (2, -1)),
    (2, 1): ((0, 0), (1, 0), (-2, 0), (1, -2), (-2, 1)),
    (2, 3): ((0, 0), (2, 0), (-1, 0), (2, 1), (-1, -2)),
    (3, 2): ((0, 0), (-2, 0), (1, 0), (-2, -1), (1, 2)),
    (3, 0): ((0, 0), (1, 0), (-2, 0), (1, -2), (-2, 1)),
    (0, 3): ((0, 0), (-1, 0), (2, 0), (-1, 2), (2, -1)),
}


def _build_kicks():
    k = np.zeros((2, 4, 2, 5, 2), dtype=np.int8)
    for kind, table in ((0, _JLSTZ), (1, _I)):
        for r in range(4):
            for d, nr in ((0, (r + 1) % 4), (1, (r + 3) % 4)):
                k[kind, r, d] = np.array(table[(r, nr)], dtype=np.int8)
    return k


KICKS = _build_kicks()

SPAWN_X = 4            # rotation centre column at spawn (pieces cover columns 3-5, I 3-6, O 4-5)
SPAWN_Y = 20           # spawn row of the rotation centre (just above the visible field); the piece
                       # then drops one row at once if it can (Guideline), so it shows in the top row

# T-spin kinds
TS_NONE, TS_MINI, TS_FULL = 0, 1, 2

# ---------------------------------------------------------------- attack tables (lines)
# Tetris vs Tetris (Puyo Puyo Tetris 2)
CLEAR_ATTACK = (0, 0, 1, 2, 4)            # by lines cleared, no spin
TSPIN_ATTACK = (0, 2, 4, 6)               # full T-spin zero / single / double / triple
MINI_ATTACK = (0, 0, 1)                   # mini T-spin zero / single / double
# combo bonus by combo count (1 = the second consecutive clearing piece); the last entry repeats
COMBO_PPT = (0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5)
COMBO_GUIDELINE = (0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5)
COMBO_NONE = (0,)
COMBO_TABLES = {"ppt": COMBO_PPT, "guideline": COMBO_GUIDELINE, "none": COMBO_NONE}

# Tetris vs Puyo: what an attack charges the gauge (patch 1.10 balance, kept in PPT2)
GAUGE_CLEAR = (0, 0, 1, 2, 4)
GAUGE_TSPIN = (0, 2, 3, 4)
GAUGE_MINI = (0, 0, 1)
GAUGE_PC = 6
# combo bonus on the gauge: combo 1 +0, 2-6 +1, 7-10 +2, 11-14 +3, 15-18 +4, 19+ +5
COMBO_GAUGE = (0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5)
# gauge -> nuisance puyo sent (index = gauge, capped at 60)
GAUGE_NUISANCE = (0, 4, 5, 6, 8, 10, 13, 16, 20, 24, 28, 33, 38, 43, 49, 55, 61, 68, 75, 83, 92,
                  102, 113, 125, 138, 152, 167, 183, 200, 218, 237, 257, 278, 300, 323, 347, 372, 398,
                  425, 453, 482, 512, 543, 575, 608, 642, 677, 713, 750, 788, 827, 867, 908, 950, 993,
                  1037, 1082, 1128, 1175, 1223, 1272)
GAUGE_MAX = 60
GAUGE_WARN = 10     # PPT2 shows the Puyo player a warning sign once the gauge reaches this (footage: 10, not 8)

# guideline score (before the level multiplier): line clears, T-spins, minis
SCORE_CLEAR = (0, 100, 300, 500, 800)
SCORE_TSPIN = (400, 800, 1200, 1600)
SCORE_MINI = (100, 200, 400)
SCORE_PC = (0, 800, 1000, 1800, 2000)


def gauge_nuisance(gauge: int) -> int:
    return int(GAUGE_NUISANCE[max(0, min(GAUGE_MAX, int(gauge)))])


@dataclass
class TetrisRules:
    """Rules of the falling-block game. Defaults are Puyo Puyo Tetris 2 versus."""
    next_count: int = 5             # pieces shown in the queue
    hold: bool = True
    hard_drop: bool = True
    randomizer: str = "bag"         # "bag" (7-bag) or "random"
    combo_table: str = "ppt"        # ppt / guideline / none
    b2b_bonus: int = 1              # extra lines for a back-to-back Tetris or T-spin
    pc_attack: int = 10             # perfect clear (replaces the clear's own attack)
    pc_combo: bool = False          # a perfect clear also gets the combo bonus (PPT: no, against Tetris)
    tspin_minis: bool = True        # recognise mini T-spins (otherwise they count as plain clears)
    lock_out: bool = True           # locking a piece entirely above the visible field loses
    garbage_cap: int = 7            # garbage lines that rise after one piece (0 = no limit); measured 7
    hole_change_attack: float = 0.9   # chance the hole moves between two attacks
    hole_change_line: float = 0.3     # chance it moves between lines of one attack
    # Tetris against Puyo
    pvt_gauge: bool = True          # attacks charge a gauge sent when a piece clears nothing
    nuisance_per_line: int = 4      # nuisance puyo per garbage line (measured on PPT2)
    pvt_margin: bool = True         # after Puyo margin time, Tetris attacks grow as the target shrinks
    score_level: int = 3            # score multiplier (PPT versus at Medium handicap)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "TetrisRules":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})

    def combo(self) -> tuple:
        return COMBO_TABLES.get(self.combo_table, COMBO_PPT)


TETRIS_TIMING_MODEL = "ppt2-t1"


@dataclass
class TetrisTiming:
    """Durations in frames at 60 fps.

    Measured on a Puyo Puyo Tetris 2 replay (Tetris against Puyo, 30 fps footage, 590 placements):
    entry delay 7 (lock to next piece, 222 x 6 and 202 x 8 frames), line clear 36 / 41 / 41 / 46 for
    1-4 lines (+1 frame against the PPT1 figures on Hard Drop, consistently), soft drop 1.8 frames
    per row (11 runs, 166 rows), natural fall one row per ~36 frames (pieces left alone), held
    left/right repeating every 2 frames, garbage rising inside the entry delay without adding time.
    Not measurable there: lock delay and the move-reset limit (Guideline values), the delay before
    auto-repeat (PPT1: 10 frames) and the perfect-clear delay (PPT1: 1 frame)."""
    are: int = 7                        # lock -> next piece
    clear_delay: tuple = (0, 36, 41, 41, 46)   # by lines cleared
    pc_delay: int = 1                   # a perfect clear skips the clear animation (PPT1 data)
    gravity: float = 36.0               # frames per row of natural fall
    soft_drop: float = 20.0             # soft drop multiplies the gravity (36 / 20 = 1.8 frames per row)
    lock_delay: int = 30                # frames a grounded piece waits before locking
    move_resets: int = 15               # moves/rotations on the ground that restart the lock delay
    das: int = 10                       # held left/right: frames before auto-repeat
    arr: int = 2                        # frames between repeats
    ai_input_interval: int = 2          # frames between AI inputs
    ai_delay: int = 0                   # extra frames every AI waits before moving a new piece (on top of
                                        # its level's reaction time; a strong human places ~1.5 pieces/s)
    attack_travel: int = 40             # frames an attack on a Puyo player is on its way before it can fall
                                        # (PPT2 replay: it reaches the tray 20 frames at 30 fps after the send,
                                        # and a pair placed meanwhile drops none of it)
    instant: bool = False               # no animations: set by without_animations(), never saved
    model: str = TETRIS_TIMING_MODEL

    def without_animations(self) -> "TetrisTiming":
        """The same controls and fall speed, but lines clear, garbage rises and the next piece appears in the frame
        a piece locks (Match.tick), and attacks on a Puyo player arrive at once."""
        return replace(self, instant=True, are=0, clear_delay=(0,) * len(self.clear_delay), pc_delay=0, attack_travel=0)

    def clear_frames(self, lines: int, pc: bool = False) -> int:
        if lines <= 0:
            return 0
        if pc:
            return self.pc_delay
        t = self.clear_delay
        return int(t[min(lines, len(t) - 1)])

    def move_frames(self) -> int:
        """Rough length of one placement for a quick player: a few inputs, a hard drop and the entry
        delay (line clears add their own time)."""
        return 3 * self.ai_input_interval + 2 + self.are

    def to_dict(self) -> dict:
        d = asdict(self)
        d["clear_delay"] = list(self.clear_delay)
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "TetrisTiming":
        d = dict(d or {})
        if d.get("model") != TETRIS_TIMING_MODEL:
            d = {k: v for k, v in d.items() if k in ("das", "arr", "ai_input_interval")}
        names = {f.name for f in fields(cls)}
        out = cls(**{k: v for k, v in d.items() if k in names})
        out.clear_delay = tuple(int(v) for v in out.clear_delay)
        return out


def make_pieces(seed: int | None, length: int = 1400, randomizer: str = "bag") -> np.ndarray:
    """Seedable piece sequence shared by every Tetris player of a match (int8 piece types)."""
    rng = np.random.default_rng(None if seed is None else int(seed) + 104729)
    if randomizer == "random":
        return rng.integers(0, N_PIECES, size=length).astype(np.int8)
    out = np.empty(length, dtype=np.int8)
    for k in range(0, length, N_PIECES):
        out[k:k + N_PIECES] = rng.permutation(N_PIECES)[:min(N_PIECES, length - k)]
    return out
