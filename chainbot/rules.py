"""Rule constants, configurable rule set, timing table and the pair sequence."""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields, replace

import numpy as np

W = 6            # columns
H = 13           # rows stored (12 visible + 1 hidden)
VIS = 12         # visible rows; blobs in the hidden row never connect or pop
EMPTY = 0
GARBAGE = 6      # colours are 1..5
SPAWN_X = 2      # third column
SPAWN_Y = 11     # axis blob spawns in the top visible row, its partner in the hidden row
FPS = 60

# move index <-> (column of the axis blob, rotation). rot: 0 partner up, 1 right, 2 down, 3 left
N_MOVES = 22
MOVE_X = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5], dtype=np.int8)
MOVE_ROT = np.array([0] * 6 + [1] * 5 + [2] * 6 + [3] * 5, dtype=np.int8)

# scoring tables
CHAIN_POWER = np.array([0, 8, 16, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384,
                        416, 448, 480, 512, 544, 576, 608, 640, 672], dtype=np.int32)
COLOR_BONUS = np.array([0, 0, 3, 6, 12, 24], dtype=np.int32)
GROUP_BONUS = np.array([0, 0, 0, 0, 0, 2, 3, 4, 5, 6, 7, 10], dtype=np.int32)

# After margin time the target points shrink every 16 s, at most 14 times: to 3/4, 1/2, 3/8, 1/4, 3/16, 1/8... of
# what they started at, rounded down (Puyo Nexus wiki "Margin time"; ne.jp/asahi/root/inoue "102a", table 14)
MARGIN_STEP_SECONDS = 16
MARGIN_STEPS = 14


def move_index(x: int, rot: int) -> int:
    """Move index for an axis column and rotation, or -1 if it is off the board."""
    if rot == 0:
        return x if 0 <= x <= 5 else -1
    if rot == 1:
        return 6 + x if 0 <= x <= 4 else -1
    if rot == 2:
        return 11 + x if 0 <= x <= 5 else -1
    return 16 + x if 1 <= x <= 5 else -1


@dataclass
class Rules:
    colors: int = 4
    target_points: int = 70          # score per garbage blob
    margin_time: int = 96            # seconds before target points start shrinking, 0 = never
    all_clear_bonus: int = 2100      # points added to the next chain (30 garbage at 70)
    max_garbage_drop: int = 30       # garbage that can fall in one turn
    # When garbage that is due falls. Off (Tsu rules): after every placement, once its chain (if any)
    # has offset what it can, the rest falls. On (Fever rules): a placement that pops holds the garbage
    # back; it falls only after a placement that pops nothing.
    fever_garbage: bool = False
    hard_drop: bool = False
    score_battle: bool = False       # no garbage; first to lead by the margin wins
    score_battle_margin: int = 20000
    first_pairs_3_colors: int = 2    # how many opening pairs are limited to 3 colours

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Rules":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})

    def target_at(self, frame: int) -> int:
        """Points per garbage at a given frame, after margin time reductions."""
        if self.margin_time <= 0:
            return self.target_points
        t = frame // FPS - self.margin_time
        if t < 0:
            return self.target_points
        halvings, odd = divmod(min(MARGIN_STEPS, t // MARGIN_STEP_SECONDS + 1), 2)
        if odd:
            return max(1, self.target_points * 3 >> halvings + 2)
        return max(1, self.target_points >> halvings)


# Frame data of Puyo Puyo Tsu (2P versus), from the Puyo Nexus wiki page "Puyo Puyo Tsu/Frame Data
# Tables" (measured on the original game; the Switch games use the Tsu rule set, but their exact
# animation timings are not documented there and may differ).
#
# Free fall of puyos that drop on their own (a split pair, or puyos above a popped group):
# 16 px per cell, starting at 1 px/frame, gravity 0.1875 px/frame^2, at most 8 px/frame.
# FREE_FALL[n] = frames to fall n cells.
FREE_FALL = (0, 10, 15, 19, 22, 25, 28, 31, 33, 35, 37, 39, 41, 43)
# Garbage falls from rest with a slightly different gravity in each column.
# GARBAGE_FALL[col][n] = frames for garbage in that column to fall n cells.
GARBAGE_FALL = (
    (0, 16, 22, 27, 31, 35, 38, 41, 44, 46, 49, 51, 53, 55),
    (0, 16, 22, 26, 30, 34, 37, 40, 43, 45, 47, 50, 52, 54),
    (0, 17, 24, 29, 33, 37, 40, 43, 46, 49, 52, 54, 56, 59),
    (0, 15, 21, 25, 29, 32, 35, 38, 41, 43, 45, 47, 49, 51),
    (0, 17, 23, 28, 32, 36, 39, 42, 45, 48, 50, 52, 55, 57),
    (0, 15, 21, 26, 30, 33, 36, 39, 41, 44, 46, 48, 51, 53),
)
SPLIT_DELAY = 2              # frames before the second puyo of a split pair starts to fall


def free_fall_frames(cells: int) -> int:
    cells = int(cells)
    if cells <= 0:
        return 0
    if cells < len(FREE_FALL):
        return FREE_FALL[cells]
    return FREE_FALL[-1] + 2 * (cells - len(FREE_FALL) + 1)


def garbage_fall_frames(col: int, cells: int) -> int:
    cells = int(cells)
    if cells <= 0:
        return 0
    t = GARBAGE_FALL[int(col)]
    return t[min(cells, len(t) - 1)] + 2 * max(0, cells - len(t) + 1)


def garbage_fall_cells(col: int, frames: float) -> float:
    """Inverse of garbage_fall_frames: cells a garbage puyo in this column has fallen after
    ``frames`` frames (fractional), following the same accelerating curve as the frame table."""
    return _table_cells(GARBAGE_FALL[int(col)], frames)


def free_fall_cells(frames: float) -> float:
    """Inverse of free_fall_frames: cells a free-falling puyo has dropped after ``frames`` frames."""
    return _table_cells(FREE_FALL, frames)


def _table_cells(t, frames: float) -> float:
    if frames <= 0:
        return 0.0
    if frames < t[1]:
        return (frames / t[1]) ** 2              # starts from rest
    last = len(t) - 1
    if frames >= t[last]:
        return last + (frames - t[last]) / 2.0   # terminal speed beyond the table
    for i in range(1, last):
        if frames < t[i + 1]:
            return i + (frames - t[i]) / (t[i + 1] - t[i])
    return float(last)


TIMING_MODEL = "ppt2-1"     # bump when the default timing changes, so old saved values are dropped
# saved by an earlier model: only the values the settings dialog lets the user change are kept
USER_TIMING = ("fall_interval", "lock_delay", "ai_input_interval")


@dataclass
class Timing:
    """All durations are frames at 60 fps.

    Defaults were measured frame by frame on Puyo Puyo Tetris 2 (Switch) versus footage: soft drop,
    the settle after a pair lands, the pop animation, the constant-speed fall after a pop, the pause
    after that fall lands, the delay before the next pair, split falls and garbage. Split falls and
    garbage follow Puyo Puyo Tsu's frame tables (FREE_FALL, GARBAGE_FALL), which matched the footage.
    The natural fall speed and the lock delay could not be measured (the player always soft-dropped)
    and stay at Tsu's values. ``Timing.tsu()`` gives the original Tsu pace."""
    fall_interval: int = 16      # natural fall, frames per row (Tsu 2P versus, levels 1-4)
    soft_drop_interval: int = 2  # frames per row while down is held (measured: 1 row per 2 frames)
    lock_delay: int = 32         # grace frames a resting pair can still be moved (soft drop locks at once)
    bounce: int = 24             # after a pair (or its split blob) lands, before a pop can start
    pop: int = 47                # a group blinking, bursting and vanishing, until the blobs above start to fall
    chain_fall: int = 2          # frames per row for blobs falling after a pop, at constant speed;
                                 # 0 = Tsu's accelerating free-fall table instead
    land_wait: int = 31          # after the blobs of a pop land, before the next link pops or the chain ends.
                                 # One link lasts pop + chain_fall * rows + land_wait = 82 frames for a 2-row fall
    split_speed: float = 1.0     # how much faster than the tables a split pair settles
    garbage_speed: float = 1.0   # how much faster than the tables garbage falls
    next_delay: int = 4          # after everything settles, before the next pair appears
    use_tables: bool = True      # falls follow the frame tables; False uses the simple formulas below
    settle_base: int = 6         # simple formula: split-fall after locking, plus drop_per_row per row
    drop_base: int = 10          # simple formula: blobs falling after a pop, plus drop_per_row per row
    drop_per_row: int = 2
    garbage_fall: int = 24       # simple formula: garbage falling
    ai_input_interval: int = 3   # frames between AI inputs
    instant: bool = False        # no animations: set by without_animations(), never saved
    model: str = TIMING_MODEL

    def without_animations(self) -> "Timing":
        """The same controls and fall speed, but nothing after a pair locks takes any time: splits, pops, falls,
        garbage and the next pair all happen in the frame of the lock (Match.tick)."""
        return replace(self, instant=True, bounce=0, pop=0, land_wait=0, next_delay=0)

    # -- durations used by the engine
    def split_fall_frames(self, split_rows: int) -> int:
        """The part of the settle phase in which a split puyo is still falling."""
        if split_rows <= 0 or self.instant:
            return 0
        if not self.use_tables:
            frames = self.settle_base + self.drop_per_row * split_rows
        else:
            frames = SPLIT_DELAY + free_fall_frames(split_rows)
        return max(1, int(round(frames / self.split_speed))) if self.split_speed > 0 else frames

    def settle_frames(self, split_rows: int) -> int:
        """After a pair locks: one puyo may drop split_rows on its own, then the bounce.
        A split settles split_speed times faster (the whole phase, so its animation speeds up too)."""
        if self.instant:
            return 0
        if not self.use_tables:
            frames = self.settle_base + self.drop_per_row * split_rows
        else:
            fall = SPLIT_DELAY + free_fall_frames(split_rows) if split_rows > 0 else 0
            frames = fall + self.bounce
        if split_rows > 0 and self.split_speed > 0:
            frames = max(1, int(round(frames / self.split_speed)))
        return frames

    def drop_fall_frames(self, rows: int) -> int:
        """After a pop: how long the puyos above take to fall into the holes (the longest fall decides)."""
        if self.instant:
            return 0
        if not self.use_tables:
            return self.drop_base + self.drop_per_row * rows
        if self.chain_fall > 0:
            return self.chain_fall * max(0, int(rows))
        return free_fall_frames(rows)

    def drop_frames(self, rows: int) -> int:
        """The whole phase after a pop: the fall, then the pause before the next pop check."""
        if not self.use_tables:
            return self.drop_fall_frames(rows)
        return self.drop_fall_frames(rows) + self.land_wait

    def garbage_frames(self, falls) -> int:
        """Garbage landing; falls = [(column, cells fallen)]."""
        if self.instant:
            return 0
        if not self.use_tables:
            return self.garbage_fall
        frames = max((garbage_fall_frames(c, n) for c, n in falls), default=0)
        if frames > 0 and self.garbage_speed > 0:
            frames = max(1, int(round(frames / self.garbage_speed)))
        return frames

    def link_frames(self, rows: int = 2) -> int:
        """Rough length of one chain link: the pop, a typical fall and the pause after it (at least 1: the AIs read
        0 as "not known")."""
        return max(1, self.pop + self.drop_frames(rows))

    def move_frames(self) -> int:
        """Rough length of one placement for a quick player: two inputs, a soft drop of six rows,
        the bounce and the delay before the next pair. The AIs use it with link_frames to judge how
        many pairs the opponent places while a chain resolves or before garbage lands."""
        return 2 + 2 * self.ai_input_interval + 6 * self.soft_drop_interval + self.bounce + self.next_delay

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def tsu(cls, **kw) -> "Timing":
        """Puyo Puyo Tsu's pace from its frame tables (accelerating falls after a pop, no pause after
        them, a 16-frame bounce, a 50-frame pop and a 12-frame delay before the next pair)."""
        for k, v in (("pop", 50), ("bounce", 16), ("chain_fall", 0), ("land_wait", 0), ("next_delay", 12),
                     ("split_speed", 1.0), ("garbage_speed", 1.0)):
            kw.setdefault(k, v)
        return cls(**kw)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Timing":
        d = dict(d or {})
        if d.get("model") in ("tsu-1", "tsu-2", "tsu-3"):
            # the defaults were replaced by measured ones: keep only what the user can set in the dialog
            d = {k: v for k, v in d.items() if k in USER_TIMING}
        elif d.get("model") != TIMING_MODEL:
            # saved by an older version whose defaults were guesses; start from the frame data
            d = {k: v for k, v in d.items() if k == "ai_input_interval"}
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def make_sequence(seed: int | None, colors: int, length: int = 128, first3: int = 2) -> np.ndarray:
    """Seedable pair sequence shared by both players. Shape (length, 2), values 1..colors.

    Every colour comes about equally often (the opening moves the balance by a few puyos), and with more than
    three colours the first `first3` pairs use only three of them. As in the games since Puyo Puyo!! 20th
    Anniversary, those pairs are copied from a 3-colour pool of their own and overwrite what was there: the
    pairs after them are not affected."""
    rng = np.random.default_rng(seed)
    n = length * 2
    pool = np.array([(i % colors) + 1 for i in range(n)], dtype=np.int8)
    rng.shuffle(pool)
    k = min(n, first3 * 2)
    if colors > 3 and k > 0:
        three = rng.permutation(colors)[:3] + 1
        opening = np.array([three[i % 3] for i in range(n)], dtype=np.int8)
        rng.shuffle(opening)
        pool[:k] = opening[:k]
    return pool.reshape(length, 2)
