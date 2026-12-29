"""Puyo Lab game model for the desktop app: variable board size (Classic 6x12, Tiny Puyo 10x18,
and custom 4..12 x 6..20), Live / Paused / Edit modes, link-by-link chain breakdown, undo/redo,
incoming garbage practice, and all six Puyo Challenge modes with modifier-scoped high scores.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..engine import (
    PH_SPAWN, PH_FALL, PH_SETTLE, PH_POP, PH_DROP, PH_GARBAGE, PH_DEAD, FAR, DX, DY, Inputs,
)
from ..rules import (
    GARBAGE, CHAIN_POWER, COLOR_BONUS, GROUP_BONUS, Rules, Timing, make_sequence,
)
from .challenges import (
    PuyoChallengeConfig, puyo_challenge_meta, puyo_challenge_name, puyo_modifier_scope,
)
from .highscores import HighScoreStore, RecordResult, ScoreEntry, format_metric, now_ts

MIN_COLS, MAX_COLS = 4, 12
MIN_ROWS, MAX_ROWS = 6, 20
SEQ_PAIRS = 1024

BOARD_PRESETS: tuple[tuple[str, int, int], ...] = (
    ("Classic (6×12)", 6, 12),
    ("Tiny Puyo (10×18)", 10, 18),
    ("Wide (8×14)", 8, 14),
    ("Pocket (5×10)", 5, 10),
)


def spawn_col(cols: int) -> int:
    return (cols - 1) // 2


def clamp_board_size(cols: int, rows: int) -> tuple[int, int]:
    return (
        max(MIN_COLS, min(MAX_COLS, int(cols))),
        max(MIN_ROWS, min(MAX_ROWS, int(rows))),
    )


# ----------------------------------------------------------------------------- variable-size kernel
def new_board(cols: int, h: int) -> np.ndarray:
    return np.zeros((cols, h), dtype=np.int8)


def get_heights(b: np.ndarray) -> np.ndarray:
    cols, h = b.shape
    hs = np.zeros(cols, dtype=np.int32)
    for x in range(cols):
        y = h - 1
        while y >= 0 and b[x, y] == 0:
            y -= 1
        hs[x] = y + 1
    return hs


def drop_blob(b: np.ndarray, hs: np.ndarray, x: int, col: int) -> int:
    h = b.shape[1]
    y = int(hs[x])
    if y < h:
        b[x, y] = col
        hs[x] = y + 1
        return y
    return -1


def apply_gravity(b: np.ndarray) -> tuple[int, np.ndarray]:
    cols, h = b.shape
    fall = np.zeros((cols, h), dtype=np.int8)
    mx = 0
    for x in range(cols):
        w = 0
        for y in range(h):
            c = int(b[x, y])
            if c != 0:
                if w != y:
                    b[x, w] = c
                    b[x, y] = 0
                    d = y - w
                    fall[x, w] = d
                    if d > mx:
                        mx = d
                w += 1
    return mx, fall


def find_pops(b: np.ndarray, vis: int, chain: int) -> tuple[int, int, int, np.ndarray, list[tuple[int, int]]]:
    """Return (score, popped_blobs, garbage_cleared, mark_grid, groups[(color, size)])."""
    cols, h = b.shape
    mark = np.zeros((cols, h), dtype=np.int8)
    seen = np.zeros((cols, vis), dtype=np.bool_)
    groups: list[tuple[int, int]] = []
    popped = 0
    cmask = 0
    gb = 0

    for x in range(cols):
        for y in range(vis):
            c = int(b[x, y])
            if c < 1 or c > 5 or seen[x, y]:
                continue
            stack = [(x, y)]
            seen[x, y] = True
            grp = []
            while stack:
                kx, ky = stack.pop()
                grp.append((kx, ky))
                for nx, ny in ((kx - 1, ky), (kx + 1, ky), (kx, ky - 1), (kx, ky + 1)):
                    if 0 <= nx < cols and 0 <= ny < vis and not seen[nx, ny] and int(b[nx, ny]) == c:
                        seen[nx, ny] = True
                        stack.append((nx, ny))
            if len(grp) >= 4:
                for gx, gy in grp:
                    mark[gx, gy] = 1
                groups.append((c, len(grp)))
                popped += len(grp)
                cmask |= 1 << c
                gb += int(GROUP_BONUS[min(len(grp), 11)])

    if popped == 0:
        return 0, 0, 0, mark, groups

    garb = 0
    for x in range(cols):
        for y in range(vis):
            if mark[x, y] != 1:
                continue
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < cols and 0 <= ny < vis and int(b[nx, ny]) == GARBAGE and mark[nx, ny] == 0:
                    mark[nx, ny] = 2
                    garb += 1

    colors = bin(cmask).count("1")
    cp = int(CHAIN_POWER[min(max(0, chain - 1), len(CHAIN_POWER) - 1)])
    cb = int(COLOR_BONUS[colors])
    bonus = max(1, min(999, cp + cb + gb))
    return 10 * popped * bonus, popped, garb, mark, groups


def drop_garbage(b: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    cols, h = b.shape
    hs = get_heights(b)
    fall = np.zeros((cols, h), dtype=np.int8)
    if n <= 0:
        return fall
    full, rem = divmod(n, cols)
    for _ in range(full):
        for x in range(cols):
            y = drop_blob(b, hs, x, GARBAGE)
            if y >= 0:
                fall[x, y] = max(1, h - y)
    perm = rng.permutation(cols)
    for i in range(rem):
        x = int(perm[i])
        y = drop_blob(b, hs, x, GARBAGE)
        if y >= 0:
            fall[x, y] = max(1, h - y)
    return fall


@dataclass
class ChainLink:
    n: int
    groups: list[tuple[int, int]]
    popped: int
    garbage_cleared: int
    colors: int
    cp: int
    cb: int
    gb: int
    bonus: int
    score: int
    total: int
    garbage: int


@dataclass
class ChainReport:
    links: list[ChainLink]
    chain: int
    score: int
    garbage: int
    leftover: int
    leftover_before: int
    ac_bonus: int
    target: int
    all_clear: bool
    pending_before: int = 0
    offset: int = 0
    done: bool = True


def analyze_chain_dims(
    board: np.ndarray,
    vis: int,
    target: int = 70,
    leftover_before: int = 0,
    ac_bonus: int = 0,
) -> ChainReport:
    b = board.copy()
    apply_gravity(b)
    links: list[ChainLink] = []
    total = 0
    tp = max(1, int(target))
    for n in range(1, 80):
        score, popped, garb, mark, groups = find_pops(b, vis, n)
        if popped == 0:
            break
        colors = len({c for c, _ in groups})
        cp = int(CHAIN_POWER[min(n - 1, len(CHAIN_POWER) - 1)])
        cb = int(COLOR_BONUS[colors])
        gb = sum(int(GROUP_BONUS[min(sz, 11)]) for _, sz in groups)
        bonus = max(1, min(999, cp + cb + gb))
        total += score
        g_so_far = (total + leftover_before + ac_bonus) // tp
        b[mark != 0] = 0
        links.append(ChainLink(n, groups, popped, garb, colors, cp, cb, gb, bonus, score, total, g_so_far))
        apply_gravity(b)
    empty = bool(np.all(b[:, 0] == 0))
    pts = total + leftover_before + (ac_bonus if links else 0)
    return ChainReport(
        links=links,
        chain=len(links),
        score=total,
        garbage=pts // tp if links else 0,
        leftover=pts % tp if links else leftover_before,
        leftover_before=leftover_before,
        ac_bonus=ac_bonus if links else 0,
        target=tp,
        all_clear=bool(links) and empty,
    )


def first_pops_dims(board: np.ndarray, vis: int) -> np.ndarray | None:
    b = board.copy()
    apply_gravity(b)
    _, n, _, mark, _ = find_pops(b, vis, 1)
    if n <= 0:
        return None
    mark[mark != 1] = 0
    if np.any((mark != 0) & (board != b)):
        return None
    return mark


# ----------------------------------------------------------------------------- piece + lab state
@dataclass
class LabPiece:
    x: int
    y: int
    ca: int
    cc: int
    rot: int = 0
    fall_t: int = 0
    lock_t: int = 0
    armed: bool = False

    def cells(self) -> list[tuple[int, int, int]]:
        return [
            (self.x, self.y, self.ca),
            (self.x + DX[self.rot], self.y + DY[self.rot], self.cc),
        ]


def _cell_free(b: np.ndarray, x: int, y: int) -> bool:
    cols, h = b.shape
    return 0 <= x < cols and 0 <= y <= h and (y >= h or b[x, y] == 0)


def _fits(b: np.ndarray, x: int, y: int, rot: int) -> bool:
    return _cell_free(b, x, y) and _cell_free(b, x + DX[rot], y + DY[rot])


def _try_rotate(b: np.ndarray, x: int, y: int, rot: int, d: int, armed: bool):
    h = b.shape[1]
    nr = (rot + d) % 4
    if _fits(b, x, y, nr):
        return (x, y, nr, False)
    if nr in (1, 3):
        kx = x - DX[nr]
        if _fits(b, kx, y, nr):
            return (kx, y, nr, False)
        if armed:
            fr = (rot + 2) % 4
            if _fits(b, x, y, fr):
                return (x, y, fr, False)
            if fr == 2 and y + 1 <= h - 1 and _fits(b, x, y + 1, fr):
                return (x, y + 1, fr, False)
            return None
        return (x, y, rot, True)
    if nr == 2 and y + 1 <= h - 1 and _fits(b, x, y + 1, nr):
        return (x, y + 1, nr, False)
    return None


@dataclass
class PuyoLabSettings:
    mode: str = "paused"          # "live" | "paused" | "edit"
    cols: int = 6
    rows: int = 12
    colors: int = 4
    next_visible: int = 2
    target_points: int = 70
    fever: bool = False
    first3: int = 2
    fall_interval: int = 16
    chain_speed: float = 1.0
    step_chains: bool = False
    no_animations: bool = False   # pops, falls and the next pair take no time (challenges too)
    ghost: bool = True
    pop_preview: bool = True
    challenge: PuyoChallengeConfig = field(default_factory=PuyoChallengeConfig)


@dataclass
class PuyoChallengeState:
    active: bool = False
    finished: bool = False
    won: bool = False
    reason: str = ""
    elapsed_ms: float = 0.0
    remaining_ms: float = 0.0
    blobs_popped: int = 0
    garbage_cleared: int = 0
    best_chain: int = 0
    best_chain_score: int = 0
    ladder_target: int = 1
    ladder_cleared: int = 0
    ladder_moves_left: int = 0
    next_trickle_ms: float = 0.0
    record: RecordResult | None = None


class PuyoLabGame:
    """Single-player Puyo Lab game engine supporting custom board sizes, editor, and challenges."""

    def __init__(self, settings: PuyoLabSettings | None = None, highscores: HighScoreStore | None = None):
        self.s = settings or PuyoLabSettings()
        self.hs = highscores or HighScoreStore()
        self.on_challenge_end: Callable[[PuyoChallengeState], None] | None = None
        self.undo_stack: list[dict] = []
        self.redo_stack: list[dict] = []
        self.edit_undo: list[tuple[np.ndarray, np.ndarray]] = []
        self.edit_redo: list[tuple[np.ndarray, np.ndarray]] = []
        self.brush = 1
        self.halted = False
        self._resume_frame = -1
        self._chain_acc = 0.0
        self.popup: dict | None = None
        self.report: ChainReport | None = None
        self.ch = PuyoChallengeState()
        self.new_game()

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def vis(self) -> int:
        return self._vis

    @property
    def h(self) -> int:
        return self._vis + 1

    @property
    def is_classic(self) -> bool:
        return self._cols == 6 and self._vis == 12

    @property
    def is_challenge(self) -> bool:
        return self.s.challenge.id != "free"

    def new_game(self, seed: int | None = None):
        self._cols, self._vis = clamp_board_size(self.s.cols, self.s.rows)
        self.s.cols, self.s.rows = self._cols, self._vis
        if self.is_challenge:
            self.s.mode = "live"
        self.seed = int(seed if seed is not None else np.random.default_rng().integers(1, 2**31 - 1))
        self.rng = np.random.default_rng(self.seed + 7919)
        self.seq = make_sequence(self.seed, self.s.colors, SEQ_PAIRS, self.s.first3)
        self.rules = Rules(
            colors=self.s.colors, target_points=self.s.target_points, margin_time=0,
            fever_garbage=self.s.fever, hard_drop=True, first_pairs_3_colors=self.s.first3,
        )
        self.set_no_animations(self.s.no_animations)
        self.board = new_board(self._cols, self.h)
        self.edit_board = new_board(self._cols, self.h)
        self.mark = np.zeros((self._cols, self.h), dtype=np.int8)
        self.fall = np.zeros((self._cols, self.h), dtype=np.int8)
        self.frame = 0
        self.over = False
        self.alive = True
        self.score = 0
        self.pair_idx = 0
        self.pending = 0
        self.leftover = 0
        self.all_clear = False
        self.all_clears = 0
        self.moves = 0
        self.max_chain = 0
        self.sent = 0
        self.chain = 0
        self.chain_score = 0
        self.chains: list[int] = []
        self.play_ms = 0.0
        self.total_blobs_popped = 0
        self.phase = PH_SPAWN
        self.phase_start = 0
        self.phase_end = 0
        self.piece: LabPiece | None = None
        self.inp = Inputs()
        self.report = None
        self.popup = None
        self.halted = False
        self._resume_frame = -1
        self._turn_start = (0, False, 0)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.edit_undo.clear()
        self.edit_redo.clear()
        self._init_challenge()
        self._spawn()

    def set_no_animations(self, on: bool):
        self.s.no_animations = bool(on)
        t = Timing(fall_interval=self.s.fall_interval)
        self.timing = t.without_animations() if on else t

    def _init_challenge(self):
        c = self.s.challenge
        self.ch = PuyoChallengeState()
        if c.id == "free":
            return
        self.ch.active = True
        if c.id in ("score_rush", "chain_crucible", "fever_frenzy"):
            self.ch.remaining_ms = c.time_limit * 1000.0
        elif c.id == "chain_ladder":
            self.ch.ladder_target = 1
            self.ch.ladder_cleared = 0
            if c.ladder_style == "timed":
                self.ch.remaining_ms = c.ladder_budget * 1000.0
            else:
                self.ch.ladder_moves_left = c.ladder_budget
        if c.id == "fever_frenzy":
            self.ch.next_trickle_ms = self._fever_interval_ms()
        if c.id == "garbage_gauntlet":
            init_rows = max(2, min(4, self._vis // 4))
            init_blobs = min(c.target_garbage, init_rows * self._cols) if c.target_garbage > 0 else init_rows * self._cols
            drop_garbage(self.board, init_blobs, self.rng)
            self.ch.next_trickle_ms = 4500.0

    def _fever_interval_ms(self) -> float:
        i = self.s.challenge.intensity
        return 8000.0 if i == "gentle" else 3200.0 if i == "intense" else 5200.0

    def pair(self, idx: int) -> tuple[int, int]:
        k = idx % len(self.seq)
        return int(self.seq[k, 0]), int(self.seq[k, 1])

    def queue_pairs(self, n: int) -> list[tuple[int, int]]:
        start = self.pair_idx if self.s.mode == "edit" else (self.pair_idx + (1 if self.piece is not None else 0))
        return [self.pair(start + k) for k in range(n)]

    def set_mode(self, mode: str):
        if self.is_challenge and mode != "live":
            return
        if self.s.mode == mode:
            return
        if self.s.mode == "edit":
            self.apply_edit()
        self.s.mode = mode
        if mode == "edit":
            self.edit_board = self.board.copy()
            self.edit_undo.clear()
            self.edit_redo.clear()

    def apply_edit(self):
        self.board = self.edit_board.copy()
        self.mark.fill(0)
        mx, self.fall = apply_gravity(self.board)
        self.piece = None
        self.chain = 0
        self.chain_score = 0
        self.alive = True
        self.over = False
        self._set_phase(PH_DROP, self.timing.drop_frames(mx) if mx > 0 else 0)
        self.halted = False
        self.popup = None

    def _set_phase(self, phase: int, dur: int):
        self.phase = phase
        self.phase_start = self.frame
        self.phase_end = self.frame + int(dur)

    def _spawn(self):
        sx, sy = spawn_col(self._cols), self._vis - 1
        if self.board[sx, sy] != 0:
            self.alive = False
            self.over = True
            self.piece = None
            self._set_phase(PH_DEAD, FAR)
            if self.ch.active and not self.ch.finished:
                self._finish_challenge(False, "Topped out")
            return
        if (
            self.ch.active and not self.ch.finished and self.s.challenge.id == "chain_ladder"
            and self.s.challenge.ladder_style == "pieces" and self.moves > 0
        ):
            self.ch.ladder_moves_left -= 1
            if self.ch.ladder_moves_left <= 0:
                self._finish_challenge(False, "Out of pairs for this rung!")
                return
        a, c = self.pair(self.pair_idx)
        self.piece = LabPiece(sx, sy, a, c)
        self._set_phase(PH_FALL, FAR)
        if not self.is_challenge:
            self._push_snapshot()

    def _snapshot(self) -> dict:
        return {
            "board": self.board.copy(),
            "score": self.score,
            "pair_idx": self.pair_idx,
            "pending": self.pending,
            "leftover": self.leftover,
            "all_clear": self.all_clear,
            "all_clears": self.all_clears,
            "moves": self.moves,
            "max_chain": self.max_chain,
            "sent": self.sent,
            "report": copy.deepcopy(self.report),
        }

    def _push_snapshot(self):
        self.undo_stack.append(self._snapshot())
        if len(self.undo_stack) > 300:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def _restore(self, snap: dict):
        self.board = snap["board"].copy()
        self.score = snap["score"]
        self.pair_idx = snap["pair_idx"]
        self.pending = snap["pending"]
        self.leftover = snap["leftover"]
        self.all_clear = snap["all_clear"]
        self.all_clears = snap["all_clears"]
        self.moves = snap["moves"]
        self.max_chain = snap["max_chain"]
        self.sent = snap["sent"]
        self.report = copy.deepcopy(snap["report"])
        self.alive = True
        self.over = False
        self.halted = False
        self.popup = None
        a, c = self.pair(self.pair_idx)
        self.piece = LabPiece(spawn_col(self._cols), self._vis - 1, a, c)
        self._set_phase(PH_FALL, FAR)

    def can_undo(self) -> bool:
        if self.is_challenge:
            return False
        if self.s.mode == "edit":
            return bool(self.edit_undo)
        return len(self.undo_stack) > 1 or (len(self.undo_stack) == 1 and (self.over or self.phase != PH_FALL))

    def can_redo(self) -> bool:
        if self.is_challenge:
            return False
        return bool(self.edit_redo) if self.s.mode == "edit" else bool(self.redo_stack)

    def undo(self):
        if self.is_challenge:
            return
        if self.s.mode == "edit":
            if not self.edit_undo:
                return
            self.edit_redo.append((self.edit_board.copy(), self.seq.copy()))
            b, sq = self.edit_undo.pop()
            self.edit_board = b
            self.seq = sq
            return
        if not self.undo_stack:
            return
        top = self.undo_stack[-1]
        if self.phase == PH_FALL and not self.over and top["moves"] == self.moves:
            if len(self.undo_stack) < 2:
                return
            self.redo_stack.append(self.undo_stack.pop())
        else:
            self.redo_stack.clear()
        self._restore(self.undo_stack[-1])

    def redo(self):
        if self.is_challenge:
            return
        if self.s.mode == "edit":
            if not self.edit_redo:
                return
            self.edit_undo.append((self.edit_board.copy(), self.seq.copy()))
            b, sq = self.edit_redo.pop()
            self.edit_board = b
            self.seq = sq
            return
        if not self.redo_stack:
            return
        s = self.redo_stack.pop()
        self.undo_stack.append(s)
        self._restore(s)

    # ------------------------------------------------------------------ edit helpers
    def edit_paint(self, col: int, row: int, val: int | None = None):
        if not (0 <= col < self._cols and 0 <= row < self.h):
            return
        v = self.brush if val is None else val
        if int(self.edit_board[col, row]) == v:
            return
        self.edit_undo.append((self.edit_board.copy(), self.seq.copy()))
        if len(self.edit_undo) > 300:
            self.edit_undo.pop(0)
        self.edit_redo.clear()
        self.edit_board[col, row] = v

    def edit_clear(self):
        self.edit_undo.append((self.edit_board.copy(), self.seq.copy()))
        self.edit_redo.clear()
        self.edit_board.fill(0)

    def edit_drop_all(self):
        b = self.edit_board.copy()
        mx, _ = apply_gravity(b)
        if mx > 0:
            self.edit_undo.append((self.edit_board.copy(), self.seq.copy()))
            self.edit_redo.clear()
            self.edit_board = b

    def edit_simulate_chain(self) -> ChainReport:
        rep = analyze_chain_dims(self.edit_board, self._vis, self.s.target_points)
        self.report = rep
        return rep

    # ------------------------------------------------------------------ tick & challenge clock
    def update(self, dt_ms: float):
        if self.s.mode == "edit" and not self.is_challenge:
            return
        if not self.over and (self.ch.active or self.moves > 0):
            self.play_ms += dt_ms
        if self.ch.active and not self.ch.finished and not self.over:
            self._tick_challenge_clock(dt_ms)
        if self.over or self.halted:
            return
        if self.phase == PH_FALL:
            self.tick_frame()
            if not self.s.no_animations:
                return
        sp = 0.0 if self.s.no_animations else 1.0 if self.is_challenge else self.s.chain_speed
        if sp <= 0:
            for _ in range(5000):
                if self.over or self.halted or self.phase == PH_FALL:
                    break
                self.tick_frame()
            return
        self._chain_acc += sp
        while self._chain_acc >= 1.0:
            self._chain_acc -= 1.0
            self.tick_frame()
            if self.over or self.halted or self.phase == PH_FALL:
                self._chain_acc = 0.0
                break

    def _tick_challenge_clock(self, dt_ms: float):
        ch = self.ch
        c = self.s.challenge
        ch.elapsed_ms += dt_ms
        if c.id in ("score_rush", "chain_crucible", "fever_frenzy") or (c.id == "chain_ladder" and c.ladder_style == "timed"):
            ch.remaining_ms = max(0.0, ch.remaining_ms - dt_ms)
            if ch.remaining_ms <= 0.0:
                self._finish_challenge(c.id != "chain_ladder", "Time's up!")
                return
        if c.id == "fever_frenzy" and ch.elapsed_ms >= ch.next_trickle_ms:
            amt = round(self._cols * 1.5) if c.intensity == "intense" else self._cols
            self.pending += amt
            ch.next_trickle_ms += self._fever_interval_ms()
        if c.id == "garbage_gauntlet" and ch.elapsed_ms >= ch.next_trickle_ms:
            on_board = int(np.sum(self.board == GARBAGE)) + self.pending
            want = max(self._cols * 2, (self._cols * self._vis) // 4)
            if on_board < want:
                # (garbage offset by a chain never lands: it still has to come, or the target could not be reached)
                rem = (c.target_garbage - ch.garbage_cleared - on_board) if c.target_garbage > 0 else self._cols * 2
                drop = min(rem, self._cols)
                if drop > 0:
                    self.pending += drop
            ch.next_trickle_ms += 3800.0

    def tick_frame(self):
        if self.over or self.halted:
            return
        if self.phase == PH_FALL:
            self._turn_start = (self.leftover, self.all_clear, self.pending)
        if (
            self.s.step_chains and not self.is_challenge and self.phase == PH_DROP
            and self.frame + 1 >= self.phase_end and self._resume_frame != self.frame
        ):
            _, n, _, _, _ = find_pops(self.board, self._vis, 1)
            if n > 0:
                self.halted = True
                return
        self.frame += 1
        live = self.s.mode == "live" or self.is_challenge
        if self.phase == PH_FALL and self.piece is not None:
            self._tick_piece(live)
        elif self.phase != PH_DEAD and self.frame >= self.phase_end:
            self._advance()

    def resume(self):
        if self.halted:
            self.halted = False
            self._resume_frame = self.frame

    def _tick_piece(self, live: bool):
        p = self.piece
        assert p is not None
        inp = self.inp
        if inp.ccw:
            r = _try_rotate(self.board, p.x, p.y, p.rot, -1, p.armed)
            if r is not None:
                p.x, p.y, p.rot, p.armed = r
        if inp.cw:
            r = _try_rotate(self.board, p.x, p.y, p.rot, 1, p.armed)
            if r is not None:
                p.x, p.y, p.rot, p.armed = r
        if inp.left and _fits(self.board, p.x - 1, p.y, p.rot):
            p.x -= 1
            p.armed = False
        if inp.right and _fits(self.board, p.x + 1, p.y, p.rot):
            p.x += 1
            p.armed = False
        if inp.hard or (not live and inp.down):
            while _fits(self.board, p.x, p.y - 1, p.rot):
                p.y -= 1
                self.score += 1
            self._lock()
            inp.clear()
            return
        if live:
            if inp.down:
                p.fall_t += 1
                if p.fall_t >= self.timing.soft_drop_interval:
                    p.fall_t = 0
                    if _fits(self.board, p.x, p.y - 1, p.rot):
                        p.y -= 1
                        self.score += 1
                    else:
                        self._lock()
            else:
                p.fall_t += 1
                if p.fall_t >= self.timing.fall_interval:
                    p.fall_t = 0
                    if _fits(self.board, p.x, p.y - 1, p.rot):
                        p.y -= 1
                if not _fits(self.board, p.x, p.y - 1, p.rot):
                    p.lock_t += 1
                    if p.lock_t >= self.timing.lock_delay:
                        self._lock()
        inp.left = inp.right = inp.cw = inp.ccw = inp.hard = False

    def _lock(self):
        p = self.piece
        assert p is not None
        hs = get_heights(self.board)
        self.fall.fill(0)
        mx = 0
        for cx, cy, col in sorted(p.cells(), key=lambda c: c[1]):
            ly = drop_blob(self.board, hs, cx, col)
            if ly >= 0:
                self.fall[cx, ly] = max(0, cy - ly)
                mx = max(mx, cy - ly)
        self.piece = None
        self.moves += 1
        self.pair_idx += 1
        self.chain = 0
        self.chain_score = 0
        self._set_phase(PH_SETTLE, self.timing.settle_frames(mx))

    def _advance(self):
        if self.phase == PH_SPAWN:
            self._spawn()
        elif self.phase in (PH_SETTLE, PH_DROP):
            self._check_pop()
        elif self.phase == PH_POP:
            self.board[self.mark != 0] = 0
            mx, self.fall = apply_gravity(self.board)
            self._set_phase(PH_DROP, self.timing.drop_frames(mx))
        elif self.phase == PH_GARBAGE:
            self._set_phase(PH_SPAWN, self.timing.next_delay)

    def _check_pop(self):
        score, popped, garb, mark, _ = find_pops(self.board, self._vis, self.chain + 1)
        if popped > 0:
            self.mark = mark
            if self.chain == 0:
                lo, ac, pend = self._turn_start
                rep = analyze_chain_dims(self.board, self._vis, self.rules.target_points, lo, self.rules.all_clear_bonus if ac else 0)
                rep.pending_before = pend
                rep.offset = min(pend, rep.garbage)
                rep.done = False
                self.report = rep
            self.chain += 1
            self.score += score
            self.chain_score += score
            pts = score + self.leftover
            if self.all_clear and self.chain == 1:
                pts += self.rules.all_clear_bonus
                self.all_clear = False
            g = pts // max(1, self.rules.target_points)
            self.leftover = pts % max(1, self.rules.target_points)
            if self.pending > 0 and g > 0:
                off = min(self.pending, g)
                self.pending -= off
                g -= off
            self.sent += g
            self.popup = {"text": f"{self.chain}-chain!" if self.chain > 1 else "1-chain", "frame": self.frame, "chain": self.chain}
            self.total_blobs_popped += popped
            if self.ch.active and not self.ch.finished:
                self.ch.blobs_popped += popped
                self.ch.garbage_cleared += garb
                c = self.s.challenge
                if c.id == "pop_blitz" and self.ch.blobs_popped >= c.target_blobs:
                    self._finish_challenge(True, f"{c.target_blobs} blobs popped!")
                elif c.id == "garbage_gauntlet" and c.target_garbage > 0 and self.ch.garbage_cleared >= c.target_garbage:
                    self._finish_challenge(True, f"All {c.target_garbage} garbage cleared!")
            self._set_phase(PH_POP, self.timing.pop)
            return

        if self.chain > 0:
            self.max_chain = max(self.max_chain, self.chain)
            self.chains.append(self.chain)
            if self.report is not None:
                self.report.done = True
            if self.ch.active and not self.ch.finished:
                if self.chain > self.ch.best_chain or (self.chain == self.ch.best_chain and self.chain_score > self.ch.best_chain_score):
                    self.ch.best_chain = self.chain
                    self.ch.best_chain_score = self.chain_score
                c = self.s.challenge
                if c.id == "chain_ladder" and self.chain >= self.ch.ladder_target:
                    self.ch.ladder_cleared = self.ch.ladder_target
                    self.ch.ladder_target += 1
                    if c.ladder_style == "timed":
                        self.ch.remaining_ms += (15 + 3 * self.ch.ladder_cleared) * 1000.0
                    else:
                        self.ch.ladder_moves_left = c.ladder_budget + 1
                    self.popup = {"text": f"RUNG {self.ch.ladder_cleared}!", "frame": self.frame, "chain": self.ch.ladder_cleared}
            if bool(np.all(self.board[:, 0] == 0)):
                self.all_clear = True
                self.all_clears += 1
                self.popup = {"text": "ALL CLEAR", "frame": self.frame}

        if self.pending > 0 and not (self.chain > 0 and self.rules.fever_garbage):
            cap = max(self.rules.max_garbage_drop, self._cols * 5)
            n2 = min(self.pending, cap)
            self.pending -= n2
            self.fall = drop_garbage(self.board, n2, self.rng)
            falls = [(x % 6, int(self.fall[x].max())) for x in range(self._cols) if int(self.fall[x].max()) > 0]
            self._set_phase(PH_GARBAGE, self.timing.garbage_frames(falls))
            return
        self._set_phase(PH_SPAWN, self.timing.next_delay)

    def play_move_6x12(self, x: int, rot: int) -> bool:
        """Instantly place the pair at (x, rot) — used by Bot move on classic 6x12."""
        if self.is_challenge or not self.is_classic or self.s.mode == "edit" or self.over or self.piece is None or self.phase != PH_FALL:
            return False
        hs = get_heights(self.board)
        self.piece.x = x
        self.piece.rot = rot
        land = max(int(hs[x]), int(hs[x + DX[rot]])) + (1 if rot == 2 else 0)
        self.piece.y = land
        self.score += max(0, (self._vis - 1) - land)
        self._lock()
        return True

    def _finish_challenge(self, won: bool, reason: str):
        ch = self.ch
        if not ch.active or ch.finished:
            return
        ch.finished = True
        ch.won = won
        ch.reason = reason
        self.over = True

        c = self.s.challenge
        meta = puyo_challenge_meta(c)
        value = 0.0
        secondary: float | None = None
        secondary_label = ""
        eligible = True
        if c.id in ("score_rush", "fever_frenzy"):
            value, secondary, secondary_label = float(self.score), float(self.max_chain), "max chain"
            eligible = value > 0
        elif c.id == "chain_crucible":
            value, secondary, secondary_label = float(ch.best_chain), float(ch.best_chain_score), "chain pts"
            eligible = value > 0
        elif c.id == "pop_blitz":
            value, secondary, secondary_label = round(ch.elapsed_ms), float(self.moves), "pairs"
            eligible = won
        elif c.id == "chain_ladder":
            value, secondary, secondary_label = float(ch.ladder_cleared), float(self.score), "score"
            eligible = value > 0
        elif c.id == "garbage_gauntlet":
            if c.target_garbage > 0:
                value, secondary, secondary_label = round(ch.elapsed_ms), float(self.moves), "pairs"
                eligible = won
            else:
                value, secondary, secondary_label = float(ch.garbage_cleared), float(self.score), "score"
                eligible = value > 0

        if eligible:
            mods, mod_label, _ = puyo_modifier_scope(
                c, cols=self._cols, rows=self._vis, colors=self.s.colors, first3=self.s.first3,
                target_points=self.s.target_points, fever=self.s.fever, fall_interval=self.s.fall_interval,
                no_animations=self.s.no_animations,
            )
            summary = f"{self.moves} pairs · max {self.max_chain}-ch · {self.score:,} pts"
            ch.record = self.hs.record(
                game="puyo", mode_id=c.id, mode_name=puyo_challenge_name(c), mods=mods, mod_label=mod_label,
                metric=meta.metric, lower_is_better=meta.lower_is_better,
                entry=ScoreEntry(
                    value=value, secondary=secondary, secondary_label=secondary_label,
                    elapsed_ms=int(round(ch.elapsed_ms)), pieces=self.moves, date=now_ts(), summary=summary,
                ),
            )
        if self.on_challenge_end is not None:
            self.on_challenge_end(ch)

    def challenge_goal_text(self) -> str:
        if not self.ch.active:
            return ""
        c = self.s.challenge
        if c.id in ("score_rush", "fever_frenzy"):
            return format_metric(self.score, "score")
        if c.id == "chain_crucible":
            return f"{self.ch.best_chain}-chain"
        if c.id == "pop_blitz":
            return f"{self.ch.blobs_popped} / {c.target_blobs} blobs"
        if c.id == "chain_ladder":
            return f"Target: {self.ch.ladder_target}-chain (best {self.ch.ladder_cleared})"
        if c.id == "garbage_gauntlet":
            return f"{self.ch.garbage_cleared} / {c.target_garbage} cleared" if c.target_garbage > 0 else f"{self.ch.garbage_cleared} cleared"
        return ""
