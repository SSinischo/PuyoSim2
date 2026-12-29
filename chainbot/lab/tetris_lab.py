"""Tetris Lab game model for the desktop app: Live / Paused / Edit / Opening Trainer modes,
seven creative Challenge Modes with modifier-scoped high scores, clear breakdown history,
incoming garbage/cheese practice, undo/redo and Tetris AI hint/move support.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ..engine import Match, PH_FALL
from ..paths import data_dir
from ..tetris import core as tc, openbook
from ..tetris.engine import TetrisPlayer
from ..tetris.rules import (
    W, H, VIS, GARBAGE_COLOR, TS_MINI, TS_FULL,
    TetrisRules, TetrisTiming, make_pieces, gauge_nuisance, CELLS,
)
from .challenges import (
    TetrisChallengeConfig, tetris_challenge_meta, tetris_challenge_name,
    tetris_modifier_scope, marathon_gravity,
)
from .highscores import HighScoreStore, RecordResult, ScoreEntry, format_metric, now_ts


def _clear_label(info: dict) -> str:
    lines = int(info.get("lines", 0))
    spin = int(info.get("spin", 0))
    words = ("", "Single", "Double", "Triple", "Tetris")
    if spin == TS_FULL:
        base = "T-Spin " + ("Zero", "Single", "Double", "Triple")[min(max(lines, 0), 3)]
    elif spin == TS_MINI:
        base = "Mini T-Spin" + (f" {words[lines]}" if 0 < lines < len(words) else "")
    else:
        base = words[lines] if 0 <= lines < len(words) else f"{lines}L"
    tags = []
    if info.get("b2b"):
        tags.append("B2B")
    if int(info.get("combo", -1)) >= 1:
        tags.append(f"{info['combo']}C")
    if info.get("pc"):
        tags.append("PC")
    return f"{base} · {' '.join(tags)}" if tags else base


def _colors_to_board(colors: np.ndarray) -> np.ndarray:
    b = np.zeros(H, dtype=np.uint16)
    for y in range(H):
        row = 0
        for x in range(W):
            if colors[x, y] != 0:
                row |= 1 << x
        b[y] = row
    return b


@dataclass
class TetrisLabSettings:
    mode: str = "paused"          # "live" | "paused" | "edit" | "opener"
    next_count: int = 5
    hold: bool = True
    randomizer: str = "bag"       # "bag" | "random"
    gravity: float = 36.0
    soft_drop: float = 20.0
    lock_delay: int = 30
    move_resets: int = 15
    clear_speed: float = 1.0
    no_animations: bool = False   # clears and the next piece take no time (challenges too)
    tspin_minis: bool = True
    b2b_bonus: int = 1
    combo_table: str = "ppt"
    ghost: bool = True
    opener_target: str = "TKI"
    opener_guided: bool = True
    opener_smart_bag: bool = True
    challenge: TetrisChallengeConfig = field(default_factory=TetrisChallengeConfig)


@dataclass
class OpenerState:
    target: str = "TKI"
    plan: openbook.BookPlan | None = None
    status: str = "building"      # "building" | "complete" | "off_book"
    stage_title: str = "TKI"
    placed: int = 0
    total: int = 0
    stages_completed: int = 0
    mistakes: int = 0
    elapsed_ms: float = 0.0
    peek: bool = False
    message: str = ""
    recorded: bool = False        # counted for the mastery table (once per drill, also after an undo)


@dataclass
class TetrisChallengeState:
    active: bool = False
    finished: bool = False
    won: bool = False
    reason: str = ""
    elapsed_ms: float = 0.0
    remaining_ms: float = 0.0
    total_attack: int = 0
    max_combo: int = 0
    cheese_spawned: int = 0
    cheese_cleared: int = 0
    level: int = 1
    record: RecordResult | None = None


class OpenerMasteryStore:
    def __init__(self, path: Path | None = None):
        self.path = path or (data_dir() / "opener_mastery.json")
        self.data: dict[str, dict] = {}
        self.load()

    def load(self):
        if not self.path.exists():
            self.data = {}
            return
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            self.data = {}

    def record(self, opener: str, clean: bool, elapsed_ms: float):
        cur = self.data.get(opener, {"drills": 0, "clean": 0, "streak": 0, "best_ms": None})
        cur["drills"] = int(cur.get("drills", 0)) + 1
        if clean:
            cur["clean"] = int(cur.get("clean", 0)) + 1
            cur["streak"] = int(cur.get("streak", 0)) + 1
            best = cur.get("best_ms")
            if best is None or elapsed_ms < best:
                cur["best_ms"] = int(round(elapsed_ms))
        else:
            cur["streak"] = 0
        self.data[opener] = cur
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")


class TetrisLabGame:
    """Single-player Tetris Lab game model."""

    def __init__(
        self,
        settings: TetrisLabSettings | None = None,
        highscores: HighScoreStore | None = None,
        mastery: OpenerMasteryStore | None = None,
    ):
        self.s = settings or TetrisLabSettings()
        self.hs = highscores or HighScoreStore()
        self.mastery = mastery or OpenerMasteryStore()
        self.on_challenge_end: Callable[[TetrisChallengeState], None] | None = None
        self.undo_stack: list[dict] = []
        self.redo_stack: list[dict] = []
        self.edit_undo: list[tuple[np.ndarray, np.ndarray, int]] = []
        self.edit_redo: list[tuple[np.ndarray, np.ndarray, int]] = []
        self.history: list[dict] = []
        self.brush = 1
        self.popup: dict | None = None
        self._clear_acc = 0.0
        self._book: openbook.Book | None = None
        self._prev_plan: openbook.BookPlan | None = None
        self.opener = OpenerState()
        self.ch = TetrisChallengeState()
        self._cheese_rng = np.random.default_rng(1)
        self._last_cheese_hole = -1
        self.new_game()

    @property
    def p(self) -> TetrisPlayer:
        return self.m.players[0]

    @property
    def is_challenge(self) -> bool:
        return self.s.challenge.id != "free"

    def trules(self) -> TetrisRules:
        return TetrisRules(
            next_count=self.s.next_count,
            hold=self.s.hold,
            hard_drop=True,
            randomizer="bag" if self.s.mode == "opener" else self.s.randomizer,
            tspin_minis=self.s.tspin_minis,
            b2b_bonus=self.s.b2b_bonus,
            combo_table=self.s.combo_table,
        )

    def ttiming(self) -> TetrisTiming:
        grav = marathon_gravity(self.ch.level or 1) if self.s.challenge.id == "marathon_ascent" else self.s.gravity
        t = TetrisTiming(
            gravity=grav,
            soft_drop=self.s.soft_drop,
            lock_delay=self.s.lock_delay,
            move_resets=self.s.move_resets,
        )
        return t.without_animations() if self.s.no_animations else t

    def set_no_animations(self, on: bool):
        self.s.no_animations = bool(on)
        self.m.ttiming = self.ttiming()

    def _pick_opener_seed(self, target: str) -> int:
        base = int(np.random.default_rng().integers(1, 2**31 - 1))
        if not self.s.opener_smart_bag or target == "any" or target not in openbook.NAMES:
            return base
        book = openbook.Book([target], target, rng=np.random.default_rng(1), minis=self.s.tspin_minis)
        empty = np.zeros(H, dtype=np.uint16)
        tr = self.trules()
        for k in range(140):
            sd = (base + k * 7919) & 0x7FFFFFFF
            pieces = make_pieces(sd, 28, "bag")
            obs = type("_Obs", (), {
                "board": empty, "piece": int(pieces[0]), "queue": tuple(int(x) for x in pieces[1:7]),
                "hold": -1, "can_hold": self.s.hold, "rules": tr, "move_no": 0, "bag_left": (int(pieces[6]),),
            })()
            plan = book.plan(obs, self.s.hold)
            if plan is not None and (plan.complete or plan.inbook >= 6):
                return sd
        return base

    def new_game(self, seed: int | None = None):
        if self.is_challenge:
            self.s.mode = "live"
        is_opener = self.s.mode == "opener" and not self.is_challenge
        sd = int(
            seed if seed is not None else (
                self._pick_opener_seed(self.s.opener_target) if is_opener
                else np.random.default_rng().integers(1, 2**31 - 1)
            )
        )
        self.ch = TetrisChallengeState()
        self.m = Match(trules=self.trules(), ttiming=self.ttiming(), seed=sd, kinds=("tetris",))
        self.edit_colors = np.zeros((W, H), dtype=np.int8)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.edit_undo.clear()
        self.edit_redo.clear()
        self.history.clear()
        self.popup = None
        self.play_ms = 0.0
        self.total_attack = 0
        self.best_combo = 0
        self._init_challenge()
        self._init_opener()
        self.p.gravity = self.s.mode == "live" or self.is_challenge
        self.p._spawn()
        self._drain_events()
        if is_opener:
            self._refresh_opener(after_placement=False)
        if self.s.mode == "edit" and not self.is_challenge:
            self.enter_edit()

    def _init_opener(self):
        target = self.s.opener_target
        self.opener = OpenerState(target=target, stage_title="Any Opener" if target == "any" else target)
        self._prev_plan = None
        if self.s.mode == "opener" and not self.is_challenge:
            names = openbook.CLASSIC if (target == "any" or target not in openbook.NAMES) else (target,)
            prefer = None if (target == "any" or target not in openbook.NAMES) else target
            self._book = openbook.Book(names, prefer, rng=np.random.default_rng(self.m.seed + 3), minis=self.s.tspin_minis)
        else:
            self._book = None

    def _init_challenge(self):
        c = self.s.challenge
        if c.id == "free":
            return
        self.ch.active = True
        self.ch.level = 1
        if c.id in ("ultra_surge", "line_harvest", "spin_doctor", "combo_tower"):
            self.ch.remaining_ms = c.time_limit * 1000.0
        if c.id == "cheese_carver":
            self._cheese_rng = np.random.default_rng(self.m.seed + 99991)
            self._last_cheese_hole = -1
            self._inject_cheese(min(c.target_lines, c.cheese_height))

    def _count_garbage_rows(self) -> int:
        return int(np.sum(np.any(self.p.colors == GARBAGE_COLOR, axis=0)))

    def _inject_cheese(self, n: int):
        p = self.p
        for _ in range(n):
            hole = int(self._cheese_rng.integers(0, W))
            if hole == self._last_cheese_hole:
                hole = (hole + 1 + int(self._cheese_rng.integers(0, W - 1))) % W
            self._last_cheese_hole = hole
            over = bool(tc.add_garbage(p.board, 1, hole))
            p.colors[:, 1:] = p.colors[:, :-1]
            p.colors[:, 0] = GARBAGE_COLOR
            p.colors[hole, 0] = 0
            self.ch.cheese_spawned += 1
            if over:
                p._die("garbage out")
                break

    def _top_up_cheese(self):
        if self.s.challenge.id != "cheese_carver" or not self.ch.active or self.ch.finished:
            return
        c = self.s.challenge
        cur = self._count_garbage_rows()
        self.ch.cheese_cleared = max(0, self.ch.cheese_spawned - cur)
        if self.ch.cheese_cleared >= c.target_lines:
            self._finish_challenge(True, f"All {c.target_lines} cheese lines carved!")
            return
        rem = c.target_lines - self.ch.cheese_spawned
        if rem > 0 and cur < c.cheese_height:
            self._inject_cheese(min(rem, c.cheese_height - cur))

    # ------------------------------------------------------------------ modes & edit
    def set_mode(self, mode: str):
        if self.is_challenge and mode != "live":
            return
        if self.s.mode == mode:
            return
        if self.s.mode == "edit":
            self.apply_edit()
        self.s.mode = mode
        if mode == "edit":
            self.enter_edit()
        elif mode == "opener":
            self.new_game()
        else:
            self._book = None
            self.p.gravity = mode == "live"

    def enter_edit(self):
        if self.is_challenge:
            return
        for _ in range(500):
            if self.m.over or self.p.phase == PH_FALL:
                break
            self.p.inp.clear()
            self.m.tick()
            self._drain_events()
        self.edit_colors = self.p.colors.copy()
        self.edit_undo.clear()
        self.edit_redo.clear()

    def apply_edit(self):
        p = self.p
        p.colors[:] = self.edit_colors
        p.board[:] = _colors_to_board(self.edit_colors)
        p.clear_rows = ()
        p.clear_colors_before = None
        p.alive = True
        self.m.over = False
        self.m.winner = None
        if p.piece is None:
            p._spawn()
            self._drain_events()

    def edit_paint(self, col: int, row: int, val: int | None = None):
        if not (0 <= col < W and 0 <= row < VIS + 2):
            return
        v = self.brush if val is None else val
        if int(self.edit_colors[col, row]) == v:
            return
        self.edit_undo.append((self.edit_colors.copy(), self.m.pieces.copy(), self.p.hold_piece))
        if len(self.edit_undo) > 300:
            self.edit_undo.pop(0)
        self.edit_redo.clear()
        self.edit_colors[col, row] = v

    def edit_add_garbage_row(self):
        self.edit_undo.append((self.edit_colors.copy(), self.m.pieces.copy(), self.p.hold_piece))
        self.edit_redo.clear()
        hole = int(np.random.default_rng().integers(0, W))
        self.edit_colors[:, 1:] = self.edit_colors[:, :-1]
        self.edit_colors[:, 0] = GARBAGE_COLOR
        self.edit_colors[hole, 0] = 0

    def edit_clear_full_rows(self):
        rows = [y for y in range(H) if bool(np.all(self.edit_colors[:, y] != 0))]
        if not rows:
            return
        self.edit_undo.append((self.edit_colors.copy(), self.m.pieces.copy(), self.p.hold_piece))
        self.edit_redo.clear()
        mask = 0
        for y in rows:
            mask |= 1 << y
        tc.clear_colors(self.edit_colors, mask)

    def edit_clear_all(self):
        self.edit_undo.append((self.edit_colors.copy(), self.m.pieces.copy(), self.p.hold_piece))
        self.edit_redo.clear()
        self.edit_colors.fill(0)

    # ------------------------------------------------------------------ undo / redo
    def _push_snapshot(self):
        self.undo_stack.append({
            "m": copy.deepcopy(self.m),
            "history": copy.deepcopy(self.history[:40]),
            "opener": (self.opener.stages_completed, self.opener.status) if self.s.mode == "opener" else None,
        })
        if len(self.undo_stack) > 300:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def _restore(self, snap: dict):
        self.m = copy.deepcopy(snap["m"])
        self.m.ttiming = self.ttiming()             # (the settings may have changed since)
        self.history = copy.deepcopy(snap["history"])
        self.popup = None
        self.p.inp.clear()
        self.p.gravity = self.s.mode == "live" or self.is_challenge
        if self.s.mode == "opener" and snap["opener"] is not None:
            # mistakes stay: a build that needed an undo is not a clean one
            self.opener.stages_completed, self.opener.status = snap["opener"]
            self._refresh_opener(after_placement=False)

    def can_undo(self) -> bool:
        if self.is_challenge:
            return False
        if self.s.mode == "edit":
            return bool(self.edit_undo)
        return len(self.undo_stack) > 1 or (len(self.undo_stack) == 1 and (self.m.over or self.p.phase != PH_FALL))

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
            self.edit_redo.append((self.edit_colors.copy(), self.m.pieces.copy(), self.p.hold_piece))
            c, pcs, hld = self.edit_undo.pop()
            self.edit_colors, self.m.pieces, self.p.hold_piece = c, pcs, hld
            return
        if not self.undo_stack:
            return
        top = self.undo_stack[-1]
        if self.p.phase == PH_FALL and not self.m.over and top["m"].players[0].moves == self.p.moves:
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
            self.edit_undo.append((self.edit_colors.copy(), self.m.pieces.copy(), self.p.hold_piece))
            c, pcs, hld = self.edit_redo.pop()
            self.edit_colors, self.m.pieces, self.p.hold_piece = c, pcs, hld
            return
        if not self.redo_stack:
            return
        s = self.redo_stack.pop()
        self.undo_stack.append(s)
        self._restore(s)

    # ------------------------------------------------------------------ tick & Opening Trainer
    def update(self, dt_ms: float):
        if self.s.mode == "edit" and not self.is_challenge:
            return
        if not self.m.over and (self.ch.active or self.p.moves > 0):
            self.play_ms += dt_ms
        if self.ch.active and not self.ch.finished and not self.m.over:
            self.ch.elapsed_ms += dt_ms
            if self.s.challenge.id in ("ultra_surge", "line_harvest", "spin_doctor", "combo_tower"):
                self.ch.remaining_ms = max(0.0, self.ch.remaining_ms - dt_ms)
                if self.ch.remaining_ms <= 0.0:
                    self._finish_challenge(True, "Time's up!")
                    return
        if self.s.mode == "opener" and not self.is_challenge and self.opener.status == "building":
            self.opener.elapsed_ms += dt_ms
        if self.m.over:
            return
        if self.p.phase == PH_FALL:
            self.tick_frame()
            if not self.s.no_animations:
                return
        sp = 0.0 if self.s.no_animations else 1.0 if self.is_challenge else self.s.clear_speed
        if sp <= 0:
            for _ in range(500):
                if self.m.over or self.p.phase == PH_FALL:
                    break
                self.tick_frame()
            return
        self._clear_acc += sp
        while self._clear_acc >= 1.0:
            self._clear_acc -= 1.0
            self.tick_frame()
            if self.m.over or self.p.phase == PH_FALL:
                self._clear_acc = 0.0
                break

    def tick_frame(self):
        m, p = self.m, self.p
        if m.over:
            return
        live = self.s.mode == "live" or self.is_challenge
        if not live and p.phase == PH_FALL and p.piece is not None:
            inp = p.inp
            if inp.hold:
                p._hold()
                if self.s.mode == "opener":
                    self._refresh_opener(after_placement=False)
            if p.piece is not None:
                if inp.ccw:
                    p._rotate(-1)
                if inp.cw:
                    p._rotate(1)
                if inp.left:
                    p._shift(-1)
                if inp.right:
                    p._shift(1)
                if inp.down and tc.fits(p.board, p.piece.type, p.piece.rot, p.piece.x, p.piece.y - 1):
                    p.piece.y -= 1
                    p.piece.rotated = False
                    p.score += 1
                if inp.hard:
                    ny = int(tc.drop_y(p.board, p.piece.type, p.piece.rot, p.piece.x, p.piece.y))
                    if ny < p.piece.y:
                        p.score += 2 * (p.piece.y - ny)
                        p.piece.rotated = False
                        p.piece.y = ny
                    p._lock()
                    self._drain_events()
            inp.clear()
            m.frame += 1
            return
        p.gravity = live
        m.tick()
        self._drain_events()
        if m.over and self.ch.active and not self.ch.finished:
            self._finish_challenge(False, "Topped out")

    def _drain_events(self):
        if not self.m.events:
            return
        evs = self.m.events
        self.m.events = []
        p = self.p
        for frame, _, kind, data in evs:
            if kind == "clear":
                att = int(data.get("attack", 0))
                self.history.insert(0, {
                    "label": _clear_label(data),
                    "lines": int(data.get("lines", 0)),
                    "spin": int(data.get("spin", 0)),
                    "b2b": bool(data.get("b2b")),
                    "combo": int(data.get("combo", -1)),
                    "pc": bool(data.get("pc")),
                    "attack": att,
                    "gauge_nuisance": gauge_nuisance(att) if att > 0 else 0,
                    "frame": frame,
                })
                if len(self.history) > 40:
                    self.history = self.history[:40]
                self.popup = dict(data, frame=frame)
                self.total_attack += att
                if int(data.get("combo", -1)) >= 1:
                    self.best_combo = max(self.best_combo, int(data["combo"]))
                if self.ch.active and not self.ch.finished:
                    self.ch.total_attack += att
                    if int(data.get("combo", -1)) >= 1:
                        self.ch.max_combo = max(self.ch.max_combo, int(data["combo"]))
                    c = self.s.challenge
                    if c.id == "flash_sprint" and p.lines >= c.target_lines:
                        self._finish_challenge(True, f"{c.target_lines} lines cleared!")
                    elif c.id == "marathon_ascent":
                        lv = p.lines // 10 + 1
                        if lv != self.ch.level:
                            self.ch.level = lv
                            self.m.ttiming.gravity = marathon_gravity(lv)
                        if c.target_lines > 0 and p.lines >= c.target_lines:
                            self._finish_challenge(True, f"Marathon {c.target_lines}L complete!")
            elif kind == "spawn":
                self._top_up_cheese()
                if self.s.mode == "opener" and not self.is_challenge and p.moves > 0:
                    self._refresh_opener(after_placement=True)
                if not self.is_challenge:
                    self._push_snapshot()

    def _refresh_opener(self, after_placement: bool):
        if self._book is None or self.p.piece is None:
            return
        prev = self._prev_plan
        plan = self._book.plan(self.p.observe(), self.s.hold)
        self.opener.plan = plan
        if plan is not None:
            if after_placement and prev is not None and plan.stage.idx != prev.stage.idx and plan.placed <= prev.placed:
                self.opener.stages_completed += 1
                self.opener.message = f"Stage complete! Continuing into {plan.stage.title}"
            else:
                self.opener.message = (
                    "Hold first, then place the highlighted piece."
                    if plan.moves and plan.moves[0].hold else "Place the piece in the highlighted slot."
                )
            self.opener.stage_title = plan.stage.title
            self.opener.placed = plan.placed
            self.opener.total = plan.total
            self.opener.status = "building"
            self._prev_plan = plan
            return
        if after_placement and prev is not None and (
            (prev.placed + 1 >= prev.total and len(prev.left) <= 1) or self.opener.stages_completed > 0
        ):
            if prev.placed + 1 >= prev.total and len(prev.left) <= 1:
                self.opener.stages_completed += 1
                self.opener.placed = prev.total
                self.opener.total = prev.total
            self.opener.status = "complete"
            self.opener.message = f"Opener complete! ({'Clean build!' if self.opener.mistakes == 0 else f'{self.opener.mistakes} mistake(s)'})"
            if not self.opener.recorded:
                self.opener.recorded = True
                self.mastery.record(prev.stage.opener, self.opener.mistakes == 0, self.opener.elapsed_ms)
        elif after_placement and self.opener.status == "building":
            self.opener.status = "off_book"
            self.opener.mistakes += 1
            self.opener.message = "Off book — press Undo to retry that piece, or Next Drill."
        self._prev_plan = None

    def opener_next_cells(self):
        plan = self.opener.plan
        if plan is None or not plan.moves or self.p.piece is None:
            return None
        mv = plan.moves[0]
        pt = (self.p.hold_piece if self.p.hold_piece >= 0 else self.m.piece(self.p.piece_idx)) if mv.hold else self.p.piece.type
        cells = [(mv.x + int(CELLS[pt, mv.rot, k, 0]), mv.y + int(CELLS[pt, mv.rot, k, 1]), pt + 1) for k in range(4)]
        return cells, bool(mv.hold)

    def play_move(self, mv) -> bool:
        if self.is_challenge or self.s.mode == "edit" or self.m.over or self.p.phase != PH_FALL or self.p.piece is None:
            return False
        self.p.planned = mv
        self.p._advance()
        self._drain_events()
        return True

    def add_garbage(self, lines: int):
        if self.is_challenge:
            return
        if lines <= 0:
            self.p.garbage.clear()
        else:
            self.m.attack_id += 1
            self.p.receive(lines, self.m.attack_id, True)

    def _finish_challenge(self, won: bool, reason: str):
        ch = self.ch
        if not ch.active or ch.finished:
            return
        ch.finished = True
        ch.won = won
        ch.reason = reason
        self.m.over = True
        self.m.winner = 0 if won else -1

        c = self.s.challenge
        meta = tetris_challenge_meta(c)
        p = self.p
        value = 0.0
        secondary: float | None = None
        secondary_label = ""
        eligible = True
        if c.id == "flash_sprint":
            value, secondary, secondary_label, eligible = round(ch.elapsed_ms), float(p.moves), "pcs", won
        elif c.id in ("ultra_surge", "marathon_ascent"):
            value, secondary, secondary_label, eligible = float(p.score), float(p.lines), "lines", p.score > 0
        elif c.id == "line_harvest":
            value, secondary, secondary_label, eligible = float(p.lines), float(p.score), "pts", p.lines > 0
        elif c.id == "cheese_carver":
            value, secondary, secondary_label, eligible = round(ch.elapsed_ms), float(p.moves), "pcs", won
        elif c.id == "spin_doctor":
            value, secondary, secondary_label, eligible = float(ch.total_attack), float(p.tspins + p.tetrises), "big clears", ch.total_attack > 0
        elif c.id == "combo_tower":
            value, secondary, secondary_label, eligible = float(ch.max_combo), float(ch.total_attack), "atk", ch.max_combo > 0

        if eligible:
            mods, mod_label, _ = tetris_modifier_scope(
                c, randomizer=self.s.randomizer, hold=self.s.hold, next_count=self.s.next_count,
                gravity=self.s.gravity, tspin_minis=self.s.tspin_minis, b2b_bonus=self.s.b2b_bonus,
                combo_table=self.s.combo_table, no_animations=self.s.no_animations,
            )
            pps = p.moves / (ch.elapsed_ms / 1000.0) if ch.elapsed_ms > 500 else 0.0
            summary = f"{p.lines}L · {p.moves} pcs · {pps:.2f} PPS"
            ch.record = self.hs.record(
                game="tetris", mode_id=c.id, mode_name=tetris_challenge_name(c), mods=mods, mod_label=mod_label,
                metric=meta.metric, lower_is_better=meta.lower_is_better,
                entry=ScoreEntry(
                    value=value, secondary=secondary, secondary_label=secondary_label,
                    elapsed_ms=int(round(ch.elapsed_ms)), pieces=p.moves, date=now_ts(), summary=summary,
                ),
            )
        if self.on_challenge_end is not None:
            self.on_challenge_end(ch)

    def challenge_goal_text(self) -> str:
        if not self.ch.active:
            return ""
        c = self.s.challenge
        p = self.p
        if c.id == "flash_sprint":
            return f"{p.lines} / {c.target_lines} lines"
        if c.id == "ultra_surge":
            return format_metric(p.score, "score")
        if c.id == "line_harvest":
            return f"{p.lines} lines cleared"
        if c.id == "cheese_carver":
            return f"{self.ch.cheese_cleared} / {c.target_lines} cheese carved"
        if c.id == "spin_doctor":
            return f"{self.ch.total_attack} atk ({p.tspins} T-Spins, {p.tetrises} Tet)"
        if c.id == "combo_tower":
            return f"Best {self.ch.max_combo} combo (now {max(0, p.combo)})"
        if c.id == "marathon_ascent":
            goal = f" · {p.lines}/{c.target_lines}L" if c.target_lines > 0 else f" · {p.lines}L"
            return f"Lv {self.ch.level}{goal}"
        return ""
