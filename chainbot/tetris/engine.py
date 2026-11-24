"""Falling-block player for the shared match engine (``chainbot.engine.Match``).

The player runs the same phase machine in real time (``_tick_piece`` steered by inputs) and headless
(``planned`` placements applied after an estimated number of frames); every rule transition goes
through ``tetris.core``. Garbage exchange with the opponent (Tetris or Puyo) is done by the Match.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from . import core as tc
from .rules import (W, H, VIS, T, SPAWN_X, TS_NONE, TS_MINI, TS_FULL, GARBAGE_COLOR, PIECE_NAMES,
                    CELLS)

# phases (shared numbering with chainbot.engine where the meaning is the same)
PH_SPAWN, PH_FALL, PH_DEAD = 0, 1, 6
PH_CLEAR = 7
FAR = 1 << 60
SPIN_NAMES = {TS_NONE: "", TS_MINI: "mini T-spin", TS_FULL: "T-spin"}


class TMove:
    """A placement: optionally hold first, then put the piece at (x, y, rot). spin is the T-spin kind
    it scores (from move generation)."""
    __slots__ = ("hold", "x", "y", "rot", "spin")

    def __init__(self, hold, x, y, rot, spin=TS_NONE):
        self.hold = bool(hold)
        self.x = int(x)
        self.y = int(y)
        self.rot = int(rot)
        self.spin = int(spin)

    def key(self):
        return (self.hold, self.x, self.y, self.rot, self.spin)

    def __eq__(self, o):
        return isinstance(o, TMove) and self.key() == o.key()

    def __hash__(self):
        return hash(self.key())

    def __repr__(self):
        return f"TMove(hold={self.hold}, x={self.x}, y={self.y}, rot={self.rot}, spin={self.spin})"

    def to_list(self):
        return [int(self.hold), self.x, self.y, self.rot, self.spin]

    @classmethod
    def from_list(cls, v):
        return cls(*v)


class TPiece:
    __slots__ = ("type", "x", "y", "rot", "lock_t", "resets", "lowest", "g_acc", "rotated", "kick")

    def __init__(self, ptype, x, y):
        self.type = int(ptype)
        self.x = int(x)
        self.y = int(y)
        self.rot = 0
        self.lock_t = 0
        self.resets = 0
        self.lowest = int(y)
        self.g_acc = 0.0
        self.rotated = False
        self.kick = 0

    def cells(self):
        return tc.piece_cells(self.type, self.rot, self.x, self.y)


class TInputs:
    """Inputs for one frame: single presses plus held soft drop."""
    __slots__ = ("left", "right", "cw", "ccw", "down", "hard", "hold")

    def __init__(self):
        self.clear()

    def clear(self):
        self.left = self.right = self.cw = self.ccw = self.down = self.hard = self.hold = False


class TObs:
    """What a falling-block player may know when choosing a placement."""
    __slots__ = ("kind", "board", "piece", "hold", "can_hold", "queue", "cheat_queue", "b2b", "combo", "pending", "incoming",
                 "score", "frame", "move_no", "solo", "score_battle", "gauge", "opp_kind", "opp_board",
                 "opp_pending", "opp_height", "opp_b2b", "opp_combo", "opp_score", "opp_eta", "opp_gauge",
                 "opp_threat", "incoming_final", "attack_mult", "rules", "move_frames", "link_frames", "bag_left")

    def legal(self):
        """Every placement available (current piece and, if allowed, the hold swap)."""
        return legal_moves(self)


def legal_moves(o, mg=None) -> list:
    mg = mg or tc.MoveGen()
    minis = bool(getattr(o.rules, "tspin_minis", True)) if o.rules is not None else True
    out = [TMove(False, x, y, r, s) for x, y, r, s in mg.run(o.board, o.piece, minis)]
    if o.can_hold and (o.rules is None or o.rules.hold):
        hp = o.hold if o.hold >= 0 else (o.queue[0] if o.queue else -1)
        if hp >= 0 and hp != o.piece:
            out += [TMove(True, x, y, r, s) for x, y, r, s in mg.run(o.board, hp, minis)]
    return out


def held_piece(o, hold: bool) -> int:
    """The piece a move places."""
    if not hold:
        return int(o.piece)
    return int(o.hold if o.hold >= 0 else o.queue[0])


# ----------------------------------------------------------------------------- steering
def plan_path(board, ptype, x, y, rot, target, minis=True, flag=0):
    """Shortest input sequence from a piece state to a placement, under the movement rules used by
    move generation: 'L', 'R', 'B' (cw), 'A' (ccw), 'D' (soft drop to the floor). The target is
    (x, y, rot, spin); a T-spin target must be entered by a rotation. Returns a list, or None if it
    cannot be reached from here. flag: how the piece got where it is (0 moved or dropped, 1 rotated,
    2 rotated with the last kick test), which decides whether it already scores a T-spin there.

    Always prefers a direct hard-drop path (shifts/rotations before one final drop) when the target
    is reachable that way, so pieces do not soft-drop and rotate at the floor unnecessarily."""
    tx, ty, tr, tspin = target
    rb = np.zeros(4, np.int32)
    start = (x, y, rot, flag if ptype == T else 0)

    # Fast pass: only horizontal moves and rotations (no mid-path soft drop), checking whether a
    # single final drop lands directly on the target. Avoids slow soft-drop-then-rotate paths when
    # a clean hard drop exists.
    if tspin == TS_NONE:
        prev_hd = {start: None}
        q_hd = deque([start])
        while q_hd:
            s = q_hd.popleft()
            sx, sy, sr, sf = s
            if sx == tx and sr == tr:
                ny = tc.drop_y(board, ptype, sr, sx, sy)
                if ny == ty:
                    # if already resting at ty, make sure a T piece doesn't accidentally score a T-spin
                    ok = True
                    if ny == sy and ptype == T and sf > 0:
                        if tc.tspin_kind(board, ptype, sr, sx, sy, True, 4 if sf == 2 else 0, minis) != TS_NONE:
                            ok = False
                    if ok:
                        path = []
                        cur = s
                        while prev_hd[cur] is not None:
                            cur, a = prev_hd[cur]
                            path.append(a)
                        path.reverse()
                        if ny < sy:
                            path.append("D")
                        return path
            for a in ("L", "R", "B", "A"):
                if a in ("L", "R"):
                    nx = sx + (-1 if a == "L" else 1)
                    if not tc.fits(board, ptype, sr, nx, sy):
                        continue
                    n = (nx, sy, sr, 0)
                else:
                    if not tc.rotate(board, ptype, sr, sx, sy, 0 if a == "B" else 1, rb):
                        continue
                    nf = (2 if rb[3] == 4 else 1) if ptype == T else 0
                    n = (int(rb[0]), int(rb[1]), int(rb[2]), nf)
                if n in prev_hd or n[1] > H + 2:
                    continue
                prev_hd[n] = (s, a)
                q_hd.append(n)

    # Full BFS allowing mid-path soft drops for tucks, overhangs, and T-spins.
    prev = {start: None}
    q = deque([start])
    while q:
        s = q.popleft()
        sx, sy, sr, sf = s
        if sx == tx and sy == ty and sr == tr and not tc.fits(board, ptype, sr, sx, sy - 1):
            spin = TS_NONE
            if ptype == T and sf > 0:
                spin = tc.tspin_kind(board, ptype, sr, sx, sy, True, 4 if sf == 2 else 0, minis)
            if spin == tspin or (tspin == TS_NONE and ptype != T):
                path = []
                while prev[s] is not None:
                    s, a = prev[s]
                    path.append(a)
                path.reverse()
                return path
        for a in ("L", "R", "B", "A", "D"):
            nf = 0
            if a in ("L", "R"):
                nx = sx + (-1 if a == "L" else 1)
                if not tc.fits(board, ptype, sr, nx, sy):
                    continue
                n = (nx, sy, sr, 0)
            elif a in ("B", "A"):
                if not tc.rotate(board, ptype, sr, sx, sy, 0 if a == "B" else 1, rb):
                    continue
                nf = (2 if rb[3] == 4 else 1) if ptype == T else 0
                n = (int(rb[0]), int(rb[1]), int(rb[2]), nf)
            else:
                ny = tc.drop_y(board, ptype, sr, sx, sy)
                if ny == sy:
                    continue
                n = (sx, int(ny), sr, 0)
            if n in prev or n[1] > H + 2:
                continue
            prev[n] = (s, a)
            q.append(n)
    return None


# ----------------------------------------------------------------------------- player
class TetrisPlayer:
    kind = "tetris"

    def __init__(self, match, idx):
        self.m = match
        self.idx = idx
        self.rules = match.trules
        self.board = tc.new_board()
        self.colors = np.zeros((W, H), dtype=np.int8)
        self.score = 0
        self.piece_idx = 0          # next piece of the shared sequence to spawn
        self.hold_piece = -1
        self.can_hold = True
        self.b2b = 0
        self.combo = -1
        self.gauge = 0              # attack stored against a Puyo opponent (sent when a piece clears nothing)
        self.garbage = []           # [lines, attack id, ready] waiting to rise, oldest first
        self.frac = 0.0             # fraction of a line left over from converted nuisance
        self.hole = int(match.rng.integers(W))
        self.last_attack = -1
        self.grng = np.random.default_rng(match.seed * 31 + 17 + idx)
        self.phase = PH_SPAWN
        self.phase_start = 0
        self.phase_end = 0
        self.piece = None
        self.inp = TInputs()
        self.planned = None
        self.alive = True
        self.gravity = True
        self.turn_id = 0
        self.turn_held = False
        self.turn_obs = None
        self.spawn_frame = 0
        self.ihs = False            # hold pressed before the piece appeared (initial hold)
        self.irs = 0                # net rotation pressed before the piece appeared (initial rotation)
        self.leftover = 0           # kept for the shared match code (nuisance arithmetic is Puyo's)
        self.all_clear = False
        self.incoming_dummy = 0
        # what the last clear did (for popups and the clear animation)
        self.clear_rows = []
        self.clear_info = None
        self.last_lock_cells = []
        # statistics
        self.moves = 0
        self.lines = 0
        self.max_chain = 0          # best combo (shared statistic name with Puyo players)
        self.chains = []            # attack of every clear
        self.sent = 0
        self.received = 0
        self.tspins = 0
        self.tsts = 0               # T-spin triples
        self.b2b_clears = 0         # Tetrises and T-spins sent while back-to-back
        self.tetrises = 0
        self.pcs = 0
        self.max_attack = 0
        self.last_chain = 0
        self.last_chain_frame = -10 ** 9
        self.chain = 0

    # -- garbage bookkeeping (lines)
    @property
    def pending(self):
        return sum(g[0] for g in self.garbage if g[2])

    @property
    def incoming(self):
        return sum(g[0] for g in self.garbage if not g[2])

    def queued(self):
        return sum(g[0] for g in self.garbage)

    def receive(self, lines, attack_id, ready):
        if lines > 0:
            self.garbage.append([int(lines), int(attack_id), bool(ready)])

    def make_ready(self):
        for g in self.garbage:
            g[2] = True

    def cancel(self, n):
        """Offset queued garbage with n lines of attack (ready garbage first). Returns lines used."""
        used = 0
        for want_ready in (True, False):
            for g in self.garbage:
                if n <= 0:
                    break
                if g[2] != want_ready or g[0] <= 0:
                    continue
                d = min(n, g[0])
                g[0] -= d
                n -= d
                used += d
        self.garbage = [g for g in self.garbage if g[0] > 0]
        return used

    # -- phase helpers
    def _set_phase(self, phase, dur):
        self.phase = phase
        self.phase_start = self.m.frame
        self.phase_end = int(self.m.frame + dur)

    def waiting(self):
        return self.phase == PH_FALL and self.planned is None

    def queue(self, n=None):
        n = self.rules.next_count if n is None else n
        return [self.m.piece(self.piece_idx + k) for k in range(n)]

    def _die(self, why):
        self.alive = False
        self.piece = None
        self._set_phase(PH_DEAD, FAR)
        self.m.events.append((self.m.frame, self.idx, "dead", why))

    def _new_piece(self, ptype):
        sp = np.zeros(2, np.int32)
        if not tc.spawn_state(self.board, ptype, sp):
            self._die("block out")
            return False
        self.piece = TPiece(ptype, sp[0], sp[1])
        return True

    def buffer_inputs(self):
        """Presses during a line clear or the entry delay are remembered and applied as the next piece
        appears (initial hold / initial rotation), so quick hold-and-rotate after a clear is not lost."""
        inp = self.inp
        if inp.hold:
            self.ihs = True
        if inp.cw:
            self.irs += 1
        if inp.ccw:
            self.irs -= 1
        inp.clear()

    def _spawn(self):
        ptype = self.m.piece(self.piece_idx)
        self.piece_idx += 1
        if not self._new_piece(ptype):
            return
        self.can_hold = True
        self.planned = None
        self.turn_id += 1
        self.turn_held = False
        self.spawn_frame = self.m.frame
        self._set_phase(PH_FALL, FAR)
        ihs, irs = self.ihs, self.irs % 4
        self.ihs, self.irs = False, 0
        if ihs:
            self._hold()
            if not self.alive or self.piece is None:
                return
        if irs == 3:
            self._rotate(-1)
        else:
            for _ in range(irs):
                self._rotate(1)
        self.turn_obs = self.m.observe(self.idx) if self.m.record_locks else None
        self.m.events.append((self.m.frame, self.idx, "spawn", None))

    def _hold(self):
        if not (self.rules.hold and self.can_hold and self.piece is not None):
            return False
        cur = self.piece.type
        if self.hold_piece >= 0:
            nxt = self.hold_piece
        else:
            nxt = self.m.piece(self.piece_idx)
            self.piece_idx += 1
        self.hold_piece = cur
        self.can_hold = False
        self.turn_held = True
        self._new_piece(nxt)
        self.m.events.append((self.m.frame, self.idx, "hold", cur))
        return True

    # -- real-time piece control
    def _grounded(self):
        p = self.piece
        return not tc.fits(self.board, p.type, p.rot, p.x, p.y - 1)

    def _moved_on_ground(self):
        p = self.piece
        if self._grounded() and p.resets < self.m.ttiming.move_resets:
            p.resets += 1
            p.lock_t = 0

    def _shift(self, dx):
        p = self.piece
        if tc.fits(self.board, p.type, p.rot, p.x + dx, p.y):
            p.x += dx
            p.rotated = False
            self._moved_on_ground()
            return True
        return False

    def _rotate(self, d):
        p = self.piece
        out = np.zeros(4, np.int32)
        if tc.rotate(self.board, p.type, p.rot, p.x, p.y, 0 if d > 0 else 1, out):
            p.x, p.y, p.rot, p.kick = int(out[0]), int(out[1]), int(out[2]), int(out[3])
            p.rotated = True
            self._moved_on_ground()
            return True
        return False

    def _tick_piece(self):
        inp = self.inp
        t = self.m.ttiming
        if inp.hold:
            self._hold()
            if not self.alive or self.piece is None:
                return
        p = self.piece
        if inp.ccw:
            self._rotate(-1)
        if inp.cw:
            self._rotate(1)
        if inp.left:
            self._shift(-1)
        if inp.right:
            self._shift(1)
        if inp.hard and self.rules.hard_drop:
            ny = tc.drop_y(self.board, p.type, p.rot, p.x, p.y)
            if ny < p.y:
                self.score += 2 * (p.y - ny)
                p.rotated = False
                p.y = int(ny)
            self._lock()
            return
        if self.gravity or inp.down:
            g = 1.0 / max(0.01, t.gravity)
            if inp.down:
                g *= max(1.0, t.soft_drop)
            p.g_acc += g
            while p.g_acc >= 1.0:
                if tc.fits(self.board, p.type, p.rot, p.x, p.y - 1):
                    p.y -= 1
                    p.g_acc -= 1.0
                    p.rotated = False
                    if inp.down:
                        self.score += 1
                    if p.y < p.lowest:          # a new lowest row restarts the lock delay
                        p.lowest = p.y
                        p.lock_t = 0
                        p.resets = 0
                else:
                    p.g_acc = 0.0
                    break
        if self.gravity and self._grounded():
            p.lock_t += 1
            if p.lock_t >= t.lock_delay or p.resets >= t.move_resets:
                self._lock()

    # -- rule transitions (shared by real-time and headless play)
    def _lock(self, spin_override=None):
        m = self.m
        p = self.piece
        if m.record_locks:
            mv = TMove(self.turn_held, p.x, p.y, p.rot, TS_NONE)
            obs = self.turn_obs if self.turn_obs is not None else m.observe(self.idx)
            m.events.append((m.frame, self.idx, "lock", (mv, obs)))
        if spin_override is not None:
            spin = int(spin_override)
        else:
            spin = int(tc.tspin_kind(self.board, p.type, p.rot, p.x, p.y, p.rotated, p.kick,
                                     self.rules.tspin_minis))
        cells = p.cells()
        if m.record_locks and m.events and m.events[-1][2] == "lock":
            m.events[-1][3][0].spin = spin
        self.last_lock_cells = cells
        lock_out = all(cy >= VIS for _, cy in cells)
        for cx, cy in cells:
            if 0 <= cy < H:
                self.colors[cx, cy] = p.type + 1
        mask = int(tc.lock(self.board, p.type, p.rot, p.x, p.y))
        self.clear_rows = [r for r in range(H) if (mask >> r) & 1]
        lines = len(self.clear_rows)
        self.piece = None
        self.planned = None
        self.moves += 1
        if lines:
            # keep the cleared rows' colours for the clear animation, then collapse
            self.clear_colors_before = self.colors.copy()
            tc.clear_colors(self.colors, mask)
        if self.rules.lock_out and lock_out and lines == 0:
            self._die("lock out")
            return
        pc = lines > 0 and bool(tc.is_empty(self.board))
        out = np.zeros(6, np.int64)
        tc.attack(lines, spin, self.b2b, self.combo, pc, m.tparams, out)
        att, gauge, b2b_after, combo_after, pts, difficult = (int(v) for v in out)
        b2b_kept = bool(difficult and self.b2b)
        self.b2b = b2b_after if lines else self.b2b
        self.combo = combo_after
        self.score += pts * max(1, self.rules.score_level)
        self.lines += lines
        if lines:
            self.max_chain = max(self.max_chain, combo_after + 1)
            if spin == TS_FULL:
                self.tspins += 1
                if lines == 3:
                    self.tsts += 1
            if b2b_kept:
                self.b2b_clears += 1
            if lines == 4:
                self.tetrises += 1
            if pc:
                self.pcs += 1
            self.chains.append(att)
            self.max_attack = max(self.max_attack, att)
            self.last_chain = combo_after + 1
            self.last_chain_frame = m.frame
        self.clear_info = dict(lines=lines, spin=spin, b2b=b2b_kept, combo=combo_after, pc=pc, attack=att,
                               piece=p.type, frame=m.frame)
        if lines or spin != TS_NONE:
            m.events.append((m.frame, self.idx, "clear", self.clear_info))
        m.on_tetris_lock(self, lines, att, gauge)
        if lines:
            self._set_phase(PH_CLEAR, m.ttiming.clear_frames(lines, pc))
        else:
            self._after_clear()

    def _after_clear(self):
        """After the clear animation (or straight after a lock that cleared nothing): ready garbage rises,
        then the entry delay before the next piece."""
        m = self.m
        r = self.rules
        cap = r.garbage_cap if r.garbage_cap > 0 else 10 ** 6
        n_total = 0
        over = False
        while self.garbage and self.garbage[0][2] and n_total < cap:
            g = self.garbage[0]
            n = min(g[0], cap - n_total)
            for _ in range(n):
                if g[1] != self.last_attack:
                    if self.last_attack != -1 and self.grng.random() < r.hole_change_attack:
                        self.hole = self._other_hole()
                    self.last_attack = g[1]
                elif self.grng.random() < r.hole_change_line:
                    self.hole = self._other_hole()
                over = bool(tc.add_garbage(self.board, 1, self.hole)) or over
                self.colors[:, 1:] = self.colors[:, :-1].copy()
                self.colors[:, 0] = GARBAGE_COLOR
                self.colors[self.hole, 0] = 0
            g[0] -= n
            n_total += n
            if g[0] <= 0:
                self.garbage.pop(0)
        if n_total:
            self.received += n_total
            m.events.append((m.frame, self.idx, "garbage", n_total))
        if over:
            self._die("garbage out")
            return
        self._set_phase(PH_SPAWN, m.ttiming.are)

    def _other_hole(self):
        k = int(self.grng.integers(W - 1))
        return k if k < self.hole else k + 1

    def _advance(self):
        ph = self.phase
        if ph == PH_SPAWN:
            self._spawn()
        elif ph == PH_CLEAR:
            self._after_clear()
        elif ph == PH_FALL and self.planned is not None:          # headless lock
            mv = self.planned
            if mv.hold:
                self._hold()
                if not self.alive:
                    return
            p = self.piece
            if p is None:
                return
            p.x, p.y, p.rot = mv.x, mv.y, mv.rot
            self._lock(spin_override=mv.spin)

    # -- headless
    def place_frames(self, mv: TMove, delay=0) -> int:
        """Frames an input-driven player needs to steer and drop a piece to a placement (after a reaction
        time of `delay` frames plus the timing's AI delay)."""
        t = self.m.ttiming
        n = abs(mv.x - SPAWN_X) + (0, 1, 2, 1)[mv.rot] + (1 if mv.hold else 0)
        f = 1 + t.ai_input_interval * n + int(delay) + int(t.ai_delay)
        if mv.spin != TS_NONE:
            # soft drop to the slot and twist in
            f += int(1.8 * max(0, 19 - mv.y)) + 2 * t.ai_input_interval
        return f

    def observe(self) -> TObs:
        m = self.m
        o = TObs()
        o.kind = "tetris"
        o.board = self.board.copy()
        o.piece = self.piece.type if self.piece is not None else self.m.piece(self.piece_idx)
        qoff = 0 if self.piece is not None else 1
        o.queue = [m.piece(self.piece_idx + qoff + k) for k in range(self.rules.next_count)]
        o.cheat_queue = [m.piece(self.piece_idx + qoff + k) for k in range(15)]
        o.hold = int(self.hold_piece)
        o.can_hold = bool(self.can_hold and self.rules.hold)
        o.b2b = int(self.b2b)
        o.combo = int(self.combo)
        o.pending = int(self.pending)
        o.incoming = int(self.incoming)
        o.score = int(self.score)
        o.frame = int(m.frame)
        o.move_no = int(self.moves)
        o.gauge = int(self.gauge)
        o.rules = self.rules
        o.move_frames = m.ttiming.move_frames()
        o.link_frames = m.timing.link_frames()
        o.score_battle = bool(m.rules.score_battle)
        o.attack_mult = m.tetris_attack_mult()
        # pieces of the current 7-bag not yet shown (the queue ends inside that bag)
        o.bag_left = None
        if self.rules.randomizer == "bag":
            last = self.piece_idx + qoff + self.rules.next_count - 1
            start = last - last % 7
            shown = {m.piece(k) for k in range(start, last + 1)}
            o.bag_left = [k for k in range(7) if k not in shown]
        opp = m.opponent(self)
        o.solo = opp is None
        o.opp_eta = 0
        o.opp_gauge = 0
        o.opp_threat = 0
        o.incoming_final = o.pending + o.incoming
        if opp is None:
            o.opp_kind = None
            o.opp_board = None
            o.opp_pending = 0
            o.opp_height = 0
            o.opp_b2b = 0
            o.opp_combo = -1
            o.opp_score = 0
        elif opp.kind == "tetris":
            o.opp_kind = "tetris"
            o.opp_board = opp.board.copy()
            o.opp_pending = int(opp.queued())
            hs = np.zeros(W, np.int32)
            tc.heights(opp.board, hs)
            o.opp_height = int(hs.max())
            o.opp_b2b = int(opp.b2b)
            o.opp_combo = int(opp.combo)
            o.opp_score = int(opp.score)
            o.opp_gauge = int(opp.gauge)
        else:
            o.opp_kind = "puyo"
            o.opp_board = opp.board.copy()
            o.opp_pending = int(opp.pending + opp.incoming)
            from .. import core as pc
            hs = np.zeros(6, np.int32)
            pc.get_heights(opp.board, hs)
            o.opp_height = int(hs.max())
            o.opp_b2b = 0
            o.opp_combo = -1
            o.opp_score = int(opp.score)
            eta, extra = m.chain_projection(opp)
            o.opp_eta = int(eta)
            if not m.rules.score_battle and extra:
                nuis = (extra + opp.leftover) // max(1, m.target_points())
                o.opp_threat = int(m.nuisance_to_lines(self, nuis, peek=True))
                o.incoming_final += o.opp_threat
        return o


def piece_name(p) -> str:
    return PIECE_NAMES[int(p)] if 0 <= int(p) < 7 else "-"


def describe_clear(info) -> str:
    """'T-spin double', 'Tetris', 'B2B T-spin triple', 'perfect clear' ..."""
    if not info:
        return ""
    lines, spin = info["lines"], info["spin"]
    words = ("", "single", "double", "triple", "Tetris")
    if spin == TS_FULL:
        s = "T-spin " + (("zero", "single", "double", "triple")[min(lines, 3)])
    elif spin == TS_MINI:
        s = "mini T-spin" + (" " + words[lines] if lines else "")
    else:
        s = words[lines] if lines < 4 else "Tetris"
    if info.get("b2b"):
        s = "B2B " + s
    if info.get("pc"):
        s += " + perfect clear"
    if info.get("combo", -1) >= 1:
        s += f", {info['combo']} combo"
    return s.strip()
