"""Game engine: piece control, the per-player turn state machine and the two-player match.

One ``Match`` class is driven in two ways that share every rule transition:
  * ``tick()``      - real time, one frame at a time, pieces steered by inputs;
  * ``advance()`` / ``apply_move()`` - headless, jumping from event to event, used for
    self-play, benchmarks and tests. Only the falling phase differs (a placement is applied
    after an estimated number of frames instead of being steered).
"""
from __future__ import annotations

import numpy as np

from . import core
from .rules import (W, H, VIS, SPAWN_X, SPAWN_Y, Rules, Timing, make_sequence, move_index)

# A Puyo player's turn. FALL ends when the pair locks, every other phase after a fixed time (Player._advance):
#
#   SPAWN -> FALL -> SETTLE -> (a group of four? POP -> DROP, and look again) -> (GARBAGE) -> SPAWN
#
# One lap through POP and DROP is one link of a chain. SPAWN with the spawn cell filled -> DEAD.
PH_SPAWN, PH_FALL, PH_SETTLE, PH_POP, PH_DROP, PH_GARBAGE, PH_DEAD = range(7)
DX = (0, 1, 0, -1)
DY = (1, 0, -1, 0)
FAR = 1 << 60


# ----------------------------------------------------------------------------- piece mechanics
def cell_free(b, x, y):
    return 0 <= x < W and 0 <= y <= H and (y >= H or b[x, y] == 0)


def fits(b, x, y, rot):
    return cell_free(b, x, y) and cell_free(b, x + DX[rot], y + DY[rot])


def try_shift(b, x, y, rot, dx):
    """New x after a sideways move, or None."""
    return x + dx if fits(b, x + dx, y, rot) else None


def try_rotate(b, x, y, rot, d, armed):
    """Rotate by d (+1 clockwise). Returns (x, y, rot, armed) or None if nothing changes.

    Handles wall kicks (axis pushed away from the obstacle), floor kicks (axis lifted when the
    partner swings underneath) and quick turns (a second press flips a pair boxed in on both sides).
    """
    nr = (rot + d) % 4
    if fits(b, x, y, nr):
        return x, y, nr, False
    if nr == 1 or nr == 3:
        kx = x - DX[nr]
        if fits(b, kx, y, nr):
            return kx, y, nr, False
        # boxed in on both sides: quick turn on the second press
        if armed:
            fr = (rot + 2) % 4
            if fits(b, x, y, fr):
                return x, y, fr, False
            if fr == 2 and y + 1 <= H - 1 and fits(b, x, y + 1, fr):
                return x, y + 1, fr, False
            return None
        return x, y, rot, True
    if nr == 2 and y + 1 <= H - 1 and fits(b, x, y + 1, nr):
        return x, y + 1, nr, False
    return None


def plan_inputs(b, x, y, rot, tx, trot, armed=False):
    """Shortest input sequence ('L','R','A' ccw,'B' cw) from a piece state to a target column and
    rotation, ignoring gravity. Returns a list (possibly empty) or None if unreachable."""
    if x == tx and rot == trot:
        return []
    start = (x, y, rot, armed)
    prev = {start: None}
    queue = [start]
    i = 0
    while i < len(queue):
        s = queue[i]
        i += 1
        sx, sy, sr, sa = s
        for act in ("L", "R", "B", "A"):
            if act == "L" or act == "R":
                nx = try_shift(b, sx, sy, sr, -1 if act == "L" else 1)
                if nx is None:
                    continue
                n = (nx, sy, sr, False)
            else:
                r = try_rotate(b, sx, sy, sr, 1 if act == "B" else -1, sa)
                if r is None:
                    continue
                n = r
            if n in prev:
                continue
            prev[n] = (s, act)
            if n[0] == tx and n[2] == trot:
                path = []
                while prev[n] is not None:
                    n, a = prev[n]
                    path.append(a)
                path.reverse()
                return path
            queue.append(n)
    return None


class Piece:
    __slots__ = ("x", "y", "rot", "ca", "cc", "fall_t", "lock_t", "armed")

    def __init__(self, ca, cc):
        self.x = SPAWN_X
        self.y = SPAWN_Y
        self.rot = 0
        self.ca = int(ca)
        self.cc = int(cc)
        self.fall_t = 0
        self.lock_t = 0
        self.armed = False

    def cells(self):
        return ((self.x, self.y, self.ca), (self.x + DX[self.rot], self.y + DY[self.rot], self.cc))


class Inputs:
    """Inputs for one frame. left/right/cw/ccw/hard are single presses, down is held."""
    __slots__ = ("left", "right", "cw", "ccw", "down", "hard")

    def __init__(self):
        self.clear()

    def clear(self):
        self.left = self.right = self.cw = self.ccw = self.down = self.hard = False


class Obs:
    """What a player may know when choosing a move: both boards and the visible queues."""
    __slots__ = ("board", "opp_board", "pairs", "opp_pairs", "cheat_pairs", "opp_cheat_pairs",
                 "pending", "pending_ready", "opp_pending",
                 "score", "opp_score", "all_clear", "opp_all_clear", "frame", "target_points",
                 "opp_eta", "incoming_final", "colors", "solo", "move_no", "score_battle", "score_margin",
                 "fever",       # fever: Fever garbage rule (garbage waits while placements keep popping)
                 "link_frames", "move_frames",   # the match's pace: one chain link, one placement
                 "kind",        # "puyo" (this observation's player)
                 "opp_kind",    # None (solo), "puyo" or "tetris"
                 "opp_room",    # nuisance a Tetris opponent can take before topping out (0 for Puyo)
                 "opp_tboard")  # a Tetris opponent's field (uint16 rows), None otherwise


# ----------------------------------------------------------------------------- player
class Player:
    kind = "puyo"

    def __init__(self, match, idx):
        self.m = match
        self.idx = idx
        self.board = core.new_board()
        self.mark = np.zeros((W, H), dtype=np.int8)
        self.fall = np.zeros((W, H), dtype=np.int8)
        self.hs = np.zeros(W, dtype=np.int32)
        self.score = 0
        self.pair_idx = 0
        self.pending = 0        # garbage ready to fall on this player
        self.incoming = 0       # garbage from an opponent chain that is still running
        self.leftover = 0       # nuisance points carried to the next pop
        self.all_clear = False
        self.phase = PH_SPAWN
        self.phase_start = 0
        self.phase_end = 0
        self.chain = 0          # steps of the chain running this turn
        self.chain_score = 0
        self.chain_sent = 0
        self.piece = None
        self.inp = Inputs()
        self.planned = None     # headless mode: (x, rot) waiting to lock
        self.alive = True
        self.gravity = True     # False in untimed mode for a human
        self.turn_id = 0
        # statistics
        self.moves = 0
        self.max_chain = 0
        self.all_clears = 0
        self.chains = []        # length of every chain fired
        self.sent = 0
        self.received = 0
        self.last_chain_frame = -10 ** 9

    # -- phase helpers
    def _set_phase(self, phase, dur):
        self.phase = phase
        self.phase_start = self.m.frame
        self.phase_end = int(self.m.frame + dur)

    def waiting(self):
        return self.phase == PH_FALL and self.planned is None

    def _spawn(self):
        m = self.m
        if self.board[SPAWN_X, SPAWN_Y] != 0:
            self.alive = False
            self.piece = None
            self._set_phase(PH_DEAD, FAR)
            m.events.append((m.frame, self.idx, "dead", None))
            return
        a, c = m.pair(self.pair_idx)
        self.piece = Piece(a, c)
        self.planned = None
        self.turn_id += 1
        self._set_phase(PH_FALL, FAR)
        m.events.append((m.frame, self.idx, "spawn", None))

    # -- real-time piece control
    def _shift(self, dx):
        p = self.piece
        nx = try_shift(self.board, p.x, p.y, p.rot, dx)
        if nx is not None:
            p.x = nx
            p.armed = False

    def _rotate(self, d):
        p = self.piece
        r = try_rotate(self.board, p.x, p.y, p.rot, d, p.armed)
        if r is not None:
            p.x, p.y, p.rot, p.armed = r

    def _tick_piece(self):
        p = self.piece
        b = self.board
        inp = self.inp
        t = self.m.timing
        if inp.ccw:
            self._rotate(-1)
        if inp.cw:
            self._rotate(1)
        if inp.left:
            self._shift(-1)
        if inp.right:
            self._shift(1)
        if inp.hard and self.m.rules.hard_drop:
            while fits(b, p.x, p.y - 1, p.rot):
                p.y -= 1
                self.score += 1
            self._lock()
            return
        if inp.down:
            p.fall_t += 1
            if p.fall_t >= t.soft_drop_interval:
                p.fall_t = 0
                if fits(b, p.x, p.y - 1, p.rot):
                    p.y -= 1
                    self.score += 1
                else:
                    self._lock()
                    return
        elif self.gravity:
            p.fall_t += 1
            if p.fall_t >= t.fall_interval:
                p.fall_t = 0
                if fits(b, p.x, p.y - 1, p.rot):
                    p.y -= 1
            if not fits(b, p.x, p.y - 1, p.rot):
                p.lock_t += 1          # cumulative, so a piece cannot stall forever
                if p.lock_t >= t.lock_delay:
                    self._lock()

    # -- rule transitions (shared by real-time and headless play)
    def _lock(self):
        m = self.m
        p = self.piece
        if m.record_locks:
            m.events.append((m.frame, self.idx, "lock", (p.x, p.rot, m.observe(self.idx))))
        core.get_heights(self.board, self.hs)
        self.fall[:] = 0
        mx = 0
        for cx, cy, col in sorted(p.cells(), key=lambda c: c[1]):
            ly = core.drop_blob(self.board, self.hs, cx, col)
            if ly >= 0:
                self.fall[cx, ly] = max(0, cy - ly)
                mx = max(mx, int(cy - ly))
        self.piece = None
        self.planned = None
        self.moves += 1
        self.pair_idx += 1
        self.chain = 0
        self.chain_score = 0
        self.chain_sent = 0
        t = m.timing
        self._set_phase(PH_SETTLE, t.settle_frames(mx))

    def _check_pop(self):
        m = self.m
        t = m.timing
        score, n = core.find_pops(self.board, self.mark, self.chain + 1)
        if n > 0:
            self.chain += 1
            self.score += score
            self.chain_score += score
            m.on_pop(self, score)
            m.events.append((m.frame, self.idx, "chain", (self.chain, score)))
            self._set_phase(PH_POP, t.pop)
            return
        if self.chain > 0:
            self.max_chain = max(self.max_chain, self.chain)
            self.chains.append(self.chain)
            self.last_chain_frame = m.frame
            m.on_chain_end(self)
            m.events.append((m.frame, self.idx, "chain_end", (self.chain, self.chain_score, self.chain_sent)))
            if not self.board[:, 0].any():
                self.all_clear = True
                self.all_clears += 1
                m.events.append((m.frame, self.idx, "all_clear", None))
        m.land_attacks()
        # garbage that is due falls now; under Fever rules only after a placement that popped nothing
        if self.pending > 0 and not (self.chain > 0 and m.rules.fever_garbage):
            n = min(self.pending, m.rules.max_garbage_drop)
            self.pending -= n
            self.received += n
            core.get_heights(self.board, self.hs)
            perm = m.rng.permutation(W).astype(np.int8)
            core.drop_garbage(self.board, self.hs, n, perm, self.fall)
            m.events.append((m.frame, self.idx, "garbage", n))
            # each column's garbage falls from above the field to where it lands
            falls = [(x, int(self.fall[x].max())) for x in range(W) if self.fall[x].any()]
            self._set_phase(PH_GARBAGE, t.garbage_frames(falls))
            return
        self._set_phase(PH_SPAWN, t.next_delay)

    def _advance(self):
        """Called when the current (non-falling) phase has run its time."""
        ph = self.phase
        if ph == PH_SPAWN:
            self._spawn()
        elif ph == PH_SETTLE or ph == PH_DROP:
            self._check_pop()
        elif ph == PH_POP:
            core.remove_marked(self.board, self.mark)
            mx = core.gravity(self.board, self.fall)
            t = self.m.timing
            self._set_phase(PH_DROP, t.drop_frames(mx))
        elif ph == PH_GARBAGE:
            self._set_phase(PH_SPAWN, self.m.timing.next_delay)
        elif ph == PH_FALL and self.planned is not None:      # headless lock
            x, rot = self.planned
            p = self.piece
            p.x, p.rot = x, rot
            core.get_heights(self.board, self.hs)
            land = int(max(self.hs[x], self.hs[x + DX[rot]])) + (1 if rot == 2 else 0)
            p.y = land
            self.score += max(0, SPAWN_Y - p.y)               # soft-drop points
            self._lock()


# ----------------------------------------------------------------------------- match
class Match:
    def __init__(self, rules: Rules | None = None, timing: Timing | None = None, n_players: int = 2,
                 seed: int | None = None, record_locks: bool = False, kinds=None, trules=None, ttiming=None):
        """kinds: the game of each player, "puyo" (default) or "tetris" (falling blocks); trules /
        ttiming: the falling-block rules and timing (tetris.rules)."""
        from .tetris.rules import TetrisRules, TetrisTiming, make_pieces
        from .tetris import core as tcore
        self.rules = rules or Rules()
        self.timing = timing or Timing()
        self.trules = trules or TetrisRules()
        self.ttiming = ttiming or TetrisTiming()
        self.tparams = tcore.attack_params(self.trules)
        kinds = list(kinds) if kinds else ["puyo"] * n_players
        n_players = len(kinds)
        self.kinds = kinds
        if seed is None:
            seed = int(np.random.SeedSequence().entropy % (1 << 31))
        self.seed = int(seed)
        self.seq = make_sequence(self.seed, self.rules.colors, first3=self.rules.first_pairs_3_colors)
        self.pieces = make_pieces(self.seed, randomizer=self.trules.randomizer)
        self.rng = np.random.default_rng(self.seed + 7919)
        self._attack_id = 0
        self._transit = []      # [(frame it lands, Puyo player index, nuisance)]: falling-block attacks on their way
        self.frame = 0
        self.winner = None      # None while running; 0/1 = that player won; -1 = draw / solo over
        self.over = False
        self.events = []
        self.record_locks = record_locks
        self.max_frames = 0     # headless: stop here and decide by score (0 = no limit)
        from .tetris.engine import TetrisPlayer
        self.players = [TetrisPlayer(self, i) if k == "tetris" else Player(self, i) for i, k in enumerate(kinds)]
        self._mark = np.zeros((W, H), dtype=np.int8)
        self._fall = np.zeros((W, H), dtype=np.int8)
        self._info = np.zeros(4, dtype=np.int32)

    # -- basics
    def pair(self, idx):
        a, c = self.seq[idx % len(self.seq)]
        return int(a), int(c)

    def piece(self, idx):
        """Falling-block piece type at a position of the shared sequence (extended as needed)."""
        while idx >= len(self.pieces):
            from .tetris.rules import make_pieces
            more = make_pieces(self.seed + len(self.pieces), length=len(self.pieces), randomizer=self.trules.randomizer)
            self.pieces = np.concatenate([self.pieces, more])
        return int(self.pieces[idx])

    def opponent(self, p):
        return self.players[1 - p.idx] if len(self.players) == 2 else None

    def target_points(self):
        return self.rules.target_at(self.frame)

    # -- garbage exchange
    # Garbage for a Puyo player waits in two places: `incoming` grows link by link while the opponent's chain runs and
    # cannot fall yet; when that chain ends it moves to `pending`, which falls after the player's next placement
    # (_check_pop). Their own pops cancel from both, first from `pending`; only what is left over is sent.
    def on_pop(self, p, score):
        r = self.rules
        pts = score + p.leftover
        if p.all_clear:
            p.all_clear = False
            p.score += r.all_clear_bonus
            p.chain_score += r.all_clear_bonus
            pts += r.all_clear_bonus
        opp = self.opponent(p)
        if r.score_battle:
            if opp is not None and p.score - opp.score >= r.score_battle_margin and self.winner is None:
                self.winner = p.idx
            return
        tp = self.target_points()
        n = pts // tp
        p.leftover = pts % tp
        p.chain_sent += n
        if n and p.pending:                 # offset garbage waiting to fall on us
            d = min(n, p.pending)
            p.pending -= d
            n -= d
        if n and p.incoming:
            d = min(n, p.incoming)
            p.incoming -= d
            n -= d
        if n:
            p.sent += n
            if opp is not None:
                if opp.kind == "tetris":
                    # each link is its own attack (its garbage gets a new hole column)
                    self._attack_id += 1
                    opp.receive(self.nuisance_to_lines(opp, n), self._attack_id, ready=False)
                else:
                    opp.incoming += n

    def on_chain_end(self, p):
        opp = self.opponent(p)
        if opp is None:
            return
        if opp.kind == "tetris":
            opp.make_ready()
        elif opp.incoming:
            opp.pending += opp.incoming     # the attack can now fall
            opp.incoming = 0

    # -- falling-block garbage
    def nuisance_to_lines(self, tp, n, peek=False):
        """Nuisance puyo -> garbage lines for a falling-block player (fractions carry over)."""
        per = max(1, int(self.trules.nuisance_per_line))
        total = tp.frac + n / per
        lines = int(total + 1e-9)
        if not peek:
            tp.frac = total - lines
        return lines

    def tetris_attack_mult(self) -> float:
        """Against Puyo, after margin time Tetris attacks grow as the Puyo target points shrink."""
        if not self.trules.pvt_margin:
            return 1.0
        return self.rules.target_points / max(1, self.target_points())

    def stored_attack(self, p) -> int:
        """Nuisance a falling-block opponent has charged in its gauge against Puyo player p (sent when
        its combo ends); 0 against anyone else."""
        opp = self.opponent(p)
        if opp is None or opp.kind != "tetris" or p.kind == "tetris" or not opp.gauge:
            return 0
        from .tetris.rules import gauge_nuisance
        return int(gauge_nuisance(opp.gauge) * self.tetris_attack_mult())

    def on_tetris_lock(self, p, lines, att, gauge):
        """A falling-block piece locked: its attack first offsets the garbage queued for it (in lines,
        Tetris-vs-Tetris values), then goes to the opponent: at once as lines to a Tetris player, or
        into the gauge against a Puyo player, sent as nuisance when a piece clears nothing."""
        opp = self.opponent(p)
        if self.rules.score_battle:
            if opp is not None and p.score - opp.score >= self.rules.score_battle_margin and self.winner is None:
                self.winner = p.idx
            return
        used = p.cancel(att) if (lines and att > 0) else 0
        rest = att - used
        if opp is None:
            return
        if opp.kind == "tetris":
            if rest > 0:
                self._attack_id += 1
                opp.receive(rest, self._attack_id, ready=True)
                p.sent += rest
                self.events.append((self.frame, p.idx, "attack", rest))
            return
        # against Puyo
        if lines and self.trules.pvt_gauge:
            p.gauge += max(0, gauge - used)
            return
        if not self.trules.pvt_gauge:
            send = max(0, gauge - used) if lines else 0
        else:
            send, p.gauge = p.gauge, 0
        if send > 0:
            from .tetris.rules import gauge_nuisance
            nuis = int(gauge_nuisance(send) * self.tetris_attack_mult())
            p.sent += nuis
            # on its way (it can be offset meanwhile) until it lands in the tray, as in Puyo Puyo Tetris 2
            opp.incoming += nuis
            self._transit.append((self.frame + int(self.ttiming.attack_travel), opp.idx, nuis))
            self.events.append((self.frame, p.idx, "attack", nuis))

    def land_attacks(self):
        """Falling-block attacks on a Puyo player that have reached its tray become garbage that can fall
        (less whatever the Puyo player offset while they were on their way)."""
        if not self._transit:
            return
        keep = []
        for due, idx, n in self._transit:
            if self.frame < due:
                keep.append((due, idx, n))
                continue
            q = self.players[idx]
            d = min(n, q.incoming)
            q.incoming -= d
            q.pending += d
        self._transit = keep

    def chain_projection(self, p):
        """(frames until p's running chain ends, score it will still make). Exact simulation."""
        if p.phase not in (PH_SETTLE, PH_POP, PH_DROP):
            return 0, 0
        b = p.board.copy()
        if p.phase == PH_POP:
            core.remove_marked(b, p.mark.copy())
            core.gravity(b, self._fall)
        score = core.resolve(b, self._mark, self._fall, self._info, p.chain)
        steps = int(self._info[0]) - p.chain
        if p.chain == 0 and steps == 0:
            return 0, 0
        t = self.timing
        frames = max(0, p.phase_end - self.frame) + steps * t.link_frames(2)
        return frames, int(score)

    def observe(self, idx):
        p = self.players[idx]
        if p.kind == "tetris":
            return p.observe()
        opp = self.opponent(p)
        o = Obs()
        o.kind = "puyo"
        o.opp_kind = None if opp is None else opp.kind
        o.opp_room = 0
        o.opp_tboard = opp.board.copy() if (opp is not None and opp.kind == "tetris") else None
        o.board = p.board.copy()
        o.pairs = [self.pair(p.pair_idx + i) for i in range(3)]
        o.cheat_pairs = [self.pair(p.pair_idx + i) for i in range(12)]
        o.opp_cheat_pairs = None
        o.pending_ready = p.pending
        o.pending = p.pending + p.incoming
        o.score = p.score
        o.all_clear = p.all_clear
        o.frame = self.frame
        o.target_points = self.target_points()
        o.colors = self.rules.colors
        o.move_no = p.moves
        o.score_battle = self.rules.score_battle
        o.score_margin = self.rules.score_battle_margin
        o.fever = bool(self.rules.fever_garbage)
        o.link_frames = self.timing.link_frames()
        o.move_frames = self.timing.move_frames()
        o.solo = opp is None
        if opp is None:
            o.opp_board = core.new_board()
            o.opp_pairs = o.pairs
            o.opp_pending = 0
            o.opp_score = 0
            o.opp_all_clear = False
            o.opp_eta = 0
            o.incoming_final = 0
        elif opp.kind == "tetris":
            # a falling-block opponent: no Puyo field to read; its garbage queue and the room left in
            # its field are given in nuisance, the attack it has stored counts as incoming
            from .tetris.rules import VIS as TVIS, W as TW
            from .tetris import core as tcore
            per = max(1, int(self.trules.nuisance_per_line))
            # their field as a Puyo player would read it: garbage rows up to the height of their stack, so
            # Puyo AIs and bots see how close they are to the top
            o.opp_board = core.new_board()
            hs0 = np.zeros(TW, np.int32)
            tcore.heights(opp.board, hs0)
            rows = min(VIS, int(round(int(hs0.max()) * VIS / TVIS)))
            o.opp_board[:, :rows] = 6
            o.opp_pairs = o.pairs
            o.opp_pending = opp.queued() * per
            o.opp_score = opp.score
            o.opp_all_clear = False
            o.opp_eta = 0
            hs = np.zeros(TW, np.int32)
            tcore.heights(opp.board, hs)
            o.opp_room = max(0, TVIS - int(hs.max()) - opp.queued()) * per
            o.incoming_final = o.pending + self.stored_attack(p)
        else:
            o.opp_board = opp.board.copy()
            if opp.phase == PH_POP:
                o.opp_board[opp.mark != 0] = 0
            o.opp_pairs = [self.pair(opp.pair_idx + i) for i in range(3)]
            o.opp_cheat_pairs = [self.pair(opp.pair_idx + i) for i in range(12)]
            o.opp_pending = opp.pending + opp.incoming
            o.opp_score = opp.score
            o.opp_all_clear = opp.all_clear
            eta, extra = self.chain_projection(opp)
            o.opp_eta = eta
            # their running chain first cancels the garbage waiting for them; only the rest comes over
            sent = 0 if self.rules.score_battle else (extra + opp.leftover) // o.target_points
            o.incoming_final = o.pending + max(0, sent - opp.pending - opp.incoming)
        return o

    # -- end of game
    def _check_over(self):
        if self.over:
            return
        ps = self.players
        if len(ps) == 1:
            if not ps[0].alive:
                self.winner = -1
        else:
            d0, d1 = not ps[0].alive, not ps[1].alive
            if d0 and d1:
                self.winner = -1
            elif d0:
                self.winner = 1
            elif d1:
                self.winner = 0
        if self.winner is None and self.max_frames and self.frame >= self.max_frames:
            if len(ps) == 2 and ps[0].score != ps[1].score:
                self.winner = 0 if ps[0].score > ps[1].score else 1
            else:
                self.winner = -1
        if self.winner is not None:
            self.over = True
            self.events.append((self.frame, -1, "over", self.winner))

    # -- real-time driving
    def tick(self):
        """Advance one frame."""
        if self.over:
            return
        self.frame += 1
        self.land_attacks()
        for p in self.players:
            if not p.alive:
                continue
            if p.phase == PH_FALL:
                p._tick_piece()
            else:
                if p.kind == "tetris":
                    p.buffer_inputs()          # hold / rotate pressed during a clear or the entry delay
                if self.frame >= p.phase_end:
                    p._advance()
            if (self.ttiming if p.kind == "tetris" else self.timing).instant:
                # no animations: the whole chain or clear, the garbage and the next piece, all in this frame
                while p.alive and p.phase != PH_FALL and self.frame >= p.phase_end:
                    p._advance()
        self._check_over()

    def idle_inputs(self, idx):
        """Untimed mode: apply a player's sideways/rotation presses without advancing the clock."""
        p = self.players[idx]
        if self.over or p.phase != PH_FALL or p.piece is None:
            return
        inp = p.inp
        if p.kind == "tetris" and inp.hold:
            p._hold()
            if p.piece is None:
                return
        if inp.ccw:
            p._rotate(-1)
        if inp.cw:
            p._rotate(1)
        if inp.left:
            p._shift(-1)
        if inp.right:
            p._shift(1)

    # -- headless driving
    def advance(self):
        """Run until a player must choose a move. Returns that player's index, or None when over."""
        ps = self.players
        while not self.over:
            for p in ps:
                if p.alive and p.waiting():
                    return p.idx
            # nobody has to choose: nothing changes before the earliest end of a phase, so jump there
            t = min(p.phase_end for p in ps if p.alive)
            self.frame = int(max(self.frame, t))
            for p in ps:
                if p.alive and p.phase_end <= self.frame and not p.waiting():
                    p._advance()
            self._check_over()
        return None

    def legal_mask(self, idx):
        p = self.players[idx]
        core.get_heights(p.board, p.hs)
        out = np.zeros(22, dtype=np.int8)
        pc = p.piece
        core.legal_moves(p.hs, pc is not None and pc.ca == pc.cc, out)
        return out

    def place_frames(self, p, x, rot):
        """Frames an input-driven player needs to steer and soft-drop a piece to (x, rot)."""
        t = self.timing
        core.get_heights(p.board, p.hs)
        land = max(int(p.hs[x]), int(p.hs[x + DX[rot]]))
        n_in = abs(x - SPAWN_X) + (0, 1, 2, 1)[rot]
        return 2 + t.ai_input_interval * n_in + t.soft_drop_interval * max(0, SPAWN_Y - land)

    def apply_tmove(self, idx, mv, delay=0):
        """Headless: commit a falling-block player's placement (a TMove from its legal moves). delay: the
        agent's reaction time in frames."""
        from .tetris.engine import legal_moves
        p = self.players[idx]
        if not p.waiting():
            raise ValueError("player is not waiting for a move")
        legal = legal_moves(p.observe())
        if mv not in legal:
            # the same cells reached another way: accept the generated twin (its spin decides the attack)
            twins = [m for m in legal if (m.hold, m.x, m.y, m.rot) == (mv.hold, mv.x, mv.y, mv.rot)]
            if not twins:
                raise ValueError(f"illegal placement {mv}")
            mv = max(twins, key=lambda m: m.spin) if mv.spin else min(twins, key=lambda m: m.spin)
        p.planned = mv
        p.phase_end = self.frame + p.place_frames(mv, delay)

    def apply_move(self, idx, x, rot=None):
        """Headless: commit the waiting player's placement. Raises ValueError if it is not legal.
        Falling-block players take a TMove as x."""
        p = self.players[idx]
        if p.kind == "tetris":
            return self.apply_tmove(idx, x)
        if not p.waiting():
            raise ValueError("player is not waiting for a move")
        mi = move_index(int(x), int(rot))
        if mi < 0 or not self.legal_mask(idx)[mi]:
            # a mirrored duplicate of a same-colour pair is fine: map it to its canonical twin
            pc = p.piece
            alt = -1
            if pc.ca == pc.cc and mi >= 0:
                if rot == 2:
                    alt = move_index(x, 0)
                elif rot == 3:
                    alt = move_index(x - 1, 1)
            if alt < 0 or not self.legal_mask(idx)[alt]:
                raise ValueError(f"illegal move x={x} rot={rot}")
        p.planned = (int(x), int(rot))
        p.phase_end = self.frame + self.place_frames(p, int(x), int(rot))


def play_headless(agents, rules=None, timing=None, seed=None, max_frames=60 * 60 * 12, record=None, kinds=None,
                  trules=None, ttiming=None):
    """Play a whole match between agent objects exposing ``choose(obs) -> (x, rot)`` (Puyo) or
    ``choose(obs) -> TMove`` (falling blocks).

    record, if given, is called as record(player_index, obs, x, rot) for every move (falling-block
    moves: record(i, obs, tmove, None)).
    """
    m = Match(rules, timing, n_players=len(agents), seed=seed, kinds=kinds, trules=trules, ttiming=ttiming)
    m.max_frames = max_frames
    while True:
        i = m.advance()
        if i is None:
            break
        obs = m.observe(i)
        res = agents[i].choose(obs)
        if getattr(obs, "kind", "puyo") == "tetris":
            if record is not None:
                record(i, obs, res, None)
            m.apply_tmove(i, res, getattr(agents[i], "delay_frames", 0))
            continue
        x, rot = res
        if record is not None:
            record(i, obs, x, rot)
        m.apply_move(i, x, rot)
    return m
