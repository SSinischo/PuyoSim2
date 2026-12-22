"""From per-frame cell readings to game state the AI can use.

``PlayerTracker`` follows one board. Its job is to notice the moment a new pair enters the field
("spawn") and to know, for that moment, the settled board and the three visible pairs:

* cells are believed once they read the same for a few frames; unknown readings (blur, effects)
  keep the last believed value;
* a spawn is the next-queue moving up: the pair that was first in the queue is now the one in
  play. When the first two queued pairs are identical the queue may not visibly change, so a
  coloured blob appearing in the spawn cell is used instead;
* the settled board is the latest fully supported board from just before the spawn was noticed,
  which leaves out the pair that is already falling.

``GameTracker`` holds both players, numbers the colours 1..n in order of first appearance (the
AIs need consecutive colour numbers), follows the opponent's chains to estimate incoming
garbage, and builds the observation ``chainbot`` agents take.
"""
from __future__ import annotations

import collections

import numpy as np

from chainbot import core
from chainbot.engine import Obs
from chainbot.rules import Rules, W, H, VIS, GARBAGE, SPAWN_X, SPAWN_Y

UNKNOWN = -1
MAX_DROP = 30           # most garbage that falls in one turn


def settled_part(cells):
    """(board (W, H) of the cells resting on the floor or on each other, True if nothing floats)."""
    b = np.zeros((W, H), dtype=np.int8)
    clean = True
    for x in range(W):
        y = 0
        while y < VIS and cells[x, y] > 0:
            b[x, y] = cells[x, y]
            y += 1
        if clean and (cells[x, y:VIS] > 0).any():
            clean = False
    return b, clean


class PlayerTracker:
    def __init__(self, cfg: dict):
        self.n = max(1, int(cfg.get("stable_frames", 2)))
        self.min_turn = float(cfg.get("min_turn_s", 0.3))
        self.lookback = float(cfg.get("spawn_lookback_s", 0.1))
        self.reset()

    def reset(self):
        self.hist = collections.deque(maxlen=self.n)
        self.cells = np.zeros((W, VIS), dtype=np.int8)        # believed class of every cell
        self.q_hist = collections.deque(maxlen=self.n)
        self.queue = None                                      # ((axis, partner), (axis, partner))
        self.current = None                                    # pair in play
        self.board = np.zeros((W, H), dtype=np.int8)           # settled board at the last spawn
        self.boards = collections.deque(maxlen=240)            # (t, settled board) of clean frames
        self.turn = 0
        self.last_spawn = -1e9
        self.spawn_cell_clear = 0                              # frames the spawn cell has been empty
        self.swallow_until = -1e9
        self.live = False                                      # queue readable right now
        self.stale = 0                                         # spawns with no clean board to use
        self.floating = False                                  # the pair in play has been seen in the air
        self.lock_seen = False
        self.last_valid = -1e9

    # -- per frame
    def update(self, cells, nxt, t):
        """cells (W, VIS) classes, nxt [(axis, partner), (axis, partner)]. Returns a list of events:
        ("spawn", pair) when a new pair enters, ("lock", pair) when the pair in play comes to rest."""
        events = []
        cells = np.asarray(cells)
        self.hist.append(cells)
        if len(self.hist) == self.n:
            same = np.ones((W, VIS), dtype=bool)
            for h in self.hist:
                same &= (h == cells)
            ok = same & (cells != UNKNOWN)
            self.cells[ok] = cells[ok]
        board, clean = settled_part(self.cells)
        if clean:
            self.boards.append((t, board))
            if self.floating and not self.lock_seen and self.current is not None:
                self.lock_seen = True          # the pair in play came to rest
                events.append(("lock", self.current))
        else:
            self.floating = True
            self.lock_seen = False             # in the air again: the rest before was not a lock

        valid = all(1 <= c <= 5 for pair in nxt for c in pair)
        q = tuple(tuple(int(c) for c in pair) for pair in nxt) if valid else None
        self.q_hist.append(q)
        self.live = valid
        if valid:
            self.last_valid = t
        stable_q = q if (q is not None and len(self.q_hist) == self.n and all(h == q for h in self.q_hist)) else None

        spawn_cell = int(self.cells[SPAWN_X, SPAWN_Y])
        if spawn_cell == 0:
            self.spawn_cell_clear += 1

        if stable_q is not None and stable_q != self.queue:
            old = self.queue
            self.queue = stable_q
            if old is not None and t >= self.swallow_until and t - self.last_spawn >= self.min_turn:
                events.append(self._spawn(old[0], t))
            self.swallow_until = -1e9
        elif (self.queue is not None and self.queue[0] == self.queue[1] and 1 <= spawn_cell <= 5
              and self.spawn_cell_clear >= 3 and t - self.last_spawn >= self.min_turn
              and spawn_cell == self.queue[0][0]):
            # the queue cannot show this shift; the blob in the spawn cell does
            events.append(self._spawn(self.queue[0], t))
            self.swallow_until = t + 1.0          # if the queue does change after all, it is this spawn
        if spawn_cell != 0:
            self.spawn_cell_clear = 0
        return events

    def _spawn(self, pair, t):
        self.current = (int(pair[0]), int(pair[1]))
        self.floating = False
        self.lock_seen = False
        self.turn += 1
        self.last_spawn = t
        self.board = self._board_before(t - self.lookback)
        return ("spawn", self.current)

    def _board_before(self, t):
        """Latest clean board no later than t (the piece in play is not on it yet)."""
        pick = None
        for bt, b in reversed(self.boards):
            if bt <= t:
                pick = b
                break
        now, _ = settled_part(self.cells)
        if pick is None or int((pick != now).sum()) > 2:
            # No clean frame from just before the spawn (the board was still moving), so the one
            # found is out of date. Use the board as it is now; the falling pair is not part of it
            # unless it already rests on a spawn column that reaches the top.
            self.stale += 1
            pick = now.copy()
            top = int((pick[SPAWN_X] > 0).sum()) - 1
            if top >= SPAWN_Y - 1 and self.current and int(pick[SPAWN_X, top]) == self.current[0]:
                pick[SPAWN_X, top] = 0
        return pick.copy()

    def live_board(self):
        """The believed board right now, floating blobs left out."""
        return settled_part(self.cells)


class GarbageLedger:
    """Best estimate of the garbage on its way to us, from what was seen of the opponent's chains.

    running: garbage of an opponent chain still resolving (with the frames left);
    pending: garbage that can fall on us after our next move.
    It is an estimate: the real game's warning icons are not read yet (see HANDOFF.md).
    """

    def __init__(self, margin_frames=30):
        self.margin = margin_frames      # act as if the chain ends this much sooner (we saw it start late)
        self.running = 0
        self.pending = 0
        self.eta_frames = 0
        self.chain_t = None
        self.chain_len = 0
        self.chain_score = 0

    def opp_chain_started(self, score, chain, t, target, link_frames):
        self.running = score // max(1, target)
        self.chain_len = chain
        self.chain_score = score
        self.chain_t = t
        self.eta_frames = chain * link_frames

    def opp_chain_over(self, happened):
        if happened:
            self.pending += self.running
        self.running = 0
        self.chain_t = None
        self.eta_frames = 0

    def eta(self, t):
        if self.chain_t is None:
            return 0
        return max(0, int(self.eta_frames - (t - self.chain_t) * 60 - self.margin))

    def we_sent(self, garbage):
        d = min(garbage, self.pending)
        self.pending -= d
        garbage -= d
        self.running = max(0, self.running - garbage)

    def landed(self, n):
        self.pending = max(0, self.pending - n)


class GameTracker:
    def __init__(self, cfg: dict, side=0):
        self.cfg = cfg
        self.side = int(side)
        self.me = PlayerTracker(cfg)
        self.opp = PlayerTracker(cfg)
        self.colors = int(cfg.get("colors", 4))
        self.rules = Rules(target_points=int(cfg.get("target_points", 70)), margin_time=int(cfg.get("margin_time_s", 96)))
        self.link_frames = int(cfg.get("link_frames", 82))
        self.confirm = int(cfg.get("chain_confirm_frames", 6))
        self.has_opp = bool(cfg.get("opponent", True))
        self.fever = bool(cfg.get("fever_garbage", False))     # the console's garbage rule (Tsu = False)
        self._scratch = (np.zeros((W, H), np.int8), np.zeros((W, H), np.int8), np.zeros(4, np.int32))
        self.generation = 0              # counts matches: goes up whenever tracking starts afresh
        self.reacquire_s = float(cfg.get("reacquire_s", 2.0))
        self.reset()

    def reset(self):
        self.me.reset()
        self.opp.reset()
        self.ids = {}                    # vision colour class -> AI colour number
        self.ledger = GarbageLedger(int(self.cfg.get("eta_margin_frames", 30)))
        self.all_clear = False
        self.opp_all_clear = False
        self.poppable_frames = 0
        self.opp_blobs_at_chain = 0
        self.opp_chain_pending = False
        self.t = 0.0
        self.start_t = None              # when our first pair came in: the match clock counts from here
        self.events = []
        self.generation += 1

    def frame(self):
        """Frames of the match so far."""
        return 0 if self.start_t is None else int((self.t - self.start_t) * 60)

    def target(self):
        """Points per garbage now: they shrink after margin time."""
        return self.rules.target_at(self.frame())

    # -- colours
    def color_id(self, c):
        c = int(c)
        if c == 0 or c == GARBAGE:
            return c
        if c not in self.ids:
            self.ids[c] = len(self.ids) + 1
            self.colors = max(self.colors, len(self.ids))
        return self.ids[c]

    def map_board(self, b):
        out = np.zeros_like(b)
        for c in np.unique(b):
            if c > 0:
                out[b == c] = self.color_id(c)
        return out

    def map_pair(self, pair):
        return (self.color_id(pair[0]), self.color_id(pair[1]))

    # -- per frame
    def update(self, reading):
        """Feed one frame's reading. Returns events (kind, player, pair) with player 0 = us; kind is
        "spawn" or "lock"."""
        t = reading.t
        mine = reading.players[self.side]
        # The queue was unreadable for a while and is back: a new match (or a menu in between).
        # Nothing known about the old one carries over.
        if (self.me.queue is not None and t - self.me.last_valid > self.reacquire_s
                and all(1 <= c <= 5 for pair in mine.next for c in pair)):
            self.reset()
        self.t = t
        out = []
        for ev in self.me.update(mine.cells, mine.next, t):
            out.append((ev[0], 0, ev[1]))
            if self.start_t is None and ev[0] == "spawn":
                self.start_t = t
            if ev[0] == "spawn" and not self.me.board.any() and self.me.turn > 1:
                self.all_clear = True
        if self.has_opp and len(reading.players) > 1:
            theirs = reading.players[1 - self.side]
            for ev in self.opp.update(theirs.cells, theirs.next, t):
                out.append((ev[0], 1, ev[1]))
                if ev[0] == "spawn":
                    self._opp_spawned()
            self._watch_opp_chain(t)
        self.events = out
        return out

    def playing(self):
        return self.me.queue is not None and self.t - self.me.last_valid < 1.0

    # -- the opponent's chains
    def _watch_opp_chain(self, t):
        board, clean = self.opp.live_board()
        mark, fall, info = self._scratch
        if clean and not self.opp_chain_pending:
            _, n = core.find_pops(board, mark, 1)
            self.poppable_frames = self.poppable_frames + 1 if n > 0 else 0
            if self.poppable_frames >= self.confirm:
                wb = self.map_board(board)
                score = int(core.resolve(wb, mark, fall, info, 0))
                if self.opp_all_clear:
                    score += 2100
                self.ledger.opp_chain_started(score, int(info[0]), t, self.target(), self.link_frames)
                self.opp_blobs_at_chain = int(((board > 0) & (board != GARBAGE)).sum())
                self.opp_chain_pending = True
                self.poppable_frames = 0

    def _opp_spawned(self):
        if self.opp_chain_pending:
            now = self.opp.board
            happened = int(((now > 0) & (now != GARBAGE)).sum()) < self.opp_blobs_at_chain
            self.ledger.opp_chain_over(happened)
            if happened:
                self.opp_all_clear = False
            self.opp_chain_pending = False
        self.poppable_frames = 0
        if not self.opp.board.any() and self.opp.turn > 1:
            self.opp_all_clear = True

    # -- what our own moves did (called by the bot)
    def we_fired(self, score):
        g = score // self.target()
        if self.all_clear:
            g += 2100 // self.target()
            self.all_clear = False
        self.ledger.we_sent(g)

    def garbage_landed(self, n):
        self.ledger.landed(n)

    # -- observation for the AI
    def observe(self) -> Obs:
        me, opp = self.me, self.opp
        o = Obs()
        o.board = self.map_board(me.board)
        cur = me.current or (me.queue[0] if me.queue else (1, 1))
        queue = me.queue or (cur, cur)
        o.pairs = [self.map_pair(cur), self.map_pair(queue[0]), self.map_pair(queue[1])]
        o.score = 0
        o.opp_score = 0
        o.all_clear = self.all_clear
        o.frame = self.frame()
        o.target_points = self.target()
        o.link_frames = self.link_frames
        o.move_no = me.turn
        o.score_battle = False
        o.score_margin = 0
        o.fever = self.fever
        o.solo = not self.has_opp or opp.queue is None
        if o.solo:
            o.opp_board = core.new_board()
            o.opp_pairs = o.pairs
            o.opp_pending = 0
            o.opp_all_clear = False
            o.opp_eta = 0
            o.pending = 0
            o.pending_ready = 0
            o.incoming_final = 0
        else:
            o.opp_board = self.map_board(opp.live_board()[0])
            # Their pair in play is known only while it is in the air. Once it has come to rest it is
            # part of their board, and all that is known of what comes next is their queue (two pairs;
            # the search samples the rest).
            o.opp_pairs = [self.map_pair(opp.queue[0]), self.map_pair(opp.queue[1])]
            if opp.current is not None and not opp.lock_seen:
                o.opp_pairs.insert(0, self.map_pair(opp.current))
            o.opp_pending = 0
            o.opp_all_clear = self.opp_all_clear
            o.opp_eta = self.ledger.eta(self.t)
            o.pending_ready = min(self.ledger.pending, 10 ** 6)
            o.pending = self.ledger.pending + self.ledger.running
            o.incoming_final = o.pending
        o.colors = self.colors
        return o
