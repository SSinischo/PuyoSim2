"""The link itself: frames in, button presses out.

``SwitchBot.process(frame, now)`` does one step:

  rectify the frame -> read cells -> update the trackers -> on a spawn of ours:
  build the observation, ask the AI, plan the presses -> every step: tell the controller what to hold

Modes: "watch" only reads the screen; "advise" also asks the AI and shows its move; "play" presses
the buttons. The console is always the truth: after every move the board the bot expected is
compared with the board it reads, and the read board is the one it continues from.
"""
from __future__ import annotations

import time

import numpy as np

from chainbot import core
from chainbot.ai.controller import ThinkJob
from chainbot.rules import W, H, VIS, GARBAGE, MOVE_X, MOVE_ROT, SPAWN_Y

from .inputs import InputSequencer, plan
from .probe import TimingProbe
from .tracker import GameTracker
from .vision import Rectifier, ColorModel, Reader
from .layout import Layout

MODES = ("watch", "advise", "play", "probe")


def infer_move(prev, pair, seen):
    """Which placement of ``pair`` on ``prev`` gives the coloured blobs of ``seen``?

    Returns (move index, score, chain length, garbage left on the board, resulting board) or None.
    Garbage is ignored in the comparison because more may have fallen since, and so is the hidden
    row above the field, which the screen never shows.
    """
    hs0 = np.zeros(W, np.int32)
    core.get_heights(prev, hs0)
    mark = np.zeros((W, H), np.int8)
    fall = np.zeros((W, H), np.int8)
    info = np.zeros(4, np.int32)
    target = np.where(seen == GARBAGE, 0, seen)[:, :VIS]
    for m in range(22):
        x, rot = int(MOVE_X[m]), int(MOVE_ROT[m])
        b = prev.copy()
        hs = hs0.copy()
        core.place(b, hs, x, rot, int(pair[0]), int(pair[1]))
        score = int(core.resolve(b, mark, fall, info, 0))
        if (np.where(b == GARBAGE, 0, b)[:, :VIS] == target).all():
            return m, score, int(info[0]), int((b == GARBAGE).sum()), b
    return None


class Stats:
    def __init__(self):
        self.frames = 0
        self.turns = 0
        self.decided = 0
        self.checked = 0          # placements compared with the board read afterwards
        self.matched = 0
        self.late = 0             # moves started although the target could no longer be reached
        self.unreachable = 0
        self.rerouted = 0         # decisions swapped for the AI's next choice because of timing
        self.unexplained = 0      # boards that no placement of the previous pair explains
        self.think_ms = 0.0

    def accuracy(self):
        return self.matched / self.checked if self.checked else None


class SwitchBot:
    def __init__(self, cfg, controller, agent, sync=False, log=None):
        """cfg: switchlink.config.Config. agent: a chainbot Agent. sync=True thinks inside process()
        (tests, virtual time); otherwise on a worker thread."""
        self.cfg = cfg
        self.controller = controller
        self.agent = agent
        self.sync = sync
        self.log_fn = log
        self.mode = cfg["bot"]["mode"]
        self.rect = Rectifier(cfg["screen"]["corners"])
        self.layout = Layout.load(cfg["layout"])
        self.colors = ColorModel(cfg["colors"])
        self.reader = Reader(self.layout, self.colors)
        self.tracker = GameTracker(cfg["tracker"], side=cfg["bot"]["side"])
        self.seq = InputSequencer(cfg["inputs"])
        self.stats = Stats()
        self.canon = None
        self.reading = None
        self.decision = None           # for the piece in play
        self.obs = None
        self.job = None
        self.job_turn = -1
        self.expected = None           # board we expect to read at our next spawn (AI colour numbers)
        self.expected_garbage = 0
        self.spawn_t = 0.0
        self.generation = self.tracker.generation
        self.target = None
        self.aim = None
        self.board = None              # our board as the AI sees it (AI colour numbers, hidden row kept)
        self.prev_board = None         # our board and pair at our previous spawn
        self.prev_pair = None
        self.last_actual = None        # (move, score, chain, garbage left) the last pair really did
        self.last_check = None         # True / False / None for the last placement
        self.status = "waiting for the game"
        self.probe = TimingProbe()     # used in mode "probe"
        self.probe_actions = frozenset()
        self.lines = []

    # -- configuration changes while running
    def set_mode(self, mode):
        self.mode = mode
        if mode == "probe":
            self.probe = TimingProbe()
            self.probe_actions = frozenset()
        if mode != "play":
            self.seq.cancel()
            self.controller.set_actions(())

    def reload_vision(self):
        self.rect = Rectifier(self.cfg["screen"]["corners"])
        self.layout = Layout.load(self.cfg["layout"])
        self.colors = ColorModel(self.cfg["colors"])
        self.reader = Reader(self.layout, self.colors)

    def log(self, text):
        self.lines.append(text)
        if len(self.lines) > 400:
            del self.lines[:200]
        if self.log_fn:
            self.log_fn(text)

    # -- one step
    def process(self, frame, now=None):
        now = time.perf_counter() if now is None else now
        self.stats.frames += 1
        self.canon = self.rect.warp(frame)
        self.reading = self.reader.read(self.canon, now)
        for kind, who, pair in self.tracker.update(self.reading):
            if kind == "spawn" and who == 0:
                self._our_spawn(now)
            elif kind == "lock" and who == 0 and self.seq.phase == "drop":
                # Only the hold on down ends here. A pair crossing the top of a tall column also
                # looks at rest for a moment, and the taps still to come must not be dropped.
                self.seq.landed()
        self._collect(now)
        if self.mode == "probe":
            self.probe_actions = self.probe.update(self.tracker.me.cells, now)
            self.status = f"measuring timing: {self.probe.stage}, samples {self.probe.counts()}"
        self.pump(now)
        if not self.tracker.playing():
            self.status = "waiting for the game (next queue not readable)"
        return self.reading

    def _our_spawn(self, now):
        tr = self.tracker
        self.stats.turns += 1
        self.spawn_t = now
        self.seq.landed()
        if tr.generation != self.generation:        # a new match: forget the last one's board
            self.generation = tr.generation
            self.prev_board = None
            self.expected = None
            self.last_actual = None
            self.log("new match")
        seen = tr.map_board(tr.me.board)
        self._review(seen)
        # The row above the field is never shown. A blob the model says went there is kept for as
        # long as its column is still full to the top.
        if self.last_actual is not None:
            hidden = self.last_actual[4][:, VIS]
            full = seen[:, VIS - 1] != 0
            seen[:, VIS] = np.where(full, hidden, 0)
        self.board = seen
        self.prev_board = seen.copy()
        self.prev_pair = tr.map_pair(tr.me.current)
        self.decision = None
        self.expected = None
        if self.job is not None:
            self.job.cancel()
            self.job = None
        if self.mode == "probe":
            self.probe.on_spawn(now)
            return
        if self.mode == "watch":
            self.status = f"turn {tr.me.turn}: watching"
            return
        self.obs = tr.observe()
        self.obs.board = seen.copy()
        self.job_turn = tr.me.turn
        budget = int(self.cfg["bot"]["think_ms"])
        if self.sync:
            t0 = time.perf_counter()
            d = self.agent.decide(self.obs, budget_ms=budget)
            self.stats.think_ms += (time.perf_counter() - t0) * 1000.0
            self._decided(d, now)
        else:
            self.job = ThinkJob(self.agent, self.obs, budget)
            self.status = f"turn {tr.me.turn}: thinking"

    def _collect(self, now):
        job = self.job
        if job is None or not job.done:
            return
        self.job = None
        self.stats.think_ms += job.elapsed * 1000.0
        if self.job_turn == self.tracker.me.turn:
            self._decided(job.decision, now)

    def _decided(self, d, now):
        self.decision = d
        self.stats.decided += 1
        board = np.ascontiguousarray(self.obs.board, dtype=np.int8)
        self.target = (int(d.x), int(d.rot))        # where the pair is meant to go
        self.aim = self.target                       # where it is expected to end up
        self.status = f"turn {self.tracker.me.turn}: {d.summary()}"
        self.log(f"turn {self.tracker.me.turn}: {d.summary()}" + (f" - {d.note}" if d.note else ""))
        if self.mode == "play":
            self._press(board, d, now)
        # what the board should look like once this move has played out
        ca, cc = self.obs.pairs[0]
        exp = board.copy()
        hs = np.zeros(W, np.int32)
        core.get_heights(exp, hs)
        core.place(exp, hs, self.aim[0], self.aim[1], ca, cc)
        info = np.zeros(4, np.int32)
        core.resolve(exp, np.zeros((W, H), np.int8), np.zeros((W, H), np.int8), info, 0)
        self.expected = exp if self.mode == "play" else None

    def _press(self, board, d, now):
        """Start the presses for a decision. If the delay of seeing, thinking and pressing means the
        pair can no longer get there (it has dropped beside a tall column), take the AI's next
        choice that can still be reached; failing that, go as far as possible and expect that."""
        since = now - self.spawn_t
        options = [(int(d.x), int(d.rot))]
        if d.intent == "build":
            options += [(int(MOVE_X[m]), int(MOVE_ROT[m])) for m, _v, _l in (d.candidates or [])[1:]]
        first = None
        for i, (x, rot) in enumerate(options):
            path, free = plan(board, x, rot)
            if path is None:
                continue
            end = self.seq.landing(board, path, free, since)
            if first is None:
                first = (path, free, end)
            if end == (x, rot):
                if i > 0:
                    self.stats.rerouted += 1
                    self.log(f"  too late for column {d.x + 1}, rotation {d.rot}: taking column {x + 1}, rotation {rot}")
                self.target = self.aim = (x, rot)
                self.seq.start(path, free, now, self._drop_rows(board, x, rot))
                return
        if first is None:
            self.stats.unreachable += 1
            self.log("  cannot reach that placement from the spawn position; leaving the piece alone")
            self.aim = (2, 0)
            return
        path, free, end = first
        self.stats.late += 1
        self.aim = end
        x, rot = end
        self.log(f"  too late to reach column {d.x + 1}, rotation {d.rot}; expecting column {end[0] + 1}, rotation {end[1]}")
        self.seq.start(path, free, now, self._drop_rows(board, x, rot))

    @staticmethod
    def _drop_rows(board, x, rot):
        """Rows from the spawn row down to where a pair placed at (x, rot) comes to rest."""
        x2 = x + (0, 1, 0, -1)[rot]
        h = max(int((board[x] != 0).sum()), int((board[x2] != 0).sum())) + (1 if rot == 2 else 0)
        return max(0, SPAWN_Y - h)

    def pump(self, now=None):
        """Update only the controller. Call this often (every few milliseconds) from a timer so tap
        timing does not depend on the camera's frame rate."""
        now = time.perf_counter() if now is None else now
        if self.mode == "play":
            self.controller.set_actions(self.seq.update(now), now)
        elif self.mode == "probe":
            self.controller.set_actions(self.probe_actions, now)
        else:
            self.controller.set_actions((), now)
    def _review(self, seen):
        """At a spawn of ours: work out what the last pair actually did, from the board before it
        and the board now, and compare that with what was planned."""
        tr = self.tracker
        prev, pair = self.prev_board, self.prev_pair
        if prev is None:
            return
        g_now = int((seen == GARBAGE).sum())
        actual = infer_move(prev, pair, seen)
        self.last_actual = actual
        if actual is not None:
            g_after = actual[3]
            if actual[1] > 0:
                tr.we_fired(actual[1])          # our chain offsets first; what is left may then fall
            if g_now > g_after:
                tr.garbage_landed(min(g_now - g_after, 30))
            elif (actual[1] == 0 or not tr.fever) and tr.ledger.pending > 0 and tr.ledger.running == 0:
                # garbage that is due falls after the move (under Fever rules only after one that pops
                # nothing); none fell, so the estimate was wrong (it is only an estimate) and must not linger
                self.log(f"  expected {tr.ledger.pending} garbage that did not arrive; estimate cleared")
                tr.ledger.pending = 0
        else:
            self.stats.unexplained += 1
        if self.expected is None:
            self.last_check = None
            return
        self.stats.checked += 1
        same = bool((np.where(seen == GARBAGE, 0, seen)[:, :VIS]
                     == np.where(self.expected == GARBAGE, 0, self.expected)[:, :VIS]).all())
        self.last_check = same
        if same:
            self.stats.matched += 1
        elif actual is not None:
            self.log(f"  turn {tr.me.turn - 1}: the pair landed in column {int(MOVE_X[actual[0]]) + 1}, rotation "
                     f"{int(MOVE_ROT[actual[0]])}, not column {self.decision.x + 1}, rotation {self.decision.rot}"
                     if self.decision is not None else f"  turn {tr.me.turn - 1}: the pair did not land as planned")
        else:
            self.log(f"  turn {tr.me.turn - 1}: the board read is not the result of any placement "
                     f"(misread cells, or the console's rules differ)")
    def close(self):
        if self.job is not None:
            self.job.cancel()
        self.seq.cancel()
        self.controller.release_all()
