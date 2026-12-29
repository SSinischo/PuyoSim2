"""A running game without any GUI code: the match, human input, AI controllers, hints, undo,
pause/step, untimed mode, the decision log and replay recording. The UI only draws it."""
from __future__ import annotations

import copy
from collections import deque

from .engine import Match, PH_FALL, PH_POP, PH_DROP
from .ai.search import SearchAI, SCALE, find_trigger
from .ai import personality
from .ai.controller import AIController, ThinkJob, Steer
from .replay import Recorder
from .paths import replays_dir
from .settings import HUMAN, NOBODY, spec_game

COUNTDOWN_FRAMES = 3 * 60          # "3, 2, 1" at one second each
GO_FRAMES = 40                     # how long "GO!" stays up once play starts

# An attack in flight, as in Puyo Puyo Tetris 2 (training_resources video): a glowing orb gathers where
# the chain popped or the lines cleared (a falling-block attack on Puyo, sent when its combo ends, leaves
# from its gauge), flies to the garbage tray it changes (the opponent's when it attacks, its own when it
# offsets) and bursts there; the tray's icons change during the burst. Display frames at 60 per second,
# scaled by the game speed. Measured on the video (30 fps) from the start of a pop: the orb leaves after
# 7 frames, reaches the tray 5 frames later, the ring bursts from frame 15 and the icons change at 20.
SHOT_CHARGE = 14                    # the orb gathers at its source
SHOT_FLY = 14                       # flight to the tray
SHOT_ARRIVE = SHOT_CHARGE + SHOT_FLY
SHOT_LAND = SHOT_ARRIVE + 12        # the tray changes (its icons slide in to the centre and out again)
SHOT_END = SHOT_ARRIVE + 30
TRAY_SLIDE = 12                     # frames of a tray change: old icons slide in, the new ones slide out
STILL_POPUP = 45                    # without animations: how long "5-chain!" or "TETRIS" stands there


def make_agent(spec: str, store=None, device="auto", game=None):
    """'search:<level>', 'custom:<personality id>', 'bot:<id>' (Puyo or falling-block bots),
    'tsearch:<level>' or 'tcustom:<id>' (falling blocks) -> agent. A level is a difficulty from 1 to 10
    ('6.5'), a style at a difficulty ('aggressive:6.5') or a named preset. Unknown specs give the normal
    search AI of the game (``game`` when given, else Puyo)."""
    kind, _, arg = (spec or "").partition(":")
    if kind == "bot" and store is not None and store.load_meta(arg) is not None:
        return store.load_agent(arg, device=device)
    if kind == "custom":
        p = personality.find(arg)
        if p is not None:
            return p.agent()
    if kind == "tcustom":
        from .tetris import tpersonality
        p = tpersonality.find(arg)
        if p is not None:
            return p.agent()
    if kind == "tsearch" or (game == "tetris" and kind not in ("search", "custom")):
        from .tetris.search import TetrisSearchAI
        return TetrisSearchAI(arg if kind == "tsearch" else "normal")      # (an unknown level: normal)
    return SearchAI(arg if kind == "search" else "normal")


def _scale(kind):
    if kind == "search":
        return SCALE
    if kind == "tsearch":
        from .tetris.search import SCALE as TSCALE
        return TSCALE
    return None


def split_level(spec: str):
    """'search:aggressive:6.5' -> ('search:aggressive:', 6.5): a player whose difficulty can be set, and the
    difficulty; the first part plus a number is a spec again. None for every other player."""
    kind, _, arg = (spec or "").partition(":")
    scale = _scale(kind)
    got = scale.split(arg) if scale is not None else None
    if got is None:
        return None
    style, level = got
    return f"{kind}:{style}:" if style else f"{kind}:", level


def spec_label(spec: str, store=None) -> str:
    kind, _, arg = (spec or "").partition(":")
    if kind == "bot" and store is not None:
        meta = store.load_meta(arg)
        return meta["name"] if meta else "missing bot"
    if kind == "custom":
        p = personality.find(arg)
        return f"Custom AI ({p.name})" if p else "missing personality"
    if kind in ("search", "tsearch"):
        p = _scale(kind).find(arg)
        return f"{'Search' if kind == 'search' else 'Tetris'} AI ({p.label if p else 'Normal'})"
    if kind == "tcustom":
        from .tetris import tpersonality
        p = tpersonality.find(arg)
        return f"Custom Tetris AI ({p.name})" if p else "missing personality"
    return "Search AI (Normal)"


def _puyo_pop_origin(board, mark):
    """Centroid (col, row) and blob color of the primary popping group (mark == 1)."""
    counts = {}
    coords = {}
    w, h = board.shape
    for x in range(w):
        for y in range(h):
            if mark[x, y] == 1:
                c = int(board[x, y])
                if 1 <= c <= 5:
                    counts[c] = counts.get(c, 0) + 1
                    coords.setdefault(c, []).append((x, y))
    if not counts:
        return None, None, None
    primary = max(sorted(counts), key=lambda c: counts[c])
    pts = coords[primary]
    col = sum(x for x, _ in pts) / len(pts)
    row = sum(y for _, y in pts) / len(pts)
    return float(col), float(row), int(primary)


def countdown_step(left: int, since_go: int):
    """What a countdown shows with `left` frames to go, or `since_go` frames after its end: the text and the
    progress 0..1 within that step, or None once GO! is gone."""
    if left > 0:
        return str((left - 1) // 60 + 1), 1.0 - ((left - 1) % 60 + 1) / 60.0
    return ("GO!", since_go / GO_FRAMES) if since_go < GO_FRAMES else None


class HumanInput:
    """Keyboard state -> per-frame inputs, with delayed auto-repeat for held left/right."""

    def __init__(self, das_delay=9, das_repeat=2):
        self.delay = das_delay
        self.repeat = max(1, das_repeat)
        self.held = set()
        self.queue = []
        self.das_dir = None
        self.das_t = 0

    def press(self, action):
        if action in ("left", "right", "down"):
            self.held.add(action)
        if action != "down":
            self.queue.append(action)

    def release(self, action):
        self.held.discard(action)

    def reset(self):
        self.held.clear()
        self.queue.clear()
        self.das_dir = None

    def apply(self, inp) -> bool:
        """Fill the frame's inputs. Returns True if the player steered manually this frame."""
        inp.clear()
        manual = bool(self.queue)
        for a in self.queue:
            if hasattr(type(inp), a):       # e.g. hold exists for falling blocks only
                setattr(inp, a, True)
        self.queue.clear()
        left, right = "left" in self.held, "right" in self.held
        d = "left" if left and not right else ("right" if right and not left else None)
        if d != self.das_dir:
            self.das_dir = d
            self.das_t = 0
        elif d is not None:
            self.das_t += 1
            if self.das_t >= self.delay and (self.das_t - self.delay) % self.repeat == 0:
                setattr(inp, d, True)
                manual = True
        inp.down = "down" in self.held
        return manual


def _parse_pop_moves(val):
    if isinstance(val, str) and val.strip().lower() == "full":
        return "full"
    try:
        return max(0.0, float(val))
    except (TypeError, ValueError):
        return 0.0


class GameSession:
    def __init__(self, settings, store=None, players=None, seed=None, kinds=None):
        """players: the specs of the players in seat order ("human", "search:<preset>",
        "tsearch:<preset>", "bot:<id>"); by default the two seat choices of the settings, empty seats
        left out. kinds: the game of each player ("puyo" / "tetris"), by default the seats' games."""
        self.s = settings
        self.store = store
        if players:
            specs = list(players)
            if kinds is None:
                kinds = [spec_game(sp, store) or "puyo" for sp in specs]
        else:
            sg = settings.seat_games()
            specs = [sp for sp, _ in sg]
            kinds = [g for _, g in sg] if kinds is None else kinds
        kinds = list(kinds)
        n = len(specs)
        self.kinds = kinds
        self.mode = "versus" if n == 2 else "solo"
        rules = settings.rules()
        timing, ttiming = settings.game_timing()
        self.no_animations = timing.instant
        self.match = Match(rules, timing, n_players=n, seed=settings.seed() if seed is None else seed,
                           record_locks=True, kinds=kinds, trules=settings.trules(), ttiming=ttiming)
        self.human = specs.index(HUMAN) if HUMAN in specs else None
        self.untimed = bool(settings["untimed"]) and self.human is not None
        try:
            ratio = float(settings["untimed_ai_moves"])
        except (KeyError, TypeError, ValueError):
            ratio = 1.0
        self.untimed_ai_moves = max(0.0, ratio)
        self.untimed_pop_moves = _parse_pop_moves(settings["untimed_pop_moves"] if "untimed_pop_moves" in settings.d else 0.0)
        self._untimed_ai_budget = 0.0
        self._was_ai_busy = False
        self.specs = []
        self.ctrl = []
        self.names = []
        # the seat (1 / 2) of each player, for per-seat settings such as the Tetris opener
        if players:
            self.seat_no = list(range(1, n + 1))
        else:
            self.seat_no = [k for k in (1, 2) if settings[f"p{k}"] not in ("", NOBODY)][:n] or [1]
            self.seat_no += list(range(len(self.seat_no) + 1, n + 1))
        self.win_hist = [[] for _ in range(n)]     # (frame, move number, win estimate) per neural decision
        device = settings["device"]
        for i, spec in enumerate(specs):
            if i == self.human:
                self.specs.append(HUMAN)
                self.ctrl.append(None)
                self.names.append("You")
                self.match.players[i].gravity = not self.untimed
            else:
                agent = make_agent(spec, store, device, game=kinds[i])
                if getattr(agent, "game", "puyo") != kinds[i]:
                    # a spec for the other game (e.g. after the seat's game changed): use that game's AI
                    agent = make_agent("", store, device, game=kinds[i])
                if kinds[i] == "tetris" and hasattr(agent, "set_opener"):
                    agent.set_opener(self._opener_choice(i))
                self.specs.append(spec)
                interval = ttiming.ai_input_interval if kinds[i] == "tetris" else timing.ai_input_interval
                self.ctrl.append(AIController(agent, i, interval=interval, kind=kinds[i]))
                self.names.append(agent.name)
        # 3, 2, 1 before a human game starts, so the player can get their hands on the keys
        self.countdown_total = COUNTDOWN_FRAMES if self.human is not None else 0
        self.countdown = self.countdown_total
        human_tetris = self.human is not None and kinds[self.human] == "tetris"
        if human_tetris:
            self.keys = HumanInput(ttiming.das, ttiming.arr)
            from .tetris.steer import TSteer
            self.auto = TSteer(interval=2)        # plays the hint for the human
        else:
            self.keys = HumanInput(settings["das_delay"], settings["das_repeat"])
            self.auto = Steer(interval=2)         # plays the hint for the human
        self.human_tetris = human_tetris
        self.auto_pending = False
        self.hint_agent = None
        self.hint_job = None
        self.undo_stack = deque(maxlen=60)
        self.paused = False
        self.stepping = False
        self._step_sig = None
        self.holding = False
        self.log = deque(maxlen=400)
        self.analysis = [None] * n
        self.trigger = [None] * n
        self.popups = [None] * n                  # popup dict (or legacy (text, frame)) per player
        self.shots = []                           # attacks in flight to a garbage tray (see SHOT_*)
        self.fx_now = 0.0                         # display clock of the shots, in frames
        self.tray_last = [(0, 0)] * n             # each tray as last drawn, and the change it is showing:
        self.tray_change = [None] * n             # (fx time, tray before) while its icons slide
        self.warn_since = [None] * n              # fx time a Puyo player's warning sign came up (a strong Tetris bar)
        self.finished = False
        self.result = ""
        self.replay_path = None
        self._user_game_recorded = False
        info = []
        for i in range(n):
            if i == self.human:
                info.append(dict(kind="human", name="You", game=kinds[i]))
            else:
                ag = self.ctrl[i].agent
                info.append(dict(kind=ag.kind, name=ag.name, bot_id=getattr(ag, "bot_id", None), game=kinds[i]))
        self.recorder = Recorder(self.match, info, mode=self.mode)

    def bot_seat(self):
        """Index of the first neural-bot player, preferring the human's opponent; None if there is none."""
        seats_ = [i for i, c in enumerate(self.ctrl) if c is not None and getattr(c.agent, "bot_id", None)]
        return seats_[0] if seats_ else None

    def moves_by(self, idx) -> int:
        return sum(1 for m in self.recorder.data["moves"] if m["p"] == idx)

    # ------------------------------------------------------------------ controls
    def press(self, action):
        if self.human is not None and not self.paused:
            self.keys.press(action)

    def release(self, action):
        self.keys.release(action)

    def reload_key_repeat(self):
        """The key repeat settings changed (Tetris players have their own, part of its timing)."""
        if not self.human_tetris:
            self.keys.delay, self.keys.repeat = self.s["das_delay"], max(1, self.s["das_repeat"])

    def toggle_pause(self):
        self.paused = not self.paused
        self.stepping = False
        self.keys.reset()

    def step(self):
        """While paused: run until the next phase change of any player."""
        if not self.paused:
            self.paused = True
        self.stepping = True
        self._step_sig = self._sig()

    def _sig(self):
        return tuple((p.phase, p.moves, p.chain) for p in self.match.players)

    def countdown_text(self):
        """('3' / '2' / '1' / 'GO!', progress 0..1 within that step) while it shows, else None."""
        return countdown_step(self.countdown, self.match.frame if self.countdown_total else GO_FRAMES)

    def hint_decision(self):
        return self.hint_job.decision if self.hint_job is not None else None

    def hint_spec(self):
        return self.s["t_hint_source"] if self.human_tetris else self.s["hint_source"]

    def _hint_source(self):
        if self.hint_agent is None:
            game = "tetris" if self.human_tetris else "puyo"
            ag = make_agent(self.hint_spec(), self.store, self.s["device"], game=game)
            if getattr(ag, "game", "puyo") != game:
                ag = make_agent("", self.store, self.s["device"], game=game)
            if game == "tetris" and hasattr(ag, "set_opener"):
                ag.set_opener(self._opener_choice(self.human))   # the hints follow the seat's opener
            self.hint_agent = ag
        return self.hint_agent

    def _opener_choice(self, idx) -> str:
        getter = getattr(self.s, "opener", None)
        return getter(self.seat_no[idx]) if getter is not None and idx is not None else ""

    def set_opener(self, idx, choice):
        """Change the opener a player's Tetris AI (or a human's hints) follows, from the next piece on."""
        c = self.ctrl[idx] if idx is not None and idx < len(self.ctrl) else None
        if c is not None and hasattr(c.agent, "set_opener"):
            c.agent.set_opener(choice)
        if idx == self.human and self.hint_agent is not None and hasattr(self.hint_agent, "set_opener"):
            self.hint_agent.set_opener(choice)
            if self.s["hints"]:
                self.start_hint()

    def start_hint(self):
        if self.human is None:
            return
        p = self.match.players[self.human]
        if p.phase != PH_FALL or p.piece is None:
            return
        if self.hint_job is not None:
            self.hint_job.cancel()
        self.hint_job = ThinkJob(self._hint_source(), self.match.observe(self.human),
                                 budget_ms=float(self.s["hint_seconds"]) * 1000.0, deep=True)

    def set_hints(self, on: bool):
        self.s["hints"] = bool(on)
        if on:
            self.start_hint()
        elif self.hint_job is not None and not self.auto_pending:
            self.hint_job.cancel()
            self.hint_job = None

    def set_level(self, idx, spec):
        """Change the difficulty of an AI player during the game, from its next piece on."""
        c = self.ctrl[idx]
        if c is None or idx >= len(self.specs):
            return
        old, new = c.agent, make_agent(spec, self.store, self.s["device"], game=self.kinds[idx])
        if self.kinds[idx] == "tetris":
            new.follow = old.follow                       # the opener it is building
        elif new.opener is not None and old.opener is not None:
            new.opener = old.opener
            new.weights[26:28] = old.weights[26:28]
        c.agent = new
        self.specs[idx] = spec
        self.names[idx] = new.name
        self.recorder.data["players"][idx]["name"] = new.name

    def set_hint_source(self, spec):
        self.s["t_hint_source" if self.human_tetris else "hint_source"] = spec
        self.hint_agent = None
        if self.s["hints"]:
            self.start_hint()

    def play_hint(self):
        """Let the AI's suggestion be played for the human with real inputs."""
        if self.human is None or self.match.over:
            return
        if self.hint_job is None:
            self.start_hint()
        self.auto_pending = True

    def set_untimed_ai_moves(self, moves_per_user_move: float):
        """Change how many moves the AI makes per user move in untimed mode."""
        self.untimed_ai_moves = max(0.0, float(moves_per_user_move))

    def set_untimed_pop_moves(self, val):
        """Change how many extra moves the AI gets per human Puyo pop, or 'full' for full speed while popping."""
        self.untimed_pop_moves = _parse_pop_moves(val)

    def _human_popping(self) -> bool:
        """True while the human is playing Puyo and their chain is popping/dropping in full-speed pop mode."""
        if not self.untimed or self.human is None or self.untimed_pop_moves != "full":
            return False
        hp = self.match.players[self.human]
        return hp.kind == "puyo" and hp.phase in (PH_POP, PH_DROP)

    def _ai_busy(self) -> bool:
        """In untimed mode, True while any AI opponent still has moves or animations/spawns to finish."""
        if not self.untimed:
            return False
        m = self.match
        for c in self.ctrl:
            if c is None:
                continue
            p = m.players[c.idx]
            if p.alive and (p.phase != PH_FALL or self._untimed_ai_budget >= 1.0 - 1e-9):
                return True
        return False

    def undo(self):
        """Go back to the start of the previous human turn (both boards are restored)."""
        if not self.undo_stack:
            return False
        if len(self.undo_stack) >= 2:
            self.undo_stack.pop()
        snap_match, snap_budget = self.undo_stack[-1]
        self.match = copy.deepcopy(snap_match)
        self._untimed_ai_budget = snap_budget
        self._was_ai_busy = False
        for c in self.ctrl:
            if c is not None:
                c.reset()
        self.auto.clear()
        self.auto_pending = False
        self.keys.reset()
        self.recorder.truncate(self.match.frame)
        self.win_hist = [[h for h in hist if h[0] <= self.match.frame] for hist in self.win_hist]
        self.finished = False
        self.result = ""
        self.popups = [None] * len(self.match.players)
        self.shots = []
        self.tray_change = [None] * len(self.match.players)
        self._log(-1, 1, "undo")
        self._refresh_trigger()
        if self.s["hints"]:
            self.start_hint()
        return True

    # ------------------------------------------------------------------ frame loop
    def update(self, frames: int):
        if self.paused and not self.stepping:
            return
        for _ in range(max(0, frames)):
            if not self.tick():
                break
            if self.stepping and self._sig() != self._step_sig:
                self.stepping = False
                break

    def tick(self) -> bool:
        m = self.match
        if m.over:
            return False
        if self.countdown > 0:
            self.countdown -= 1
            self.keys.queue.clear()              # taps during the countdown don't carry into the game
            return True
        self.holding = False
        human_popping = self._human_popping()
        ai_can_move = (not self.untimed) or human_popping or (self._untimed_ai_budget >= 1.0 - 1e-9)
        for c in self.ctrl:
            if c is None:
                continue
            p = m.players[c.idx]
            if self.untimed and not ai_can_move and p.phase == PH_FALL:
                # AI has finished its allotted move(s) for this user turn: hold it still at spawn
                p.gravity = False
                p.inp.clear()
                continue
            # an AI still thinking when its piece is about to be hemmed in keeps the piece hovering;
            # everything else (the human's side included) runs on, so the game never stutters
            hold = c.wants_hold(m)
            p.gravity = not hold
            self.holding = self.holding or hold
            c.update(m)
            if c.new_decision:
                c.new_decision = False
                self._on_decision(c.idx, c.decision)
        h = self.human
        if h is not None:
            p = m.players[h]
            manual = self.keys.apply(p.inp)
            if self.auto_pending and self.hint_job is not None and self.hint_job.decision is not None \
                    and p.phase == PH_FALL:
                d = self.hint_job.decision
                if self.human_tetris:
                    self.auto.set_target(d.move)
                else:
                    self.auto.set_target(d.x, d.rot)
                self.auto_pending = False
            if self.auto.target is not None:
                if manual or p.phase != PH_FALL:
                    self.auto.clear()
                else:
                    p.inp.clear()
                    self.auto.update(p)
            ai_busy = self._ai_busy()
            if self.untimed and self._was_ai_busy and not ai_busy and p.phase == PH_FALL:
                if self.undo_stack and self.undo_stack[-1][0].players[h].moves == p.moves:
                    self.undo_stack[-1] = (copy.deepcopy(m), self._untimed_ai_budget)
                if self.s["hints"] and not self.auto_pending and self.auto.target is None:
                    self.start_hint()
            self._was_ai_busy = ai_busy
            if self.untimed and not ai_busy and p.phase == PH_FALL and not (p.inp.down or p.inp.hard):
                # (falling blocks: soft drop still moves the piece; hard drop locks it)
                m.idle_inputs(h)                 # the clock stands still while the human thinks
                return True
        before = [sum(self.tray(i)) for i in range(len(m.players))]
        m.tick()
        self._events(before)
        return True

    # ------------------------------------------------------------------ garbage trays and shots
    def tray(self, i):
        """(garbage that can fall now, garbage still on its way) above player i: nuisance for a Puyo
        player, lines for a Tetris player. As in Puyo Puyo Tetris 2, what a Tetris opponent's combo charges
        is not in a Puyo player's tray (it shows on the Tetris attack bar) until the combo ends and it is sent."""
        pl = self.match.players[i]
        return int(pl.pending), int(pl.incoming)

    def tray_shown(self, i):
        """The tray as drawn: attacks still flying to it are not in it yet, offsets still flying to it
        have not taken anything away yet."""
        ready, inc = self.tray(i)
        for s in self.shots:
            if s["dst"] != i or self.fx_now - s["t0"] >= SHOT_LAND:
                continue
            d = s["delta"]
            if d > 0:
                k = min(inc, d)
                inc -= k
                ready = max(0, ready - (d - k))
            elif ready or not inc:
                ready -= d          # offsets take garbage that can fall first, then what is on its way
            else:
                inc -= d
        return ready, inc

    def tray_anim(self, i):
        """(progress 0..1, tray before) while player i's tray icons slide to a new total, else None."""
        ch = self.tray_change[i]
        if ch is None:
            return None
        k = (self.fx_now - ch[0]) / TRAY_SLIDE
        return (k, ch[1]) if k < 1.0 else None

    def advance_fx(self, frames: float):
        self.fx_now += frames
        if self.no_animations:
            self.popups = [p if p is None or self.fx_now - p["shown"] < STILL_POPUP else None for p in self.popups]
        if self.shots:
            self.shots = [s for s in self.shots if self.fx_now - s["t0"] < SHOT_END]
        from .tetris.rules import GAUGE_WARN
        for i, pl in enumerate(self.match.players):
            opp = self.match.opponent(pl)
            strong = (pl.kind == "puyo" and opp is not None and opp.kind == "tetris" and opp.gauge >= GAUGE_WARN
                      and not self.match.over)
            if not strong:
                self.warn_since[i] = None
            elif self.warn_since[i] is None:
                self.warn_since[i] = self.fx_now
        for i in range(len(self.match.players)):
            now = self.tray_shown(i)
            if now != self.tray_last[i]:
                if sum(now) != sum(self.tray_last[i]) and not self.no_animations:
                    self.tray_change[i] = (self.fx_now, self.tray_last[i])
                self.tray_last[i] = now

    def _shoot(self, src, dst, where, delta):
        self.shots.append({"src": src, "dst": dst, "col": where[0], "row": where[1], "delta": int(delta),
                           "t0": self.fx_now})

    # ------------------------------------------------------------------ bookkeeping
    def _log(self, player, level, text):
        self.log.append((self.match.frame, player, level, text))

    def _on_decision(self, idx, d):
        self.analysis[idx] = d
        if d.win is not None:
            self.win_hist[idx].append((self.match.frame, self.match.players[idx].moves, float(d.win)))
        if d.intent in ("fire", "kill", "counter", "survive", "harass", "fallback"):
            self._log(idx, 1, d.summary() + (f" - {d.note}" if d.note else ""))
        else:
            self._log(idx, 2, d.summary() + (f" - {d.note}" if d.note else ""))
        if d.candidates:
            self._log(idx, 3, "   candidates: " + ", ".join(f"{lab} ({val:,.2f})" if abs(val) < 10 else
                                                             f"{lab} ({val:,.0f})" for _, val, lab in d.candidates))

    def _refresh_trigger(self):
        colors = self.match.rules.colors
        for i, p in enumerate(self.match.players):
            if p.kind != "puyo":
                self.trigger[i] = None
                continue
            try:
                self.trigger[i] = find_trigger(p.board, colors)
            except Exception:
                self.trigger[i] = None

    def _events(self, before=None):
        m = self.match
        if not m.events:
            return
        events, m.events = m.events, []
        human_spawn = False
        sources = {}            # player -> (col, row) of its pop / cleared lines this frame
        dropped = {}            # player -> garbage that fell / rose on it this frame
        for frame, idx, kind, data in events:
            if kind == "lock":
                if self.untimed and self.human is not None:
                    if idx == self.human:
                        self._untimed_ai_budget += self.untimed_ai_moves
                    else:
                        self._untimed_ai_budget = max(0.0, self._untimed_ai_budget - 1.0)
                        if self._untimed_ai_budget < 1e-9:
                            self._untimed_ai_budget = 0.0
                c = self.ctrl[idx]
                if m.players[idx].kind == "tetris":
                    mv, obs = data
                    self.recorder.add_tetris(idx, obs, mv, c.decision if c is not None else None)
                else:
                    x, rot, obs = data
                    self.recorder.add(idx, obs, x, rot, c.decision if c is not None else None)
            elif kind == "clear":
                from .tetris.engine import describe_clear
                text = describe_clear(data)
                if data.get("lines"):
                    rows = getattr(m.players[idx], "clear_rows", None) or [0]
                    sources[idx] = (None, sum(rows) / len(rows))
                if data.get("lines") or data.get("spin"):
                    self.popups[idx] = {
                        "lines": int(data.get("lines", 0)),
                        "spin": int(data.get("spin", 0)),
                        "b2b": bool(data.get("b2b", False)),
                        "combo": int(data.get("combo", -1)),
                        "pc": bool(data.get("pc", False)),
                        "frame": frame,
                    }
                    lvl = 1 if (data.get("attack", 0) >= 2 or data.get("pc") or data.get("spin")) else 2
                    self._log(idx, lvl, text + (f": {data['attack']} line{'s' if data['attack'] != 1 else ''} "
                                                 "of attack" if data.get("attack") else ""))
            elif kind == "attack":
                if m.players[idx].kind == "tetris" and idx not in sources:
                    sources[idx] = ("gauge", 1.0)     # sent when its combo ends: from its gauge
                if m.players[idx].kind == "tetris" and len(m.players) == 2 and m.players[1 - idx].kind == "puyo":
                    self._log(idx, 1, f"attack sent: {data} nuisance")
            elif kind == "dead":
                if data:
                    self._log(idx, 1, f"topped out ({data})")
            elif kind == "chain":
                n, score = data
                # (without animations the chain is over by now: there is no popping group left to show it at)
                col, row, color = (None, None, None) if self.no_animations else \
                    _puyo_pop_origin(m.players[idx].board, m.players[idx].mark)
                sources[idx] = (col, row)
                self.popups[idx] = {
                    "text": f"{n}-chain!" if n > 1 else "1-chain",
                    "frame": frame,
                    "chain": n,
                    "col": col,
                    "row": row,
                    "color": color,
                }
                if self.untimed and idx == self.human and isinstance(self.untimed_pop_moves, (int, float)):
                    self._untimed_ai_budget += float(self.untimed_pop_moves)
            elif kind == "chain_end":
                n, score, sent = data
                self._log(idx, 1, f"{n}-chain finished: {score:,} pts, {sent} garbage generated")
            elif kind == "garbage":
                dropped[idx] = dropped.get(idx, 0) + int(data)
                unit = " line" + ("s" if data != 1 else "") if m.players[idx].kind == "tetris" else ""
                self._log(idx, 1, f"{data}{unit} garbage {'rises' if unit else 'falls'}")
            elif kind == "all_clear":
                self.popups[idx] = {"text": "ALL CLEAR", "frame": frame, "col": None, "row": None, "color": None}
                self._log(idx, 1, "all clear")
            elif kind == "spawn":
                try:
                    self.trigger[idx] = (find_trigger(m.players[idx].board, m.rules.colors)
                                         if m.players[idx].kind == "puyo" else None)
                except Exception:
                    self.trigger[idx] = None
                if idx == self.human:
                    human_spawn = True
            elif kind == "over":
                self._finish()
        if self.no_animations:
            for p in self.popups:
                if p is not None:
                    p.setdefault("shown", self.fx_now)
        elif sources and before is not None and len(m.players) == 2:
            after = [sum(self.tray(i)) for i in range(2)]
            for src, where in sources.items():
                opp = 1 - src
                sent = after[opp] - before[opp] + dropped.get(opp, 0)
                if sent > 0:
                    self._shoot(src, opp, where, sent)
                offset = before[src] - after[src] - dropped.get(src, 0)
                if offset > 0:
                    self._shoot(src, src, where, -offset)
        if human_spawn and not m.over:
            self.undo_stack.append((copy.deepcopy(m), self._untimed_ai_budget))
            self.auto.clear()
            if self.s["hints"] or self.auto_pending:
                self.start_hint()
            else:
                self.hint_job = None

    def _finish(self):
        m = self.match
        self.finished = True
        if len(m.players) == 1:
            p = m.players[0]
            if p.kind == "tetris":
                self.result = (f"Game over - {p.score:,} pts, {p.lines} lines, attack {sum(p.chains)}, "
                               f"best combo {p.max_chain}")
            else:
                self.result = f"Game over - {p.score:,} pts, best chain {p.max_chain}"
        elif m.winner == -1:
            self.result = "Draw"
        elif self.human is not None:
            self.result = "You win!" if m.winner == self.human else "You lose"
        else:
            self.result = f"{self.names[m.winner]} wins"
        self._log(-1, 1, self.result)
        from .gamestats import player_rows
        for i, p in enumerate(m.players):
            r = player_rows(p, m.frame)
            keys = ("Pieces", "Attack", "T-spins", "Tetrises", "Best combo") if p.kind == "tetris" else                 ("Pairs", "Chains (2+)", "Best chain", "Sent")
            self._log(i, 1, "game stats: " + ", ".join(f"{k.lower()} {r[k]}" for k in keys if k in r))
        self.recorder.finish(m)
        if self.s["save_replays"]:
            try:
                if self.replay_path is None:
                    self.replay_path = self.recorder.save(replays_dir())
                else:
                    from .replay import save_replay
                    save_replay(self.recorder.data, self.replay_path)
            except OSError as e:
                self._log(-1, 1, f"could not save replay: {e}")
        if (self.human is not None and len(m.players) == 2 and m.winner in (0, 1)
                and not self._user_game_recorded and self.store is not None):
            ag = self.ctrl[1 - self.human].agent
            bot_id = getattr(ag, "bot_id", None)
            if bot_id:
                self._user_game_recorded = True
                self.store.record_user_game(bot_id, bot_won=m.winner != self.human)

    def close(self):
        for c in self.ctrl:
            if c is not None:
                c.reset()
        if self.hint_job is not None:
            self.hint_job.cancel()
