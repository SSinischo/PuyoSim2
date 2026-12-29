"""User settings, persisted as JSON between sessions."""
from __future__ import annotations

import copy
import json

from .paths import data_dir
from .rules import Rules, Timing
from .tetris.rules import TetrisRules, TetrisTiming

# (action, label, default keys) - keys are Qt portable key names; up to two keys per action
CONTROLS = [
    ("left", "Move left", ["A"]),
    ("right", "Move right", ["D"]),
    ("down", "Soft drop", ["S", "Down"]),
    ("cw", "Rotate clockwise", ["Right", "X"]),
    ("ccw", "Rotate counter-clockwise", ["Left", "Z"]),
    ("hard", "Instant drop (falling blocks; Puyo when enabled)", ["W", "Space"]),
    ("hold", "Hold piece (falling blocks)", ["Shift", "C"]),
    ("hint", "Play the suggested move", ["Return", "Tab"]),
    ("toggle_hints", "Hints on/off", ["H"]),
    ("toggle_plan", "Plan preview on/off", ["G"]),
    ("toggle_trigger", "Chain trigger view on/off", ["T"]),
    ("pause", "Pause / resume", ["P", "Esc"]),
    ("step", "Step (while paused)", ["N"]),
    ("undo", "Undo", ["Backspace", "U"]),
    ("new_game", "New game", ["F2", "R"]),
    ("faster", "Game speed up", ["+", "="]),
    ("slower", "Game speed down", ["-", "_"]),
    ("untimed", "Untimed mode (next game)", ["M"]),
    ("log_detail", "Cycle log detail", ["L"]),
    ("help", "Open this controls window", ["F1"]),
]
CONTROL_SLOTS = 2
PLAY_ACTIONS = ("left", "right", "down", "cw", "ccw", "hard", "hold")     # held / steering keys

HUMAN = "human"                       # seat choices besides an AI spec ("search:<preset>" / "bot:<id>")
NOBODY = "none"
GAMES = ("puyo", "tetris")            # what a seat plays: chain puzzle (Puyo) or falling blocks (Tetris)
GAME_LABELS = {"puyo": "Puyo", "tetris": "Tetris"}

DEFAULTS = {
    "p1": HUMAN,                      # player 1: "human", "none" or an AI spec
    "p2": "search:normal",            # player 2: the same choices
    "p1_game": "puyo",                # what each seat plays: "puyo" or "tetris"
    "p2_game": "puyo",
    "p1_opener": "",                  # Tetris opener each seat's AI (or a human seat's hints) follows:
    "p2_opener": "",                  # "" its own choice, "none", "any" or an opener name (tetris/openbook.py)
    "trules": TetrisRules().to_dict(),
    "ttiming": TetrisTiming().to_dict(),
    "t_hint_source": "tsearch:strong",  # hints for a human playing falling blocks
    "rules": Rules().to_dict(),
    "timing": Timing().to_dict(),
    "no_animations": False,           # pops, clears, falls and the next piece take no time (see game_timing)
    "seed": "",                       # blank = random
    "speed": 1.0,                     # game speed multiplier
    "untimed": False,                 # no gravity for the human; the game waits
    "untimed_ai_moves": 1.0,          # AI moves per user move in untimed mode (1.0 = 1:1, 2.0 = 1:2)
    "untimed_pop_moves": 0.0,         # extra AI moves per human Puyo pop, or "full" for full speed while popping
    "hints": True,
    "hint_source": "search:strong",
    "hint_plan": True,                # preview the following placements too
    "hint_seconds": 4.0,              # how long a hint may keep improving
    "trigger_view": True,
    "log_detail": 2,                  # 0 off, 1 key events, 2 every AI decision, 3 with candidates
    "save_replays": True,
    "das_delay": 8,                   # frames before a held left/right repeats (Tsu: 8, then every 2)
    "das_repeat": 2,
    "controls": {a: list(keys) for a, _, keys in CONTROLS},
    "device": "auto",                 # auto / cpu for neural bots during play
    "window": [1280, 820],
    "resume_training": [],            # bots whose training was running when the app closed
}

SPEEDS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0]
# (ai_moves_per_user_move, short "you:AI" tag, label) for untimed play
UNTIMED_RATIOS = [
    (0.25, "4:1", "4:1  (1 AI / 4 moves)"),
    (0.5,  "2:1", "2:1  (1 AI / 2 moves)"),
    (1.0,  "1:1", "1:1  (1 AI / move)"),
    (1.5,  "2:3", "2:3  (3 AI / 2 moves)"),
    (2.0,  "1:2", "1:2  (2 AI / move)"),
    (3.0,  "1:3", "1:3  (3 AI / move)"),
    (4.0,  "1:4", "1:4  (4 AI / move)"),
]
# (value, label) — AI moves allowed while the human's puyos are popping in untimed mode
UNTIMED_POP_MODES = [
    (0.0,    "None (0 / pop)"),
    (0.5,    "0.5 / pop"),
    (1.0,    "1 / pop"),
    (1.5,    "1.5 / pop"),
    (2.0,    "2 / pop"),
    (3.0,    "3 / pop"),
    ("full", "Full speed while popping"),
]
FALLBACK_AI = "search:normal"
FALLBACK_TETRIS_AI = "tsearch:normal"


def untimed_ratio_tag(val: float) -> str:
    """Short 'you:AI' tag for an untimed AI-moves-per-user-move value, e.g. 1.0 -> '1:1', 2.0 -> '1:2'."""
    for v, tag, _ in UNTIMED_RATIOS:
        if abs(float(val) - v) < 1e-6:
            return tag
    return f"1:{float(val):g}"


def spec_game(spec: str, store=None) -> str | None:
    """Which game an AI spec plays ("puyo" / "tetris"); None for human / empty seats."""
    kind, _, arg = (spec or "").partition(":")
    if kind in ("tsearch", "tcustom"):
        return "tetris"
    if kind == "bot":
        meta = store.load_meta(arg) if store is not None else None
        return (meta or {}).get("game", "puyo")
    if kind in ("search", "custom"):
        return "puyo"
    return None


def fallback_ai(game: str) -> str:
    return FALLBACK_TETRIS_AI if game == "tetris" else FALLBACK_AI

# settings files from before the seat choices had a "mode"; (player 1, player 2) it stands for
_LEGACY_MODES = {"human_vs_ai": (HUMAN, None), "solo_human": (HUMAN, NOBODY), "solo_ai": (None, NOBODY),
                 "ai_vs_ai": (None, None)}


def seats(p1, p2) -> list:
    """The players of a game from the two seat choices. Empty seats are dropped; there is at most
    one human (one keyboard) and at least one player."""
    return [sp for sp, _ in seat_games(p1, p2)]


def seat_games(p1, p2, g1="puyo", g2="puyo") -> list:
    """[(spec, game)] of the players of a game; empty seats dropped, at most one human."""
    out = [(s, g if g in GAMES else "puyo") for s, g in ((p1, g1), (p2, g2)) if s and s != NOBODY]
    if not out:
        out = [(HUMAN, g1 if g1 in GAMES else "puyo")]
    if [sp for sp, _ in out].count(HUMAN) > 1:
        out[1] = (fallback_ai(out[1][1]), out[1][1])
    return out


def fix_seats(p1, p2, changed):
    """Seat choices after the user set seat `changed` (1 or 2): two humans or two empty seats are
    not playable, so the other seat gives way. Returns (p1, p2)."""
    mine, other = (p1, p2) if changed == 1 else (p2, p1)
    if mine == HUMAN and other == HUMAN:
        other = FALLBACK_AI
    elif mine == NOBODY and other == NOBODY:
        other = HUMAN
    return (mine, other) if changed == 1 else (other, mine)


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v)
        elif k in out:
            out[k] = v
    return out


class Settings:
    def __init__(self, path=None):
        self.path = path or (data_dir() / "settings.json")
        self.d = copy.deepcopy(DEFAULTS)
        self.load()

    def load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and "mode" in raw:
                a, b = _LEGACY_MODES.get(raw.pop("mode"), (None, None))
                if a:
                    raw["p1"] = a
                if b:
                    raw["p2"] = b
            self.d = _merge(DEFAULTS, raw)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            self.d = copy.deepcopy(DEFAULTS)

    def save(self):
        try:
            tmp = str(self.path) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.d, f, indent=1)
            import os
            os.replace(tmp, self.path)
        except OSError:
            pass

    def __getitem__(self, k):
        return self.d[k]

    def __setitem__(self, k, v):
        self.d[k] = v

    def rules(self) -> Rules:
        return Rules.from_dict(self.d["rules"])

    def timing(self) -> Timing:
        return Timing.from_dict(self.d["timing"])

    def trules(self) -> TetrisRules:
        return TetrisRules.from_dict(self.d["trules"])

    def ttiming(self) -> TetrisTiming:
        return TetrisTiming.from_dict(self.d["ttiming"])

    def game_timing(self) -> tuple:
        """(Puyo timing, Tetris timing) a game is played with: the saved ones, without their animations if those are
        off. timing() and ttiming() are what the user set and what is saved."""
        t, tt = self.timing(), self.ttiming()
        return (t.without_animations(), tt.without_animations()) if self.d["no_animations"] else (t, tt)

    def game(self, seat: int) -> str:
        g = self.d.get(f"p{seat}_game", "puyo")
        return g if g in GAMES else "puyo"

    def seat_games(self) -> list:
        return seat_games(self.d["p1"], self.d["p2"], self.game(1), self.game(2))

    def opener(self, seat: int) -> str:
        """The Tetris opener choice of a seat (see tetris/openbook.Follow.set_choice)."""
        return str(self.d.get(f"p{seat}_opener", "") or "")

    def seed(self):
        s = str(self.d.get("seed", "")).strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            import zlib
            return zlib.crc32(s.encode("utf-8")) & 0x7FFFFFFF      # text seeds are stable across runs
