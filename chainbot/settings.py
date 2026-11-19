"""User settings, persisted as JSON between sessions."""
from __future__ import annotations

import copy
import json

from .paths import data_dir
from .rules import Rules, Timing

# (action, label, default keys) - keys are Qt portable key names; up to two keys per action
CONTROLS = [
    ("left", "Move left", ["Left", "A"]),
    ("right", "Move right", ["Right", "D"]),
    ("down", "Soft drop", ["Down", "S"]),
    ("cw", "Rotate clockwise", ["Up", "X"]),
    ("ccw", "Rotate counter-clockwise", ["Z"]),
    ("hard", "Instant drop (when enabled)", ["Space"]),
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
PLAY_ACTIONS = ("left", "right", "down", "cw", "ccw", "hard")     # held / steering keys

HUMAN = "human"                       # seat choices besides an AI spec ("search:<preset>" / "bot:<id>")
NOBODY = "none"

DEFAULTS = {
    "p1": HUMAN,                      # player 1: "human", "none" or an AI spec
    "p2": "search:normal",            # player 2: the same choices
    "rules": Rules().to_dict(),
    "timing": Timing().to_dict(),
    "seed": "",                       # blank = random
    "speed": 1.0,                     # game speed multiplier
    "untimed": False,                 # no gravity for the human; the game waits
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
FALLBACK_AI = "search:normal"

# settings files from before the seat choices had a "mode"; (player 1, player 2) it stands for
_LEGACY_MODES = {"human_vs_ai": (HUMAN, None), "solo_human": (HUMAN, NOBODY), "solo_ai": (None, NOBODY),
                 "ai_vs_ai": (None, None)}


def seats(p1, p2) -> list:
    """The players of a game from the two seat choices. Empty seats are dropped; there is at most
    one human (one keyboard) and at least one player."""
    specs = [s for s in (p1, p2) if s and s != NOBODY]
    if not specs:
        specs = [HUMAN]
    if specs.count(HUMAN) > 1:
        specs[1] = FALLBACK_AI
    return specs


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

    def seed(self):
        s = str(self.d.get("seed", "")).strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            import zlib
            return zlib.crc32(s.encode("utf-8")) & 0x7FFFFFFF      # text seeds are stable across runs
