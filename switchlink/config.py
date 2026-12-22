"""Settings of the console link, stored in data/switch/config.json.

Everything a set-up needs lives here: where frames come from, where the screen is in the camera
image, where the boards are on the screen, what the colours look like, how to reach the
controller, and how the bot should behave.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from chainbot.paths import data_dir

# Colour prototypes are BGR as they appear in a rectified frame. kind: 0 empty, 1-5 a blob colour,
# 6 garbage. Several prototypes may share a kind (different backgrounds, lighting).
DEFAULT_PROTOTYPES = [
    {"name": "empty", "kind": 0, "bgr": [26, 22, 20]},
    {"name": "red", "kind": 1, "bgr": [60, 60, 230]},
    {"name": "green", "kind": 2, "bgr": [80, 200, 80]},
    {"name": "blue", "kind": 3, "bgr": [230, 120, 50]},
    {"name": "yellow", "kind": 4, "bgr": [40, 210, 240]},
    {"name": "purple", "kind": 5, "bgr": [200, 70, 170]},
    {"name": "garbage", "kind": 6, "bgr": [170, 170, 170]},
]

DEFAULTS = {
    "capture": {
        "kind": "sim",            # sim | camera | video
        "device": 0,              # camera / capture-card index
        "backend": "any",         # any | dshow | msmf   (Windows capture API; try another if one fails)
        "path": "",               # video file for kind=video
        "width": 1280,
        "height": 720,
        "fps": 60,
        "loop_video": True,
    },
    "screen": {
        # corners of the console screen in the raw frame, normalised 0-1: TL, TR, BR, BL.
        # A capture card shows the whole screen, so the default is the whole frame.
        "corners": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    },
    "layout": "sim",              # name of a file in switchlink/layouts, or an inline dict
    "colors": {
        "prototypes": DEFAULT_PROTOTYPES,
        "lightness_weight": 0.3,  # how much brightness counts against hue when matching
        "max_distance": 60.0,     # further than this from every prototype = unknown
    },
    "tracker": {
        "stable_frames": 2,       # identical readings needed before a cell / the queue is believed
        "min_turn_s": 0.30,       # no two spawns closer than this
        "spawn_lookback_s": 0.10, # the board is taken from this long before a spawn is noticed
        "reacquire_s": 2.0,       # queue unreadable this long, then readable again = a new match
        "chain_confirm_frames": 3,  # opponent board must stay poppable this long to count as a chain
        "link_frames": 82,        # frames one chain link takes on the console (for the garbage ETA): 82 measured
                                  # in Puyo Puyo Tetris 2 footage; the simulated console plays at Tsu's pace, 65
        "eta_margin_frames": 30,  # assume their chain ends this much sooner: we see it start late
        "target_points": 70,      # points per garbage at the start of a match
        "margin_time_s": 96,      # from then on they shrink every 16 s (0 = never)
        "colors": 4,              # colours in play
        "opponent": True,         # False for a solo mode
        "fever_garbage": False,   # True if the console uses Fever garbage (held back while you keep popping)
    },
    "controller": {
        "kind": "null",           # null | serial | tcp | sim
        "port": "COM5",
        "baud": 115200,
        "host": "192.168.1.50",
        "tcp_port": 8900,
        "keepalive_ms": 100,
        # what the game calls each action. Check with tools.pad before trusting it.
        "map": {"left": "DPAD_LEFT", "right": "DPAD_RIGHT", "down": "DPAD_DOWN", "cw": "A", "ccw": "B"},
    },
    "inputs": {
        "tap_ms": 50,             # how long a button is held for one tap
        "gap_ms": 34,             # pause between taps on the same channel
        "parallel": True,         # rotate and move at the same time when the order cannot matter
        "soft_drop": True,        # hold down once the piece is in place
        "drop_timeout_ms": 2500,  # give up holding down after this long
        "start_delay_ms": 0,      # wait after a spawn before the first tap
        # model of the console's timing, used to tell whether a placement can still be reached
        "fall_ms_per_row": 267,   # time the pair takes to drop one row by itself
        "lock_ms": 533,           # time a resting pair can still be moved
        "latency_ms": 80,         # from something happening on the console to our press arriving
        "soft_ms_per_row": 34,    # time per row while down is held
        "drop_extra_ms": 80,      # down is held this much longer than the fall should take
    },
    "bot": {
        "spec": "search:strong",  # any ChainBot player: search:<preset> or bot:<id>
        "mode": "watch",          # watch | advise | play
        "side": 0,                # which board is ours: 0 left, 1 right
        "think_ms": 250,          # thinking budget per move
    },
    "ui": {"show_grid": True, "window": [1380, 860]},
}


def _merge(base, extra):
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("map",):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def config_path(base: Path | None = None) -> Path:
    d = (base or data_dir()) / "switch"
    d.mkdir(parents=True, exist_ok=True)
    return d / "config.json"


class Config:
    """Nested dict with defaults. ``cfg["capture"]["device"]``; ``save()`` writes only to data/."""

    def __init__(self, data: dict | None = None, path: Path | None = None):
        self.path = path
        self.data = _merge(DEFAULTS, data or {})

    @classmethod
    def load(cls, path: Path | None = None):
        path = path or config_path()
        data = {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        return cls(data, path)

    def save(self):
        if self.path is None:
            self.path = config_path()
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=1)
        tmp.replace(self.path)

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value
