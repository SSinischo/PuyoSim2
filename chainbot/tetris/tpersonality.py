"""Falling-block (Tetris) AI personalities: a built-in Tetris AI level or style plus the player's own
settings for how it thinks, how fast it plays, what it builds and how it defends.

The same shape as chainbot.ai.personality (the AI Personalities page edits both). Saved in
data/tetris_personalities.json and chosen as players with "tcustom:<id>".
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field, replace

from ..paths import data_dir
from .search import PRESETS, SCALE, TPreset, TetrisSearchAI, WEIGHT_NAMES, weight_vector
from . import openers as topen

SPEC = "tcustom"
GAME = "tetris"
WATCH_SPEC = "tsearch:strong"


@dataclass(frozen=True)
class Param:
    key: str            # a TPreset field, or "w:<weight name>" for an evaluation weight
    label: str
    group: str
    kind: str           # "int", "float" or "bool"
    lo: float = 0.0
    hi: float = 1.0
    step: float = 1.0
    tip: str = ""
    suffix: str = ""
    options: tuple = ()     # kind "choice": ((value, label), ...)

    @property
    def weight(self) -> str | None:
        return self.key[2:] if self.key.startswith("w:") else None


COLUMNS = [("Thinking", "Speed and mistakes"), ("Attack",), ("Stacking", "Defence")]

PARAMS = [
    Param("width", "Search width", "Thinking", "int", 1, 400, 4,
          "How many boards it keeps at every step of its search. Wider is stronger and slower.", " boards"),
    Param("depth", "Pieces searched", "Thinking", "int", 1, 6, 1,
          "How many of the known pieces (current and queue) it plans with."),
    Param("futures", "Sampled futures", "Thinking", "int", 0, 24, 1,
          "Random continuations beyond the queue it averages (7-bag aware). More: better judgement of "
          "setups that need pieces it cannot see yet; slower."),
    Param("extend", "Pieces per future", "Thinking", "int", 1, 8, 1, "Pieces each sampled future adds."),
    Param("use_hold", "Use hold", "Thinking", "bool", tip="Consider the hold piece (swap) for every placement."),
    Param("think_ms", "Thinking time limit", "Thinking", "int", 20, 5000, 10,
          "Upper bound on thinking time per piece in a live game.", " ms"),
    Param("delay", "Reaction time", "Speed and mistakes", "int", 0, 120, 1,
          "Frames it waits before moving each new piece: its pace. 24 frames is about a top human's 1.5 "
          "pieces per second (measured on the PPT2 replay); 0 is as fast as the inputs allow.", " frames"),
    Param("noise", "Judgement noise", "Speed and mistakes", "float", 0, 600, 5,
          "Random error added to how it rates each placement. 0 = exact."),
    Param("blunder", "Blunder chance", "Speed and mistakes", "float", 0, 0.5, 0.01,
          "Chance per piece of taking one of its next-best placements instead of the best."),
    Param("w:attack", "Value of every line sent", "Attack", "float", 0, 300, 5,
          "Extra value per line of attack, on top of the clears below: higher makes it send early and often."),
    Param("w:tspin2", "T-spin double", "Attack", "float", 0, 1500, 10, "Reward for a T-spin double."),
    Param("w:tspin3", "T-spin triple", "Attack", "float", 0, 3000, 10, "Reward for a T-spin triple."),
    Param("w:tspin1", "T-spin single", "Attack", "float", 0, 800, 10, "Reward for a T-spin single."),
    Param("w:clear4", "Tetris (4 lines)", "Attack", "float", -200, 1500, 10, "Reward for a four-line clear."),
    Param("w:perfect_clear", "Perfect clear", "Attack", "float", 0, 10000, 100,
          "Reward for clearing the whole field (10 lines against Tetris, 6 gauge against Puyo)."),
    Param("w:b2b_clear", "Back-to-back clear", "Attack", "float", 0, 500, 5,
          "Reward for a Tetris or T-spin while back-to-back is active (+1 line)."),
    Param("w:back_to_back", "Keep back-to-back", "Attack", "float", 0, 300, 5,
          "Value of having back-to-back active on the field."),
    Param("w:combo_garbage", "Combo", "Attack", "float", 0, 800, 10,
          "Reward per line of combo bonus: high values make it chain clears (4-wide style)."),
    Param("w:combo_keep", "Combo momentum", "Attack", "float", 0, 400, 10,
          "Value at the search horizon for staying mid-combo with fuel left to keep clearing."),
    Param("w:wasted_t", "Wasted T", "Attack", "float", -500, 0, 5,
          "Penalty for placing a T without a T-spin that clears lines (a mini T-spin that clears nothing is "
          "wasted too)."),
    Param("w:softdrop_base", "Cost of a tuck or spin", "Speed and mistakes", "float", -300, 0, 5,
          "Time cost of a placement a hard drop cannot reach (soft drop, tuck under an overhang, spin)."),
    Param("w:softdrop", "Soft-drop cost per row", "Speed and mistakes", "float", -40, 0, 1,
          "Added per row the piece must be soft-dropped. Higher (more negative) keeps it hard-dropping."),
    Param("w:clear1", "Singles", "Attack", "float", -400, 200, 5,
          "Value of a plain single (negative: avoid wasting lines)."),
    Param("opener", "Opener", "Stacking", "choice",
          tip="Named openers it builds from the first bag on (boards from four.lol and the Hard Drop wiki): "
              "'Any' builds whichever the pieces suit.",
          options=(("off", "None"), ("all", "Any (whichever the bag suits)"))
          + tuple((n, f"{n} - {a}") for n, a in zip(topen.NAMES, topen.ABOUT))),
    Param("w:opener", "Opener strength", "Stacking", "float", 0, 1000, 10,
          "Value of each placement that keeps the field on one of the opener's boards."),
    Param("w:tslot2", "T-spin double setups", "Stacking", "float", 0, 800, 10,
          "Value of a T-spin double slot on the field while a T is coming."),
    Param("w:tslot3", "T-spin triple setups", "Stacking", "float", 0, 2000, 10,
          "Value of a T-spin triple twist on the field while a T is coming."),
    Param("w:tst_shape", "T-spin triple structures", "Stacking", "float", -100, 600, 10,
          "Value per line of a T-spin triple structure still being built, so it works towards one (negative: it "
          "builds them only by the way)."),
    Param("w:well_depth", "Tetris well depth", "Stacking", "float", 0, 200, 1,
          "Value per row of the well (a column kept open for an I piece)."),
    Param("w:wide_well", "Wide-well rows", "Stacking", "float", 0, 1000, 10,
          "Value per row of a wide well (4-wide combo stacking); set the width below."),
    Param("w:wide_target", "Wide-well target height", "Stacking", "int", 6, 20, 1,
          "How many rows tall it tries to stack the wide well before unleashing the combo."),
    Param("w:wide_width", "Wide-well width", "Stacking", "int", 0, 6, 1, "Columns of the wide well (0 = off)."),
    Param("w:wide_col", "Wide-well first column", "Stacking", "int", 0, 9, 1, "Leftmost column of the wide well."),
    Param("w:wide_inside", "Wide-well clutter", "Stacking", "float", -1000, 0, 10,
          "Penalty per cell inside the wide well beyond the 3-cell residual a combo starts from."),
    Param("w:bumpiness", "Flatness", "Stacking", "float", -100, 0, 1,
          "Penalty per row of difference between neighbouring columns."),
    Param("w:cavity", "Holes", "Stacking", "float", -600, 0, 5, "Penalty per covered hole."),
    Param("w:height", "Stack height", "Defence", "float", -200, 0, 1, "Penalty per row of stack height."),
    Param("w:jeopardy", "Danger awareness", "Defence", "float", -200, 0, 1,
          "Penalty for stack height plus incoming garbage near the top."),
    Param("w:garbage_cancel", "Cancel incoming garbage", "Defence", "float", 0, 400, 5,
          "Reward per incoming garbage line its clears cancel."),
]
PARAM_BY_KEY = {p.key: p for p in PARAMS}

TACTICS = """
<p>Competitive guides (four.lol, Hard Drop wiki, the Tetris FAQ) and Cold Clear's evaluation describe what
these settings trade:</p>
<ul>
<li><b>T-spins and back-to-back</b>: a T-spin double sends 4 lines (3 gauge against Puyo), a triple 6, and
keeping back-to-back adds a line to every Tetris or T-spin.</li>
<li><b>Tetrises</b>: a clean stack with one open well column, cleared four lines at a time.</li>
<li><b>4-wide combos</b>: four empty columns in the middle and combos of single clears; strong in Tetris versus
(combo 9+ sends 4-5 lines each), weaker against Puyo (smaller combo gauge).</li>
<li><b>Perfect clears</b>: 10 lines against Tetris; the PC opener succeeds about 85% of the time with an I
held.</li>
<li><b>Defence</b>: line clears cancel incoming garbage first (Tetris-vs-Tetris values even against Puyo).</li>
</ul>
"""


@dataclass
class Personality:
    id: str
    name: str
    base: str = "strong"
    about: str = ""
    values: dict = field(default_factory=dict)
    builtin: bool = False

    def base_preset(self) -> TPreset:
        return SCALE.find(self.base) or PRESETS["strong"]

    def value(self, key):
        if key in self.values:
            return self.values[key]
        return default_value(self.base, key)

    def preset(self) -> TPreset:
        p = self.base_preset()
        kw = {}
        for k, v in self.values.items():
            prm = PARAM_BY_KEY.get(k)
            if prm is None or prm.weight is not None or prm.kind == "choice":
                continue
            kw[k] = bool(v) if prm.kind == "bool" else (int(round(v)) if prm.kind == "int" else float(v))
        # a setting the user chose holds for every move
        kw["dither"] = tuple(d for d in p.dither if d[0] not in kw)
        return replace(p, key=f"{SPEC}:{self.id}", label=self.name, about=self.about or p.about, **kw)

    def weights(self) -> dict:
        out = {}
        for k, v in self.values.items():
            prm = PARAM_BY_KEY.get(k)
            if prm is not None and prm.weight is not None:
                out[prm.weight] = float(v)
        if "opener" in self.values:
            v = self.values["opener"]
            if v == "off":
                out["opener"] = 0.0
            else:
                out["opener_set"] = 0.0 if v == "all" else topen.set_mask([v])
                if float(out.get("opener", default_value(self.base, "w:opener"))) <= 0:
                    out["opener"] = OPENER_DEFAULT
        return out

    def agent(self, seed=None) -> TetrisSearchAI:
        ag = TetrisSearchAI(self.preset(), seed=seed, weights=self.weights())
        ag.name = f"Custom Tetris AI ({self.name})"
        if "opener" in self.values:
            # the opening book follows the same choice: none, any opener the bag suits, or one opener every game
            from . import openbook
            v = self.values["opener"]
            f = ag.follow
            if v == "off":
                f.base_mode = "off"
            elif v == "all":
                f.base_mode, f.base_names = (f.base_mode if f.base_mode != "off" else "suited"), None
            else:
                f.base_mode, f.base_names = "always", (v,)
            f.set_choice(openbook.AUTO)
        return ag

    def to_dict(self):
        return dict(id=self.id, name=self.name, base=self.base, about=self.about, values=dict(self.values))

    @classmethod
    def from_dict(cls, d):
        vals = {k: v for k, v in dict(d.get("values") or {}).items() if k in PARAM_BY_KEY}
        return cls(id=str(d["id"]), name=str(d.get("name") or "Unnamed"), base=str(d.get("base") or "strong"),
                   about=str(d.get("about") or ""), values=vals)


OPENER_DEFAULT = 150.0      # opener strength when a personality turns openers on over a level without them


def default_value(base, key):
    prm = PARAM_BY_KEY[key]
    p = SCALE.find(base) or PRESETS["strong"]
    if key == "opener":
        w = weight_vector(p.weights, p.style, p.tuned)
        if w[WEIGHT_NAMES.index("opener")] <= 0:
            return "off"
        m = int(w[WEIGHT_NAMES.index("opener_set")])
        ks = [k for k in range(len(topen.NAMES)) if (m >> k) & 1]
        return "all" if m == 0 else (topen.NAMES[ks[0]] if len(ks) == 1 else "all")
    if prm.weight is not None:
        w = weight_vector(p.weights, p.style, p.tuned)
        v = float(w[WEIGHT_NAMES.index(prm.weight)])
        return 16.0 if prm.weight == "wide_target" and v <= 0 else v     # (the search reads 0 as 16)
    return getattr(p, key)


BUILTINS = [
    Personality("tbuiltin-spin", "Spin Doctor", "tspin",
                "Lives for T-spin triples: values TST setups above everything and keeps back-to-back.",
                {"w:tslot3": 1500, "w:tspin3": 2400, "w:tst_shape": 300, "w:b2b_clear": 350}, builtin=True),
    Personality("tbuiltin-tetris", "Tetris Purist", "tetris",
                "Clean stack, one well on the side, nothing but Tetrises.",
                {"w:tspin2": 0, "w:tspin1": 0, "w:clear4": 900, "w:clear1": -300}, builtin=True),
    Personality("tbuiltin-combo", "Combo King", "fourwide",
                "Keeps a 4-wide well in the middle and chains combos down it.",
                {"w:combo_garbage": 750, "w:combo_keep": 260, "w:wide_well": 900, "w:wide_target": 20},
                builtin=True),
    Personality("tbuiltin-pc", "Perfect-Clear Hunter", "pc",
                "Keeps the field very low and looks for perfect clears at every chance.",
                {"w:perfect_clear": 9000}, builtin=True),
    Personality("tbuiltin-turtle", "Turtle", "defensive",
                "Low stack, cancels everything that comes in, attacks only with what clearing gives it.",
                {"w:garbage_cancel": 220, "w:jeopardy": -90}, builtin=True),
    Personality("tbuiltin-speed", "Speed Demon", "hard",
                "Plays as fast as its inputs allow and sends on every chance; slips now and then.",
                {"delay": 0, "w:attack": 90, "blunder": 0.02}, builtin=True),
    Personality("tbuiltin-casual", "Casual", "normal",
                "A relaxed pace with no T-spins and the occasional mistake.",
                {"delay": 45, "w:tslot2": 0, "w:tslot3": 0, "w:tspin1": 0, "w:tspin2": 0, "w:tspin3": 0,
                 "w:wasted_t": 0, "noise": 60.0}, builtin=True),
]


def store_path():
    return data_dir() / "tetris_personalities.json"


def load_all(path=None) -> list:
    out = list(BUILTINS)
    try:
        with open(path or store_path(), "r", encoding="utf-8") as f:
            raw = json.load(f)
        for d in raw if isinstance(raw, list) else []:
            try:
                p = Personality.from_dict(d)
            except (KeyError, TypeError, ValueError):
                continue
            if not p.id.startswith("tbuiltin-"):
                out.append(p)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        pass
    return out


def save_user(personalities, path=None):
    path = path or store_path()
    data = [p.to_dict() for p in personalities if not p.builtin]
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def find(pid, path=None):
    return next((p for p in load_all(path) if p.id == pid), None)


def new_id() -> str:
    return uuid.uuid4().hex[:8]
