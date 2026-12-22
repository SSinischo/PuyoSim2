"""AI personalities: a search-AI preset plus the player's own settings for its tactics and style.

A personality starts from a built-in preset (how hard it thinks) and overrides any of the settings
in PARAMS: when it fires, which tactics it uses (harassment, early crush, follow-up attacks, all
clears, absorbing small attacks) and how it builds (GTR, stairs, flat or tall, long thin chains or
powered links). The tactics come from player guides (Puyo Nexus, Puyo Camp): see TACTICS.

Personalities are saved in data/personalities.json and chosen as players with "custom:<id>".
"""
from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field, replace

from ..paths import data_dir
from .forms import OPENERS, OPENER_NAMES
from .search import PRESETS, SCALE, Preset, SearchAI

SPEC = "custom"                 # player spec prefix ("custom:<id>")
GAME = "puyo"
WATCH_SPEC = "search:strong"    # the opponent of "Watch vs Strong"


@dataclass(frozen=True)
class Param:
    key: str            # a Preset field, or "w<index>" for an evaluation weight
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
    def weight(self) -> int | None:
        return int(self.key[1:]) if re.fullmatch(r"w\d+", self.key) else None


COLUMNS = [("Thinking", "Mistakes", "When to fire"), ("Attack", "All clear", "Defence"), ("Building style",)]

def _nn_bot_options():
    opts = [("", "None")]
    try:
        from ..nn.store import BotStore
        for meta in BotStore().list():
            if meta.get("arch", {}).get("game") == "tetris":
                continue
            if int(meta.get("best", 0)) > 0:
                opts.append((meta["id"], f"{meta['name']} (v{meta['best']})"))
    except Exception:
        pass
    return tuple(opts)


PARAMS = [
    # -- thinking: the search budget
    Param("width", "Search width", "Thinking", "int", 2, 400, 2,
          "How many boards it keeps at every step of its search. Wider is stronger and slower.", " boards"),
    Param("depth", "Search depth", "Thinking", "int", 1, 16, 1,
          "How many placements ahead it searches, into random pairs beyond the three it can see.", " moves"),
    Param("futures", "Sampled futures", "Thinking", "int", 0, 20, 1,
          "How many random continuations of the queue it averages. More: steadier judgement of what a "
          "chain will grow into, and of whether its trigger colour will come."),
    Param("think_ms", "Thinking time limit", "Thinking", "int", 20, 5000, 10,
          "Upper bound on its thinking time per placement in a live game.", " ms"),
    Param("lookahead", "Visible pairs used", "Thinking", "int", 1, 3, 1,
          "How many of the three visible pairs it takes into account."),
    Param("nn_bot", "NN evaluator", "Thinking", "choice",
          tip="Optional trained Puyo neural bot used as a hybrid value/leaf evaluator alongside beam search.",
          options=_nn_bot_options()),
    Param("nn_weight", "NN guidance weight", "Thinking", "float", 0, 5000, 100,
          "Evaluation points per unit of NN value guidance added to building moves. 0 = off.", " pts"),
    # -- mistakes: weaker, more human play
    Param("noise", "Judgement noise", "Mistakes", "float", 0, 3000, 50,
          "Random error added to how it rates each move, in points. 0 = exact.", " pts"),
    Param("blunder", "Blunder chance", "Mistakes", "float", 0, 0.5, 0.01,
          "Chance per placement of an outright careless move."),
    # -- when to fire the main chain
    Param("fire_score", "Fire at", "When to fire", "int", 0, 200000, 500,
          "Fire as soon as a chain worth this many points is ready. 0 = judge by whether the chain can "
          "still grow (the patient styles).", " pts"),
    Param("grow_ratio", "Patience", "When to fire", "float", 1.0, 2.0, 0.01,
          "With 'Fire at' 0: keep building while the chain it expects to reach is this many times the "
          "one ready now. Higher waits longer for bigger chains."),
    Param("crowd", "Crowded at", "When to fire", "int", 24, 72, 1,
          "Fire when this many blobs are on the field (72 = full).", " blobs"),
    Param("verify", "Check their answer first", "When to fire", "bool",
          tip="Before firing first, search what the opponent can build while the chain resolves, and fire "
              "only if that still leaves them buried or well behind."),
    Param("kill", "Go for kills", "When to fire", "bool",
          tip="Fire as soon as a chain would bury the opponent even after their best answer."),
    # -- attack tactics
    Param("harass", "Harassment", "Attack", "float", 0, 1, 0.05,
          "How eagerly it sends quick small chains (pokes) that do not spend its main chain. Guides: small "
          "attacks at the opponent's weak moment (their transition, off-colours near the top) slow them "
          "down or force them to fire early."),
    Param("harass_min", "Smallest harassment", "Attack", "int", 1, 60, 1,
          "Smallest attack worth sending as harassment (6 = one row).", " garbage"),
    Param("harass_max_chain", "Longest harassment chain", "Attack", "int", 2, 7, 1,
          "Longest chain it still treats as harassment rather than its main chain."),
    Param("crush_moves", "Early crush window", "Attack", "int", 0, 80, 1,
          "Early crush (tsubushi): during its first N placements, fire a quick chain the opponent cannot "
          "answer yet, before their main chain exists. 0 = off.", " moves"),
    Param("crush_garbage", "Early crush size", "Attack", "int", 1, 72, 1,
          "Smallest early-crush attack.", " garbage"),
    Param("followup", "Follow-up attacks", "Attack", "bool",
          tip="Follow-up (oiuchi): count the garbage already on its way to the opponent, fire again to "
              "finish them while they are buried, and keep a buried opponent down with small chains."),
    # -- all clears
    Param("all_clear_value", "All-clear bonus", "All clear", "int", 0, 60000, 500,
          "Extra value it gives a line that clears the whole field, in points. Under Tsu rules an all "
          "clear adds 30 garbage (2,100 points) to the next chain; set this high to make it hunt for all "
          "clears, especially in the opening.", " pts"),
    Param("ac_caution", "Respect their all clear", "All clear", "float", 0, 1, 0.05,
          "When the opponent has an all-clear bonus waiting, their next chain sends 30 extra garbage: "
          "stay ready to answer it (guides build counters for this). 0 = ignore, 1 = full weight."),
    # -- defence
    Param("counter", "Counter attacks", "Defence", "bool",
          tip="Answer incoming garbage with a chain that offsets it (and sends the rest back)."),
    Param("absorb_rows", "Absorb small attacks", "Defence", "int", 0, 5, 1,
          "Take incoming garbage up to this many rows instead of spending a chain on it, as long as the "
          "spawn column stays low (guides: build upwards to absorb).", " rows"),
    Param("garbage_sim", "See garbage landing", "Defence", "bool",
          tip="Let the incoming garbage fall on the boards it searches when it is due, so it sees when "
              "waiting gets its chain buried."),
    Param("risk_aversion", "Risk aversion", "Defence", "float", -1, 1, 0.05,
          "0 = pure average across sampled futures (risk-neutral). Positive blends in the worst third "
          "of futures (cautious, prefers reliable lines). Negative blends in the best third "
          "(risk-seeking, chases big upside chains that depend on lucky unseen pairs)."),
    Param("tetris_defence", "Against Tetris: build vertically", "Defence", "bool",
          tip="Against a Tetris player (faster, many small attacks): build towers up the sides with the "
              "edges higher than the centre, keep the spawn column well clear and see the garbage landing. "
              "Building-style values you changed yourself are kept."),
    # -- openers (Puyo Nexus forms, see forms.OPENERS)
    Param("opener", "Opener", "Building style", "choice",
          tip="A named form it builds in the opening: GTR family, Yayoi, Meri, Fron, LLR, L-shaped base and "
              "more (boards from the Puyo Nexus wiki). 'Random' picks one of them every game.",
          options=(("", "None"), ("random", "Random from the repertoire"))
          + tuple((n, f"{n} - {about}") for n, _, about in OPENERS)),
    Param("opener_value", "Opener strength", "Building style", "float", 0, 2000, 50,
          "How much each right cell of the opener is worth while the field is young (it fades out by "
          "36 blobs). At 1000 most games finish the form; at 150 few do. Above that it costs strength."),
    # -- building style: evaluation weights
    Param("w2", "Chain length value", "Building style", "float", 0, 600, 10,
          "Points per link of its potential chain: higher favours longer chains over bigger single links."),
    Param("w24", "Link efficiency", "Building style", "float", -300, 600, 10,
          "Positive: penalise links that pop more than four blobs (long, thin, efficient chains). "
          "Negative: favour powered links (5-6 blobs, double colours), which send more garbage per link "
          "and resolve faster."),
    Param("w13", "GTR preference", "Building style", "float", 0, 200, 5,
          "Reward for progress towards a GTR in a bottom corner."),
    Param("w19", "Stairs / sandwich preference", "Building style", "float", 0, 100, 5,
          "Reward for stairs and sandwich patterns."),
    Param("w4", "Flatness", "Building style", "float", 0, 80, 0.5,
          "Penalty per row of difference between neighbouring columns: high keeps the field flat. From Hard "
          "up, 'Bowl shape' does most of this."),
    Param("w34", "Bowl shape", "Building style", "float", 0, 100, 1,
          "Penalty per row the columns stray from a shallow bowl (edges a little above the centre). "
          "0 allows towers. Levels below Hard do not use it."),
    Param("w33", "Second trigger", "Building style", "float", 0, 1, 0.05,
          "Values a second, separate chain that another colour would fire, next to the main one: something "
          "to harass with. Above about 0.4 its main chain suffers."),
    Param("w8", "Deep wells", "Building style", "float", 0, 400, 5,
          "Penalty for a column more than two rows below both neighbours."),
    Param("w7", "Tall columns", "Building style", "float", 0, 600, 10,
          "Penalty per row any column rises above 10."),
    Param("w9", "Edges higher", "Building style", "float", -30, 60, 1,
          "Reward for the outer columns standing higher than the centre (the usual valley shape)."),
    Param("w6", "Garbage on the field", "Building style", "float", 0, 200, 5,
          "Penalty per garbage blob on its field: higher makes it dig garbage out sooner."),
]
PARAM_BY_KEY = {p.key: p for p in PARAMS}

# Where the tactics come from, for the help text.
TACTICS = """
<p>Player guides (Puyo Nexus: <i>Basics of Observation, Harassment and Strategy</i>, <i>Garbage Management:
Digging and Counters</i>, <i>Special Maneuvers and Mechanics</i>; Puyo Camp: <i>An Introduction to Competitive
Puyo</i>) describe the tactics these settings switch on:</p>
<ul>
<li><b>Harassment</b> (pokes, Napalms): small 1-3 chains that slow the opponent or force an early release,
best aimed at a weak moment of their build.</li>
<li><b>Early crush</b> (tsubushi): a surprise attack before the opponent has a chain to answer with.</li>
<li><b>Follow-up</b> (oiuchi): attack again while the opponent is still buried, only when the first hit has
disabled them.</li>
<li><b>Absorbing</b>: build upwards and take a small attack rather than spending the main chain on it.</li>
<li><b>Counters</b>: offset incoming garbage; a slight overflow back is better than an exact cancel.</li>
<li><b>All clears</b>: clearing the field adds 30 garbage (5 rows) to the next chain, so even a small chain
hits hard; against an opponent holding one, stay ready to answer.</li>
<li><b>Power chains</b>: links of more than four blobs send more garbage per link and resolve faster, so a
shorter powered chain can beat a longer plain one.</li>
</ul>
"""


@dataclass
class Personality:
    id: str
    name: str
    base: str = "strong"
    about: str = ""
    values: dict = field(default_factory=dict)     # PARAMS key -> value (only what differs from the base)
    builtin: bool = False

    def base_preset(self) -> Preset:
        return SCALE.find(self.base) or PRESETS["strong"]

    def value(self, key):
        """The setting's value: the personality's own, else the base preset's (or default weight)."""
        if key in self.values:
            return self.values[key]
        return default_value(self.base, key)

    def preset(self) -> Preset:
        p = self.base_preset()
        kw = {}
        for k, v in self.values.items():
            prm = PARAM_BY_KEY.get(k)
            if prm is None or prm.weight is not None:
                continue
            if k == "opener":
                kw["openers"] = tuple(OPENER_NAMES) if v == "random" else ((v,) if v in OPENER_NAMES else ())
                continue
            if prm.kind == "choice":
                kw[k] = str(v)
            elif prm.kind == "bool":
                kw[k] = bool(v)
            elif prm.kind == "int":
                kw[k] = int(round(v))
            else:
                kw[k] = float(v)
        # a setting the user chose holds for every move
        kw["dither"] = tuple(d for d in p.dither if d[0] not in kw)
        return replace(p, key=f"custom:{self.id}", label=self.name, about=self.about or p.about, **kw)

    def weights(self):
        w = self.base_preset().weights()
        for k, v in self.values.items():
            prm = PARAM_BY_KEY.get(k)
            if prm is not None and prm.weight is not None:
                w[prm.weight] = float(v)
        return w

    def agent(self, seed=None) -> SearchAI:
        ag = SearchAI(self.preset(), seed=seed, weights=self.weights())
        ag.name = f"Custom AI ({self.name})"
        return ag

    def to_dict(self):
        return dict(id=self.id, name=self.name, base=self.base, about=self.about, values=dict(self.values))

    @classmethod
    def from_dict(cls, d):
        vals = {k: v for k, v in dict(d.get("values") or {}).items() if k in PARAM_BY_KEY}
        return cls(id=str(d["id"]), name=str(d.get("name") or "Unnamed"), base=str(d.get("base") or "strong"),
                   about=str(d.get("about") or ""), values=vals)


def default_value(base, key):
    prm = PARAM_BY_KEY[key]
    if prm.weight is not None:
        return float((SCALE.find(base) or PRESETS["strong"]).weights()[prm.weight])
    p = SCALE.find(base) or PRESETS["strong"]
    if key == "opener":
        ops = tuple(p.openers or ())
        return "" if not ops else ("random" if len(ops) > 1 else ops[0])
    return getattr(p, key)


# Ready-made personalities (read-only; duplicate one to change it). Measured results are in the README.
BUILTINS = [
    Personality("builtin-allclear", "All-Clear Hunter", "strong",
                "Hunts for all clears, mostly in the opening (shapes its field so one trigger clears it), "
                "then cashes the 30-garbage bonus in.",
                dict(all_clear_value=20000), builtin=True),
    Personality("builtin-crusher", "Crusher", "strong",
                "Aggressive: harasses with quick 2-3 chains, crushes early when a hit would disable the "
                "opponent before they can answer, and follows up while they are buried.",
                dict(crush_moves=40, harass=1.0, followup=True, w33=0.3), builtin=True),
    Personality("builtin-counter", "Counter Fighter", "strong",
                "Defensive: absorbs small attacks, keeps a chain ready for the opponent's all clear and "
                "finishes buried opponents.",
                dict(absorb_rows=2, ac_caution=1.0, followup=True), builtin=True),
    Personality("builtin-tower", "Tower Builder", "strong",
                "Builds towers, tallest at the edges, instead of a flat and compact field.",
                dict(w4=1, w8=0, w7=40, w9=40, w34=0), builtin=True),
    Personality("builtin-power", "Power Chainer", "strong",
                "Prefers powered links (5-6 blobs, double colours) to long thin chains.",
                dict(w24=-150, w2=80), builtin=True),
    Personality("builtin-gtr", "GTR Purist", "strong",
                "Always builds towards a GTR in the bottom corner.",
                dict(w13=90, w19=10), builtin=True),
    Personality("builtin-misuken", "Misuken GTR", "strong",
                "Opens with the Misuken GTR (a GTR with two trigger points), from the Puyo Nexus forms.",
                dict(opener="Misuken GTR"), builtin=True),
    Personality("builtin-fron", "Fron Stacker", "strong",
                "Opens with Fron Style (a reversible transition, LLR in reverse).",
                dict(opener="Fron"), builtin=True),
    Personality("builtin-kamaitachi", "Kamaitachi", "strong",
                "Opens with Kamaitachi, a base that doubles as a Hellfire.",
                dict(opener="Kamaitachi"), builtin=True),
    Personality("builtin-flat", "Flat Stacker", "strong",
                "Flat Stacking in the bottom three rows, then builds up.",
                dict(opener="Flat stacking"), builtin=True),
    Personality("builtin-marathon", "Marathon Builder", "builder",
                "Very patient: grows the longest chain it can before firing.",
                dict(crowd=70, grow_ratio=1.02, w2=320), builtin=True),
]


def store_path():
    return data_dir() / "personalities.json"


def load_all(path=None) -> list[Personality]:
    """Built-in personalities first, then the user's own."""
    out = list(BUILTINS)
    try:
        with open(path or store_path(), "r", encoding="utf-8") as f:
            raw = json.load(f)
        for d in raw if isinstance(raw, list) else []:
            try:
                p = Personality.from_dict(d)
            except (KeyError, TypeError, ValueError):
                continue
            if not p.id.startswith("builtin-"):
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


def find(pid, path=None) -> Personality | None:
    return next((p for p in load_all(path) if p.id == pid), None)


def new_id() -> str:
    return uuid.uuid4().hex[:8]
