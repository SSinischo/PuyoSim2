"""The falling-block search AI: a beam search over the known pieces with Cold-Clear-style evaluation,
presets for strength and for playing styles (T-spins, Tetrises, 4-wide combos, perfect clears),
and decisions in the same shape as the Puyo AIs' (intent, summary, plan, candidates, notes)."""
from __future__ import annotations

import multiprocessing
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict, replace

import numpy as np

from ..ai import levels
from ..ai.base import Agent, Session
from . import core as tc
from . import search_core as sc
from . import bitcore as bc
from . import openers as topen
from . import openbook as obook
from . import fourwide
from . import pcfind
from .engine import TMove, legal_moves, held_piece, describe_clear, piece_name
from .rules import W, H, T, TS_NONE, CELLS

# ---------------------------------------------------------------------------- weights
WEIGHT_NAMES = [
    "height", "top_half", "top_quarter", "bumpiness", "bumpiness_sq", "row_transitions", "cavity", "cavity_sq",
    "overhang", "overhang_sq", "covered", "covered_sq", "well_depth", "max_well_depth", "back_to_back",
    "tslot1", "tslot2", "tslot3", "jeopardy", "clear1", "clear2", "clear3", "clear4", "tspin1", "tspin2",
    "tspin3", "mini1", "mini2", "perfect_clear", "b2b_clear", "combo_garbage", "wasted_t", "attack",
    "wide_well", "wide_col", "wide_width", "death", "garbage_cancel",
] + [f"well_col{x}" for x in range(W)] + ["softdrop", "softdrop_base", "wide_inside", "tst_shape", "wasted_t_strict",
                                          "wide_target", "opener", "opener_set", "combo_keep", "input", "centre",
                                          "centre_top", "rise"]
assert len(WEIGHT_NAMES) == sc.N_WEIGHTS

# Cold Clear's standard weights (bot/src/evaluation/standard.rs), which were tuned for Puyo Puyo
# Tetris; jeopardy here is quadratic in (height + incoming garbage - 10) instead of time-scaled. Then tuned
# by simulation (November 2026, 211 generations, 5 accepted): the tuned set beat Cold Clear's 57.0%
# over 256 paired games at the fact search's width and 55.5% over 128 at Strong's.
DEFAULT_WEIGHTS = dict(
    height=-57, top_half=-102, top_quarter=-511, bumpiness=-19, bumpiness_sq=-7, row_transitions=-5,
    cavity=-173, cavity_sq=-3, overhang=-36, overhang_sq=-1, covered=-17, covered_sq=-1, well_depth=55,
    max_well_depth=17, back_to_back=52, tslot1=148, tslot2=228, tslot3=407, jeopardy=-16,
    clear1=-143, clear2=-100, clear3=-49, clear4=390, tspin1=70, tspin2=410, tspin3=602, mini1=-143,
    mini2=-35, perfect_clear=999, b2b_clear=157, combo_garbage=150, wasted_t=-152, attack=0,
    wide_well=0, wide_col=3, wide_width=0, death=-1e7, garbage_cancel=40,
    well_col0=20, well_col1=23, well_col2=20, well_col3=50, well_col4=59, well_col5=21, well_col6=59,
    well_col7=10, well_col8=-10, well_col9=24,
    # time: a placement a hard drop cannot reach (soft drop, tuck, spin) costs this much plus this per row
    # soft-dropped, and a T that clears nothing is wasted even when it twists in (mini T-spin zero)
    softdrop=-3, softdrop_base=-30, wasted_t_strict=1, wide_inside=0, tst_shape=0, wide_target=0,
    # openers (openers.py): value of each placement that keeps the field fitting a named opener's board,
    # and which openers (0 = all of them, else a bit per opener)
    opener=0, opener_set=0,
    # active-combo continuation value at the search horizon (keeps combos alive across the depth limit)
    combo_keep=40,
    # time: per shift, rotation and hold
    input=0,
    # survival: rows of the spawn columns above 11 and above 15, garbage lines about to rise
    centre=-60, centre_top=-220, rise=-60,
)

# Hard, the levels above it and the styles judge by these: every weight tuned at once on 36,400 matches
# (tools/tune_matches.py). They won 54.7% of 2,048 new games with the small search they were tuned with and 54.7% of
# 1,024 at Strong's size; 51-54% in the styles, but 48% in 4-wide, whose own weights replace most of them
TUNED = dict(
    height=-55.7, top_half=-87.7, top_quarter=-486, bumpiness=-20.4, bumpiness_sq=-7.8, row_transitions=-6,
    cavity=-172, cavity_sq=-4.1, overhang_sq=-1.2, covered=-17.4, back_to_back=44.5, tslot1=154, tslot2=248,
    tslot3=369, jeopardy=-14.7, clear1=-150, clear2=-95.1, clear3=-52.2, clear4=367, tspin1=73.4, tspin2=374,
    tspin3=633, mini1=-165, mini2=-35.3, perfect_clear=1015, b2b_clear=149, combo_garbage=162, wasted_t=-130,
    attack=3, garbage_cancel=38.2, well_col0=18.2, well_col1=21.1, well_col2=23, well_col3=48.4, well_col4=60.1,
    well_col5=22.1, well_col6=57.4, well_col7=13, well_col8=-11.9, well_col9=22.2, softdrop=-3.2,
    softdrop_base=-33.8, tst_shape=-10.5, combo_keep=47.5, input=-1, centre=-60.4, centre_top=-222, rise=-58.9
)

# ... and these against a Puyo player, tuned the same way on 31,400 games against Puyo Strong. On the same pieces Tetris
# Strong then won 58.2% in place of 48.8% (512 games each) and 36.5% in place of 30.8% with the small search (2,048
# each); Hard gained 5.9 points and the styles 3.2 on average (-1.4 to 7.8; 512 each). Single lines cost far more here.
# TUNED itself won no more against Puyo than the default weights
VS_PUYO = dict(
    height=-66.8, top_half=-104, top_quarter=-438, bumpiness=-20.1, bumpiness_sq=-7.1, row_transitions=-5.5,
    cavity=-192, cavity_sq=-3.1, overhang=-43.4, overhang_sq=-0.9, covered=-18.1, covered_sq=-0.6,
    well_depth=56.5, back_to_back=48.3, tslot1=165, tslot2=285, tslot3=374, jeopardy=-15.8, clear1=-251,
    clear2=-81.8, clear3=-55.9, clear4=379, tspin1=66.6, tspin2=384, tspin3=709, mini1=-123, mini2=-32.9,
    perfect_clear=1148, b2b_clear=162, combo_garbage=110, wasted_t=-156, attack=2.9, garbage_cancel=39.5,
    well_col0=23.7, well_col1=25.7, well_col2=10.3, well_col3=54.2, well_col4=47.9, well_col5=9.9,
    well_col6=63.2, well_col7=0.3, well_col8=-7.3, well_col9=27.7, softdrop_base=-29.3, tst_shape=0.2,
    combo_keep=39.8, input=-1.5, centre=-59.3, centre_top=-215, rise=-60.9
)

# playing styles: overrides of the default weights
STYLES = {
    "standard": {},
    # T-spins, triples first, and back-to-back. Against the previous T-spin style: 53% head to head, and
    # against Puyo Strong 88% (67% before), with 8.7 T-spins and 5.8 back-to-back clears a game
    "tspin": dict(tslot1=180, tslot2=380, tslot3=1200, tspin1=200, tspin2=700, tspin3=1900, clear4=500,
                  back_to_back=180, b2b_clear=320, wasted_t=-260, tst_shape=250),
    "tetris": dict(tslot1=0, tslot2=0, tslot3=0, tspin1=60, tspin2=150, tspin3=200, clear4=650, well_depth=90,
                   wasted_t=-40, clear1=-200, clear2=-170, clear3=-120,
                   well_col0=90, well_col1=10, well_col2=0, well_col3=0, well_col4=0, well_col5=0, well_col6=0,
                   well_col7=0, well_col8=10, well_col9=90),
    # centre 4-wide: stack the six outer columns near the ceiling (target 19, spawn-safe) while keeping
    # the 4-wide centre well clear except for a 3-cell residual, then unleash a deep combo when full or
    # threatened by incoming garbage. T-spins and Tetrises stay lightly rewarded when opportune.
    "fourwide": dict(wide_well=850, wide_target=19, wide_col=3, wide_width=4, wide_inside=-360,
                     combo_garbage=650, combo_keep=240, garbage_cancel=180, clear1=0, clear2=40, clear3=0,
                     clear4=120, tspin1=20, tspin2=120, tspin3=180, perfect_clear=600, well_depth=0,
                     tslot1=0, tslot2=0, tslot3=0, bumpiness=-6, bumpiness_sq=-2, height=-4, top_half=-20,
                     top_quarter=-250, wasted_t=0, back_to_back=0, b2b_clear=0, row_transitions=-3,
                     softdrop=-1, softdrop_base=-10),
    "pc": dict(perfect_clear=6000, height=-90, top_half=-400, cavity=-320, overhang=-120, clear1=-40,
               clear2=-20, clear3=-20, clear4=200, well_depth=10, tslot2=60, tslot3=80),
    "aggressive": dict(attack=70, b2b_clear=150, clear1=-180, combo_garbage=220, combo_keep=60),
    "defensive": dict(jeopardy=-45, height=-70, top_half=-260, garbage_cancel=120, clear1=-40, clear2=-20,
                      clear3=0),
}


def weight_vector(overrides=None, style="standard", tuned=False, puyo=False) -> np.ndarray:
    """puyo: the weights for a game against a Puyo player."""
    d = dict(DEFAULT_WEIGHTS)
    if tuned:
        d.update(VS_PUYO if puyo else TUNED)
    d.update(STYLES.get(style, {}))
    d.update(overrides or {})
    return np.array([float(d.get(n, 0.0)) for n in WEIGHT_NAMES], dtype=np.float64)


# openers (openers.py): Hard, Strong and the T-spin specialist build the named openers their first bags suit
# (each placement that keeps the field on an opener's board is worth OPENERS_ON). Against themselves without
# them (128 games): Strong 50.8% (100: 49.2%, 500: 51.6%), Hard 51.6%, T-spin specialist 53.9%; the
# Perfect-clear hunter, with PCO only, 50% (64); Maximum 46.9% (64), so it keeps none. They change how it
# opens, not how strong it is: with them Strong builds a named opener in 28 of 28 solo games and is still on
# one of its continuation boards at piece 14 in 27 (without: 18 and 12, mostly by chance a TKI shape)
OPENERS_ON = 250.0
OPENER_VALUE = 1000.0     # the Opener master level: follows the openers further


@dataclass
class TPreset:
    key: str = "normal"
    label: str = "Normal"
    about: str = ""
    width: int = 16           # beam width
    depth: int = 3            # pieces searched (current + queue)
    futures: int = 0          # sampled continuations beyond the queue, averaged (0 = queue only)
    extend: int = 2           # pieces added by each sampled continuation
    think_ms: int = 120
    noise: float = 0.0        # evaluation noise (weaker play)
    blunder: float = 0.0      # chance of a random move
    use_hold: bool = True
    delay: int = 0            # reaction time: frames it waits before moving each new piece. Sets the pace: a top human
                              # placed 1.48 pieces/s on the PPT2 replay, line clears included; Hard places about 1.3,
                              # Strong 1.6. Against Puyo the pace decides the match: Puyo Strong scores 41% against
                              # Tetris Strong with its 16 frames, 17% with 8 and 2% with none
    style: str = "standard"
    tuned: bool = False       # judge positions by the weights tuned on matches (TUNED)
    weights: dict = field(default_factory=dict)
    variety: float = 0.005    # picks at random among placements within this share of the best value, so two
                              # equal AIs do not play the same game move for move
    cheat: bool = False       # desktop only: peek further ahead in the real queue (o.cheat_queue)
    book: str = "off"         # the opening book (openbook.py): "off", "suited" (when the first bag suits an
                              # opener) or "always" (every game, as far as the pieces allow)
    book_names: tuple = ()    # its openers (empty = the classical ones of the Hard Drop wiki)
    fast_delay: int = -1      # reaction time for a placement it knows without searching (an opener's next
                              # piece, a 4-wide side): -1 = a third of delay
    builder: str = ""         # a pattern it builds by rule before searching: "fourwide" (fourwide.py)
    dither: tuple = ()        # settings raised on a share of the moves: (name, value, share) (ai/levels.py)

    def to_dict(self):
        return asdict(self)


# The search of Strong and the styles built on it: the whole queue, then 8 sampled futures of 5 more pieces. It
# takes well under its reaction time (delay), so it costs no pace
FULL = dict(width=160, depth=6, futures=8, extend=5, think_ms=300, delay=16, tuned=True)

PRESETS = {p.key: p for p in [
    TPreset("beginner", "Beginner", "Looks at the current piece only, never holds, makes mistakes.",
            width=3, depth=1, think_ms=30, noise=250.0, blunder=0.15, use_hold=False, delay=70),
    TPreset("easy", "Easy", "Two pieces ahead, slips now and then.", width=6, depth=2, think_ms=50, noise=110.0,
            blunder=0.04, delay=45),
    TPreset("normal", "Normal", "Three pieces ahead with hold; misjudges sometimes.", width=16, depth=3, think_ms=80,
            noise=35.0, blunder=0.01, delay=32),
    TPreset("hard", "Hard", "Five pieces ahead and a glimpse beyond, clean stacking and T-spins, at a top human's pace "
            "(~1.5 pieces/s).", width=56, depth=5, futures=3, extend=3, think_ms=200, delay=24, tuned=True,
            weights=dict(opener=OPENERS_ON), book="suited"),
    TPreset("strong", "Strong", "Searches the whole queue with hold and samples what may come after it: T-spins, "
            "back-to-back, perfect clears, and the named openers.", weights=dict(opener=OPENERS_ON), book="suited",
            **FULL),
    TPreset("tspin", "T-spin specialist", "Builds T-spin doubles and triples and keeps "
            "back-to-back.", style="tspin", weights=dict(opener=OPENERS_ON), book="suited", **FULL),
    TPreset("tetris", "Tetris stacker", "Stacks clean with a well on the side for "
            "Tetrises.", style="tetris", **FULL),
    TPreset("fourwide", "4-wide combo", "Keeps a 4-wide well in the centre and "
            "combos down it: builds the two towers by the stacking rules at once, and searches when the combo "
            "starts or garbage comes.", style="fourwide", builder="fourwide", **{**FULL, "tuned": False}),
    TPreset("pc", "Perfect-clear hunter", "Keeps the stack low and goes for perfect "
            "clears (10 lines against Tetris), opening with the PC opener.",
            style="pc", weights=dict(opener=OPENERS_ON, opener_set=float(1 << topen.NAMES.index("PCO"))
                                     if "PCO" in topen.NAMES else 0.0), book="suited", book_names=("PCO",), **FULL),
    TPreset("aggressive", "Aggressive", "Values every line sent.", style="aggressive", **FULL),
    TPreset("defensive", "Defensive", "Clears lines as soon as it can, singles included, instead of waiting for T-spins.",
            style="defensive", **FULL),
    TPreset("openers", "Opener master", "Opens every game with a named opener, like a player: picks the one its "
            "first bag suits (TKI, DT Cannon, PCO, MKO, Albatross, C-Spin... from the Hard Drop wiki), places "
            "each piece where the opener puts it, holds what cannot go in yet, switches to another opener when "
            "the pieces come badly, and follows the continuations; then it searches.",
            weights=dict(opener=OPENER_VALUE), book="always", **FULL),
    TPreset("replay", "Replay player", "A stand-in for the top player measured on the PPT2 replay, made a little "
            "stronger than measured: their peak pace (about 2 pieces/s, their fastest round) with Normal's "
            "judgement (~0.45 lines per piece; the player sent 0.2-0.35).", width=16, depth=3, think_ms=80,
            noise=35.0, blunder=0.01, delay=8),
    TPreset("max", "Maximum", "The widest search and the most sampled futures (7-bag aware), with the shortest "
            "reaction time.", width=320, depth=6, futures=16, extend=6, think_ms=900, delay=10, tuned=True),
    TPreset("cheater", "Cheater", "Desktop only: peeks 14 pieces (two full bags) ahead in the real queue "
            "with zero reaction delay and no guesswork.",
            width=256, depth=14, futures=0, think_ms=900, delay=0, variety=0.0, cheat=True, tuned=True),
]}
PRESET_ORDER = ["beginner", "easy", "normal", "hard", "strong", "tspin", "tetris", "fourwide", "pc", "aggressive",
                "defensive", "openers", "max", "cheater", "replay"]


def _restyle(p, s):
    """What a playing style changes on a preset of any difficulty."""
    return dict(style=s.style, weights=s.weights, book=s.book, book_names=s.book_names, builder=s.builder,
                tuned=p.tuned and s.tuned)


# (difficulty, position between the named levels), from paired games between near positions. Checked on new games
# (128 a step, no time limit): each whole step wins 87-96% against the step below, about 420 rating points, and
# each half step from 4 to 9 wins 70-84%
SCALE = levels.Scale(PRESETS, ("beginner", "easy", "normal", "hard", "strong", "max"),
                     ((1.00, 0), (1.48, 0.31), (2.07, 0.539), (2.89, 0.793), (3.13, 0.85), (3.89, 1),
                      (4.19, 1.19), (4.57, 1.36), (4.73, 1.42), (4.98, 1.53), (5.27, 1.66), (5.38, 1.74),
                      (5.75, 1.96), (6.23, 2.06), (6.55, 2.11), (7.03, 2.21), (7.51, 2.33), (7.75, 2.51),
                      (8.48, 3), (8.71, 3.22), (8.84, 3.31), (9.11, 3.5), (9.43, 4), (10.00, 5)),
                     ("tspin", "tetris", "fourwide", "pc", "aggressive", "defensive", "openers"), _restyle, step=420,
                     hard=1490)


@dataclass
class TDecision:
    move: TMove
    intent: str = "build"
    lines: int = 0
    spin: int = 0
    attack: int = 0                  # lines this placement sends (before offsetting)
    pc: bool = False
    plan: list = field(default_factory=list)       # [TMove], this placement first
    value: float = 0.0
    win: float | None = None
    confidence: float | None = None
    note: str = ""
    candidates: list = field(default_factory=list)  # [(TMove, value, label)]
    work: int = 0
    source: str = ""
    extra: dict = field(default_factory=dict)
    piece: int = -1                  # piece it places
    chain: int = 0                   # combo (shared name with Puyo decisions)
    score: int = 0
    garbage: int = 0

    @property
    def x(self):
        return self.move.x

    @property
    def rot(self):
        return self.move.rot

    def clear_text(self) -> str:
        if not self.lines and self.spin == TS_NONE:
            return ""
        return describe_clear(dict(lines=self.lines, spin=self.spin, b2b=False, combo=self.chain, pc=self.pc))

    def summary(self) -> str:
        s = self.intent.upper()
        c = self.clear_text()
        if c:
            s += "  " + c
        if self.attack:
            s += f"  {self.attack} line{'s' if self.attack != 1 else ''}"
        if self.win is not None:
            s += f"  win {self.win * 100:.0f}%"
        return s


def move_label(o, mv: TMove) -> str:
    p = held_piece(o, mv.hold)
    rot = ("spawn", "right", "flipped", "left")[mv.rot]
    s = f"{'hold, ' if mv.hold else ''}{piece_name(p)} {rot} at column {mv.x + 1}"
    return s


def simulate(o, mv: TMove, params=None):
    """(board after, lines, spin, attack, pc, b2b after, combo after) for one placement."""
    params = tc.attack_params(o.rules) if params is None else params
    b = np.array(o.board, dtype=np.uint16).copy()
    p = held_piece(o, mv.hold)
    mask = tc.lock(b, p, mv.rot, mv.x, mv.y)
    lines = tc.count_bits(mask)
    pc = lines > 0 and bool(tc.is_empty(b))
    out = np.zeros(6, np.int64)
    tc.attack(lines, mv.spin, o.b2b, o.combo, pc, params, out)
    return b, int(lines), int(mv.spin), int(out[0]), pc, int(out[2]) if lines else o.b2b, int(out[3])


def fallback_tdecision(o, note="fallback") -> TDecision:
    """A safe legal placement without search: the lowest one, flat if possible."""
    legal = legal_moves(o)
    if not legal:
        return TDecision(move=TMove(False, 4, 19, 0), intent="fallback", note="no legal move")
    best = min(legal, key=lambda m: (m.y + 3 * (m.rot % 2), abs(m.x - 4)))
    return TDecision(move=best, intent="fallback", note=note, piece=held_piece(o, best.hold))


def hole_guess(board) -> int:
    """Where the next garbage hole probably is: the hole of the top garbage row on the field, if any."""
    for y in range(H - 1, -1, -1):
        row = int(board[y])
        if row and bin(row).count("1") == W - 1:
            for x in range(W):
                if not (row >> x) & 1:
                    return x
    return 0


def run_beam(o, pieces, depth, width, w, params=None, use_hold=True, noise=0.0, seed=0):
    """One beam search from an observation: (first moves, their values, the best line, depth reached).
    The first moves come in move-generation order (current piece, then the hold swap)."""
    params = tc.attack_params(o.rules) if params is None else params
    arr = np.array(pieces, dtype=np.int32)
    nmax = 2 * tc.MAX_PLACEMENTS
    fx = np.zeros(nmax, np.int32)
    fy = np.zeros(nmax, np.int32)
    fr = np.zeros(nmax, np.int32)
    fs = np.zeros(nmax, np.int32)
    fh = np.zeros(nmax, np.int32)
    fv = np.zeros(nmax, np.float64)
    fn = np.zeros(1, np.int32)
    plan = np.full((16, 5), -1, np.int32)
    res = np.zeros(4, np.int32)
    hold_ok = bool(use_hold and o.rules.hold)
    incoming = int(o.pending) if not o.solo else 0
    opp_eff = (int(o.opp_height or 0) + int(o.opp_pending or 0)) if (not o.solo and o.opp_kind == "tetris") else 0
    pvt_on = 1 if (not o.solo and o.opp_kind == "puyo" and bool(getattr(o.rules, "pvt_gauge", True))) else 0
    gauge0 = int(getattr(o, "gauge", 0) or 0) if pvt_on else 0
    unready_inc = (int(getattr(o, "incoming", 0) or 0) + int(getattr(o, "opp_threat", 0) or 0)) if pvt_on else 0
    mf = max(1, int(getattr(o, "move_frames", 24) or 24))
    eta_plies = max(1, int(getattr(o, "opp_eta", 0) or 0) // mf) if (pvt_on and unready_inc > 0) else 0
    opp_puyo_h = int(getattr(o, "opp_height", 0) or 0) if pvt_on else 0
    opp_puyo_pend = int(getattr(o, "opp_pending", 0) or 0) if pvt_on else 0
    att_mult = float(getattr(o, "attack_mult", 1.0) or 1.0) if pvt_on else 1.0
    sc.beam_search(np.ascontiguousarray(o.board, dtype=np.uint16), arr, len(arr), int(o.hold),
                   bool(o.can_hold), int(o.b2b), int(o.combo), incoming, hole_guess(o.board), params,
                   w, int(width), int(depth), hold_ok, bool(o.rules.tspin_minis), float(noise),
                   int(seed), fx, fy, fr, fs, fh, fv, fn, plan, res, topen.ALLOW, topen.REQ, topen.IDS,
                   topen.fresh(o), opp_eff, pvt_on, gauge0, unready_inc, eta_plies, opp_puyo_h,
                   opp_puyo_pend, att_mult)
    n = int(fn[0])
    moves = [TMove(bool(fh[i]), fx[i], fy[i], fr[i], fs[i]) for i in range(n)]
    pl = [TMove(bool(plan[d, 0]), plan[d, 1], plan[d, 2], plan[d, 3], plan[d, 4])
          for d in range(16) if plan[d, 0] >= 0]
    return moves, fv[:n].copy(), pl, int(res[1])


THREADS: int | None = None        # process-wide override of the futures thread count (benchmarks set this)
_POOL: ThreadPoolExecutor | None = None


def _workers() -> int:
    """Sampled futures searched at once: on several threads in the app (the beam releases the GIL), one at a
    time inside a benchmark's or trainer's worker process, which already keeps every core busy."""
    if THREADS is not None:
        return max(1, int(THREADS))
    if multiprocessing.current_process().name != "MainProcess":
        return 1
    return min(6, os.cpu_count() or 1)


def _pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1), thread_name_prefix="tetris-fut")
    return _POOL


def _cells(piece, x, y, rot):
    return tuple(sorted((x + int(CELLS[piece, rot, k, 0]), y + int(CELLS[piece, rot, k, 1])) for k in range(4)))


class TSearchSession(Session):
    """Thinking about one placement: the opening book or a building rule if one applies, otherwise a beam over
    the pieces it knows, then the same beam continued into sampled futures (7-bag aware) and averaged."""

    def __init__(self, ai, o, deep=False):
        self.ai = ai
        self.o = o
        self.p = levels.this_move(ai.preset, ai.rng)
        self.w = ai.w_puyo if o.opp_kind == "puyo" else ai.w
        self.deep = deep
        self.rng = ai.rng
        self.params = tc.attack_params(o.rules)
        self.stage = 0
        self.decision = None
        self.n_runs = 0
        self.acc = None
        self.first = None
        width = self.p.width * (2 if deep else 1)
        self.width = max(1, width)
        cheat_q = getattr(o, "cheat_queue", None) if self.p.cheat else None
        self.cheating = bool(cheat_q)
        self.futures = 0 if self.cheating else max(self.p.futures * (2 if deep else 1), 3 if deep else 0)
        queue = cheat_q if self.cheating else o.queue
        self.pieces = [int(o.piece)] + [int(q) for q in queue]
        # in 7-bag, when only one piece remains in the current bag it is known for certain
        self.known_extra = ([int(o.bag_left[0])]
                            if (not self.cheating and o.bag_left is not None and len(o.bag_left) == 1
                                and self.p.depth >= len(self.pieces))
                            else [])
        self.pieces = self.pieces + self.known_extra
        self.depth = (min(self.p.depth + len(self.known_extra), len(self.pieces))
                      if self.p.depth > 0 else len(self.pieces))
        self.legal = None
        self.beam = None

    def _begin(self):
        """The beam over the known pieces. Its first moves are the engine's own placements."""
        o = self.o
        self.beam = b = bc.BeamSearch(o, self.pieces, self.depth, self.width, self.w, self.params,
                                      bool(self.p.use_hold), float(self.p.noise), int(self.rng.integers(1 << 30)),
                                      openers=(topen.ALLOW, topen.REQ, topen.IDS), fresh=topen.fresh(o))
        n = b.run()
        # the beam names a placement by one of the ways to reach its cells; the engine may use another
        twin = {}
        for m in legal_moves(o):
            twin.setdefault((m.hold, _cells(held_piece(o, m.hold), m.x, m.y, m.rot), m.spin), m)
        self.first = []
        for h, x, y, r, sp in b.first_mv[:n].tolist():
            mv = TMove(bool(h), x, y, r, sp)
            self.first.append(twin.get((mv.hold, _cells(held_piece(o, mv.hold), x, y, r), sp), mv))
        self.acc = b.first_val[:n].copy()
        if self.futures == 0:
            self.acc[b.first_gap[:n] >= 0.0] -= 1e9      # out of the running: never a "near" or "second" choice
        self.n_runs = 1
        self.reached = b.front.d
        self.plans = {}
        self._keep_plans(b.front)
        best = self.first[int(np.argmax(self.acc))] if n else None
        self.plan = self.plans.get(best, []) if best is not None else []

    def _keep_plans(self, front):
        """The best line under each first move, over the known pieces only (sampled ones are guesses)."""
        for fi, path in self.beam.best_paths(front).items():
            mv = self.first[fi]
            if mv not in self.plans:
                self.plans[mv] = [mv] + [TMove(bool(h), x, y, r, sp) for h, x, y, r, sp in path[1:len(self.pieces)]
                                         if h >= 0]

    def _sample_extension(self):
        o = self.o
        ext = []
        bag = ([] if self.known_extra else list(o.bag_left)) if o.bag_left is not None else None
        while len(ext) < self.p.extend:
            if bag is None:
                ext.append(int(self.rng.integers(7)))
                continue
            if not bag:
                bag = list(range(7))
            k = int(self.rng.integers(len(bag)))
            ext.append(bag.pop(k))
        return ext

    def step(self):
        """One unit of work. The first call tries what needs no search (a perfect clear solved to its end, the opening
        book, the 4-wide rule) and settles the move if one applies; otherwise it searches the known pieces. Every
        later call adds sampled futures."""
        o = self.o
        if self.stage == 0 and self.ai.follow.building == "PCO":
            # the opener's point is the perfect clear after its setup, which the book's boards do not always lead to
            line = pcfind.find(o, bool(self.p.use_hold))
            if line:
                self.decision = pc_decision(self.ai, o, line, self.params, self.pieces)
                self.stage = 1
                self.futures = 0
                return False
        if self.stage == 0 and not self.cheating and self.ai.follow.on:
            plan = self.ai.follow.choose(o, bool(self.p.use_hold))
            if plan is not None:
                self.decision = book_decision(self.ai, o, plan, self.params, self.pieces)
                self.stage = 1
                self.futures = 0
                return False
        if self.stage == 0 and self.p.builder == "fourwide":
            got = fourwide.build_move(o, use_hold=bool(self.p.use_hold))
            if got is not None:
                self.decision = pattern_decision(self.ai, o, got[0], "4-wide build", self.params)
                self.stage = 1
                self.futures = 0
                return False
        if self.stage == 0:
            self._begin()                                # the pieces it knows
        elif self.first:
            left = self.futures - self.stage + 1
            k = min(left, _workers())
            exts = [self._sample_extension() for _ in range(k)]
            runs = [self.beam.extend(exts[0])] if k == 1 else list(_pool().map(self.beam.extend, exts))
            for vals, front in runs:
                self.acc = self.acc + vals
                self.n_runs += 1
                self._keep_plans(front)
            self.stage += k - 1
        self.stage += 1
        self.decision = None                             # best() decides from everything searched so far
        return self.stage <= self.futures

    def best(self):
        if self.decision is None:
            if self.stage == 0:
                self.step()
            if self.decision is None:
                self._decide()
        return self.decision

    def _decide(self):
        """The first move with the best average over everything searched so far (or one nearly as good, or a weak
        level's slip), with its intent and the note that explains it."""
        o = self.o
        p = self.p
        if not self.first:
            self.decision = fallback_tdecision(o, "no placement found")
            return
        vals = self.acc / max(1, self.n_runs)
        order = list(np.argsort(-vals))
        j = int(order[0])
        note = ""
        if p.variety > 0 and len(order) > 1:
            best = float(vals[j])
            tol = abs(best) * p.variety + 1e-9
            near = [int(k) for k in order if float(vals[k]) >= best - tol]
            if len(near) > 1:
                j = near[int(self.ai.rng.integers(len(near)))]
        hs0 = np.zeros(W, np.int32)
        tc.heights(np.ascontiguousarray(o.board, dtype=np.uint16), hs0)
        if p.blunder > 0 and int(hs0.max()) < 10 and self.ai.rng.random() < p.blunder:
            # a slip is a plausible second choice, never a placement that loses
            ok = [int(k) for k in order[:6] if float(vals[k]) > -1e6]
            if ok:
                j = ok[int(self.ai.rng.integers(len(ok)))]
                note = "slipped (a worse placement)"
        mv = self.first[j]
        b, lines, spin, att, pc, b2b, combo = simulate(o, mv, self.params)
        intent = "build"
        inc = int(o.pending) + int(o.incoming)
        hs = np.zeros(W, np.int32)
        tc.heights(b, hs)
        if lines and att > 0 and inc > 0:
            intent = "counter"
        elif lines and att > 0:
            opp_room = 20 - int(o.opp_height or 0) if o.opp_kind == "tetris" else 99
            intent = "kill" if (o.opp_kind == "tetris" and att + int(o.opp_pending) >= opp_room) else "fire"
        elif lines:
            intent = "survive" if (int(hs.max()) >= 12 or inc >= 4) else "build"
        elif int(hs.max()) >= 14:
            intent = "survive"
        if self.plan and self.plan[0] == mv:
            plan = self.plan[:len(self.pieces)]
        else:
            plan = self.plans.get(mv) or [mv]
        if not note:
            bits = []
            c = describe_clear(dict(lines=lines, spin=spin, b2b=bool(o.b2b and (lines == 4 or spin != TS_NONE)),
                                    combo=combo, pc=pc)) if (lines or spin) else ""
            if c:
                bits.append(c + (f", sends {att}" if att else ""))
            if lines and att and inc:
                bits.append(f"cancels {min(att, inc)} of {inc} incoming")
            tsd_, tsto_, tst_ = sc.tslots(b, hs)
            ts = 3 if (tst_ == 3 or tsto_ == 3) else tsd_
            if ts >= 2:
                bits.append(f"leaves a T-spin {'double' if ts == 2 else 'triple'} slot")
            ow = self.w
            if ow[sc.W_OPENER] > 0:
                oset = int(ow[sc.W_OPENER_SET])
                names = [n for k, n in enumerate(topen.NAMES) if oset == 0 or (oset >> k) & 1]
                op = topen.describe(b, names, fresh_field=topen.fresh(o) and not lines)
                if op:
                    bits.append(f"opener: {op}")
            if len(plan) > 1:
                follow = [simulate_plan_text(o, plan, self.pieces)]
                bits += [f for f in follow if f]
            verb = "peeking" if self.cheating else "looked"
            bits.append(f"{verb} {self.reached} piece{'s' if self.reached != 1 else ''} ahead"
                        + (f", {self.n_runs - 1} sampled futures" if self.n_runs > 1 else ""))
            note = "; ".join(bits)
        cands = [(self.first[k], float(vals[k]), move_label(o, self.first[k])) for k in order[:5]]
        self.decision = TDecision(move=mv, intent=intent, lines=lines, spin=spin, attack=att, pc=pc, plan=plan,
                                  value=float(vals[j]), note=note, candidates=cands, work=self.stage,
                                  source=self.ai.name, piece=held_piece(o, mv.hold), chain=max(0, combo),
                                  garbage=att)


def book_decision(ai, o, plan, params=None, pieces=None) -> TDecision:
    """The decision for the next piece of an opener (openbook.BookPlan): no search, the book's placement."""
    mv = plan.moves[0]
    b, lines, spin, att, pc, b2b, combo = simulate(o, mv, params)
    inc = int(o.pending) + int(o.incoming)
    intent = "counter" if (lines and att and inc) else ("fire" if lines and att else "build")
    bits = [f"opener: {plan.describe()}"]
    c = describe_clear(dict(lines=lines, spin=spin, b2b=bool(o.b2b and (lines == 4 or spin != TS_NONE)),
                            combo=combo, pc=pc)) if (lines or spin) else ""
    if c:
        bits.append(c + (f", sends {att}" if att else ""))
    if len(plan.moves) > 1:
        follow = simulate_plan_text(o, plan.moves, pieces)
        if follow:
            bits.append(follow)
    extra = dict(fast=True, book=True, opener=plan.stage.title, opener_name=plan.opener,
                 progress=(plan.placed, plan.total), target=plan.target_cells())
    return TDecision(move=mv, intent=intent, lines=lines, spin=spin, attack=att, pc=pc, plan=list(plan.moves),
                     value=0.0, note="; ".join(bits), candidates=[(mv, 0.0, move_label(o, mv) + " (opener)")],
                     work=1, source=ai.name, extra=extra, piece=held_piece(o, mv.hold), chain=max(0, combo),
                     garbage=att)


def pc_decision(ai, o, line, params=None, pieces=None) -> TDecision:
    """The decision for the next piece of a perfect clear (pcfind.find): its line, searched to the end."""
    twin = {(m.hold, _cells(held_piece(o, m.hold), m.x, m.y, m.rot)): m for m in legal_moves(o)}
    mv = line[0]
    p = held_piece(o, mv.hold)
    mv = twin.get((mv.hold, _cells(p, mv.x, mv.y, mv.rot)), mv)
    b, lines, spin, att, pc, b2b, combo = simulate(o, mv, params)
    inc = int(o.pending) + int(o.incoming)
    n = len(line)
    note = "perfect clear" + (f" in {n} pieces" if n > 1 else "") + (f", sends {att}" if att else "")
    return TDecision(move=mv, intent=("counter" if inc else "fire") if lines and att else "build", lines=lines,
                     spin=spin, attack=att, pc=pc, plan=[mv] + line[1:], value=0.0, note=note,
                     candidates=[(mv, 0.0, move_label(o, mv) + " (perfect clear)")], work=1, source=ai.name,
                     extra=dict(fast=True, pattern="perfect clear"), piece=p, chain=max(0, combo), garbage=att)


def pattern_decision(ai, o, mv, what, params=None) -> TDecision:
    """The decision for a placement a building rule gives (fourwide.py): no search."""
    b, lines, spin, att, pc, b2b, combo = simulate(o, mv, params)
    hs = np.zeros(W, np.int32)
    tc.heights(b, hs)
    note = (f"{what}: towers {max(int(v) for v in hs[:3])} and {max(int(v) for v in hs[7:])} rows, "
            f"building to {fourwide.TARGET}")
    return TDecision(move=mv, intent="build", lines=lines, spin=spin, attack=att, pc=pc, plan=[mv], value=0.0,
                     note=note, candidates=[(mv, 0.0, move_label(o, mv) + f" ({what})")], work=1, source=ai.name,
                     extra=dict(fast=True, pattern=what), piece=held_piece(o, mv.hold), chain=max(0, combo),
                     garbage=att)


def simulate_plan_text(o, plan, pieces=None) -> str:
    """What the planned line does after this move ('then T-spin double, Tetris')."""
    words = []
    b, b2b, combo, hold = np.array(o.board, dtype=np.uint16).copy(), o.b2b, o.combo, o.hold
    pieces = ([o.piece] + list(o.queue)) if pieces is None else list(pieces)
    qi = 0
    params = tc.attack_params(o.rules)
    for k, mv in enumerate(plan):
        if qi >= len(pieces):
            break
        cur = pieces[qi]
        if mv.hold:
            if hold < 0:
                if qi + 1 >= len(pieces):
                    break
                p = pieces[qi + 1]
                hold = cur
                qi += 2
            else:
                p, hold = hold, cur
                qi += 1
        else:
            p = cur
            qi += 1
        mask = tc.lock(b, p, mv.rot, mv.x, mv.y)
        lines = tc.count_bits(mask)
        pc = lines > 0 and bool(tc.is_empty(b))
        out = np.zeros(6, np.int64)
        tc.attack(lines, mv.spin, b2b, combo, pc, params, out)
        if k > 0 and (lines or mv.spin):
            words.append(describe_clear(dict(lines=lines, spin=mv.spin, b2b=False, combo=int(out[3]), pc=pc)))
        b2b = int(out[2]) if lines else b2b
        combo = int(out[3])
    return ("then " + ", ".join(words)) if words else ""


class TetrisSearchAI(Agent):
    kind = "tsearch"
    game = "tetris"

    def __init__(self, preset="normal", seed=None, weights=None):
        self.preset = (SCALE.find(preset) or PRESETS["normal"]) if isinstance(preset, str) else preset
        self.name = f"Tetris AI ({self.preset.label})"
        self.think_ms = self.preset.think_ms
        self.delay_frames = int(self.preset.delay)
        self.rng = np.random.default_rng(seed)
        p = self.preset
        w = {**p.weights, **(weights or {})}
        self.w, self.w_puyo = (weight_vector(w, p.style, p.tuned, puyo) for puyo in (False, True))
        self.fast_delay_frames = int(p.fast_delay) if p.fast_delay >= 0 else max(2, int(p.delay) // 3)
        self.follow = obook.Follow(p.book, p.book_names or obook.CLASSIC, rng=self.rng)

    def set_opener(self, choice):
        """The opener the user picked for this AI (openbook.AUTO keeps its own)."""
        self.follow.set_choice(choice)

    def start(self, obs, deep=False):
        return TSearchSession(self, obs, deep)

    def decide(self, obs, budget_ms=None):
        budget = self.think_ms if budget_ms is None else budget_ms
        t_end = time.perf_counter() + budget / 1000.0
        try:
            s = self.start(obs)
            while s.step():
                if time.perf_counter() >= t_end:
                    break
            d = s.best()
            if d is None:
                raise RuntimeError("no decision")
            return d
        except Exception as e:      # a failed search must never stop the game
            return fallback_tdecision(obs, note=f"fallback after error: {e}")

    def choose(self, obs):
        return self.decide(obs).move

    def scaled(self, factor: float) -> "TetrisSearchAI":
        p = replace(self.preset, width=max(1, int(self.preset.width * factor)),
                    think_ms=max(20, int(self.preset.think_ms * factor)))
        ai = TetrisSearchAI(p)
        ai.w, ai.w_puyo = self.w.copy(), self.w_puyo.copy()
        ai.follow = self.follow
        return ai


def warmup():
    tc.warmup()
    bc.warmup()
    from .engine import TObs
    from .rules import TetrisRules
    o = TObs()
    o.board = tc.new_board()
    o.piece, o.queue, o.hold, o.can_hold = T, [0, 1, 2, 3, 4], -1, True
    o.b2b, o.combo, o.pending, o.incoming, o.solo = 0, -1, 0, 0, True
    o.rules = TetrisRules()
    o.bag_left = None
    o.opp_kind, o.opp_height, o.opp_pending = None, 0, 0
    TetrisSearchAI(TPreset(width=2, depth=2, futures=1, extend=1)).decide(o, 1000)
    TetrisSearchAI(TPreset(width=2, depth=2, noise=1.0)).decide(o, 1000)
    run_beam(o, [T, 0], 2, 2, weight_vector())
