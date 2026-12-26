"""The search AI: exact simulation of the visible pairs, beam search over sampled futures and a
decision layer that chooses between building, firing, countering, killing and surviving."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict, replace
import multiprocessing
import os

import numpy as np

from .. import core
from ..rules import W, H, MOVE_X, MOVE_ROT, Timing, Rules
from . import search_core as sc
from . import forms
from . import levels
from .base import Agent, Session, Decision, fallback_decision

ALL_CLEAR_POINTS = 2100
# The match's pace (Obs.link_frames / Obs.move_frames) decides how many pairs the opponent places
# while a chain resolves or before garbage lands; these defaults serve observations without it.
LINK_FRAMES = Timing().link_frames()   # roughly how long one link of a chain takes to pop and settle
MOVE_FRAMES = Timing().move_frames()   # roughly how long a player takes to place one pair
FIRST_STRIKE_MARGIN = 30   # garbage that must remain on the opponent to fire first without a kill
CROWD_SLACK = 8         # blobs past the crowd limit at which a style fires regardless
# When a preset that judges for itself (fire_score 0, verify) fires its chain: shares of what building on promises
# (GROWN) and of the best answer the opponent can be expected to build while the chain resolves (AHEAD). Read off
# 13,400 randomized trials in which a coin decided between firing now and building on: with the chain grown, firing
# wins 18-27 points more often from 0.95 of their answer up; with a chain still growing it wins 24-60 points less
# often below 1.05 and about as often above
KILL_GROWN, KILL_AHEAD = 0.85, 1.3     # a chain that buries them is fired once it is that grown or that far ahead
FIRE_AHEAD = 0.95                      # any other needs this and to be grown (Preset.grow_ratio)
FULL_GROWN = 1.2                       # on a crowded field: nothing better is coming, whatever they can answer
# moves ahead the opponent's answer is searched: with 82-frame links a 7-chain resolves over ~12 placements
RESPONSE_DEPTH = 12


def pace(o):
    """(frames per chain link, frames per placement) of the match an observation comes from."""
    return int(getattr(o, "link_frames", LINK_FRAMES) or LINK_FRAMES), int(getattr(o, "move_frames", MOVE_FRAMES) or MOVE_FRAMES)


def resolve_turns(o, chain, wait=0):
    """Placements the opponent makes before a chain of `chain` links fired `wait` moves from now
    has resolved and its garbage could fall: the placement it fires on, plus those during its links."""
    link, move = pace(o)
    return int(wait + 1 + (int(chain) * link) // move)


def after_chain(board):
    """A field as it stands once its running chain is over. An observation shows the opponent's in the middle of it,
    with groups about to pop and blobs in the air, while the garbage it makes is already in incoming_final."""
    b = np.array(board, dtype=np.int8, order="C")
    mark, fall = np.zeros((2, W, H), dtype=np.int8)
    core.gravity(b, fall)
    core.resolve(b, mark, fall, np.zeros(4, dtype=np.int32), 0)
    return b


WAIT_GAIN = 1.0         # under attack, keep building only if the expected later chain beats this x now
READY = 0.6             # what a chain that could be fired at once adds to a building move while they are loaded
# a falling-block (Tetris) opponent: it places a piece about every TETRIS_PIECE_FRAMES frames between line clears (Strong;
# 41 frames with them) and cancels/sends about TETRIS_ATTACK_PER_PIECE lines per piece, NUISANCE_PER_LINE nuisance each
# (Puyo Puyo Tetris 2)
TETRIS_PIECE_FRAMES = 32
TETRIS_ATTACK_PER_PIECE = 0.55
TETRIS_ANSWER_PER_PIECE = 0.67      # ... and this many while a chain of ours falls on them (tuned, see below)
NUISANCE_PER_LINE = 4
# An attack a Tetris player has sent falls after our next placement; one still stored on their side goes out when their
# combo ends: the chances that it falls after the 2nd, 3rd or 4th placement (measured against Strong: 1st 7%, 2nd 47%,
# 3rd 21%, later 25%). Letting it all fall at once won 42% of 1,536 games against Tetris, this 55%
STORED_FALLS = (0.55, 0.25, 0.20)
# They dig and cancel while a chain falls on them. Below this share of the chain that building on promises, a kill needs
# this much garbage to spare. From 10,000 games in which a coin decided between firing and building on; with "big enough"
# (4,500 points) no longer a reason to fire, it won 66.8% of 2,048 games against Tetris in place of 57.6%
TETRIS_GROWN, TETRIS_SPARE = 0.40, 30
# How a Puyo AI builds and fires against a falling-block (Tetris) player, who is faster and sends many small attacks:
# towers up the sides with the edges higher than the centre, tall columns tolerated, the spawn column kept well clear
# (w4-w9), and it fires what buries them, what cannot grow much more, or what a crowded field needs gone.
# Applied when the opponent plays Tetris and the preset's tetris_defence is on; a weight a personality has changed
# itself is kept. All of these numbers were tuned at once on 22,400 pairs of games against Tetris Strong
# (tools/tune_matches.py) and then won 70.5% of 2,048 other games in place of 63.6%.
VS_TETRIS_WEIGHTS = {4: 4.5, 5: 1930.0, 6: 64.0, 7: 32.0, 8: 12.0, 9: 45.0}
# ... and by the levels that use the tuned weights (Hard and up). With them Normal would score 82% against Tetris
# Normal, far from its place between Easy and Hard
VS_TETRIS_TUNED = {1: 0.98, 2: 240.0, 3: 99.0, 13: 17.2, 14: 0.38, 16: 1.1, 17: 1130.0, 18: 1.21, 24: 52.0, 29: 215.0,
                   30: 160.0, 31: 33.0, 34: 25.8, 35: 640.0, 36: -8.6}
VS_TETRIS_PRESET = dict(garbage_sim=True, absorb_rows=2, fire_score=0, crowd=45, grow_ratio=1.15)
# Against a Puyo player the levels with tuned weights judge by these instead of search_core.TUNED, which was found in solo
# games. Tuned on 40,300 games of Strong against itself with a small search. On new games against itself without them Hard
# won 54.2 +-1.1% (2,048) and Chain builder 54.6 +-1.6% (1,024, small search); no clear difference for Strong (51.3 +-1.8%
# of 768), Opener master and Aggressive. Alone they build chains 6% smaller, so solo play keeps the others
VS_PUYO_TUNED = {1: 1.06, 2: 264.0, 3: 83.0, 4: 3.4, 5: 74.0, 6: 27.2, 7: 197.0, 8: 272.0, 9: 25.2, 13: 20.4, 14: 0.205,
                 16: 0.0, 17: 807.0, 18: 1.37, 24: 55.5, 29: 125.0, 30: 313.0, 31: 33.6, 34: 30.7, 35: 699.0, 36: -8.7}
MAX_DROP = Rules().max_garbage_drop


@dataclass
class Preset:
    key: str = "normal"
    label: str = "Normal"
    about: str = ""
    lookahead: int = 3        # visible pairs it actually uses (1-3)
    width: int = 16           # beam width
    depth: int = 5            # plies searched in sampled futures (visible + random pairs)
    futures: int = 2          # random futures averaged; 0 = visible pairs only
    think_ms: int = 120       # upper bound on thinking time per move
    fire_score: int = 0       # fire as soon as a chain worth this is available (0 = judge by growth)
    grow_ratio: float = 1.15  # keep building while the expected chain is this much bigger
    harass: float = 0.0       # tendency to send small attacks (0-1)
    noise: float = 0.0        # evaluation noise in points (weaker play)
    blunder: float = 0.0      # chance of a random move
    variety: float = 0.0      # building moves within this share of the best value count as equal and one is
                              # picked at random. Off: Puyo AIs already differ through their sampled futures
                              # and noise (Strong vs itself: 0 of 32 games identical), and 0.005 scored 43%
                              # against Strong without it (128 games)
    counter: bool = True
    kill: bool = True
    crowd: int = 56           # fire when this many blobs are on the board
    verify: bool = False      # fire first only when the opponent's best answer is not enough
    resp_width: int = 20      # beam width when estimating the opponent's answer
    resp_samples: int = 3     # sampled futures for that estimate
    garbage_sim: bool = False  # drop the incoming garbage onto the searched boards when it is due
    # tactics from player guides (all off in the built-in presets unless measured to help)
    all_clear_value: float = 0.0  # points a line that clears the whole field is worth to it (0 = not sought)
    absorb_rows: int = 0      # take incoming garbage up to this many rows instead of countering, while safe
    followup: bool = False    # follow-up attacks: count the garbage already on its way to the opponent
    crush_moves: int = 0      # early crush: in its first N moves, fire a chain the opponent cannot answer
    crush_garbage: int = 12   # ... if it sends at least this much garbage
    ac_caution: float = 0.0   # 0-1: treat the opponent's all-clear bonus as a threat to stay fire-ready for
    harass_min: int = 6       # smallest harassment worth sending (garbage)
    harass_max_chain: int = 3  # longest chain it fires as harassment
    openers: tuple = ()       # named openers (forms.OPENERS) it may build in the opening; one is picked per game
    opener_value: float = 1000.0  # value per cell of the chosen opener while the field is young: at 1000 the form is
                                  # finished in 57-100% of games (0-57% at 150) for the same strength; 1500 costs some.
                                  # The shallow searches of Easy and Normal score 5-6 points less at 1000 than
                                  # at 400 (640 games each)
    tetris_defence: bool = False  # against a Tetris opponent: vertical, spawn-safe building (VS_TETRIS_*).
                                  # Measured with Strong: 53% -> 66% against Tetris Hard, 33% -> 35% against
                                  # Tetris Strong (and games last ~40% longer); on from Normal up
    risk_aversion: float = 0.0    # -1..1: 0 = pure average over sampled futures; >0 blends in the worst
                                  # third (lower-tail CVaR, cautious); <0 blends in the best third
                                  # (upper-tail CVaR, risk-seeking / chases high-upside futures)
    nn_bot: str = ""              # optional trained Puyo NN bot ID (BotStore) for hybrid leaf/value guidance
    nn_weight: float = 0.0        # eval points per unit of NN value guidance added to building moves (0 = off)
    cheat: bool = False           # desktop only: peek further ahead in the real queue (o.cheat_pairs)
    tuned: float = 0.0            # how far it judges by the tuned weights (search_core.TUNED, VS_PUYO_TUNED,
                                  # VS_TETRIS_TUNED): 0 = by the earlier ones, 1 = by those alone (Hard and up)
    dither: tuple = ()            # settings raised on a share of the moves: (name, value, share) (levels.py)

    def to_dict(self):
        return asdict(self)

    def weights(self, tuned=sc.TUNED) -> np.ndarray:
        """The evaluation weights this preset starts from; tuned: the set they lean towards."""
        w = sc.default_weights()
        for i, v in tuned.items():
            w[i] = (1.0 - self.tuned) * w[i] + self.tuned * v
        return w


PRESETS = {p.key: p for p in [
    Preset("beginner", "Beginner", "Looks one pair ahead, pops whatever it can, makes mistakes.",
           lookahead=1, width=4, depth=1, futures=0, think_ms=30, fire_score=40, noise=500.0,
           blunder=0.12, counter=False, kill=False, crowd=44, opener_value=400.0),
    Preset("easy", "Easy", "Two pairs ahead, fires small chains early.",
           lookahead=2, width=8, depth=2, futures=0, think_ms=50, fire_score=900, noise=150.0,
           blunder=0.04, kill=False, crowd=50, opener_value=400.0),
    Preset("normal", "Normal", "Sees all three pairs and waits for its moment, but searches shallowly and slips.",
           lookahead=3, width=6, depth=3, futures=0, think_ms=80, noise=600.0, blunder=0.08, crowd=46,
           verify=True, resp_width=8, resp_samples=2, garbage_sim=True, tetris_defence=True, opener_value=400.0),
    Preset("hard", "Hard", "Strong's judgement with a small, quick search.",
           lookahead=3, width=24, depth=8, futures=4, think_ms=120, grow_ratio=1.1, crowd=60, verify=True,
           noise=120.0, resp_width=10, resp_samples=2, garbage_sim=True, tetris_defence=True, tuned=1.0),
    Preset("strong", "Strong", "Deep search over many futures; builds big and fires on judgement.",
           lookahead=3, width=128, depth=12, futures=12, think_ms=500, grow_ratio=1.08, crowd=64, verify=True,
           garbage_sim=True, tetris_defence=True, tuned=1.0),
    Preset("aggressive", "Aggressive", "Harasses with quick small chains.",
           lookahead=3, width=96, depth=11, futures=10, think_ms=400, fire_score=9000, harass=0.8,
           grow_ratio=1.25, crowd=52, verify=True, garbage_sim=True, tetris_defence=True, tuned=1.0),
    Preset("builder", "Chain builder", "Patient: maximises the main chain and fires only when it must.",
           lookahead=3, width=144, depth=12, futures=12, think_ms=600, grow_ratio=1.04, crowd=68, verify=True,
           garbage_sim=True, tetris_defence=True, tuned=1.0),
    # against Strong: 41-23 (64%). In a live game it thinks for about 90 ms a move, during which the pair already
    # falls: a still bigger search would cost it pace
    Preset("max", "Maximum", "Widest and deepest search; slow.",
           lookahead=3, width=256, depth=13, futures=16, think_ms=900, grow_ratio=1.08, crowd=64, verify=True,
           garbage_sim=True, tetris_defence=True, tuned=1.0),
    # Strong's search with a named opener each game, picked at random from every form in forms.OPENERS (Puyo
    # Nexus boards). Openers change the style, not the strength (against the same difficulty without them, 640
    # games each: 46% at 5, 47-50% from 7 up), so the other levels do not use them
    Preset("openers", "Opener master", "Opens with a different named form every game: "
           "GTR family, Yayoi, Meri, Fron, LLR, Kamaitachi, Kanto and more.",
           lookahead=3, width=96, depth=11, futures=10, think_ms=400, grow_ratio=1.08, crowd=64, verify=True,
           garbage_sim=True, tetris_defence=True, tuned=1.0,
           openers=("New GTR", "Sullen GTR", "Misuken GTR", "Raised GTR", "Yayoi", "Meri", "Fron", "LLR",
                    "L-shaped base", "Kamaitachi", "Kanto", "DT base", "Flat stacking", "Submarine")),
    Preset("cheater", "Cheater", "Desktop only: peeks 12 pairs ahead in the real queue (and the opponent's "
           "queue) for exact chain planning with no guesswork.",
           lookahead=12, width=256, depth=12, futures=0, think_ms=900, grow_ratio=1.04, crowd=64, verify=True,
           resp_width=32, resp_samples=1, garbage_sim=True, tetris_defence=True, cheat=True, tuned=1.0),
]}
PRESET_ORDER = ["beginner", "easy", "normal", "hard", "strong", "aggressive", "builder", "openers", "max", "cheater"]


def _restyle(p, s):
    """What a playing style changes on a preset of any difficulty."""
    if s.key == "openers":
        return dict(openers=s.openers)
    if s.key == "builder":
        return dict(grow_ratio=s.grow_ratio, crowd=max(p.crowd, s.crowd))
    return dict(harass=s.harass, grow_ratio=s.grow_ratio, crowd=min(p.crowd, s.crowd),
                fire_score=p.fire_score or s.fire_score,       # (weak levels fire even smaller chains)
                dither=tuple((k, s.fire_score if k == "fire_score" else v, share) for k, v, share in p.dither))


# (difficulty, position between the named levels), from paired games between near positions (1,024 a pair from 5.8 up).
# Checked on new games (2,048 a step up to 8, 512 and 320 above, no time limit): each whole step wins 72-79% against the
# step below, about 190 rating points
SCALE = levels.Scale(PRESETS, ("beginner", "easy", "normal", "hard", "strong", "max"),
                     ((1.00, 0), (1.96, 0.05), (2.33, 0.12), (2.58, 0.25), (3.88, 0.55), (4.61, 1), (4.70, 1.55),
                      (5.83, 2), (6.59, 2.35), (6.92, 2.43), (8.52, 3), (8.97, 3.35), (9.63, 4), (10.00, 5)),
                     ("aggressive", "builder", "openers"), _restyle, step=190, hard=1550)


class _Scratch:
    def __init__(self):
        self.hs = np.zeros(W, dtype=np.int32)
        self.grp = np.empty(W * H, dtype=np.int16)
        self.wb = np.empty((W, H), dtype=np.int8)
        self.mark = np.zeros((W, H), dtype=np.int8)
        self.fall = np.zeros((W, H), dtype=np.int8)
        self.info = np.zeros(4, dtype=np.int32)
        self.pot = np.zeros(sc.N_POT, dtype=np.int32)


def find_trigger(board, colors=4, max_extra=3):
    """The group that would start the biggest chain. Returns None or a dict with score, chain,
    need (blobs missing), x, colour and cells (the existing blobs of the trigger group)."""
    s = _Scratch()
    b = np.ascontiguousarray(board, dtype=np.int8).copy()
    core.get_heights(b, s.hs)
    sc.potential(b, s.hs, colors, max_extra, s.grp, s.wb, s.mark, s.fall, s.info, s.pot)
    score, chain, need, x, col = (int(v) for v in s.pot[:5])
    if score <= 0:
        return None
    h = int(s.hs[x])
    for k in range(need):
        b[x, h + k] = col
    n = core.group_size_at(b, x, h, s.grp)
    cells = [(int(g) // 16, int(g) % 16) for g in s.grp[:n]]
    cells = [(cx, cy) for cx, cy in cells if not (cx == x and cy >= h)]
    # how many of the equally likely pair types would fire (most of) it if they came next
    ps = np.zeros((6, 6), dtype=np.int32)
    pcn = np.zeros((6, 6), dtype=np.int32)
    sc.pair_fires(np.ascontiguousarray(board, dtype=np.int8), colors, ps, pcn)
    outs = 0
    for a in range(1, colors + 1):
        for c in range(a, colors + 1):
            if ps[a, c] >= 0.7 * score:
                outs += 1 if a == c else 2
    return dict(score=score, chain=chain, need=need, x=x, color=col, cells=cells,
                outs=outs, pair_types=colors * colors)


class _Beam:
    """Output buffers of one beam_search call."""

    def __init__(self):
        self.val = np.zeros(22)
        self.pot = np.zeros((22, 3), dtype=np.int32)
        self.path = np.zeros((22, sc.MAX_DEPTH), dtype=np.int8)
        self.fire = np.zeros(22, dtype=np.int32)
        self.fchain = np.zeros(22, dtype=np.int32)
        self.fdepth = np.zeros(22, dtype=np.int32)
        self.fpath = np.zeros((22, sc.MAX_DEPTH), dtype=np.int8)

    def run(self, board, pairs, depth, width, wts, colors, gdrop=None, gperm=None):
        return sc.beam_search(board, pairs, depth, width, wts, colors, self.val, self.pot, self.path,
                              self.fire, self.fchain, self.fdepth, self.fpath,
                              sc.NO_GARBAGE if gdrop is None else gdrop, sc.GPERM if gperm is None else gperm)

    def resume(self, front, pairs, start_d, end_d, width, wts, colors, gdrop=None, gperm=None):
        return sc.beam_resume(front.boards, front.first, front.acc, front.acb, front.path, front.n,
                              front.beam.val, front.beam.pot, front.beam.path, front.beam.fire,
                              front.beam.fchain, front.beam.fdepth, front.beam.fpath,
                              pairs, start_d, end_d, width, wts, colors,
                              self.val, self.pot, self.path, self.fire, self.fchain, self.fdepth, self.fpath,
                              sc.NO_GARBAGE if gdrop is None else gdrop, sc.GPERM if gperm is None else gperm)


class _Frontier:
    """Saved beam state after the deterministic visible plies, reused across all sampled futures."""

    def __init__(self, width, beam=None):
        self.boards = np.empty((width, sc.NW), dtype=np.uint64)     # bitboards (bits.py)
        self.first = np.zeros(width, dtype=np.int8)
        self.acc = np.zeros(width, dtype=np.int32)
        self.acb = np.zeros(width)
        self.path = np.full((width, sc.MAX_DEPTH), -1, dtype=np.int8)
        self.beam = _Beam() if beam is None else beam
        self.n = 0
        self.width = width

    def build(self, board, pairs, depth, wts, colors, gdrop=None, gperm=None):
        _, self.n = sc.beam_prefix(board, pairs, depth, self.width, wts, colors,
                                   self.beam.val, self.beam.pot, self.beam.path, self.beam.fire,
                                   self.beam.fchain, self.beam.fdepth, self.beam.fpath,
                                   sc.NO_GARBAGE if gdrop is None else gdrop,
                                   sc.GPERM if gperm is None else gperm,
                                   self.boards, self.first, self.acc, self.acb, self.path)
        return self.n


_FUT_POOL: ThreadPoolExecutor | None = None
_NN_CACHE: dict[str, tuple | None] = {}


def _load_nn_evaluator(bot_id: str):
    """Lazily load and cache (net, device, feat) for a trained Puyo NN bot, or None if unavailable."""
    if not bot_id:
        return None
    if bot_id in _NN_CACHE:
        return _NN_CACHE[bot_id]
    try:
        import torch
        from ..nn.store import BotStore
        from ..nn.model import make_net, pick_device
        store = BotStore()
        meta = store.load_meta(bot_id)
        if not meta or meta.get("arch", {}).get("game") == "tetris":
            _NN_CACHE[bot_id] = None
            return None
        best = int(meta.get("best", 0))
        if best <= 0:
            _NN_CACHE[bot_id] = None
            return None
        wpath = store.path(bot_id) / "versions" / f"v{best:04d}.pt"
        if not wpath.exists():
            _NN_CACHE[bot_id] = None
            return None
        dev = pick_device()
        net = make_net(meta["arch"]).to(dev).eval()
        ckpt = torch.load(wpath, map_location=dev, weights_only=False)
        net.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
        val = (net, dev, int(net.feat))
        _NN_CACHE[bot_id] = val
        return val
    except Exception:
        _NN_CACHE[bot_id] = None
        return None


THREADS: int | None = None        # process-wide override of the futures thread count (benchmarks set this)


def _default_threads() -> int:
    """Use worker threads in live/main-process play (beam_search/beam_resume are nogil=True),
    but stay single-threaded inside ProcessPoolExecutor benchmark workers to avoid oversubscription,
    unless THREADS overrides it."""
    if THREADS is not None:
        return max(1, int(THREADS))
    if multiprocessing.current_process().name != "MainProcess":
        return 1
    return min(8, os.cpu_count() or 1)


def _fut_pool() -> ThreadPoolExecutor:
    global _FUT_POOL
    if _FUT_POOL is None:
        n = max(min(8, os.cpu_count() or 1), THREADS or 1)
        _FUT_POOL = ThreadPoolExecutor(max_workers=n, thread_name_prefix="puyo-fut")
    return _FUT_POOL


class SearchSession(Session):
    """One decision, in steps: the visible pairs first (_root), then sampled futures (_futures), each time followed by
    _decide. So best() has an answer at any time, and a better one the longer it was given."""
    waits_for_stored = True        # an attack stored on a Tetris player's side falls later than one that was sent

    def __init__(self, ai, obs, deep=False):
        self.ai = ai
        self.p = levels.this_move(ai.preset, ai.rng)
        self.o = obs
        self.rng = ai.rng
        self.wts = ai.weights
        self.vs_tetris = getattr(obs, "opp_kind", None) == "tetris"
        if self.p.tetris_defence and self.vs_tetris:
            self.p = replace(self.p, **VS_TETRIS_PRESET)
            self._judge_by(VS_TETRIS_TUNED, VS_TETRIS_WEIGHTS)
        elif not (self.vs_tetris or obs.solo or obs.score_battle):
            self._judge_by(VS_PUYO_TUNED)
        self.max_futures = self.p.futures * (4 if deep else 1) if self.p.depth > self.p.lookahead else 0
        if deep and self.p.futures == 0:
            self.max_futures = 0
        self.stage = 0
        self.strata = None
        self._resp = {}
        self._opp_after = None
        self._front = None
        self._front_ok = False
        t = getattr(ai, "threads", None)
        self._workers = _default_threads() if t is None else max(1, int(t))
        self.n_fut = 0
        self.fut_sum = np.zeros(22)
        self.fut_pot = np.zeros(22)
        self.fut_chain = np.zeros(22)
        self.fut_adj = np.zeros(22)
        self.fut_fire = np.zeros(22)
        self.fut_vals = []
        self.fut_fires = []
        self.fut_dead = np.zeros(22)
        self._nn_bonus = None
        self.deadline = 0
        self.fut_cnt = np.zeros(22)
        self.noise = self.rng.normal(0.0, self.p.noise, 22) if self.p.noise > 0 else np.zeros(22)
        self.blunder = self.p.blunder > 0 and self.rng.random() < self.p.blunder
        self.poke = self.rng.random() if self.p.harass > 0 else 1.0      # one roll per placement: harass or not
        self._best = None
        self.board = np.ascontiguousarray(obs.board, dtype=np.int8)

    # ------------------------------------------------------------------ work
    def _judge_by(self, tuned, every_level={}):
        """The evaluation weights for this opponent, except where a personality has its own (a weight that is not the
        preset's any more was set by one)."""
        new = self.p.weights(tuned)
        for i, v in every_level.items():
            new[i] = v
        self.wts = np.where(self.wts == self.p.weights(), new, self.wts)

    def step(self):
        if self.stage == 0:
            self._root()
            self.stage = 1
            self._best = self._decide()
            return self.n_fut < self.max_futures
        if self.n_fut >= self.max_futures:
            return False
        rem = self.max_futures - self.n_fut
        self._futures(min(rem, self._workers))
        self._best = self._decide()
        return self.n_fut < self.max_futures

    def best(self):
        if self._best is None:
            self.step()
        d = self._best
        op = self.ai.opener
        if d is not None and op and int(core.count_blobs(self.board)) < int(self.wts[28]) and "opener" not in d.note:
            d.note = f"opener: {op}" + (f"; {d.note}" if d.note else "")
        return d

    def _root(self):
        """Everything that can be known exactly: the result of each placement, the garbage on its way and when it lands,
        the beam search over the visible pairs, what the first unseen pair could fire, and the opponent's field."""
        o, p = self.o, self.p
        colors = o.colors
        s = _Scratch()
        cheat_pairs = getattr(o, "cheat_pairs", None) if p.cheat else None
        src_pairs = cheat_pairs if cheat_pairs else o.pairs
        max_la = min(len(src_pairs), sc.MAX_DEPTH) if cheat_pairs else min(len(src_pairs), 3)
        self.la = max(1, min(p.lookahead, max_la))
        self.pairs = np.array(src_pairs[:self.la], dtype=np.int8)
        ca, cc = self.pairs[0]
        self.r_legal = np.zeros(22, dtype=np.int8)
        self.r_score = np.zeros(22, dtype=np.int32)
        self.r_chain = np.zeros(22, dtype=np.int32)
        self.r_eval = np.zeros(22)
        self.r_pot = np.zeros((22, 3), dtype=np.int32)
        self.r_flags = np.zeros(22, dtype=np.int8)
        self.r_boards = np.zeros((22, W, H), dtype=np.int8)
        sc.root_moves(self.board, ca, cc, self.wts, colors, self.r_legal, self.r_score, self.r_chain,
                      self.r_eval, self.r_pot, self.r_flags, self.r_boards)
        # this board now
        self.hs = np.zeros(W, dtype=np.int32)
        core.get_heights(self.board, self.hs)
        wb = self.board.copy()
        sc.evaluate(wb, self.hs, self.wts, colors, s.grp, s.wb, s.mark, s.fall, s.info, s.pot)
        self.cur_pot = (int(s.pot[0]), int(s.pot[1]), int(s.pot[2]))
        self.count = int(core.count_blobs(self.board))
        # the incoming garbage, placement by placement, if the searched boards should receive it
        # use conservative move duration (1.25x nominal: actual turns average ~60 frames vs 48 nominal)
        # so we never overestimate how many moves remain before incoming garbage lands
        def_move = max(1, int(round(pace(o)[1] * 1.25)))
        self.gdrop = None
        self.stored = 0
        if p.garbage_sim and not o.solo and not o.score_battle and o.incoming_final > 0:
            if self.waits_for_stored and self.vs_tetris:
                self.stored = int(o.incoming_final - o.pending)
                self.gdrop = sc.garbage_schedule(o.pending, o.incoming_final, 1, 1, MAX_DROP)
            else:
                self.gdrop = sc.garbage_schedule(o.pending_ready, o.incoming_final, o.opp_eta, def_move, MAX_DROP)
        # garbage on its way: the moves left before it lands (0 = none)
        if not o.solo and not o.score_battle and o.incoming_final > 0 and p.counter:
            self.deadline = 1 if o.pending_ready > 0 else 1 + o.opp_eta // def_move
        # The sampled futures end when that garbage lands if it lands after the visible pairs, because they then tell
        # what can be fired in time (_decide). Garbage landing sooner just falls on the searched boards: a Tetris player
        # has some on its way half of the time, and looking only 3 moves ahead then lost 4 games more in 100
        self.depth = min(p.depth, sc.MAX_DEPTH)
        if self.deadline > self.la:
            self.depth = min(self.depth, self.deadline)
        # visible pairs, exactly (and reuse the depth-vis frontier across sampled futures whenever
        # no garbage lands at random, in place or time, during the visible plies)
        self.vis = _Beam()
        vis_w = max(p.width, 24 if self.la > 1 else 1)
        fvis = min(self.la, self.depth)
        self._front_ok = (self.max_futures > 0 and fvis > 0 and self.depth > fvis and self.stored <= 0
                          and (self.gdrop is None or all(int(self.gdrop[d]) % W == 0 for d in range(fvis))))
        if self._front_ok and fvis == self.la and p.width == vis_w:
            self._front = _Frontier(p.width, beam=self.vis)
            self._front.build(self.board, self.pairs, self.la, self.wts, colors, self.gdrop)
        else:
            self.vis.run(self.board, self.pairs, self.la, vis_w, self.wts, colors, self.gdrop)
        # if garbage lands before the last visible pair, also capture counters that fire in time
        # (a bigger chain at depth 2 would otherwise overwrite an in-time depth-1 counter in vis.fire)
        self.vis_urgent = None
        if 1 < self.deadline < self.la:
            self.vis_urgent = _Beam()
            self.vis_urgent.run(self.board, self.pairs[:self.deadline], self.deadline, max(p.width, 24),
                                self.wts, colors, self.gdrop)
        self._unseen()
        # the opponent
        self.opp_need = 999
        self.opp_counter = 0
        self.opp_pot = (0, 0)
        if not o.solo and not o.score_battle and (p.kill or p.harass > 0) and self.vs_tetris:
            # no Puyo field to read: the nuisance that tops them out comes from the room left in their
            # field; what they can answer quickly is what a few pieces of line clears cancel
            self.opp_need = max(6, int(getattr(o, "opp_room", 0)))
            self.opp_counter = int(4 * TETRIS_ATTACK_PER_PIECE * NUISANCE_PER_LINE)
        elif not o.solo and not o.score_battle and (p.kill or p.harass > 0):
            ob = self._opp_field()
            ohs = np.zeros(W, dtype=np.int32)
            core.get_heights(ob, ohs)
            self.opp_need = 6 * max(0, 12 - int(ohs[2]))
            wb = ob.copy()
            sc.evaluate(wb, ohs, self.wts, colors, s.grp, s.wb, s.mark, s.fall, s.info, s.pot)
            self.opp_pot = (int(s.pot[0]), int(s.pot[1]))
            bm = _Beam()
            bm.run(ob, np.array(o.opp_pairs[:2], dtype=np.int8), 2, 8, self.wts, colors)
            self.opp_counter = int(bm.fire.max()) // max(1, o.target_points)

    def _opp_field(self):
        if self._opp_after is None:
            self._opp_after = after_chain(self.o.opp_board)
        return self._opp_after

    def _opp_response(self, turns):
        """Points of the biggest chain the opponent can be expected to fire within `turns` moves.

        A chain takes time to resolve, and the opponent keeps building until its garbage lands. Their
        board is searched with the pairs they can see followed by sampled unseen pairs; the largest
        result over the samples is used, because underestimating the answer loses the game.
        """
        turns = int(max(1, min(turns, RESPONSE_DEPTH)))
        if turns in self._resp:
            return self._resp[turns]
        o = self.o
        if self.vs_tetris:
            # a falling-block player keeps clearing while the chain resolves; its attack cancels ours
            pieces = turns * pace(o)[1] / TETRIS_PIECE_FRAMES
            best = int(pieces * TETRIS_ANSWER_PER_PIECE * NUISANCE_PER_LINE) * max(1, o.target_points)
            self._resp[turns] = best
            return best
        ob = self._opp_field()
        opp_cheat = getattr(o, "opp_cheat_pairs", None) if self.p.cheat else None
        if opp_cheat:
            known = [tuple(pr) for pr in opp_cheat[:RESPONSE_DEPTH]]
        else:
            known = [tuple(pr) for pr in o.opp_pairs[:3]]
        samples = 1 if turns <= len(known) else max(1, self.p.resp_samples)
        width = max(4, self.p.resp_width)
        bm = _Beam()
        opp_wts = self.wts.copy()
        opp_wts[24] = 0.0
        best = 0
        for _ in range(samples):
            seq = self.rng.integers(1, o.colors + 1, size=(turns, 2)).astype(np.int8)
            for i in range(min(turns, len(known))):
                seq[i] = known[i]
            bm.run(ob, seq, turns, width, opp_wts, o.colors)
            best = max(best, int(bm.fire.max()))
        if o.opp_all_clear and best > 0:
            best += ALL_CLEAR_POINTS
        self._resp[turns] = best
        return best

    def _unseen(self):
        """What the first pair nobody can see yet could do, exactly, for each first move.

        Each first move's best line through the visible pairs is replayed; on the board it leaves,
        every pair type is tried in every placement. x_fire is the expected score of the best chain
        that pair fires, x_best the chain being waited for and x_outs the share of pairs that fire
        (most of) it. A chain only one specific pair can start scores low here.
        """
        self.x_fire = np.zeros(22)
        self.x_best = np.zeros(22)
        self.x_chain = np.zeros(22, dtype=np.int32)
        self.x_outs = np.zeros(22)
        self.x_ok = False
        if self.la < 3:
            return
        n = self.o.colors
        ps = np.zeros((6, 6), dtype=np.int32)
        pcn = np.zeros((6, 6), dtype=np.int32)
        wb = np.zeros((W, H), dtype=np.int8)
        iu = np.triu_indices(n)
        wgt = np.where(iu[0] == iu[1], 1.0, 2.0) / (n * n)
        for m in range(22):
            if not self.r_legal[m] or self.vis.val[m] < -1e17:
                continue
            sc.replay(self.board, self.pairs, self.vis.path[m], wb)
            sc.pair_fires(wb, n, ps, pcn)
            s = ps[1:n + 1, 1:n + 1][iu].astype(np.float64)
            best = float(s.max())
            self.x_fire[m] = float((s * wgt).sum())
            self.x_best[m] = best
            self.x_chain[m] = int(pcn[1:n + 1, 1:n + 1][iu][int(s.argmax())])
            self.x_outs[m] = float(wgt[s >= max(1.0, 0.7 * best)].sum()) if best > 0 else 0.0
        self.x_ok = True

    def _sample_future(self, idx, vis):
        """One way the game could go on: (the visible pairs and random ones after them, the garbage falling after each
        placement, the order in which a partial row fills the columns)."""
        o, depth = self.o, self.depth
        seq = np.zeros((depth, 2), dtype=np.int8)
        for i in range(vis):
            seq[i] = self.pairs[i]
        if depth > vis:
            seq[vis:] = self.rng.integers(1, o.colors + 1, size=(depth - vis, 2))
            # the first unseen pair is stratified: successive futures walk through every pair type
            if self.strata is None:
                self.strata = self.rng.permutation(o.colors * o.colors)
            k = int(self.strata[idx % len(self.strata)])
            seq[vis] = (k // o.colors + 1, k % o.colors + 1)
        gdrop = self.gdrop
        if self.stored > 0:
            later = 1 + int(np.searchsorted(np.cumsum(STORED_FALLS[:-1]), self.rng.random(), side="right"))
            gdrop = sc.garbage_schedule(o.pending, o.incoming_final, later, 1, MAX_DROP)
        gperm = None if gdrop is None else self.rng.permutation(W).astype(np.int8)
        return seq, gdrop, gperm

    def _record_future(self, bm):
        # A future is worth what its best line leaves standing, or the chain it manages to fire on
        # the way if that is more: chains whose trigger colour does not turn up fire in fewer futures.
        val = bm.val.copy()
        later = np.where(bm.fdepth >= 1, bm.fire, 0).astype(np.float64)
        if self.wts[18] > 0.0:
            val = np.where(later > 0, np.maximum(val, self.wts[18] * later), val)
        ok = val > -1e17
        self.fut_sum[ok] += val[ok]
        self.fut_pot[ok] += bm.pot[ok, 0]
        self.fut_chain[ok] += bm.pot[ok, 1]
        self.fut_adj[ok] += np.maximum(bm.pot[ok, 2], later[ok])
        self.fut_fire += later
        self.fut_vals.append(val)
        self.fut_fires.append(later)
        if self.gdrop is not None:
            self.fut_dead += (val <= sc.DEAD_VAL + 1.0) & ok
        self.fut_cnt[ok] += 1
        self.n_fut += 1

    def _futures(self, count):
        """Search `count` more sampled futures, at once on several threads if there are more than one."""
        width, colors = self.p.width, self.o.colors
        vis = min(self.la, self.depth)            # pairs this AI knows for certain
        samples = [self._sample_future(self.n_fut + i, vis) for i in range(count)]
        if self._front_ok and self._front is None:
            self._front = _Frontier(width)
            self._front.build(self.board, samples[0][0][:vis], vis, self.wts, colors, self.gdrop)

        def search(sample):
            seq, gdrop, gperm = sample
            bm = _Beam()
            if self._front_ok:
                bm.resume(self._front, seq, vis, self.depth, width, self.wts, colors, gdrop, gperm)
            else:
                bm.run(self.board, seq, self.depth, width, self.wts, colors, gdrop, gperm)
            return bm

        for bm in map(search, samples) if count == 1 else _fut_pool().map(search, samples):
            self._record_future(bm)

    # ------------------------------------------------------------------ decision
    def _decide(self) -> Decision:
        """The move for everything searched so far. The first rule that applies decides, in this order:

          a careless slip (weak levels); a chain that wins a score battle; garbage on its way (counter it, survive it
          or wait); the levels that judge for themselves: kill, fire a grown chain, fire on a crowded field; the same
          for the others and against Tetris players: kill, all clear, early crush, crowded field, chain big enough;
          a small attack; and if nothing speaks for firing, the best building move.

        Before the rules come the options: `now` are the chains this pair can fire, `later` those of the next visible
        pairs, bval what each building move is worth. Lesson 10 of docs/guide goes through it."""
        o, p = self.o, self.p
        tp = max(1, o.target_points)
        legal = [m for m in range(22) if self.r_legal[m]]
        if not legal:
            return fallback_decision(o, "no legal move")
        safe = [m for m in legal if not (self.r_flags[m] & 1)] or legal
        work = 1 + self.n_fut
        if self.blunder:
            m = safe[int(self.noise[0] * 7919) % len(safe)] if p.noise > 0 else safe[0]
            return Decision(move=m, intent="build", note="careless move", plan=[m], work=work, source=self.ai.name)

        bonus = ALL_CLEAR_POINTS if o.all_clear else 0
        rs, rc = self.r_score, self.r_chain
        vis = self.vis
        vu = self.vis_urgent
        now = [(m, int(rs[m]) + bonus, int(rc[m]), 0) for m in safe if rc[m] >= 1]
        later = [(m, int(vis.fire[m]) + (bonus if rc[m] == 0 else 0), int(vis.fchain[m]), int(vis.fdepth[m]))
                 for m in safe if vis.fire[m] > 0 and vis.fdepth[m] >= 1]
        urgent_later = ([(m, int(vu.fire[m]) + (bonus if rc[m] == 0 else 0), int(vu.fchain[m]), int(vu.fdepth[m]))
                         for m in safe if vu.fire[m] > 0 and vu.fdepth[m] >= 1]
                        if vu is not None else [])
        best_now = max(now, key=lambda t: t[1]) if now else None
        best_later = max(later, key=lambda t: t[1]) if later else None

        # building values: the mean over the sampled futures, or a mix with the mean of their worst / best third
        # (conditional value at risk) for personalities that avoid or seek risk
        risk = max(-1.0, min(1.0, float(p.risk_aversion)))
        if self.n_fut > 0:
            cnt = np.maximum(self.fut_cnt, 1)
            bval = np.where(self.fut_cnt > 0, self.fut_sum / cnt, -1e18)
            if risk != 0.0 and self.n_fut >= 2:
                vals_mat = np.stack(self.fut_vals, axis=0)
                a = abs(risk)
                for m in range(22):
                    if self.fut_cnt[m] >= 2:
                        col = vals_mat[:, m]
                        valid = col[col > -1e17]
                        k = max(1, len(valid) // 3)
                        if risk > 0.0:
                            tail = float(np.partition(valid, k - 1)[:k].mean())
                        else:
                            tail = float(np.partition(valid, len(valid) - k)[-k:].mean())
                        bval[m] = (1.0 - a) * bval[m] + a * tail
            bpot = self.fut_pot / cnt
            bchain = self.fut_chain / cnt
            badj = self.fut_adj / cnt
        else:
            bval = vis.val.copy()
            if self.la > 3 and self.wts[18] > 0.0:
                later_fire = np.where(vis.fdepth >= 1, vis.fire, 0).astype(np.float64)
                bval = np.where(later_fire > 0, np.maximum(bval, self.wts[18] * later_fire), bval)
            bpot = vis.pot[:, 0].astype(np.float64)
            bchain = vis.pot[:, 1].astype(np.float64)
            badj = np.maximum(vis.pot[:, 2], np.where(vis.fdepth >= 1, vis.fire, 0)).astype(np.float64)
        bval = bval + self.noise
        if self.x_ok and self.wts[14] > 0.0:
            # a chain that many of the unseen pairs can fire is worth more than one waiting for a
            # single pair type
            bval = bval + self.wts[14] * self.x_fire
        if self.ai.nn_eval is not None and p.nn_weight > 0.0 and self.n_fut >= self.max_futures:
            if self._nn_bonus is None:
                self._nn_bonus = self._eval_nn_bonus()
            if self._nn_bonus is not None:
                bval = bval + float(p.nn_weight) * self._nn_bonus
        build = [m for m in safe if rc[m] < 2 and bval[m] > -1e17]
        if bonus > 0:
            # do not accidentally spend an all-clear bonus on a 1-chain building move
            clean = [m for m in build if rc[m] == 0]
            if clean:
                build = clean
        best_build = max(build, key=lambda m: bval[m]) if build else None
        # what building on promises: the chain the sampled futures still hold or manage to fire, discounted where
        # its trigger depends on pairs that may not come
        exp_pot = max((float(badj[m]) for m in build), default=0.0)

        def fire(opt, intent, note):
            m, s, c, d = opt
            if d > 0:
                fp = vu.fpath[m] if (vu is not None and d < self.deadline and int(vis.fdepth[m]) != d) else vis.fpath[m]
                plan = [int(v) for v in fp if v >= 0] or [m]
            else:
                plan = [m]
            return Decision(move=m, intent=intent, chain=c, score=s, garbage=s // tp, plan=plan, value=float(s),
                            note=note + (f" (fires in {d + 1} moves)" if d > 0 else ""), work=work,
                            source=self.ai.name, candidates=self._cands(bval, build))

        versus = not o.solo and not o.score_battle
        # garbage our chain has to cancel first. What a Tetris player has stored cannot be cancelled before it is sent
        inc = 0 if not versus else int(o.pending) if self.vs_tetris else o.incoming_final
        fever = bool(getattr(o, "fever", False))      # garbage waits while placements keep popping
        waiting = False

        # -- stay fire-ready when the opponent is loaded: value what could be triggered right now
        threat = self.opp_pot[0] if versus else 0
        if inc > 0 and versus:
            threat = max(threat, inc * tp)
        if versus and o.opp_all_clear and p.ac_caution > 0:
            # their next chain, however small, carries the all-clear bonus (30 garbage)
            threat = max(threat, self.opp_pot[0] + p.ac_caution * ALL_CLEAR_POINTS)
        if threat >= 1500 and build:
            log_cap = float(self.wts[17])
            for m in build:
                ready = self.r_pot[m, 0] * (1.0 if self.r_pot[m, 2] <= 1 else 0.7)
                if self.x_ok:
                    # what the coming pairs can really fire: the two visible ones for certain,
                    # the first unseen one on average
                    real = max(float(vis.fire[m]) if vis.fdepth[m] >= 1 else 0.0, float(self.x_fire[m]))
                    ready = max(real, 0.5 * ready)
                rval = min(ready, 1.25 * threat)
                # keep fire-readiness on the same log scale as bval so it does not swamp chain growth
                if log_cap > 0.0 and rval > log_cap:
                    rval = log_cap * (1.0 + float(np.log(rval / log_cap)))
                bval[m] += READY * rval
            best_build = max(build, key=lambda m: bval[m])

        # -- score battle: win outright if a chain reaches the margin
        if o.score_battle and not o.solo and best_now is not None:
            margin = getattr(o, "score_margin", 0) or 0
            if margin and o.score + best_now[1] - o.opp_score >= margin:
                return fire(best_now, "kill", "this chain wins the score battle")

        # -- incoming garbage: counter or survive
        if inc > 0 and p.counter:
            rows = min(5, -(-inc // 6))
            lethal = int(self.hs[2]) + rows >= 12 or inc >= 30
            heavy = inc >= 12
            turns = max(1, self.deadline)
            # absorbing: a small attack on a low field is cheaper to take than to answer with chain
            absorb = not lethal and rows <= p.absorb_rows and int(self.hs[2]) + rows <= 9
            if (lethal or heavy or inc >= 6) and not absorb:
                opts = list(now) + [t for t in later if t[3] < turns] + [t for t in urgent_later if t[3] < turns]
                full = [t for t in opts if t[1] // tp >= inc]
                if full:
                    small = min(full, key=lambda t: (t[1], t[3]))
                    big = max(full, key=lambda t: (t[1], -t[3]))
                    keeps = small[3] == 0 and self.r_pot[small[0], 0] >= 0.6 * max(1, self.cur_pot[0])
                    if keeps and small[1] < 0.5 * big[1] and not lethal:
                        return fire(small, "counter", f"small chain cancels {inc} incoming and keeps the main chain")
                    return fire(big, "counter", f"offsets {inc} incoming, sends {max(0, big[1] // tp - inc)} back")
                if turns > self.la:
                    waiting = True      # their chain is still running: keep extending ours first
                    if self.n_fut > 0 and build and (lethal or heavy):
                        # Each sampled future says what could be fired before the garbage lands.
                        # Wait only while that is expected to beat what can be fired right now:
                        # a trigger that depends on pairs that may not come is not worth the risk.
                        exp_later = self.fut_fire / self.n_fut
                        if risk != 0.0 and self.n_fut >= 2:
                            fmat = np.stack(self.fut_fires, axis=0)
                            k = max(1, self.n_fut // 3)
                            a = abs(risk)
                            if risk > 0.0:
                                tail_f = np.partition(fmat, k - 1, axis=0)[:k].mean(axis=0)
                            else:
                                tail_f = np.partition(fmat, self.n_fut - k, axis=0)[-k:].mean(axis=0)
                            exp_later = (1.0 - a) * exp_later + a * tail_f
                        best_wait = max(float(exp_later[m]) for m in build)
                        big = max(opts, key=lambda t: (t[1], -t[3])) if opts else None
                        if (big is not None and big[1] // tp > 0 and turns <= p.depth
                                and big[1] >= WAIT_GAIN * best_wait):
                            return fire(big, "survive" if lethal else "counter",
                                        f"cannot cancel all {inc} incoming; waiting is expected to bring only "
                                        f"{int(best_wait):,} pts before it lands")
                        for m in build:
                            bval[m] = exp_later[m] + 0.02 * bval[m]
                        best_build = max(build, key=lambda m: bval[m])
                elif opts and (lethal or heavy):
                    # Tsu rules: what the chain does not cancel falls right after it, so it has to
                    # take off enough to matter
                    big = max(opts, key=lambda t: (t[1], -t[3]))
                    if big[1] // tp > 0 and (lethal or big[1] // tp * 2 >= inc):
                        return fire(big, "survive" if lethal else "counter",
                                    f"cannot cancel all {inc} incoming; reduces it by {big[1] // tp}")
                    if fever and o.pending_ready > 0 and now and int(self.hs[2]) + rows >= 12:
                        # Fever rules: a placement that pops holds the garbage back for another move;
                        # pop whatever spends least of the chain being built
                        stall = max(now, key=lambda t: (self.r_pot[t[0], 0], -t[1]))
                        return fire(stall, "survive", f"{inc} incoming would bury us; popping holds it back "
                                                      "for another move (Fever rules)")
                if lethal and not opts and not waiting:
                    # nothing pops: keep the spawn column as low as possible
                    def danger(m):
                        hs = np.zeros(W, dtype=np.int32)
                        core.get_heights(self.r_boards[m], hs)
                        return (int(hs[2]), -float(self.r_eval[m]))
                    m = min(safe, key=danger)
                    return Decision(move=m, intent="survive", plan=[m], work=work, source=self.ai.name,
                                    note=f"{inc} incoming and no chain available; keeping the spawn column low")

        # -- judging for itself: fire the best chain when it is grown enough for what the opponent can answer
        # (what waits for a Tetris player is off the room in their field, opp_need, already)
        pend = int(o.opp_pending) if (versus and p.followup and not self.vs_tetris) else 0
        tight = int(self.hs[2]) >= 10                  # the spawn cell is a pair away from being filled
        verify = versus and p.verify and self.opp_need < 999
        promise = max(exp_pot, best_later[1] if best_later else 0)
        judge = verify and not p.fire_score and best_build is not None and not self.vs_tetris
        if judge and best_now is not None and (not waiting or int(self.hs[2]) >= 11):
            score, chain = best_now[1:3]
            net, turns = score - inc * tp, resolve_turns(o, chain)
            answer = self._opp_response(turns)
            if (p.kill and net >= tp and net // tp + pend - answer // tp >= self.opp_need
                    and (tight or score >= KILL_GROWN * exp_pot or net >= KILL_AHEAD * answer)):
                return fire(best_now, "kill", f"{net // tp} garbage{f' on top of the {pend} already coming' if pend else ''}; "
                                              f"in the {turns} moves it takes to resolve, their best answer is about {answer // tp}")
            if (chain >= 2 and score >= 1000 and self.count >= 30
                    and score * p.grow_ratio >= promise and net >= FIRE_AHEAD * answer):
                return fire(best_now, "fire", f"chain cannot grow much more (expected {int(exp_pot):,} pts)")
            if (tight or self.count >= p.crowd and chain >= 2) and score >= FULL_GROWN * promise:
                return fire(best_now, "fire", "board is crowded")

        # -- kill (with follow-up: the garbage already on its way to them counts too)
        if versus and p.kill and best_now is not None and best_now[1] // tp > inc and not judge:
            # the opponent keeps building while this chain resolves: it only kills if it still buries them after the
            # best chain they can put together in that time
            net, turns = best_now[1] // tp - inc, resolve_turns(o, best_now[2])
            resp = self._opp_response(turns) // tp
            spare = TETRIS_SPARE if self.vs_tetris and best_now[1] < TETRIS_GROWN * promise else 0
            if net + pend - resp >= self.opp_need + spare:
                return fire(best_now, "kill", f"{net} garbage{f' on top of the {pend} already coming' if pend else ''}; "
                                              f"in the {turns} moves it takes to resolve, their best answer is about {resp}")

        # -- all clear: a chain that empties the field (single pops are building moves and the
        # search already values them)
        if p.all_clear_value > 0 and now and not (inc > 0 and int(self.hs[2]) + min(5, -(-inc // 6)) >= 12):
            acs = [t for t in now if self.r_flags[t[0]] & 2 and t[2] >= 2]
            if acs:
                return fire(max(acs, key=lambda t: t[1]), "fire", "clears the whole field (all clear)")

        # -- early crush: hit before the opponent has a chain to answer with
        if versus and p.crush_moves > 0 and o.move_no < p.crush_moves and now:
            their = max(self.opp_counter, self.opp_pot[0] // tp)
            for opt in sorted(now, key=lambda t: -t[1]):
                g = opt[1] // tp - inc
                # guides: a rush only pays if it disables them - it has to take at least half the room
                # left in their spawn column after the best answer they can build while it resolves
                if opt[2] >= 2 and g >= p.crush_garbage and g - their >= 0.5 * self.opp_need:
                    their = max(their, self._opp_response(resolve_turns(o, opt[2])) // tp)
                if opt[2] >= 2 and g >= p.crush_garbage and g - their >= 0.5 * self.opp_need:
                    return fire(opt, "harass", f"early crush: {opt[2]}-chain sends {g} before they can answer "
                                               f"(their best about {their})")
                break

        # -- firing first: the opponent answers with whatever they can build while the chain resolves,
        # so a patient style only fires unprovoked when that answer still leaves them well behind
        def may_fire(opt):
            if not verify:
                return True
            turns = resolve_turns(o, opt[2])
            resp = self._opp_response(turns) // tp
            return opt[1] // tp - inc - resp >= min(self.opp_need, FIRST_STRIKE_MARGIN)

        # -- crowded board
        hard = tight or best_build is None
        crowded = hard or self.count >= p.crowd
        if crowded and not judge and not (waiting and best_build is not None and int(self.hs[2]) < 11):
            cand = None
            if best_now is not None and (best_later is None or best_now[1] >= 0.7 * best_later[1] or tight):
                cand = best_now
            elif best_later is not None:
                cand = best_later
            if cand is not None and (cand[2] >= 2 or best_build is None or tight):
                if hard or self.count >= p.crowd + CROWD_SLACK or may_fire(cand):
                    return fire(cand, "fire", "board is crowded")

        # -- big enough, or cannot realistically grow
        if waiting or judge:
            pass
        elif best_now is not None and best_now[2] >= 2:
            if p.fire_score and best_now[1] >= p.fire_score and may_fire(best_now):
                return fire(best_now, "fire", "chain is big enough for this style")
            need_count = 30 if (self.n_fut > 0 or self.la > 3) else 42
            if (not p.fire_score and self.count >= need_count and best_now[1] >= 1000
                    and best_now[1] * p.grow_ratio >= exp_pot and may_fire(best_now)):
                return fire(best_now, "fire", f"chain cannot grow much more (expected {int(exp_pot):,} pts)")
        elif p.fire_score and best_now is not None and best_now[1] >= p.fire_score:
            return fire(best_now, "fire", "pops what it can")

        # -- harassment; with follow-up, an opponent already buried under incoming garbage is kept down
        pressing = pend >= 12 and self.opp_need - pend <= 30
        if versus and now and (pressing or self.poke < p.harass):
            # the more eager, the more of its own chain it gives up for an attack (85% of the chain has to
            # survive at 0, 35% at 1) and the less it cares about the counter the opponent has ready
            eager = 0.0 if pressing else p.harass
            keep, risk_it = 0.85 - 0.5 * eager, 1.0 - eager
            for opt in sorted(now, key=lambda t: -t[1]):
                m, s, c, _ = opt
                g = s // tp
                if (2 <= c <= p.harass_max_chain and g >= p.harass_min and g > risk_it * self.opp_counter
                        and self.r_pot[m, 0] >= keep * max(1, self.cur_pot[0])):
                    why = (f"follow-up: {c}-chain adds {g} to the {pend} already falling on them" if pressing
                           else f"quick {c}-chain sends {g} without spending the main chain")
                    return fire(opt, "harass", why)

        # -- build
        if best_build is None:
            if best_now is not None:
                return fire(best_now, "fire", "no safe building move")
            m = max(safe, key=lambda mm: self.r_eval[mm])
            return Decision(move=m, intent="survive", plan=[m], work=work, source=self.ai.name, note="no good move")
        m = best_build
        if p.variety > 0 and len(build) > 1:
            top = float(bval[m])
            near = [mm for mm in build if float(bval[mm]) >= top - abs(top) * p.variety]
            if len(near) > 1:
                m = near[int(self.rng.integers(len(near)))]
        plan = [int(v) for v in vis.path[m] if v >= 0] or [m]
        ch = int(round(float(bchain[m])))
        need = self.r_pot[m, 2]
        note = f"potential now {self.r_pot[m, 1]}-chain ({int(self.r_pot[m, 0]):,} pts"
        note += f", {need} blob{'s' if need != 1 else ''} away)" if self.r_pot[m, 0] > 0 else ")"
        if self.n_fut > 0:
            note += f"; expects a {ch}-chain over {self.n_fut} sampled futures"
        elif self.la > 3:
            note += f"; peeking {self.la} pairs ahead"
        if self.x_ok and self.x_chain[m] >= 2:
            total = o.colors * o.colors
            note += (f"; after the visible pairs {int(round(self.x_outs[m] * total))} of {total} unseen pairs "
                     f"fire the {int(self.x_chain[m])}-chain")
        shapes = forms.detect(self.r_boards[m])
        if shapes:
            note += "; shape: " + ", ".join(shapes)
        if waiting:
            note += f"; {inc} incoming, extending the chain while theirs resolves"
        elif inc > 0:
            note += f"; {inc} incoming accepted"
        return Decision(move=m, intent="build", chain=ch, score=int(bpot[m]), garbage=int(bpot[m]) // tp,
                        plan=plan, value=float(bval[m]), note=note, work=work, source=self.ai.name,
                        candidates=self._cands(bval, build))

    def _eval_nn_bonus(self):
        """One batched forward pass of the attached NN bot over all legal root moves."""
        nn_eval = self.ai.nn_eval
        if nn_eval is None:
            return None
        net, dev, feat = nn_eval
        from ..nn.features import Featurizer
        from ..nn.model import infer
        from ..nn.agent import stack_children
        fz = Featurizer(feat=feat)
        st = fz.state(self.o)
        facts = None
        if feat >= 2:
            from ..nn.facts import FactSearch
            facts = FactSearch.from_session(self, feat=feat).table()
        exp = fz.expand(st, facts)
        if exp is None or len(exp.moves) == 0:
            return None
        _, vl, pf = infer(net, dev, *stack_children(fz.arrays(st), exp))
        vl = np.where(exp.dead, -1.0, vl).astype(np.float64)
        pf = np.where(exp.dead, -30.0, pf).astype(np.float64)
        alive = ~exp.dead
        bonus = np.zeros(22, dtype=np.float64)
        if np.any(alive):
            v_rel = vl - float(vl[alive].mean())
            p_rel = pf - float(pf[alive].mean())
            score = v_rel + 0.1 * p_rel
            for j, m in enumerate(exp.moves):
                if alive[j]:
                    bonus[int(m)] = float(score[j])
        return bonus

    def _cands(self, bval, build):
        top = sorted(build, key=lambda m: -bval[m])[:5]
        return [(int(m), float(bval[m]), f"col {int(MOVE_X[m]) + 1} rot {int(MOVE_ROT[m])}") for m in top]


class SearchAI(Agent):
    kind = "search"

    def __init__(self, preset="normal", seed=None, weights=None, threads=None):
        if isinstance(preset, str):
            preset = SCALE.find(preset) or PRESETS["normal"]
        self.preset = preset
        self.name = f"Search AI ({preset.label})"
        self.think_ms = preset.think_ms
        self.threads = threads
        self.nn_eval = _load_nn_evaluator(preset.nn_bot) if preset.nn_bot and preset.nn_weight > 0 else None
        self.rng = np.random.default_rng(seed)
        self.weights = preset.weights() if weights is None else np.array(weights, dtype=np.float64)
        if preset.all_clear_value > 0:
            self.weights[25] = float(preset.all_clear_value)
        # the opening this game: one of the preset's openers, at random (a personality may pin one)
        self.opener = None
        names = [n for n in (preset.openers or ()) if n in forms.OPENER_NAMES]
        if names and preset.opener_value > 0:
            self.opener = names[int(self.rng.integers(len(names)))]
            self.weights[26] = float(preset.opener_value)
            self.weights[27] = float(forms.OPENER_NAMES.index(self.opener))

    def start(self, obs, deep=False):
        return SearchSession(self, obs, deep=deep)

    def scaled(self, factor: float) -> "SearchAI":
        """A cheaper (or more expensive) copy, used as a training opponent."""
        p = self.preset
        q = replace(p, width=max(4, int(p.width * factor)), futures=int(round(p.futures * factor)),
                    think_ms=max(10, int(p.think_ms * factor)))
        return SearchAI(q, seed=int(self.rng.integers(1 << 30)), weights=self.weights)


def warmup():
    core.warmup()
    sc.warmup()
