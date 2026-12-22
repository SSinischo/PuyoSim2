"""Background training of a neural bot.

A training sample is one decision: the position, every legal placement's resulting position
(simulated exactly), a target distribution over those placements, and the game result.

Pipeline (each stage optional, repeatable, resumable):
  1. imitation   - the targets are the moves of the user (replays) and/or of the search AI
  2. self-play   - batched games against itself, earlier versions, search presets and harassers.
                   Targets come from the bot's own preferences improved by looked-ahead values: a
                   deep search into sampled futures on a share of positions (lookahead.py), a quick
                   two-move lookahead on the rest, so it can grow beyond its teachers; the value
                   head learns from game results. While
                   the bot is weaker than the search AI, a share of its positions is also labelled
                   by the search AI (it is corrected on the positions it actually reaches).
  3. gating      - the candidate becomes a new version only if it beats the current best.
The process checkpoints the candidate, optimiser and replay buffer, so it survives restarts.

Bots with search facts (feature set 2, the default for new bots) work differently in two places:
every position's moves come with facts from an exact search (facts.py) instead of the network's
own lookahead, and the value targets are lambda-returns. They bootstrap from the "planner" (Strong's
rules on the fact search), but get no search-AI teacher during self-play: when to build, fire or
defend is left to the win estimate.
"""
from __future__ import annotations

import copy
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..engine import Match
from ..rules import Rules, MOVE_X, MOVE_ROT
from dataclasses import replace

from ..ai.search import SearchAI, Preset, PRESETS, warmup as search_warmup
from ..replay import list_replays, load_replay, replay_samples
from ..paths import replays_dir
from .features import Featurizer, S, scal_size
from .facts import FactSearch, TRAIN_FUTURES, FACT_WIDTH, FACT_DEPTH, fact_weights
from .model import make_net, pick_device, infer
from .agent import softmax, stack_children, C_V, MIX2, value_weight, target_value_weight
from .lookahead import rollout_q
from .store import BotStore, DEFAULT_SETTINGS

# from Hard up: raised in December 2026 by what the levels gained in matches against their previous versions, so
# that a bot keeps its rating
ANCHORS = {"beginner": 500, "easy": 800, "normal": 950, "hard": 1490, "strong": 1630, "aggressive": 1470,
           "builder": 1630, "max": 1730}
SEARCH_SCALE = {"beginner": 1.0, "easy": 1.0, "rush": 1.0, "rush3": 1.0}   # others: half budget in training

# Training-only sparring partners that attack early and often with small chains, so the bot learns
# to defend against harassment (offsetting, counter-popping, not getting its chain buried).
TRAIN_PRESETS = {p.key: p for p in [
    Preset("rush", "Rush", "Fires every 2-chain it can make, as soon as it can.",
           lookahead=3, width=10, depth=3, futures=0, think_ms=60, fire_score=300, harass=1.0, crowd=40),
    Preset("rush3", "Rush (3-chains)", "Builds a little, then fires 2-3 chains quickly and keeps doing it.",
           lookahead=3, width=12, depth=4, futures=1, think_ms=80, fire_score=900, harass=1.0, crowd=44),
]}
HARASSERS = ("rush", "rush3", "aggressive")
# Bootstrap teacher and sparring partner of bots with search facts: Strong's judgement on the fact
# search (depth 6, width 16, 3 futures) with the efficiency term. Won 56% against Strong in 48 paired
# games at a third of its thinking time; Hard, the default teacher, wins 17%.
TRAIN_PRESETS["planner"] = replace(PRESETS["strong"], key="planner", label="Planner",
                                   about="Strong's judgement on a narrower, efficiency-aware search.",
                                   width=FACT_WIDTH, depth=FACT_DEPTH, futures=TRAIN_FUTURES, think_ms=150,
                                   tuned=False)       # its weights are the facts' (PRESET_WEIGHTS)
PRESET_WEIGHTS = {"planner": fact_weights}
SEARCH_SCALE["planner"] = 1.0

DEFAULT_OPTS = dict(
    parallel=64, games_per_cycle=64, batch=128, reuse=4.0, lr=1e-3, weight_decay=1e-4,
    # gating: paired games (same pieces, sides swapped) in chunks of eval_games, decided by a
    # sequential test of "candidate scores sprt_p1" against "equal strength" (error rates
    # sprt_alpha / sprt_beta). Undecided after eval_max_games: promote if the score >= gate.
    # gate <= 0 always promotes after one chunk.
    buffer=200_000, eval_every=4, eval_games=64, eval_max_games=256, gate=0.55,
    sprt_p1=0.60, sprt_alpha=0.05, sprt_beta=0.10, preset_games=32,
    # opponents: mirror share, harasser share; the rest is the past versions and search presets,
    # each picked more often the more it beats the bot (prioritised fictitious self-play)
    mirror_frac=0.35, harass_frac=0.20,
    pretrain_epochs=8, pretrain_max_steps=6000, bootstrap_games=600, bootstrap_preset="auto",
    bootstrap_scale=1.0, max_frames=60 * 60 * 8, device="auto",
    eps=0.01, tau_early=1.0, tau_late=0.3, early_moves=10, tau_target=1.0,
    two_ply=True, top_k=3, teacher_frac=0.2, checkpoint_every=2,
    # deep search for targets: share of learner positions searched, candidates per position, sampled
    # futures per candidate, moves played out beyond the candidate; policy weight of the others
    search_frac=0.3, search_width=6, search_futures=2, search_depth=3, cheap_policy_weight=0.3,
    # feature set 2: sampled futures of the fact search; value targets: lambda-returns (1 = results only)
    fact_futures=TRAIN_FUTURES, td_lambda=0.95, teacher_until=1300.0, fire_policy_weight=2.0,
    # bootstrap games of the teacher against a mix of opponents (feature set 2), so its examples
    # include defending against quick attacks and answering bigger chains
    bootstrap_mix=(("planner", 0.4), ("strong", 0.15), ("hard", 0.1), ("easy", 0.1), ("rush", 0.1),
                   ("rush3", 0.1), ("aggressive", 0.05), ("tsearch:hard", 0.06), ("tsearch:strong", 0.04)),
    # share of self-play games against Tetris search AIs (falling blocks: fast, many small attacks), so the
    # bot learns the defence against them (setting "tetris_opponents")
    tetris_frac=0.1,
)

def fields(ns=S):
    """Columns of a decision sample; ns is the length of the scalar vector of the bot's feature set."""
    return (("ab", np.int8, (22, 6, 13)),      # board after each move (slot = move index)
            ("opp", np.int8, (6, 13)),
            ("apairs", np.int8, (3, 2)),       # queue after the move
            ("ascal", np.float16, (22, ns)),
            ("mask", np.bool_, (22,)),
            ("pi", np.float32, (22,)),         # target distribution over moves
            ("chosen", np.int8, ()),           # move actually played (value target applies to it)
            ("board", np.int8, (6, 13)),       # the position before the move (for the fast head)
            ("pairs", np.int8, (3, 2)),
            ("scal", np.float32, (ns,)),
            ("z", np.float32, ()), ("wp", np.float32, ()), ("wv", np.float32, ()), ("mn", np.int16, ()))


FIELDS = fields(S)


class Buffer:
    """Ring buffer of decision samples."""

    def __init__(self, capacity, ns=S):
        self.cap = int(capacity)
        self.n = 0
        self.pos = 0
        self.a = None
        self.fields = fields(ns)

    def _alloc(self):
        if self.a is None:
            self.a = {name: np.zeros((self.cap,) + shape, dtype=dt) for name, dt, shape in self.fields}

    def add(self, rows: dict):
        k = len(rows["z"])
        if k == 0:
            return
        self._alloc()
        if k > self.cap:
            rows = {name: v[-self.cap:] for name, v in rows.items()}
            k = self.cap
        idx = (self.pos + np.arange(k)) % self.cap
        for name, _, _ in self.fields:
            self.a[name][idx] = rows[name]
        self.pos = int((self.pos + k) % self.cap)
        self.n = min(self.cap, self.n + k)

    def sample(self, k, rng, where=None):
        idx = rng.choice(where, size=k) if where is not None else rng.integers(0, self.n, size=k)
        return {name: self.a[name][idx] for name, _, _ in self.fields}

    def column(self, name):
        self._alloc()
        return self.a[name][:self.n]

    def save(self, path: Path, last=None):
        if not self.n:
            return
        n = self.n if last is None else min(self.n, last)
        idx = (self.pos - n + np.arange(n)) % self.cap
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **{name: self.a[name][idx] for name, _, _ in self.fields})
        os.replace(tmp, path)

    def load(self, path: Path):
        """Add the samples saved in a file; False if it is missing or of another feature set."""
        try:
            with np.load(path) as d:
                rows = {name: d[name] for name, _, _ in self.fields}
            for name, _, shape in self.fields:
                if rows[name].shape[1:] != shape:
                    return False
            self.add(rows)
            return True
        except Exception:
            return False


def make_row(arr, exp, pi, chosen, mn, wp=1.0):
    """One decision as a dict of arrays. arr = (board, opp, pairs, scal) of the position, exp its
    expansion, pi the target over all 22 moves, chosen the move index played."""
    ab = np.zeros((22, 6, 13), dtype=np.int8)
    ascal = np.zeros((22, exp.scal.shape[1]), dtype=np.float16)
    mask = np.zeros(22, dtype=bool)
    ab[exp.moves] = exp.boards
    ascal[exp.moves] = exp.scal
    mask[exp.moves] = True
    return dict(ab=ab, opp=arr[1], apairs=exp.pairs, ascal=ascal, mask=mask, pi=pi, chosen=chosen,
                board=arr[0], pairs=arr[2], scal=arr[3], z=0.0, wp=wp, wv=1.0, mn=mn)


def rows_from(samples, ns=None):
    """List of row dicts -> dict of stacked arrays."""
    if not samples:
        return {name: np.zeros((0,) + shape, dtype=dt) for name, dt, shape in fields(ns or S)}
    return {name: np.asarray(np.stack([s[name] for s in samples]), dtype=dt) for name, dt, _ in FIELDS}


def one_hot(m):
    pi = np.zeros(22, dtype=np.float32)
    pi[m] = 1.0
    return pi


def canonical_move(mi, pair):
    """Same-colour pairs: map the mirrored placements onto the ones the legal mask keeps."""
    if pair[0] != pair[1]:
        return mi
    x, r = int(MOVE_X[mi]), int(MOVE_ROT[mi])
    if r == 2:
        return x
    if r == 3:
        return 6 + x - 1
    return mi


class Stop(Exception):
    pass


class Trainer:
    def __init__(self, base_dir, bot_id, opts=None, pause_ev=None, stop_ev=None):
        self.base = Path(base_dir) if base_dir else None
        self.store = BotStore(self.base)
        self.bot_id = bot_id
        self.meta = self.store.load_meta(bot_id)
        if self.meta is None:
            raise FileNotFoundError(f"bot {bot_id} not found")
        self.set = {**DEFAULT_SETTINGS, **self.meta["settings"]}
        self.o = {**DEFAULT_OPTS, **(opts or {})}
        self.pause_ev = pause_ev
        self.stop_ev = stop_ev
        self.rng = np.random.default_rng()
        self.device = pick_device(self.o["device"])
        self.dir = self.store.path(bot_id)
        self.rules = Rules()
        self.feat = int(self.meta["arch"].get("feat", 1))
        self.ns = scal_size(self.feat)
        self.fz = Featurizer(feat=self.feat)
        # every hardware thread: the searches release the GIL and scale with them (measured 16.8
        # positions/s on one thread, 137 on 16 of a Ryzen 5800X); the process runs at a lower
        # priority (train_main), so the game and the UI stay smooth
        self.pool = ThreadPoolExecutor(max_workers=max(2, os.cpu_count() or 4))
        self.net = make_net(self.meta["arch"]).to(self.device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=self.o["lr"], weight_decay=self.o["weight_decay"])
        self.buf = Buffer(self.o["buffer"], self.ns)
        self.user = Buffer(40_000, self.ns)
        self.expert = Buffer(60_000, self.ns)
        self.user_files = set()
        self.c = dict(games=int(self.meta.get("games", 0)), steps=int(self.meta.get("steps", 0)), cycle=0,
                      run_games=0, budget=int(self.set["budget_games"]), pretrained_on=0)
        self.last = dict(loss_p=0.0, loss_v=0.0, eval_wr=None, eval_n=0, sp_win=None, harass_win=None,
                         search_flip=None, chain=0.0, length=0.0, gps=0.0,
                         # training health: policy entropy (nats), share of decided positions whose
                         # value has the right sign, mean gradient norm before clipping, steps/s
                         entropy=None, value_acc=None, grad_norm=None, sps=None)
        self.t_start = time.time()
        self.search_stat = [0, 0]    # deep searches that changed the move, deep searches
        self.stage = "starting"
        self.old_nets = {}
        self.opp_stats = {}          # opponent key -> recent score of the learner against it
        self._load_state()
        self.best_net = self._load_version(self.meta["best"])

    # ------------------------------------------------------------------ state
    def _load_version(self, v):
        net, _, _ = self.store.load_net(self.bot_id, v, self.device)
        return net

    def _load_state(self):
        path = self.dir / "train_state.pt"
        resumed = False
        if path.exists():
            try:
                ck = torch.load(path, map_location="cpu", weights_only=True)
                if ck.get("base") == self.meta["best"]:
                    self.net.load_state_dict(ck["model"])
                    self.opt.load_state_dict(ck["opt"])
                    for k in ("cycle", "pretrained_on"):
                        self.c[k] = ck["c"].get(k, self.c[k])
                    if ck["c"].get("budget_left", 0) > 0 and self.o.get("resume_budget", True):
                        self.c["budget"] = int(ck["c"]["budget_left"])
                    resumed = True
                self.opp_stats = {str(k): float(v) for k, v in (ck.get("opp") or {}).items()}
            except Exception:
                resumed = False
        if not resumed:
            ck, _, _ = self.store.load_state(self.bot_id)
            self.net.load_state_dict(ck["model"])
        self.buf.load(self.dir / "buffer.npz")
        self.expert.load(self.dir / "expert.npz")
        self.net.eval()

    def checkpoint(self, with_buffer=False):
        c = dict(self.c)
        c["budget_left"] = max(0, self.c["budget"] - self.c["run_games"])
        tmp = self.dir / "train_state.tmp"
        torch.save({"model": self.net.state_dict(), "opt": self.opt.state_dict(), "c": c,
                    "base": self.meta["best"], "opp": dict(self.opp_stats)}, tmp)
        os.replace(tmp, self.dir / "train_state.pt")
        if with_buffer and self.buf.n:
            self.buf.save(self.dir / "buffer.npz", last=30_000)

        def upd(m):
            m["games"] = self.c["games"]
            m["steps"] = self.c["steps"]
        self.meta = self.store.update_meta(self.bot_id, upd)

    def progress(self, status="training", error=None):
        self.store.write_progress(self.bot_id, dict(
            status=status, stage=self.stage, games=self.c["games"], run_games=self.c["run_games"],
            budget=self.c["budget"], steps=self.c["steps"], cycle=self.c["cycle"], pid=os.getpid(),
            rating=self.meta.get("rating", 0.0), best=self.meta["best"], device=str(self.device),
            buffer=self.buf.n, buffer_cap=self.buf.cap, user_samples=self.user.n, expert_samples=self.expert.n,
            started=self.t_start, eval_every=int(self.o["eval_every"]), error=error, **self.last))

    def check(self):
        """Honour pause/stop requests. Called between small units of work."""
        if self.stop_ev is not None and self.stop_ev.is_set():
            raise Stop()
        if self.pause_ev is not None and self.pause_ev.is_set():
            self.checkpoint(with_buffer=True)
            self.progress("paused")
            while self.pause_ev.is_set():
                if self.stop_ev is not None and self.stop_ev.is_set():
                    raise Stop()
                time.sleep(0.2)
            self.progress("training")

    # ------------------------------------------------------------------ data
    def _fact(self, obs, seed=None):
        """Search facts of one position (feature set 2 and up), None otherwise."""
        if self.feat < 2:
            return None
        return FactSearch(obs, futures=int(self.o["fact_futures"]), seed=seed, feat=self.feat).run()

    def facts_for(self, obs_list):
        if self.feat < 2:
            return [None] * len(obs_list)
        seeds = [int(s) for s in self.rng.integers(1, 1 << 30, size=len(obs_list))]
        return list(self.pool.map(self._fact, obs_list, seeds))

    def load_user_data(self):
        """Read the user's games from saved replays (new files are picked up on every call).

        The human's moves are examples to copy (policy) and are judged by the result (value). In
        games this bot played against the human, its own moves are judged by the result too, but
        never copied: losing to the user teaches it that those positions were bad.
        """
        samples = []
        for path in list_replays(replays_dir(self.base)):
            if path.name in self.user_files:
                continue
            self.user_files.add(path.name)
            try:
                data = load_replay(path)
            except Exception:
                continue
            vs_human = any(p.get("kind") == "human" for p in data.get("players", []))
            own = replay_samples(data, kinds=("neural",), bot_id=self.bot_id) if vs_human else ()
            for copy_it, gen in ((True, replay_samples(data, kinds=("human",))), (False, own)):
                items = [it for it in gen if copy_it or it[2] is not None]   # own moves need a result
                for (obs, mi, z, mn), fx in zip(items, self.facts_for([it[0] for it in items])):
                    st = self.fz.state(obs)
                    e = self.fz.expand(st, fx)
                    mi = canonical_move(mi, st.pairs[0])
                    if e is None or mi not in e.moves:
                        continue             # e.g. a hidden-row placement the bots do not consider
                    row = make_row(self.fz.arrays(st), e, one_hot(mi), mi, mn, wp=1.0 if copy_it else 0.0)
                    row["z"] = 0.0 if z is None else z
                    row["wv"] = 0.0 if z is None else 1.0
                    samples.append(row)
        self.user.add(rows_from(samples, self.ns))
        return len(samples)

    def generate_expert(self, n_games):
        """Bootstrap data: games between search AIs, recorded decision by decision."""
        self.stage = f"bootstrap: search-AI games (0/{n_games})"
        self.progress()
        preset, scale = self.o["bootstrap_preset"], self.o["bootstrap_scale"]
        if preset == "auto":
            preset = "planner" if self.feat >= 2 else "hard"
        wf = PRESET_WEIGHTS.get(preset)
        done = 0

        def agent(seed):
            ag = SearchAI(TRAIN_PRESETS.get(preset, preset), seed=seed, weights=wf() if wf else None)
            return ag if scale == 1.0 else ag.scaled(scale)

        def one(job):
            seed, opp = job              # opp: None = the teacher against itself (both sides recorded)
            fz = Featurizer(feat=self.feat)
            ags = [agent(seed), agent(seed + 1) if opp is None else opp]
            if opp is not None and seed % 2:
                ags.reverse()
            learn = [ag is not opp for ag in ags]
            kinds = [getattr(ag, "game", "puyo") for ag in ags]
            m = Match(self.rules, seed=seed, kinds=kinds)
            m.max_frames = self.o["max_frames"]
            rec = ([], [])
            while True:
                if self.stop_ev is not None and self.stop_ev.is_set():
                    return []
                i = m.advance()
                if i is None:
                    break
                obs = m.observe(i)
                d = ags[i].decide(obs, budget_ms=1e9)
                if kinds[i] == "tetris":
                    m.apply_tmove(i, d.move, getattr(ags[i], "delay_frames", 0))
                    continue
                if learn[i]:
                    st = fz.state(obs)
                    e = fz.expand(st, self._fact(obs, seed=seed + m.players[i].moves * 2 + i))
                    if e is not None and d.move in e.moves:
                        # positions where a chain could be fired decide games: they count more
                        wp = float(self.o["fire_policy_weight"]) if (self.feat >= 2 and (e.chain >= 2).any()) else 1.0
                        rec[i].append(make_row(fz.arrays(st), e, one_hot(d.move), d.move, obs.move_no, wp=wp))
                m.apply_move(i, d.x, d.rot)
            for i in (0, 1):
                z = 0.0 if m.winner not in (0, 1) else (1.0 if m.winner == i else -1.0)
                for r in rec[i]:
                    r["z"] = z
            return rec[0] + rec[1]

        seeds = [int(s) for s in self.rng.integers(1, 1 << 30, size=n_games)]
        mix = list(self.o.get("bootstrap_mix") or ()) if self.feat >= 2 else []
        jobs = []
        for s in seeds:
            key = None
            if mix:
                w = np.array([float(p) for _, p in mix])
                key = mix[int(self.rng.choice(len(mix), p=w / w.sum()))][0]
            jobs.append((s, None if key in (None, preset) else self._search_agent(key)))
        for res in self.pool.map(one, jobs):
            self.check()
            self.expert.add(rows_from(res, self.ns))
            done += 1
            if done % 8 == 0:
                self.stage = f"bootstrap: search-AI games ({done}/{n_games})"
                self.progress()
        self.expert.save(self.dir / "expert.npz")

    # ------------------------------------------------------------------ learning
    def _batch(self, sources):
        parts = [buf.sample(k, self.rng, where) for buf, k, where in sources if k > 0 and buf.n > 0]
        return {name: np.concatenate([p[name] for p in parts]) for name, _, _ in FIELDS}

    def train_steps(self, n, sources_fn):
        net, dev = self.net, self.device
        net.train()
        lp_sum = lv_sum = 0.0
        t0 = time.time()
        # health measures stay on the device until the end (no extra sync per step)
        ent_sum = torch.zeros((), device=dev)
        gn_sum = torch.zeros((), device=dev)
        acc_hit = torch.zeros((), device=dev)
        acc_n = torch.zeros((), device=dev)
        for i in range(n):
            if i % 10 == 0:
                self.check()
            bt = sources_fn()
            B = len(bt["z"])
            mask_np = bt["mask"]
            di, mi = np.nonzero(mask_np)                       # every legal (decision, move)
            K = len(di)
            owner = torch.from_numpy(np.concatenate([di, np.arange(B)])).to(dev)
            board = torch.from_numpy(np.concatenate([bt["ab"][di, mi], bt["board"]])).to(dev).long()
            opp = torch.from_numpy(np.concatenate([bt["opp"][di], bt["opp"]])).to(dev).long()
            pairs = torch.from_numpy(np.concatenate([bt["apairs"][di], bt["pairs"]])).to(dev).long()
            scal = torch.from_numpy(np.concatenate([bt["ascal"][di, mi].astype(np.float32), bt["scal"]])).to(dev)
            # colour-permutation augmentation (labels carry no meaning), one permutation per decision
            perm = torch.argsort(torch.rand(B, 5, device=dev), dim=1) + 1
            table = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=dev), perm,
                               torch.full((B, 1), 6, dtype=torch.long, device=dev)], dim=1)[owner]
            n_all = K + B
            board = table.gather(1, board.view(n_all, -1)).view(n_all, 6, 13)
            opp = table.gather(1, opp.view(n_all, -1)).view(n_all, 6, 13)
            pairs = table.gather(1, pairs.view(n_all, -1)).view(n_all, 3, 2)
            mask = torch.from_numpy(mask_np).to(dev)
            pi = torch.from_numpy(bt["pi"]).to(dev)
            z = torch.from_numpy(bt["z"]).to(dev)
            wp = torch.from_numpy(bt["wp"]).to(dev)
            wv = torch.from_numpy(bt["wv"]).to(dev)
            chosen = torch.from_numpy(bt["chosen"].astype(np.int64)).to(dev)
            dit = torch.from_numpy(di).to(dev)
            mit = torch.from_numpy(mi).to(dev)
            logits, value, pref = net(board, opp, pairs, scal)
            # main policy: softmax over the preference of each resulting position
            P = torch.full((B, 22), -1e9, device=dev, dtype=pref.dtype)
            P[dit, mit] = pref[:K]
            loss_pref = (-(pi * F.log_softmax(P, dim=1)).sum(1) * wp).sum() / wp.sum().clamp(min=1.0)
            # value of the position after the move that was played -> game result
            V = torch.zeros((B, 22), device=dev, dtype=value.dtype)
            V[dit, mit] = value[:K]
            v_ch = V.gather(1, chosen[:, None]).squeeze(1)
            loss_v = (((v_ch - z) ** 2) * wv).sum() / wv.sum().clamp(min=1.0)
            # fast head: the same target straight from the position
            lp22 = F.log_softmax(logits[K:].masked_fill(~mask, -1e9), dim=1)
            loss_fast = (-(pi * lp22).sum(1) * wp).sum() / wp.sum().clamp(min=1.0)
            loss = loss_pref + loss_v + 0.5 * loss_fast
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            gn_sum += torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0).detach().float()
            self.opt.step()
            with torch.no_grad():
                lsm = F.log_softmax(P.detach().float(), dim=1)
                ent_sum += (-(lsm.exp() * lsm).masked_fill(P.detach() <= -1e8, 0.0).sum(1)).mean()
                decided = (wv > 0) & (z.abs() >= 0.05)
                acc_hit += (((v_ch.detach() > 0) == (z > 0)) & decided).sum().float()
                acc_n += decided.sum().float()
            lp_sum += loss_pref.item()
            lv_sum += loss_v.item()
            self.c["steps"] += 1
        net.eval()
        if n:
            self.last["loss_p"] = lp_sum / n
            self.last["loss_v"] = lv_sum / n
            self.last["entropy"] = float(ent_sum.item()) / n
            self.last["grad_norm"] = float(gn_sum.item()) / n
            k = float(acc_n.item())
            self.last["value_acc"] = float(acc_hit.item()) / k if k else None
            self.last["sps"] = n / max(1e-6, time.time() - t0)

    def pretrain(self):
        """Supervised learning on the user's games and/or search-AI games."""
        n_user, n_exp = self.user.n, self.expert.n
        total = n_user + n_exp
        if total < 64:
            return False
        B = self.o["batch"]
        steps = int(min(self.o["pretrain_max_steps"], max(50, self.o["pretrain_epochs"] * total / B)))
        if n_user and n_exp:
            fu = float(np.clip(self.set["user_mix"], 0.1, 0.9))
        else:
            fu = 1.0 if n_user else 0.0
        ku = int(round(B * fu))
        label = f"imitation ({n_user:,} of your moves, {n_exp:,} search-AI moves)"
        self.stage = f"{label}: step 0/{steps}"
        self.progress()
        done = 0
        while done < steps:
            k = min(50, steps - done)
            self.train_steps(k, lambda: self._batch([(self.user, ku, None), (self.expert, B - ku, None)]))
            done += k
            self.stage = f"{label}: step {done}/{steps}"
            self.progress()
        self.c["pretrained_on"] = total
        return True

    # ------------------------------------------------------------------ batched play
    def batch_decide(self, net, obs_list, explore, learn):
        """Choose moves for many positions at once.

        Returns [(move index, row or None)]. With learn=True each row is a training sample whose
        target is the bot's preference improved by the looked-ahead values. For learner positions,
        a share (search_frac) gets the deep search of lookahead.rollout_q: its best candidates are
        played out several moves into sampled futures. The other positions use the quick two-move
        lookahead, and their policy targets count less (cheap_policy_weight), as in KataGo's
        playout cap randomisation: strong targets where they are affordable, many games overall.
        """
        fz = self.fz
        o_ = self.o
        items = []
        kids = []
        # feature set 2: the search facts replace the network's own lookahead
        facts = self.facts_for(obs_list)
        for obs, fx in zip(obs_list, facts):
            st = fz.state(obs)
            e = fz.expand(st, fx)
            arr = fz.arrays(st)
            items.append((st, e, arr))
            kids.append(stack_children(arr, e))
        _, vl, pf = infer(net, self.device, *[np.concatenate([k[j] for k in kids]) for j in range(4)])
        lookahead = self.feat < 2
        deep_frac = float(o_["search_frac"]) if (learn and lookahead) else 0.0
        res = []
        pos = 0
        second = []          # (item index, move slot j, expansion)
        batches = []
        roots = []           # (item index, candidate slots) for the deep search
        for k, (st, e, arr) in enumerate(items):
            n = len(e.moves)
            pref = np.where(e.dead, -30.0, pf[pos:pos + n]).astype(np.float64)
            q = np.where(e.dead, -1.0, vl[pos:pos + n]).astype(np.float64)
            pos += n
            res.append([pref, q, None])        # third: the one-move values, kept when searched deeply
            if deep_frac > 0 and n > 1 and self.rng.random() < deep_frac:
                key = pref + C_V * q
                if explore:                    # Gumbel top-k: sample candidates without replacement
                    key = key + self.rng.gumbel(size=n)
                key = np.where(e.dead, -np.inf, key)
                slots = [int(j) for j in np.argsort(-key)[:o_["search_width"]] if not e.dead[j]]
                if slots:
                    res[k][2] = q.copy()
                    roots.append((k, slots))
                    continue
            if o_["two_ply"] and lookahead:
                score = pref + C_V * q
                for j in np.argsort(-score)[:o_["top_k"]]:
                    if e.dead[j]:
                        continue
                    child = fz.child(st, e, j)       # ready garbage falls on it as the rules say
                    if child.pairs[0][0] == 0:
                        continue
                    e2 = None if child.dead else fz.expand(child)
                    if e2 is None:
                        q[j] = -1.0
                        continue
                    batches.append(stack_children(fz.arrays(child), e2))
                    second.append((k, int(j), e2))
        if batches:
            _, vl2, _ = infer(net, self.device, *[np.concatenate([b[j] for b in batches]) for j in range(4)])
            pos = 0
            for k, j, e2 in second:
                n2 = len(e2.moves)
                v2 = np.where(e2.dead, -1.0, vl2[pos:pos + n2])
                pos += n2
                q = res[k][1]
                q[j] = (1.0 - MIX2) * q[j] + MIX2 * float(v2.max())
        if roots:
            found = rollout_q(net, self.device, fz,
                              [(items[k][0], items[k][1], res[k][1], slots) for k, slots in roots],
                              int(o_["search_futures"]), int(o_["search_depth"]), self.rng)
            for (k, _), qd in zip(roots, found):
                q = res[k][1]
                for j, v in qd.items():
                    q[j] = v                   # moves not searched keep their one-move value
        out = []
        cv = value_weight(self.feat)
        for k, (st, e, arr) in enumerate(items):
            pref, q, q1 = res[k]
            n = len(e.moves)
            score = pref + cv * q
            if q1 is not None:
                self.search_stat[0] += int(np.argmax(score) != np.argmax(pref + C_V * q1))
                self.search_stat[1] += 1
            if explore:
                if self.rng.random() < o_["eps"]:
                    j = int(self.rng.integers(n))
                else:
                    tau = o_["tau_early"] if st.move_no < o_["early_moves"] else o_["tau_late"]
                    j = int(self.rng.choice(n, p=softmax(score / tau)))
            else:
                j = int(np.argmax(score))
            row = None
            if learn:
                # improved policy: current preference shifted by the looked-ahead value
                base = np.maximum(pref - pref.max(), -8.0)
                pi = np.zeros(22, dtype=np.float32)
                pi[e.moves] = softmax((base + target_value_weight(self.feat) * q) / o_["tau_target"])
                wp = 1.0 if (q1 is not None or deep_frac <= 0) else float(o_["cheap_policy_weight"])
                row = make_row(arr, e, pi, int(e.moves[j]), st.move_no, wp=wp)
                row["_v"] = float(q[j])        # value estimate of the position chosen (for TD targets)
            out.append((int(e.moves[j]), row))
        return out

    def play_games(self, n_games, make_players, explore, record, label="", teacher=None, seeds=None):
        """Run n_games headless matches in parallel slots.

        make_players(game_no) -> [spec, spec]; a spec is ("net", net, learner: bool) or
        ("search", agent). teacher: a search agent that labels a share of the learner's positions.
        seeds: optional match seed per game number (the piece sequence and garbage columns).
        Returns a list of dicts (winner, specs, stats).
        """
        class Slot:
            pass

        def new_slot(g):
            s = Slot()
            s.g = g
            s.specs = make_players(g)
            seed = int(seeds[g]) if seeds is not None else int(self.rng.integers(1, 1 << 30))
            s.kinds = ["tetris" if sp[0] == "tsearch" else "puyo" for sp in s.specs]
            s.match = Match(self.rules, seed=seed, kinds=s.kinds)
            s.match.max_frames = self.o["max_frames"]
            s.rec = ([], [])
            return s

        results = []
        started = min(self.o["parallel"], n_games)
        slots = [new_slot(g) for g in range(started)]
        while slots:
            self.check()
            groups = {}
            jobs = []
            for s in list(slots):
                i = s.match.advance()
                if i is None:
                    m = s.match
                    if record:
                        rows = []
                        lam = float(self.o["td_lambda"]) if self.feat >= 2 else 1.0
                        for side in (0, 1):
                            z = 0.0 if m.winner not in (0, 1) else (1.0 if m.winner == side else -1.0)
                            # lambda-return: the result blended backwards with the bot's own estimates
                            # of the positions it went on to choose (less noisy than the result alone)
                            g = z
                            for r in reversed(s.rec[side]):
                                r["z"] = g
                                g = (1.0 - lam) * r.get("_v", g) + lam * g
                            rows += s.rec[side]
                        self.buf.add(rows_from(rows, self.ns))
                    results.append(dict(g=s.g, winner=m.winner, specs=s.specs, frames=m.frame,
                                        max_chain=[p.max_chain for p in m.players],
                                        score=[p.score for p in m.players], moves=[p.moves for p in m.players]))
                    slots.remove(s)
                    if started < n_games:
                        slots.append(new_slot(started))
                        started += 1
                    if label and len(results) % 8 == 0:
                        self.stage = f"{label} ({len(results)}/{n_games})"
                        self.progress()
                    continue
                obs = s.match.observe(i)
                spec = s.specs[i]
                if spec[0] in ("search", "tsearch"):
                    jobs.append((s, i, obs))
                else:
                    key = (id(spec[1]), bool(record and spec[2]))
                    groups.setdefault(key, (spec[1], bool(record and spec[2]), []))[2].append((s, i, obs))
            for net, learn, items in groups.values():
                outs = self.batch_decide(net, [it[2] for it in items], explore, learn)
                asked = []
                for (s, i, obs), (mv, row) in zip(items, outs):
                    if row is not None:
                        s.rec[i].append(row)
                        # the teacher corrects quick-lookahead targets, never deep-search ones
                        cheap = row["wp"] < 1.0 or self.o["search_frac"] <= 0 or self.feat >= 2
                        if teacher is not None and cheap and self.rng.random() < self.o["teacher_frac"]:
                            asked.append((obs, row))
                    s.match.apply_move(i, int(MOVE_X[mv]), int(MOVE_ROT[mv]))
                if asked:
                    for (obs, row), d in zip(asked, self.pool.map(lambda a: teacher.decide(a[0], budget_ms=1e9),
                                                                  asked)):
                        if row["mask"][d.move]:
                            row["pi"] = one_hot(d.move)
                            row["wp"] = 1.0
            if jobs:
                decs = list(self.pool.map(lambda j: j[0].specs[j[1]][1].decide(j[2]), jobs))
                for (s, i, obs), d in zip(jobs, decs):
                    if s.kinds[i] == "tetris":
                        s.match.apply_tmove(i, d.move, getattr(s.specs[i][1], "delay_frames", 0))
                    else:
                        s.match.apply_move(i, d.x, d.rot)
        return results

    def _search_agent(self, key, full=False):
        if key.startswith("tsearch:"):
            from ..tetris.search import TetrisSearchAI
            return TetrisSearchAI(key[8:], seed=int(self.rng.integers(1 << 30)))
        wf = PRESET_WEIGHTS.get(key)
        ag = SearchAI(TRAIN_PRESETS.get(key, key), seed=int(self.rng.integers(1 << 30)),
                      weights=wf() if wf else None)
        # bots with search facts practise against Strong as it really plays: at half its budget it
        # builds smaller chains, and what beats that version does not beat the real one
        f = 1.0 if (full or (key == "strong" and self.feat >= 2)) else SEARCH_SCALE.get(key, 0.5)
        return ag if f == 1.0 else ag.scaled(f)

    def _old_net(self):
        vs = [e["v"] for e in self.meta["versions"] if e["v"] != self.meta["best"]]
        if not vs:
            return self.best_net
        v = int(self.rng.choice(vs[-8:]))
        if v not in self.old_nets:
            if len(self.old_nets) >= 4:
                self.old_nets.pop(next(iter(self.old_nets)))
            try:
                self.old_nets[v] = self._load_version(v)
            except Exception:
                return self.best_net
        return self.old_nets[v]

    def _opponent_presets(self):
        # weak presets stay in the pool: the opponent sampling stops picking what the bot already beats
        keys = ["beginner", "easy", "normal", "hard"]
        if self.feat >= 2:
            keys += ["planner", "strong"]             # it starts near their level (its teacher is the planner)
        elif self.meta.get("rating", 0.0) >= 1250:
            keys.append("strong")                     # expensive: only once it can compete
        return keys

    def _opp_weight(self, key):
        """Prioritised fictitious self-play: opponents the bot loses to are picked more often."""
        s = self.opp_stats.get(key, 0.5)
        return (1.0 - s) ** 2 + 0.05

    def _pick_opponent(self, keys):
        w = np.array([self._opp_weight(k) for k in keys], dtype=np.float64)
        return keys[int(self.rng.choice(len(keys), p=w / w.sum()))]

    def _opponent_spec(self, key):
        if key == "best":
            return ("net", self.best_net, False)
        if key == "old":
            return ("net", self._old_net(), False)
        if key.startswith("tsearch:"):
            return ("tsearch", self._search_agent(key))
        return ("search", self._search_agent(key))

    def _note_result(self, key, score, rate=0.1):
        self.opp_stats[key] = (1.0 - rate) * self.opp_stats.get(key, 0.5) + rate * float(score)

    def _teacher(self):
        """The search AI that corrects the bot during self-play, until the bot outgrows it. It labels
        positions the bot itself reaches, which the bootstrap games never show (being harassed while
        building, say). Bots with search facts learn from the planner, and only early on: copying its
        build / fire rules for ever would cap them at its level."""
        if not self.set.get("learn_search", True) or self.o["teacher_frac"] <= 0:
            return None
        r = self.meta.get("rating", 0.0)
        if self.feat >= 2:
            # the bootstrap teacher, so the corrections agree with what it learned from
            key = self.o["bootstrap_preset"]
            key = "planner" if key in ("auto", None, "") else key
            return self._search_agent(key, full=True) if r < float(self.o["teacher_until"]) else None
        if r < 1250:
            return self._search_agent("hard")
        if r < 1500:
            return self._search_agent("strong")
        return None

    def selfplay_cycle(self):
        n = self.o["games_per_cycle"]
        me = ("net", self.net, True)
        use_search = bool(self.set.get("search_opponents", True))
        pool = ["best"] + (["old"] if len(self.meta["versions"]) > 1 else [])
        if use_search:
            pool += self._opponent_presets()
        mirror, harass = float(self.o["mirror_frac"]), float(self.o["harass_frac"])
        keys = {}

        tetris = float(self.o.get("tetris_frac", 0.0)) if self.set.get("tetris_opponents", True) else 0.0

        def make(g):
            r = self.rng.random()
            if r < mirror:
                return [me, me]
            if use_search and r < mirror + harass:
                key = self._pick_opponent(list(HARASSERS))
            elif use_search and r < mirror + harass + tetris:
                key = self._pick_opponent(["tsearch:hard", "tsearch:strong"])
            else:
                key = self._pick_opponent(pool)
            keys[g] = key
            other = self._opponent_spec(key)
            return [me, other] if g % 2 == 0 else [other, me]

        t0 = time.time()
        before = self.buf.n if self.buf.n < self.buf.cap else None
        self.search_stat = [0, 0]
        res = self.play_games(n, make, explore=True, record=True,
                              label=f"self-play cycle {self.c['cycle'] + 1}", teacher=self._teacher())
        fl, ns = self.search_stat
        self.last["search_flip"] = fl / ns if ns else None
        wins = games = 0
        h_wins = h_games = 0
        chains, lens = [], []
        new = 0
        for r in res:
            for i in (0, 1):
                if r["specs"][i] is me:
                    chains.append(r["max_chain"][i])
                    new += r["moves"][i]
            lens.append(sum(r["moves"]))
            if r["specs"][0] is not r["specs"][1]:
                mi = 0 if r["specs"][0] is me else 1
                s = 1.0 if r["winner"] == mi else (0.5 if r["winner"] == -1 else 0.0)
                key = keys.get(r["g"])
                if key is not None:
                    self._note_result(key, s)
                if key in HARASSERS:
                    h_games += 1
                    h_wins += s
                else:
                    games += 1
                    wins += s
        self.c["games"] += len(res)
        self.c["run_games"] += len(res)
        self.last["sp_win"] = wins / games if games else None
        self.last["harass_win"] = h_wins / h_games if h_games else None
        self.last["chain"] = float(np.mean(chains)) if chains else 0.0
        self.last["length"] = float(np.mean(lens)) if lens else 0.0
        self.last["gps"] = len(res) / max(1e-6, time.time() - t0)
        return new if before is None else max(new, self.buf.n - before)

    def train_cycle(self, new_samples):
        B = self.o["batch"]
        steps = int(max(1, min(600, new_samples * self.o["reuse"] / B)))
        mix = float(self.set["user_mix"]) if (self.set["learn_user"] and self.user.n >= 64) else 0.0
        ku = int(round(B * min(mix, 0.9)))
        ko = 0
        open_idx = None
        if self.set["keep_opening"] and self.set["learn_user"] and self.user.n >= 64:
            open_idx = np.flatnonzero(self.user.column("mn") < 12)
            if len(open_idx) >= 16:
                ko = max(4, B // 16)
            else:
                open_idx = None
        self.stage = f"learning from self-play ({steps} steps)"
        self.progress()
        self.train_steps(steps, lambda: self._batch([(self.buf, B - ku, None), (self.user, ku, None),
                                                     (self.user, ko, open_idx)]))

    # ------------------------------------------------------------------ evaluation
    def _paired_seeds(self, n):
        """Games 2k and 2k+1 share a seed; with sides swapped between them, both players get the
        same pieces and garbage columns, which removes most of the luck from a comparison."""
        base = self.rng.integers(1, 1 << 30, size=(n + 1) // 2)
        return [int(base[g // 2]) for g in range(n)]

    def _match_scores(self, res, who):
        """Score of the player spec `who` in each result: 1 win, 0.5 draw, 0 loss."""
        out = []
        for r in sorted(res, key=lambda r: r["g"]):
            mi = 0 if r["specs"][0] is who else 1
            out.append(1.0 if r["winner"] == mi else (0.5 if r["winner"] == -1 else 0.0))
        return out

    def sprt(self, scores):
        """Sequential probability ratio test, H1 "the candidate scores sprt_p1" against H0 "equal
        strength". Returns True (accept H1), False (accept H0) or None (keep playing)."""
        p0, p1 = 0.5, float(self.o["sprt_p1"])
        a, b = float(self.o["sprt_alpha"]), float(self.o["sprt_beta"])
        s = np.asarray(scores, dtype=np.float64)
        llr = float(np.sum(s * np.log(p1 / p0) + (1.0 - s) * np.log((1.0 - p1) / (1.0 - p0))))
        if llr >= np.log((1.0 - b) / a):
            return True
        if llr <= np.log(b / (1.0 - a)):
            return False
        return None

    def evaluate(self, force_presets=False):
        """Gate the candidate against the current best; promote it only if it is clearly stronger.

        Paired games are played in chunks until the sequential test decides, up to eval_max_games.
        Games against an equal opponent are noisy: 40 games gives a +-8% spread, so a fixed 55%
        threshold on 40 games promotes an equal network about a third of the time.
        """
        chunk = max(2, int(self.o["eval_games"]))
        chunk += chunk % 2
        gate = float(self.o["gate"])
        cap = chunk if gate <= 0 else max(chunk, int(self.o["eval_max_games"]))
        cand = ("net", self.net, False)
        best = ("net", self.best_net, False)
        scores = []
        verdict = None
        while len(scores) < cap:
            k = min(chunk, cap - len(scores))
            k += k % 2
            res = self.play_games(k, lambda g: [cand, best] if g % 2 == 0 else [best, cand], explore=False,
                                  record=False, seeds=self._paired_seeds(k),
                                  label=f"evaluation vs current best, {len(scores)} played, next")
            scores += self._match_scores(res, cand)
            if gate > 0:
                verdict = self.sprt(scores)
                if verdict is not None:
                    break
        wr = float(np.mean(scores)) if scores else 0.0
        self.last["eval_wr"] = wr
        self.last["eval_n"] = len(scores)
        promoted = True if gate <= 0 else (verdict if verdict is not None else wr >= gate)
        n_games = len(scores)
        if promoted or force_presets:
            presets, rating = self.rate_vs_presets()
        if promoted:
            cw = float(np.clip(wr, 0.05, 0.95))
            ladder = self.meta.get("ladder", 1000.0) + 400.0 * np.log10(cw / (1 - cw))

            def upd(m):
                m["rating"] = rating
                m["ladder"] = float(ladder)
                m["presets"] = presets
                m["games"] = self.c["games"]
                m["steps"] = self.c["steps"]
                m["vs_prev"] = dict(wr=wr, games=n_games)
            self.store.update_meta(self.bot_id, upd)
            v = self.store.save_version(self.bot_id, self.net.state_dict(), rating=rating,
                                        note=f"beat v{self.meta['best']} {wr * 100:.0f}% over {n_games} games",
                                        extra=dict(ladder=float(ladder), presets=presets, eval_wr=wr))
            self.meta = self.store.load_meta(self.bot_id)
            self.best_net = copy.deepcopy(self.net).eval()
            self.stage = f"promoted to v{v} (rating {rating:.0f})"
        elif force_presets:
            def upd(m):
                m["presets_candidate"] = presets
            self.meta = self.store.update_meta(self.bot_id, upd)
        return promoted, wr

    def rate_vs_presets(self):
        """Win rates of the candidate against search presets and an anchored strength rating."""
        n = self.o["preset_games"]
        cand = ("net", self.net, False)
        out = {}
        keys = ["beginner", "easy", "normal"]
        for key in keys:
            opp = lambda: ("search", self._search_agent(key))   # noqa: E731
            res = self.play_games(n, lambda g: [cand, opp()] if g % 2 == 0 else [opp(), cand], explore=False,
                                  record=False, label=f"rating games vs {key}", seeds=self._paired_seeds(n))
            w = float(sum(self._match_scores(res, cand)))
            out[key] = dict(w=w, n=len(res))
            if w / max(1, len(res)) < 0.25:
                break                                   # no point testing stronger presets yet
            nxt = {"normal": "hard", "hard": "strong"}.get(key)
            if nxt and w / max(1, len(res)) >= 0.5 and nxt not in keys:
                keys.append(nxt)
        num = den = 0.0
        for key, r in out.items():
            s = float(np.clip(r["w"] / max(1, r["n"]), 0.03, 0.97))
            wt = s * (1 - s)
            num += wt * (ANCHORS[key] + 400.0 * np.log10(s / (1 - s)))
            den += wt
        return out, max(1.0, num / den) if den else 0.0

    def log_metric(self):
        row = dict(t=time.time(), games=self.c["games"], steps=self.c["steps"], cycle=self.c["cycle"],
                   rating=self.meta.get("rating", 0.0), ladder=self.meta.get("ladder", 1000.0),
                   best=self.meta["best"], stage=self.stage, **self.last)
        row["opp"] = {k: round(v, 3) for k, v in sorted(self.opp_stats.items())}
        self.store.append_metric(self.bot_id, row)

    # ------------------------------------------------------------------ main loop
    def run(self):
        st = self.set
        self.progress()
        search_warmup()
        try:
            if st["learn_user"]:
                self.stage = "reading your replays"
                self.progress()
                self.load_user_data()
            if not st["learn_search"]:
                self.expert.n = 0
            elif self.expert.n < 2000 and self.o["bootstrap_games"] > 0:
                self.generate_expert(self.o["bootstrap_games"])
            sup = self.user.n + self.expert.n
            if sup >= 64 and sup > self.c["pretrained_on"] * 1.2:
                if self.pretrain():
                    self.c["cycle"] += 1
                    self.evaluate(force_presets=True)
                    self.log_metric()
                    self.checkpoint()
            if st["selfplay"]:
                while self.c["run_games"] < self.c["budget"]:
                    self.check()
                    if st["learn_user"]:
                        self.load_user_data()          # pick up games played while training
                    new = self.selfplay_cycle()
                    self.train_cycle(new)
                    self.c["cycle"] += 1
                    if self.c["cycle"] % self.o["eval_every"] == 0:
                        self.evaluate()
                    self.log_metric()
                    if self.c["cycle"] % self.o["checkpoint_every"] == 0:
                        self.checkpoint(with_buffer=self.c["cycle"] % (self.o["checkpoint_every"] * 4) == 0)
                    self.progress()
                self.evaluate()
                self.log_metric()
            self.c["run_games"] = self.c["budget"]       # budget used up: nothing left to resume
            self.checkpoint(with_buffer=True)
            self.stage = "finished"
            self.progress("idle")
        except Stop:
            self.checkpoint(with_buffer=True)
            self.stage = "stopped"
            self.progress("stopped")
        finally:
            self.pool.shutdown(wait=False, cancel_futures=True)


def _lower_priority():
    """Training uses every core; below-normal priority leaves the game and the UI responsive."""
    try:
        if os.name == "nt":
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)    # BELOW_NORMAL_PRIORITY_CLASS
        else:
            os.nice(5)
    except Exception:
        pass


def train_main(base_dir, bot_id, opts=None, pause_ev=None, stop_ev=None):
    """Entry point of the training process."""
    store = BotStore(Path(base_dir) if base_dir else None)
    _lower_priority()
    try:
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
        meta = store.load_meta(bot_id) or {}
        if meta.get("game") == "tetris":
            from ..tetris.train import TTrainer
            from ..tetris.search import warmup as tetris_warmup
            search_warmup()
            tetris_warmup()
            TTrainer(base_dir, bot_id, opts, pause_ev, stop_ev).run()
        else:
            Trainer(base_dir, bot_id, opts, pause_ev, stop_ev).run()
    except Exception as e:
        store.write_progress(bot_id, dict(status="error", stage="error", error=f"{e}\n{traceback.format_exc()}"))
        raise
