"""Background training of a falling-block (Tetris) neural bot.

A sample is one decision: every legal placement's features (tetris/nn.py), a target distribution over
them, the placement made and the game result. Pipeline (each stage optional and resumable):
  1. imitation  - the moves of the user (Tetris replays) and of a teacher (a Tetris search AI, the
                  bot's "teacher" setting, Strong by default) in games against a mix of Tetris and Puyo
                  opponents, so it learns to play against both games
  2. self-play  - against itself, earlier versions, Tetris search AIs and Puyo AIs. Targets: the bot's
                  own choice sharpened by its win estimates, with the teacher's move on a share of the
                  positions; values learn from game results
  3. gating     - a candidate becomes a new version only if it beats the current one: the same sequential
                  test on paired games as for the Puyo bots
It writes progress.json / metrics.jsonl in the same shape as the Puyo trainer, so the Bots page shows
it the same way.
"""
from __future__ import annotations

import copy
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..engine import Match
from ..rules import Rules
from ..nn.store import BotStore, DEFAULT_SETTINGS
from ..nn.model import pick_device, fast_training, even_batch
from ..nn.train import sprt
from ..nn.options import TETRIS_OPTS as DEFAULT_OPTS, TETRIS_DEFAULTS
from ..ai.levels import fit_rating
from ..ai.search import SearchAI
from . import nn as tnn
from .search import TetrisSearchAI, PRESETS as TPRESETS, SCALE

# opponents of the teacher in the imitation games: (spec, share)
BOOT_MIX = (("tsearch:strong", 0.25), ("tsearch:hard", 0.15), ("tsearch:normal", 0.1), ("tsearch:aggressive", 0.1),
            ("tsearch:tspin", 0.05), ("search:strong", 0.2), ("search:aggressive", 0.1), ("search:hard", 0.05))
PUYO_OPPS = ("search:strong", "search:hard", "search:aggressive", "search:normal")
TETRIS_OPPS = ("tsearch:hard", "tsearch:strong", "tsearch:normal", "tsearch:aggressive")


def fields(vec):
    return (("rows", np.int16, (tnn.MAXC, tnn.ROWS)), ("vec", np.float16, (tnn.MAXC, vec)),
            ("mask", np.bool_, (tnn.MAXC,)), ("pi", np.float32, (tnn.MAXC,)), ("chosen", np.int16, ()),
            ("z", np.float32, ()), ("wv", np.float32, ()), ("wp", np.float32, ()))


FIELDS = fields(tnn.VEC)


class Stop(Exception):
    pass


class Buffer:
    def __init__(self, cap, vec=tnn.VEC):
        self.cap = int(cap)
        self.n = 0
        self.pos = 0
        self.fields = fields(vec)
        self.a = {k: np.zeros((self.cap,) + shp, dt) for k, dt, shp in self.fields}

    def add(self, rows):
        for r in rows:
            i = self.pos
            for k, _, _ in self.fields:
                self.a[k][i] = r[k]
            self.pos = (self.pos + 1) % self.cap
            self.n = min(self.cap, self.n + 1)

    def sample(self, k, rng):
        idx = rng.integers(0, self.n, size=min(k, self.n))
        return {key: v[idx] for key, v in self.a.items()}

    def save(self, path: Path, last=20_000):
        n = min(self.n, last)
        idx = (np.arange(self.pos - n, self.pos)) % self.cap
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **{k: v[idx] for k, v in self.a.items()})
        os.replace(tmp, path)

    def load(self, path: Path):
        """Add the samples saved in a file (nothing if it is missing or of another feature set)."""
        try:
            with np.load(path) as d:          # every d[k] unpacks the whole array: read each one once
                cols = {k: d[k] for k, _, _ in self.fields}
        except Exception:
            return
        n = min(len(cols["z"]), self.cap)
        if any(cols[k].shape[1:] != shp for k, _, shp in self.fields):
            return
        idx = (self.pos + np.arange(n)) % self.cap
        for k, _, _ in self.fields:
            self.a[k][idx] = cols[k][-n:] if n else cols[k][:0]
        self.pos = int((self.pos + n) % self.cap)
        self.n = min(self.cap, self.n + n)


def _sample(c, pi, chosen, wp=1.0):
    rows, vec, mask = tnn.pad(c)
    p = np.zeros(tnn.MAXC, np.float32)
    p[:len(pi)] = pi
    return dict(rows=rows, vec=vec, mask=mask, pi=p, chosen=int(chosen), z=0.0, wv=1.0, wp=float(wp))


def _index_of(c, mv):
    for k, m in enumerate(c.moves):
        if m == mv:
            return k
    for k, m in enumerate(c.moves):
        if (m.hold, m.x, m.y, m.rot) == (mv.hold, mv.x, mv.y, mv.rot):
            return k
    return -1


class TTrainer:
    def __init__(self, base_dir, bot_id, opts=None, pause_ev=None, stop_ev=None):
        self.base = Path(base_dir) if base_dir else None
        self.store = BotStore(self.base)
        self.bot_id = bot_id
        self.meta = self.store.load_meta(bot_id)
        if self.meta is None:
            raise FileNotFoundError(f"bot {bot_id} not found")
        self.set = {**DEFAULT_SETTINGS, **TETRIS_DEFAULTS, **self.meta["settings"]}
        self.o = {**DEFAULT_OPTS, **(opts or {})}
        self.pause_ev, self.stop_ev = pause_ev, stop_ev
        self.rng = np.random.default_rng()
        self.device = pick_device(self.o["device"])
        self.dir = self.store.path(bot_id)
        self.pool = ThreadPoolExecutor(max_workers=max(2, os.cpu_count() or 4))
        self.net = tnn.make_net(self.meta["arch"]).to(self.device)
        self.feat = int(self.meta["arch"].get("feat", 1))
        self.vec = tnn.vec_size(self.feat)
        self.fact_key = self.meta["arch"].get("fact_preset", "strong")
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=self.o["lr"], weight_decay=self.o["weight_decay"])
        self.buf = Buffer(self.o["buffer"], self.vec)
        self.expert = Buffer(self.o["buffer"], self.vec)
        self.user = Buffer(20_000, self.vec)
        self.user_files = set()          # replays already read
        self.c = dict(games=int(self.meta.get("games", 0)), steps=int(self.meta.get("steps", 0)), cycle=0,
                      run_games=0, budget=int(self.set["budget_games"]), pretrained_on=0)
        self.last = dict(loss_p=0.0, loss_v=0.0, eval_wr=None, eval_n=0, sp_win=None, harass_win=None, chain=0.0,
                         length=0.0, gps=0.0, entropy=None, value_acc=None, grad_norm=None, sps=None, app=None,
                         pvt_win=None)
        self.t_start = time.time()
        self.stage = "starting"
        self.opp_stats = {}
        self.net_lock = threading.Lock()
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
        torch.save({"model": self.net.state_dict(), "opt": self.opt.state_dict(), "c": c, "base": self.meta["best"]},
                   tmp)
        os.replace(tmp, self.dir / "train_state.pt")
        if with_buffer and self.buf.n:
            self.buf.save(self.dir / "buffer.npz")

        def upd(m):
            m["games"] = self.c["games"]
            m["steps"] = self.c["steps"]
        self.meta = self.store.update_meta(self.bot_id, upd)

    def progress(self, status="training", error=None):
        self.store.write_progress(self.bot_id, dict(
            status=status, stage=self.stage, games=self.c["games"], run_games=self.c["run_games"],
            budget=self.c["budget"], steps=self.c["steps"], cycle=self.c["cycle"], pid=os.getpid(),
            rating=self.meta.get("rating", 0.0), best=self.meta["best"], device=str(self.device), buffer=self.buf.n,
            buffer_cap=self.buf.cap, user_samples=self.user.n, expert_samples=self.expert.n, started=self.t_start,
            eval_every=int(self.o["eval_every"]), error=error, game="tetris", **self.last))

    def check(self):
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

    # ------------------------------------------------------------------ players
    def _agent(self, spec):
        kind, _, arg = spec.partition(":")
        if kind == "tsearch":
            # sparring partners look into fewer sampled futures than in a match, to keep practice games cheap
            p = TPRESETS[arg]
            p = replace(p, futures=min(p.futures, 2), extend=min(p.extend, 3))
            return TetrisSearchAI(p, seed=int(self.rng.integers(1 << 30))), "tetris"
        return SearchAI(arg, seed=int(self.rng.integers(1 << 30))), "puyo"

    def _teacher_agent(self, seed=None):
        """The teacher: for bots with search facts, the fact search itself (so its choice is the fact the
        network sees); otherwise the Tetris AI of the bot's teacher setting."""
        if self.feat >= 2:
            ag = TetrisSearchAI(tnn.fact_preset(self.fact_key), seed=seed)
            ag.delay_frames = 16
            return ag
        tkey = self.set.get("teacher", "strong")
        return TetrisSearchAI(tkey if tkey in TPRESETS else "strong", seed=seed)

    def _bot(self, net, temperature):
        ag = tnn.TNeuralAgent(net, self.device, temperature=temperature, seed=int(self.rng.integers(1 << 30)))
        ag.lock = self.net_lock
        return ag

    def play_game(self, players, learners, teacher_frac=0.0, seed=None):
        """players: [(agent, kind), (agent, kind)] (or one for solo); learners: seat indices whose moves become
        samples. Returns (samples per seat, winner, frames, stats)."""
        kinds = [k for _, k in players]
        m = Match(Rules(), n_players=len(players), seed=seed, kinds=kinds)
        m.max_frames = self.o["max_frames"]
        samples = {i: [] for i in learners}
        teacher = None
        while True:
            i = m.advance()
            if i is None:
                break
            agent, kind = players[i]
            o = m.observe(i)
            d = agent.decide(o)
            if i in learners and kind == "tetris":
                own = isinstance(agent, tnn.TNeuralAgent) and agent._last is not None and agent._last[0] is o
                c = agent._last[3] if own else tnn.candidates(o, feat=self.feat, fact_key=self.fact_key)
                if c is not None:
                    if isinstance(agent, tnn.TNeuralAgent):
                        pi = None
                        if own:
                            _, pf, v, _ = agent._last
                            pi = tnn.softmax((pf + agent.c_v * v) / max(0.05, self.o["tau_target"]))
                        if pi is None or len(pi) != len(c.moves):
                            pi = np.full(len(c.moves), 1.0 / len(c.moves), np.float32)
                        wp = 0.5
                        if teacher_frac > 0 and self.rng.random() < teacher_frac:
                            if c.choice is not None:
                                k = _index_of(c, c.choice)        # the fact search is the teacher
                            else:
                                if teacher is None:
                                    teacher = self._teacher_agent()
                                k = _index_of(c, teacher.decide(o).move)
                            if k >= 0:
                                pi = np.zeros(len(c.moves), np.float32)
                                pi[k] = 1.0
                                wp = 1.0
                        k = _index_of(c, d.move)
                    else:
                        # with search facts the target is the fact search's choice (what the teacher decides from)
                        k = _index_of(c, c.choice if (self.feat >= 2 and c.choice is not None) else d.move)
                        pi = np.zeros(len(c.moves), np.float32)
                        if k >= 0:
                            pi[k] = 1.0
                        wp = 1.0
                    if k >= 0:
                        samples[i].append(_sample(c, pi, k, wp))
            if kind == "tetris":
                m.apply_tmove(i, d.move, getattr(agent, "delay_frames", 0))
            else:
                m.apply_move(i, d.x, d.rot)
        w = m.winner
        for i, rows in samples.items():
            z = 0.0 if (w is None or w == -1 or len(players) == 1) else (1.0 if w == i else -1.0)
            n = len(rows)
            for k, r in enumerate(rows):
                # later positions say more about the result
                r["z"] = z
                r["wv"] = 0.3 + 0.7 * (k + 1) / max(1, n)
        stats = dict(frames=m.frame, moves=sum(p.moves for p in m.players),
                     attack=[sum(p.chains) if p.kind == "tetris" else 0 for p in m.players],
                     pieces=[p.moves for p in m.players])
        return samples, w, m.frame, stats

    # ------------------------------------------------------------------ learning
    def train_steps(self, n, sources):
        """n optimiser steps on batches mixed from (buffer, share) sources."""
        if n <= 0:
            return
        with fast_training(self.net, self.device) as precision:
            self._train_steps(int(n), sources, precision)

    def _train_steps(self, n, sources, precision):
        bs = int(self.o["batch"])
        t0 = time.time()
        lp_sum = lv_sum = ent_sum = gn_sum = 0.0
        acc_n = acc_ok = 0
        steps = 0
        for _ in range(n):
            parts = []
            for buf, share in sources:
                k = int(round(bs * share))
                if buf.n and k:
                    parts.append(buf.sample(k, self.rng))
            if not parts:
                break
            b = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
            B = len(b["z"])
            # only the legal placements go through the network: the padding (about 40% of the slots) would cost
            # time and mix empty boards, which are never seen in play, into the batch norm statistics
            di, ci = np.nonzero(b["mask"])
            n_legal = len(di)
            at = (torch.from_numpy(di).to(self.device), torch.from_numpy(ci).to(self.device))
            fill = even_batch(n_legal)
            rows = torch.from_numpy(b["rows"][di[fill], ci[fill]]).to(self.device)
            vec = torch.from_numpy(b["vec"][di[fill], ci[fill]].astype(np.float32)).to(self.device)
            mask = torch.from_numpy(b["mask"]).to(self.device)
            with precision():
                v1, pf1 = self.net(rows, vec)
            v = torch.zeros((B, tnn.MAXC), device=self.device).index_put(at, v1[:n_legal].float())
            logits = torch.full((B, tnn.MAXC), -1e9, device=self.device).index_put(at, pf1[:n_legal].float())
            pi = torch.from_numpy(b["pi"]).to(self.device)
            logp = F.log_softmax(logits, dim=1)
            wp = torch.from_numpy(b["wp"]).to(self.device)
            loss_p = -((pi * logp.masked_fill(~mask, 0.0)).sum(1) * wp).sum() / wp.sum().clamp(min=1e-6)
            chosen = torch.from_numpy(b["chosen"].astype(np.int64)).to(self.device)
            vc = v.gather(1, chosen[:, None]).squeeze(1)
            z = torch.from_numpy(b["z"]).to(self.device)
            wv = torch.from_numpy(b["wv"]).to(self.device)
            loss_v = (wv * (vc - z) ** 2).sum() / wv.sum().clamp(min=1e-6)
            loss = loss_p + loss_v
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
            self.opt.step()
            with torch.no_grad():
                p = logp.exp()
                ent = -(p * logp.masked_fill(~mask, 0.0)).sum(1).mean()
                dec = z != 0
                acc_n += int(dec.sum())
                acc_ok += int(((vc > 0) == (z > 0))[dec].sum())
            lp_sum += float(loss_p.detach())
            lv_sum += float(loss_v.detach())
            ent_sum += float(ent)
            gn_sum += float(gn)
            steps += 1
            self.c["steps"] += 1
            if steps % 50 == 0:
                self.check()
        if steps:
            self.last.update(loss_p=lp_sum / steps, loss_v=lv_sum / steps, entropy=ent_sum / steps,
                             grad_norm=gn_sum / steps, value_acc=acc_ok / max(1, acc_n),
                             sps=steps / max(1e-6, time.time() - t0))

    # ------------------------------------------------------------------ stages
    def load_user_data(self):
        """Read the user's games from saved replays (new files are picked up on every call). As for the Puyo bots,
        the human's moves are examples to copy and are judged by the result; in games this bot played against the
        human its own moves are judged by the result only."""
        from ..replay import list_replays, load_replay, tetris_samples
        from ..paths import replays_dir

        def row(item):
            (o, mv, z, _), copy_it = item
            c = tnn.candidates(o, feat=self.feat, fact_key=self.fact_key)
            k = _index_of(c, mv) if c is not None else -1
            if k < 0:
                return None
            pi = np.zeros(len(c.moves), np.float32)
            pi[k] = 1.0
            r = _sample(c, pi, k, wp=1.0 if copy_it else 0.0)
            r["z"] = 0.0 if z is None else float(z)
            r["wv"] = 0.0 if z is None else 0.5
            return r

        items = []
        for path in reversed(list_replays(replays_dir(self.base))[:400]):        # oldest first, as they were played
            if path.name in self.user_files:
                continue
            self.user_files.add(path.name)
            try:
                d = load_replay(path)
            except Exception:
                continue
            items += [(it, True) for it in tetris_samples(d, kinds=("human",))]
            if any(p.get("kind") == "human" for p in d.get("players", [])):
                items += [(it, False) for it in tetris_samples(d, kinds=("neural",), bot_id=self.bot_id)
                          if it[2] is not None]
        self.user.add([r for r in self.pool.map(row, items[-self.user.cap:]) if r is not None])

    def bootstrap(self):
        n = int(self.o["bootstrap_games"])
        if self.expert.n >= n * 40:
            return
        specs, shares = zip(*BOOT_MIX)
        shares = np.array(shares) / sum(shares)
        done = 0
        t0 = time.time()

        def one(g):
            teacher = self._teacher_agent(seed=g)
            opp = self._agent(specs[int(np.random.default_rng(g).choice(len(specs), p=shares))])
            players = [(teacher, "tetris"), opp] if g % 2 == 0 else [opp, (teacher, "tetris")]
            learner = 0 if g % 2 == 0 else 1
            return self.play_game(players, [learner], seed=int(self.rng.integers(1 << 30)))[0][learner]

        futs = [self.pool.submit(one, g) for g in range(n)]
        for f in futs:
            rows = f.result()
            self.expert.add(rows)
            done += 1
            if done % 8 == 0:
                self.stage = f"bootstrap: teacher games {done}/{n}"
                self.last["gps"] = done / max(1e-6, time.time() - t0)
                self.progress()
                self.check()
        self.expert.save(self.dir / "expert.npz", last=self.expert.n)

    def pretrain(self):
        total = self.expert.n + self.user.n
        if total <= self.c["pretrained_on"] * 1.2:           # nothing, or too little that is new
            return
        steps = min(int(self.o["pretrain_max_steps"]), int(self.o["pretrain_epochs"] * total / self.o["batch"]))
        share_u = 0.0
        if self.user.n and self.set.get("learn_user", True):
            share_u = float(self.set.get("user_mix", 0.3)) if self.expert.n else 1.0
        sources = [(self.expert, 1.0 - share_u), (self.user, share_u)]
        done = 0
        while done < steps:
            k = min(200, steps - done)
            self.train_steps(k, sources)
            done += k
            self.stage = f"imitation: learning from teacher games, step {done}/{steps}"
            self.progress()
        self.c["pretrained_on"] = total
        self.checkpoint()

    def selfplay_cycle(self):
        n = int(self.o["games_per_cycle"])
        pvt = float(self.set.get("pvt_share", 0.25))
        bot = lambda: (self._bot(self.net, self.o["tau_play"]), "tetris")            # noqa: E731
        best = lambda: (self._bot(self.best_net, 0.3), "tetris")                     # noqa: E731
        plan = []
        for g in range(n):
            r = self.rng.random()
            if r < self.o["mirror_frac"]:
                plan.append(("mirror", [bot(), bot()], [0, 1]))
            elif r < self.o["mirror_frac"] + pvt:
                spec = PUYO_OPPS[int(self.rng.integers(len(PUYO_OPPS)))]
                plan.append((spec, [bot(), self._agent(spec)], [0]))
            elif r < self.o["mirror_frac"] + pvt + 0.15:
                plan.append(("best", [bot(), best()], [0]))
            else:
                spec = TETRIS_OPPS[int(self.rng.integers(len(TETRIS_OPPS)))]
                plan.append((spec, [bot(), self._agent(spec)], [0]))
        t0 = time.time()
        futs = [self.pool.submit(self.play_game, players, learners, self.o["teacher_frac"],
                                 int(self.rng.integers(1 << 30))) for _, players, learners in plan]
        wins = []
        pvt_wins = []
        att, pcs = 0, 0
        lens = []
        for (key, players, learners), f in zip(plan, futs):
            samples, w, frames, st = f.result()
            for rows in samples.values():
                self.buf.add(rows)
            lens.append(st["moves"])
            att += st["attack"][0]
            pcs += st["pieces"][0]
            if key != "mirror":
                score = 1.0 if w == 0 else (0.5 if w == -1 else 0.0)
                (pvt_wins if key.startswith("search:") else wins).append(score)
                self.opp_stats[key] = 0.9 * self.opp_stats.get(key, score) + 0.1 * score
            self.check()
        self.c["games"] += n
        self.c["run_games"] += n
        self.last.update(sp_win=float(np.mean(wins)) if wins else None,
                         pvt_win=float(np.mean(pvt_wins)) if pvt_wins else None,
                         length=float(np.mean(lens)), app=att / max(1, pcs),
                         gps=n / max(1e-6, time.time() - t0))

    def evaluate(self, force_rating=False):
        """Gate the candidate against the current best: paired games (same pieces, sides swapped) in chunks of
        eval_games until the sequential test decides. A fixed 55% of 48 games let an equal network through about
        one time in four."""
        chunk = max(2, int(self.o["eval_games"]))
        chunk += chunk % 2
        gate = float(self.o["gate"])
        cap = chunk if gate <= 0 else max(chunk, int(self.o["eval_max_games"]))

        def one(job):
            g, seed = job
            a, b = (self._bot(self.net, 0.0), "tetris"), (self._bot(self.best_net, 0.0), "tetris")
            players = [a, b] if g % 2 == 0 else [b, a]
            _, w, _, _ = self.play_game(players, [], seed=seed)
            me = 0 if g % 2 == 0 else 1
            return 1.0 if w == me else (0.5 if w == -1 else 0.0)

        scores = []
        verdict = None
        while len(scores) < cap and verdict is None:
            self.stage = f"evaluation vs current best ({len(scores)} games played, up to {cap})"
            self.progress()
            self.check()
            seeds = self.rng.integers(1, 1 << 30, size=chunk // 2)
            scores += list(self.pool.map(one, [(g, int(seeds[g // 2])) for g in range(chunk)]))
            if gate > 0:
                verdict = sprt(scores, self.o)
        n = len(scores)
        wr = float(np.mean(scores))
        self.last["eval_wr"] = wr
        self.last["eval_n"] = n
        promoted = verdict if verdict is not None else wr >= gate
        promoted = promoted or (self.meta["best"] <= 1 and wr >= 0.5)       # anything beats an untrained network
        if promoted or force_rating:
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
                m["vs_prev"] = dict(wr=wr, games=n)
            self.store.update_meta(self.bot_id, upd)
            v = self.store.save_version(self.bot_id, self.net.state_dict(), rating=rating,
                                        note=f"beat v{self.meta['best']} {wr * 100:.0f}% over {n} games",
                                        extra=dict(ladder=float(ladder), presets=presets, eval_wr=wr))
            self.meta = self.store.load_meta(self.bot_id)
            self.best_net = copy.deepcopy(self.net).eval()
            self.stage = f"promoted to v{v} (rating {rating:.0f})"
        return promoted, wr

    def rate_vs_presets(self):
        n = int(self.o["preset_games"])
        out = {}
        keys = ["easy", "normal", "hard"]
        for key in list(keys):
            self.stage = f"rating games vs Tetris {key}"
            self.progress()

            def one(g, key=key):
                a = (self._bot(self.net, 0.0), "tetris")
                b = (TetrisSearchAI(key, seed=g), "tetris")
                players = [a, b] if g % 2 == 0 else [b, a]
                _, w, _, _ = self.play_game(players, [], seed=9000 + g // 2)
                me = 0 if g % 2 == 0 else 1
                return 1.0 if w == me else (0.5 if w == -1 else 0.0)

            res = list(self.pool.map(one, range(n)))
            out[f"t:{key}"] = dict(w=float(sum(res)), n=len(res))
            if np.mean(res) >= 0.5 and key == "hard" and "strong" not in keys:
                keys.append("strong")
                res2 = list(self.pool.map(lambda g: one(g, "strong"), range(n)))
                out["t:strong"] = dict(w=float(sum(res2)), n=len(res2))
            if np.mean(res) < 0.25:
                break
        return out, fit_rating(out, {k: SCALE.rating(k[2:]) for k in out})

    def log_metric(self):
        row = dict(t=time.time(), games=self.c["games"], steps=self.c["steps"], cycle=self.c["cycle"],
                   rating=self.meta.get("rating", 0.0), ladder=self.meta.get("ladder", 1000.0), best=self.meta["best"],
                   stage=self.stage, **self.last)
        row["opp"] = {k: round(v, 3) for k, v in sorted(self.opp_stats.items())}
        self.store.append_metric(self.bot_id, row)

    # ------------------------------------------------------------------ main loop
    def run(self):
        try:
            self.progress()
            if self.set.get("learn_user", True):
                self.stage = "reading your replays"
                self.progress()
                self.load_user_data()
            if self.set.get("learn_search", True):
                self.bootstrap()
            else:
                self.expert.n = self.expert.pos = 0
            self.pretrain()
            if self.meta["best"] <= 1 and (self.expert.n or self.user.n):
                # the imitation network becomes version 2 once it beats the untrained one
                self.evaluate(force_rating=True)
            if self.set.get("selfplay", True):
                while self.c["run_games"] < self.c["budget"]:
                    self.c["cycle"] += 1
                    self.stage = f"self-play round {self.c['cycle']}"
                    self.progress()
                    if self.set.get("learn_user", True):
                        self.load_user_data()          # pick up games played while training
                    self.selfplay_cycle()
                    steps = int(self.o["reuse"] * self.o["games_per_cycle"] * 150 / self.o["batch"])
                    self.stage = f"learning from self-play, round {self.c['cycle']}"
                    self.progress()
                    srcs = [(self.buf, 0.75), (self.expert, 0.25 if self.expert.n else 0.0)]
                    if self.user.n and self.set.get("learn_user", True):
                        srcs.append((self.user, float(self.set.get("user_mix", 0.3)) * 0.5))
                    self.train_steps(steps, srcs)
                    if self.c["cycle"] % int(self.o["eval_every"]) == 0:
                        self.evaluate()
                    self.log_metric()
                    if self.c["cycle"] % 2 == 0:
                        self.checkpoint(with_buffer=True)
                if self.c["cycle"] % int(self.o["eval_every"]):
                    self.evaluate()                    # the last rounds of the run count too
            self.checkpoint(with_buffer=True)
            self.stage = "finished"
            self.log_metric()
            self.progress("finished")
        except Stop:
            self.checkpoint(with_buffer=True)
            self.stage = "stopped"
            self.progress("stopped")
        except Exception:
            self.progress("error", error=traceback.format_exc())
            raise
        finally:
            self.pool.shutdown(wait=False, cancel_futures=True)
