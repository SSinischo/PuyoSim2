"""Search facts: what exact simulation says about each candidate move, as inputs for the network.

A neural bot with facts (feature set 2) does not have to discover chains from raw pixels, and it
does not follow the search AI's build / fire / counter rules either. The search only reports
facts per first move - the chain it fires now, the best chain it can fire within the visible
pairs, the chain it can grow to over sampled futures, how many unseen pairs would fire it, how
efficiently it is built - plus what the opponent can fire with their visible pairs. The network
weighs these against the whole game situation and chooses by its own win estimate.

The same search settings are used in training and in play (more sampled futures make the facts
more accurate without changing their scale), so the network sees facts of the kind it learned on.
"""
from __future__ import annotations

import numpy as np

from .. import core
from ..rules import W
from .features import glog
from ..ai import search_core as sc
from ..ai.search import (Preset, SearchAI, SearchSession, _Beam, ALL_CLEAR_POINTS, RESPONSE_DEPTH, pace,
                         resolve_turns)

N_FACTS = 25                   # feature set 3 (feature set 2 uses the first 21)
FACT_NAMES = ("garbage fired now", "best chain within the visible pairs (garbage)", "its length",
              "moves until it fires", "expected chain potential (garbage)", "expected chain value (garbage)",
              "expected chain length", "expected chain fired in the sampled futures (garbage)",
              "search evaluation of the best line", "evaluation of the board", "first unseen pair fires (garbage)",
              "share of unseen pairs that fire it", "wasted blobs in the potential chain", "blobs on the board",
              "opponent's best chain within its visible pairs (garbage)", "moves until it fires",
              "opponent's best answer while this move's chain resolves (garbage)", "garbage that buries the opponent",
              "kill margin after incoming and their answer", "garbage left after cancelling the incoming",
              "chain now against the chain building is expected to bring",
              # feature set 3: the incoming garbage falls on the searched boards when it is due
              "urgency of the incoming garbage (1 = lands after this move)",
              "room left in the spawn column once the incoming garbage has fallen",
              "share of sampled futures the move survives (or fires before it is buried)",
              "garbage left after cancelling the incoming with a chain fired before it lands")
FEAT_FACTS = {2: 21, 3: 25}
EFFICIENCY_WEIGHT = 300.0      # search_core w[24]: penalty per blob a potential chain pops beyond 4 per link
# Measured as a plain search AI against Strong (48 paired games each): depth 5 won 33%, depth 6 56%
# (max chain 8.9 vs 7.8), at a third of Strong's thinking time. A wider search at play time than in
# training made the network worse (its facts no longer look like the ones it learned on).
FACT_WIDTH, FACT_DEPTH = 16, 6
TRAIN_FUTURES = 3
PLAY_FUTURES = {"fast": 2, "balanced": 3, "strong": 6}


def fact_weights():
    w = sc.default_weights()
    w[10] = 0.5
    w[24] = EFFICIENCY_WEIGHT
    return w


# The opponent's answers are searched with the plain evaluation: links of 5-6 blobs make a chain
# shorter but score more per link, so the efficiency term would underestimate what they can send.
OPP_WEIGHTS = sc.default_weights()
OPP_WEIGHTS[10] = 0.5
OPP_WEIGHTS[24] = 0.0


def _g(score, tp):
    """Points -> garbage on a log scale (features.glog)."""
    return glog(np.asarray(score, dtype=np.float64) / tp)


class _FactSession(SearchSession):
    waits_for_stored = False     # the facts the bots learned on let it fall at once

    def _decide(self):           # facts only: the decision layer is not used
        return None


class FactSearch:
    """Incremental: step() adds one sampled future; table() gives the facts found so far.

    feat is the bot's feature set: 2 keeps the facts the first fact bots learned on (no garbage on
    the searched boards), 3 lets the incoming garbage fall and adds the survival facts."""

    def __init__(self, obs, futures=TRAIN_FUTURES, seed=None, weights=None, width=None, feat=3):
        self.feat = int(feat)
        p = Preset("facts", "Facts", lookahead=3, width=int(width or FACT_WIDTH), depth=FACT_DEPTH,
                   futures=int(futures), counter=False, kill=False, verify=False, resp_width=16, resp_samples=2,
                   garbage_sim=self.feat >= 3)
        self.ai = SearchAI(p, seed=seed, weights=fact_weights() if weights is None else weights)
        self.obs = obs
        self.s = _FactSession(self.ai, obs)
        self.started = False
        self._opp = None

    @classmethod
    def from_session(cls, session: SearchSession, feat: int = 3) -> "FactSearch":
        """Wrap an already-run SearchSession so table() extracts facts without re-searching."""
        fs = cls.__new__(cls)
        fs.feat = int(feat)
        fs.ai = session.ai
        fs.obs = session.o
        fs.s = session
        fs.started = True
        fs._opp = None
        return fs

    def step(self) -> bool:
        s = self.s
        if not self.started:
            self.started = True
            s._root()
            s.stage = 1
            return s.n_fut < s.max_futures
        if s.n_fut >= s.max_futures:
            return False
        s._futures(1)
        return s.n_fut < s.max_futures

    def run(self):
        while self.step():
            pass
        return self.table()

    def _opp_facts(self):
        if self._opp is None:
            o = self.obs
            self._opp = (0.0, 0.0)
            self._near = np.zeros(4)            # best chain the opponent fires within t = 1..3 moves
            if not o.solo and not o.score_battle and getattr(o, "opp_kind", "puyo") != "tetris":
                bm = _Beam()
                pairs = np.array(o.opp_pairs[:3], dtype=np.int8)
                bm.run(np.ascontiguousarray(o.opp_board, dtype=np.int8), pairs, len(pairs), 12, OPP_WEIGHTS,
                       o.colors)
                for m in range(22):
                    if bm.fire[m] > 0:
                        d = int(bm.fdepth[m]) + 1
                        self._near[d:] = np.maximum(self._near[d:], bm.fire[m])
                if o.opp_all_clear:
                    self._near = np.where(self._near > 0, self._near + ALL_CLEAR_POINTS, 0)
                k = int(np.argmax(bm.fire))
                if bm.fire[k] > 0:
                    tp = max(1, o.target_points)
                    self._opp = (float(_g(bm.fire[k], tp)), float(bm.fdepth[k]) / 2.0)
        return self._opp

    def _answer(self, t):
        """Best chain the opponent can fire within t moves: exact over its visible pairs, sampled
        futures beyond (searched only when a move's chain needs it)."""
        self._opp_facts()
        if t <= 3:
            return float(self._near[t])
        return float(max(self._opp_answers()[t], self._near[3]))

    def _opp_answers(self, samples=2, width=10):
        """answer[t] = the biggest chain the opponent fires within t moves (t = 1..RESPONSE_DEPTH), the
        most over `samples` sampled futures after their visible pairs. One search per sample: each
        first move's best chain and when it fires, so a smaller chain that fires sooner after the
        same first move is missed (a slight underestimate)."""
        if getattr(self, "_answers", None) is not None:
            return self._answers
        o = self.obs
        best = np.zeros(RESPONSE_DEPTH + 1)
        if getattr(o, "opp_kind", "puyo") == "tetris":
            from ..ai.search import TETRIS_PIECE_FRAMES, TETRIS_ATTACK_PER_PIECE, NUISANCE_PER_LINE
            tp = max(1, o.target_points)
            mf = pace(o)[1]
            for t in range(1, RESPONSE_DEPTH + 1):
                pieces = t * mf / TETRIS_PIECE_FRAMES
                best[t] = int(pieces * TETRIS_ATTACK_PER_PIECE * NUISANCE_PER_LINE) * tp
            self._answers = best
            return best
        ob = np.ascontiguousarray(o.opp_board, dtype=np.int8)
        known = [tuple(p) for p in o.opp_pairs[:3]]
        rng = self.ai.rng
        depth = int(min(RESPONSE_DEPTH, max(4, getattr(self, "_depth", RESPONSE_DEPTH))))
        bm = _Beam()
        for _ in range(samples):
            seq = rng.integers(1, o.colors + 1, size=(depth, 2)).astype(np.int8)
            for i, p in enumerate(known[:depth]):
                seq[i] = p
            bm.run(ob, seq, depth, width, OPP_WEIGHTS, o.colors)
            for m in range(22):
                if bm.fire[m] > 0:
                    d = int(bm.fdepth[m]) + 1          # fires on its (d)th move
                    best[d:] = np.maximum(best[d:], bm.fire[m])
        if o.opp_all_clear:
            best = np.where(best > 0, best + ALL_CLEAR_POINTS, 0)
        self._answers = best
        return best

    def table(self) -> np.ndarray:
        """Facts per move index, shape (22, N_FACTS), float32 (rows of illegal moves are zero)."""
        if not self.started:
            self.step()
        s, o = self.s, self.obs
        tp = max(1, o.target_points)
        vis = s.vis
        later = np.where(vis.fdepth >= 1, vis.fire, 0)
        if s.n_fut > 0:
            cnt = np.maximum(s.fut_cnt, 1)
            ok = s.fut_cnt > 0
            bval = np.where(ok, s.fut_sum / cnt, vis.val)
            bpot = np.where(ok, s.fut_pot / cnt, vis.pot[:, 0])
            bchain = np.where(ok, s.fut_chain / cnt, vis.pot[:, 1])
            badj = np.where(ok, s.fut_adj / cnt, np.maximum(vis.pot[:, 2], later))
            ffire = s.fut_fire / s.n_fut
        else:
            bval = vis.val.astype(np.float64)
            bpot = vis.pot[:, 0].astype(np.float64)
            bchain = vis.pot[:, 1].astype(np.float64)
            badj = np.maximum(vis.pot[:, 2], later).astype(np.float64)
            ffire = later.astype(np.float64)
        building = bval > -1e17           # moves that fire a chain now have no building line
        f = np.zeros((22, N_FACTS), dtype=np.float32)
        bonus = ALL_CLEAR_POINTS if o.all_clear else 0
        fired = s.r_chain >= 1
        f[:, 0] = np.where(fired, _g(s.r_score + bonus, tp), 0.0)
        f[:, 1] = _g(later, tp)
        f[:, 2] = np.where(later > 0, vis.fchain, 0) / 10.0
        f[:, 3] = np.where(later > 0, vis.fdepth, 0) / 2.0
        f[:, 4] = np.where(building, _g(bpot, tp), 0.0)
        f[:, 5] = np.where(building, _g(badj, tp), 0.0)
        f[:, 6] = np.where(building, bchain, 0.0) / 10.0
        f[:, 7] = _g(ffire, tp)
        f[:, 8] = np.where(building, np.tanh(bval / 8000.0), 0.0)
        f[:, 9] = np.where(s.r_legal > 0, np.tanh(np.maximum(s.r_eval, -1e6) / 8000.0), 0.0)
        if s.x_ok:
            f[:, 10] = _g(s.x_fire, tp)
            f[:, 11] = s.x_outs
        hs = np.zeros(W, dtype=np.int32)
        scr = _scratch()
        for m in np.flatnonzero(s.r_legal):
            b = s.r_boards[m]
            core.get_heights(b, hs)
            f[m, 13] = core.count_blobs(b) / 72.0
            wb = b.copy()
            sc.potential(wb, hs, o.colors, 2, *scr)
            f[m, 12] = min(max(0, int(scr[4][3]) - 4 * int(scr[5][1])), 16) / 8.0
        of, od = self._opp_facts()
        f[:, 14] = of
        f[:, 15] = od
        if not o.solo and not o.score_battle:
            # Firing first only pays if the opponent cannot answer with more while the chain resolves:
            # they keep building for 1 + links * LINK_FRAMES / MOVE_FRAMES moves. The answer is their
            # best chain over sampled futures in that many moves (a quiet move: the near future).
            def turns(chain, wait=0):
                return int(min(RESPONSE_DEPTH, resolve_turns(o, chain, wait)))
            ts = {}
            for m in np.flatnonzero(s.r_legal):
                if s.r_chain[m] >= 2:
                    ts[m] = turns(int(s.r_chain[m]))
                elif later[m] > 0:
                    ts[m] = turns(int(vis.fchain[m]), int(vis.fdepth[m]))
                else:
                    ts[m] = 3
            self._depth = max(ts.values(), default=3)     # search only as far as the slowest chain needs
            ohs = np.zeros(W, dtype=np.int32)
            core.get_heights(np.ascontiguousarray(o.opp_board, dtype=np.int8), ohs)
            need = 6 * max(0, 12 - int(ohs[2]))           # garbage that fills their spawn column
            f[:, 17] = glog(need)
            inc = max(0, int(o.incoming_final))
            # The margins a firing decision turns on, in garbage (72 = a full board), so the network
            # does not have to learn the arithmetic from a few thousand examples:
            #   18: what is left for them after my garbage cancels the incoming and their best answer,
            #       beyond what buries them (> 0: the chain should kill even if they answer)
            #   19: my garbage minus the incoming (>= 0: it cancels everything coming)
            #   20: the chain now against the biggest chain building is expected to bring
            grow = max((float(badj[k]) for k in np.flatnonzero(building & (s.r_legal > 0))), default=0.0) / tp
            for m, t in ts.items():
                ans = self._answer(t) / tp
                f[m, 16] = glog(ans)
                g = (s.r_score[m] + bonus) / tp if s.r_chain[m] >= 2 else (later[m] / tp if later[m] > 0 else 0.0)
                if g > 0:
                    f[m, 18] = np.clip((g - inc - ans - need) / 72.0, -4.0, 4.0)
                    f[m, 19] = np.clip((g - inc) / 72.0, -4.0, 4.0)
                else:
                    f[m, 19] = np.clip(-inc / 72.0, -4.0, 4.0)
                if s.r_chain[m] >= 2:
                    f[m, 20] = min(3.0, g / max(1.0, grow))
            if self.feat >= 3:
                self._survival(f, inc, later, building)
        f[s.r_legal == 0] = 0.0
        return f[:, :FEAT_FACTS.get(self.feat, N_FACTS)]

    def _survival(self, f, inc, later, building):
        """Facts 21-24: how soon the incoming garbage lands, the room it leaves, how often the
        move's line survives it, and whether a chain fired in time cancels it."""
        s, o = self.s, self.obs
        tp = max(1, o.target_points)
        legal = np.flatnonzero(s.r_legal)
        f[legal, 23] = 1.0
        if inc <= 0:
            return
        land = 0 if o.pending_ready > 0 else int(o.opp_eta) // pace(o)[1]   # placement after which it falls
        f[legal, 21] = 1.0 / (land + 1)
        hs = np.zeros(W, dtype=np.int32)
        bonus = ALL_CLEAR_POINTS if o.all_clear else 0
        dead = getattr(s, "fut_dead", None)
        for m in legal:
            core.get_heights(s.r_boards[m], hs)
            f[m, 22] = np.clip((12.0 - hs[2] - min(inc, 72) / 6.0) / 12.0, -2.0, 1.0)
            if building[m]:
                if s.n_fut > 0 and dead is not None:
                    f[m, 23] = 1.0 - dead[m] / max(1.0, s.fut_cnt[m])
                elif s.n_fut == 0:
                    f[m, 23] = 0.0 if s.vis.val[m] <= sc.DEAD_VAL + 1.0 and later[m] <= 0 else 1.0
            if s.r_chain[m] >= 1:
                g = (s.r_score[m] + bonus) / tp
            elif later[m] > 0 and s.vis.fdepth[m] <= land:
                g = later[m] / tp
            else:
                g = 0.0
            f[m, 24] = np.clip((g - inc) / 72.0, -4.0, 4.0)


def _scratch():
    return (np.empty(W * 13, dtype=np.int16), np.empty((W, 13), dtype=np.int8), np.zeros((W, 13), dtype=np.int8),
            np.zeros((W, 13), dtype=np.int8), np.zeros(4, dtype=np.int32), np.zeros(sc.N_POT, dtype=np.int32))


def facts(obs, futures=TRAIN_FUTURES, seed=None, feat=3) -> np.ndarray:
    return FactSearch(obs, futures=futures, seed=seed, feat=feat).run()
