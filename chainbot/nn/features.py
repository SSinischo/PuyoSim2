"""Turning game states into network inputs, and expanding a state into its after-move states.

A state is stored compactly (int8 boards, the visible pairs and a small float vector); the one-hot
encoding happens inside the network on whatever device it runs on. Only information a player can
see is used: both boards, the visible queue, garbage counters and scores.
"""
from __future__ import annotations

import numpy as np

from .. import core
from ..rules import W, H, SPAWN_X, SPAWN_Y, Rules
from ..ai import search_core as sc

S = 17                       # length of the scalar vector (feature set 1)
ALL_CLEAR_POINTS = 2100
N_FACTS = 21                 # feature set 2 appends the search facts of each move (facts.py)
# feature set 3: the fact search lets the incoming garbage fall on the boards it searches, and
# four facts about surviving it are added
N_FACTS_BY_FEAT = {2: 21, 3: 25}


def n_facts(feat) -> int:
    return N_FACTS_BY_FEAT.get(int(feat), 0) if int(feat) >= 2 else 0


def scal_size(feat=1) -> int:
    return S + n_facts(feat)


def glog(g):
    """Garbage on a log scale: 6 (a row) -> 0.25, 72 (a full board) -> 0.93, 300 -> 1.42, 1000 -> 1.85.
    Feature set 1 clips garbage at 120, where a 400 and a 900 garbage chain look the same; but who
    wins a chain battle is decided by exactly that difference."""
    return np.log2(1.0 + np.maximum(np.asarray(g, dtype=np.float64), 0.0) / 6.0) / 4.0


class State:
    __slots__ = ("board", "opp_board", "pairs", "pending", "ready", "opp_pending", "ac", "oac", "score",
                 "opp_score", "frame", "eta", "tp", "solo", "sb", "incf", "colors", "pot", "opot", "move_no",
                 "dropped", "dead", "fever")


def _scal_row(st) -> np.ndarray:
    v = np.empty(S, dtype=np.float32)
    v[0] = min(st.pending / 30.0, 4.0)
    v[1] = min(st.ready / 30.0, 4.0)
    v[2] = min(st.opp_pending / 30.0, 4.0)
    v[3] = 1.0 if st.ac else 0.0
    v[4] = 1.0 if st.oac else 0.0
    v[5] = np.tanh((st.score - st.opp_score) / 20000.0)
    v[6] = min(st.frame / 10800.0, 2.0)
    v[7] = min(st.eta / 300.0, 2.0)
    v[8] = st.tp / 70.0
    v[9] = 1.0 if st.solo else 0.0
    v[10] = 1.0 if st.sb else 0.0
    v[11] = min(st.incf / 30.0, 4.0)
    v[12] = min(st.pot[0] / 20000.0, 3.0)
    v[13] = st.pot[1] / 10.0
    v[14] = st.pot[2] / 2.0
    v[15] = min(st.opot[0] / 20000.0, 3.0)
    v[16] = st.opot[1] / 10.0
    return v


class Expansion:
    """All legal moves of a state and the states they lead to (as arrays)."""
    __slots__ = ("moves", "boards", "scal", "pairs", "score", "chain", "dead", "pot", "gen", "clear")


class Featurizer:
    def __init__(self, weights=None, max_drop=None, seed=None, feat=1):
        self.feat = int(feat)
        self.ns = scal_size(self.feat)
        self.wts = sc.default_weights() if weights is None else weights
        self.max_drop = Rules().max_garbage_drop if max_drop is None else int(max_drop)
        self.grng = np.random.default_rng(seed)     # columns of a partial garbage row
        self.hs = np.zeros(W, dtype=np.int32)
        self.grp = np.empty(W * H, dtype=np.int16)
        self.wb = np.empty((W, H), dtype=np.int8)
        self.mark = np.zeros((W, H), dtype=np.int8)
        self.fall = np.zeros((W, H), dtype=np.int8)
        self.info = np.zeros(4, dtype=np.int32)
        self.potb = np.zeros(5, dtype=np.int32)
        self.r_legal = np.zeros(22, dtype=np.int8)
        self.r_score = np.zeros(22, dtype=np.int32)
        self.r_chain = np.zeros(22, dtype=np.int32)
        self.r_eval = np.zeros(22)
        self.r_pot = np.zeros((22, 3), dtype=np.int32)
        self.r_flags = np.zeros(22, dtype=np.int8)
        self.r_boards = np.zeros((22, W, H), dtype=np.int8)

    def potential(self, board, colors):
        b = np.ascontiguousarray(board, dtype=np.int8).copy()
        core.get_heights(b, self.hs)
        sc.potential(b, self.hs, colors, 2, self.grp, self.wb, self.mark, self.fall, self.info, self.potb)
        return int(self.potb[0]), int(self.potb[1]), int(self.potb[2])

    def state(self, obs) -> State:
        st = State()
        st.board = np.ascontiguousarray(obs.board, dtype=np.int8)
        st.opp_board = np.ascontiguousarray(obs.opp_board, dtype=np.int8)
        st.pairs = [tuple(p) for p in obs.pairs[:3]]
        st.pending = int(obs.pending)
        st.ready = int(obs.pending_ready)
        st.opp_pending = int(obs.opp_pending)
        st.ac = bool(obs.all_clear)
        st.oac = bool(obs.opp_all_clear)
        st.score = int(obs.score)
        st.opp_score = int(obs.opp_score)
        st.frame = int(obs.frame)
        st.eta = int(obs.opp_eta)
        st.tp = max(1, int(obs.target_points))
        st.solo = bool(obs.solo)
        st.sb = bool(obs.score_battle)
        st.incf = int(obs.incoming_final)
        st.colors = int(obs.colors)
        st.move_no = int(obs.move_no)
        st.fever = bool(getattr(obs, "fever", False))
        st.dropped = 0
        st.dead = False
        st.pot = self.potential(st.board, st.colors)
        st.opot = (0, 0, 0) if st.solo else self.potential(st.opp_board, st.colors)
        return st

    def arrays(self, st):
        """(board, opp_board, pairs(3,2), scal(S,)) for one state."""
        pairs = np.zeros((3, 2), dtype=np.int8)
        for i, p in enumerate(st.pairs[:3]):
            pairs[i] = p
        row = _scal_row(st)
        if self.ns > S:
            row = np.concatenate([row, np.zeros(self.ns - S, dtype=np.float32)])
            for k, g in ((0, st.pending), (1, st.ready), (2, st.opp_pending), (11, st.incf)):
                row[k] = glog(g)
        return st.board, st.opp_board, pairs, row

    def expand(self, st, facts=None) -> Expansion | None:
        """Simulate every legal placement of the current pair with the real rules. With feature
        set 2 and up, facts (22, n_facts) are the search facts of each move (zeros when not given)."""
        ca, cc = st.pairs[0]
        if ca == 0:
            return None
        sc.root_moves(st.board, ca, cc, self.wts, st.colors, self.r_legal, self.r_score, self.r_chain,
                      self.r_eval, self.r_pot, self.r_flags, self.r_boards)
        moves = np.flatnonzero(self.r_legal)
        n = len(moves)
        if n == 0:
            return None
        e = Expansion()
        e.moves = moves
        e.boards = self.r_boards[moves].copy()
        chain = self.r_chain[moves].astype(np.int64)
        popped = chain > 0
        score = self.r_score[moves].astype(np.int64) + np.where(popped & st.ac, ALL_CLEAR_POINTS, 0)
        flags = self.r_flags[moves]
        versus = not (st.solo or st.sb)
        gen = np.where(popped, score // st.tp, 0) if versus else np.zeros(n, dtype=np.int64)
        e.score = score
        e.chain = chain
        e.gen = gen
        e.dead = (flags & 1) != 0
        e.clear = (flags & 2) != 0
        e.pot = self.r_pot[moves].copy()
        pend = np.maximum(0, st.pending - gen)
        ready = np.maximum(0, st.ready - gen)
        oppp = (st.opp_pending + np.maximum(0, gen - st.pending)) if not st.solo else np.zeros(n)
        incf = np.maximum(0, st.incf - gen)
        ac = np.where(popped, e.clear, st.ac)
        sv = np.zeros((n, self.ns), dtype=np.float32)
        if self.ns > S and facts is not None:
            sv[:, S:] = facts[moves]
        sv[:, 0] = np.minimum(pend / 30.0, 4.0)
        sv[:, 1] = np.minimum(ready / 30.0, 4.0)
        sv[:, 2] = np.minimum(oppp / 30.0, 4.0)
        sv[:, 3] = ac
        sv[:, 4] = 1.0 if st.oac else 0.0
        sv[:, 5] = np.tanh((st.score + score - st.opp_score) / 20000.0)
        sv[:, 6] = min(st.frame / 10800.0, 2.0)
        sv[:, 7] = min(st.eta / 300.0, 2.0)
        sv[:, 8] = st.tp / 70.0
        sv[:, 9] = 1.0 if st.solo else 0.0
        sv[:, 10] = 1.0 if st.sb else 0.0
        sv[:, 11] = np.minimum(incf / 30.0, 4.0)
        sv[:, 12] = np.minimum(e.pot[:, 0] / 20000.0, 3.0)
        sv[:, 13] = e.pot[:, 1] / 10.0
        sv[:, 14] = e.pot[:, 2] / 2.0
        sv[:, 15] = min(st.opot[0] / 20000.0, 3.0)
        sv[:, 16] = st.opot[1] / 10.0
        if self.ns > S:                     # feature set 2: garbage on a log scale (no clipping)
            sv[:, 0] = glog(pend)
            sv[:, 1] = glog(ready)
            sv[:, 2] = glog(oppp)
            sv[:, 11] = glog(incf)
        e.scal = sv
        pairs = np.zeros((3, 2), dtype=np.int8)
        pairs[0] = st.pairs[1]
        pairs[1] = st.pairs[2]
        e.pairs = pairs
        return e

    def child(self, st, e, j) -> State:
        """Materialise the state where the j-th move leaves the player to place the next pair
        (queue shifted by one, third pair unknown).

        The garbage that is ready falls before the next pair, as in the engine: full rows exactly, a
        partial row into sampled columns. Under Tsu rules it falls after every placement (what a
        chain did not offset); under Fever rules only after a placement that does not pop. dead marks
        a child whose garbage fills the spawn cell (the player loses).
        """
        c = State()
        c.board = e.boards[j]
        c.opp_board = st.opp_board
        c.pairs = [st.pairs[1], st.pairs[2], (0, 0)]
        g = int(e.gen[j])
        c.pending = max(0, st.pending - g)
        c.ready = max(0, st.ready - g)
        c.dropped = 0
        c.dead = False
        c.pot = (int(e.pot[j, 0]), int(e.pot[j, 1]), int(e.pot[j, 2]))
        c.fever = st.fever
        if c.ready > 0 and not e.dead[j] and not (st.fever and e.chain[j] > 0):
            n = min(c.ready, self.max_drop)
            b = e.boards[j].copy()
            core.get_heights(b, self.hs)
            core.drop_garbage(b, self.hs, n, self.grng.permutation(W).astype(np.int8), self.fall)
            c.board = b
            c.ready -= n
            c.pending = max(0, c.pending - n)
            c.dropped = n
            c.dead = bool(b[SPAWN_X, SPAWN_Y] != 0)
            c.pot = self.potential(b, st.colors)
        c.opp_pending = 0 if st.solo else st.opp_pending + max(0, g - st.pending)
        c.ac = bool(e.clear[j]) if e.chain[j] > 0 else st.ac
        c.oac = st.oac
        c.score = st.score + int(e.score[j])
        c.opp_score = st.opp_score
        c.frame = st.frame
        c.eta = st.eta
        c.tp = st.tp
        c.solo = st.solo
        c.sb = st.sb
        c.incf = max(0, st.incf - g - c.dropped)
        c.colors = st.colors
        c.move_no = st.move_no + 1
        c.opot = st.opot
        return c
