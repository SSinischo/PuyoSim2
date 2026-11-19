"""A neural bot as a player.

Every legal placement is simulated with the real rules; the network scores the resulting positions
(preference + value). Speed/strength modes:
  fast     - one move ahead
  balanced - two moves ahead for the best few candidates
  strong   - two moves ahead for every candidate
Hints run the deepest setting step by step, so the suggestion improves while the player waits.
"""
from __future__ import annotations

import numpy as np

from ..ai.base import Agent, Session, Decision
from .facts import FactSearch, PLAY_FUTURES, TRAIN_FUTURES, FACT_DEPTH
from .features import Featurizer
from .model import infer

MODES = ("fast", "balanced", "strong")
C_V = 2.0          # weight of the value estimate against the preference logits
# With search facts the win estimate is grounded in exact search and gets more say when choosing.
# Measured against Strong (64 paired games each, same network): weight 2: 34%, 6: 33%, 15: 45%,
# 40: 12%, 200: 17%. The instinct builds well and the win estimate judges when to fire; either alone
# is weak. Its policy targets use a gentler weight, so the instinct keeps what it learned about building.
C_V_FACTS = 15.0
C_V_FACTS_TARGET = 6.0
MIX2 = 0.65        # weight of the 2-ply value against the 1-ply value


def value_weight(feat) -> float:
    return C_V_FACTS if int(feat) >= 2 else C_V


def target_value_weight(feat) -> float:
    return C_V_FACTS_TARGET if int(feat) >= 2 else C_V


def softmax(z):
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def stack_children(st_arrays, exp):
    """Arrays for all after-move states of one expansion."""
    n = len(exp.moves)
    opp = np.repeat(st_arrays[1][None], n, axis=0)
    pairs = np.repeat(exp.pairs[None], n, axis=0)
    return exp.boards, opp, pairs, exp.scal


class NeuralSession(Session):
    def __init__(self, agent, obs, deep):
        self.a = agent
        self.obs = obs
        self.facts = None
        self.fs = None
        if agent.feat >= 2:
            # search facts: every thinking step adds a sampled future, then the network decides again
            n = PLAY_FUTURES["strong"] if deep else PLAY_FUTURES.get(agent.mode, TRAIN_FUTURES)
            n = agent.futures or n
            self.fs = FactSearch(obs, futures=n, seed=int(agent.rng.integers(1 << 30)), width=agent.fact_width,
                                 feat=agent.feat)
            self.widths = []
        elif deep:
            # how many candidates get a second move of lookahead, one entry per thinking step
            self.widths = [4, 22]
        else:
            self.widths = {"fast": [], "balanced": [4], "strong": [22]}[agent.mode]
        self.fz = Featurizer(feat=agent.feat)      # per session: sessions may run on different threads
        self.stage = 0
        self._best = None

    def best(self):
        if self._best is None:
            self.step()
        return self._best

    def step(self):
        if self.fs is not None:
            more = self.fs.step()
            self.facts = self.fs.table()
            self._ply1()
            self.stage += 1
            return more
        if self.stage == 0:
            self._ply1()
        elif self.stage <= len(self.widths):
            self._ply2(self.widths[self.stage - 1])
        self.stage += 1
        return self.stage <= len(self.widths)

    def _run(self, board, opp, pairs, scal):
        return infer(self.a.net, self.a.device, np.ascontiguousarray(board), np.ascontiguousarray(opp),
                     np.ascontiguousarray(pairs), np.ascontiguousarray(scal))

    def _ply1(self):
        fz = self.fz
        st = self.st = fz.state(self.obs)
        exp = self.exp = fz.expand(st, self.facts)
        if exp is None:
            raise RuntimeError("no legal move")
        self.second = {}
        _, vl, pf = self._run(*stack_children(fz.arrays(st), exp))
        self.pref = np.where(exp.dead, -30.0, pf).astype(np.float64)
        self.prior = softmax(self.pref)
        self.q1 = np.where(exp.dead, -1.0, vl).astype(np.float64)
        self.q = self.q1
        self._finish(self.pref + self.a.c_v * self.q)

    def _ply2(self, width):
        fz = self.fz
        st, exp = self.st, self.exp
        score = self.pref + C_V * self.q1
        order = [j for j in np.argsort(-score) if not exp.dead[j]][:width]
        q = self.q1.copy()
        self.second = {}
        batches = []
        owners = []
        for j in order:
            child = fz.child(st, exp, j)       # ready garbage has fallen onto it as the rules say
            if child.pairs[0][0] == 0:
                continue
            e2 = None if child.dead else fz.expand(child)
            if e2 is None:
                q[j] = -1.0
                continue
            batches.append(stack_children(fz.arrays(child), e2))
            owners.append((j, e2))
        if batches:
            _, vl, pf = self._run(*[np.concatenate([b[k] for b in batches]) for k in range(4)])
            pos = 0
            for j, e2 in owners:
                n2 = len(e2.moves)
                v2 = np.where(e2.dead, -1.0, vl[pos:pos + n2])
                s2 = np.where(e2.dead, -1e9, pf[pos:pos + n2] + C_V * v2)
                pos += n2
                k = int(np.argmax(s2))
                q[j] = (1.0 - MIX2) * self.q1[j] + MIX2 * float(v2[k])
                self.second[j] = int(e2.moves[k])
        self.q = q
        self._finish(self.pref + C_V * q)

    def _fact_words(self, m):
        """What the search facts say about move m, in a few words ("" without facts)."""
        if self.facts is None:
            return ""
        fx = self.facts[m]
        bits = []
        if fx[1] > 0:
            d = int(round(fx[3] * 2))
            bits.append(f"{int(round(fx[2] * 10))}-chain ready in {d} move{'s' if d != 1 else ''}")
        if fx[6] * 10 >= 1.5:
            bits.append(f"grows to ~{fx[6] * 10:.0f}-chain")
        if fx[12] >= 0.25:
            bits.append(f"{int(round(fx[12] * 8))} wasted blobs")
        if len(fx) > 23 and fx[21] > 0:              # feature set 3, garbage on its way
            if fx[24] >= 0:
                bits.append("cancels the incoming garbage in time")
            elif fx[23] < 0.995:
                bits.append(f"survives the garbage in {fx[23] * 100:.0f}% of futures")
        return ", ".join(bits)

    def _finish(self, score):
        a = self.a
        st, exp = self.st, self.exp
        if a.temperature > 0:
            j = int(a.rng.choice(len(score), p=softmax(score / a.temperature)))
        else:
            j = int(np.argmax(score))
        m = int(exp.moves[j])
        chain = int(exp.chain[j])
        sc_ = int(exp.score[j])
        gen = sc_ // st.tp if chain else 0
        if chain >= 2 or (chain == 1 and gen >= 6):
            if st.incf > 0:
                intent = "counter" if gen >= st.incf else "survive"
            else:
                intent = "fire"
        else:
            intent = "survive" if st.incf >= 30 else "build"
        v = float(self.q[j])
        plan = [m] + ([self.second[j]] if j in self.second else [])
        if self.facts is not None:
            depth = 3 + (FACT_DEPTH - 3 if self.fs.s.n_fut else 0)
            note = (f"instinct {self.prior[j] * 100:.0f}% for this move; expects to win {(v + 1) * 50:.0f}% "
                    f"(search facts from {self.fs.s.n_fut} sampled futures)")
            fx = self.facts[m]
            if not chain:
                if fx[1] > 0:
                    note += (f"; could fire a {int(round(fx[2] * 10))}-chain in {int(round(fx[3] * 2))} "
                             f"move{'s' if fx[3] > 0.5 else ''}")
                if fx[6] > 0:
                    note += f"; can grow to about a {fx[6] * 10:.0f}-chain"
        else:
            depth = 2 if self.second else 1
            note = (f"instinct {self.prior[j] * 100:.0f}% for this move; expects to win {(v + 1) * 50:.0f}% "
                    f"(looked {depth} move{'s' if depth > 1 else ''} ahead)")
            if not chain and exp.pot[j, 0] > 0:
                note += f"; building towards a {int(exp.pot[j, 1])}-chain ({int(exp.pot[j, 0]):,} pts)"
        order = np.argsort(-score)[:5]
        cands = [(int(exp.moves[k]), float(score[k]),
                  f"instinct {self.prior[k] * 100:.0f}% win {(self.q[k] + 1) * 50:.0f}%") for k in order]
        # what it weighed, for the play screen: instinct = policy share, win = looked-ahead value
        extra = dict(depth=depth, cands=[dict(move=int(exp.moves[k]), prior=float(self.prior[k]),
                                              win=float((self.q[k] + 1.0) / 2.0), first=float((self.q1[k] + 1.0) / 2.0),
                                              chain=int(exp.chain[k]), fact=self._fact_words(int(exp.moves[k])))
                                         for k in order[:3]])
        if self.facts is not None:
            extra["futures"] = int(self.fs.s.n_fut)
        self._best = Decision(
            move=m, intent=intent, chain=chain if chain else int(exp.pot[j, 1]),
            score=sc_ if chain else int(exp.pot[j, 0]), garbage=gen if chain else int(exp.pot[j, 0]) // st.tp,
            plan=plan, value=v, win=(v + 1.0) / 2.0, confidence=float(self.prior[j]), note=note,
            candidates=cands, work=self.stage + 1, source=a.name, extra=extra)


class NeuralAgent(Agent):
    kind = "neural"

    def __init__(self, net, device, name="Neural bot", mode="balanced", temperature=0.0, seed=None,
                 bot_id=None, version=0):
        self.net = net
        self.device = device
        self.name = name
        self.mode = mode if mode in MODES else "balanced"
        self.temperature = temperature
        self.think_ms = 400
        self.rng = np.random.default_rng(seed)
        self.bot_id = bot_id
        self.version = version
        self.feat = int(getattr(net, "feat", 1))
        self.futures = None          # overrides of the fact search (experiments)
        self.fact_width = None
        self.c_v = value_weight(self.feat)
        net.eval()

    def start(self, obs, deep=False):
        return NeuralSession(self, obs, deep)
