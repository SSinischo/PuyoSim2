"""A small evolution strategy (CMA-ES, with a diagonal covariance for many parameters) shared by the tuners.

Every generation proposes candidates around a mean, scores them all on the same games (paired seeds, so luck
mostly cancels out) and moves the mean towards the better half. The current mean and the starting weights play
the same games, which gives an honest running estimate of the gain.
"""
from __future__ import annotations

import math
import time

import numpy as np


class Evolution:
    def __init__(self, n, candidates=16, sigma=0.4, diagonal=False, seed=None):
        self.n, self.lam, self.sigma, self.diagonal = n, candidates, sigma, diagonal
        self.mu = candidates // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        me = self.mueff = 1.0 / float((self.w ** 2).sum())
        self.cc = (4 + me / n) / (n + 4 + 2 * me / n)
        self.cs = (me + 2) / (n + me + 5)
        faster = (n + 2) / 3 if diagonal else 1.0          # fewer numbers to learn: learn them faster
        self.c1 = min(0.5, faster * 2 / ((n + 1.3) ** 2 + me))
        self.cmu = min(1 - self.c1, faster * 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me))
        self.damps = 1 + self.cs
        self.chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.mean, self.ps, self.pc, self.C = np.zeros(n), np.zeros(n), np.zeros(n), np.eye(n)
        self.gen = 0
        self.rng = np.random.default_rng(seed)

    def ask(self):
        if self.diagonal:
            self.D, self.B = np.sqrt(np.diag(self.C)), np.eye(self.n)
        else:
            d, self.B = np.linalg.eigh(self.C)
            self.D = np.sqrt(np.maximum(d, 1e-12))
        self.Y = (self.rng.normal(size=(self.lam, self.n)) * self.D) @ self.B.T
        return self.mean + self.sigma * self.Y

    def tell(self, scores):
        """scores: one per candidate, higher is better."""
        best = self.Y[np.argsort(-np.asarray(scores))[:self.mu]]
        step = self.w @ best
        self.mean = self.mean + self.sigma * step
        self.gen += 1
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (
            self.B @ ((self.B.T @ step) / self.D))
        norm = float(np.linalg.norm(self.ps))
        on = norm / math.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) < (1.4 + 2 / (self.n + 1)) * self.chi
        self.pc = (1 - self.cc) * self.pc + on * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * step
        C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * np.outer(self.pc, self.pc)
             + self.cmu * (best.T * self.w) @ best)
        self.C = np.diag(np.diag(C)) if self.diagonal else C
        self.sigma *= math.exp((self.cs / self.damps) * (norm / self.chi - 1))


def evolve(ex, score, to_weights, n, start, minutes, games, save, candidates=16, sigma=0.4, diagonal=False,
           seed=None, log=print):
    """Run generations for so many minutes. score((weights, game seed)) runs in the pool and returns a number;
    to_weights(x) turns a point into weights; start are the weights compared with; save(weights, gen) is called
    after every generation."""
    es = Evolution(n, candidates, sigma, diagonal, seed)
    t0, seed0, gains = time.time(), int(es.rng.integers(1 << 28)), []
    while time.time() - t0 < 60 * minutes:
        cand = [to_weights(x) for x in es.ask()] + [to_weights(es.mean), start]
        jobs = [(w, seed0 + g) for w in cand for g in range(games)]
        seed0 += games
        r = np.array(list(ex.map(score, jobs, chunksize=2)), dtype=float).reshape(len(cand), games)
        gains.append(r[-2] - r[-1])
        es.tell(r[:-2].mean(axis=1))
        save(to_weights(es.mean), es.gen)
        d = np.concatenate(gains[-6:])
        log(f"gen {es.gen} ({time.time() - t0:.0f}s): best {r[:-2].mean(axis=1).max():.3f}, mean point "
            f"{r[-2].mean():.3f}, start {r[-1].mean():.3f}; gain over the last {min(6, len(gains))} generations "
            f"{d.mean():+.3f} +-{d.std() / math.sqrt(len(d)):.3f}", flush=True)
    return to_weights(es.mean)
