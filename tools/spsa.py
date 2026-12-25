"""Tunes many settings of an AI at once (SPSA: simultaneous perturbation). Shared by the tuners.

Every setting is nudged up or down at random, all of them together, and the opposite nudges play the same pieces.
One such pair says next to nothing about a single setting, but the average of (result x direction) over thousands of
pairs is the slope along every one of them, so forty settings need no more games than one.
"""
from __future__ import annotations

import math
import time

import numpy as np


def climb(ex, duel, names, minutes, save, start=None, batch=240, rate=1.5, seed=None, log=print):
    """Walk uphill for so many minutes; returns the average of the second half of the walk, which is steadier than
    its last point.

    duel((plus, minus, seed)) runs in the pool and returns by how much the settings at the point `plus` did better
    than those at `minus`. A point has one number per name, in units of a nudge that is worth trying. save(point,
    pairs) is called after every batch."""
    rng = np.random.default_rng(seed)
    n, t0 = len(names), time.time()
    x = np.zeros(n) if start is None else np.array(start, dtype=float)
    walk, slopes, squares, pairs = [x], np.zeros(n), 0.0, 0
    while (done := (time.time() - t0) / (60 * minutes)) < 1:
        nudges = rng.choice([-1.0, 1.0], size=(batch, n))
        seed0 = int(rng.integers(1 << 28))
        y = np.array(list(ex.map(duel, [(x + e, x - e, seed0 + g) for g, e in enumerate(nudges)], chunksize=2)))
        slopes += y @ nudges
        squares += float(y @ y)
        pairs += batch
        noise = math.sqrt(squares / pairs) or 1.0          # in units of the result's own spread, whatever it measures
        x = x + rate / (1 + 2 * done) * (y @ nudges) / batch / noise
        walk.append(x)
        best = np.mean(walk[len(walk) // 2:], axis=0)
        save(best, pairs)
        z = slopes / (noise * math.sqrt(pairs))
        top = np.argsort(-np.abs(z))[:8]
        log(f"{time.time() - t0:.0f}s, {pairs} pairs: moved {np.linalg.norm(best):.1f}; clearest slopes "
            + ", ".join(f"{names[i]} {z[i]:+.1f}" for i in top), flush=True)
    return best


def paired_score(results):
    """Mean and standard error (both in %) of games 1 / 0.5 / 0 listed as pairs on the same pieces, sides swapped."""
    pairs = np.asarray(results, dtype=float).reshape(-1, 2).mean(axis=1)
    return 100 * pairs.mean(), 100 * pairs.std() / math.sqrt(len(pairs))
