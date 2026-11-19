"""Deeper lookahead with sampled futures, used to make stronger training targets.

For each candidate placement at a root position, several *lines* are played out: the candidate,
then `depth` more placements chosen by the network itself (best preference + value), with the
pairs that are not visible yet sampled at random, and ready garbage falling as in the engine (after
every move under Tsu rules, after quiet moves under Fever rules). The values met along a line are backed up from the deepest one,

    G = v_last;  G = (1 - MIX2) * v + MIX2 * G   (towards the root),

and the candidate's Q is the mean over its lines. All lines of all roots advance together, so each
depth is one batched network call.

Every position the network is asked about has the shape it is trained on: two visible pairs after
the placement and an empty third slot (the unseen pairs are filled in before expanding).
"""
from __future__ import annotations

import numpy as np

from .agent import stack_children, C_V, MIX2
from .model import infer


class _Line:
    __slots__ = ("root", "slot", "state", "vals", "done")


def fill_unseen(st, rng):
    """Sample the queue entries that are not visible yet (values 1..colors, like the sequence)."""
    c = max(1, int(st.colors))
    for i in (1, 2):
        if st.pairs[i][0] == 0:
            st.pairs[i] = (int(rng.integers(1, c + 1)), int(rng.integers(1, c + 1)))


def backup(vals):
    g = vals[-1]
    for v in reversed(vals[:-1]):
        g = (1.0 - MIX2) * v + MIX2 * g
    return g


def rollout_q(net, device, fz, roots, futures, depth, rng):
    """roots: list of (state, expansion, q1, slots); q1 holds the one-move value of every slot of the
    expansion and slots lists the candidates to search. Returns, per root, {slot: Q}."""
    lines = []
    for r, (st, e, q1, slots) in enumerate(roots):
        for j in slots:
            for _ in range(max(1, futures)):
                ln = _Line()
                ln.root, ln.slot = r, int(j)
                ln.vals = [float(q1[j])]
                ln.done = False
                ln.state = fz.child(st, e, j)      # a fresh garbage sample per line
                if ln.state.dead:
                    ln.vals.append(-1.0)
                    ln.done = True
                lines.append(ln)
    for d in range(depth):
        batch, owners = [], []
        for ln in lines:
            if ln.done:
                continue
            s = ln.state
            if s.pairs[0][0] == 0:
                ln.done = True
                continue
            fill_unseen(s, rng)
            ex = fz.expand(s)
            if ex is None:
                ln.vals.append(-1.0)
                ln.done = True
                continue
            batch.append(stack_children(fz.arrays(s), ex))
            owners.append((ln, ex))
        if not owners:
            break
        _, vl, pf = infer(net, device, *[np.concatenate([b[k] for b in batch]) for k in range(4)])
        pos = 0
        for ln, ex in owners:
            n = len(ex.moves)
            v = np.where(ex.dead, -1.0, vl[pos:pos + n])
            p = np.where(ex.dead, -30.0, pf[pos:pos + n])
            pos += n
            b = int(np.argmax(p + C_V * v))
            ln.vals.append(float(v[b]))
            if ex.dead[b] or d == depth - 1:
                ln.done = True
                continue
            ln.state = fz.child(ln.state, ex, b)
            if ln.state.dead:
                ln.vals.append(-1.0)
                ln.done = True
    acc = [{} for _ in roots]
    for ln in lines:
        acc[ln.root].setdefault(ln.slot, []).append(backup(ln.vals))
    return [{j: float(np.mean(g)) for j, g in a.items()} for a in acc]
