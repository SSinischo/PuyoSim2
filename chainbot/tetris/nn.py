"""Neural bots for the falling-block game: features, network and the playing agent.

As with the Puyo bots, every legal placement (current piece and the hold swap) is simulated with the
real rules and the network scores the resulting position: a preference (the policy is a softmax over
the candidates) and a value (expected result in [-1, 1]). Inputs are what a player can see: the board
after the move, the queue and hold, back-to-back, combo, garbage on its way, the opponent's state,
plus "facts" about the placement from the rules and the search AI's evaluation (lines, spin, attack,
holes, T-slots, Cold Clear's position value), which make the teacher's choices learnable.
"""
from __future__ import annotations

import numpy as np

from ..ai.base import Agent, Session
from . import core as tc
from . import search_core as sc
from .engine import TMove, legal_moves, held_piece, describe_clear
from .rules import W, H, T, TS_NONE, TS_MINI, TS_FULL
from .search import TDecision, weight_vector, move_label, fallback_tdecision, run_beam, PRESETS as TPRESETS

ROWS = 24                 # board rows given to the network
QSLOTS = 6                # hold after the move + 5 next
NS = 26                   # scalar features per candidate (feature set 1)
VEC = QSLOTS * 8 + NS
# Feature set 2 (the default for new bots) adds search facts: a beam search over the known pieces with the
# teacher's weights reports, for every placement, the value of the best line through it, whether it is the
# search's choice, its rank and the value itself. The teacher decides from that same search, so what it
# teaches is learnable; the network's win estimate is what can take it beyond its teacher.
FEAT = 2
NS_BY_FEAT = {1: 26, 2: 30}
FACT_WIDTH = 48


def vec_size(feat=1) -> int:
    return QSLOTS * 8 + NS_BY_FEAT.get(int(feat), NS)


def fact_preset(key):
    """The search the facts (and the teacher of a feature-set-2 bot) come from: a teacher preset at the
    fact width, without sampled futures or noise."""
    from dataclasses import replace
    p = TPRESETS.get(key or "strong", TPRESETS["strong"])
    # without the opener term: the networks learnt from facts without it, and its rewards shift the value facts
    # (a bot reading facts with openers lost 36-46% to itself without); bots follow the opening book instead
    # (TNeuralAgent.follow)
    return replace(p, width=FACT_WIDTH, futures=0, noise=0.0, blunder=0.0, depth=6,
                   weights=dict(p.weights, opener=0.0))


def opener_move(o, key=None, rng=None, variety=0.005):
    """The opening book's move for this field and queue when it is on an opener (or empty): (TMove, opener
    title), else None. ``key`` and ``variety`` are unused (kept for older callers)."""
    from . import openbook
    plan = openbook.Follow("suited", rng=rng).choose(o)
    if plan is None:
        return None
    return plan.moves[0], plan.stage.title


MAXC = 80                 # candidates per position (padded); boards are stored as ROWS int16 bit rows
C_V = 4.0                 # weight of the value against the preference when choosing
VARIETY = 0.02            # choices scoring within this of the best are equal: one is picked at random
OPEN_PIECES = 4           # for its first pieces a bot picks among choices within open_variety of its best,
OPEN_VARIETY = 1.5        # so two copies of a bot do not play the same game (their scores are very decisive)
EVAL_W = weight_vector()  # Cold Clear weights for the "position value" fact

ARCHS = {
    "small": dict(channels=32, blocks=3),
    "medium": dict(channels=48, blocks=4),
    "large": dict(channels=64, blocks=6),
}


class Cand:
    """Feature arrays of every candidate placement of one position."""
    __slots__ = ("moves", "boards", "vec", "lines", "spin", "attack", "pc", "dead", "choice")


def _queue_after(o, mv):
    """(hold after, next pieces after) for a placement."""
    q = list(o.queue)
    if mv.hold:
        if o.hold < 0:
            hold_after = o.piece
            q = q[1:]
        else:
            hold_after = o.piece
    else:
        hold_after = o.hold
    return hold_after, q


def search_facts(o, moves, preset_key="strong", params=None):
    """[n, 4] facts for the given placements from one beam search (see FEAT), plus the search's choice."""
    p = fact_preset(preset_key)
    w = weight_vector(p.weights, p.style)
    first, vals, _, _ = run_beam(o, [int(o.piece)] + [int(q) for q in o.queue], p.depth, p.width, w, params,
                                 p.use_hold, 0.0, 0)
    val = {m: float(v) for m, v in zip(first, vals)}
    twin = {(m.hold, m.x, m.y, m.rot): float(v) for m, v in zip(first, vals)}
    out = np.zeros((len(moves), 4), np.float32)
    if not first:
        return out, None
    best_i = int(np.argmax(vals))
    best_v = float(vals[best_i])
    order = np.argsort(-vals)
    rank = {first[int(k)]: r for r, k in enumerate(order)}
    for i, m in enumerate(moves):
        v = val.get(m, twin.get((m.hold, m.x, m.y, m.rot)))
        if v is None:
            out[i] = (-1.0, 0.0, 1.0, -1.0)
            continue
        out[i, 0] = np.tanh((v - best_v) / 400.0)
        out[i, 1] = 1.0 if m == first[best_i] else 0.0
        out[i, 2] = rank.get(m, len(first)) / max(1, len(first) - 1)
        out[i, 3] = np.tanh(v / 4000.0)
    return out, first[best_i]


def candidates(o, mg=None, params=None, feat=1, fact_key="strong") -> Cand | None:
    mg = mg or tc.MoveGen()
    moves = legal_moves(o, mg)
    if not moves:
        return None
    moves = moves[:MAXC]
    n = len(moves)
    params = tc.attack_params(o.rules) if params is None else params
    boards = np.zeros((n, ROWS), dtype=np.int16)
    vec = np.zeros((n, vec_size(feat)), dtype=np.float32)
    lines_a = np.zeros(n, np.int32)
    spin_a = np.zeros(n, np.int32)
    att_a = np.zeros(n, np.int32)
    pc_a = np.zeros(n, np.bool_)
    dead = np.zeros(n, np.bool_)
    out = np.zeros(6, np.int64)
    hs = np.zeros(W, np.int32)
    sp = np.zeros(2, np.int32)
    incoming = int(o.pending) + int(o.incoming)
    opp = o.opp_kind
    for i, mv in enumerate(moves):
        b = np.array(o.board, dtype=np.uint16).copy()
        p = held_piece(o, mv.hold)
        mask = tc.lock(b, p, mv.rot, mv.x, mv.y)
        lines = tc.count_bits(mask)
        pc = lines > 0 and bool(tc.is_empty(b))
        tc.attack(lines, mv.spin, o.b2b, o.combo, pc, params, out)
        att = int(out[0])
        b2b = int(out[2]) if lines else int(o.b2b)
        combo = int(out[3])
        cancel = min(att, incoming) if lines else 0
        rw = sc.reward(EVAL_W, lines, mv.spin, p, pc, 0, att, bool(out[5] == 1 and o.b2b))
        ev = sc.evaluate(b, EVAL_W, 1, max(0, incoming - cancel))
        tc.heights(b, hs)
        maxh = int(hs.max())
        holes = 0
        for x in range(W):
            for y in range(int(hs[x])):
                if not (int(b[y]) >> x) & 1:
                    holes += 1
        bump = int(np.abs(np.diff(hs)).sum())
        tsd_, tsto_, tst_ = sc.tslots(b, hs)
        ts = 3 if (tst_ == 3 or tsto_ == 3) else tsd_
        hold_after, q = _queue_after(o, mv)
        if q and not tc.spawn_state(b, q[0], sp):
            dead[i] = True
        boards[i] = b[:ROWS].astype(np.int16)
        v = vec[i]
        if hold_after >= 0:
            v[int(hold_after)] = 1.0
        else:
            v[7] = 1.0
        for k in range(1, QSLOTS):
            if k - 1 < len(q):
                v[k * 8 + int(q[k - 1])] = 1.0
            else:
                v[k * 8 + 7] = 1.0
        s = v[QSLOTS * 8:]
        s[0] = lines / 4.0
        s[1] = 1.0 if mv.spin == TS_FULL else 0.0
        s[2] = 1.0 if mv.spin == TS_MINI else 0.0
        s[3] = 1.0 if pc else 0.0
        s[4] = att / 10.0
        s[5] = float(b2b)
        s[6] = min(max(combo, 0), 12) / 10.0
        s[7] = min(int(o.pending), 30) / 10.0
        s[8] = min(int(o.incoming), 30) / 10.0
        s[9] = min(int(o.gauge), 40) / 20.0
        s[10] = maxh / 20.0
        s[11] = min(holes, 40) / 20.0
        s[12] = min(bump, 60) / 40.0
        s[13] = ts / 3.0
        s[14] = np.tanh(ev / 2000.0)
        s[15] = np.tanh(rw / 1000.0)
        s[16] = 1.0 if opp is None else 0.0
        s[17] = 1.0 if opp == "tetris" else 0.0
        s[18] = 1.0 if opp == "puyo" else 0.0
        s[19] = (int(o.opp_height) / 20.0) if opp == "tetris" else (int(o.opp_height) / 12.0 if opp == "puyo" else 0.0)
        per = max(1, int(getattr(o.rules, "nuisance_per_line", 4)))
        opp_lines = int(o.opp_pending) if opp == "tetris" else int(o.opp_pending) / per
        s[20] = min(opp_lines, 40) / 20.0
        s[21] = min(int(o.frame), 21600) / 10800.0
        s[22] = 1.0 if mv.hold else 0.0
        s[23] = cancel / 10.0
        s[24] = min(int(getattr(o, "opp_threat", 0) or 0), 40) / 20.0
        s[25] = float(getattr(o, "attack_mult", 1.0) or 1.0) - 1.0
        lines_a[i], spin_a[i], att_a[i], pc_a[i] = lines, mv.spin, att, pc
    c = Cand()
    c.choice = None
    if int(feat) >= 2:
        fx, c.choice = search_facts(o, moves, fact_key, params)
        vec[:, QSLOTS * 8 + NS:QSLOTS * 8 + NS + 4] = fx
    c.moves, c.boards, c.vec, c.lines, c.spin, c.attack, c.pc, c.dead = moves, boards, vec, lines_a, spin_a, att_a, \
        pc_a, dead
    return c


def pad(c: Cand):
    """Fixed-size arrays (MAXC candidates) for the replay buffer: boards, vec, mask."""
    n = len(c.moves)
    b = np.zeros((MAXC, ROWS), np.int16)
    v = np.zeros((MAXC, c.vec.shape[1]), np.float16)
    m = np.zeros(MAXC, np.bool_)
    b[:n] = c.boards
    v[:n] = c.vec
    m[:n] = True
    return b, v, m


# ---------------------------------------------------------------------------- network
def make_net(arch):
    import torch.nn as nn
    import torch
    import torch.nn.functional as F
    from ..nn.model import Block

    if isinstance(arch, str):
        arch = ARCHS.get(arch, ARCHS["medium"])
    ch = int(arch["channels"])
    nb = int(arch["blocks"])
    feat = int(arch.get("feat", 1))
    fkey = arch.get("fact_preset", "strong")
    VEC = vec_size(feat)

    class TNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.game = "tetris"
            self.feat = feat
            self.fact_preset = fkey
            self.arch = dict(channels=ch, blocks=nb, game="tetris", feat=feat, fact_preset=fkey)
            self.stem = nn.Conv2d(1, ch, 3, padding=1, bias=False)
            self.stem_bn = nn.BatchNorm2d(ch)
            self.vec = nn.Sequential(nn.Linear(VEC, ch), nn.ReLU(), nn.Linear(ch, ch), nn.ReLU())
            self.blocks = nn.ModuleList([Block(ch) for _ in range(nb)])
            self.head = nn.Conv2d(ch, 4, 1)
            self.fc1 = nn.Linear(4 * ROWS * W + ch + VEC, 128)
            self.v_out = nn.Linear(128, 1)
            self.p_out = nn.Linear(128, 1)

        def forward(self, board, vec):
            # board: [B, ROWS] bit rows -> [B, 1, ROWS, W] cells
            bits = torch.arange(W, device=board.device)
            x = ((board.long().unsqueeze(-1) >> bits) & 1).float().unsqueeze(1)
            v = self.vec(vec.float())
            x = F.relu(self.stem_bn(self.stem(x)) + v[:, :, None, None])
            for blk in self.blocks:
                x = blk(x, v)
            h = torch.cat([F.relu(self.head(x)).flatten(1), v, vec.float()], dim=1)
            h = F.relu(self.fc1(h))
            return torch.tanh(self.v_out(h)).squeeze(1), self.p_out(h).squeeze(1)

    return TNet()


def infer(net, device, boards, vec, chunk=4096):
    """Numpy in, numpy out: (value [N], pref [N])."""
    import torch
    out_v, out_p = [], []
    amp = torch.device(device).type == "cuda"
    with torch.no_grad():
        for i in range(0, len(boards), chunk):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                v, p = net(torch.from_numpy(np.ascontiguousarray(boards[i:i + chunk])).to(device),
                           torch.from_numpy(np.ascontiguousarray(vec[i:i + chunk], dtype=np.float32)).to(device))
            out_v.append(v.float().cpu().numpy())
            out_p.append(p.float().cpu().numpy())
    return np.concatenate(out_v), np.concatenate(out_p)


def softmax(z):
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


# ---------------------------------------------------------------------------- agent
class TNeuralSession(Session):
    def __init__(self, agent, o):
        self.a = agent
        self.o = o
        self._best = None

    def step(self):
        a, o = self.a, self.o
        c = candidates(o, a.mg, feat=a.feat, fact_key=a.fact_key)
        if c is None:
            self._best = fallback_tdecision(o, "no legal move")
            return False
        with a.lock:
            v, pf = infer(a.net, a.device, c.boards, c.vec)
        v = np.where(c.dead, -1.0, v)
        pf = np.where(c.dead, pf - 30.0, pf)
        a._last = (o, pf, v, c)
        prior = softmax(pf)
        score = pf + a.c_v * v
        if a.temperature > 0:
            j = int(a.rng.choice(len(score), p=softmax(score / a.temperature)))
        else:
            # equal choices are broken at random, so a bot does not play itself move for move
            margin = a.open_variety if int(o.move_no) < OPEN_PIECES else VARIETY
            near = np.flatnonzero(score >= score.max() - margin)
            j = int(near[int(a.rng.integers(len(near)))]) if len(near) > 1 else int(np.argmax(score))
        book = None
        pattern = None
        if a.builder == "fourwide" and a.temperature <= 0:
            # a combo bot builds its 4-wide towers by the stacking rules (fourwide.py), then thinks
            from . import fourwide
            got = fourwide.build_move(o, a.mg)
            if got is not None:
                bm = got[0]
                hit = [k for k, m in enumerate(c.moves) if (m.hold, m.x, m.y, m.rot) == (bm.hold, bm.x, bm.y, bm.rot)
                       and not c.dead[k]]
                if hit:
                    j = hit[0]
                    pattern = "4-wide build"
        if a.follow.on and a.temperature <= 0 and pattern is None:
            # the opening book (openbook.py): the opener's next piece, when the field is on one
            book = a.follow.choose(o)
            if book is not None:
                bm = book.moves[0]
                hit = [k for k, m in enumerate(c.moves) if (m.hold, m.x, m.y, m.rot) == (bm.hold, bm.x, bm.y, bm.rot)
                       and not c.dead[k]]
                if hit:
                    j = hit[0]
                else:
                    book = None
        mv = c.moves[j]
        lines, spin, att, pc = int(c.lines[j]), int(c.spin[j]), int(c.attack[j]), bool(c.pc[j])
        inc = int(o.pending) + int(o.incoming)
        if lines and att and inc:
            intent = "counter"
        elif lines and att:
            intent = "fire"
        elif float(c.vec[j, QSLOTS * 8 + 10]) * 20 >= 14:
            intent = "survive"
        else:
            intent = "build"
        what = describe_clear(dict(lines=lines, spin=spin, b2b=False, combo=-1, pc=pc)) if (lines or spin) else ""
        note = ((f"opener: {book.describe()}; " if book is not None else "")
                + f"instinct {prior[j] * 100:.0f}% for this placement; expects to win {(v[j] + 1) * 50:.0f}%"
                + (f"; {what}" + (f", sends {att}" if att else "") if what else ""))
        order = np.argsort(-score)[:5]
        cands = [(c.moves[k], float(score[k]), f"{move_label(o, c.moves[k])}: instinct {prior[k] * 100:.0f}% "
                  f"win {(v[k] + 1) * 50:.0f}%") for k in order]
        self.policy = prior
        self.cand = c
        self.values = v
        self.chosen = j
        def fact(k):
            if not (c.lines[k] or c.spin[k]):
                return ""
            return describe_clear(dict(lines=int(c.lines[k]), spin=int(c.spin[k]), b2b=False, combo=-1,
                                       pc=bool(c.pc[k])))

        extra = dict(depth=1, cands=[dict(move=c.moves[k], words=move_label(o, c.moves[k]), prior=float(prior[k]),
                                          win=float((v[k] + 1) / 2), chain=0, fact=fact(k)) for k in order[:3]])
        if pattern is not None:
            extra.update(fast=True, pattern=pattern)
            note = f"{pattern} (stacking rules); " + note
        if book is not None:
            extra.update(fast=True, book=True, opener=book.stage.title, opener_name=book.opener,
                         progress=(book.placed, book.total), target=book.target_cells())
        self._best = TDecision(move=mv, intent=intent, lines=lines, spin=spin, attack=att, pc=pc,
                               plan=list(book.moves) if book is not None else [mv],
                               value=float(v[j]), win=float((v[j] + 1) / 2), confidence=float(prior[j]),
                               note=note, candidates=cands, work=1, source=a.name, piece=held_piece(o, mv.hold),
                               garbage=att, extra=extra)
        return False

    def best(self):
        if self._best is None:
            self.step()
        return self._best


class TNeuralAgent(Agent):
    kind = "neural"
    game = "tetris"

    def __init__(self, net, device, name="Tetris bot", temperature=0.0, seed=None, bot_id=None, version=0):
        import threading
        self.net = net
        self.device = device
        self.name = name
        self.temperature = temperature
        self.think_ms = 200
        self.delay_frames = 16       # reaction time per piece: the pace of the Strong Tetris AI (~1.9 pieces/s)
        self.rng = np.random.default_rng(seed)
        self.bot_id = bot_id
        self.version = version
        self.c_v = C_V
        self.mg = tc.MoveGen()
        self.lock = threading.Lock()
        self.feat = int(getattr(net, "feat", 1))
        self.fact_key = getattr(net, "fact_preset", "strong")
        self.mode = "fast"
        self._last = None            # (obs, preferences, values, candidates) of the last decision
        self.open_variety = OPEN_VARIETY
        from . import openbook
        self.follow = openbook.Follow("off", rng=self.rng)
        self.fast_delay_frames = max(2, self.delay_frames // 3)
        self.builder = "fourwide" if self.fact_key == "fourwide" else ""
        net.eval()

    @property
    def openers(self) -> bool:
        """Follow the opening book (openbook.py) when the first bag suits an opener: a bot setting, off by
        default (bots following the earlier template openers scored 43.8% / 47.7% against themselves without)."""
        return self.follow.base_mode != "off"

    @openers.setter
    def openers(self, on):
        choice = self.follow.choice
        self.follow.base_mode = "suited" if on else "off"
        self.follow.set_choice(choice)

    def set_opener(self, choice):
        """The opener the user picked for this bot (openbook.AUTO keeps its own setting)."""
        self.follow.set_choice(choice)

    def start(self, obs, deep=False):
        return TNeuralSession(self, obs)

    def decide(self, obs, budget_ms=None):
        try:
            s = self.start(obs)
            s.step()
            return s.best()
        except Exception as e:          # a failed bot must never stop the game
            return fallback_tdecision(obs, note=f"fallback after error: {e}")

    def choose(self, obs):
        return self.decide(obs).move
