"""The policy/value network: a small residual CNN over both boards.

Input: 12 one-hot planes (own and opponent board: 5 colours + garbage each) of 13x6, plus a vector
(the three visible pairs one-hot and the scalar features) that conditions every residual block.
Outputs for a state:
  logits - 22 move logits (the "fast" policy: choose a placement straight from the position)
  value  - expected result in [-1, 1] for the player whose board it is
  pref   - one preference score. Applied to the position *after* each legal placement (simulated
           exactly), a softmax over these scores is the main policy: the network judges resulting
           boards instead of guessing columns, which generalises far better.
The size is configurable, so a bot can be created small and fast or large and strong.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import S, scal_size

ARCHS = {
    "small": dict(channels=48, blocks=4),
    "medium": dict(channels=64, blocks=6),
    "large": dict(channels=96, blocks=10),
}
# feature set of new bots: 1 board and game state only, 2 plus search facts, 3 plus facts about
# surviving the incoming garbage (the fact search lets it fall on the boards it searches)
FEAT = 3
VEC = 30 + S


class Block(nn.Module):
    """Two 3x3 convolutions with a shortcut around them. The vector (pairs, game state, search facts) is added to
    every cell between the two, so that the same board can be read differently when, say, garbage is on its way."""

    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)
        self.film = nn.Linear(ch, ch)

    def forward(self, x, v):
        y = F.relu(self.b1(self.c1(x)) + self.film(v)[:, :, None, None])
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class Net(nn.Module):
    def __init__(self, channels=64, blocks=6, feat=1):
        super().__init__()
        self.feat = int(feat)
        self.arch = dict(channels=channels, blocks=blocks, feat=self.feat)
        self.stem = nn.Conv2d(12, channels, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)
        vec = 30 + scal_size(self.feat)
        self.vec = nn.Sequential(nn.Linear(vec, channels), nn.ReLU(), nn.Linear(channels, channels), nn.ReLU())
        self.blocks = nn.ModuleList([Block(channels) for _ in range(blocks)])
        self.p_conv = nn.Conv2d(channels, 8, 1)
        self.p_fc = nn.Linear(8 * 78 + channels, 22)
        self.v_conv = nn.Conv2d(channels, 4, 1)
        self.v_fc1 = nn.Linear(4 * 78 + channels, 128)
        self.v_fc2 = nn.Linear(128, 1)
        self.pref_fc = nn.Linear(128, 1)

    @staticmethod
    def encode(board, opp, pairs, scal):
        """Compact tensors -> (planes [B,12,13,6], vec [B,VEC])."""
        b = F.one_hot(board.long(), 7)[..., 1:]            # [B, 6(x), 13(y), 6]
        o = F.one_hot(opp.long(), 7)[..., 1:]
        planes = torch.cat([b, o], dim=-1).permute(0, 3, 2, 1).float()
        pv = F.one_hot(pairs.long(), 6)[..., 1:].reshape(pairs.shape[0], 30).float()
        return planes, torch.cat([pv, scal.float()], dim=1)

    def forward(self, board, opp, pairs, scal):
        planes, vec = self.encode(board, opp, pairs, scal)
        v = self.vec(vec)
        x = F.relu(self.stem_bn(self.stem(planes)) + v[:, :, None, None])
        for blk in self.blocks:
            x = blk(x, v)
        p = torch.cat([F.relu(self.p_conv(x)).flatten(1), v], dim=1)
        logits = self.p_fc(p)
        w = F.relu(self.v_fc1(torch.cat([F.relu(self.v_conv(x)).flatten(1), v], dim=1)))
        value = torch.tanh(self.v_fc2(w)).squeeze(1)
        pref = self.pref_fc(w).squeeze(1)
        return logits, value, pref


def make_net(arch) -> Net:
    if isinstance(arch, str):
        arch = ARCHS.get(arch, ARCHS["medium"])
    return Net(channels=int(arch["channels"]), blocks=int(arch["blocks"]), feat=int(arch.get("feat", 1)))


def pick_device(prefer="auto") -> torch.device:
    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@contextmanager
def fast_training(net, device):
    """Train mode for the length of the block, with the convolutions in the form a GPU runs fastest: bfloat16
    and channels-last. Yields the autocast context to run the forward pass in. The two belong together (bfloat16
    alone was slower than float32), and the usual layout is put back for playing. Batches should have few
    different sizes (see even_batch)."""
    dev = torch.device(device)
    fast = dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    net.train()
    if fast:
        net.to(memory_format=torch.channels_last)
    try:
        yield lambda: torch.autocast(dev.type, dtype=torch.bfloat16, enabled=fast)
    finally:
        if fast:
            net.to(memory_format=torch.contiguous_format)
        net.eval()


def even_batch(n, to=256):
    """Row numbers that fill a batch of n up to a multiple of ``to`` by repeating its first rows (drop their
    outputs). The first bfloat16 convolution of every new batch size takes a GPU about 0.2 s, and the number of
    legal placements in a batch is different at almost every step."""
    return np.resize(np.arange(n), -(-n // to) * to)


@torch.no_grad()
def infer(net, device, board, opp, pairs, scal, chunk=4096):
    """Numpy in, numpy out. Returns (logits [N,22], value [N], pref [N]).

    On a GPU the network runs in half precision: about twice as fast, values agree to ~1e-4."""
    n = len(board)
    out_l, out_v, out_p = [], [], []
    amp = torch.device(device).type == "cuda"
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            lg, vl, pf = net(torch.from_numpy(board[sl]).to(device), torch.from_numpy(opp[sl]).to(device),
                             torch.from_numpy(pairs[sl]).to(device), torch.from_numpy(scal[sl]).to(device))
        out_l.append(lg.float().cpu().numpy())
        out_v.append(vl.float().cpu().numpy())
        out_p.append(pf.float().cpu().numpy())
    return np.concatenate(out_l), np.concatenate(out_v), np.concatenate(out_p)
