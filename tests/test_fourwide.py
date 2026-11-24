"""Rule-based centre 4-wide building (fourwide.py)."""
import numpy as np

from chainbot.engine import Match
from chainbot.tetris import fourwide as fw
from chainbot.tetris.search import TetrisSearchAI


def test_clean_drops_never_leave_holes():
    hs = [0, 1, 1, 0, 0, 0, 0, 2, 2, 3]
    for p in range(7):
        for r, x, y, nh, cells in fw.clean_drops(hs, p):
            for cx, cy in cells:
                assert cy >= hs[cx]                       # lands on or above the surface
            for cx in {c[0] for c in cells}:
                low = min(c[1] for c in cells if c[0] == cx)
                assert low == hs[cx]                       # flush: no gap under the piece


def test_builder_builds_clean_towers_and_a_residual_fast():
    reach = []
    for seed in range(8):
        m = Match(kinds=["tetris"], seed=2000 + seed)
        k = 0
        while k < 40:
            i = m.advance()
            o = m.observe(i)
            got = fw.build_move(o)
            if got is None:
                break
            assert got[0] in set(o.legal())
            m.apply_tmove(i, got[0])
            k += 1
            assert fw.is_build(m.observe(i)) or min(fw.heights(m.players[0].board)[c]
                                                    for c in fw.LEFT + fw.RIGHT) >= fw.TARGET - 4
        reach.append(k)
        assert fw.well_cells(m.players[0].board) <= fw.RESIDUAL
    assert np.mean(reach) >= 18


def test_fourwide_level_builds_by_rule_then_searches():
    ai = TetrisSearchAI("fourwide", seed=0)
    m = Match(kinds=["tetris"], seed=2003)
    fast = 0
    for _ in range(10):
        i = m.advance()
        d = ai.decide(m.observe(i), 300)
        fast += bool(d.extra.get("fast"))
        m.apply_tmove(i, d.move)
    assert fast >= 8
    assert ai.fast_delay_frames < ai.delay_frames
    o = m.observe(m.advance())
    o.pending = 4                                          # garbage coming: the search decides
    assert not ai.decide(o, 300).extra.get("fast")
