"""Personalities and the tactics they switch on: all clears, absorbing, follow-up and early crush."""
import numpy as np
import pytest

from chainbot import core
from chainbot.engine import Match
from chainbot.ai import search, search_core as sc, personality as pers
from chainbot.ai.base import legal_list
from chainbot.ai.search import SearchAI, PRESETS, Preset, _Beam
from chainbot.session import make_agent, spec_label


@pytest.fixture(scope="module", autouse=True)
def _warm():
    search.warmup()


def test_builtin_presets_keep_every_tactic_off():
    """The new tactics are opt-in: the built-in levels play exactly as before."""
    base = Preset()
    for p in PRESETS.values():
        for k in ("all_clear_value", "absorb_rows", "followup", "crush_moves", "ac_caution"):
            assert getattr(p, k) == getattr(base, k)
        assert (p.harass_min, p.harass_max_chain) == (6, 3)
    assert SearchAI("strong").weights[25] == 0.0


def test_all_clear_value_steers_the_search():
    """A field one placement from an all clear: with an all-clear value the beam takes it, and a
    field one trigger from clearing is worth more than one that is not."""
    b = core.new_board()
    b[0, 0] = b[0, 1] = 1
    pairs = np.array([[1, 1], [2, 3], [3, 4]], dtype=np.int8)
    for v, wins in ((0.0, False), (8000.0, True)):
        w = sc.default_weights()
        w[25] = v
        bm = _Beam()
        bm.run(b, pairs, 3, 16, w, 4)
        assert (int(np.argmax(bm.val)) == 0) == wins            # move 0 drops the 1-1 pair on column 0
    hs = np.zeros(6, dtype=np.int32)
    core.get_heights(b, hs)
    scr = (np.empty(78, np.int16), np.empty((6, 13), np.int8), np.zeros((6, 13), np.int8),
           np.zeros((6, 13), np.int8), np.zeros(4, np.int32))
    assert sc.all_clear_reach(b.copy(), hs, 4, *scr) == 0.6     # two more blobs clear it
    b[1, 0] = 2
    core.get_heights(b, hs)
    assert sc.all_clear_reach(b.copy(), hs, 4, *scr) == 0.0     # a stray blob that would stay


def _three_chain():
    """Column 0, bottom to top: C B A A A B B B C C C. One more A beside the As starts a 3-chain
    (at least 14 garbage); column 1 holds a filler so the A lands beside them. The visible pairs are
    fixed: they decide how well the opponent could answer."""
    m = Match(seed=1)
    m.seq[:3] = [(3, 1), (4, 4), (4, 1)]
    m.advance()
    a = m.players[0]
    ca, cc = m.pair(0)
    b_, c_, d_ = [c for c in (1, 2, 3, 4) if c != ca]
    a.board[0, :11] = [c_, b_, ca, ca, ca, b_, b_, b_, c_, c_, c_]
    a.board[1, 0] = d_
    a.board[1, 1] = d_
    return m


def _with(key, **kw):
    return SearchAI(Preset(**{**PRESETS[key].to_dict(), **kw}), seed=1)


def test_absorbing_takes_a_small_attack_instead_of_countering():
    m = _three_chain()
    m.players[0].pending = 6                     # one row
    obs = m.observe(0)
    assert _with("hard").decide(obs).intent == "counter"
    d = _with("hard", absorb_rows=2).decide(obs)
    assert d.intent == "build" and "accepted" in d.note
    m.players[0].pending = 18                    # three rows: more than it absorbs
    assert _with("hard", absorb_rows=2).decide(m.observe(0)).intent == "counter"


def test_follow_up_counts_garbage_already_on_its_way():
    """The opponent needs 24 more garbage to be buried and 20 of ours is already on its way: the
    3-chain does not kill on its own, but does with follow-up on."""
    m = _three_chain()
    opp = m.players[1]
    opp.board[:, :8] = 6                         # 8 rows of garbage: 24 more fill the spawn column
    opp.incoming = 20
    obs = m.observe(0)
    plain = _with("hard").decide(obs)
    follow = _with("hard", followup=True).decide(obs)
    assert follow.intent == "kill" and "already coming" in follow.note, follow
    if plain.garbage < 24:
        assert plain.intent != "kill"


def test_early_crush_fires_only_when_it_disables_the_opponent():
    """A 3-chain (14+ garbage) against an empty field takes less than half its room: no crush. With
    their field already 8 rows high (24 to bury them) it takes more than half: crush."""
    m = _three_chain()
    d = _with("strong", crush_moves=30, crush_garbage=10).decide(m.observe(0))
    assert "early crush" not in d.note
    m.players[1].board[:, :8] = 6
    obs = m.observe(0)
    assert _with("strong").decide(obs).intent == "build"
    d = _with("strong", crush_moves=30, crush_garbage=10).decide(obs)
    assert d.intent == "harass" and "early crush" in d.note and d.chain == 3, d
    # with these pairs the opponent could answer with a small chain, and too little would be left: no crush
    m = _three_chain()
    m.seq[:3] = [(1, 4), (2, 2), (1, 2)]
    m.players[0].board[0, :11] = [3, 2, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    m.players[0].board[1, :2] = 4
    m.players[1].board[:, :8] = 6
    d = _with("strong", crush_moves=30, crush_garbage=10).decide(m.observe(0))
    assert "early crush" not in d.note, d


def test_personalities_round_trip_and_play(tmp_path):
    path = tmp_path / "p.json"
    mine = pers.Personality(pers.new_id(), "Hunter", "normal", "hunts",
                            dict(all_clear_value=12000, w4=3.0, followup=True, absorb_rows=1))
    pers.save_user([mine, pers.BUILTINS[0]], path)                # built-ins are not saved
    loaded = pers.load_all(path)
    assert [p.id for p in loaded[:len(pers.BUILTINS)]] == [p.id for p in pers.BUILTINS]
    got = loaded[-1]
    assert got.to_dict() == mine.to_dict() and not got.builtin
    ag = got.agent(seed=1)
    assert ag.preset.all_clear_value == 12000 and ag.preset.followup and ag.preset.absorb_rows == 1
    assert ag.weights[25] == 12000 and ag.weights[4] == 3.0 and ag.preset.width == PRESETS["normal"].width
    assert got.value("width") == PRESETS["normal"].width and got.value("w4") == 3.0
    m = Match(seed=4)
    m.advance()
    d = ag.decide(m.observe(0), budget_ms=200)
    assert d.move in legal_list(m.observe(0).board, m.observe(0).pairs[0])
    for p in pers.BUILTINS:                                      # every built-in plays
        d = p.agent(seed=2).decide(m.observe(0), budget_ms=100)
        assert d.move in legal_list(m.observe(0).board, m.observe(0).pairs[0])
        assert set(p.values) <= set(pers.PARAM_BY_KEY)


def test_custom_specs_make_agents():
    a = make_agent("custom:builtin-crusher")
    assert a.preset.crush_moves == 40 and a.name == "Custom AI (Crusher)"
    assert spec_label("custom:builtin-crusher") == "Custom AI (Crusher)"
    assert make_agent("custom:nope").preset.key == "normal"      # a missing personality falls back


def test_risk_aversion_prefers_reliable_move():
    """Positive risk_aversion (lower-tail CVaR) prefers reliable moves; negative (upper-tail CVaR)
    prefers high-upside moves even when unlucky futures are worse."""
    prm = pers.PARAM_BY_KEY["risk_aversion"]
    assert prm.lo == -1 and prm.hi == 1
    m = Match(seed=9)
    m.advance()
    obs = m.observe(0)
    # move 0: mean = 1000, worst-2 = -5000, best-2 = 4000 (highest upside, worst downside)
    # move 1: mean = 1050, worst-2 = 1050,  best-2 = 1050 (most reliable)
    # move 2: mean = 1100, worst-2 = 100,   best-2 = 1600 (highest mean)
    sessions = [_with("hard", risk_aversion=r).start(obs) for r in (0.0, 0.5, -0.5)]
    for s in sessions:
        s.step()
        s.x_ok = False
        s.noise[:] = 0.0
        s.fut_cnt[:] = 0
        s.fut_sum[:] = 0
        s.fut_pot[:] = 0
        s.fut_chain[:] = 0
        s.fut_adj[:] = 0
        s.fut_fire[:] = 0
        s.fut_vals.clear()
        s.fut_fires.clear()
        vals_0 = [-5000.0, -5000.0, 4000.0, 4000.0, 4000.0, 4000.0]
        vals_1 = [1050.0] * 6
        vals_2 = [100.0, 100.0, 1600.0, 1600.0, 1600.0, 1600.0]
        for v0, v1, v2 in zip(vals_0, vals_1, vals_2):
            row = np.full(22, -1e18)
            row[0], row[1], row[2] = v0, v1, v2
            s.fut_vals.append(row)
            s.fut_fires.append(np.zeros(22))
            for idx, vv in ((0, v0), (1, v1), (2, v2)):
                s.fut_sum[idx] += vv
                s.fut_cnt[idx] += 1
        s.n_fut = 6
    s_neu, s_av, s_seek = sessions
    assert s_neu._decide().move == 2    # highest mean (1100)
    assert s_av._decide().move == 1     # cautious picks steady 1050 over risky 1100/1000
    assert s_seek._decide().move == 0   # risk-seeking chases move 0's 4000 upside (2500 > 1350 > 1050)


def test_nn_guidance_params_and_fact_bridge():
    assert "nn_bot" in pers.PARAM_BY_KEY and "nn_weight" in pers.PARAM_BY_KEY
    p = pers.Personality("p1", "Hybrid", "hard", values=dict(nn_bot="nonexistent-bot", nn_weight=1500.0))
    ag = p.agent(seed=1)
    assert ag.preset.nn_bot == "nonexistent-bot" and ag.preset.nn_weight == 1500.0
    assert ag.nn_eval is None           # missing bot degrades gracefully
    m = Match(seed=5)
    m.advance()
    obs = m.observe(0)
    s = ag.start(obs)
    while s.step():
        pass
    assert s.best().move in legal_list(obs.board, obs.pairs[0])
    from chainbot.nn.facts import FactSearch, N_FACTS
    tbl = FactSearch.from_session(s, feat=3).table()
    assert tbl.shape == (22, N_FACTS) and np.isfinite(tbl).all()




def test_the_editor_can_show_every_level():
    """An untouched slider shows its level's own value, so opening a personality never changes it."""
    from chainbot.tetris import tpersonality
    from chainbot.tetris.search import PRESETS as TETRIS
    for mod, levels in ((pers, PRESETS), (tpersonality, TETRIS)):
        for prm in mod.PARAMS:
            for base in levels:
                if prm.kind in ("int", "float") and base != "cheater":
                    assert prm.lo <= mod.default_value(base, prm.key) <= prm.hi, (base, prm.key)


def test_built_in_personalities_say_what_they_change():
    """Each one plays unlike the level it starts from, with values the page can show and none that do nothing."""
    from chainbot.tetris import tpersonality
    for mod in (pers, tpersonality):
        for p in mod.BUILTINS:
            assert p.values and p.about, p.name
            for k, v in p.values.items():
                prm = mod.PARAM_BY_KEY[k]
                assert v != mod.default_value(p.base, k), (p.name, k)
                if prm.kind in ("int", "float"):
                    assert prm.lo <= v <= prm.hi, (p.name, k)
                elif prm.kind == "choice":
                    assert v in [o[0] for o in prm.options], (p.name, k)


def test_personalities_keep_their_levels_evaluation():
    """Strong and the levels built like it judge by the tuned weights; a personality changes only its own values."""
    p = pers.Personality("x", "x", "strong", values=dict(w4=50.0))
    want = PRESETS["strong"].weights()
    want[4] = 50.0
    assert (p.weights() == want).all()
    assert (pers.Personality("y", "y", "normal").weights() == sc.default_weights()).all()
    assert (want != sc.default_weights()).sum() > 5
