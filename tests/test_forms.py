"""Chain forms, unseen-pair reasoning and the first-strike check of the search AI."""
import numpy as np
import pytest

from chainbot import core
from chainbot.engine import Match
from chainbot.rules import W, H
from chainbot.ai import forms, search, search_core as sc
from chainbot.ai.search import SearchAI, SearchSession
from conftest import board_from


@pytest.fixture(scope="module", autouse=True)
def _warm():
    search.warmup()


def template_board(rows, x0=0, mirror=False, colours=(1, 2, 3, 4)):
    b = core.new_board()
    for x, y, letter in forms.template_cells(rows, x0, mirror):
        b[x, y] = colours[letter]
    return b


def drop_and_resolve(b, x, colour):
    b = b.copy()
    hs = np.zeros(W, np.int32)
    core.get_heights(b, hs)
    core.drop_blob(b, hs, x, colour)
    info = np.zeros(4, np.int32)
    score = core.resolve(b, np.zeros((W, H), np.int8), np.zeros((W, H), np.int8), info, 0)
    return int(info[0]), int(score), b


def evaluate(b, wts=None):
    wts = sc.default_weights() if wts is None else wts
    hs = np.zeros(W, np.int32)
    core.get_heights(b, hs)
    pot = np.zeros(sc.N_POT, np.int32)
    v = sc.evaluate(b.copy(), hs, wts, 4, np.empty(W * H, np.int16), np.empty((W, H), np.int8),
                    np.zeros((W, H), np.int8), np.zeros((W, H), np.int8), np.zeros(4, np.int32), pot)
    return v, pot


# ----------------------------------------------------------------------------- forms
def test_templates_are_settled_and_do_not_pop_by_themselves():
    for name, rows, anchor, weight, naming in forms.FORMS:
        b = template_board(rows)
        info = np.zeros(4, np.int32)
        wb = b.copy()
        core.resolve(wb, np.zeros((W, H), np.int8), np.zeros((W, H), np.int8), info, 0)
        assert info[0] == 0 and (wb == b).all(), name


def test_gtr_folds_the_chain_through_the_corner():
    full = [f for f in forms.FORMS if f[0] == "GTR"][1][1]
    b = template_board(full)                       # A=1, B=2, key colour C=3
    b[3, 0] = 3
    b[3, 1] = 3                                    # the key group: three blobs, one short
    chain, score, after = drop_and_resolve(b, 3, 3)
    assert chain == 3                              # key pops, the Bs drop and join, the As drop and join
    assert not after.any()
    # mirrored into the right corner it is the same chain
    m = template_board(full, x0=W - 3, mirror=True)
    m[2, 0] = 3
    m[2, 1] = 3
    assert drop_and_resolve(m, 2, 3)[0] == 3


def test_stairs_and_sandwich_chain():
    stairs = [f for f in forms.FORMS if f[0] == "stairs"][-1][1]
    b = template_board(stairs)                     # four columns, open end on the right
    chain, score, after = drop_and_resolve(b, 3, 4)
    assert chain == 3
    sandwich = [f for f in forms.FORMS if f[0] == "sandwich"][0][1]
    b = template_board(sandwich)
    assert drop_and_resolve(b, 1, 2)[0] == 2       # the filling pops, bread joins


def test_detect_names_forms_and_ignores_broken_ones():
    for name, rows, anchor, weight, naming in forms.FORMS:
        if naming:
            assert name in forms.detect(template_board(rows))
            mirrored = template_board(rows, x0=W - max(len(r) for r in rows), mirror=True)
            assert name in forms.detect(mirrored)
    assert forms.detect(core.new_board()) == []
    gtr = [f for f in forms.FORMS if f[0] == "GTR"][0][1]
    b = template_board(gtr)
    b[1, 1] = 4                                    # wrong colour inside the form
    assert "GTR" not in forms.detect(b)


def test_form_score_rewards_progress_and_rejects_contradictions():
    gtr = [f for f in forms.FORMS if f[0] == "GTR"][0][1]
    out = np.zeros(2)
    scores = []
    cells = forms.template_cells(gtr)
    b = core.new_board()
    for x, y, letter in sorted(cells, key=lambda c: (c[1], c[0])):      # bottom row first: settled
        b[x, y] = (1, 2, 3)[letter]
        sc.form_score(b, out)
        scores.append(out[0])
    assert all(b2 >= a for a, b2 in zip(scores, scores[1:])) and scores[-1] > scores[2] > 0
    left = scores[-1]
    sc.form_score(template_board(gtr, x0=W - 3, mirror=True), out)
    assert out[0] == pytest.approx(left)
    b[0, 1] = 3                                    # an A cell holding the key colour
    sc.form_score(b, out)
    assert out[0] < left


def test_compiled_form_helpers_match_plain_python():
    rng = np.random.default_rng(3)
    hs = np.zeros(W, np.int32)
    for _ in range(40):
        b = core.new_board()
        for _ in range(int(rng.integers(4, 22))):
            core.get_heights(b, hs)
            core.place(b, hs, int(rng.integers(0, 6)), 0, int(rng.integers(1, 5)), int(rng.integers(1, 5)))
        core.get_heights(b, hs)
        py = sc.latent_links.py_func(b, hs)
        assert sc.latent_links(b, hs) == pytest.approx(py)
        assert (py > 0) == bool(forms.latent_links(b))
        o1, o2 = np.zeros(2), np.zeros(2)
        sc.form_score(b, o1)
        sc.form_score.py_func(b, o2)
        assert o1 == pytest.approx(o2)


# ----------------------------------------------------------------------------- unseen pairs
def test_pair_fires_is_exact_for_every_pair_type():
    stairs = [f for f in forms.FORMS if f[0] == "stairs"][-1][1]
    b = template_board(stairs)
    s = np.zeros((6, 6), np.int32)
    c = np.zeros((6, 6), np.int32)
    sc.pair_fires(b, 4, s, c)
    for a in range(1, 5):
        for k in range(a, 5):
            assert (c[a, k] == 3) == (4 in (a, k))             # only pairs holding the trigger colour fire it
    # brute force agrees
    hs = np.zeros(W, np.int32)
    legal = np.zeros(22, np.int8)
    for a, k in ((1, 4), (2, 3), (4, 4)):
        core.get_heights(b, hs)
        core.legal_moves(hs, a == k, legal)
        best = 0
        for m in np.flatnonzero(legal):
            wb = b.copy()
            h2 = hs.copy()
            core.place(wb, h2, int(sc.MOVE_X[m]), int(sc.MOVE_ROT[m]), a, k)
            best = max(best, core.resolve(wb, np.zeros((W, H), np.int8), np.zeros((W, H), np.int8),
                                          np.zeros(4, np.int32), 0))
        assert best == s[a, k]


def test_expected_fire_values_triggers_by_how_many_pairs_can_start_them():
    one = np.zeros(16, np.int32)
    one[1] = 1000                                   # only colour 1 starts the chain
    two = one.copy()
    two[2] = 1000                                   # colours 1 and 2 both do
    every = np.zeros(16, np.int32)
    every[1:5] = 1000
    assert sc.expected_fire(one, 4, 0.8, 2.0) == pytest.approx(1000 * 7 / 16)      # one pair: 7 of 16
    assert sc.expected_fire(two, 4, 0.8, 2.0) == pytest.approx(1000 * 12 / 16)
    assert sc.expected_fire(every, 4, 0.8, 2.0) == pytest.approx(1000)
    prev = 0.0
    for k in (1, 2, 4, 8, 16, 32):                  # more pairs to come: more likely to arrive
        e = sc.expected_fire(one, 4, 0.8, float(k))
        assert prev < e <= 1000
        prev = e
    assert prev > 990
    needs_two = np.zeros(16, np.int32)
    needs_two[8 + 1] = 1000                         # two blobs of colour 1 needed
    assert sc.expected_fire(needs_two, 4, 0.8, 4.0) < 0.8 * sc.expected_fire(one, 4, 0.8, 4.0)


def test_chain_waiting_for_one_colour_is_worth_less_on_a_full_board():
    """Same chain, same stones: with one trigger colour it is discounted as the board fills, with a
    second trigger colour much less so; with room to spare neither is discounted."""
    def board(two_triggers, filled):
        b = board_from(["......"] * 12)
        for x in range(6 if filled else 2):         # a checkerboard of two colours never chains
            for y in range(10):
                b[x, y] = 3 + (x + y) % 2
        b[0, 7:10] = 1                              # three 1s on top: one more fires
        if two_triggers:
            b[1, 7:10] = 2                          # three 2s on top as well
        return b
    _, p_one_full = evaluate(board(False, True))
    _, p_two_full = evaluate(board(True, True))
    _, p_one_open = evaluate(board(False, False))
    assert p_one_full[0] == p_two_full[0] == p_one_open[0] == 40      # the chain itself is the same
    assert p_one_open[5] == 40                                         # room to wait: full value
    assert p_one_full[5] < p_two_full[5] <= 40                         # full board: outs matter
    assert p_one_full[5] <= 0.6 * 40


def test_search_reports_which_unseen_pairs_fire_the_chain():
    m = Match(seed=3, n_players=1)
    m.advance()
    p = m.players[0]
    stairs = [f for f in forms.FORMS if f[0] == "stairs"][-1][1]
    colours = [c for c in (1, 2, 3, 4)]
    p.board[:] = template_board(stairs, colours=colours)
    obs = m.observe(0)
    s = SearchSession(SearchAI("strong", seed=1), obs)
    s.step()
    assert s.x_ok
    seen = [m_ for m_ in range(22) if s.r_legal[m_] and s.vis.val[m_] > -1e17]
    assert seen
    for mv in seen:
        assert 0.0 <= s.x_outs[mv] <= 1.0
        assert s.x_fire[mv] <= s.x_best[mv] + 1e-9
    d = s.best()
    assert d.move in seen or d.intent != "build"


# ----------------------------------------------------------------------------- first strike
def _ready_three_chain(player, ca, others):
    b_, c_, d_ = others
    player.board[:] = 0
    player.board[0, :11] = [c_, b_, ca, ca, ca, b_, b_, b_, c_, c_, c_]
    player.board[1, 0] = d_
    player.board[1, 1] = d_


def test_kill_is_checked_against_what_the_opponent_can_build_meanwhile():
    m = Match(seed=1)
    m.advance()
    me, opp = m.players
    ca, cc = m.pair(0)
    others = [c for c in (1, 2, 3, 4) if c != ca]
    _ready_three_chain(me, ca, others)
    # a helpless opponent, buried in garbage up to the top two rows: the 3-chain finishes them
    opp.board[:, :11] = 6
    opp.board[2, 10:] = 0
    d = SearchAI("strong", seed=1).decide(m.observe(0))
    assert d.intent == "kill", d
    # an opponent one row from topping out but holding the same chain, ready for the pair they are about to
    # get: firing first would be answered in kind, so the AI keeps building
    _ready_three_chain(opp, ca, others)
    opp.board[2, :11] = [others[0], others[1]] * 5 + [others[0]]
    d = SearchAI("strong", seed=1).decide(m.observe(0))
    assert d.intent == "build", d


def test_firing_weighs_the_chain_against_its_growth_and_their_answer():
    m = Match(seed=1)
    m.advance()
    ca, _ = m.pair(0)
    _ready_three_chain(m.players[0], ca, [c for c in (1, 2, 3, 4) if c != ca])
    s = SearchSession(SearchAI("strong", seed=1), m.observe(0))
    for _ in range(3):
        s.step()
    ready = max(int(s.r_score[q]) for q in range(22) if s.r_legal[q])
    s.vis.fire[:] = 0
    s.count = 40

    def decide(promise, answer, need=30):
        s.fut_adj[:] = promise * ready * s.fut_cnt
        s._opp_response = lambda turns: int(answer * ready)
        s.opp_need = need
        return s._decide().intent

    assert decide(promise=1.0, answer=1.0) == "fire"            # grown, and they can only just match it
    assert decide(promise=1.0, answer=1.2) == "build"           # grown, but they would answer with more
    assert decide(promise=5.0, answer=1.0) == "build"           # it can still grow a lot
    assert decide(promise=1.1, answer=0.0, need=6) == "kill"
    assert decide(promise=5.0, answer=0.0, need=6) == "kill"    # nothing to answer with: finish them
    assert decide(promise=5.0, answer=0.9, need=0) == "build"   # it would just bury them, but the lead still grows
