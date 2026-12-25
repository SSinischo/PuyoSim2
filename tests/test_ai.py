"""Every AI always returns a legal move, bounded in time, and failures fall back safely."""
import time
from dataclasses import replace

import numpy as np
import pytest

from chainbot import core
from chainbot.engine import Match, play_headless
from chainbot.rules import W, H, SPAWN_X, SPAWN_Y
from chainbot.ai import search
from chainbot.ai.base import Agent, Session, RandomAgent, fallback_decision, legal_list
from chainbot.ai.controller import ThinkJob, AIController
from chainbot.ai.search import SearchAI, PRESETS, PRESET_ORDER, find_trigger
from conftest import random_board


@pytest.fixture(scope="module", autouse=True)
def _warm():
    search.warmup()


def positions(n, seed=0):
    """Observations from real games, including crowded boards with garbage and incoming attacks."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        m = Match(seed=int(rng.integers(1 << 30)))
        m.max_frames = 60 * 60 * 5
        agents = [RandomAgent(int(rng.integers(1 << 30))), RandomAgent(int(rng.integers(1 << 30)))]
        while len(out) < n:
            i = m.advance()
            if i is None:
                break
            obs = m.observe(i)
            if rng.random() < 0.3:
                # make it harder: random garbage and pending attacks
                p = m.players[i]
                if rng.random() < 0.5:
                    p.pending += int(rng.integers(1, 60))
                obs = m.observe(i)
                out.append(obs)
            x, rot = agents[i].choose(obs)
            m.apply_move(i, x, rot)
    return out


@pytest.mark.parametrize("key", PRESET_ORDER)
def test_search_presets_return_legal_moves(key):
    ai = SearchAI(key, seed=1)
    for obs in positions(25 if key in ("beginner", "easy", "normal") else 6, seed=PRESET_ORDER.index(key)):
        d = ai.decide(obs, budget_ms=60)
        assert d.move in legal_list(obs.board, obs.pairs[0])
        assert d.intent in ("build", "fire", "counter", "kill", "survive", "harass", "fallback")
        assert d.plan and d.plan[0] == d.move


def test_search_is_legal_on_extreme_boards(rng):
    ai = SearchAI("normal", seed=3)
    m = Match(seed=5)
    m.advance()
    for trial in range(40):
        b = random_board(rng, fill=1.0, garbage=0.3)
        b[SPAWN_X, SPAWN_Y] = 0
        b[SPAWN_X, SPAWN_Y + 1] = 0
        core.gravity(b, np.zeros((W, H), np.int8))
        if b[SPAWN_X, SPAWN_Y] != 0:
            continue
        m.players[0].board[:] = b
        m.players[1].board[:] = random_board(rng, fill=0.9)
        m.players[0].pending = int(rng.integers(0, 90))
        obs = m.observe(0)
        d = ai.decide(obs, budget_ms=40)
        legal = legal_list(obs.board, obs.pairs[0])
        assert legal and d.move in legal


def test_thinking_time_is_bounded():
    obs = positions(1, seed=4)[0]
    for key in ("strong", "max"):
        ai = SearchAI(key, seed=2)
        t0 = time.perf_counter()
        ai.decide(obs)
        assert time.perf_counter() - t0 < PRESETS[key].think_ms / 1000.0 + 1.0


def test_failed_search_falls_back_to_a_legal_move():
    class Broken(Agent):
        def start(self, obs, deep=False):
            raise RuntimeError("boom")

    class Illegal(Agent):
        def start(self, obs, deep=False):
            class S(Session):
                def best(self):
                    d = fallback_decision(obs)
                    d.move = 99
                    return d
            return S()

    for obs in positions(10, seed=6):
        for agent in (Broken(), Illegal()):
            d = agent.decide(obs)
            assert d.intent == "fallback"
            assert d.move in legal_list(obs.board, obs.pairs[0])
        job = ThinkJob(Broken(), obs, budget_ms=50)
        for _ in range(200):
            if job.done:
                break
            time.sleep(0.01)
        assert job.done and job.error and job.decision.move in legal_list(obs.board, obs.pairs[0])


def test_search_builds_and_fires_chains_in_solo_play():
    ai = SearchAI("normal", seed=7)
    m = play_headless([ai], seed=21, max_frames=60 * 100)
    p = m.players[0]
    assert p.max_chain >= 4 and p.score > 5000


def test_stronger_preset_beats_weaker():
    wins = 0
    for s in range(4):
        agents = [SearchAI("normal", seed=s), SearchAI("beginner", seed=s + 9)]
        if s % 2:
            agents.reverse()
        m = play_headless(agents, seed=300 + s)
        wins += m.winner == (s % 2)
    assert wins >= 3


def test_search_counters_or_survives_incoming_garbage():
    """With a chain ready and a lethal attack about to fall, the AI fires instead of building."""
    m = Match(seed=1)
    m.advance()
    a = m.players[0]
    ca, cc = m.pair(0)
    b_, c_, d_ = [c for c in (1, 2, 3, 4) if c != ca]
    # column 0, bottom to top: C B A A A B B B C C C. One more A beside the As starts a 3-chain
    # (at least 40 + 320 + 640 = 1000 points = 14 garbage; the partner blob can add to it).
    # Column 1 holds a filler so the A lands beside them.
    a.board[0, :11] = [c_, b_, ca, ca, ca, b_, b_, b_, c_, c_, c_]
    a.board[1, 0] = d_
    a.board[1, 1] = d_
    a.pending = 12                               # two rows about to fall
    d = SearchAI("hard", seed=1).decide(m.observe(0))
    assert d.intent == "counter", d
    assert d.chain == 3 and d.garbage >= 14 and d.score >= 1000
    assert 1 in (d.x, d.x + (0, 1, 0, -1)[d.rot])           # a blob goes into column 1
    # without the attack the same position is not fired by a patient preset
    a.pending = 0
    d = SearchAI("builder", seed=1).decide(m.observe(0))
    assert d.intent == "build"


def test_fever_rules_let_the_search_stall_lethal_garbage_with_a_pop():
    """Under Fever rules any pop holds due garbage back; under Tsu rules a pop that cancels nothing
    does not help, so it is not chosen for that reason."""
    from chainbot.rules import Rules
    for fever in (True, False):
        m = Match(Rules(fever_garbage=fever), seed=1)
        m.advance()
        a = m.players[0]
        ca, _ = m.pair(0)
        a.board[2, :9] = 6                        # the spawn column is 9 high
        a.board[0, :3] = ca                       # one more of the pair's colour pops 4: no garbage
        a.pending = 18                            # three rows: they would reach the spawn cell
        d = SearchAI("normal", seed=1).decide(m.observe(0))
        if fever:
            assert d.intent == "survive" and d.chain >= 1, d
        else:
            assert "Fever" not in d.note


def test_find_trigger_reports_missing_blobs():
    b = core.new_board()
    b[0, 0:3] = 1
    t = find_trigger(b, 4)
    assert t and t["chain"] == 1 and t["need"] == 1 and t["color"] == 1 and len(t["cells"]) == 3
    b = core.new_board()
    b[0, 0:2] = 2
    t = find_trigger(b, 4)
    assert t and t["need"] == 2
    assert find_trigger(core.new_board(), 4) is None


def test_ai_controller_plays_through_real_inputs():
    m = Match(seed=8, record_locks=True)
    ctrls = [AIController(SearchAI("easy", seed=1), 0, interval=1), AIController(SearchAI("easy", seed=2), 1, interval=1)]
    mismatches = 0
    locks = 0
    for _ in range(400000):
        if m.over or m.players[0].moves >= 25:
            break
        if any(c.wants_hold(m) for c in ctrls):
            time.sleep(0.0005)
            continue
        for c in ctrls:
            c.update(m)
        m.tick()
        for frame, idx, kind, data in m.events:
            if kind == "lock":
                locks += 1
                d = ctrls[idx].decision
                x, rot, obs = data
                same = obs.pairs[0][0] == obs.pairs[0][1]
                if d is None or ((x, rot) != (d.x, d.rot) and not same):
                    mismatches += 1
        m.events.clear()
    assert locks >= 20
    assert mismatches == 0
    assert not any(c.steer.failed for c in ctrls)


def test_resolve_fast_matches_resolve():
    rng = np.random.default_rng(123)
    mark = np.zeros((6, 13), dtype=np.int8)
    fall = np.zeros((6, 13), dtype=np.int8)
    grp = np.empty(78, dtype=np.int16)
    info1 = np.zeros(4, dtype=np.int32)
    info2 = np.zeros(4, dtype=np.int32)
    for _ in range(40):
        b1 = core.new_board()
        for x in range(6):
            h = int(rng.integers(0, 11))
            b1[x, :h] = rng.choice([1, 2, 3, 4, 6], size=h, p=[0.23, 0.23, 0.23, 0.23, 0.08])
        b2 = b1.copy()
        s1 = core.resolve(b1, mark, fall, info1, 0)
        s2 = core.resolve_fast(b2, mark, grp, info2, 0)
        assert s1 == s2 and np.array_equal(b1, b2) and np.array_equal(info1[:3], info2[:3])


def test_beam_dead_move_cannot_outrank_survivor():
    """A first move whose continuations all top out at ply 1 must get DEAD_VAL, not keep its ply-0 score."""
    from chainbot.ai import search_core as sc
    from chainbot.ai.search import _Beam
    b = core.new_board()
    b[0, :6] = 6       # safe escape column
    b[1, :10] = 6      # playing vertical here seals off col 0, leaving only col 2 (height 10)
    b[2, :10] = 6      # any move into col 2 at ply 1 fills (2, 11) -> top out
    for x in (3, 4, 5):
        b[x, :12] = 6
    pairs = np.array([[1, 2], [3, 4]], dtype=np.int8)
    bm = _Beam()
    bm.run(b, pairs, 2, 22, sc.default_weights(), 4)
    assert bm.val[1] == sc.DEAD_VAL
    assert bm.val[0] > sc.DEAD_VAL


def test_cheater_peeks_extended_queue_only_when_available():
    from chainbot.session import make_agent
    m = Match(seed=42)
    m.advance()
    o = m.observe(0)
    assert len(o.pairs) == 3
    assert len(o.cheat_pairs) == 12 and o.cheat_pairs[:3] == o.pairs
    assert len(o.opp_cheat_pairs) == 12 and o.opp_cheat_pairs[:3] == o.opp_pairs

    ai = make_agent("search:cheater")
    assert ai.preset.cheat
    s = ai.start(o)
    s.step()
    assert s.la == 12
    d = s.best()
    assert d.move in legal_list(o.board, o.pairs[0])

    # Without cheat_pairs (e.g. console/Switch observations), cheater cannot see beyond 3 pairs
    o.cheat_pairs = None
    o.opp_cheat_pairs = None
    s2 = ai.start(o)
    s2.step()
    assert s2.la == 3


def test_beam_prefix_resume_matches_beam_search():
    from chainbot.ai import search_core as sc
    from chainbot.ai.search import _Beam, _Frontier
    rng = np.random.default_rng(7)
    w = sc.default_weights()
    for _ in range(8):
        b = core.new_board()
        hs = np.zeros(6, dtype=np.int32)
        for _ in range(int(rng.integers(0, 16))):
            core.drop_blob(b, hs, int(rng.integers(0, 6)), int(rng.integers(1, 5)))
        pairs = rng.integers(1, 5, size=(6, 2), dtype=np.int8)
        bm1 = _Beam()
        bm1.run(b, pairs, 6, 16, w, 4)
        fr = _Frontier(16)
        fr.build(b, pairs[:3], 3, w, 4)
        bm2 = _Beam()
        bm2.resume(fr, pairs, 3, 6, 16, w, 4)
        assert np.allclose(bm1.val, bm2.val)
        assert np.array_equal(bm1.pot, bm2.pot)
        assert np.array_equal(bm1.path, bm2.path)
        assert np.array_equal(bm1.fire, bm2.fire)
        assert np.array_equal(bm1.fchain, bm2.fchain)
        assert np.array_equal(bm1.fdepth, bm2.fdepth)
        assert np.array_equal(bm1.fpath, bm2.fpath)


def test_parallel_futures_match_sequential():
    m = Match(seed=17)
    m.advance()
    obs = m.observe(0)
    a1 = SearchAI("hard", seed=99, threads=1)
    a4 = SearchAI("hard", seed=99, threads=4)
    d1 = a1.decide(obs, budget_ms=2000)
    d4 = a4.decide(obs, budget_ms=2000)
    assert d1.move == d4.move and d1.intent == d4.intent and abs(d1.value - d4.value) < 1e-9


def test_garbage_about_to_land_does_not_shorten_the_look_ahead():
    from dataclasses import replace
    m = Match(seed=3)
    m.advance()
    o = m.observe(0)
    p = replace(PRESETS["strong"], width=8, futures=1)

    def looked(incoming, eta):
        o.incoming_final, o.opp_eta = incoming, eta
        s = SearchAI(p, seed=1).start(o)
        s.step()
        return s.deadline, s.depth

    assert looked(0, 0) == (0, p.depth)
    assert looked(6, 0) == (1, p.depth)        # it falls on the searched boards after the next pair
    assert looked(40, 400) == (7, 7)           # what can be fired before it lands decides whether waiting pays


def test_an_attack_a_tetris_player_has_stored_falls_later_than_a_sent_one():
    from dataclasses import replace
    m = Match(kinds=["puyo", "tetris"], seed=3)
    m.advance()
    o = m.observe(0)
    p = replace(PRESETS["strong"], width=8, futures=1)

    def falls(pending, incoming):
        """The placement after which garbage first falls: in the search of the visible pairs, in the futures."""
        o.pending, o.incoming_final = pending, incoming
        s = SearchAI(p, seed=1).start(o)
        s.step()
        first = lambda drops: int(np.flatnonzero(drops)[0]) + 1
        return first(s.gdrop), {first(s._sample_future(i, 2)[1]) for i in range(60)}

    assert falls(12, 12) == (1, {1})
    assert falls(0, 12) == (2, {2, 3, 4})
    assert falls(6, 12) == (1, {1})


def test_the_weights_depend_on_the_opponent():
    from chainbot.ai import personality, search_core as sc
    alone, versus = (m.observe(m.advance()) for m in (Match(n_players=1, seed=1), Match(seed=1)))
    strong = SearchAI("strong")
    assert {i: strong.start(alone).wts[i] for i in sc.TUNED} == sc.TUNED
    w = strong.start(versus).wts
    assert {i: w[i] for i in search.VS_PUYO_TUNED} == search.VS_PUYO_TUNED != sc.TUNED
    assert {i: strong.weights[i] for i in sc.TUNED} == sc.TUNED
    assert list(SearchAI("normal").start(versus).wts) == list(sc.default_weights())
    # between Normal and Hard the tuned weights come in gradually
    half = SearchAI(replace(PRESETS["normal"], tuned=0.5)).start(versus).wts
    assert half[30] == search.VS_PUYO_TUNED[30] / 2 and half[2] == (150 + search.VS_PUYO_TUNED[2]) / 2
    # a personality keeps the weights it sets itself
    tower = next(p for p in personality.BUILTINS if p.name == "Tower Builder").agent()
    w = tower.start(versus).wts
    assert w[4] == 1 and w[34] == 0 and w[30] == search.VS_PUYO_TUNED[30]


def test_firing_against_a_tetris_player():
    """What decides: garbage on its way (not what they have stored), the room in their field, how grown the chain is."""
    from dataclasses import replace
    m = Match(kinds=["puyo", "tetris"], seed=3)
    m.advance()
    o = m.observe(0)
    # a chain ready to fire: red on the left, waiting for the pair in hand
    b = core.new_board()
    b[0, :3] = 1
    b[1, :3] = 2
    b[1, 3] = 1
    b[2, 0] = 2
    o.board, o.pairs = b, [(1, 1), (3, 4), (3, 4)]
    ai = SearchAI(replace(PRESETS["strong"], width=16, futures=0), seed=1)

    def decide(sent=0, stored=0, room=80, score=None):
        o.pending, o.incoming_final, o.opp_room = sent, sent + stored, room
        s = ai.start(o)
        s.step()
        if score is not None:            # the same fields with a chain of this size in hand, and 30,000 points promised
            k = int(np.argmax(s.r_chain))
            s.r_chain[k], s.r_score[k] = 5, score
            s.vis.pot[:, 2] = 30000
        return s._decide()

    assert decide().intent == "build"
    assert decide(stored=30).intent != "counter"            # nothing to cancel yet
    assert decide(sent=30, score=2800).intent == "counter"
    # room for 36, and they cancel about 29 while the chain resolves
    assert decide(room=36, score=70 * 72).intent == "build"         # would bury them, but only just, and is still growing
    assert decide(room=36, score=70 * 110).intent == "kill"
