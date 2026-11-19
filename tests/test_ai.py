"""Every AI always returns a legal move, bounded in time, and failures fall back safely."""
import time

import numpy as np
import pytest

from chainbot import core
from chainbot.engine import Match, play_headless
from chainbot.rules import W, H, MOVE_X, MOVE_ROT, SPAWN_X, SPAWN_Y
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
