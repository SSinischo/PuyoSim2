"""Difficulty 1-10: the scale between the named levels, player specs with a number, and changing it during a game."""
from dataclasses import replace

import numpy as np
import pytest

from chainbot.ai import levels, personality, search
from chainbot.session import GameSession, make_agent, spec_label, split_level
from chainbot.settings import Settings
from chainbot.tetris import search as tsearch
from chainbot.tetris import tpersonality

SCALES = {"search": search.SCALE, "tsearch": tsearch.SCALE}


@pytest.fixture(scope="module", autouse=True)
def _warm():
    search.warmup()
    tsearch.warmup()


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAINBOT_DATA", str(tmp_path))
    return Settings(tmp_path / "settings.json")


def _plain(p):
    return replace(p, key="", label="", about="")


@pytest.mark.parametrize("kind", SCALES)
def test_the_scale_runs_from_beginner_to_maximum(kind):
    s = SCALES[kind]
    assert _plain(s.at(1)) == _plain(s.presets["beginner"]) and _plain(s.at(10)) == _plain(s.presets["max"])
    assert _plain(s.at(-5)) == _plain(s.at(1)) and _plain(s.at(99)) == _plain(s.at(10))
    for a, b in zip(s.knots, s.knots[1:]):
        assert a[0] < b[0] and a[1] < b[1]
    numbers = [s.number(k) for k in s.ladder]
    assert numbers == sorted(numbers) and len(set(numbers)) == len(numbers)
    for k in range(10, 101):                              # every tenth is a playable preset
        p = s.at(k / 10)
        assert p.width >= 1 and p.depth >= 1 and p.think_ms > 0 and 0 <= p.blunder < 1 and not p.cheat
        assert all(0 < share < 1 for _, _, share in p.dither)


def test_between_whole_numbers_a_level_mixes_them():
    p = levels.blend(tsearch.PRESETS["normal"], tsearch.PRESETS["hard"], 0.1)
    assert p.depth == 3 and p.futures == 0                # depth 3 -> 5 and futures 0 -> 3, a tenth of the way
    rng = np.random.default_rng(1)
    got = [levels.this_move(p, rng) for _ in range(4000)]
    assert np.mean([q.depth for q in got]) == pytest.approx(3.2, abs=0.04)
    assert np.mean([q.futures for q in got]) == pytest.approx(0.3, abs=0.04)
    named = tsearch.PRESETS["strong"]
    state = rng.bit_generator.state
    assert levels.this_move(named, rng) is named and rng.bit_generator.state == state     # named levels: untouched


def test_player_specs_with_a_difficulty():
    a = make_agent("search:6.5")
    assert a.name == spec_label("search:6.5") == "Search AI (level 6.5)" and a.preset.key == "6.5"
    t = make_agent("tsearch:tspin:4")
    assert t.name == "Tetris AI (T-spin specialist, level 4)" and t.preset.style == "tspin"
    assert t.preset.delay == tsearch.SCALE.at(4).delay
    assert make_agent("search:strong").preset is search.PRESETS["strong"]                 # named levels still work
    for bad in ("search:nope", "search:nan", "search:tspin:4", "search:"):
        assert make_agent(bad).preset.key == "normal"
    assert split_level("tsearch:tspin:4") == ("tsearch:tspin:", 4.0)
    assert split_level("search:normal") == ("search:", search.SCALE.number("normal"))
    for other in ("search:cheater", "bot:x", "custom:builtin-gtr", "human", "none", ""):
        assert split_level(other) is None


@pytest.mark.parametrize("game,kind", [("puyo", "search"), ("tetris", "tsearch")])
def test_changing_the_difficulty_during_a_game(settings, game, kind):
    settings.d.update(p1=f"{kind}:2", p2=f"{kind}:3", p1_game=game, p2_game=game, save_replays=False, seed="5")
    s = GameSession(settings)
    try:
        before = s.match.players[1].turn_id
        s.set_level(1, f"{kind}:8.5")
        assert s.names[1].endswith("(level 8.5)") and s.ctrl[1].agent.preset.key == "8.5"
        assert s.recorder.data["players"][1]["name"] == s.names[1]
        assert s.ctrl[0].agent.preset.key == "2" and s.match.players[1].turn_id == before
        import time
        end = time.time() + 20
        while s.match.players[1].moves < 2 and time.time() < end:
            s.tick()
            time.sleep(0.001)
        assert s.match.players[1].moves >= 2
    finally:
        s.close()


@pytest.mark.parametrize("mod,other", [(personality, "aggressive:4"), (tpersonality, "tspin:4")])
def test_personalities_can_start_from_a_difficulty(mod, other):
    p = mod.Personality("x", "X", "6.4", values=dict(depth=5))
    base = mod.SCALE.at(6.4)
    q = p.preset()
    assert q.depth == 5 and q.width == base.width and p.value("width") == base.width
    assert "depth" not in [d[0] for d in q.dither]        # the user's own depth holds for every move
    assert mod.Personality("y", "Y", other).agent().preset.width == mod.SCALE.at(4).width


def test_the_picker(settings, qapp):
    from chainbot.ui.picker import PlayerPicker, level_choices
    w = PlayerPicker()
    w.set_choices([("human", "You")] + level_choices("tetris"))
    sent = []
    w.picked.connect(lambda: sent.append("picked"))
    w.level_changed.connect(lambda: sent.append(w.spec()))
    assert w.set_spec("human") and w.spec() == "human" and not w.has_level()
    assert w.set_spec("tsearch:4.3") and w.spec() == "tsearch:4.3" and w.has_level()
    assert w.set_spec("tsearch:tspin:7") and w.spec() == "tsearch:tspin:7"
    assert w.set_spec("tsearch:strong") and w.spec() == f"tsearch:{tsearch.SCALE.number('strong'):g}"
    assert w.set_spec("tsearch:cheater") and w.spec() == "tsearch:cheater" and not w.has_level()
    assert not w.set_spec("search:5") and w.spec() == "tsearch:cheater" and not sent
    w.set_spec("tsearch:4.3")
    w.slider.setValue(11)
    assert w.box.value() == 5.5
    w.box.setValue(5.2)                                   # a typed number keeps its tenth
    assert sent == ["tsearch:5.5", "tsearch:5.2"]


@pytest.mark.parametrize("scale", [search.SCALE, tsearch.SCALE])
def test_a_bots_rating_is_the_one_its_results_point_to(scale):
    """Results as expected of a player of some strength give that rating, also when it beats the weak levels always."""
    ratings = {k: scale.rating(k) for k in ("easy", "normal", "hard", "strong")}
    assert ratings["hard"] == scale.hard and sorted(ratings, key=ratings.get) == ["easy", "normal", "hard", "strong"]
    for true in (1100, 1500, 2000):
        out = {k: dict(n=24, w=24 / (1 + 10 ** ((r - true) / 400))) for k, r in ratings.items()}
        assert abs(levels.fit_rating(out, ratings) - true) < 25
    sweep = {k: dict(n=24, w=24) for k in ratings}
    assert ratings["strong"] + 300 < levels.fit_rating(sweep, ratings) < 4000
    assert levels.fit_rating({"easy": dict(n=24, w=0)}, ratings) < ratings["easy"] or ratings["easy"] < 0
