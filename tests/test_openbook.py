"""The opening book: openers as building patterns (slots), followed with the known pieces."""
import numpy as np

from chainbot.engine import Match
from chainbot.tetris import openbook as ob
from chainbot.tetris.rules import I, O, T, S, Z, J, L, TS_FULL
from chainbot.tetris.search import TetrisSearchAI, simulate

TKI_FONZIE = [".......J..", "L..ZZ.SJJJ", "LTTTZZSSOO", "LLTIIIISOO"]   # top first


def rows_bottom_first(top_first):
    return list(reversed(top_first))


def test_drawings_split_into_whole_pieces():
    fixed, slots = ob.decompose(rows_bottom_first(TKI_FONZIE))
    assert fixed == 0
    assert sorted(p for p, _ in slots) == sorted([I, O, T, S, Z, J, L])
    assert all(ob.popcount(m) == 4 for _, m in slots)
    assert ob.decompose(["IIIL......"]) is None              # a letter that is not whole pieces


def test_drop_rows_and_mirror():
    m = (0b1 << 0) | (0b11 << 10) | (0b111 << 20)             # rows 0, 1, 2
    assert ob.drop_rows(m, 0b010) == (0b1 | (0b111 << 10))
    assert ob.mirror_mask(1) == 1 << 9


def test_the_book_is_buildable_and_has_the_classical_openers():
    assert len(ob.STAGES) > 200
    for name in ("TKI", "DT Cannon", "PCO", "MKO", "Albatross", "C-Spin"):
        assert name in ob.NAMES and any(st.first for st in ob.STAGES if st.opener == name)
    tki = [st for st in ob.STAGES if st.opener == "TKI" and st.first]
    assert any(st.label == "TKI 3, Fonzie" for st in tki)
    assert any(st.mirrored for st in tki)
    # continuations are linked by what a stage leaves
    assert sum(1 for st in ob.STAGES if st.nxt) > 50
    # the TSD's T must twist in: TKI's T slot clears two rows
    fon = next(st for st in tki if st.label == "TKI 3, Fonzie" and not st.mirrored)
    assert list(fon.spin.values()) == [2]


def test_a_field_fits_a_stage_with_its_rows_cleared():
    fon = next(st for st in ob.STAGES if st.label == "TKI 3, Fonzie" and not st.mirrored)
    full = fon.fixed
    for _, m in fon.slots:
        full |= m
    assert fon.match(0)[1] == []                             # empty: nothing placed
    got = fon.match(ob.leftovers(fon.fixed, fon.slots))      # after the TSD: everything placed
    assert got is not None and not got[2]
    some = fon.slots[0][1]
    assert fon.match(some) is not None
    assert fon.match(some | (1 << 99)) is None               # a cell outside the stage


def test_book_follows_an_opener_with_the_t_spin():
    """Solo games on the book alone: each builds a named opener for the whole first bag and the T-spins it
    plans are real T-spins."""
    spins = 0
    for seed in range(6):
        m = Match(kinds=["tetris"], seed=500 + seed)
        book = ob.Book(rng=np.random.default_rng(seed))
        placed = 0
        for k in range(14):
            i = m.advance()
            o = m.observe(i)
            pl = book.plan(o)
            if pl is None or not pl.moves:
                break
            _, lines, spin, *_ = simulate(o, pl.moves[0])
            spins += bool(lines and spin == TS_FULL)
            m.apply_tmove(i, pl.moves[0])
            placed += 1
        assert placed >= 7
    assert spins >= 4


def test_a_chosen_opener_is_followed_and_shown():
    ai = TetrisSearchAI("strong", seed=1)
    ai.set_opener("TKI")
    m = Match(kinds=["tetris"], seed=900 + 1)
    names = []
    for _ in range(7):
        i = m.advance()
        d = ai.decide(m.observe(i), 300)
        if d.extra.get("book"):
            names.append(d.extra["opener_name"])
            assert d.extra["fast"] and d.extra["target"] and d.plan[0] == d.move
        m.apply_tmove(i, d.move)
    assert names and set(names) == {"TKI"}
    ai.set_opener(ob.NONE)
    m = Match(kinds=["tetris"], seed=5)
    i = m.advance()
    assert not ai.decide(m.observe(i), 300).extra.get("book")


def test_levels_use_the_book_as_set():
    assert not TetrisSearchAI("normal").follow.on
    assert TetrisSearchAI("strong").follow.mode == "suited"
    assert TetrisSearchAI("openers").follow.mode == "always"
    pc = TetrisSearchAI("pc").follow
    assert pc.book.names == {"PCO"}
    a = TetrisSearchAI("normal")
    a.set_opener("DT Cannon")
    assert a.follow.mode == "always" and a.follow.book.prefer == "DT Cannon"


def test_seat_opener_setting_reaches_the_ai_and_the_hints(tmp_path):
    from chainbot.settings import Settings
    from chainbot.session import GameSession
    st = Settings(path=tmp_path / "s.json")
    st.d.update(p1="tsearch:strong", p1_game="tetris", p2="none", p2_game="tetris", p1_opener="TKI",
                save_replays=False)
    s = GameSession(st)
    f = s.ctrl[0].agent.follow
    assert f.mode == "always" and f.book.prefer == "TKI"
    s.set_opener(0, ob.NONE)
    assert not s.ctrl[0].agent.follow.on
    s.close()
    st.d.update(p1="human", p2="tsearch:normal", p1_opener="DT Cannon", hints=True)
    s = GameSession(st)
    assert s._hint_source().follow.book.prefer == "DT Cannon"
    s.close()
