"""Timing: measured on Puyo Puyo Tetris 2 footage, with Puyo Puyo Tsu's frame tables for split falls
and garbage."""
import numpy as np

from chainbot.engine import Match, PH_FALL, PH_SETTLE, PH_POP, PH_DROP, PH_GARBAGE, PH_SPAWN
from chainbot.rules import (Timing, TIMING_MODEL, FREE_FALL, GARBAGE_FALL, free_fall_frames, garbage_fall_frames,
                            garbage_fall_cells, free_fall_cells, W)


def test_defaults_match_the_measurements():
    t = Timing()
    assert (t.fall_interval, t.soft_drop_interval, t.lock_delay) == (16, 2, 32)
    assert 12 * t.fall_interval == 192 and 16 * t.soft_drop_interval == 32
    assert [free_fall_frames(n) for n in (1, 4, 7, 12)] == [10, 22, 31, 41]
    assert [garbage_fall_frames(c, 1) for c in range(W)] == [16, 16, 17, 15, 17, 15]
    assert [garbage_fall_frames(c, 12) for c in range(W)] == [53, 52, 56, 49, 55, 51]
    assert all(np.all(np.diff(row) > 0) for row in GARBAGE_FALL) and np.all(np.diff(FREE_FALL) > 0)
    # a pair lands -> 24 frames -> a pop can start; with no pop the next pair follows 4 frames later
    assert t.settle_frames(0) == 24 and t.settle_frames(0) + t.next_delay == 28
    assert t.settle_frames(3) == 2 + 19 + 24 and t.split_fall_frames(3) == 2 + 19     # splits follow the table
    # one chain link: 47-frame pop, 2 frames per row of fall, 31 frames after landing (measured 78 + 2 * rows)
    assert t.pop == 47 and t.drop_fall_frames(5) == 10 and t.drop_frames(5) == 10 + 31
    assert [t.link_frames(n) for n in (2, 3, 4, 5)] == [82, 84, 86, 88]
    assert t.drop_frames(0) == 31                                        # the pause follows every pop
    assert t.garbage_frames([(0, 3), (2, 3)]) == 29                      # garbage follows the table
    assert Timing(garbage_speed=1.3).garbage_frames([(0, 3), (2, 3)]) == round(29 / 1.3)


def test_tsu_preset_keeps_the_original_pace():
    t = Timing.tsu()
    assert (t.pop, t.bounce, t.next_delay, t.land_wait, t.split_speed, t.garbage_speed) == (50, 16, 12, 0, 1.0, 1.0)
    assert t.settle_frames(0) == 16 and t.settle_frames(3) == 2 + 19 + 16
    assert t.drop_frames(5) == free_fall_frames(5) and t.link_frames(2) == 50 + 15


def test_bots_judge_time_by_the_match_pace():
    """Observations carry the match's link and placement lengths; the AIs count the opponent's
    placements during a chain from them, so changing the timing changes their judgement."""
    from chainbot.ai.search import resolve_turns, pace
    fast, slow = Match(timing=Timing.tsu(), seed=1), Match(seed=1)
    for m in (fast, slow):
        m.advance()
    of, os_ = fast.observe(0), slow.observe(0)
    assert pace(of) == (Timing.tsu().link_frames(), Timing.tsu().move_frames())
    assert pace(os_) == (82, Timing().move_frames()) and 40 <= Timing().move_frames() <= 60
    assert resolve_turns(os_, 7) > resolve_turns(of, 7) >= 7           # longer links: more time to answer

    class Bare:                                                         # observations without the pace
        pass
    assert pace(Bare()) == pace(os_)


def test_fall_curves_invert_the_tables():
    for c in range(W):
        for n in (1, 3, 7, 13):
            assert abs(garbage_fall_cells(c, garbage_fall_frames(c, n)) - n) < 1e-9
        xs = [garbage_fall_cells(c, f) for f in range(0, 70)]
        assert all(b >= a for a, b in zip(xs, xs[1:]))                            # never moves back up
        assert garbage_fall_cells(c, 4) < 4 / GARBAGE_FALL[c][1]                  # accelerates from rest
    for n in (1, 3, 7, 13):
        assert abs(free_fall_cells(free_fall_frames(n)) - n) < 1e-9


def test_old_saved_timing_is_replaced_but_new_saves_round_trip():
    old = {"fall_interval": 24, "lock_delay": 30, "pop": 50, "ai_input_interval": 5}
    t = Timing.from_dict(old)
    assert t.fall_interval == 16 and t.lock_delay == 32 and t.ai_input_interval == 5
    mine = Timing(fall_interval=8, pop=40)
    again = Timing.from_dict(mine.to_dict())
    assert again == mine and again.model == TIMING_MODEL
    assert Timing(use_tables=False).drop_frames(3) == 10 + 2 * 3
    # saves from the Tsu-based models keep what the settings dialog sets and take the measured rest
    for model in ("tsu-1", "tsu-2", "tsu-3"):
        prev = Timing.from_dict({"fall_interval": 24, "lock_delay": 30, "ai_input_interval": 4, "pop": 25,
                                 "bounce": 16, "next_delay": 12, "split_speed": 2.0, "garbage_speed": 1.3,
                                 "model": model})
        assert (prev.fall_interval, prev.lock_delay, prev.ai_input_interval) == (24, 30, 4)
        assert prev == Timing(fall_interval=24, lock_delay=30, ai_input_interval=4)


def run_until(m, cond, down=False, limit=3000):
    p = m.players[0]
    for _ in range(limit):
        if cond(p):
            return
        p.inp.down = down and p.phase == PH_FALL
        m.tick()
    raise AssertionError(f"condition not reached; phase {p.phase}")


def test_engine_uses_the_tables():
    m = Match(seed=3, n_players=1)
    p = m.players[0]
    run_until(m, lambda p: p.phase == PH_FALL)
    y0 = p.piece.y
    for _ in range(16):
        m.tick()
    assert p.piece.y == y0 - 1                       # one row every 16 frames
    # a vertical pair landing on the floor: no split, only the bounce
    p.piece.x, p.piece.rot = 0, 0
    run_until(m, lambda p: p.phase != PH_FALL, down=True)
    assert p.phase == PH_SETTLE and p.phase_end - p.phase_start == 24
    run_until(m, lambda p: p.phase != PH_SETTLE)
    assert p.phase == PH_SPAWN and p.phase_end - p.phase_start == 4


def test_garbage_and_drop_durations_follow_the_tables():
    m = Match(seed=3, n_players=1)
    p = m.players[0]
    run_until(m, lambda p: p.phase == PH_FALL)
    p.pending = 6
    p.piece.x, p.piece.rot = 5, 0
    run_until(m, lambda p: p.phase not in (PH_FALL, PH_SETTLE), down=True)
    assert p.phase == PH_GARBAGE
    falls = [(x, int(p.fall[x].max())) for x in range(W) if p.fall[x].any()]
    slowest = max(garbage_fall_frames(c, n) for c, n in falls)
    assert len(falls) == W and p.phase_end - p.phase_start == round(slowest / m.timing.garbage_speed)
    assert falls[0][1] == 13                          # an empty column: from above the field to the floor

    m = Match(seed=5, n_players=1)
    p = m.players[0]
    run_until(m, lambda p: p.phase == PH_FALL)
    a = p.piece.ca
    p.piece.cc = a % 4 + 1                            # the partner must not pop with the axis
    other = next(k for k in (1, 2, 3, 4) if k not in (p.piece.ca, p.piece.cc))
    p.board[0, 0:3] = a                               # the axis completes four; three blobs above it
    p.board[1, 0:3] = other
    p.piece.x, p.piece.rot = 0, 0                     # axis lands on the three, partner on top of it
    run_until(m, lambda p: p.phase == PH_POP, down=True)
    assert p.phase_end - p.phase_start == 47
    run_until(m, lambda p: p.phase == PH_DROP)
    assert p.phase_end - p.phase_start == 2 * 4 + 31            # the partner drops four rows, then the pause

# ----------------------------------------------------------------------------- no animations
def instant_match(**kw):
    from chainbot.tetris.rules import TetrisTiming
    return Match(timing=Timing().without_animations(), ttiming=TetrisTiming().without_animations(), **kw)


def test_without_animations_a_whole_chain_resolves_in_the_frame_of_the_lock():
    """Same score, garbage and field as at the normal pace; the next pair is there at once."""
    done = []
    for m in (Match(seed=5), instant_match(seed=5)):
        p, q = m.players
        run_until(m, lambda p: p.phase == PH_FALL)
        a = p.piece.ca
        c = next(k for k in (1, 2, 3, 4) if k not in (a, p.piece.cc))
        p.piece.cc = c
        # the axis completes four a; the three c on top of them then fall next to one more c: a 2-chain
        p.board[0, 0:3] = a
        p.board[1, 0] = p.board[1, 1] = c
        p.board[2, 0] = c
        p.piece.x, p.piece.rot = 0, 0
        run_until(m, lambda p: p.moves == 1, down=True)
        locked = m.frame
        run_until(m, lambda p: p.phase == PH_FALL)
        done.append((m.frame - locked, p.chains, p.score, p.sent, q.pending + q.incoming, p.board.tolist(), p.pair_idx))
    slow, fast = done
    assert slow[1] == [2] and slow[1:] == fast[1:]
    assert fast[0] == 0 and slow[0] > 2 * 82


def test_without_animations_lines_clear_and_garbage_lands_at_once():
    from chainbot.tetris import core as tc
    from chainbot.tetris.rules import W as TW
    m = instant_match(seed=3, kinds=("tetris", "puyo"))
    t, p = m.players
    m.tick()
    assert t.phase == PH_FALL and p.phase == PH_FALL
    t.receive(2, 1, ready=True)
    t.board[0] = (1 << TW) - 1 - (1 << 4)                  # one column short of a line
    t.piece.type, t.piece.rot, t.piece.x = 0, 0, t.piece.x
    t.inp.hard = True
    m.tick()
    t.inp.clear()
    assert t.moves == 1 and t.phase == PH_FALL and t.piece is not None        # the next piece is in play
    assert t.received == 2 and int(t.board[0]) not in (0, (1 << TW) - 1)      # the garbage rose with it
    p.pending = 6
    p.piece.x, p.piece.rot = 5, 0
    for _ in range(60):
        p.inp.down = p.moves == 0
        m.tick()
    assert p.moves == 1 and p.phase == PH_FALL and p.pending == 0 and int((p.board == 6).sum()) == 6


def test_without_animations_every_ai_plays_on():
    """The faster pace reaches the AIs through the observation; no level may stumble over it."""
    from chainbot.ai.search import SearchAI
    from chainbot.engine import play_headless
    from chainbot.tetris.rules import TetrisTiming
    from chainbot.tetris.search import TetrisSearchAI
    kw = dict(timing=Timing().without_animations(), ttiming=TetrisTiming().without_animations(), seed=11, max_frames=1200)
    for a, b, kinds in ((SearchAI("normal"), SearchAI("hard"), ("puyo", "puyo")),
                        (TetrisSearchAI("normal"), SearchAI("hard"), ("tetris", "puyo")),
                        (TetrisSearchAI("normal"), TetrisSearchAI("normal"), ("tetris", "tetris"))):
        m = play_headless([a, b], kinds=kinds, **kw)
        assert min(p.moves for p in m.players) > 5


def test_the_normal_pace_is_untouched_and_the_setting_is_off_by_default(tmp_path):
    from chainbot.settings import Settings
    s = Settings(tmp_path / "s.json")
    assert s["no_animations"] is False and [t.instant for t in s.game_timing()] == [False, False]
    s["no_animations"] = True
    t, tt = s.game_timing()
    assert (t.settle_frames(5), t.pop, t.drop_frames(5), t.garbage_frames([(0, 9)]), t.next_delay) == (0, 0, 0, 0, 0)
    assert (tt.are, tt.clear_frames(4), tt.clear_frames(1, True), tt.attack_travel) == (0, 0, 0, 0)
    assert (t.fall_interval, t.lock_delay, tt.gravity) == (16, 32, 36.0)          # pieces fall as before
    assert t.link_frames() == 1                                                    # 0 would read as "not known"
    assert s.timing() == Timing()                                                  # what is saved keeps its animations
