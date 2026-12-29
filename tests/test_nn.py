"""Neural bots: legal moves, fallback, a short training run, checkpoints, versions, export/import."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chainbot.ai import search  # noqa: E402
from chainbot.ai.base import legal_list  # noqa: E402
from chainbot.engine import Match, play_headless  # noqa: E402
from chainbot.ai.search import SearchAI  # noqa: E402
from chainbot.nn.agent import NeuralAgent  # noqa: E402
from chainbot.nn.features import Featurizer, S  # noqa: E402
from chainbot.nn.model import make_net, infer  # noqa: E402
from chainbot.nn.store import BotStore  # noqa: E402
from chainbot.nn.train import Trainer, Buffer, rows_from, make_row, one_hot  # noqa: E402
from chainbot.replay import Recorder, load_replay, replay_samples, list_replays  # noqa: E402
from chainbot.paths import replays_dir  # noqa: E402
from test_ai import positions  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_torch_thread")
TINY = dict(channels=16, blocks=2, feat=1)          # feature set 1: the network's own lookahead
TINY2 = dict(channels=16, blocks=2, feat=2)         # feature set 2: search facts
FAST = dict(parallel=8, games_per_cycle=8, batch=16, eval_every=1, eval_games=6, preset_games=2,
            bootstrap_games=4, pretrain_max_steps=20, device="cpu", gate=0.0, reuse=1.0)


@pytest.fixture(scope="module", autouse=True)
def _warm():
    search.warmup()


@pytest.mark.parametrize("mode", ["fast", "balanced", "strong"])
def test_neural_agent_returns_legal_moves(mode):
    net = make_net(TINY)
    agent = NeuralAgent(net, torch.device("cpu"), mode=mode, seed=1)
    for obs in positions(30, seed=11):
        d = agent.decide(obs)
        assert d.intent != "fallback", d.note
        assert d.move in legal_list(obs.board, obs.pairs[0])
        assert d.win is not None and 0.0 <= d.win <= 1.0
        assert d.confidence is not None and 0.0 <= d.confidence <= 1.0
    for obs in positions(8, seed=12):                 # hint mode: deeper session
        s = agent.start(obs, deep=True)
        while s.step():
            pass
        assert s.best().move in legal_list(obs.board, obs.pairs[0])


def test_neural_agent_plays_a_whole_game_and_solo():
    agent = NeuralAgent(make_net(TINY), torch.device("cpu"), mode="balanced")
    m = play_headless([agent, SearchAI("beginner", seed=1)], seed=4)
    assert m.over and m.players[0].moves > 0
    m = play_headless([agent], seed=4, max_frames=60 * 60)
    assert m.players[0].moves > 0


def test_broken_network_falls_back_gracefully(tmp_path):
    class Exploding(torch.nn.Module):
        def forward(self, *a):
            raise RuntimeError("network unavailable")

    agent = NeuralAgent(Exploding(), torch.device("cpu"))
    for obs in positions(5, seed=13):
        d = agent.decide(obs)
        assert d.intent == "fallback" and d.move in legal_list(obs.board, obs.pairs[0])
    # a bot whose checkpoint is missing or corrupt is replaced by a search AI stand-in
    store = BotStore(tmp_path)
    meta = store.create("Ghost", TINY)
    store.version_path(meta["id"], 1).write_bytes(b"not a checkpoint")
    stand_in = store.load_agent(meta["id"], device="cpu")
    assert stand_in.kind == "search" and "stand-in" in stand_in.name
    obs = positions(1, seed=14)[0]
    assert stand_in.decide(obs).move in legal_list(obs.board, obs.pairs[0])


def test_features_and_afterstates_are_consistent():
    fz = Featurizer()
    net = make_net(TINY).eval()
    for obs in positions(10, seed=15):
        st = fz.state(obs)
        b, o, p, s = fz.arrays(st)
        assert b.shape == (6, 13) and p.shape == (3, 2) and s.shape == (S,)
        e = fz.expand(st)
        assert set(e.moves.tolist()) == set(legal_list(obs.board, obs.pairs[0]))
        assert e.boards.shape == (len(e.moves), 6, 13) and e.scal.shape == (len(e.moves), S)
        child = fz.child(st, e, 0)
        assert child.pairs[0] == st.pairs[1] and child.pairs[2] == (0, 0)
        lg, vl, _ = infer(net, torch.device("cpu"), b[None], o[None], p[None], s[None])
        assert lg.shape == (1, 22) and -1.0 <= vl[0] <= 1.0


def test_lookahead_drops_ready_garbage_as_the_rules_say():
    from chainbot.rules import SPAWN_X, SPAWN_Y
    fz = Featurizer(seed=1)
    popped = 0
    for fever in (False, True):
        for obs in positions(10, seed=21):
            obs.pending_ready = 9
            obs.pending = 9
            obs.fever = fever
            st = fz.state(obs)
            e = fz.expand(st)
            for j in range(len(e.moves)):
                if e.dead[j]:
                    continue
                child = fz.child(st, e, j)
                before = int((e.boards[j] == 6).sum())
                after = int((child.board == 6).sum())
                left = max(0, 9 - int(e.gen[j]))          # what the move's chain does not offset
                if e.chain[j] == 0 or not fever:
                    assert child.dropped == left and child.ready == 0 and child.pending == 0
                    assert before + min(1, left) <= after <= before + left or child.dead
                    assert child.dead == bool(child.board[SPAWN_X, SPAWN_Y] != 0)
                else:
                    popped += 1
                    assert child.dropped == 0 and after == before   # Fever: popping holds it back
                    assert child.ready == left
    assert popped > 0
    # a whole row lands exactly (no sampled columns): heights grow by one everywhere
    obs = positions(1, seed=22)[0]
    obs.pending_ready = obs.pending = 6
    st = fz.state(obs)
    e = fz.expand(st)
    j = next(j for j in range(len(e.moves)) if e.chain[j] == 0 and not e.dead[j])
    c = fz.child(st, e, j)
    h0 = (e.boards[j] != 0).sum(axis=1)
    h1 = (c.board != 0).sum(axis=1)
    room = h0 < e.boards[j].shape[1]
    assert (h1[room] == h0[room] + 1).all() and (h1[~room] == h0[~room]).all()


def test_deep_search_values_and_targets(tmp_path):
    from chainbot.nn.lookahead import rollout_q, backup
    assert backup([0.2]) == 0.2 and backup([0.0, -1.0]) < 0.0
    fz = Featurizer(seed=2)
    net = make_net(TINY).eval()
    rng = np.random.default_rng(0)
    obs_list = positions(6, seed=23)
    roots = []
    for obs in obs_list:
        st = fz.state(obs)
        e = fz.expand(st)
        q1 = np.zeros(len(e.moves))
        roots.append((st, e, q1, [j for j in range(len(e.moves)) if not e.dead[j]][:4]))
    qs = rollout_q(net, torch.device("cpu"), fz, roots, futures=2, depth=3, rng=rng)
    for (st, e, q1, slots), qd in zip(roots, qs):
        assert sorted(qd) == sorted(slots) and all(-1.0 <= v <= 1.0 for v in qd.values())
    # every learner position searched deeply: full policy weight, legal moves
    store = BotStore(tmp_path)
    bot = store.create("Deep", TINY)["id"]
    tr = Trainer(tmp_path, bot, dict(FAST, search_frac=1.0))
    out = tr.batch_decide(tr.net, obs_list, explore=True, learn=True)
    for obs, (mv, row) in zip(obs_list, out):
        assert mv in legal_list(obs.board, obs.pairs[0]) and row["wp"] == 1.0
        assert abs(row["pi"].sum() - 1.0) < 1e-5 and row["pi"][~row["mask"]].sum() == 0
    assert tr.search_stat[1] == len(obs_list)
    tr.o["search_frac"] = 0.0001
    out = tr.batch_decide(tr.net, obs_list, explore=False, learn=True)
    assert all(row["wp"] == tr.o["cheap_policy_weight"] for _, row in out)
    tr.pool.shutdown(wait=False)


def test_sequential_gate_and_opponent_priorities():
    from types import SimpleNamespace
    from chainbot.nn.train import DEFAULT_OPTS, TRAIN_PRESETS, HARASSERS, sprt
    from chainbot.tetris.train import DEFAULT_OPTS as TETRIS_OPTS
    assert sprt([0.5] * 20, TETRIS_OPTS) is None                  # undecided
    assert sprt([1.0, 1.0, 0.0] * 40, DEFAULT_OPTS) is True        # 67%: clearly better
    assert sprt([1.0, 0.0] * 60, DEFAULT_OPTS) is False            # 50%: not better
    assert sprt([1.0, 1.0, 1.0, 0.0, 0.0] * 4, DEFAULT_OPTS) is None   # 60% over 20 games: not yet sure
    # opponents the bot loses to are sampled more
    tr = SimpleNamespace(opp_stats={"easy": 0.95, "rush": 0.2})
    assert Trainer._opp_weight(tr, "rush") > 5 * Trainer._opp_weight(tr, "easy")
    assert Trainer._opp_weight(tr, "new") > Trainer._opp_weight(tr, "easy")
    assert set(HARASSERS) >= set(TRAIN_PRESETS) - {"planner"}
    assert TRAIN_PRESETS["planner"].verify and TRAIN_PRESETS["planner"].depth == 6
    m = play_headless([SearchAI(TRAIN_PRESETS["rush"], seed=1), SearchAI("beginner", seed=2)], seed=5,
                      max_frames=60 * 60 * 2)
    assert m.players[0].max_chain >= 1


def test_buffer_ring_and_roundtrip(tmp_path):
    buf = Buffer(10)
    rng = np.random.default_rng(0)

    fz = Featurizer()
    st = fz.state(positions(1, seed=20)[0])
    e = fz.expand(st)

    def rows(k, z):
        out = []
        for i in range(k):
            r = make_row(fz.arrays(st), e, one_hot(int(e.moves[0])), int(e.moves[0]), i)
            r["z"] = z
            out.append(r)
        return rows_from(out)
    buf.add(rows(6, 1.0))
    buf.add(rows(7, -1.0))
    assert buf.n == 10
    assert (buf.a["z"] == -1.0).sum() == 7
    assert buf.a["mask"][0].sum() == len(e.moves) and (buf.a["ab"][0][e.moves[0]] == e.boards[0]).all()
    buf.save(tmp_path / "b.npz")
    other = Buffer(10)
    assert other.load(tmp_path / "b.npz") and other.n == 10
    assert sorted(other.a["z"].tolist()) == sorted(buf.a["z"].tolist())
    assert len(buf.sample(5, rng)["z"]) == 5


def test_short_training_run_completes_and_checkpoints(tmp_path):
    store = BotStore(tmp_path)
    meta = store.create("Tiny", TINY, settings=dict(budget_games=16, learn_user=False))
    bot = meta["id"]
    assert meta["best"] == 1 and store.version_path(bot, 1).exists()
    Trainer(tmp_path, bot, FAST).run()
    meta = store.load_meta(bot)
    prog = store.read_progress(bot)
    assert prog["status"] == "idle" and prog["stage"] == "finished"
    assert meta["games"] >= 16 and meta["steps"] > 0
    assert meta["best"] >= 2 and len(meta["versions"]) >= 2          # gate=0: the candidate is promoted
    assert (store.path(bot) / "train_state.pt").exists()
    assert (store.path(bot) / "buffer.npz").exists()
    rows = store.read_metrics(bot)
    assert rows and all("loss_p" in r and "games" in r for r in rows)
    assert any(r.get("opp") for r in rows)                            # opponent results are tracked
    assert np.isfinite(rows[-1]["loss_p"]) and np.isfinite(rows[-1]["loss_v"])

    # checkpoints load back to exactly the same network
    net_a, _, v = store.load_net(bot)
    net_b, _, _ = store.load_net(bot, v)
    obs = positions(1, seed=16)[0]
    fz = Featurizer()
    b, o, p, s = fz.arrays(fz.state(obs))
    la, va, _ = infer(net_a, torch.device("cpu"), b[None], o[None], p[None], s[None])
    lb, vb, _ = infer(net_b, torch.device("cpu"), b[None], o[None], p[None], s[None])
    assert np.allclose(la, lb) and np.allclose(va, vb)
    old, _, _ = store.load_net(bot, 1)
    lo, _, _ = infer(old, torch.device("cpu"), b[None], o[None], p[None], s[None])
    assert not np.allclose(la, lo)                                    # training changed the weights

    # a second run resumes from the saved candidate and keeps counting
    games = meta["games"]
    tr = Trainer(tmp_path, bot, FAST)
    assert tr.buf.n > 0                                               # replay buffer restored
    tr.run()
    assert store.load_meta(bot)["games"] >= games + 16


def test_stop_request_checkpoints_and_resume_keeps_budget(tmp_path):
    import threading
    store = BotStore(tmp_path)
    bot = store.create("Stopper", TINY, settings=dict(budget_games=64, learn_user=False, learn_search=False))["id"]
    stop = threading.Event()
    pause = threading.Event()
    tr = Trainer(tmp_path, bot, FAST, pause, stop)
    orig = tr.train_cycle

    def cycle(n):
        orig(n)
        stop.set()                      # ask to stop after the first cycle
    tr.train_cycle = cycle
    tr.run()
    prog = store.read_progress(bot)
    assert prog["status"] == "stopped"
    assert 0 < prog["run_games"] < 64
    tr2 = Trainer(tmp_path, bot, FAST)
    assert tr2.c["budget"] == 64 - prog["run_games"]                  # continues the remaining budget


def test_rollback_reset_and_agent_loading(tmp_path):
    store = BotStore(tmp_path)
    bot = store.create("Roller", TINY)["id"]
    net = make_net(TINY)
    v2 = store.save_version(bot, net.state_dict(), note="second", rating=700.0)
    assert store.load_meta(bot)["best"] == v2 == 2
    agent = store.load_agent(bot, device="cpu")
    assert agent.kind == "neural" and agent.version == 2
    store.rollback(bot, 1)
    meta = store.load_meta(bot)
    assert meta["best"] == 1 and len(meta["versions"]) == 2
    assert store.load_agent(bot, device="cpu").version == 1
    with pytest.raises(FileNotFoundError):
        store.rollback(bot, 9)
    store.append_metric(bot, dict(games=1))
    store.reset(bot)
    meta = store.load_meta(bot)
    assert meta["best"] == 3 and meta["games"] == 0 and store.read_metrics(bot) == []
    from chainbot.nn.model import FEAT
    assert meta["arch"]["feat"] == FEAT and store.load_agent(bot, device="cpu").feat == FEAT   # reset upgrades
    store.rollback(bot, 1)
    assert store.load_meta(bot)["arch"]["feat"] == 1                  # the old version's own layout
    Trainer(tmp_path, bot, FAST).pool.shutdown(wait=False)             # and training can load it
    store.rollback(bot, 3)
    store.record_user_game(bot, bot_won=True)
    store.record_user_game(bot, bot_won=False)
    assert store.load_meta(bot)["vs_user"] == dict(w=1, l=1)
    store.rename(bot, "Renamed")
    assert [m["name"] for m in store.list()] == ["Renamed"]


def test_export_import_roundtrip(tmp_path):
    store = BotStore(tmp_path / "a")
    bot = store.create("Traveller", TINY)["id"]
    store.save_version(bot, make_net(TINY).state_dict(), note="v2")
    z = tmp_path / "bot.zip"
    store.export(bot, z)
    other = BotStore(tmp_path / "b")
    meta = other.import_(z)
    assert meta["name"] == "Traveller" and meta["best"] == 2 and len(meta["versions"]) == 2
    obs = positions(1, seed=17)[0]
    fz = Featurizer()
    b, o, p, s = fz.arrays(fz.state(obs))
    n1, _, _ = store.load_net(bot)
    n2, _, _ = other.load_net(meta["id"])
    l1, _, _ = infer(n1, torch.device("cpu"), b[None], o[None], p[None], s[None])
    l2, _, _ = infer(n2, torch.device("cpu"), b[None], o[None], p[None], s[None])
    assert np.allclose(l1, l2)
    again = store.import_(z)                         # importing next to the original gets a new id
    assert again["id"] != bot and len(store.list()) == 2
    bad = tmp_path / "bad.zip"
    import zipfile
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("readme.txt", "nope")
    with pytest.raises(ValueError):
        other.import_(bad)


def test_replays_record_and_feed_imitation(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAINBOT_DATA", str(tmp_path))
    m = Match(seed=3)
    info = [dict(kind="human", name="You"), dict(kind="search", name="Search AI")]
    rec = Recorder(m, info)
    agents = [SearchAI("easy", seed=1), SearchAI("beginner", seed=2)]
    while True:
        i = m.advance()
        if i is None:
            break
        obs = m.observe(i)
        d = agents[i].decide(obs)
        rec.add(i, obs, d.x, d.rot, d)
        m.apply_move(i, d.x, d.rot)
    rec.finish(m)
    path = rec.save(replays_dir(tmp_path))
    assert path is not None and list_replays(replays_dir(tmp_path)) == [path]
    data = load_replay(path)
    # the game can end while the last recorded placement is still falling: it is in the replay, but never locked
    n = [sum(mv["p"] == i for mv in data["moves"]) for i in (0, 1)]
    assert data["winner"] == m.winner and 0 <= sum(n) - m.players[0].moves - m.players[1].moves <= 1
    samples = list(replay_samples(data, kinds=("human",)))
    assert len(samples) == n[0]
    obs, mi, z, mn = samples[0]
    assert z in (1.0, -1.0, 0.0) and 0 <= mi < 22 and not obs.board.any()

    # a bot learns from those human moves
    store = BotStore(tmp_path)
    bot = store.create("Student", TINY, settings=dict(budget_games=8, learn_search=False, selfplay=False,
                                                       learn_user=True))["id"]
    tr = Trainer(tmp_path, bot, FAST)
    assert tr.load_user_data() == n[0] and tr.user.n == n[0]
    assert tr.load_user_data() == 0                    # files are only read once
    assert (tr.user.column("wp") == 1.0).all()         # the human's moves are copied

    # a game the human played against this bot: its own moves are judged by the result, not copied
    m2 = Match(seed=4)
    rec2 = Recorder(m2, [dict(kind="human", name="You"), dict(kind="neural", name="Student", bot_id=bot)])
    other = Recorder(Match(seed=5), [dict(kind="human", name="You"),
                                     dict(kind="neural", name="Someone else", bot_id="another-bot")])
    agents = [SearchAI("easy", seed=3), SearchAI("beginner", seed=4)]
    while True:
        i = m2.advance()
        if i is None:
            break
        obs = m2.observe(i)
        d = agents[i].decide(obs)
        rec2.add(i, obs, d.x, d.rot, d)
        other.add(i, obs, d.x, d.rot, d)
        m2.apply_move(i, d.x, d.rot)
    rec2.finish(m2)
    other.data.update(winner=m2.winner)
    rec2.save(replays_dir(tmp_path))
    other.save(replays_dir(tmp_path))
    assert len(list_replays(replays_dir(tmp_path))) == 3
    n_h = sum(1 for mv in rec2.data["moves"] if mv["p"] == 0)     # recorded moves (the last may not lock)
    n_b = sum(1 for mv in rec2.data["moves"] if mv["p"] == 1)
    before = tr.user.n
    got = tr.load_user_data()
    assert n_h * 2 + n_b - 4 <= got <= n_h * 2 + n_b    # another bot's moves are not used (a few hidden-row moves may be skipped)
    wp = tr.user.column("wp")[before:]
    wv = tr.user.column("wv")[before:]
    assert (wp == 0.0).sum() >= n_b - 2 and (wv[wp == 0.0] == 1.0).all()
    if tr.user.n >= 64:
        tr.run()
        assert store.load_meta(bot)["steps"] > 0


def test_a_replay_never_overwrites_another(tmp_path):
    """File names are time and seed: two games with the same seed can end in the same second."""
    recs = []
    for name in ("first", "second", "third"):
        m = Match(seed=7)
        rec = Recorder(m, [dict(kind="human", name=name), dict(kind="search", name="AI")])
        m.advance()
        rec.add(0, m.observe(0), 2, 0)
        recs.append(rec)
    paths = [rec.save(tmp_path) for rec in recs]
    assert len(set(paths)) == 3 and set(list_replays(tmp_path)) == set(paths)
    assert [load_replay(p)["players"][0]["name"] for p in paths] == ["first", "second", "third"]


def test_efficiency_term_penalises_wasted_blobs():
    from chainbot import core
    from chainbot.ai import search_core as sc
    from chainbot.rules import W
    hs = np.zeros(W, dtype=np.int32)
    scr = (np.empty(78, np.int16), np.empty((6, 13), np.int8), np.zeros((6, 13), np.int8),
           np.zeros((6, 13), np.int8), np.zeros(4, np.int32), np.zeros(sc.N_POT, np.int32))
    w0 = sc.default_weights()
    w0[24] = 0.0
    w1 = w0.copy()
    w1[24] = 100.0
    seen = 0
    for obs in positions(40, seed=31):
        b = np.ascontiguousarray(obs.board)
        core.get_heights(b, hs)
        sc.potential(b.copy(), hs, 4, 2, *scr)
        info, pot = scr[4], scr[5]
        waste = max(0, int(info[3]) - 4 * int(pot[1]))
        assert pot[1] == 0 or info[3] >= 4 * pot[1] - 4     # a chain pops at least ~4 per link
        v0 = sc.evaluate(b.copy(), hs, w0, 4, *scr)
        v1 = sc.evaluate(b.copy(), hs, w1, 4, *scr)
        assert abs((v0 - v1) - 100.0 * waste) < 1e-6
        seen += waste > 0
    assert seen > 0                                          # some potential chains are wasteful


def test_search_facts_describe_each_move():
    from chainbot.nn.facts import FactSearch, N_FACTS
    from chainbot.nn.features import scal_size
    for obs in positions(12, seed=32):
        fs = FactSearch(obs, futures=2, seed=1)
        steps = 1
        while fs.step():
            steps += 1
        f = fs.table()
        assert steps == 3 and fs.s.n_fut == 2                 # root, then one future per step
        legal = legal_list(obs.board, obs.pairs[0])
        assert f.shape == (22, N_FACTS) and np.isfinite(f).all()
        assert not f[[m for m in range(22) if m not in legal]].any()
        fired = fs.s.r_chain >= 1
        assert ((f[:, 0] > 0) == (fired & (fs.s.r_score >= 1))).all() or not fired.any()
        assert (f[fs.s.r_chain >= 2, 4] == 0).all()             # a move that fires a chain has no building line
        assert (f[legal, 13] > 0).all() or not obs.board.any()  # blobs on the board after the move
        fz = Featurizer(feat=3)
        e = fz.expand(fz.state(obs), f)
        assert e.scal.shape == (len(e.moves), scal_size(3)) and np.allclose(e.scal[:, S:], f[e.moves])
        # feature set 2 keeps its 21 facts
        f2 = FactSearch(obs, futures=1, seed=1, feat=2).run()
        assert f2.shape == (22, scal_size(2) - S)


def test_garbage_falls_on_the_searched_boards():
    """The beam search drops incoming garbage when it is due; a line it buries scores DEAD_VAL, and
    the fact search reports how often each move survives it."""
    from chainbot import core
    from chainbot.ai import search_core as sc
    from chainbot.ai.search import _Beam
    from chainbot.nn.facts import FactSearch
    from chainbot.rules import GARBAGE
    g = sc.garbage_schedule(ready=4, incoming=40, eta_frames=100, move_frames=45, max_drop=30)
    assert list(g[:4]) == [4, 0, 30, 6] and g.sum() == 40        # ready now, the rest after their chain
    b = core.new_board()
    b[:, :8] = GARBAGE                                          # 8 rows of garbage: nothing can pop
    pairs = np.array([[1, 2], [3, 4], [2, 3]], dtype=np.int8)
    calm, hit = _Beam(), _Beam()
    calm.run(b, pairs, 3, 8, sc.default_weights(), 4)
    burial = np.zeros(sc.MAX_DEPTH, dtype=np.int32)
    burial[0] = 30
    hit.run(b, pairs, 3, 8, sc.default_weights(), 4, burial)
    alive = calm.val > -1e17
    assert alive.any()
    assert (hit.val[alive & (hit.fire == 0)] <= sc.DEAD_VAL).all()   # 5 rows on a 9-row board bury it
    obs = positions(1, seed=35)[0]
    obs.incoming_final, obs.pending_ready, obs.pending = 72, 30, 72
    f = FactSearch(obs, futures=2, seed=1, feat=3).run()
    legal = legal_list(obs.board, obs.pairs[0])
    assert (f[legal, 21] == 1.0).all()                          # it lands after this move
    assert (f[legal, 22] < 0.5).all()                           # 12 rows of garbage leave little room
    assert ((f[legal, 23] >= 0) & (f[legal, 23] <= 1)).all()


def test_fact_bot_plays_and_trains(tmp_path):
    from chainbot.nn.model import FEAT
    from chainbot.nn.features import scal_size
    agent = NeuralAgent(make_net(TINY2), torch.device("cpu"), mode="fast", seed=3)
    assert agent.feat == 2
    for obs in positions(6, seed=33):
        d = agent.decide(obs, budget_ms=10_000)
        assert d.intent != "fallback", d.note
        assert d.move in legal_list(obs.board, obs.pairs[0]) and "search facts" in d.note
    store = BotStore(tmp_path)
    bot = store.create("Facts", dict(channels=16, blocks=2), settings=dict(budget_games=8, learn_user=False))
    assert bot["arch"]["feat"] == FEAT >= 3                     # new bots get search and survival facts
    tr = Trainer(tmp_path, bot["id"], dict(FAST, bootstrap_games=2, fact_futures=1))
    assert tr._teacher().preset.key == "planner"                # the planner corrects it early on
    tr.meta["rating"] = 2000.0
    assert tr._teacher() is None                                # ... and not once it has outgrown it
    tr.meta["rating"] = 0.0
    tr.run()
    assert tr.buf.n > 0 and tr.buf.a["ascal"].shape[2] == tr.ns == scal_size(FEAT)
    z = tr.buf.column("z")
    assert np.isfinite(z).all() and (np.abs(z) <= 1.0).all()
    # lambda-returns: values between the results, not only +-1
    assert ((np.abs(z) > 1e-6) & (np.abs(z) < 0.999)).any()
    assert store.load_agent(bot["id"], device="cpu").feat == FEAT
    # a feature set 1 buffer file is not mixed into a feature set 2 bot
    old = Buffer(10)
    fz = Featurizer()
    st = fz.state(positions(1, seed=34)[0])
    e = fz.expand(st)
    old.add(rows_from([make_row(fz.arrays(st), e, one_hot(int(e.moves[0])), int(e.moves[0]), 0)]))
    old.save(tmp_path / "old.npz")
    assert not Buffer(10, tr.ns).load(tmp_path / "old.npz")
