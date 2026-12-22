"""Training options of the neural bots. Kept apart from the trainers so that the app can explain them without
loading PyTorch (over a second and 470 MB)."""
from .facts import TRAIN_FUTURES

# Training partners that attack early and often (see train.TRAIN_PRESETS)
HARASSERS = ("rush", "rush3", "aggressive")

# Puyo bots
DEFAULT_OPTS = dict(
    parallel=64, games_per_cycle=64, batch=128, reuse=4.0, lr=1e-3, weight_decay=1e-4,
    # gating: paired games (same pieces, sides swapped) in chunks of eval_games, decided by a
    # sequential test of "candidate scores sprt_p1" against "equal strength" (error rates
    # sprt_alpha / sprt_beta). Undecided after eval_max_games: promote if the score >= gate.
    # gate <= 0 always promotes after one chunk.
    buffer=200_000, eval_every=4, eval_games=64, eval_max_games=256, gate=0.55,
    sprt_p1=0.60, sprt_alpha=0.05, sprt_beta=0.10, preset_games=32,
    # opponents: mirror share, harasser share; the rest is the past versions and search presets,
    # each picked more often the more it beats the bot (prioritised fictitious self-play)
    mirror_frac=0.35, harass_frac=0.20,
    pretrain_epochs=8, pretrain_max_steps=6000, bootstrap_games=600, bootstrap_preset="auto",
    bootstrap_scale=1.0, max_frames=60 * 60 * 8, device="auto",
    eps=0.01, tau_early=1.0, tau_late=0.3, early_moves=10, tau_target=1.0,
    two_ply=True, top_k=3, teacher_frac=0.2, checkpoint_every=2,
    # deep search for targets: share of learner positions searched, candidates per position, sampled
    # futures per candidate, moves played out beyond the candidate; policy weight of the others
    search_frac=0.3, search_width=6, search_futures=2, search_depth=3, cheap_policy_weight=0.3,
    # feature set 2: sampled futures of the fact search; value targets: lambda-returns (1 = results only)
    fact_futures=TRAIN_FUTURES, td_lambda=0.95, teacher_until=1300.0, fire_policy_weight=2.0,
    # bootstrap games of the teacher against a mix of opponents (feature set 2), so its examples
    # include defending against quick attacks and answering bigger chains
    bootstrap_mix=(("planner", 0.4), ("strong", 0.15), ("hard", 0.1), ("easy", 0.1), ("rush", 0.1),
                   ("rush3", 0.1), ("aggressive", 0.05), ("tsearch:hard", 0.06), ("tsearch:strong", 0.04)),
    # share of self-play games against Tetris search AIs (falling blocks: fast, many small attacks), so the
    # bot learns the defence against them (setting "tetris_opponents")
    tetris_frac=0.1,
)

# Tetris bots: settings of the bot, options of the trainer
TETRIS_DEFAULTS = dict(teacher="strong", pvt_share=0.25, openers=False)   # openers: see TNeuralAgent.follow

TETRIS_OPTS = dict(
    games_per_cycle=32, bootstrap_games=320, batch=64, lr=1e-3, weight_decay=1e-4, buffer=60_000,
    pretrain_epochs=6, pretrain_max_steps=5000, reuse=3.0, eval_every=3, eval_games=48, eval_max_games=192,
    gate=0.55, sprt_p1=0.60, sprt_alpha=0.05, sprt_beta=0.10, preset_games=24, mirror_frac=0.35,
    teacher_frac=0.25, tau_play=0.6, tau_target=0.5, device="auto", max_frames=60 * 60 * 6,
)
