# Glossary

[Contents](README.md)

## Which file answers which question?

| Question | File |
|---|---|
| How do blobs fall and pop, what is a chain worth? | [core.py](../../chainbot/core.py), constants in [rules.py](../../chainbot/rules.py) |
| When does what happen in a match? | [engine.py](../../chainbot/engine.py) |
| What does an AI get to see? | [Match.observe](../../chainbot/engine.py#L549) |
| Which moves does the Puyo AI try? | [ai/search_core.py](../../chainbot/ai/search_core.py#L842) |
| How does it judge a field? | [_eval_bits](../../chainbot/ai/search_core.py#L631), the weights in [default_weights](../../chainbot/ai/search_core.py#L25) |
| How are fields stored as bits? | [ai/bits.py](../../chainbot/ai/bits.py), [tetris/bitcore.py](../../chainbot/tetris/bitcore.py) |
| When does the Puyo AI fire? | [_decide](../../chainbot/ai/search.py#L685) |
| What is a level or a style? | the presets in [ai/search.py](../../chainbot/ai/search.py#L162) and [tetris/search.py](../../chainbot/tetris/search.py#L180), the scale in [ai/levels.py](../../chainbot/ai/levels.py) |
| Which chain forms does it know? | [ai/forms.py](../../chainbot/ai/forms.py) |
| What can a personality change? | [ai/personality.py](../../chainbot/ai/personality.py), [tetris/tpersonality.py](../../chainbot/tetris/tpersonality.py) |
| What are the rules of Tetris? | [tetris/rules.py](../../chainbot/tetris/rules.py), [tetris/core.py](../../chainbot/tetris/core.py), [tetris/engine.py](../../chainbot/tetris/engine.py) |
| How does the Tetris AI judge a field? | [_eval_hs](../../chainbot/tetris/search_core.py#L156) (readable), [eval_cols](../../chainbot/tetris/bitcore.py#L433) (fast) |
| How does the Tetris AI decide? | [TSearchSession](../../chainbot/tetris/search.py#L395) |
| How are openers, 4-wide and perfect clears played? | [openbook.py](../../chainbot/tetris/openbook.py), [fourwide.py](../../chainbot/tetris/fourwide.py), [pcfind.py](../../chainbot/tetris/pcfind.py) |
| What does a neural bot see, and how does it choose? | [nn/features.py](../../chainbot/nn/features.py), [nn/facts.py](../../chainbot/nn/facts.py), [nn/model.py](../../chainbot/nn/model.py), [nn/agent.py](../../chainbot/nn/agent.py) |
| How does it learn? | [nn/train.py](../../chainbot/nn/train.py), for Tetris [tetris/train.py](../../chainbot/tetris/train.py) |
| How are bots stored and rated? | [nn/store.py](../../chainbot/nn/store.py), [fit_rating](../../chainbot/ai/levels.py#L141) |
| How does a game run in the window? | [session.py](../../chainbot/session.py), [ai/controller.py](../../chainbot/ai/controller.py), [ui/play.py](../../chainbot/ui/play.py) |
| How do I compare two AIs? | [tools/benchmark.py](../../tools/benchmark.py), [tools/compare_versions.py](../../tools/compare_versions.py) |
| How are weights tuned? | [tools/tune_puyo.py](../../tools/tune_puyo.py), [tools/tune_matches.py](../../tools/tune_matches.py) |
| How do I know that I have broken nothing? | [tests](../../tests), above all `test_rules.py`, `test_bitboards.py` and `test_tetris.py` |

## Terms

**4-wide.** A Tetris pattern: towers left and right, four free columns in the middle, and then a long combo.
[Lesson 17](17-openers-and-patterns.md)

**7-bag.** Tetris pieces come in shuffled bags that contain each of the seven once. [Lesson 13](13-tetris-rules.md)

**Afterstate.** The field after a move, before chance strikes. The neural bots judge afterstates, not moves.
[Lesson 21](21-neural-bots.md)

**All clear, perfect clear.** An empty field after a chain or a line clear. Both give a large bonus.
[Lesson 2](02-puyo-rules-as-numbers.md), [Lesson 13](13-tetris-rules.md)

**Anytime.** A computation that has a usable answer at any moment and improves it as long as there is time.
[Lesson 1](01-the-whole-program.md), [Lesson 25](25-from-decision-to-buttons.md)

**Answer.** The best chain the opponent can probably build and fire while ours is running.
[Lesson 10](10-when-to-fire.md)

**Back-to-back.** Two Tetrises or T-spin clears in a row with no ordinary clear between them. The second one gets a
bonus. [Lesson 13](13-tetris-rules.md)

**Beam search.** A breadth-first search that keeps only the best $k$ positions of every level. $k$ is the *width*.
[Lesson 6](06-beam-search.md)

**Bitboard.** A field as the bits of a few integers, so that one instruction works on many cells.
[Lesson 11](11-bitboards.md)

**Blob.** One Puyo. Two of them make a *pair*. [Lesson 2](02-puyo-rules-as-numbers.md)

**Cancelling.** An attack first removes garbage that is on its way to oneself. Only the rest goes to the opponent.
[Lesson 4](04-time-and-garbage.md)

**Chain, link.** Blobs pop, others fall, new groups pop. Each round is a link. [Lesson 2](02-puyo-rules-as-numbers.md)

**Coin trial.** At one kind of decision a coin chooses between two actions, and the results are compared.
[Lesson 10](10-when-to-fire.md)

**Combo.** In Tetris, clears with consecutive pieces. [Lesson 13](13-tetris-rules.md)

**CVaR.** The mean of the worst (or best) part of the outcomes. Personalities use it to avoid or seek risk.
[Lesson 20](20-styles-and-personalities.md)

**DAgger.** The student plays, the teacher says what would have been right in the positions that arise.
[Lesson 22](22-training.md)

**Dithering.** Mixing two whole-number settings at random, move by move, in order to get something in between.
[Lesson 19](19-difficulty.md)

**Elo, rating.** A scale on which a difference stands for a win probability. 191 points mean 75%.
[Lesson 5](05-measuring-strength.md)

**Evaluation.** The number that a search gives to a position it does not look beyond. [Lesson 8](08-judging-a-field.md),
[Lesson 15](15-tetris-evaluation.md)

**Facts.** Results of a small exact search that the neural bots get as input. [Lesson 21](21-neural-bots.md)

**Future.** One random continuation of the pairs or pieces that are not visible yet. [Lesson 9](09-the-unseen-pairs.md)

**Garbage, nuisance.** The blobs or rows that an attack drops on the opponent. [Lesson 4](04-time-and-garbage.md)

**Gate.** The match that a newly trained network has to win before it replaces the old one. [Lesson 22](22-training.md)

**Gauge.** Where the attacks of a Tetris player are stored in matches against Puyo. [Lesson 13](13-tetris-rules.md),
[Lesson 18](18-puyo-against-tetris.md)

**GTR.** A folded chain form at the edge of the field, popular among human players.
[Lesson 17](17-openers-and-patterns.md)

**Hidden row.** Row 13 in Puyo. It holds blobs, but they do not pop there. [Lesson 2](02-puyo-rules-as-numbers.md)

**Kernel.** A function compiled by Numba, without Python objects. [Lesson 3](03-the-rules-kernel.md)

**Kick.** When a piece cannot turn where it is, the rules try some neighbouring places. [Lesson 13](13-tetris-rules.md)

**λ-return.** A training target between the real result of the game and the network's own later estimates.
[Lesson 22](22-training.md)

**Observation.** Everything a player may know when it chooses. The only input of every AI.
[Lesson 1](01-the-whole-program.md)

**Opener.** A practised first pattern. [Lesson 17](17-openers-and-patterns.md)

**Opening book.** Openers as a list of places in which certain pieces go. [Lesson 17](17-openers-and-patterns.md)

**Preset.** The settings of a level or a style. [Lesson 16](16-tetris-search.md), [Lesson 19](19-difficulty.md)

**Potential.** The largest chain that one or two additional blobs would fire. [Lesson 7](07-chain-potential.md)

**Promise.** The chain that can be expected if one builds on, estimated from the futures.
[Lesson 10](10-when-to-fire.md)

**Seed.** The starting number of a random generator. The same seed gives the same game.
[Lesson 4](04-time-and-garbage.md)

**Self-play.** Training on games against oneself and earlier versions. [Lesson 22](22-training.md)

**Session.** The thinking about one move, in steps. [Lesson 1](01-the-whole-program.md),
[Lesson 25](25-from-decision-to-buttons.md)

**SPRT.** A test that stops as soon as the evidence is clear. [Lesson 5](05-measuring-strength.md)

**SPSA.** Tuning all settings at the same time with random nudges. [Lesson 23](23-tuning.md)

**Standard error.** The typical distance between a measured value and the truth. For win rates about $50/\sqrt n$
percentage points. [Lesson 5](05-measuring-strength.md)

**Stratified sampling.** Random samples that are distributed evenly over all cases. The first unseen pair is chosen this
way. [Lesson 9](09-the-unseen-pairs.md)

**Target points.** How many points of a chain make one garbage blob. 70 at the start, less in long matches.
[Lesson 2](02-puyo-rules-as-numbers.md)

**T-slot, T-spin.** A gap into which only a turning T fits, and the turn itself. [Lesson 13](13-tetris-rules.md),
[Lesson 15](15-tetris-evaluation.md)

**Trigger.** The blobs that fire a chain, or the place where they have to land. [Lesson 7](07-chain-potential.md)

**Weights.** The factors of the evaluation. [Lesson 8](08-judging-a-field.md)

**Winner's curse.** The best of many variants looks better than it is, because it was chosen for its luck.
[Lesson 5](05-measuring-strength.md), [Lesson 23](23-tuning.md)

[Contents](README.md)
