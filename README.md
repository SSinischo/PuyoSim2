# ChainBot

A desktop trainer for 6x12 four-colour chain-battle puzzle play: a rules-exact simulator, a search AI
with a difficulty from 1 to 10, trainable neural-network bots, and tools that show you what the AI would do.

The rule set is the classic competitive one: pairs spawn in the third column, 4+ connected blobs pop,
chains score by chain power + colour bonus + group bonus, score converts to garbage at 70 points each,
garbage can be offset, margin time, all-clear bonus, shared seeded pair sequence. Garbage follows Tsu
rules by default: what is due falls after your next placement, once that placement's chain has
offset what it can. Settings > "Fever garbage rule" switches to Fever rules, where garbage is held
back as long as every placement pops something. The search AI and the neural bots' lookahead follow
whichever rule is set. Presentation and naming are the app's own.

It also has a falling-block game (Tetris) with the rules and timing of Puyo Puyo Tetris 2, and the two games play
each other as they do there: each seat plays Puyo or Tetris, against you or any AI of either game. See
[Tetris (falling blocks)](#tetris-falling-blocks).

How it all works is explained step by step in the [guide](docs/guide/README.md): 26 short lessons on the rules, the
searches, the neural bots and the personalities, with the experiments behind them and what did not work.

## Run

```
run.bat                                   (or)   .venv\Scripts\python run.py
.venv\Scripts\python -m pytest tests      automated tests
```

First start compiles the rules and search kernels (a few seconds, cached afterwards in
`.numba_cache/`, and rebuilt whenever the kernel sources change).
Everything the app writes lives in `data/` (settings, replays, bots).

To set up on another machine: Python 3.11+, `pip install -r requirements.txt`, and for an NVIDIA GPU
install the CUDA build of PyTorch as noted in that file.

## Controls

| Key | Action |
|---|---|
| A / D | move |
| S (Down) | soft drop |
| Right or X / Left or Z | rotate clockwise / counter-clockwise |
| W or Space | hard drop (Tetris; Puyo: off by default, Settings) |
| Shift or C | hold (Tetris; pressed during a line clear or the entry delay, it holds the next piece as it appears, and rotations pressed then are kept too) |
| Enter or Tab | play the suggested move |
| H / G / T | hints / plan preview / chain-trigger view |
| P or Esc, N | pause, step to the next phase |
| Backspace or U | undo (back to the start of your previous turn) |
| - / + | game speed |
| M | untimed mode (the game waits for you) |
| L | decision-log detail |
| F2 or R, F1 | new game, help |

## What is in the app

**Play tab.** Human vs AI, AI vs AI, Solo (human), Solo (AI); optional score battle (Settings). Each seat
plays Puyo or Tetris; any search AI, personality or neural bot of that game can take the seat or be the hint
source. The search AIs have a **difficulty from 1 to 10** (slider in halves, or type a number such as 4.3), also in
their playing styles. It can be changed during a game and counts from the AI's next piece. The side panel shows each AI's
plan (build / fire / counter / kill / survive / harass, chain size, expected garbage, and for neural
bots the policy confidence and win estimate) and a decision log with four detail levels.

**Hints.** The suggestion is drawn as dashed ghost blobs, numbered 1-2-3 when plan preview is on. It
is an anytime search: it keeps improving for a few seconds while you wait. Enter plays it, through
the same inputs you would press.

**Chain trigger view.** Outlines the group that would start the biggest chain, marks where the
missing blobs go, and says how many of the equally likely next pairs would fire it (for example
"7/16 pairs").

**No animations.** Settings > General > "No animations" (off by default) makes everything resolve in the frame a piece
locks: pops, line clears, falls, attacks and the next piece take no time, in battles, solo games and the labs. Fall
speed, lock delay and key repeat stay as they are. The AIs are not adjusted for it. Lab challenges played this way keep
their own high scores.

**Labs (Puyo Lab, Tetris Lab).** One field to practise on. It can run in real time, be paused (place the piece at
leisure) or be edited, with undo and redo in every mode. A game in real time and every challenge start with the same
3, 2, 1 as on the Play page, and F2 starts a new one from anywhere on the page. Hints come from any AI and are worked out in the background,
so they never hold up the game. Each lab has timed challenges with high scores (Puyo: Score Rush, Chain Crucible, Pop
Blitz, Chain Ladder, Fever Frenzy, Garbage Gauntlet; Tetris: 40-Line Flash, Ultra Surge, Line Harvest, Cheese Carver,
Spin Doctor, Combo Tower, Marathon Ascent), and the Tetris Lab has an opening trainer. The labs use the keys and the
key repeat of the Play page, plus E (editor), Y (redo), B (the AI plays the piece) and O (opening trainer) where those
keys are free; the "?" of the page lists them.

**Bots & Training tab.** Create, rename, delete, import and export bots. Start, pause, resume and
stop training; it runs in a separate process on the GPU, so the game stays playable. While it trains,
live tiles show run progress, elapsed time and time left, games/s, training steps/s, the current round
and the next test, replay-memory fill, and how long ago the trainer last reported (flagged when it goes
quiet). The page also shows the training pipeline step, a strength rating, win rates against search
presets, against the previous version and against you, the practice score against each opponent, the
version list with rollback and reset, and learning curves (raw and smoothed, with version marks and
trend arrows): rating, ladder, win rates, test score, chain size, game length, policy and value loss,
value sign accuracy, policy entropy, gradient norm and games/s. Every section's "?" button explains
it in full; hovering a control gives a short tip.

**Replays tab.** Every game is recorded (each placement with the position the player saw). Step
through games move by move; AI moves carry their analysis. Your recorded moves are the training data
for "learn from my games". The list shows the newest 300 games.

## Search AI

`chainbot/ai/search_core.py` (compiled) and `chainbot/ai/search.py` (decisions).

`chainbot/ai/forms.py` holds the chain forms it knows by name.

- Simulates every placement with the real rules: chains, scoring, garbage, offsetting. The search runs on a
  bitboard form of the rules kernel (`ai/bits.py`: a field is 6 machine words) that gives the same results
  3-4 times faster; the tests compare the two.
- Searches the three visible pairs exactly, then beam-searches several randomly sampled futures and
  averages them, so it prefers moves that work across many pair sequences.
- Evaluation is led by chain potential (the biggest chain one or two more blobs would trigger), plus
  shape, spawn-column safety and garbage. Potential above a threshold counts logarithmically, so a
  bigger chain never justifies a tower on the spawn column.
- Hard and the stronger levels weigh these terms with values found by simulation (`search_core.TUNED`,
  `tools/tune_puyo.py`): a player builds alone and is scored by the biggest chain it could fire after 24 and
  30 seconds, when matches between these AIs are decided. Against another Puyo player they use a set tuned on
  matches instead (`VS_PUYO_TUNED`, `tools/tune_matches.py`). With it Hard won 54.2% of 2,048 new games and Strong
  51.3% (+-1.8) of 768; alone it builds chains 6% smaller. Beginner, Easy and Normal keep the earlier weights, and so
  do the search facts the neural bots were trained on. Between Normal and Hard the tuned weights come in gradually.
- Difficulty 1-10 (`chainbot/ai/levels.py`): the named levels Beginner (1), Easy (4.6), Normal (5.8), Hard (8.5),
  Strong (9.6) and Maximum (10) are points on one line, and everything between them is a blend of their settings.
  Settings that only come in whole numbers or on and off are used on a share of the moves that grows with the
  difficulty. The line is spaced so that every step gains about the same: each whole step wins 72-79% against the step
  below (2,048 new games a step up to 8, several hundred above). The app shows numbers only; tools, training and the
  tables below use the names too (`search:strong`, `search:6.5`, `search:aggressive:6.5`).
- Styles at any difficulty: Aggressive, Chain builder, Opener master. The Cheater has none. The spacing was measured
  for the all-round AI only.
  Thinking time per move is capped by the preset; a failed search falls back to a safe legal move.
- Two copies of the same AI do not play the same game: each samples its own futures and noise (Strong
  against itself: 0 of 32 games identical). A random pick among near-equal moves (`Preset.variety`) is
  available but off, since at 0.5% it scored 43% against Strong without it (128 games).
- Pieces are steered with real inputs planned against the actual movement rules (wall kicks, floor
  kicks, quick turns).

**Pairs nobody can see yet.** The queue shows three pairs; everything after is random, and the AI
treats it as random in three places:

1. *In the evaluation.* The potential is tracked per trigger colour. The fewer cells are left before
   the board fills, the more a chain is worth only what the blobs still to come can start: with k
   blobs to come, a chain one colour starts keeps 1 - (3/4)^k of its value, a chain two colours
   start keeps 1 - (1/2)^k, and so on. With room to spare nothing is discounted; on a full board a
   chain waiting for one colour is worth much less than one several colours can fire.
2. *In the sampled futures.* The first unseen pair is stratified across the futures, and a future
   counts the chain it actually manages to fire. A chain whose colour does not turn up fires in
   fewer futures, which is what decides whether to keep building or fire now.
3. *Exactly, one pair ahead.* After each first move's best line through the visible pairs, every
   pair type is tried in every placement. The analysis panel reports it ("5 of 16 unseen pairs fire
   the 9-chain"), and the chain trigger view shows the same count for your own board.

**Forms.** Three forms are defined as templates and checked against the rules kernel by the tests:
GTR (the folded tail in a bottom corner), stairs, and sandwich. The evaluation rewards progress
towards a GTR in either corner. Stairs and sandwiches get no bonus because the search builds them
unprompted; a bonus for them made its chains smaller. The analysis panel names the forms on the
board.

**When to fire.** A chain takes about 1.8 moves per link to resolve, and the opponent keeps building
until the garbage lands. So before firing first, the AI searches the opponent's field with the pairs
they can see plus sampled unseen ones, for as many moves as its chain would take. It fires when building
on would not make the chain much bigger and what gets through is about as much as they can answer; a
chain that buries them may go a little earlier. The limits come from 13,400 trials in which a coin decided, once a
game, between firing and building on. Under attack it keeps extending only while the sampled futures
promise a bigger chain before the garbage lands than it can fire now.

The first big attack decides most games between two Strong AIs: whoever has to answer it wins 41%. Cancelling
all of it wins about nine times in ten, anything less loses almost always.

Every level from Hard up against the version of 24 December 2026 (commit 105a66b, which had itself won 73-86% against
the one of 19 December; headless, each pair sequence played from both sides; +- is one standard error):

| Level | Score | Games |
|---|---|---|
| Hard | 60.2% +-2.2 | 512 |
| Strong | 63.7% +-3.0 | 256 |
| Aggressive* | 49.3% +-1.0 | 2,816 |
| Opener master* | 62.9% +-2.1 | 512 |
| Chain builder* | 60.5% +-2.2 | 512 |

\* with a smaller search on both sides. Maximum was not measured again; it shares its judgement with Strong.

Beginner and Easy play as before, and so does Normal (52.3% +-3.0 of 256 games). In a live game Strong thinks for
28 ms a move on average and Maximum for 48 (39 and 82 before).
`tools/compare_versions.py` repeats such a comparison against any earlier commit.

First main chain in solo play, 112 games: the previous Strong fired a 7.4-chain (32,200 points) on
average; Strong now fires a 9.5-chain (51,400) and Chain builder a 10.0-chain (59,100). A GTR is on
the board when the chain fires in 79% of Strong's games (1% before), stairs in 75%, a sandwich in 99%. This was
before the December weights: with those, the biggest chain Strong could fire within its first 30 seconds alone averages
12.5 links (83,900 points), against 11.2 links (61,400) for the version before (96 games). It no longer cares for a GTR
as such: one is on the board in about 6% of its games. "GTR Purist" and the GTR openers build them.

**Openers.** `forms.OPENERS` holds 14 named opening forms, taken from the boards on the Puyo Nexus wiki
(*List of Chaining Forms*, *Transition*, *Irregular Form*, *Patterns and Transitions 3: GTR & More*): New GTR,
Sullen GTR, Misuken GTR, Raised GTR, Yayoi, Meri, Fron, LLR, L-shaped base, Kamaitachi, Kanto, DT base, Flat
stacking and Submarine. Each is stored as the wiki's chain-simulator digits, so it can be checked against the
page. An AI given an opener picks one per game. While the field holds fewer than 36 blobs, it earns a bonus for
every cell that matches the form; the bonus fades to nothing by 36 blobs. A form counts only while no cell
contradicts it. It is tried in both corners, and the analysis panel names it ("opener: Fron").

How often the form gets finished depends on the bonus per cell ("Opener strength"). It was 150 points until 22
December, which the December weights outvoted: most openers were rarely built. It is now 1000 from Hard up and 400 for
the shallow searches below. Strong's search, 21 games each:

| Opener | Finished at 150 | Now | Opener | Finished at 150 | Now |
|---|---|---|---|---|---|
| New GTR | 57% | 90% | LLR | 18% | 76% |
| Sullen GTR | 18% | 90% | L-shaped base | 29% | 76% |
| Misuken GTR | 39% | 90% | Kamaitachi | 50% | 95% |
| Raised GTR | 18% | 76% | Kanto | 29% | 86% |
| Yayoi | 4% | 62% | DT base | 43% | 90% |
| Meri | 25% | 86% | Flat stacking | 0% | 86% |
| Fron | 46% | 100% | Submarine | 4% | 57% |

Openers change how the AI plays, not how strong it is, so the plain levels do not use them. With all 14 drawn at random,
Strong scores 50% +-2 against itself without openers (640 games), and difficulty 5 46% +-2. The **Opener master** style
is that search with all 14 openers; against its version from before the change it scores 55% at Strong (128 games) and
46-50% at difficulties 2 to 7 (1024 games each), where building the form costs a little. A personality can pin one opener
or choose "Random". At 1500 the bonus costs strength at Strong too (43%, 96 games).

What the measurements did not show: in mirror matches, switching off the evaluation discount, the
exact one-pair analysis or the GTR bonus each changed the win rate by less than the noise of 300
games (about 3 points). The large gains came from the fire timing and from the spawn-column and
score-scale fix. The unseen-pair terms show up in solo building instead: without counting the chain
a sampled future manages to fire, the first main chain was 16% smaller, and without the evaluation
discount 3% smaller.

## AI personalities

The **AI Personalities** page (`chainbot/ai/personality.py`, `chainbot/ui/personalities.py`) makes search AIs
with your own settings. A personality starts from the search AI at a difficulty and overrides any of:

- **Thinking:** search width, depth, sampled futures, time limit, visible pairs used.
- **Mistakes:** judgement noise, blunder chance.
- **When to fire:** a fixed "fire at" score or patience (how much bigger the expected chain must be to keep
  building), the crowded-field limit, whether it checks the opponent's answer first, and whether it goes for
  kills.
- **Attack:** harassment eagerness, smallest harassment and longest harassment chain, an early-crush window
  (tsubushi: quick chains before the opponent has one to answer with) and its size, and follow-up attacks
  (oiuchi: the garbage already on its way to the opponent counts towards a kill, and a buried opponent is kept
  down with small chains).
- **All clear:** an all-clear bonus (the value of a line that empties the field, plus half of it for a small
  field one trigger would clear, so it shapes its opening for one) and how much it respects the opponent's
  all-clear bonus.
- **Defence:** counter attacks, absorbing attacks up to a number of rows while the spawn column stays low, and
  letting incoming garbage fall on the searched boards.
- **Building style:** an opener (one of the named forms above, or a random one each game) and its strength,
  chain length value, link efficiency (long thin chains or powered 5-6 blob links), GTR
  and stairs/sandwich preference, flatness and bowl shape (low values of both allow tall, vertical builds; from Hard
  up, bowl shape does most of the work), a second trigger to harass with, deep wells, tall columns, edges higher than
  the centre, and garbage on the field.

Eleven ready-made personalities are included (All-Clear Hunter, Crusher, Counter Fighter, Tower Builder, Power
Chainer, GTR Purist, Misuken GTR, Fron Stacker, Kamaitachi, Flat Stacker, Marathon Builder); duplicate one to change
it. The four opener personalities are Strong with that opener. Personalities are saved in
`data/personalities.json` and appear as players and hint sources on the Play page. The tactics follow player
guides: Puyo Nexus (*Basics of Observation, Harassment, and Strategy*; *Garbage Management: Digging and
Counters*; *Special Maneuvers and Mechanics*) and Puyo Camp (*An Introduction to Competitive Puyo*). The
built-in levels keep all of these tactics off.

Measured against the Strong of the time, before the December weights (64 games each, sides swapped on the same
pieces):

| Personality | Result | Notes |
|---|---|---|
| Marathon Builder | 62.5% | about 0.9 s per move |
| All-Clear Hunter | 52% | 0.30 all clears per game (Strong 0.02; with the bonus but no reach term, 0.20) |
| Counter Fighter | 52% | |
| GTR Purist | 50% | |
| Crusher | 47% | 94% against Normal |
| Tower Builder | 44% | |
| Power Chainer | 42% | 6.1 blobs per link, against Strong's 5.5 |

Strong with only follow-up, all-clear caution or absorbing switched on played Strong to exactly 50% and
Aggressive to the same result as plain Strong (55%): between search AIs these tactics change the style
much more than the strength.

Some of them did not do what they say once the levels had the December weights, and were corrected on 22 December:

| Personality | Before | Now |
|---|---|---|
| All-Clear Hunter: all clear in its opening | 10% of games | 36% (0.46 a game), 50% against Strong |
| Crusher: harassments a game | 0.17 | 0.97, 40% against Strong before and after (70 games) |
| Tower Builder | its towers were undone by the "bowl shape" weight | towers, 51% +-6 against Strong |

"Tetris Defender" is gone: it only switched on the defence that every level from Normal up already uses.

Early crush, without a check of what the opponent builds while the crush
chain resolves, dropped to 11-17% against Strong, so it now fires only when the attack takes at least half
the opponent's remaining room after their best answer.

## Neural bots

`chainbot/nn/`: `features.py`, `model.py`, `agent.py`, `train.py`, `store.py`, `manager.py`.

- **Network:** residual CNN over both boards, three sizes. Input is only what a player can see.
  Every legal placement is simulated with the real rules and the network scores the resulting
  position with a preference (the policy is a softmax over these) and a value (expected result).
  Judging resulting boards generalised far better than picking a column from the raw position: on
  held-out search-AI moves, 37% agreement against 12%.
- **Feature sets** (`arch.feat`): 1 sees the boards and game state and looks a move or two ahead
  itself. 2 adds *search facts* (`facts.py`): an exact search (width 16, depth 6, 3 sampled futures)
  reports per move the chain it fires, the chain it can fire within the visible pairs, the chain it
  can grow to, what the opponent can answer while the chain resolves and the kill and counter
  margins. 3, the default for new bots, lets the incoming garbage fall on the boards that search
  looks at when it is due, and adds four survival facts: how soon the garbage lands, the room it
  leaves in the spawn column, the share of futures in which the move survives it, and whether a
  chain fired in time cancels it. Without them bots waited on a chain "ready in two moves" while the
  garbage landed first and buried it. Resetting a bot upgrades it to the newest feature set.
- **Play:** feature set 1: *fast* looks one move ahead, *balanced* two moves for the best few
  candidates, *strong* two moves for every candidate. With facts the modes average the facts over
  2, 3 or 6 sampled futures. Hints use the deepest setting, so they improve while you wait.
- **Training pipeline** (stages can be combined, repeated or skipped):
  1. *Learn from you* - imitation of your recorded moves; new games are picked up while training.
  2. *Bootstrap from the search AI* - imitation of 600 games of the teacher against a mix of
     opponents including harassers (feature set 1: Hard; with facts: the planner, Strong's judgement
     on the fact search itself).
  3. *Self-play* - against itself, earlier versions, harassers and search presets. Values learn from
     lambda-returns of the game results; until its rating reaches 1300 the teacher also labels a
     fifth of the positions the bot reaches.
- **Hardware:** the searches release the GIL, so training runs them on every hardware thread (16.8
  positions/s on one thread, 137 on all 16 of a Ryzen 5800X) at below-normal priority, so the game
  stays smooth. Training is CPU-bound; the GPU is busy only during the learning steps.
- **Versioning:** a candidate becomes a new version only if it beats the current best in a gating
  match. The match is a sequential test (SPRT, 48-192 games): it stops as soon as the result is clear. An equally strong
  network passes it 6% of the time; the 48 games at 55% used before let one through 24% of the time.
  Rollback, reset, export and import are on the training screen.
- **Rating:** the one rating that fits all results against the search AIs best (maximum likelihood). The search AIs
  themselves are rated by the measured step of the difficulty scale (190 points a whole step for Puyo, 420 for Tetris),
  with Hard at 1550 for Puyo and 1490 for Tetris. Puyo's went up by 60 on 25 December 2026 with the stronger Hard, so
  that a bot which did not change keeps its rating. Tetris bots rated before 22 December came out 150-225 points too low
  if they were strong, because the Tetris levels then carried the Puyo levels' ratings; the next test corrects that.
- **Speed:** a learning step of the medium network takes a third of the time it did (Puyo 14 -> 49 steps/s, Tetris 6 ->
  20; RTX 4070 Ti SUPER). The gain comes from 16-bit arithmetic with the channels-last layout and one fixed batch
  size: cuDNN tunes itself for every new size, which took 0.2 s each time.
- **Persistence:** candidate weights, optimiser and replay buffer are checkpointed; training that was
  running when the app closed resumes on the next start.
- PyTorch loads with the first neural bot that plays (1.3 s, once), so an app used with search AIs only starts in
  1.7 s and takes 275 MB instead of 746.
- If PyTorch or a checkpoint is unavailable, the bot is replaced by a search-AI stand-in and the
  player label says so.

Measured on this machine (RTX 4070 Ti SUPER, medium network, no user games), against the current
search presets: bootstrap and imitation take about 7 minutes and 1,280 self-play games about 8
more; that version won 16/16 against Beginner, 8/16 against Easy and 5/16 against Normal. Another
5,000 self-play games (about 35 minutes, ~4.5 games/s) promoted twelve further versions, with the
rating moving between 940 and 1,090; the last won 15/16 against Beginner, 11/16 against Easy, 8/16
against Normal and 2/16 against Hard (Normal and Hard at half their thinking budget, which is how
the trainer runs them). Ratings come from 16 games per preset, so they are noisy.

Those numbers are for feature set 1. With facts, under the current timing and Tsu garbage (128
games each, sides swapped on the same pieces, full-strength presets):

| Bot | Rush | Rush 3 | Aggressive | Strong |
|---|---|---|---|---|
| Survival Bot (feature set 3, imitation stage) | 92-95% | 87% | 51% | 42% |
| Fact Bot (feature set 2) | 88-91% | 81% | 53% | 43% |
| Planner (its teacher, a search AI) | 92-94% | 92% | 39% | 39% |

These are results against the levels of November 2026; Aggressive, Strong and Maximum have become much stronger
since (see *Search AI*). Against the levels of 22 December (64 games each) the Survival Bot scores 17% against Hard
and 11% against Strong.

A fact bot ends up about as strong as its teacher. A bigger network (96 x 10) was no better (43%
against Strong), and neither were deeper or wider planners (36-45%). Copying the Maximum preset,
which does beat Strong (62%), made a much weaker bot (24%): the network cannot see the deep search
behind Maximum's choices, only the facts of its own, smaller search. Beating Strong consistently
needs a stronger fact search and teacher together, or much longer self-play.

Headless training without the app: `.venv\Scripts\python -m tools.train_cli --new "Night bot" --games 20000`.

## Headless tools

```
.venv\Scripts\python -m tools.benchmark --a search:strong --b search:normal --games 20
.venv\Scripts\python -m tools.benchmark --solo search:builder --games 5
.venv\Scripts\python -m tools.benchmark --a bot:<id> --b search:easy --games 30
.venv\Scripts\python -m tools.benchmark --ladder
.venv\Scripts\python -m tools.benchmark --first-chain search:strong --games 64
.venv\Scripts\python -m tools.benchmark --a search:max --b search:strong --games 32 --threads 8
.venv\Scripts\python -m tools.compare_versions --rev 62d8d3d search:strong tsearch:strong
.venv\Scripts\python -m tools.tune_matches tune puyo tetris --minutes 45
```

`compare_versions` plays this version's AIs against those of an earlier commit: the test every change to an AI
should pass. It takes levels, styles and difficulties (`search:openers:5`, `tsearch:7.5`).

`tune_matches` tunes everything an AI judges and decides by, all numbers at once, on matches: `tune puyo`, `tune puyo
tetris` (Puyo AIs against a Tetris player), `tune tetris` and `tune tetris puyo`. Two copies of Strong with opposite
random nudges play the same pieces, and thousands of such pairs show which way each number should go
(`tools/spsa.py`). `check` plays the result against the settings in use on new pieces; only that counts, because one of
many variants always looks good by luck. `tune_puyo` finds Puyo building weights in solo games instead: far less noisy,
but a gain there does not always carry over to matches.

By default each benchmark game runs its Puyo searches on one thread so that every core plays a game.
The app runs each search's sampled futures on up to 8 threads, so a preset whose single-threaded
search outgrows its thinking-time limit plays weaker in a default benchmark than it does live.
`--threads N` gives every search N threads, as in the app, and plays `cores // N` games at once.
Threads do not change the decision itself (parallel and sequential futures give the same move); they only
change how much search fits in the time limit. The falling-block search runs its sampled futures on up to 6
threads in the app.

`--first-chain` plays solo games in parallel up to the first main chain and reports its size and the
forms on the board. It is a much sharper measure of building than win rate: the evaluation change
that made the first chain about 45% bigger did not move the mirror-match result at all until the
fire timing was fixed.

## Console link (separate program)

`switchlink/` connects these AIs to the real game on a console: it reads the screen through a
capture card or camera and presses buttons through an emulated controller. It is started with
`run_switch.bat`, has its own window, and nothing in `chainbot/` depends on it. It is tested
against a simulated console only; the hardware side is still to be done. See
[switchlink/README.md](switchlink/README.md) for setting it up and
[switchlink/HANDOFF.md](switchlink/HANDOFF.md) for the state of the work.

## Tetris (falling blocks)

`chainbot/tetris/`: `rules.py`, `core.py` (compiled rules kernel), `engine.py` (the player), `search_core.py` and
`search.py` (search AI), `steer.py`, `nn.py` and `train.py` (neural bots), `tpersonality.py`.

Each seat on the Play page plays Puyo or Tetris, so a game is Puyo vs Puyo, Tetris vs Tetris or Tetris vs Puyo,
with any mix of you, search AIs, personalities and neural bots. The rules are those of Puyo Puyo Tetris 2
versus; every one of them is a setting (Settings > Tetris).

**Rules.** 10 x 20 field (20 more buffer rows), Super Rotation System with its wall kicks, 7-bag randomizer
shared by both Tetris players, 5 next pieces, hold (once per piece), hard and soft drop, Guideline lock delay with
move resets, block out and lock out. T-spins use the 3-corner rule: full when both corners on the pointing side
are filled or the last (TST) kick was used, otherwise mini. Attack against Tetris: double 1, triple 2, Tetris 4,
T-spin single / double / triple 2 / 4 / 6, mini double 1, back-to-back +1, combo 0, 1, 1, 2, 2, 3, 3, 4, 4, 4,
5..., perfect clear 10. Line clears first cancel the garbage queued against you; garbage rises after the piece
(no garbage blocking), at most 7 lines per piece, the hole moving with a 90% chance between attacks and 30%
between the lines of one attack.

**Against Puyo** (Puyo Puyo Tetris 2's own conversion):

- A Tetris player's attacks charge a gauge (double 1, triple 2, Tetris 4, T-spin double 3, triple 4, perfect
  clear 6, back-to-back +1, a weaker combo table), sent when a piece clears nothing, as nuisance by the game's
  table (1 -> 4, 4 -> 8, 10 -> 28, 20 -> 92, 60 -> 1,272). Cancelling uses the Tetris-vs-Tetris values. After
  Puyo's margin time, Tetris attacks grow as the Puyo target points shrink.
- A Puyo chain reaches a Tetris player as garbage lines, 4 nuisance per line (fractions carry over), each link
  its own attack. As between Puyo players the lines can fall only after the chain ends.
- The gauge is the attack bar beside the Tetris field (drawn wide, on the side facing the Puyo player): as in
  Puyo Puyo Tetris 2 it has twenty segments, one per gauge point, filled green, then a second lap in yellow
  over it and a third in red (the cap is 60). Once it reaches 10 the Puyo player gets a warning sign beside
  their field (PPT2 footage: shown at 10, not at 8) until the attack goes out. The charge is not in the Puyo
  player's tray: when the combo ends the attack flies over from the bar, and it can fall only once it has
  landed, 40 frames later (a pair placed meanwhile drops none of it; it can be offset while on its way).
  Both fields show incoming garbage in the usual tray (in lines on a Tetris field; block icons for garbage a
  Tetris player sent, nuisance icons for a Puyo player's).
- In a two-player game every attack is shown on its way, as in Puyo Puyo Tetris 2: a glowing orb in the
  sender's colour (player 1 cyan, player 2 pink) gathers where the chain popped or the lines cleared, streaks
  to the opponent's tray (or to the sender's own tray when it cancels incoming garbage) and bursts there. Timed
  on the replay video: the orb leaves about 0.23 s after the pop starts, the ring bursts at 0.5 s and the
  tray's icons change at about 0.67 s, sliding in to the centre and out again. Display only.
- As in the video, garbage takes the look of the game that sent it: nuisance from a Tetris player falls on a
  Puyo field as grey blocks (and its tray shows block icons), and a Puyo player's garbage rises on a Tetris
  field as nuisance. A Tetris tray counts lines with the Puyo icons (small 1, large 6); at most seven lines
  rise at once, one large and one small icon (Puyo Nexus, "Nuisance queue").

**Timing**, measured frame by frame on a Puyo Puyo Tetris 2 replay of a top Tetris player against Puyo
(`training_resources/`, 30 fps footage, 590 placements over three rounds; the field read cell by cell, the Puyo
score and both incoming trays read off the screen):

| | Frames (60 fps) | Measured |
|---|---|---|
| Entry delay (lock to next piece) | 7 | 222 placements at 6, 202 at 8 |
| Line clear, 1 / 2 / 3 / 4 lines | 36 / 41 / 41 / 46 | lock to next piece 43 / 48 / 48 / 53, minus the entry delay |
| Soft drop | 1.8 per row | 11 runs, 166 rows |
| Natural fall | ~36 per row | pieces left alone at 149 s and 205 s; soft drop = 20 x this |
| Auto-repeat | every 2 | 70 of 72 sweep steps |
| Garbage | rises inside the entry delay, no extra time; 7 lines at most per piece | 7 then 4 lines on consecutive pieces |
| Puyo attack on Tetris | 4 nuisance per line | three attacks read from both trays |

The same figures are in the Hard Drop wiki's Puyo Puyo Tetris timing table to within a frame (entry delay 7,
clears 35/40/40/45). Not visible on the footage and taken from the Guideline or that table: the 30-frame lock delay,
15 move resets, the 10-frame auto-repeat delay and the 1-frame perfect-clear delay. The top player placed 1.48
pieces per second.

**Search AI** (`tsearch:<level>`). A beam search over the pieces it knows (current, hold and the five next),
with every placement reachable by shifts, rotations with kicks and soft drop (T-spins included) generated by the
rules kernel. Positions are judged with Cold Clear's evaluation (MinusKelvin's Puyo Puyo Tetris bot): height,
holes and overhangs, bumpiness, row transitions, the Tetris well, T-spin double and triple slots, back-to-back,
plus rewards on the way for clears, T-spins, perfect clears, combos and wasted Ts; garbage due rises on the boards
it searches. Time counts too: a placement a hard drop cannot reach (a soft drop, a tuck, a spin) costs a little plus
a little per row soft-dropped, and a T that clears nothing is wasted even when it twists in (a mini T-spin that
clears no lines only loses time). That alone made Strong beat its previous self 62% (64 games).

From Hard up all 46 weights were tuned at once on 36,400 matches of Strong against itself (`tools/tune_matches.py`): 54.7%
+-1.1 of 2,048 new games against the weights before. 4-wide keeps the old ones, because its own replace most of them.
Against a Puyo player they use a set of their own (`VS_PUYO`), tuned the same way: against the same Puyo Strong, Tetris
Strong won 58.2% in place of 48.8% (512 games each). A single line costs far more there.

From Hard up, the search then continues into sampled futures: pieces drawn from what is left of the current 7-bag,
3 more for Hard, 5 for Strong and its styles, 6 for Maximum. The first moves are compared by their average over
the futures, which shows what a setup is worth when the pieces it needs may not come. Adding this alone won Strong 73%
of 192 games against itself without. It runs on bitboards (`bitcore.py`: ten machine words a field, all placements
found by shifts), about 6 times faster than the plain kernel with the same results, so a Strong move still takes about
25 ms, far less than its reaction time.

Difficulty 1-10 works as for Puyo, with Beginner at 1, Easy 3.9, Normal 5.9, Hard 8.5, Strong 9.4 and Maximum 10. The
range is wider than Puyo's: each whole step wins 87-97% against the step below (128 new games a step), each half step
70-84%. The largest single jumps used to be hold with a second piece of lookahead (about 800 rating points) and the
first sampled future (about 450); both now come in gradually. The styles can be had at any
difficulty: T-spin specialist, Tetris stacker, 4-wide combo, Perfect-clear hunter, Aggressive, Defensive, and Opener
master (see Openers below). Each level has a reaction time per piece that sets its pace: Hard places about 1.3 pieces a
second and Strong 1.6, line clears included (the measured top human 1.5); Settings > Tetris > "AI piece delay" slows
every Tetris AI further. AIs steer with real inputs (hold, kicks, soft drop into spin slots, hard drop), re-planned
before every press.

**Openers** (`chainbot/tetris/openers.py`, `openers.json`). The AIs know 21 named openers and their continuations,
taken from the boards the community guides publish:

- **four.lol:** TKI (Fonzie, flat-top and castle-top continuations), DT Cannon, PCO, Hachispin, MKO, C-Spin, BT
  Cannon, Mr. T-Spin's STD (with the Nosomi Cannon variant), Albatross, Gamushiro, New DT Cannon, Sailboat, SD PC,
  TT PC, Black Tea Cannon and Viper. These are decoded from the site's fumen codes (`tetris/fumen.py`).
- **Hard Drop wiki:** Ajanba TSD, Pokemino's STD, Number One, Pelican and Hummingbird. These are read cell by cell
  from the wiki's diagrams.

`tools/build_tetris_openers.py` downloads and rebuilds the data. The pages that show an opener over garbage or in
the middle of a game are left out.

**The opening book** (`chainbot/tetris/openbook.py`, `openbook.json`). The AIs follow the openers the way a
player does: they look at the bag, pick the opener it suits (and the side), put each piece where the opener puts
it, hold the piece that cannot go in yet (often the T, until its slot is ready), and switch to another opener when
the pieces come in a bad order. `tools/build_openbook.py` turns the boards into the book:

- Each board is split into **slots**, the exact cells one piece of that letter fills. Grey cells are what the
  earlier stages left. A board whose letters do not split into whole pieces is dropped, and so are the step-by-step
  drawings of a bigger board and the boards that cannot be built.
- **Buildable** means some order places every piece resting where it is drawn and reachable from the spawn with
  the game's own movement. Rows clear as they fill, and the T of a T-spin goes in last, twisting in and clearing
  every row it touches. Boards are mirrored. That leaves 354 stages (708 with mirrors) in 20 openers.
- A stage **continues** into the stages of the same opener whose grey cells are exactly what it leaves.
- Following the book is **stateless**. A field is on a stage when it is the stage's grey cells plus whole slots,
  with the rows that filled already cleared. So AI players, hints and a human's own field all read the same way.
- For the stages the field is on, a small search over the known pieces (current, hold, the queue, and the bag's
  last piece once it is certain) finds the longest run of placements that each fill a slot, holding when that
  helps. It counts on into the continuation and checks every placement against the real move generator. The
  longest run picks the opener and the move; ties go to the opener it was already building, then to a random
  preference drawn each game.
- A book move needs no search (a few ms), so it is played with a shorter reaction time (a third of the level's).

The default repertoire is the openers of the Hard Drop wiki's Opener page: TKI 3 (Fonzie, Flat Top, Castle
Top), Ajanba TSD, DT Cannon (LS, JZ and TSZ bases), MKO, Pokemino's STD, Mr. T-Spin's STD, Hachispin,
Albatross, Number One, Pelican, BT Cannon, C-Spin and PCO. Hummingbird's diagrams do not split into whole pieces,
so it is not in the book. The four.lol extras (Gamushiro, New DT Cannon, Sailboat, SD PC, TT PC, Black Tea
Cannon, Viper) are added by choosing "Any opener".

Who uses it: **Opener master** opens every game with an opener and follows it as far as the pieces allow. Hard,
Strong and the T-spin specialist start one when every known piece of the first bag fits it, then keep going while
the pieces fit. The Perfect-clear hunter plays PCO only. Neural bots use it when their "Play named openers" setting
is on. When the book runs out (the opener is finished, garbage arrives, or a piece fits nowhere), the AI's own
search plays on. The template weight below is still on in those levels' searches.

**Perfect clears.** The PC opener ends in a field that can be cleared, but the book holds only the drawn endings. While
an AI is on that opener, `chainbot/tetris/pcfind.py` therefore looks for a perfect clear with the known pieces at every
move: a depth-first search over the lowest four rows as bits, which gives up on a field when an empty part of it cannot
be filled by whole pieces. It agrees with a brute-force search on 357,000 fields and takes 0.01 ms as a rule and
0.6 ms at most. The first perfect clear now comes in 75% of openings instead of 11% (56 bags), and the Perfect-clear
hunter beats its earlier version 57% (240 games). Taking every certain perfect clear at any time in Strong was tried
too: 54% +-3 over 240 games, too little to be sure of, so Strong does not.

**Choosing the opener.** On the Play page each Tetris seat has an opener box next to its game: "Bot's choice"
(the AI's own), "No opener", "Any opener (+ four.lol)", or one opener. With one opener chosen, any Tetris AI in that
seat builds it whenever the pieces allow. For a human seat the box sets the opener the hints follow. The field shows
the opener being built and its progress ("TKI 3, Fonzie 4/7"). With hints and plan preview on, the opener's
remaining slots are outlined faintly, so you can see the shape you are building. `tools/benchmark.py` takes the
same choice after "@" (`tsearch:strong@none`, `tsearch:hard@TKI`).

Solo games on the book alone (100 bags): every game built a named opener for at least 7 pieces (20 on average),
with 58 T-spin doubles, 57 T-spin triples and 22 perfect clears among them. Measured (64 games each): Strong with
the book against Strong without, 55%. Opener master, which opens with an opener every game, against Strong: 48%.
Hard with the book against Hard without: 53%. Following openers costs no strength, and the AIs now open the way
players do.

The earlier approach is still in the search as the "opener" weight. Every placement that keeps the field inside one
of 590 opener templates (each stage's allowed and required cells) earns it. It was style, not strength: Strong
50.8% against itself without it (128 games), Hard 51.6%, T-spin specialist 53.9%. It let the AI wander between
templates rather than follow one opener, which is why the book replaced it as the way openers are played.

Neural bots can play the openers too, but it is off by default (the bot setting "Play named openers" turns it on).
With the setting on, while its field is on an opener's board, a bot plays the move its teacher level's own search
picks for the opener, and its network takes over once the field leaves the boards. The bots measured weaker with
this, so it stays off:

| Bot with openers, against itself without (128 games each) | Result |
|---|---|
| Allrounder, opener moves from its teacher's full search | 43.8% |
| T-Spin Bot, the same | 47.7% |
| Allrounder, opener term in the facts it reads | 45.3%, and 45.3% again on new games |
| T-Spin Bot, opener term in its facts | 46.1% |
| Allrounder, opener term at 100 in its facts | 36.7% |
| The width-48 fact search alone, openers on against off | 45.3% |

Putting the opener term in the bots' facts lost for two reasons. Its rewards shift the value facts the networks
learnt from, and the narrower fact search does worse with openers. A 600-game fine-tune on the new facts did not
produce a version that passed the promotion gate. So the facts stay without the opener term.

**4-wide building** (`chainbot/tetris/fourwide.py`). The 4-wide combo level builds its centre 4-wide by the
stacking rules 4-wide players learn, without searching. First it makes a 3-cell residual in a bottom corner of the
well, with its fourth cell on the tower beside it. Then it stacks the two 3-wide towers with hole-free placements,
keeping both surfaces flat and friendly so every kind of piece keeps a clean place. It feeds the lower tower first
and runs a small beam over the known pieces with hold, so the next pieces have clean places too. A build move takes
about 1 ms and uses the short reaction time, so the towers go up at once (about 2.7 pieces/s against Strong's 1.9).
The search plays as soon as the combo starts, garbage is coming, the towers reach 16 rows, or a piece has no clean
place. Neural bots taught by 4-wide use the same builder. With the builder against without (64 games): 73%, with a
best combo of 13.7 against 11.7. Against Strong: 38% (16% before the builder). Against Normal: 91% (32 games).

Two copies of one AI do not mirror each other. Placements within 0.5% of the best value are equal and one is
picked at random. Strong with this beat Strong without it 55% (128 games), and Normal scored 45% (128 games,
within noise). Mistakes (the "slip" of the weaker levels) are a plausible second-to-sixth choice and happen
only while the stack is below 10 rows. Before, a slip was any random placement. In 2 of 5 games a player won
against Tetris Normal, a slip like that at a stack of 14-17 rows ended the game. In the other three games, the
player was faster (1.3-1.4 pieces per second against Normal's 1.0) and sent more (0.4-0.5 attack per piece
against 0.2-0.4).

Every level from Hard up against the version of 24 December 2026 (commit 105a66b, which had itself won 61-84% against the
one of 19 December; headless, each piece sequence from both sides; 1,024 games each, +-1.6%, but Maximum 128):

| Level | Score |
|---|---|
| Hard | 51.5% |
| Strong | 54.7% |
| Maximum | 59.4% |
| Opener master* | 54.0% |
| T-spin specialist* | 53.0% |
| Tetris stacker* | 52.0% |
| Defensive* | 51.9% |
| Aggressive* | 51.5% |
| Perfect-clear hunter* | 50.9% |

\* with a smaller search on both sides. Beginner, Easy, Normal and 4-wide play as before.

**Puyo against Tetris.** The same level on both sides, on the same pieces (256 games each); the score is Puyo's:

| Match | 24 December | Now |
|---|---|---|
| Puyo Normal against Tetris Normal | 48.8% +-3.0 | 62.5% +-3.2 |
| Puyo Hard against Tetris Hard | 41.8% +-3.0 | 68.4% +-3.1 |
| Puyo Strong against Tetris Strong | 23.8% +-3.1 | 41.0% +-3.1 |

In high-level play Tetris should beat Puyo more often than not, mostly on speed. Here it does at Strong, which places
about 1.7 pieces a second in these games; with its reaction time cut to 8 frames (1.8 a second) Puyo Strong scores 17%,
and without any (2.4) 2%. At Hard and below, where the Tetris AI places 1.3 or fewer, the Puyo AI is ahead.

What a Puyo AI does differently against a Tetris player (from Normal up, `Preset.tetris_defence`):

- **It knows when their attacks land.** Lines a Tetris player clears are stored first and go out when their combo ends. The
  AI drops what was sent after its next placement and what is still stored a few placements later, as often as was measured.
  Dropping all of it at once, as before, won 13 points less.
- **It fires what buries them, or what cannot grow much more.** What fits into their field comes from the room above their
  stack and the lines they have waiting. While a chain resolves it expects them to cancel about 0.67 lines a piece. A
  chain that is merely big is no reason to fire: in 10,000 games in which a coin decided between firing and building on,
  that rule cost 17 points each time.
- **It builds towers up the sides** with the edges higher than the centre, keeps the spawn column clear and takes up to two
  rows of garbage rather than answer with its chain. All these numbers were tuned together on matches.

A Tetris opponent's field reaches Puyo AIs and bots as garbage rows up to the height of its stack. Puyo bots practise against
Tetris AIs too (10% of their games and their first examples, setting "Tetris opponents"), with a teacher that defends this way.

**Personalities.** AI Personalities > Tetris: the same editor as for Puyo, over a Tetris level or style: search
width, pieces searched, sampled futures, hold, reaction time, mistakes, and the value of every kind of clear,
setup and defence. Built in: Spin Doctor, Tetris Purist, Combo King, Perfect-Clear Hunter, Turtle, Speed Demon,
Casual. Saved in `data/tetris_personalities.json`, chosen as `tcustom:<id>`.

**Neural bots.** New bot > Game: Tetris. Like the Puyo bots they score every placement's resulting position
(with and without hold): a small residual CNN over the board it leaves, conditioned on the queue, hold,
back-to-back, combo, garbage on its way, the opponent (Tetris or Puyo) and facts about the placement (lines,
T-spin, attack, holes, T-slots, Cold Clear's evaluation). Training: imitation of a teacher (a Tetris search AI of
your choice: Strong, T-spin specialist, 4-wide...) in games against Tetris and Puyo opponents, then self-play
against itself, its current version, Tetris AIs and Puyo AIs (25%), with the teacher correcting a quarter of the
positions; a candidate becomes a new version only when it beats the current one (the test described under *Neural
bots*). Your recorded
Tetris games can be learned from too. Bots play at Strong's pace. A bot picks at random among choices scoring within 0.02 of its best. For its first
4 pieces the margin is 1.5, so two copies of one bot open differently. Before this, a bot played itself move for
move in 25 of 25 games. With it, a bot scored 50% against itself without the opening variety (64 games).

The first Tetris bot without search facts (one-ply features only) plateaued at a rating of 897, 0.25 attack per
piece, losing to Tetris Normal. With search facts (feature set 2, the default) the imitation version alone rates
about 1410-1430. The evaluation the facts and teachers use was then tuned by simulation (211 generations, 5 changes
kept; the tuned weights beat Cold Clear's defaults 57% over 256 games) and the bots retrained on it. The search AIs from
Hard up have judged by newer weights since 25 December 2026 (`TUNED`); the facts keep the ones the bots know. Bots in
`data/bots/` (64 paired games each; Replay player = the measured top player of the
PPT2 replay, made a little stronger than measured, see the levels above):

| Bot (teacher) | Rating | vs Replay player | vs Puyo Strong | Notes |
|---|---|---|---|---|
| Tetris Allrounder (Strong) | 1428 | 88% | 75% | 100 / 100 / 92 / 42% against Easy / Normal / Hard / Strong |
| T-Spin Bot (T-spin specialist) | 1411 | 81% | 69% | 7.2 T-spins a game |
| Combo Bot (4-wide) | 1159 | 39% | 44% | combos of 9-11, but the build is too slow against attacks |

These are results against the levels of November 2026; Hard and Strong have become much stronger since. Against the
levels of 22 December (64 games each) the Allrounder scores 70% against Hard and 22% against Strong.

The bots play at Strong's pace (about 1.5 pieces per second, the player's average); the Replay player plays at
the player's fastest (about 2 per second). Self-play promotions are rare: the policy follows the facts almost
exactly and a candidate is seldom better than the version it came from; the win estimate is what keeps improving. Training is
CPU-bound (the fact search); the network trains and plays on the GPU.

Headless: `.venv\Scripts\python -m tools.train_cli --new "T-spin bot" --game tetris --teacher tspin --games 2000`;
benchmarks take any spec: `--a tsearch:strong --b search:strong`, `--solo tsearch:strong`, `--tladder`.

## Code map

| Path | Purpose |
|---|---|
| `chainbot/rules.py` | constants, scoring tables, rule and timing settings, pair sequence |
| `chainbot/core.py` | rules kernel (placement, pops, scoring, gravity, garbage), compiled with numba |
| `chainbot/engine.py` | piece movement, turn state machine, match; real-time and headless driving |
| `chainbot/session.py` | a running game without GUI: input, AI control, hints, undo, pause, recording |
| `chainbot/ai/` | search AI, input controller, agent interface |
| `chainbot/nn/` | neural bots and training |
| `chainbot/tetris/` | the falling-block game: rules, kernel, player, search AI, steering, neural bots, personalities, openers (`openers.json`, `fumen.py`), the opening book (`openbook.py`, `openbook.json`), 4-wide building (`fourwide.py`), perfect clears (`pcfind.py`) |
| `tools/` | headless training, benchmarks, matches against earlier versions, evaluation tuning for both games, `build_tetris_openers.py`, `build_openbook.py` |
| `chainbot/lab/` | the labs' games, challenges and high scores |
| `chainbot/ui/` | PySide6 screens (`tboard.py` draws Tetris fields) |
| `tests/` | rules, engine, AI, neural and session tests |
| `docs/guide/` | how it all works, in 26 lessons, with a glossary |

There is one rules implementation per game. The frame-by-frame engine, the headless simulator used for
self-play and benchmarks, the search AI and the neural bots all call `core.py` (Puyo) or `tetris/core.py`; the tests also compare
the compiled kernel against its plain-Python form and the headless simulator against the frame engine.

## Known limits

- AIs only consider placements whose path is certainly clear (every column on the way leaves the top
  visible row free). A human can still climb into the hidden 13th row with kicks; the AIs do not.
- Timing was measured frame by frame on Puyo Puyo Tetris 2 (Switch) versus footage (a 30 fps
  replay, the in-game clock confirming 1x playback; 48 chain links and about 120 placements). In
  frames at 60 fps: soft drop 2 per row; 24 from a pair (or its split blob) landing to a pop
  starting; a 47-frame pop (blinking, lit, burst); the blobs above then fall at a constant 2 frames
  per row and rest 31 frames before the next link pops, so a link takes 78 + 2 x rows (82 for a
  2-row fall, against 0.8 s before); 4 frames from the last landing to the next pair. Split blobs
  and garbage matched Puyo Puyo Tsu's free-fall and garbage-fall tables (Puyo Nexus wiki, "Puyo
  Puyo Tsu/Frame Data Tables") and use them unchanged. Not measurable from the footage (the player
  always soft-dropped), so still Tsu's: the natural fall of one row every 16 frames and the 32-frame
  lock delay, and the 8-frame delay then 2-frame repeat for held left/right. The 31-frame pause is
  also applied after a pop with nothing above it, which the footage did not show cleanly.
  `Timing.tsu()` in `chainbot/rules.py` gives the original Tsu pace; `Timing.use_tables` switches
  to simple formulas.
- The AIs judge time from the match's own pace: observations carry `link_frames` and `move_frames`
  (`Timing.move_frames()`), so the moves an opponent gets while a chain resolves or before garbage
  lands follow whatever timing is set. With the measured 82-frame links a 7-chain gives the opponent
  about 12 placements, so the opponent's answer is searched up to 12 moves ahead. Strong and Hard
  played even against their previous selves (48%, 51% over 128 games). The search-preset table
  above was measured with the earlier, faster timing.
- The margin-time table steps every 16 seconds after 96 seconds (70 -> 52 -> 35 -> 26 -> 17 -> ...).
- The opening book follows openers only from their drawn boards: when a piece fits no slot (and holding does not
  help), the AI's search takes over and the opener is not resumed. The 4-wide openings are built by rule
  (`fourwide.py`), not from the book. The 4-wide style still loses to Strong (38%): garbage arriving
  during the build is its weakness. The T-spin specialist credits triple setups only in a column open from above and recognises a
  complete triple slot; crediting triple structures while they were built gave 1.2-1.5 triples a game but lost
  tempo (34-42% against the previous style). The lock delay and move-reset limit are the Guideline's, not measured.
- Tetris against Puyo is decided by pace (see the Tetris section); the levels' reaction times were set from the
  one measured top player and are adjustable.
- The console link (`switchlink/`) reads and plays the Puyo field only.
