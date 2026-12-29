# AI Review & Improvements Handoff (Tetris & Puyo)

Baseline commit before changes: `5f48334`.
All accepted changes were validated in paired head-to-head simulations (swapped seats, identical piece/pair sequences, isolated baseline process) against commit `5f48334`. Rejected experiments were reverted.

---

## Completed & Committed: Phase 1 — Tetris AI (`217b6ef`)

### Bugs fixed & improvements (`chainbot/tetris/core.py`, `chainbot/tetris/search_core.py`, `chainbot/tetris/search.py`)
1. **Empty-hold depth parity bug**: When `hold == -1` and `depth == npieces` (start of every game), hold lines consumed 2 pieces on their first hold and ran out of queue at ply `d = 5`, incurring a `-1e9` penalty that prevented `Strong` and all depth-6 presets from holding on bag 1. Fixed by capping `eff_depth = min(depth, npieces - 1)` when `hold0 < 0 and use_hold`.
2. **Unused `W_B2B` weight**: `W_B2B` (`52` standard, `180` T-spin) was defined and exposed in personalities but never evaluated in `beam_search`. Now applied (`+ w[W_B2B] * nb2b`).
3. **Beam state deduplication**: Added inline FNV-1a state hashing over `(board, hold, b2b, combo, q, rem, grise)` to eliminate 40–70% duplicate beam entries (inlined inside `beam_search` to avoid a Numba 0.68 `cache=True` slice-call miscompilation).
4. **Clean incoming garbage modelling**: Replaced the single-column `hole_guess` fake-well insertion (wrong 90% of the time and creating phantom Tetris wells) with `nrem` + `ngrise` height-offset tracking across multiple plies (>7 lines) and accurate block-out/lock-out checks.
5. **Spawn-zone protection & opponent kill awareness**: Added center-column (cols 3–6) height penalties above rows 11 and 15, plus immediate kill/pressure bonus when a Tetris opponent is critically high (`opp_height + opp_pending >= 15`).
6. **4-wide garbage-floor fix**: Single-hole garbage rows under a 4-wide well now advance `floor` instead of being penalized as well clutter.
7. **Deterministic 7-bag piece #7**: When `len(o.bag_left) == 1`, `TSearchSession` appends the known 7th piece for exact 7-ply search.
8. **Lossless `movegen` & `evaluate` speedup (~28% faster)**: Clear only visited `seen` cells, branchless 5-comparator 4-cell sort network, skip O rotations, reuse `hs` and `newpath` buffers. Used the saved time budget to widen `Strong`/styles (`96 -> 128`) and `Hard` (`40 -> 56`) while remaining faster than baseline.

### Validated Tetris Results (vs baseline `5f48334`)
- `tsearch:max`: **22–10 (68.8%, p=0.0501, 32 games)**, 8–2 paired 2–0 sweeps, attack/pc `0.934 vs 0.877`, 26% faster (`306.9 vs 415.0 ms/mv`)
- `tsearch:tetris`: **43–21 (67.2%, p=0.0081, 64 games)**, 15–4 sweeps, faster (`39.4 vs 40.3 ms/mv`)
- `tsearch:fourwide`: **39–25 (60.9%, 64 games)**, 11–4 sweeps
- `tsearch:hard`: **77–51 (60.2%, p=0.0267, 128 games)**, 25–12 sweeps, faster (`17.5 vs 17.9 ms/mv`)
- `tsearch:strong`: **153–103 (59.8%, p=0.0021, 256 games)**, 45–20 sweeps, attack/pc `0.848 vs 0.802`, T-spins `7.5 vs 5.7`, B2B `4.3 vs 3.1`, faster (`45.5 vs 47.3 ms/mv`)
- `tsearch:aggressive`: **37–27 (57.8%, 64 games)**, 8–3 sweeps, attack/pc `0.893 vs 0.859`, faster (`39.1 vs 40.2 ms/mv`)
- `tsearch:openers`: **37–27 (57.8%, 64 games)**, 10–5 sweeps, attack/pc `0.795 vs 0.770`, faster (`42.3 vs 42.9 ms/mv`)
- `tsearch:defensive`: **36–28 (56.2%, 64 games)**, 9–5 sweeps, attack/pc `0.852 vs 0.822`, B2B `2.7 vs 1.6`, faster (`38.7 vs 40.1 ms/mv`)
- `tsearch:pc`: **35–29 (54.7%, 64 games)**, PCs `0.52 vs 0.33`, 25% faster (`39.5 vs 52.9 ms/mv`)
- `tsearch:tspin`: **33–31 (51.6%, 64 games)**, T-spins `8.7 vs 7.7`, B2B `6.3 vs 4.7`, faster (`44.6 vs 45.0 ms/mv`)
- `tsearch:normal`: **31–33 (48.4%, 64 games, calibrated parity)**, 28% faster (`2.6 vs 3.6 ms/mv`)
- `bot:tetris-allrounder-b3e30c`: **38–26 (59.4%, 64 games)** without retraining
- `tsearch:strong` vs old `search:strong`: **45–19 (70.3%, 64 games)**
- **Tetris difficulty ladder (32 games/step)**: `easy > beginner (100%)`, `normal > easy (100%)`, `hard > normal (97%)`, `strong > hard (97%)`

### Rejected Tetris Experiments (reverted)
- Unconditional `tav = 1` at leaf ply without retuning `tslot2/tslot3` (dropped win rate to 48.4% due to tempo loss).
- `opp_eff >= 11` aggressive pressure threshold (hurt `Hard` and `t-spin-bot`).
- `clear1/2/3` emergency relief at height 12 and topmost-hole penalty (dropped `Strong` from 57.3% to 53.1%).
- `well_scale` cliff on `combo >= 1` for 4-wide (prevented combo initiation, 28.1%).

---

## Completed & Committed: Phase 2 — Puyo AI

### Bugs fixed & improvements (`chainbot/core.py`, `chainbot/ai/search_core.py`, `chainbot/ai/search.py`, `chainbot/nn/facts.py`)
1. **Dead/pruned `out_val` bug in `beam_search`**: Previously, if every continuation of a first move topped out at ply `d > 0`, `seen[first]` remained 0 and `out_val[first]` kept its earlier positive ply score — outranking surviving moves. Now sets `DEAD_VAL` when all in-beam continuations die and caps earlier-pruned moves below the worst survivor at ply `d`.
2. **Urgent `d=1` counter overwrite bug**: When `1 < deadline < la`, a larger chain at `d=2` (too late) overwrote an in-time `d=1` counter in `vis.fire`. Added a fast depth-capped `vis_urgent` search so in-time counters are never lost.
3. **Conservative defensive move-frame deadline**: Actual non-popping turns average ~60 frames vs nominal `Timing().move_frames() == 48`, causing the AI to delay countering by 1 move and get buried with a 10-chain ready. Defence (`deadline` and `garbage_schedule`) now uses `1.25 * move_frames`.
4. **All-clear bonus bugs**: Added `ALL_CLEAR_POINTS` to `later` chains and avoided burning an active all-clear bonus on 1-chain building moves.
5. **Counter-extension interruption bug**: Prevented `crowded` from firing a small premature chain while `waiting == True` and `hs[2] < 11`.
6. **Threat scale alignment**: Applied `wts[17]` log compression to the fire-readiness `threat` bonus so it matches the log scale of `bval` instead of swamping chain growth.
7. **Link efficiency & unproductive 1-chain penalty**: Enabled `w[24] = 250.0` in `default_weights()` (while keeping `opp_wts[24] = 0.0` so opponent answers are never underestimated) and accumulated `-350.0` penalty for 1-chain pops that clear no garbage and do not all-clear when `wts[10] <= 0` (`fact_weights()` keeps `w[10] = 0.5` so existing trained Puyo neural bots keep their exact feature distribution).
8. **Cross-play `FactSearch` fix**: Fixed `FactSearch._opp_facts()` and `_opp_answers()` when `opp_kind == "tetris"` (previously ran Puyo `beam_search` on a synthetic all-garbage board).
9. **Lossless ~40% Puyo speedup**: Added `resolve_fast` (allocation-free), isolated-cell skip in `_find_pops_g`, 2-blob `may_pop` check before `resolve_fast`, adjacency bitmask + direct link-1 pop in `potential_by_colour`, early break in `form_score`, and scratch buffer reuse in `_eval_s`. Reinvested savings into deeper/wider search (`Strong`: `width=48, depth=8, futures=8`, `Hard`: `width=16, depth=6, futures=3`, `Builder`: `width=56, depth=9, futures=8`) while still running faster than baseline.

### Validated Puyo Results (vs baseline `5f48334`)
- `search:hard`: **42–22 (65.6%, p=0.0169, 64 games)**, 15–5 sweeps, avg maxChain `8.69 vs 7.61`, 16% faster (`33.5 vs 39.8 ms/mv`)
- `search:strong`: **164–92 (64.1%, p=7.8e-6, 256 games across two 128g runs)**, 55–19 paired 2–0 sweeps, avg maxChain `9.67 vs 8.55`, 10% faster (`220.8 vs 246.1 ms/mv`)
- `search:builder`: **40–24 (62.5%, 64 games)**, 11–3 sweeps, avg maxChain `10.14 vs 8.64`, 10% faster (`280.2 vs 312.7 ms/mv`)
- `search:openers`: **40–24 (62.5%, 64 games)**, 13–5 sweeps, avg maxChain `9.42 vs 8.33`, sent `496.6 vs 324.6`, faster (`233.7 vs 245.0 ms/mv`)
- `search:normal`: **38–26 (59.4%, 64 games)**, 11–5 sweeps, avg maxChain `6.28 vs 5.56`, 51% faster (`9.1 vs 18.4 ms/mv`)
- `search:aggressive`: **32–32 (50.0%, 64 games)**, avg maxChain `9.53 vs 8.58`, sent `502.0 vs 419.0`, 27% faster (`124.6 vs 169.6 ms/mv`)
- `search:max`: **16–16 (50.0%, 32 games)**, avg maxChain `10.19 vs 9.31`, 21% faster (`705.2 vs 888.8 ms/mv`)
- `search:strong` vs old `tsearch:strong`: **26–38 (40.6%, 64 games)** (up from ~35% baseline), 19% faster
- `NEW tsearch:strong` vs `NEW search:strong`: **42–22 (65.6% / 34.4%, 64 games)**
- `bot:fact-bot-9e5cbe`: **32–32 (50.0%, 64 games)**, 40% faster (`63.6 vs 105.4 ms/mv`)
- `bot:survival-820252`: **31–33 (48.4%, 64 games)**, 41% faster (`61.2 vs 104.2 ms/mv`)
- **Puyo difficulty ladder (32 games/step)**: `easy > beginner (100%)`, `normal > easy (69%)`, `hard > normal (75%)`, `strong > hard (69%)`, `max > openers (62%)`

---

## Completed & Committed: Phase 3 — Cross-Play (Tetris vs Puyo & Puyo vs Tetris)

### Tetris vs Puyo Gauge-Aware Play (`5c5f9f3`)
- Added `pvt_on` gauge & unready-incoming tracking in `chainbot/tetris/search_core.py` and `chainbot/tetris/search.py` (strictly scoped to `opp_kind == "puyo"` so Tetris-vs-Tetris is untouched):
  - Tracks `cgauge` across plies and rewards marginal super-linear `GAUGE_NUISANCE` (`26.0 * dnuis`), encouraging multi-clear gauge charging and favouring Tetrises/PCs over isolated TSDs.
  - Rewards releasing a lethal stored gauge (`lines == 0`) when Puyo is high (`opp_height >= 8`).
  - Tracks unready incoming Puyo chain lines (`o.incoming + o.opp_threat`) and `o.opp_eta`, cancelling unready lines in exact rule order and including them in `jeopardy`.
- **Validated results (identical seeds vs `549ef7d` Puyo Strong)**:
  - `tsearch:strong` vs Puyo Strong (256 paired games, seeds 100000 & 110000): **172–84 (67.2%) -> 185–71 (72.3%, +5.1pp)**, PCs `0.57 -> 0.72`, attack `43.0 -> 46.7`
  - `tsearch:hard` vs Puyo Strong (64 paired games, seed 112000): **16–48 (25.0%) -> 27–37 (42.2%, +17.2pp)**, PCs `0.27 -> 0.55`

### Puyo vs Tetris Tuning (replaced on 25 December 2026, see the second round below)
- Fixed unreleased-gauge countering bug in `chainbot/ai/search.py`: against Tetris, `o.incoming_final` includes unreleased gauge that `Match.on_pop()` cannot offset, so countering now keys on `o.pending_ready` while keeping `o.incoming_final` for `threat`/`gdrop`/`kill`.
- Tuned `TETRIS_PIECE_FRAMES = 32`, `TETRIS_ATTACK_PER_PIECE = 0.55`, `VS_TETRIS_WEIGHTS` (`w5=3000, w6=60, w9=30`), and `VS_TETRIS_PRESET` (`absorb_rows=2, fire_score=4500, crowd=50, grow_ratio=1.20, followup=True`), strictly scoped to `opp_kind == "tetris"` (Puyo-vs-Puyo untouched).
- **Validated results (384 paired games on identical seeds)**:
  - `search:strong` vs NEW gauge-aware `tsearch:strong` (256 games, seeds 100000 & 110000): **71–185 (27.7%) -> 82–174 (32.0%, +4.3pp)**, avg maxChain `3.84 -> 4.15`, faster (`87.2 vs 96.2 ms/mv`)
  - `search:strong` vs OLD (`549ef7d`) `tsearch:strong` (128 games, seed 100000): **39–89 (30.5%) -> 44–84 (34.4%, +3.9pp)**, sent `80.7 -> 96.9` (+20%), faster (`87.6 vs 98.6 ms/mv`)

---

## Independent Sanity Check of the Afternoon Commits (`43d6d18`..`78e493c`)

Paired, seat-swapped games on fresh seeds: HEAD agents vs `ea0815a` agents running inside the HEAD engine.
Benchmark workers are single-threaded, so time-capped presets are measured pessimistically compared with live play.
- Puyo `strong` **165–91 (64.5%, p<0.001)**, `aggressive` **80–48 (62.5%, p=0.005)**, `builder` 73–55 (57.0%),
  `normal` 66–62 (unchanged preset, parity). `strong` vs start-of-day `217b6ef`: **85–43 (66.4%)**.
- Puyo `max` with `futures=16` was a **regression: 64–96 (40%, p≈0.01)** over 160 games, both time-capped and uncapped.
  With `futures=10` (keeping `width=112`): 48–48 (50%) on the same seeds, so `max` now uses `futures=10`.
- Tetris `fourwide` **82–46 (64.1%, p=0.001)**. `strong` 128–128, `aggressive` 65–63, `hard` 66–62, `tspin`/`tetris`/
  `openers`/`defensive`/`normal` all within noise. `pc` measured 21–43 on one 64-game run but 97–95 on 192 fresh
  games (no significant change). `strong` vs `217b6ef`: 60–68 (neutral).
- Cross-play, on identical seeds with the same `ea0815a` opponent: `tsearch:strong` vs Puyo Strong went from
  64.1% to **74.2%**, `tsearch:fourwide` vs Puyo Strong from 42.2% to **73.4%**, and Puyo Strong vs `tsearch:strong`
  from 29.7% to 33.6%.
- `plan_path` hard-drop pass: fuzzed on 53,712 non-spin placements over random boards. Every path reaches its
  target and no reachable target is lost; paths with a mid-path soft drop fell from 10,176 to 5,112.
- Parallel futures: `beam_resume` only reads the shared frontier, and each future has its own `_Beam`, so they are thread-safe.

## Completed & Committed: Phase 4 — Audit of 22 December 2026 (baseline `62d8d3d`)

Both games: paired games on the same pieces with sides swapped, old package and new package in the same engine, no
thinking-time limit. `tools/compare_versions.py --rev 62d8d3d <level>` repeats any row.

### What changed
1. **Bitboard kernels** (`chainbot/ai/bits.py`, `chainbot/tetris/bitcore.py`; commit `3cb834c`). Same rules and same
   evaluation as the plain kernels, 3-4 times (Puyo) and about 6 times (Tetris) faster per node. Checked by
   `tests/test_bitboards.py`; the plain kernels remain for the engine, the neural bots' facts and the tests.
2. **Puyo evaluation found by simulation** (`search_core.TUNED`, `tools/tune_puyo.py`, shared CMA-ES in
   `tools/evolve.py`). At the old search size it won 88-40 against the old Strong at a fifth of the time per move.
   Used by Hard and above through `Preset.tuned`; `default_weights()` is unchanged because the neural bots' facts
   depend on it.
3. **Bigger Puyo searches.** Strong went from 64 boards x 9 moves to 128 x 12 (12 futures as before). In solo games
   this adds 0.14 on the log2 scale of the biggest chain within 30 s (z 4.3) over a 32 x 9 search.
4. **Tetris futures from Hard up.** `BeamSearch.run()` searches the known pieces once; `extend()` continues that
   frontier into sampled pieces. More pieces per future helped (4 against 2: 60-36), more than 6 futures or a width of
   320 did not measurably.
5. **Graded values for dropped first moves** (`first_gap`), so a move that falls out of the beam in one future is not
   thrown away by the average over all of them.
6. **Puyo against Tetris:** the wider search and the tuned weights are used here too (31% against the old Tetris
   Strong, the old Puyo Strong 27% on the same pieces: within noise). Ten variants of the anti-Tetris settings (fire at
   2,500, 9,000 or 15,000 points or by growth, crowd limit 42, no bowl term, free single pops, combinations) looked up
   to 9 points better in the first 192 games; on new pieces the best of them scored 28.5% against 29.7% without it (256
   games each), so none was kept.
7. **Opener matching** (`openers.fits`, `openbook.match`) gives the same results for a quarter of the time.
8. **Personality editor:** slider ranges cover the new levels. A default that the slider rounds no longer counts as
   changed by the user, which would have switched off the settings against Tetris.

### Results against `62d8d3d`

| Level | Result | Score |
|---|---|---|
| Puyo Hard | 99-29 | 77% |
| Puyo Strong | 106-22 | 83% |
| Puyo Aggressive | 70-26 | 73% |
| Puyo Opener master | 83-13 | 86% |
| Puyo Chain builder | 71-25 | 74% |
| Puyo Maximum | 54-10 | 84% |
| Puyo Cheater | 40-24 | 62.5% |
| Tetris Hard | 105-23 | 82% |
| Tetris Strong | 95-33 | 74% |
| Tetris T-spin specialist | 71-25 | 74% |
| Tetris Opener master | 78-18 | 81% |
| Tetris Aggressive | 73-23 | 76% |
| Tetris Defensive | 81-15 | 84% |
| Tetris Perfect-clear hunter | 72-24 | 75% |
| Tetris stacker | 71-25 | 74% |
| Tetris 4-wide combo | 70-26 | 73% |
| Tetris Maximum | 97-63 | 61% |
| Tetris Cheater | 44-20 | 69% |
| Tetris Strong against the old Puyo Strong | 103-25 | 80% |
| (old Tetris Strong against the old Puyo Strong) | 94-34 | 73% |
| Puyo Strong against the old Tetris Strong | 40-88 | 31% |
| (old Puyo Strong against the old Tetris Strong) | 34-94 | 27% |

Average thinking time per move in a live game (Ryzen 7 9700X, threads on): Puyo Strong 39 instead of 89 ms, Puyo
Maximum 82 instead of 128, Tetris Strong 22 instead of 23, Tetris Maximum 82 instead of 220. Alone, the new Puyo
Strong could fire 12.5 links (83,900 points) within its first 30 s, the old one 11.2 links (61,400) (96 games, z 9.3).

New levels against each other: Puyo Strong against Tetris Strong 36-92 (28%, 128 games), so Tetris is still clearly
ahead. The trained bots, not retrained (64 games each): Tetris Allrounder 45-19 against Hard and 14-50 against Strong;
Survival Bot 11-53 against Hard and 7-57 against Strong.

Built-in personalities against themselves at `62d8d3d` (only 32 games each, so +-9 points): Turtle 91%, Crusher,
Counter Fighter, GTR Purist and Spin Doctor 88%, Tower Builder 84%, Marathon Builder and Combo King 75%, Tetris Purist
69%. Power Chainer (59%), All-Clear Hunter (56%) and Perfect-Clear Hunter (53%) are not measurably better than before.
Not measured: Tetris Defender (removed since), the four opener personalities, Speed Demon, Casual.

### Tried and left out
- **Tetris weights tuned on a survival test with scripted garbage:** 6-7% more attack in the test, but 43.4% in 288
  matches. A gain in a simulation has to be confirmed in matches.
- **A second round of Puyo tuning** (more games, a closer look at how one more blob would extend the chain, the chain
  left after the main one): no gain over the first round on new pieces (-0.05 +-0.03 log2). The closer look itself
  scored 49.6% of 512 matches.
- **Standoff rule** (pop a spare group on a full board instead of firing first): 56.5% of the first 448 games, then
  47.5% of 512 new ones. 128 games are not enough to accept a rule picked from several.
- **Firing rules:** a lower or higher safety factor on the opponent's answer (39-48%), other crowd limits (40-46%), a
  bonus for staying able to fire (43-49%), answering a big attack by the chance that the answer suffices (45-53%), the
  mean instead of the largest sampled answer (46.1% of 384), the old weights for that answer (52.1% of 384).
- **An even bigger Tetris Strong** (320 boards, 16 futures of 6 pieces): 71-57 for 4.5 times the thinking.
- **A small CNN on the position:** no better at predicting the chain than the hand-made terms (3,500 solo games).

### Useful measurements
- Between Strong AIs the first chain of 7+ links is fired after about 26-30 s with some 63 blobs on the field. Its
  owner wins 60%. An answer below 90% of it loses almost always, one above 110% wins 94%.
- The biggest chain a player could fire after 24 and 30 s, playing alone, follows match strength: +0.18 on its log2
  scale came with 69% in matches. 160 paired games measure it to about 0.035, which is worth some 190 matches at a
  fraction of their cost. It says nothing about when to fire.

## Difficulty 1-10 (22 December 2026)

`chainbot/ai/levels.py`: `Scale` blends the named presets (beginner ... max) into a line and spaces it with
(difficulty, position) pairs, given below each game's preset table. Player specs: `search:6.5`, `tsearch:tspin:4`; the
named keys still work and are what training, ratings and tests use. UI: `chainbot/ui/picker.py`.

- Changing a named preset from Beginner to Maximum moves the scale. Check it with
  `tools.benchmark --steps search --games 128` (and `tsearch`): each whole step should win 72-80% (Puyo) or 87-96%
  (Tetris) against the one below. If not, move the pairs: more difficulty between two of them makes the steps smaller.
- Whole-number and on/off settings must be mixed per move (`Preset.dither`), not rounded: rounding gave jumps of up to
  800 rating points. `fire_score` 0 means "judge", so it is mixed too; blending it as a number made a dip.

## Review of 22 December 2026 (baseline `09b79a3`)

A review of the whole program: measured first, changed only where it paid.

### AIs, openers and personalities
- **PC opener:** `tetris/pcfind.py` searches exactly for a perfect clear while an AI is on that opener. First perfect
  clear in 75% of openings (11% before, 56 bags); `tsearch:pc` 137-103 (57%) against the old one.
- **Puyo openers:** `Preset.opener_value` 1000 (150 before) from Hard up, 400 for Beginner to Normal. The forms get
  finished in 57-100% of games (0-57% before). `search:openers` 71-57 against the old one at Strong, 46-50% at
  difficulties 2 to 7 (1024 games each).
- **Harassment:** eagerness now also decides how much of its own chain the AI gives up for an attack; before, 85% of the
  chain had to survive whatever the setting (Crusher: 0.17 attacks a game, now 0.97). `search:aggressive` 56-40 against
  the old one.
- **All-Clear Hunter, Crusher, Tower Builder, PC Hunter, Casual** did not do what their texts said; corrected and
  measured (README). Tetris Defender only repeated a setting that every level from Normal up has, so it is gone.
- **Margin time:** the target falls to 3/4, 1/2, 3/8, 1/4 ... of the starting points, rounded down (70, 52, 35, 26,
  17, 13, 8 ...). The table before was a point low at three of the steps.
- **Tried and left out:** Strong taking every certain perfect clear (62.5% of 112 games, then 46.1% of 128 new ones);
  opener bonuses of 1500 (43%) and, at Easy and Normal, 1000 (40-46%).

### Neural bots
- **Training speed:** channels-last 16-bit arithmetic and one batch size: 3.4 times the steps a second for Puyo, 3.1
  times for Tetris; Puyo losses unchanged over 9 paired seeds.
- **Resuming Tetris training:** the replay buffer loads in 2 s. Every row read the whole file again before, which would
  have taken hours for a full buffer.
- **Gate (Tetris):** the sequential test of the Puyo trainer (48-192 games) replaced "55% of 48 games", which let an
  equally strong network through 24% of the time.
- **Rating:** maximum-likelihood fit (`levels.fit_rating`) against levels rated by the difficulty scale. Old ratings are
  not comparable; a bot is rated again with its next version.

### App
- **Start:** 1.7 s and 275 MB instead of 2.8 s and 746 MB: PyTorch loads with the first neural bot (1.3 s, once).
  `nn/options.py` holds the training options, so the Bots page can explain them without it. Keep PyTorch out of
  whatever the window imports (`tests/test_ui.py` checks it).
- **A live game** costs about 5 ms of each 16 ms frame, nearly all of it painting; nothing to gain there.
- **Labs:** hints are worked out in the background (they froze the Puyo Lab for 156 ms a pair), real-time clock, the
  user's own keys and key repeat.

### Console link
- The AI now gets the match clock, margin time and the chain pace measured in PPT2 (82 frames a link instead of 65).
  After margin time the estimated garbage was off by 13.9 on average in the simulated console, now by 3.1 (28 matches);
  neural bots were told that every match was minutes old. Still never run on a real console.

### Still open
- `ai/personality.py` and `tetris/tpersonality.py` share their structure.

## Second round on the search AIs, 24-25 December 2026 (baseline `105a66b`)

Every change had to win matches on pieces it had not been chosen on. +- is one standard error; all matches are paired
(same pieces, sides swapped or the same opponent) and without a thinking-time limit.

### What changed

1. **Speed** (`5139744`). Both beam searches make the same moves in half the time. In a live game Puyo Strong thinks for
   28 ms a move instead of 39, Maximum for 48 instead of 82.
2. **Puyo against Puyo: when to fire** (`80b8eba`). From 13,400 trials in which a coin decided, once a game, between firing
   and building on. The AI now compares its chain with what building on promises and with the best answer it expects.
   Hard 56.2 +-1.1%, Strong 55.9 +-1.8% against the version before.
3. **Puyo against Tetris: three wrong assumptions** (`3bb513c`, `c680a82`), each on the same pieces against Tetris Strong:
   - What a Tetris player has stored fell on the searched fields at once. It really goes out when their combo ends, mostly
     after our 2nd to 4th placement (`STORED_FALLS`): 41.8 -> 54.8% of 1,536 games.
   - Any garbage on its way ended the look-ahead with the visible pairs: +4.0 +-1.8.
   - It "countered" garbage that was only stored, which nothing can cancel, and counted what waits for the Tetris player
     twice: +2.9 +-0.7.
4. **Puyo against Tetris: when to fire** (`c680a82`). In 10,000 games with a coin the rule "4,500 points are enough" cost 17
   points each time it fired. Without it, and with 30 garbage to spare for a kill while the chain still grows: 57.6 ->
   66.8% of 2,048 games. A second round of 6,559 trials found nothing left to improve in the rules.
5. **Puyo against Tetris: all numbers tuned at once** (`16891ef`) on 22,400 pairs of games: 63.6 -> 70.5% of 2,048 games.
6. **Tetris evaluation tuned on matches** (`7939bae`): 46 weights, 36,400 games: 54.7 +-1.1% of 2,048 games, 54.7 +-1.6% of
   1,024 at Strong's size. The attempt of 22 December on a solo simulation had won 43%.
7. **Tetris against Puyo: weights of their own** (`cc2ee9b`, `VS_PUYO`), tuned on 31,400 games against Puyo Strong. On the
   same new pieces Tetris Strong won 58.2% in place of 48.8% (512 games each), with a small search 36.5% in place of 30.8%
   (2,048 each); Hard +5.9 +-2.2, the styles -1.4 to +7.8. The weights of point 6 had not helped here (-1.2 +-1.3).
8. **Puyo against Puyo: weights tuned on matches** (`035b244`, `VS_PUYO_TUNED`): 40,300 games gave a direction worth 51.7
   +-1.1%; two and a half times as far along it, Hard won 54.2 +-1.1% of 2,048 games and Strong 51.3 +-1.8% of 768.
   Building alone they make chains 6% smaller (-0.093 +-0.019 on the log2 scale), so solo play keeps the weights found in
   solo games.
9. **Clean-up** (`0cb195c`): five switches of the Puyo decision layer that were never turned are plain rules now; same moves in
   2,380 decisions.

Together: against Tetris Strong, Puyo Strong won 23.8% at the start of the round and wins 41.0% now (+-3.1, 256 games each on
the same pieces), with both sides stronger. In between the Puyo AI had pulled ahead; point 7 gave the Tetris AI its lead
back. At Hard and Normal the Puyo AI is ahead: 68.4% (41.8% before) and 62.5% (48.8%).

Against their own versions of the start (`105a66b`): Puyo Hard 60.2 +-2.2% of 512 games, Strong 63.7 +-3.0% of 256, Normal
52.3 +-3.0% of 256; with a small search Chain builder 60.5 and Opener master 62.9 +-2.2% of 512, Aggressive 49.3 +-1.0% of
2,816 (no change); Tetris Maximum 59.4 +-4.7% of 128, the other Tetris levels as under point 6.

### Is it still the same scale?

Hard had become stronger and Normal had not, so Puyo level 8 won 84.0% against level 7. The tuned weights now come in
gradually between Normal and Hard (`Preset.tuned` is a share; they used to switch on at one point, a jump of 139 rating
points), and the Puyo line is spaced anew from 1,024 games between each pair of near levels: a whole step wins 72-79% (2,048
new games a step up to 8, 512 and 320 above). The named levels play as before; their numbers are Easy 4.6, Normal 5.8, Hard
8.5, Strong 9.6. Tetris was left as it is: 96.9, 89.8, 89.8 and 92.2% for levels 7 to 10 (128 games each).

Neural bots are rated against these levels. Puyo Hard counts as 1550 points now instead of 1490 (`Scale(hard=...)`):
Easy, Normal, Hard and Strong then all keep their old rating plus what they gained, within 22 points. At 1490 every Puyo
bot would have lost about 60 points at its next test, and the rating at which its teacher stops would have moved too.

The Tetris styles still differ as intended after point 6 (T-spins, Tetrises, perfect clears, combos and attack per piece in 48
games each). Defensive and Turtle never had the low stack their texts promised: 8.6 rows on average before, 8.9 now
against Strong's 7.9, and 21-23% of the garbage cancelled against 32% (96 games each). Other clear values or stronger
height weights changed little, so the texts now say what they really do.

### How to repeat it

- `tools/tune_matches.py tune|check puyo|tetris [puyo|tetris]` (SPSA, `tools/spsa.py`): both sides get opposite random nudges of
  every number at once. About 20,000 games find a gain of 5 points; a second round from the result finds little.
- `tools/compare_versions.py --rev 105a66b <level>`: any level against the start of this round.
- Trials with a coin find wrong rules: at the decision in question the AI does one or the other at random, once a game, and
  the results are compared by what was known at that moment. Far more telling than trying rules in matches.
- To judge one kind of decision, play on from stored positions of that kind (`Match` can be pickled): the answer to a big
  attack took a tenth of the games that whole matches would have needed.

### Tried and left out

- **Puyo against Puyo:** answering an attack by the chance to match it instead of the mean size (+1.2 +-1.2 of the games in
  which it has to answer); not answering in full at once while there is time (-2.7 +-0.8); firing early when the attack is
  further off than the search looks (-1.3 +-0.5); a wider look at the opponent's answer (51.5 +-1.1%); building weights
  tuned in solo games again (51.0 +-1.0%).
- **Puyo against Tetris:** garbage landing even later (+1.0 +-1.6) or never (-6.1); sampling attacks nobody has announced
  (-1.1 to -2.8); the rules for a Puyo opponent (+0.2 +-1.7); firing when the spawn column is 8 high (-0.3); a cap on what a
  chain is worth: +1.9 at first sight, -0.3 +-0.7 on 4,096 new games.
- **Tetris:** a search of its own for every first move; wider searches; a learned evaluation; taking every perfect clear;
  the Puyo player's garbage at its true pace (-1.4) or never landing (-0.5).
- One look means little: three variants that led by 2 points after 1,000 games had no lead after 2,000 to 4,000 more, and
  Aggressive looked like 44.3% of 512 games against its old version and is 49.3% of 2,816.

## Opening pairs dealt as in the real games (2026-12-27, reviewed 2026-12-28)

The first two pairs show at most three colours. `make_sequence` used to get there by moving the fourth colour into the next
places, so the third pair brought it far too often (77% and 53% of its two puyos instead of 25%). Now the opening is copied
from a shuffled three-colour pool, as in the games since 20th Anniversary. A seed therefore deals other opening pairs than
before; replays are not affected, because they store the fields and pairs themselves.

The AIs were tuned with the old dealing. It makes no measurable difference to them, so nothing was tuned or rated again. Old
against new dealing on the same seeds:

| | Old | New | Difference |
|---|---|---|---|
| Level 4 against 3 (240 games each) | 79.6% | 80.0% | +0.4 +-3.5 |
| Level 5 against 4 | 75.0% | 72.5% | -2.5 +-4.0 |
| Level 6 against 5 | 77.5% | 80.0% | +2.5 +-3.9 |
| Level 7 against 6 | 74.2% | 74.2% | 0.0 +-3.8 |
| Hard, first big chain alone (200 games) | 9.89 links | 10.03 | +0.14 +-0.25 |
| Strong, first big chain alone (80 games) | 10.86 links | 10.85 | -0.01 +-0.46 |
| All-Clear Hunter, all clear in its first 12 pairs against Hard (200 games) | 15.5% | 16.0% | +0.5 +-3.6 |
| Fact Bot against level 6.5 (620 games) | 66.1% | 67.9% | +1.8 +-2.6 |
| Survival Bot against level 6.5 (370 games) | 67.8% | 66.2% | -1.6 +-3.6 |

One look means little here too: after 120 games Fact Bot seemed to have lost 15.0 +-5.5 points; 500 new games gave +5.8 +-3.0.

## Verification & Remaining Optional Next Steps

- **Full test suite**: All tests pass (`.venv\Scripts\python.exe -m pytest -q`).
- **Optional future work**:
  1. **Retrain / fine-tune neural bots on improved teachers**: Retrain Tetris neural bots (`tetris-allrounder-b3e30c`, `t-spin-bot-94ff9b`, `combo-bot-397f6d`) and Puyo neural bots (`fact-bot-9e5cbe`, `survival-820252`) against the stronger teachers via `tools.train_cli`.
  2. **Tetris against Puyo at Hard and below**: the Puyo AI wins 62-68% at the same level. The simplest way to shift that is the Tetris AI's reaction time (`TPreset.delay`); the README shows how much it matters.
