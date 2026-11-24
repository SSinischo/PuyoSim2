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

### Puyo vs Tetris Tuning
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

## Verification & Remaining Optional Next Steps

- **Full test suite**: All tests pass (`.venv\Scripts\python.exe -m pytest -q`).
- **Optional future work**:
  1. **Retrain / fine-tune neural bots on improved teachers**: Retrain Tetris neural bots (`tetris-allrounder-b3e30c`, `t-spin-bot-94ff9b`, `combo-bot-397f6d`) and Puyo neural bots (`fact-bot-9e5cbe`, `survival-820252`) against the stronger teachers via `tools.train_cli`.
  2. **Tetris weight re-tuning (`tools/tune_tetris.py`)**: Re-run evolutionary weight tuning (`DEFAULT_WEIGHTS`, `STYLES["tspin"]`, `STYLES["fourwide"]`) on top of the upgraded `beam_search` (including testing bag-aware `tav` with retuned `tslot2/tslot3`).
  3. **Update `README.md` / `HANDOFF_TETRIS.md`**: Record updated benchmark numbers once any optional retraining is done.
