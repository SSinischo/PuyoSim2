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
- `tsearch:strong`: **153–103 (59.8%, p=0.0021, 256 games)**, 45–20 paired 2–0 sweeps, attack/pc `0.848 vs 0.802`, T-spins `7.5 vs 5.7`, B2B `4.3 vs 3.1`, faster (`45.5 vs 47.3 ms/mv`)
- `tsearch:hard`: **77–51 (60.2%, p=0.0267, 128 games)**, 25–12 sweeps, faster (`17.5 vs 17.9 ms/mv`)
- `tsearch:tetris`: **43–21 (67.2%, p=0.0081, 64 games)**, 15–4 sweeps
- `tsearch:fourwide`: **39–25 (60.9%, 64 games)**, 11–4 sweeps
- `tsearch:pc`: **35–29 (54.7%, 64 games)**, PCs `0.52 vs 0.33`, 25% faster (`39.5 vs 52.9 ms/mv`)
- `tsearch:tspin`: **33–31 (51.6%, 64 games)**, T-spins `8.7 vs 7.7`, B2B `6.3 vs 4.7`
- `bot:tetris-allrounder-b3e30c`: **38–26 (59.4%, 64 games)** without retraining
- `tsearch:strong` vs old `search:strong`: **45–19 (70.3%, 64 games)**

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
- `search:strong`: **164–92 (64.1%, p=7.8e-6, 256 games across two 128g runs)**, 55–19 paired 2–0 sweeps, avg maxChain `9.67 vs 8.55`, faster (`220.8 vs 246.1 ms/mv`)
- `search:hard`: **42–22 (65.6%, p=0.0169, 64 games)**, 15–5 sweeps, avg maxChain `8.69 vs 7.61`, faster (`33.5 vs 39.8 ms/mv`)
- `search:builder`: **40–24 (62.5%, 64 games)**, 11–3 sweeps, avg maxChain `10.14 vs 8.64`, faster (`280.2 vs 312.7 ms/mv`)
- `search:aggressive`: **32–32 (50.0%, 64 games)**, avg maxChain `9.53 vs 8.58`, 27% faster (`124.6 vs 169.6 ms/mv`)
- `search:strong` vs old `tsearch:strong`: **26–38 (40.6%, 64 games)** (up from ~35% baseline), 19% faster
- `bot:fact-bot-9e5cbe`: **32–32 (50.0%, 64 games)**, 40% faster (`63.6 vs 105.4 ms/mv`)
- `bot:survival-820252`: **31–33 (48.4%, 64 games)**, 41% faster (`61.2 vs 104.2 ms/mv`)

---

## What Is Left / Next Steps

1. **Full test-suite completion**: Run `.venv\Scripts\python.exe -m pytest -q` to verify all ~166 tests pass end-to-end (targeted Puyo & Tetris tests passed; full suite was still running in background at wrap-up).
2. **Retrain / fine-tune neural bots on improved teachers**:
   - Tetris neural bots (`tetris-allrounder-b3e30c`, `t-spin-bot-94ff9b`, `combo-bot-397f6d`) can be retrained with `tools.train_cli` against the stronger Tetris teacher (note: `t-spin-bot-94ff9b` dipped slightly to ~42–44% pre-retraining due to `search_facts` distribution shift from clean garbage & `W_B2B` and will benefit from fine-tuning/retraining).
   - Puyo neural bots (`fact-bot-9e5cbe`, `survival-820252`) now run ~40% faster and can be retrained against the stronger Puyo `Strong` / `Planner` teachers and tested against the new Tetris AI.
3. **Tetris weight re-tuning (`tools/tune_tetris.py`)**: Re-run evolutionary weight tuning (`DEFAULT_WEIGHTS` and `STYLES["tspin"]`, `STYLES["fourwide"]`) on top of the fixed `beam_search` (dedupe, `W_B2B`, clean `grise`, bag-1 hold). Especially worth re-testing bag-aware `tav` (`T in bag_left`) paired with retuned `tslot2/tslot3` weights.
4. **Tetris vs Puyo gauge-aware play**: In `chainbot/tetris/search_core.py`, Tetris still evaluates using Tetris-vs-Tetris attack tables even when `opp_kind == "puyo"` and ignores `o.gauge` (super-linear `GAUGE_NUISANCE`) and `o.incoming` / `o.opp_threat` from a popping Puyo chain.
5. **Puyo vs Tetris tuning**: Now that `NEW search:strong` beats `OLD tsearch:strong` 40.6% (up from ~35%), tune `VS_TETRIS_WEIGHTS` and fast-counter thresholds specifically against the new `tsearch:strong`.
6. **Puyo `Aggressive` & `Max` validation**: Benchmark `search:max` and `tsearch:max` head-to-head against baseline (skipped to save time), and tune `aggressive` harassment thresholds (`harass_min`, `fire_score`) if desired.
7. **Update `README.md` / `HANDOFF_TETRIS.md`**: Record updated benchmark ladder numbers once any remaining neural bot retraining is finished.
