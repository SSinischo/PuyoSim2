# Tetris work: state and next steps

Done and committed: Tetris game (rules, kernel, engine, cross-play with Puyo, measured PPT2 timing), Tetris search AI
with levels and styles, real-input steering, UI (fields, hold/next, gauge, hints, replays), settings tab, Tetris
personalities, Puyo "Against Tetris" vertical defence (on from Normal up), Puyo bots practise against Tetris,
Tetris neural bots with search facts (feature set 2), README section "Tetris (falling blocks)".

Second round (from the user's testing):
- Time costs: placements a hard drop cannot reach cost time; a T that clears nothing is wasted even when it twists
  (no more line-less mini T-spins). New Strong vs previous Strong: 62%. A flat value per line sent (attack=40)
  did not help (50%).
- 4-wide rebuilt: build target 15 rows, clutter penalty from the well's floor (above garbage). 100% / 98% vs
  Easy / Normal, 48% vs the previous 4-wide, 16% vs Strong (garbage during the build is its weakness).
- T-spin specialist: open-column triple-structure credit + precise complete-triple detector + bigger triple and
  back-to-back values: 53% vs the previous T-spin style, 88% vs Puyo Strong (67% before), 42% vs new Strong.
  Crediting covered/precise triple structures while building gave 1.2-1.5 triples a game but lost tempo (34-42%).

Bots in data/bots: tetris-allrounder-b3e30c (teacher Strong), t-spin-bot-94ff9b (teacher T-spin, reset and
retrained on the new teacher), combo-bot-397f6d (teacher 4-wide, reset and retrained). Training resumes from the Bots
page or `.venv\Scripts\python -m tools.train_cli --bot <id> --games N`.

Third round (overnight, 2026-11-20): evaluation tuned by simulation (tools/tune_tetris.py; tuned beat defaults 57%
over 256 games), Replay player level (measured top player: 1.48 pieces/s average, 2.07 peak, 0.2-0.35 lines/piece),
bots retrained: Allrounder 88% vs Replay player and 75% vs Puyo Strong, T-Spin Bot 81% / 69%, Combo Bot 39% / 44%.
Fixed: `train_cli --new --teacher` had given every Tetris bot Strong's facts. UI: seats on two lines, Statistics
section, game-over stats in the log and replays.

Fourth round (2026-11-20, from the user's testing):
- Hold / rotate pressed during a line clear or the entry delay were dropped; now buffered (initial hold / rotation,
  Tetris engine buffer_inputs, applied at spawn).
- Mirror games: Tetris search picks among placements within 0.5% of the best (Strong 55% vs without, 128 games);
  Tetris bots pick within 0.02, and 1.5 for the first 4 pieces (25/25 identical self-games before). Puyo search
  has the same option (Preset.variety) but off: Strong already never mirrors (0/32) and 0.5% scored 43%.
- Slips (weaker levels) are a top-6 placement and only below 10 rows: 2 of the user's 5 wins against Normal were
  random slips at 14-17 rows.
- Puyo openers (forms.OPENERS, 14 Puyo Nexus forms; Opener master level; opener choice in personalities). They
  change the style, not the strength (42-59% vs Strong), so no existing level uses them.

Fifth round (2026-11-20): Tetris openers (chainbot/tetris/openers.py, openers.json from
tools/build_tetris_openers.py; 21 openers from four.lol fumens and Hard Drop diagrams, 590 stage templates). Search
weight "opener" per placement that stays on a template; on (250) for Hard / Strong / T-spin, PCO-only for PC,
Opener master (1000); Maximum without (46.9%). Neutral for the search levels (49-54%). Bots: opener facts and
following the teacher's opener search both measured 36-48% against themselves without, so the bot setting
"openers" (Play named openers) is off by default and fact_preset strips the opener term. Bot backups from before
the experiment were restored (a 600-game fine-tune on opener facts promoted nothing).

Still to do / ideas:
1. Benchmark the bots (`tools.benchmark --a bot:<id> --b tsearch:strong --games 64`, `--b search:strong`) after
   training, and record the numbers in the README.
2. 4-wide against garbage: start the combo early when an attack is coming; hold a residual-friendly piece.
3. Self-play promotions are slow (tests at 52-54% against a 55% gate): more test games or a lower gate.
4. Openers for bots: train a bot from scratch with the Opener master teacher and opener facts (needs the
   value facts normalised without the opener credit). Tetris in switchlink.

Sixth round (2026-11-24, from the user's testing: "the 4-wide bot thinks ~300 ms before every piece; the opener bot
does not follow the classical openings"):
- Opening book (chainbot/tetris/openbook.py, openbook.json from tools/build_openbook.py): openers as slots (exact
  piece cells), validated buildable with the move generator, followed by a small search over the known pieces with
  hold; stateless matching (field = X cells + whole slots, cleared rows allowed), so it transposes between openers
  and works for hints. Follow modes: off / suited (Hard, Strong, T-spin, PC=PCO) / always (Opener master, or any
  AI when the user picks an opener). Default repertoire = Hard Drop wiki openers (openbook.CLASSIC).
- Book and 4-wide build moves carry extra["fast"]: AIController (and tools/benchmark.py) use fast_delay_frames
  (a third of the level's delay) for them.
- 4-wide builder (chainbot/tetris/fourwide.py): residual + clean 3-wide towers by stacking rules, beam over the
  known pieces; the search plays once the combo starts / garbage comes / towers reach 16. Used by the 4-wide level
  and combo bots (teacher fourwide).
- UI: per-seat opener box (settings p1_opener / p2_opener), label on the field with the opener and progress,
  faint outline of the remaining slots with hints + plan preview.
- The working tree had uncommitted UI work from 2026-11-23 (themes, untimed ratios, popups); it was left
  uncommitted, and this round's commits staged only its own hunks.

Seventh round (2026-12-22, "do a complete audit of both strategies"): bitboard kernel (bitcore.py, about 6 times faster),
sampled futures from Hard up (BeamSearch.run once, extend per future), graded values for first moves that drop out
of the beam, cheaper opener matching. Every level from Hard up beats its previous version (61-84%). Numbers, method
and what was tried and left out: HANDOFF_AI_IMPROVEMENTS.md, Phase 4.
