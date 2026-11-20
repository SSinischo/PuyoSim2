# Tetris work: state on 2026-11-19 (paused at the user's request)

Done and committed: Tetris game (rules, kernel, engine, cross-play with Puyo, measured PPT2 timing), Tetris search AI
with levels and styles, real-input steering, UI (fields, hold/next, gauge, hints, replays), settings tab, Tetris
personalities, Puyo "Against Tetris" vertical defence (on from Normal up), Puyo bots practise against Tetris,
Tetris neural bots with search facts (feature set 2), README section "Tetris (falling blocks)".

Bots in data/bots (bot.json, metrics and versions are tracked by git; buffers are not):
- tetris-allrounder-b3e30c: v2, rating 1411, 576/1500 self-play games, interrupted (Resume on the Bots page or
  `.venv\Scripts\python -m tools.train_cli --bot tetris-allrounder-b3e30c`)
- t-spin-bot-94ff9b: v3, rating 1411, 400 games, finished
- combo-bot-397f6d: stopped during imitation (expert.npz kept locally): resume with
  `.venv\Scripts\python -m tools.train_cli --bot combo-bot-397f6d --games 400`

Still to do:
1. Finish Combo Bot; benchmark the three bots (`tools.benchmark --a bot:<id> --b tsearch:strong --games 64`,
   and `--b search:strong`) and put the numbers in the README bot paragraph.
2. Fine-tuning ideas: lower the promotion gate or play more test games (tests sit at 52-54%); give self-play more
   Puyo opponents; the 4-wide and Tetris-stacker styles are weaker than Strong (27%, 33%).
3. Not done: an opening book (the fumen codes found on four.lol were continuation boards, not opener bases);
   Tetris in the console link (switchlink reads Puyo only).
