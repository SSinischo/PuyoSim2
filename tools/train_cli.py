"""Train a neural bot without the app (same trainer, same checkpoints). Ctrl+C stops and saves.

Examples (from the project folder):
  .venv\\Scripts\\python -m tools.train_cli --new "Night bot" --size medium --games 20000
  .venv\\Scripts\\python -m tools.train_cli --bot <bot id> --games 5000
  .venv\\Scripts\\python -m tools.train_cli --list
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chainbot.nn.store import BotStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--new", help="create a bot with this name and train it")
    ap.add_argument("--size", default="medium", choices=["small", "medium", "large"])
    ap.add_argument("--game", default="puyo", choices=["puyo", "tetris"], help="what a new bot plays")
    ap.add_argument("--teacher", help="Tetris bots: the search preset it imitates (strong, tspin, tetris, pc, ...)")
    ap.add_argument("--bot", help="id of an existing bot")
    ap.add_argument("--games", type=int, help="self-play games for this run (training budget)")
    ap.add_argument("--no-user", action="store_true", help="do not learn from the user's replays")
    ap.add_argument("--no-search", action="store_true", help="no bootstrap from search-AI games")
    ap.add_argument("--no-selfplay", action="store_true")
    ap.add_argument("--data", help="data folder (default: the app's data folder)")
    args = ap.parse_args()
    base = Path(args.data) if args.data else None
    store = BotStore(base)
    if args.list:
        for m in store.list():
            print(f"{m['id']:32s} {m['name']:24s} rating {m.get('rating', 0):6.0f}  v{m['best']}  {m.get('games', 0):,} games")
        return
    if args.new:
        settings = dict(teacher=args.teacher) if (args.game == "tetris" and args.teacher) else None
        bot = store.create(args.new, args.size, settings=settings, game=args.game)["id"]
        print("created", bot)
    elif args.bot:
        bot = args.bot
    else:
        ap.error("give --new NAME, --bot ID or --list")

    def upd(m):
        s = m["settings"]
        if args.games:
            s["budget_games"] = args.games
        s["learn_user"] = not args.no_user
        s["learn_search"] = not args.no_search
        s["selfplay"] = not args.no_selfplay
        if args.teacher:
            s["teacher"] = args.teacher
    store.update_meta(bot, upd)

    meta = store.load_meta(bot)
    if meta.get("game") == "tetris":
        from chainbot.ai.search import warmup as w1
        from chainbot.tetris.search import warmup as w2
        from chainbot.tetris.train import TTrainer as Trainer
        w1()
        w2()
    else:
        from chainbot.nn.train import Trainer
    stop, pause = threading.Event(), threading.Event()
    opts = {"resume_budget": not args.games}
    tr = Trainer(base, bot, opts, pause, stop)
    th = threading.Thread(target=tr.run, daemon=True)
    th.start()
    last = None
    try:
        while th.is_alive():
            time.sleep(2.0)
            p = store.read_progress(bot)
            line = (f"[{p.get('status', '?')}] {p.get('stage', '')} | games {p.get('run_games', 0)}/{p.get('budget', 0)} "
                    f"steps {p.get('steps', 0)} rating {p.get('rating', 0):.0f} v{p.get('best', 0)} "
                    f"loss p {p.get('loss_p', 0):.3f} v {p.get('loss_v', 0):.3f} chain {p.get('chain', 0):.1f} "
                    f"{p.get('gps', 0):.1f} games/s")
            if line != last:
                print(line, flush=True)
                last = line
    except KeyboardInterrupt:
        print("stopping (saving checkpoint)...")
        stop.set()
        th.join(60)
    meta = store.load_meta(bot)
    print(f"done: {meta['name']} v{meta['best']} rating {meta.get('rating', 0):.0f}, presets {meta.get('presets')}")


if __name__ == "__main__":
    main()
