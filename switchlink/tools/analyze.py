"""Run the recognition over a recorded video or a single picture and print what it sees.

    .venv\\Scripts\\python -m switchlink.tools.analyze clip.mp4
    .venv\\Scripts\\python -m switchlink.tools.analyze shot.png --dump debug.png
    .venv\\Scripts\\python -m switchlink.tools.analyze clip.mp4 --every 30 --max 600

Uses the saved config (corners, layout, colours). For a video it prints every spawn it detects
with the board and the pairs; this is the quickest way to judge a calibration without the console.
--dump writes the rectified frame with the recognised class of every cell drawn on it.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from chainbot.rules import W, VIS

from ..config import Config
from ..layout import Layout
from ..tracker import GameTracker
from ..vision import Rectifier, ColorModel, Reader

LETTER = {0: ".", 1: "R", 2: "G", 3: "B", 4: "Y", 5: "P", 6: "#", -1: "?"}
DOT = {0: (60, 60, 60), 1: (60, 60, 230), 2: (80, 200, 80), 3: (230, 120, 50), 4: (40, 210, 240), 5: (200, 70, 170),
       6: (190, 190, 190), -1: (255, 0, 255)}


def board_text(cells):
    return "\n".join("   " + "".join(LETTER[int(cells[x, y])] for x in range(W)) for y in range(cells.shape[1] - 1, -1, -1))


def annotate(canon, layout, reading):
    img = canon.copy()
    h, w = img.shape[:2]
    for pl, pr in zip(layout.players, reading.players):
        x0, y0, x1, y1 = pl.field
        cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (245, 157, 91), 1)
        for x in range(W):
            for y in range(VIS):
                r = pl.cell_rect(x, y)
                c = (int((r[0] + r[2]) / 2 * w), int((r[1] + r[3]) / 2 * h))
                cv2.circle(img, c, 5, DOT[int(pr.cells[x, y])], -1)
                cv2.circle(img, c, 5, (0, 0, 0), 1)
        for pair, kinds in zip(pl.next, pr.next):
            for key, k in zip(("axis", "partner"), kinds):
                r = pair[key]
                cv2.rectangle(img, (int(r[0] * w) - 3, int(r[1] * h) - 3), (int(r[2] * w) + 3, int(r[3] * h) + 3), DOT[k], 2)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--dump", default="", help="write an annotated picture of the last frame analysed")
    ap.add_argument("--every", type=int, default=0, help="also print the raw reading every N frames")
    ap.add_argument("--max", type=int, default=0, help="stop after this many frames")
    args = ap.parse_args()
    cfg = Config.load()
    rect = Rectifier(cfg["screen"]["corners"])
    layout = Layout.load(cfg["layout"])
    reader = Reader(layout, ColorModel(cfg["colors"]))
    tracker = GameTracker(cfg["tracker"], side=cfg["bot"]["side"])
    print(f"layout {layout.name} (verified: {layout.verified})")

    still = cv2.imread(args.path)
    cap = None if still is not None else cv2.VideoCapture(args.path)
    if still is None and not cap.isOpened():
        raise SystemExit(f"cannot read {args.path}")
    fps = 30.0 if cap is None else (cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = 0
    canon = reading = None
    unknown = 0
    while True:
        if cap is None:
            frame = still if n == 0 else None
        else:
            ok, frame = cap.read()
            frame = frame if ok else None
        if frame is None or (args.max and n >= args.max):
            break
        canon = rect.warp(frame)
        reading = reader.read(canon, n / fps)
        unknown += int(sum((p.cells == -1).sum() for p in reading.players))
        for kind, who, pair in tracker.update(reading):
            if kind != "spawn":
                continue
            tr = tracker.me if who == 0 else tracker.opp
            print(f"t={n / fps:7.2f}s  {'our' if who == 0 else 'their'} spawn #{tr.turn}: pair {pair}, queue {tr.queue}")
            if who == 0:
                print(board_text(tr.board[:, :VIS]))
        if cap is None or (args.every and n % args.every == 0):
            for i, p in enumerate(reading.players):
                print(f"frame {n}, field {i + 1}: next {p.next}, mean confidence {float(np.mean(p.conf)):.2f}")
                print(board_text(p.cells))
        n += 1
    print(f"{n} frames, {unknown} cell readings unknown, our spawns {tracker.me.turn}, their spawns {tracker.opp.turn}, "
          f"spawns without a clean board {tracker.me.stale}")
    if args.dump and canon is not None:
        cv2.imwrite(args.dump, annotate(canon, layout, reading))
        print(f"wrote {args.dump}")


if __name__ == "__main__":
    main()
