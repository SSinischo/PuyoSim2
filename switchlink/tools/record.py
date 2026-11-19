"""Record the picture source to a video file, for calibrating and testing recognition offline.

    .venv\\Scripts\\python -m switchlink.tools.record clip.mp4 --seconds 60       the camera in the saved config
    .venv\\Scripts\\python -m switchlink.tools.record clip.mp4 --device 1 --backend msmf
    .venv\\Scripts\\python -m switchlink.tools.record sim.mp4 --sim --seconds 20   the simulated console (for trying the tools)
"""
from __future__ import annotations

import argparse
import time

import cv2

from chainbot.ai.search import SearchAI

from ..capture import CameraSource
from ..config import Config
from ..sim import SimGame, Camera


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--sim", action="store_true", help="record the simulated console instead of a camera")
    ap.add_argument("--sim-camera", action="store_true", help="... seen through the simulated camera")
    args = ap.parse_args()
    cfg = Config.load()["capture"]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    if args.sim:
        game = SimGame(seed=3, opponent=SearchAI("easy", seed=2))
        from chainbot.ai.controller import AIController
        me = AIController(SearchAI("easy", seed=1), 0, interval=3)
        cam = Camera() if args.sim_camera else None
        writer = cv2.VideoWriter(args.out, fourcc, 60.0, (1280, 720))
        n = int(args.seconds * 60)
        for _ in range(n):
            if game.pre > 0:
                game.tick()
            else:
                # both sides are played by ChainBot AIs here; nothing is read from the picture
                m = game.match
                me.update(m)
                game.opp.update(m)
                m.tick()
                m.events.clear()
            screen = game.render()
            writer.write(cam.shoot(screen) if cam else screen)
        writer.release()
        print(f"wrote {args.out}: {n} frames of the simulated console")
        return
    src = CameraSource(cfg["device"] if args.device is None else args.device, cfg["width"], cfg["height"], cfg["fps"],
                       args.backend or cfg["backend"])
    print("recording from", src.name)
    writer = cv2.VideoWriter(args.out, fourcc, src.fps or 30.0, src.size)
    t0 = time.perf_counter()
    n = 0
    try:
        while time.perf_counter() - t0 < args.seconds:
            frame, _t = src.read()
            if frame is not None:
                writer.write(frame)
                n += 1
    finally:
        writer.release()
        src.close()
    print(f"wrote {args.out}: {n} frames in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
