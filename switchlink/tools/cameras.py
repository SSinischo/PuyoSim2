"""List the cameras / capture cards the PC can open and save one frame from each.

    .venv\\Scripts\\python -m switchlink.tools.cameras
    .venv\\Scripts\\python -m switchlink.tools.cameras --backend msmf --max 6 --out data\\switch
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from chainbot.paths import data_dir

from ..capture import CameraSource


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="", choices=["", "dshow", "msmf", "any"], help="default: try all three")
    ap.add_argument("--max", type=int, default=5, help="highest device index to try")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--out", default="", help="folder for the snapshots (default data/switch)")
    args = ap.parse_args()
    out = Path(args.out) if args.out else data_dir() / "switch"
    out.mkdir(parents=True, exist_ok=True)
    found = 0
    for i in range(args.max + 1):
        src = None
        for backend in ([args.backend] if args.backend else ["any", "dshow", "msmf"]):
            try:
                src = CameraSource(i, args.width, args.height, args.fps, backend)
                print(f"device {i}: opened with backend {backend}")
                break
            except Exception as e:
                print(f"device {i}: not available with backend {backend} ({e})")
        if src is None:
            continue
        frame = None
        for _ in range(20):                    # the first frames of many devices are black
            f, _t = src.read()
            if f is not None:
                frame = f
        src.close()
        if frame is None:
            print(f"device {i}: opened as {src.name} but delivered no picture")
            continue
        found += 1
        path = out / f"camera_{i}.png"
        cv2.imwrite(str(path), frame)
        print(f"device {i}: {src.name}, mean brightness {frame.mean():.0f}, snapshot {path}")
    if not found:
        print("No device delivered a picture. Check that the camera or capture card is plugged in and that no other "
              "program (OBS, a browser tab, the vendor's viewer) is holding it.")


if __name__ == "__main__":
    main()
