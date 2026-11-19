"""Press buttons on the console from the keyboard, to check the controller path and the mapping.

    .venv\\Scripts\\python -m switchlink.tools.pad                  uses the controller in the saved config
    .venv\\Scripts\\python -m switchlink.tools.pad --serial COM5
    .venv\\Scripts\\python -m switchlink.tools.pad --tcp 192.168.1.50:8900
    .venv\\Scripts\\python -m switchlink.tools.pad --dry             prints the frames instead of sending

Type a line and press Enter:
    A            tap a pad button (names: A B X Y L R ZL ZR PLUS MINUS HOME CAPTURE LCLICK RCLICK
                 DPAD_UP DPAD_DOWN DPAD_LEFT DPAD_RIGHT)
    left         tap a game action through the configured map (left right down cw ccw)
    hold A 500   hold for 500 ms
    A+B          several at once
    seq left left cw      taps with the bot's own tap and gap timing
    q            quit (everything is released)
"""
from __future__ import annotations

import argparse
import time

from ..config import Config
from ..controller import Controller, NullBackend, SerialBackend, TcpBackend, ALL_BUTTONS, ACTIONS, encode_state, make_controller


class PrintBackend(NullBackend):
    name = "dry run"

    def send(self, buttons):
        print(f"   -> {sorted(buttons)}   frame {encode_state(buttons).hex(' ')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serial", default="")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--tcp", default="")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    cfg = Config.load()
    cmap = cfg["controller"]["map"]
    if args.dry:
        ctrl = Controller(PrintBackend(), cmap, keepalive_ms=0)
    elif args.serial:
        ctrl = Controller(SerialBackend(args.serial, args.baud), cmap)
    elif args.tcp:
        host, _, port = args.tcp.partition(":")
        ctrl = Controller(TcpBackend(host, int(port or 8900)), cmap)
    else:
        ctrl = make_controller(cfg["controller"])
        if getattr(ctrl, "error", None):
            print("could not open the configured controller:", ctrl.error)
    print("controller:", ctrl.status())
    print("map:", cmap)
    tap = cfg["inputs"]["tap_ms"] / 1000.0
    gap = cfg["inputs"]["gap_ms"] / 1000.0

    def buttons_of(word):
        out = set()
        for part in word.split("+"):
            part = part.strip()
            if part.lower() in ACTIONS:
                out.add(cmap[part.lower()])
            elif part.upper() in ALL_BUTTONS:
                out.add(part.upper())
            else:
                raise ValueError(f"unknown button or action: {part}")
        return out

    try:
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line.lower() in ("q", "quit", "exit"):
                break
            words = line.split()
            try:
                if words[0].lower() == "hold":
                    ctrl.set_buttons(buttons_of(words[1]))
                    time.sleep(float(words[2]) / 1000.0 if len(words) > 2 else 0.5)
                    ctrl.set_buttons(())
                elif words[0].lower() == "seq":
                    for w in words[1:]:
                        ctrl.set_buttons(buttons_of(w))
                        time.sleep(tap)
                        ctrl.set_buttons(())
                        time.sleep(gap)
                else:
                    ctrl.set_buttons(buttons_of(words[0]))
                    time.sleep(0.08)
                    ctrl.set_buttons(())
            except (ValueError, IndexError) as e:
                print("  ", e)
    finally:
        ctrl.close()


if __name__ == "__main__":
    main()
