#!/usr/bin/env python3
"""UNTESTED REFERENCE (see README.md in this folder).

TCP bridge for a Linux machine with Bluetooth (for example a Raspberry Pi): emulates a pad with the
`nxbt` library and applies the lines the PC sends.

    sudo pip3 install nxbt
    sudo python3 nxbt_bridge.py --port 8900

Protocol: one line per change, `STATE A,DPAD_LEFT` (the complete set of held buttons; `STATE` alone
releases everything). Everything is released if the PC is silent for half a second.

The nxbt calls below (Nxbt, create_controller, wait_for_connection, create_input_packet,
set_controller_input) are written from memory of the library's documentation. Check them against
the installed version before relying on this.
"""
import argparse
import socket
import time

import nxbt

BUTTONS = ("A", "B", "X", "Y", "L", "R", "ZL", "ZR", "PLUS", "MINUS", "HOME", "CAPTURE",
           "DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT")
STICK = {"LCLICK": "L_STICK", "RCLICK": "R_STICK"}
TIMEOUT = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8900)
    args = ap.parse_args()

    nx = nxbt.Nxbt()
    pad = nx.create_controller(nxbt.PRO_CONTROLLER)
    print("open 'Change Grip/Order' on the console; waiting for it to connect...")
    nx.wait_for_connection(pad)
    print("pad connected")

    def apply(held):
        packet = nx.create_input_packet()
        for name in BUTTONS:
            packet[name] = name in held
        for name, key in STICK.items():
            packet[key]["PRESSED"] = name in held
        nx.set_controller_input(pad, packet)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", args.port))
    server.listen(1)
    while True:
        print(f"listening on port {args.port}")
        conn, addr = server.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(0.05)
        print("PC connected from", addr)
        buf = b""
        last = time.monotonic()
        held = frozenset()
        try:
            while True:
                try:
                    data = conn.recv(256)
                    if not data:
                        break
                    buf += data
                except socket.timeout:
                    pass
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    words = line.decode("ascii", "ignore").strip().split(None, 1)
                    if words and words[0] == "STATE":
                        names = words[1].split(",") if len(words) > 1 else []
                        new = frozenset(n.strip() for n in names if n.strip())
                        last = time.monotonic()
                        if new != held:
                            held = new
                            apply(held)
                if held and time.monotonic() - last > TIMEOUT:
                    held = frozenset()
                    apply(held)
        finally:
            apply(frozenset())
            conn.close()
            print("PC disconnected; everything released")


if __name__ == "__main__":
    main()
