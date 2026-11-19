"""Sending button presses to the console.

The bot only ever says which *actions* are held right now (left, right, down, cw, ccw). A
``Controller`` turns that into the set of held pad buttons through the configured map and hands it
to a backend:

  null    nothing is sent; the history is kept (dry runs, tests)
  serial  a microcontroller that poses as a wired pad, driven over a serial port
          (frame format below; reference firmware in switchlink/firmware/)
  tcp     a text line per change to a bridge elsewhere on the network (for example a Raspberry Pi
          emulating a pad over Bluetooth; reference bridge in switchlink/firmware/)
  sim     the simulated console in switchlink.sim

Serial frame, 9 bytes, sent on every change and again every keep-alive interval:

  0xA5, buttons low, buttons high, hat, LX, LY, RX, RY, xor of the previous eight bytes

Button bits and hat values are those of the common "wired fight pad" HID report, so firmware can
copy bytes 1-7 straight into its report. Firmware should release everything if no valid frame
arrives for half a second.
"""
from __future__ import annotations

import socket
import threading
import time

BUTTON_BITS = {
    "Y": 0x0001, "B": 0x0002, "A": 0x0004, "X": 0x0008, "L": 0x0010, "R": 0x0020, "ZL": 0x0040, "ZR": 0x0080,
    "MINUS": 0x0100, "PLUS": 0x0200, "LCLICK": 0x0400, "RCLICK": 0x0800, "HOME": 0x1000, "CAPTURE": 0x2000,
}
DPAD = ("DPAD_UP", "DPAD_RIGHT", "DPAD_DOWN", "DPAD_LEFT")
ALL_BUTTONS = tuple(BUTTON_BITS) + DPAD
HAT_CENTER = 8
# (up, right, down, left) -> hat value
_HAT = {(1, 0, 0, 0): 0, (1, 1, 0, 0): 1, (0, 1, 0, 0): 2, (0, 1, 1, 0): 3, (0, 0, 1, 0): 4, (0, 0, 1, 1): 5,
        (0, 0, 0, 1): 6, (1, 0, 0, 1): 7}
ACTIONS = ("left", "right", "down", "cw", "ccw")
SYNC = 0xA5


def hat_value(buttons) -> int:
    u, r, d, l = ("DPAD_UP" in buttons, "DPAD_RIGHT" in buttons, "DPAD_DOWN" in buttons, "DPAD_LEFT" in buttons)
    if u and d:
        u = d = False
    if l and r:
        l = r = False
    return _HAT.get((int(u), int(r), int(d), int(l)), HAT_CENTER)


def encode_state(buttons) -> bytes:
    """The 9-byte serial frame for a set of held buttons (sticks centred)."""
    bits = 0
    for b in buttons:
        bits |= BUTTON_BITS.get(b, 0)
    body = bytes([SYNC, bits & 0xFF, (bits >> 8) & 0xFF, hat_value(buttons), 128, 128, 128, 128])
    x = 0
    for v in body:
        x ^= v
    return body + bytes([x])


def decode_state(frame: bytes):
    """Inverse of encode_state (used by tests and the reference bridge). None if the frame is bad."""
    if len(frame) != 9 or frame[0] != SYNC:
        return None
    x = 0
    for v in frame[:8]:
        x ^= v
    if x != frame[8]:
        return None
    bits = frame[1] | (frame[2] << 8)
    out = {name for name, bit in BUTTON_BITS.items() if bits & bit}
    hat = frame[3]
    for key, val in _HAT.items():
        if val == hat:
            out |= {DPAD[i] for i in range(4) if key[i]}
    return frozenset(out)


class Backend:
    """Receives the complete set of held buttons whenever it changes."""
    name = "backend"

    def send(self, buttons: frozenset):
        raise NotImplementedError

    def keepalive(self, buttons: frozenset):
        pass

    def close(self):
        pass

    def status(self) -> str:
        return self.name


class NullBackend(Backend):
    name = "null (nothing is sent)"

    def __init__(self):
        self.history = []            # (time, buttons)

    def send(self, buttons):
        self.history.append((time.perf_counter(), buttons))
        if len(self.history) > 5000:
            del self.history[:2500]


class SerialBackend(Backend):
    def __init__(self, port, baud=115200):
        import serial                # pyserial; imported here so the package loads without it
        self.name = f"serial {port} @ {baud}"
        self.ser = serial.Serial(port, baud, timeout=0, write_timeout=0.2)
        self.errors = 0

    def send(self, buttons):
        try:
            self.ser.write(encode_state(buttons))
        except Exception:
            self.errors += 1

    keepalive = send

    def close(self):
        try:
            self.ser.write(encode_state(frozenset()))
            self.ser.flush()
            self.ser.close()
        except Exception:
            pass

    def status(self):
        return self.name + (f" ({self.errors} write errors)" if self.errors else "")


class TcpBackend(Backend):
    """One line per change: ``STATE A,DPAD_LEFT`` (``STATE`` alone releases everything)."""

    def __init__(self, host, port):
        self.name = f"tcp {host}:{port}"
        self.sock = socket.create_connection((host, int(port)), timeout=3.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.errors = 0

    @staticmethod
    def line(buttons) -> bytes:
        return ("STATE " + ",".join(sorted(buttons))).rstrip().encode("ascii") + b"\n"

    def send(self, buttons):
        try:
            self.sock.sendall(self.line(buttons))
        except Exception:
            self.errors += 1

    keepalive = send

    def close(self):
        try:
            self.sock.sendall(self.line(frozenset()))
            self.sock.close()
        except Exception:
            pass

    def status(self):
        return self.name + (f" ({self.errors} send errors)" if self.errors else "")


class Controller:
    """Maps held actions to held buttons and forwards changes to a backend."""

    def __init__(self, backend: Backend, action_map: dict, keepalive_ms=100):
        self.backend = backend
        self.map = dict(action_map)
        self.keepalive = keepalive_ms / 1000.0
        self.buttons = frozenset()
        self.extra = frozenset()         # buttons held directly (menus, tests)
        self.last_send = 0.0
        self.sent = 0
        self._lock = threading.Lock()

    def set_actions(self, actions, now=None):
        buttons = frozenset(self.map[a] for a in actions if a in self.map) | self.extra
        self._push(buttons, now)

    def set_buttons(self, buttons, now=None):
        self.extra = frozenset(buttons)
        self._push(self.extra, now)

    def _push(self, buttons, now=None):
        now = time.perf_counter() if now is None else now
        with self._lock:
            if buttons != self.buttons:
                self.buttons = buttons
                self.backend.send(buttons)
                self.last_send = now
                self.sent += 1
            elif self.keepalive > 0 and now - self.last_send >= self.keepalive:
                self.backend.keepalive(buttons)
                self.last_send = now

    def release_all(self):
        self.extra = frozenset()
        self._push(frozenset())

    def tap(self, button, ms=80):
        """Blocking press and release of one button (for the pad test tool and menu navigation)."""
        self.set_buttons({button})
        time.sleep(ms / 1000.0)
        self.set_buttons(())

    def close(self):
        try:
            self.release_all()
        finally:
            self.backend.close()

    def status(self):
        return self.backend.status()


def make_controller(cfg: dict, sim=None) -> Controller:
    """Build the controller named in the config. Falls back to the null backend if the device
    cannot be opened; the reason is kept in ``controller.error``."""
    kind = cfg.get("kind", "null")
    error = None
    backend = None
    try:
        if kind == "serial":
            backend = SerialBackend(cfg["port"], cfg.get("baud", 115200))
        elif kind == "tcp":
            backend = TcpBackend(cfg["host"], cfg.get("tcp_port", 8900))
        elif kind == "sim":
            if sim is None:
                raise RuntimeError("the sim controller needs the simulated console as the frame source")
            backend = sim.backend()
    except Exception as e:
        error = f"{kind}: {e}"
    if backend is None:
        backend = NullBackend()
    c = Controller(backend, cfg.get("map", {}), cfg.get("keepalive_ms", 100))
    c.error = error
    return c
