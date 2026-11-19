# Controller side: reference code, NOT TESTED ON HARDWARE

Nothing in this folder has been run against a console. It was written from the published behaviour
of the parts involved and is a starting point. Treat every claim here as something to check.

The PC side is fixed and tested: `switchlink/controller.py` sends either a 9-byte serial frame
(`encode_state`) or a text line (`STATE A,DPAD_LEFT`). Whatever sits between the PC and the console
only has to turn that into a controller the console accepts.

## Option A: microcontroller posing as a wired pad (`pico_circuitpython/`)

A Raspberry Pi Pico (or any CircuitPython board with native USB) plugged into the dock's USB port,
presenting itself as a wired fight-pad class controller. The PC talks to it through a 3.3 V
USB-serial adapter on the board's UART pins, because the board's own USB port is occupied by the
console.

    PC USB  ->  USB-serial adapter (3.3 V!)  ->  TX to GP1 (RX), RX to GP0 (TX), GND to GND
    Pico USB ->  dock USB port

Files: `boot.py` (USB identity and HID report descriptor) and `code.py` (reads frames from the
UART, writes HID reports). Copy both to the CIRCUITPY drive.

Things to verify, in this order:
1. The board enumerates on a PC as a game controller (Windows "Set up USB game controllers"
   shows 16 buttons, a hat and four axes). If not, the descriptor or the identity in `boot.py` is wrong.
2. `python -m switchlink.tools.pad --serial COMx` then `A`: the PC game-controller panel shows the
   button. This checks the frame path without a console.
3. On the console: System Settings > Controllers and Sensors > Pro Controller Wired Communication
   must be on. Plug the board into the dock. Open "Change Grip/Order" and send `A`.
4. If the console ignores it, the usual causes are the VID/PID/descriptor not matching a pad the
   console accepts, or the composite USB interfaces CircuitPython adds. `boot.py` turns the extra
   interfaces off unless GP15 is tied to ground at power-up (so the drive stays reachable while
   developing).

Unknowns: whether current console firmware still accepts this device class; whether CircuitPython's
`usb_hid` timing (about 1 report per millisecond at best) is steady enough for 50 ms taps (it
should be); the exact descriptor bytes (reproduced from memory of the widely copied fight-stick
descriptor, 86 bytes).

Alternatives with the same wiring: an ATmega32U4 board (Leonardo, Pro Micro) or a Teensy with LUFA
based "fightstick" firmware. Existing open-source firmwares each speak their own serial protocol;
either adapt `SerialBackend.send` to theirs or port the 9-byte frame to them. That is a small job
either way and is listed in HANDOFF.md.

## Option B: Bluetooth pad emulation on a Linux box (`nxbt_bridge.py`)

A Raspberry Pi (or any Linux machine with Bluetooth) running the `nxbt` library emulates a Pro
Controller over Bluetooth. `nxbt_bridge.py` listens on TCP and applies the `STATE ...` lines. On
the PC choose "Network bridge" and enter the Pi's address.

Unknowns: the `nxbt` calls in the bridge are written from memory of its documentation and must be
checked against the installed version; Bluetooth adds latency and jitter that the timing probe has
to measure; `nxbt` needs root and a free Bluetooth adapter.

## Option C: a modified console running an input server

Out of scope here. If that route is taken, write another `Backend` in `controller.py`; nothing else
changes.

## Whichever option: afterwards

Run "Measure timing" in the link window (it presses buttons) and "Use the measured timing". The
bot's reachability model depends on those numbers.
