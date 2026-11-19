# UNTESTED REFERENCE (see ../README.md).
# Reads 9-byte frames from the UART (0xA5, buttons lo, buttons hi, hat, LX, LY, RX, RY, xor) and
# forwards bytes 1-7 as the HID report. Releases everything when frames stop arriving.
import time

import board
import busio
import usb_hid

SYNC = 0xA5
NEUTRAL = bytes((0, 0, 8, 128, 128, 128, 128, 0))     # no buttons, hat centred, sticks centred
TIMEOUT = 0.5                                          # seconds without a frame before releasing

uart = busio.UART(board.GP0, board.GP1, baudrate=115200, timeout=0)
pad = None
for device in usb_hid.devices:
    if device.usage_page == 0x01 and device.usage == 0x05:
        pad = device
if pad is None:
    raise RuntimeError("game pad HID device not found; is boot.py in place?")

report = bytearray(NEUTRAL)
buf = bytearray()
last_frame = time.monotonic()
last_sent = None


def send(data):
    global last_sent
    if data != last_sent:
        try:
            pad.send_report(data)
            last_sent = bytes(data)
        except OSError:
            pass                                       # host not ready; try again next loop


send(NEUTRAL)
while True:
    data = uart.read(64)
    if data:
        buf.extend(data)
        while len(buf) >= 9:
            if buf[0] != SYNC:
                del buf[0]                             # resynchronise on the next 0xA5
                continue
            x = 0
            for v in buf[:8]:
                x ^= v
            if x != buf[8]:
                del buf[0]
                continue
            report[0:7] = buf[1:8]
            report[7] = 0
            del buf[:9]
            last_frame = time.monotonic()
    if time.monotonic() - last_frame > TIMEOUT:
        report[:] = NEUTRAL
    send(bytes(report))
