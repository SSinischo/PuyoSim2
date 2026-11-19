# UNTESTED REFERENCE (see ../README.md). CircuitPython 8 or newer, on a board with native USB.
# Makes the board enumerate as a wired fight-pad class game controller.
import board
import digitalio
import storage
import supervisor
import usb_cdc
import usb_hid
import usb_midi

# 16 buttons, one hat switch, four 8-bit axes, one vendor byte: an 8-byte input report.
# This is the descriptor used by the widely copied "fightstick" pad emulations.
DESCRIPTOR = bytes((
    0x05, 0x01,        # Usage Page (Generic Desktop)
    0x09, 0x05,        # Usage (Game Pad)
    0xA1, 0x01,        # Collection (Application)
    0x15, 0x00,        #   Logical Minimum (0)
    0x25, 0x01,        #   Logical Maximum (1)
    0x35, 0x00,        #   Physical Minimum (0)
    0x45, 0x01,        #   Physical Maximum (1)
    0x75, 0x01,        #   Report Size (1)
    0x95, 0x10,        #   Report Count (16)
    0x05, 0x09,        #   Usage Page (Button)
    0x19, 0x01,        #   Usage Minimum (1)
    0x29, 0x10,        #   Usage Maximum (16)
    0x81, 0x02,        #   Input (Data, Variable, Absolute)
    0x05, 0x01,        #   Usage Page (Generic Desktop)
    0x25, 0x07,        #   Logical Maximum (7)
    0x46, 0x3B, 0x01,  #   Physical Maximum (315)
    0x75, 0x04,        #   Report Size (4)
    0x95, 0x01,        #   Report Count (1)
    0x65, 0x14,        #   Unit (degrees)
    0x09, 0x39,        #   Usage (Hat switch)
    0x81, 0x42,        #   Input (Data, Variable, Absolute, Null state)
    0x65, 0x00,        #   Unit (none)
    0x95, 0x01,        #   Report Count (1)
    0x81, 0x01,        #   Input (Constant)            padding nibble
    0x26, 0xFF, 0x00,  #   Logical Maximum (255)
    0x46, 0xFF, 0x00,  #   Physical Maximum (255)
    0x09, 0x30,        #   Usage (X)
    0x09, 0x31,        #   Usage (Y)
    0x09, 0x32,        #   Usage (Z)
    0x09, 0x35,        #   Usage (Rz)
    0x75, 0x08,        #   Report Size (8)
    0x95, 0x04,        #   Report Count (4)
    0x81, 0x02,        #   Input (Data, Variable, Absolute)
    0x06, 0x00, 0xFF,  #   Usage Page (Vendor)
    0x09, 0x20,        #   Usage (0x20)
    0x95, 0x01,        #   Report Count (1)
    0x81, 0x02,        #   Input (Data, Variable, Absolute)
    0x0A, 0x21, 0x26,  #   Usage (0x2621)
    0x95, 0x08,        #   Report Count (8)
    0x91, 0x02,        #   Output (Data, Variable, Absolute)
    0xC0,              # End Collection
))

pad = usb_hid.Device(
    report_descriptor=DESCRIPTOR,
    usage_page=0x01,
    usage=0x05,
    report_ids=(0,),
    in_report_lengths=(8,),
    out_report_lengths=(8,),
)

# Identity of a licensed wired pad. If the console does not accept the board, this is the first
# thing to compare against a known-good emulation.
supervisor.set_usb_identification(manufacturer="HORI CO.,LTD.", product="POKKEN CONTROLLER", vid=0x0F0D, pid=0x0092)
usb_hid.enable((pad,))

# Development jumper: tie GP15 to ground while plugging in to keep the drive and the console port,
# so the files can be edited. Without it the board is a controller and nothing else.
jumper = digitalio.DigitalInOut(board.GP15)
jumper.switch_to_input(pull=digitalio.Pull.UP)
if jumper.value:
    storage.disable_usb_drive()
    usb_cdc.disable()
    usb_midi.disable()
