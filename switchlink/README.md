# Console link: playing the real game with the ChainBot AIs

This folder connects the ChainBot AIs to Puyo Puyo Tetris running on a Nintendo Switch. The PC
watches the console's screen, works out the state of both fields, asks the AI for a move, and
presses the buttons through an emulated controller. It is a separate program from the ChainBot app
and does not change it.

    screen -> camera or capture card -> recognition -> state tracking -> AI -> timed presses -> controller -> console

**State of the work, plainly.** The PC side is built and tested against a *simulated* console: the
bot sees only rendered pixels (optionally through a simulated skewed, blurred, delayed camera) and
can only press buttons, and it places every pair where the AI chose and wins games that way.
**Nothing has been run against a real console, a real camera or a real controller adapter.** What
remains is hardware and calibration work, described step by step below. `HANDOFF.md` lists every
assumption that still has to be checked.

Use it against the CPU or a friend who knows. Playing ranked or online matches with it breaks the
game's rules and is unfair to the people on the other side.

## What you need

| Part | Recommended | Alternative |
|---|---|---|
| Picture | HDMI capture card (USB, UVC, 720p or 1080p at 60 fps) between the dock and the TV, or on a splitter | A webcam on a tripod pointed at the screen. Works through the perspective correction, but glare, focus and exposure make it the harder route |
| Controller | A microcontroller that poses as a wired pad on the dock's USB port, driven from the PC through a 3.3 V USB-serial adapter | A Raspberry Pi emulating a Bluetooth pad, reached over the network |
| Console | Docked (for the capture card and the wired pad) | Handheld only works with the camera and the Bluetooth route |

The controller side is the part with the most unknowns; read `firmware/README.md` before buying
anything.

## Step 0: install and try it without hardware

```
.venv\Scripts\python -m pip install -r requirements-switch.txt
run_switch.bat                                    (or)  .venv\Scripts\python run_switch.py
```

In the window choose **Simulated console through a camera**, press **Connect**, set the mode to
**Play**, and press the red-when-active button (or F9). The bot plays the left field of a simulated
match. This is what a working set-up looks like:

- the picture on the left is the rectified screen, with a dot on every cell that was recognised
  and dashed cells where the AI wants the pair in play;
- the status line shows the frame rate and the AI's decision;
- "placed as planned 16/16" in the Bot box counts pairs that landed where intended.

Command-line equivalents, useful later for checking changes:

```
.venv\Scripts\python -m switchlink.tools.selftest --camera --latency 6 --moves 60 --opponent hard
.venv\Scripts\python -m pytest tests\test_switchlink.py
```

## Step 1: get a picture

```
.venv\Scripts\python -m switchlink.tools.cameras
```

lists the devices that open and saves a snapshot of each to `data\switch\`. Then in the window:
source **Camera / capture card**, the device number, **Connect**.

- Capture card: start a versus match so the fields are on screen. The whole frame is the screen;
  press **Use the whole frame**.
- Webcam: fix the camera so the whole screen is in view and nothing moves. Turn off auto exposure,
  auto white balance and auto focus in the camera's own settings if you can; they change colours
  mid-game. Tick **Show raw camera**, press **Screen corners**, and click the four corners of the
  console's picture in the order asked. Untick the raw view: the picture should now be flat and fill
  the view.
- If no device opens, close every other program that may hold the camera. If that is not it, try
  the other capture back-ends in the drop-down. The OpenCV in this environment comes from the
  system Python; if no back-end works, `pip install opencv-python` inside `.venv` is the next thing
  to try.

Record a minute of play now. Everything after this can be worked on from the recording:

```
.venv\Scripts\python -m switchlink.tools.record clip.mp4 --seconds 60
```

## Step 2: tell it where things are

The shipped layout `versus_guess` is a rough guess and **will be wrong**. With a match on screen:

1. **Field 1**: click the top-left corner of the left field's twelve visible rows, then its
   bottom-right corner. Be exact; the grid drawn afterwards should sit on the cell boundaries.
   Leave out the border and anything above the twelfth row.
2. **Next 1**: click the middle of the four blobs of the left player's next display: upper and
   lower blob of the first waiting pair, then of the second.
3. **Field 2**, **Next 2**: the same for the right side.
4. **Colours**: choose a colour in the drop-down, tick **Click to sample this colour**, and click
   the middle of a few blobs of that colour, in different places and states. Do this for every blob
   colour in play, for garbage, and for *empty* (click several empty cells, top and bottom of the
   field; backgrounds differ). **Forget samples** removes the built-in guesses for the chosen
   colour; do that first for each one, so only your own samples remain.
5. **Save settings**.

Check it in **Watch** mode: every blob should carry a dot of its own colour, empty cells none, and
magenta dots (unknown) should be rare and brief. Then check the tracking on your recording:

```
.venv\Scripts\python -m switchlink.tools.analyze clip.mp4
.venv\Scripts\python -m switchlink.tools.analyze frame.png --dump check.png
```

It prints every pair it saw enter each field with the board at that moment. Compare a handful with
the video. "spawns without a clean board" should be zero or close to it.

Things in the real game that are likely to need attention here (none has been seen by this code):
landing-position markers drawn in the field, chain cut-ins and text over the field, character
animations behind it, the flash when blobs pop, the countdown. Turn off whatever the game's options
allow; the rest is listed in `HANDOFF.md`.

## Step 3: connect the controller

Follow `firmware/README.md` for the adapter. Then, without the bot:

```
.venv\Scripts\python -m switchlink.tools.pad --serial COM5        (or --tcp host:port)
> A
> left
> seq left left cw
```

In a match, check each of `left`, `right`, `down`, `cw`, `ccw` does what its name says. If
clockwise and counter-clockwise are swapped, or the game uses other buttons, change
`controller.map` in `data\switch\config.json`. The default map (d-pad to move, A clockwise, B
counter-clockwise) is from memory, not from a test.

In the window: Controller box, choose the adapter, enter the port, **Connect**. The five buttons
there send one tap each.

## Step 4: measure the timing

The bot must know how long its presses take to show, and how fast pairs fall. In a match (solo or
against an idle second pad is easiest), choose **Measure timing**, press F9, and let it run for
about ten pairs: it lets one pair fall, taps left on the next, holds down on the next. When the Bot
box shows three numbers, press **Use the measured timing**, then **Save settings**.

If the latency comes out above roughly 150 ms the bot will still work but will avoid placements
that need many presses when the stack is high. A capture card instead of a camera, and a wired pad
instead of Bluetooth, are what bring it down.

## Step 5: advise, then play

1. **Advise** mode with you holding the real controller: the dashed cells show where the AI would
   put each pair. Nothing is pressed. This is also a trainer for the real game.
2. **Play** mode, F9 to arm. Watch the Bot box:
   - *placed as planned* should stay near 100%;
   - *rerouted* counts moves swapped for the AI's next choice because the first could not be
     reached in time;
   - *too late* counts moves started although the target could not be reached;
   - *boards no move explains* means the board read after a move is not the result of any
     placement of the previous pair: either cells were misread, or the game's rules differ from
     ChainBot's in that situation. The log says which turn.

F9 or Esc stops the presses at once. Closing the window releases everything.

## Settings

All in `data\switch\config.json`; the window edits the common ones. Defaults are in
`switchlink/config.py`.

| Section | Key | Meaning |
|---|---|---|
| capture | kind, device, backend, width, height, fps, path | where frames come from |
| screen | corners | the screen's four corners in the raw frame (0-1), TL TR BR BL |
| layout | name or inline | field and next-queue positions on the rectified screen |
| colors | prototypes, lightness_weight, max_distance | colour samples; how strongly brightness counts; how far a reading may be from every sample before it is "unknown" |
| tracker | stable_frames | identical readings needed before a cell or the queue is believed (raise if readings flicker, lower for less delay) |
| tracker | min_turn_s, spawn_lookback_s | spawn detection guards |
| tracker | colors, opponent | colours in play; false for a solo mode |
| tracker | target_points, margin_time_s, link_frames, chain_confirm_frames | used to estimate incoming garbage from the opponent's chains |
| controller | kind, port, baud, host, tcp_port, map | how to reach the pad, and which button does what |
| inputs | tap_ms, gap_ms | length of a tap and the pause after it |
| inputs | parallel | rotate and move at the same time when the order cannot matter |
| inputs | soft_drop, drop_extra_ms, drop_timeout_ms | hold down after steering, and for how long |
| inputs | latency_ms, fall_ms_per_row, soft_ms_per_row, lock_ms | the timing model (Step 4 measures the first three) |
| bot | spec | which ChainBot player: `search:strong`, `search:hard`, ..., or `bot:<id>` for a neural bot |
| bot | mode, side, think_ms | watch / advise / play; which field is ours; thinking time per move |

Bot choice: `search:strong` thinks for up to 300 ms; that time is spent while the pair falls. With
high latency, `search:hard` (about 40 ms) leaves more time for the presses; in ChainBot's own tests it
loses to Strong 22-58 and beats Normal 77-23. How either compares with the real game's CPU opponents
is not known. Set `think_ms` no higher than the preset needs.

## What it does not do yet

- Read the garbage warning icons or the scores. Incoming garbage is estimated by simulating the
  opponent's chains from their board.
- Play against an opponent on the falling-block side of the game, or any mode other than the
  plain two-player Puyo versus rules.
- Start matches, navigate menus, or notice that a match has ended (it just stops seeing a queue).
- Correct a pair in mid-air when a press is lost. It notices afterwards and carries on from the
  board it reads.
