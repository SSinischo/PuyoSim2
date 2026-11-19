# Handoff: console link (`switchlink`)

For whoever continues this, human or AI. Read this first, then `switchlink/README.md` (the
set-up guide written for the owner), then the code. Written 2026-11-16.

## 1. What was asked, and where it stands

The owner wants the ChainBot AIs to play Puyo Puyo Tetris on a real Nintendo Switch: read the
screen with a camera (or another input), press buttons through an emulated controller, show the
game state on the PC, run beside the existing app, and keep console-specific code isolated. The
owner said this was their last message, so there is nobody to ask; decisions below were made
without confirmation and are marked where they matter.

| Piece | State |
|---|---|
| PC-side pipeline (capture, rectify, read cells, track state, AI, input timing, verification) | Built. Tested against a simulated console only |
| PC window (`run_switch.py`) with click calibration, pad test, modes | Built. Exercised off-screen with the simulator; never used by a person |
| Real camera / capture card | **Never tried.** No camera was attached to the development machine |
| Real game's picture (layout, colours, effects) | **Never seen by this code.** The shipped layout `versus_guess` is a guess |
| Controller adapter firmware and bridge | **Reference code, never run on hardware** (`firmware/`) |
| Real game's timing and movement rules | **Unknown.** A probe to measure timing exists and works in the simulator |
| Garbage warning icons, scores, menus, match start/end | Not implemented |

The honest summary: the software plumbing is done and demonstrably closes the loop; every fact about
the real console is still an assumption.

## 2. How to run and check things

```
.venv\Scripts\python run_switch.py                                   the window
.venv\Scripts\python -m pytest tests\test_switchlink.py              19 tests, about 35 s
.venv\Scripts\python -m pytest tests                                 whole project, 104 tests
.venv\Scripts\python -m switchlink.tools.selftest --camera --latency 6 --moves 60 --opponent hard
.venv\Scripts\python -m switchlink.tools.cameras                     list capture devices, save snapshots
.venv\Scripts\python -m switchlink.tools.record clip.mp4 --seconds 60
.venv\Scripts\python -m switchlink.tools.analyze clip.mp4            recognition + tracking on footage
.venv\Scripts\python -m switchlink.tools.pad --serial COM5           press buttons by hand
```

Python is the project's `.venv` (3.13, created with system site packages). `cv2` 4.10 comes from
the system site packages; `pyserial` 3.5 was installed into the venv for this work
(`requirements-switch.txt`). Settings are in `data/switch/config.json` (created on first save);
set the environment variable `CHAINBOT_DATA` to point tools and tests at a scratch folder.

## 3. Architecture

```
FrameSource (capture.py) --Grabber thread--> frame
  Rectifier.warp            (vision.py)   raw frame -> flat 1280x720 "canonical" screen
  Reader.read               (vision.py)   canonical -> class of every cell, next-queue blobs
  GameTracker.update        (tracker.py)  readings -> events ("spawn"/"lock"), settled boards, garbage estimate
  SwitchBot._our_spawn      (bot.py)      review last move, build Obs, ask the chainbot agent
  SwitchBot._press          (bot.py)      choose a placement that can still be reached, plan presses
  InputSequencer.update     (inputs.py)   which actions are held right now
  Controller.set_actions    (controller.py) actions -> buttons -> backend (serial / tcp / sim / null)
```

| File | Contents |
|---|---|
| `config.py` | Defaults and JSON persistence. Every tunable lives here with a comment |
| `layout.py`, `layouts/*.json` | Field and next-queue rectangles as fractions of the screen. `sim.json` matches the simulator exactly; `versus_guess.json` is unverified |
| `capture.py` | `CameraSource`, `VideoSource`, `SimSource`, `Grabber` (thread, newest frame only) |
| `vision.py` | `Rectifier` (homography), `ColorModel` (nearest prototype in Lab), `Reader` |
| `tracker.py` | `PlayerTracker` (belief per cell, spawn and lock detection, board at spawn), `GarbageLedger`, `GameTracker` (colour numbering, opponent chain projection, `observe()` -> `chainbot.engine.Obs`) |
| `inputs.py` | `plan` (press order from ChainBot's movement rules), `timed_result` (where presses at given times leave the pair, with gravity), `InputSequencer` |
| `controller.py` | 9-byte serial frame, `STATE` text line, backends, `Controller` |
| `bot.py` | `SwitchBot`, `infer_move`, `Stats` |
| `probe.py` | `TimingProbe`: measures latency, fall speed, soft-drop speed by pressing and watching |
| `sim.py` | `SimGame` (a ChainBot match rendered as frames, polled once per frame like a console), `Camera` (skew, blur, noise, delay) |
| `selftest.py` | `run_closed_loop`: the simulator loop in virtual time, used by tests and the tool |
| `app.py` | The window |
| `tools/` | `selftest`, `cameras`, `record`, `analyze`, `pad` |
| `firmware/` | Untested reference: CircuitPython pad firmware, nxbt TCP bridge, and their README |

Isolation: `chainbot/` imports nothing from `switchlink/`. `switchlink` imports from `chainbot`:
`core` (rules kernel), `engine` (`Obs`, `plan_inputs`, `try_shift`, `try_rotate`, `fits`, and
`Match` for the simulator), `ai` (agents, `ThinkJob`), `session.make_agent`, `nn.store.BotStore`,
`ui.theme`, `ui.play.player_choices`, `paths.data_dir`. Keep it one-directional.

### Conventions that are easy to get wrong

- Boards are `int8` arrays indexed `[column, row]`, row 0 at the bottom. Vision arrays are
  `(6, 12)` (visible rows); boards given to the AI are `(6, 13)` with the hidden row on top.
- Cell classes from vision: 0 empty, 1-5 colour *prototype kinds*, 6 garbage, -1 unknown. The AIs
  need colours numbered 1..n without gaps, so `GameTracker.ids` renumbers them in order of first
  appearance. `tracker.me.board` is in vision classes; `bot.board`, `bot.prev_board`, `Obs` are
  in AI numbers. `GameTracker.colors` grows if more colours appear than configured.
- A move is `(x, rot)`: `x` = column of the axis blob, `rot` 0 partner above, 1 right, 2 below,
  3 left; or an index 0-21 (`chainbot.rules.MOVE_X`, `MOVE_ROT`). Press letters from
  `plan_inputs`: `L`, `R`, `B` clockwise, `A` counter-clockwise (ChainBot's internal letters,
  **not** pad buttons; `inputs.ACTION_OF` maps them to actions and `controller.map` to buttons).
- In the next display the simulator draws the partner blob on top and the axis blob below. The
  real game is assumed to do the same (see 5.3).

### Decisions that were made and why

1. **A spawn is detected from the next-queue moving up**, not from the field. It is the one event
   that is unambiguous in the picture. Fallback for the case where the queue cannot change
   visibly (first two queued pairs identical): a blob of the right colour appearing in the spawn
   cell. Guards: `min_turn_s`, and a one-second window that swallows a late queue change after a
   fallback spawn.
2. **The board at a spawn is the latest fully supported board from just before the spawn was
   noticed** (`PlayerTracker._board_before`), so the pair already falling is not on it. If no such
   frame exists the current board is used and `tracker.me.stale` counts it.
3. **The console is the truth.** At every spawn `bot.infer_move` finds which placement of the
   previous pair turns the previous board into the one now read. That gives: verification of our
   own placement, the score of our own chains (to offset the garbage estimate), the hidden row
   (never on screen, carried from this model while its column is full), and a detector for rule
   or reading errors (`stats.unexplained`).
4. **Presses are open-loop but checked against a timing model first.** `_press` asks
   `InputSequencer.landing` where the presses would leave the pair given the delay and gravity; if
   the target cannot be reached it takes the AI's next candidate, else goes as far as it can and
   expects that. Found necessary in the simulator: with 100 ms of delay, moves across tall columns
   failed.
5. **Down is held only for the time the fall should take, and released when a lock is seen.**
   Holding it until the next spawn was a real bug: the next pair dropped two rows before it could
   be steered.
6. **Button timing runs on its own 2 ms thread** (`app.PumpThread` -> `SwitchBot.pump`), because
   tap timing must not depend on the camera's frame rate.
7. **Nothing is pressed unless armed** (F9), and the firmware/bridge release everything after
   0.5 s of silence.
8. **Incoming garbage is estimated, not read**: when the opponent's believed board holds a group
   of four for `chain_confirm_frames`, the chain is simulated with ChainBot's rules and its
   garbage is booked as "running", moved to "pending" when their next pair spawns and the blobs
   really went. Our own chains offset it. If a due amount does not fall after a move of ours
   that pops nothing, the estimate is cleared.

## 4. What is verified, with the evidence

All against `switchlink.sim`, which is ChainBot's engine drawn with flat circles. It shares rules,
timing and movement with the bot's own model, so these results cannot reveal any mismatch with the
real game.

- Recognition is exact on rendered frames, also through the simulated camera (perspective, blur
  1.5 px, noise sigma 6): `test_reader_*`.
- Closed loop, plain picture: 39 of 39 pairs placed as planned, no misread boards.
- Closed loop through the camera with 4 to 6 frames of delay: 44/44 solo, 36/36 against Normal
  (won). At 30 frames a second: 43/44. Without the camera against Hard: 36/37 (won).
- Spawns are detected when the queue does not change (eight identical pairs in a row).
- The timing probe returns the simulator's true values: 400 ms per row, 33 ms per row with down
  held, and latency equal to camera delay plus the two frames needed to believe a reading.
- The serial frame round-trips every button; the controller sends only changes; advise mode sends
  nothing.
- The window, driven off-screen with the simulator in real time: 16 of 16 pairs placed, click
  calibration paths run, settings save.

### How well it plays through the link (simulator, measured last)

Placing pairs correctly is not the same as winning. Against ChainBot's own AIs running natively
in the simulator (they see the true state with no delay and press every 3 frames):

| Bot through the link | Opponent (native) | Delay | Taps | Wins | Pairs placed as planned | Moves, bot / opponent |
|---|---|---|---|---|---|---|
| Hard | Hard | 5 frames | default 50/34 ms | 1 of 8 | 254/254 | 254 / 304 |
| Hard | Normal | 5 frames | default | 3 of 8 | 253/253 | 253 / 325 |
| Strong, 200 ms thinking | Hard | 5 frames | default | 0 of 8 | 149/149 | 149 / 262 |
| Hard | Hard | none | quick 34/17 ms | 4 of 12 | 469/469 | 469 / 527 |
| Hard | Hard | 5 frames | quick 34/17 ms | 4 of 12 | 449/471 | 473 / 524 |

What this says: (1) the bot is slower than a native AI by 10 to 45% in moves made, and tempo
decides these games; thinking time is paid in full while the pair falls, so Strong was worse than
Hard here; (2) quick taps help tempo but with delay they cost placements (22 misses in 471);
(3) even with no delay and equal tempo-ish it won only a third against its own preset, so the
observation built from pixels (late by the frames needed to believe a reading, opponent state
estimated) is also a handicap. The simulator's AIs are much faster than a person or, presumably,
the real game's CPU players, so these numbers are a stress test, not a forecast. Where to gain:
closed-loop steering (fewer wasted frames, safe quick taps), pre-thinking the next pair, starting
the drop without the gap, and `stable_frames` 1 with a capture card.

Two bugs found by these runs and fixed, worth knowing about: a pair crossing the top of a tall
column looks "at rest" for a frame, and that false lock used to cancel the remaining taps (now it
only ends the hold on down); and the opponent's chain ETA was about 80 frames too long (now
`link_frames` 66 minus `eta_margin_frames` 30, which matches the simulator; the real game's value
is unknown).

## 5. Assumptions to check, most important first

Each has a way to check it. Until checked, treat it as false.

### 5.1 Picture
1. **Layout.** `layouts/versus_guess.json` is invented. Calibrate by clicking (README step 2) and
   save a real layout file; set `"verified": true` only after `analyze` output has been compared
   with footage.
2. **Colour classification by nearest prototype works on the real art.** Unknown. Blobs have
   faces, highlights and joined shapes; the cell centre patch is 50% of the cell. Empty cells
   show a (possibly animated, per-character) background. Check with `tools.analyze --dump` on
   many frames. If hue alone is not enough, candidates: more prototypes per kind (already
   supported), sampling a ring instead of the centre, saturation/brightness gates for empty,
   per-cell background subtraction learned at match start.
3. **Things drawn over the field**: landing-position markers for the falling pair (would read as
   blobs floating above the stack, or as part of it; turn off in the game's options if possible,
   otherwise filter by saturation or shape), chain numbers and cut-ins, all-clear text, the
   countdown, the pop flash, blobs squashing when they land, the blink of the pivot blob. The
   tracker tolerates brief unknowns (it keeps the last believed value) but not confident wrong
   readings.
4. **The falling pair moves smoothly between cells.** The simulator moves whole cells. A blob
   half-way between two cells may read as either, both or unknown. Spawn detection does not
   depend on it; `TimingProbe` and lock detection do.
5. **The next display**: two waiting pairs, drawn upright with the axis blob below. Check which
   blob is the axis: place a pair without rotating and see which colour ends up below. If it is
   the other way round, swap `axis` and `partner` in the layout.
6. **Whether the queue moves up at the moment the pair enters the field** and how long the slide
   animation takes. `stable_frames` and `spawn_lookback_s` depend on it.
7. **Camera path**: exposure and white balance drift, glare, moire, rolling shutter, 30 fps.
   A capture card avoids all of them and is strongly preferred.

### 5.2 Controller
8. **The console accepts the emulated pad.** See `firmware/README.md` for the bring-up order.
   The HID descriptor and the nxbt calls were written from memory.
9. **Button map.** Default: d-pad moves, A clockwise, B counter-clockwise. From memory. Check with
   `tools.pad`.
10. **A 50 ms tap with a 34 ms gap registers as exactly one move every time**, and does not
    trigger auto-repeat. Measure: `tools.pad` `seq left left left` many times, count columns moved.
    Then shorten until it fails and leave margin.
11. **Rotate and move pressed in the same frame both register.** If not, set `inputs.parallel`
    to false.

### 5.3 Rules and timing of the real game
12. **Movement rules equal ChainBot's** (`chainbot/engine.py`: `try_shift`, `try_rotate`: wall
    kick, floor kick, quick turn). The AIs avoid most edge cases (they only use placements whose
    path is clearly open), but pressing rotate near a wall or a tall column relies on them.
    `stats.unexplained` and the "landed in column x, not y" log lines are the detector. A scripted
    experiment per situation (set up a board by hand, press a known sequence, read the result)
    would settle it.
13. **Spawn position**: third column, axis in the top visible row, partner above it.
14. **Fall speed, soft-drop speed, lock delay**: unknown, possibly changing during a match. The
    probe measures the first two; `lock_ms` (default 500) is a guess and is only used by the
    reachability model. If fall speed changes over time, re-measure periodically or model it.
15. **Scoring, garbage and chain timing equal ChainBot's Tsu implementation** (chain power, colour
    and group bonus, 70 points per garbage, margin time, all clear worth 2100 points, at most 30
    garbage per drop). These only matter for the garbage estimate and the AI's fire decisions.
    `link_frames` (72) and `search.MOVE_FRAMES` (45) are ChainBot's own animation timings; measure
    the real chain duration from footage (frames from a pair locking to the opponent's garbage
    landing, divided by links).
16. **Colours in play**: assumed four (`tracker.colors`). Grows automatically if a fifth appears.
17. **Whether garbage falls before the next pair appears** (so the board at a spawn is settled).

## 6. Loose ends in the code

- `GarbageLedger` is an estimate with known gaps: no margin time (`target_points` is constant), no
  account of the opponent offsetting what we sent, the opponent's hidden row is unknown, a chain
  seen only after its first pop is projected from a board that already lost a link (under-
  estimate), and a resting pair that happens to form a group is taken for a chain start until the
  next spawn shows the blobs still there. The real fix is reading the warning icons above each
  field: add a `tray` rectangle to the layout (the field exists in `PlayerLayout`), classify the
  icons, and overwrite `ledger.pending`.
- `GameTracker.all_clear` is set when our board is empty at a spawn after the first turn. It is not
  cleared if the bonus was consumed by a chain the model did not see.
- New-match detection is "the queue was unreadable for `reacquire_s` and is readable again". A
  rematch that never hides the queue is not noticed; one bogus turn follows and then
  `infer_move` reports an unexplained board. Better: also reset when a board goes from many blobs
  to empty without a chain.
- No match-over detection, no menu navigation, no automatic rematch. `Controller.tap` and
  `set_buttons` exist for scripting menus.
- Presses are not corrected in mid-air. `probe.falling_cells` already finds the pair in the
  picture; a closed-loop steer (compare its column with the plan after each tap, re-press if
  short) would remove most remaining misdrops and reduce dependence on the timing model.
- Thinking starts at the spawn. The next pair is known a turn earlier; pre-computing on the
  expected board (with the third visible pair still unknown) would save the thinking time when
  the expectation holds. The search AI reads three pairs from `Obs.pairs`; it would need to be
  told the third is unknown.
- `Obs.score`, `opp_score` and `opp_pending` are always 0; score-battle rules are off.
- The window has no drag handles for the layout (clicks only), no camera property controls
  (exposure, focus), and shows no separate board panel; the overlay on the picture is the only
  state display. The overlay draws the raw per-frame reading, not the tracker's belief.
- `tools.record --sim` writes a clip of the simulator for trying `tools.analyze`; it is not real
  footage.
- On the development machine, opening a camera printed an OpenCV warning that the DirectShow
  back-end "can't be used to capture by index". No camera was attached, so it is unknown whether
  that build can capture at all. If nothing opens on the target machine, install `opencv-python`
  into the venv.
- `SwitchBot` in advise mode with a human playing: `infer_move` tells what the human did each
  turn. Nothing uses that yet; it could feed ChainBot's replay format (`chainbot/replay.py`) so
  real games become review and training material.

## 7. Suggested order of work

1. **Picture first, no controller.** Capture card, `tools.cameras`, `tools.record` a few minutes
   of real versus play. Done when: clips exist on disk.
2. **Calibrate on the recording.** Layout by clicking, colour samples, then iterate on
   `tools.analyze` until its spawn list matches the video for a whole match. Build a small set of
   labelled frames from the clips and add them as a regression test (a folder of PNGs plus the
   expected `(6, 12)` arrays; `Reader.read` is a pure function of the frame). Done when: zero
   wrong boards at spawns over a full recorded match, and the test is in `tests/`.
3. **Controller bring-up** per `firmware/README.md`, checked with `tools.pad`. Done when: every
   action does what its name says in a match, and `seq` taps never double or drop.
4. **Measure timing** with the probe in the window; save. Compare the measured soft-drop and
   fall speeds across the start and the end of a long match.
5. **Advise mode over a real match**, a person playing. Watch `stats.unexplained`: it should stay
   at zero when the person's moves are ordinary. Each non-zero is either a misread or a rules
   difference; find out which from the log's turn number and the recording.
6. **Play mode, solo or against an idle pad**, then against the CPU. Tune `tap_ms`, `gap_ms`,
   `latency_ms` until "placed as planned" stays above about 98%.
7. Then the loose ends, in this order of value: closed-loop steering, warning-icon reading,
   match start/end handling, pre-thinking.

## 8. Debugging notes

- A wrong board at a spawn: `tracker.me.stale` > 0 means no clean frame was found before the
  spawn (animation still running); otherwise look at `stable_frames` and the colour samples.
- "The pair landed in column x, not y": a press was lost or came too late. Check `latency_ms`
  against the probe, then tap length. If it happens only with tall stacks it is timing; if it
  happens on an empty board it is the tap itself or the button map.
- "The board read is not the result of any placement": in order of likelihood, misread cells
  (compare with the picture at that turn), a spawn detected twice or missed (the turn numbers in
  the log jump or repeat), or a pop or a landing the model does not predict (the rules differ).
  Blobs that go into the hidden row of our own field are already accounted for.
- The pair drops before it is steered: something is still holding down. `inputs.drop_extra_ms`
  too large, or `soft_ms_per_row` too large for the real game.
- Everything works in the simulator and nothing on the console: that is expected until section 5
  has been worked through. The simulator proves the plumbing only.

## 9. The rest of the project, briefly

The ChainBot app (`run.py`, `chainbot/`) is a separate, working program: rules-exact simulator,
search AI with eight presets, trainable neural bots, trainer UI. Its `README.md` documents it,
including measured strengths. Relevant here: `search:strong` is the strongest practical player;
neural bots are about level with the Normal preset and well below Hard.

Not part of this task, but found in the workspace: `test.txt` holds what reads like a draft
request from the owner ("Spend some time training the neural network bots against themselves and
enhancing the AI. Make sure there are sufficient controls exposed to the user to give the AI
different 'personalities' when playing. Under ideal conditions, the chain builder AIs should be
able to construct chains of 14 or more!"). It was never sent as an instruction and nothing was
done about it. For reference if it is taken up: the Chain builder preset's first main chain
averages 10.0 links in solo play (`tools.benchmark --first-chain search:builder`), and style
controls exist only as presets (`chainbot/ai/search.py`, `Preset` fields such as `grow_ratio`,
`crowd`, `harass`, `fire_score`, `verify`), not as user-facing sliders.
