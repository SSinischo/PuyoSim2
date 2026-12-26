# 25. From decision to buttons

[← 24. Trial and error](24-trial-and-error.md) · [Contents](README.md) · [26. One decision from start to end →](26-one-decision-from-start-to-end.md)

*After this lesson you know what happens in the window between "a new pair appears" and "it lies where the AI wanted
it", and what else is built on the same game session.*

So far the simulator jumped from decision to decision. In a game you can watch, 60 frames have to pass each second,
whatever the AIs are thinking about.

## One frame

A timer in the window fires every 16 ms ([on_frame](../../chainbot/ui/play.py#L1082)). It measures how much time has
really passed and converts it into whole frames. If the computer is slow, pictures are skipped, never rule steps. (Only
after a gap of more than a tenth of a second does the game wait instead of catching up.) Each frame is one call of
[GameSession.tick](../../chainbot/session.py#L469):

1. Every [AIController](../../chainbot/ai/controller.py#L134) sets the keys of its player for this frame.
2. Your keyboard sets yours, with the delayed auto-repeat for held keys.
3. `Match.tick()` applies the rules of [lesson 4](04-time-and-garbage.md).
4. The events of the frame (a chain link, garbage, game over) go to the log, the animations and the replay.

`GameSession` contains no GUI code at all. The window only draws it. That is why the tests can play whole games without
opening a window.

## Thinking without stuttering

When a new piece appears, the controller takes an observation and gives it to a
[ThinkJob](../../chainbot/ai/controller.py#L19) on another thread. Two properties from earlier lessons make this work:

- The search is **anytime**. Its first step calculates everything that is certain, each further step adds sampled
  futures ([lesson 9](09-the-unseen-pairs.md)). After every step there is a decision that could be played. It stops when
  it is finished or when the time budget of its level (`think_ms`) is used up.
- The kernels run without Python's global lock ([lesson 12](12-making-it-fast.md)). While they are calculating, the
  window can go on drawing.

And if the AI is not finished in time? In Puyo the pair falls meanwhile. If it comes down so far that a column could
block its way, it hovers there until the decision arrives ([wants_hold](../../chainbot/ai/controller.py#L159)). Your
side goes on. So slow thinking costs the AI tempo, but never makes your game stutter.

In Tetris every level has a reaction delay ([lesson 16](16-tetris-search.md)), 16 frames at Strong. The AI thinks during
it, and as long as it finishes within it, thinking costs nothing. Placements it knows by heart, from the opening book or
in the 4-wide, use a shorter delay.

A search that fails with an error must not freeze the game either. Then a simple rule picks a legal move, and the error
goes into the log.

## A placement becomes key presses

The AI says "column 6, upside down". The AIs never teleport their pieces. They press keys, like you. The shortest
sequence is found by a breadth-first search over the states (column, row, rotation) with the four actions left, right,
turn left and turn right, using the real rules of movement including wall kicks
([plan_inputs](../../chainbot/engine.py#L68)). One key is pressed every third frame. The plan is made anew before each
press, since the piece has fallen in the meantime.

Tetris needs one more action: soft drop to the floor ([plan_path](../../chainbot/tetris/engine.py#L115)). There are two
passes. The first looks for a path that ends in a single hard drop. Only if there is none does the second allow going
down first and then shifting or turning, as is needed for overhangs and T-spins. With only the second, pieces sometimes
sank to the floor and were turned there at the last second, although a clean drop existed. That looked odd and took
time.

If no path exists any more, for example because garbage has raised the stack, the piece is dropped where it is.

The fast simulator does not do any of this. It estimates the duration with a formula: two frames, plus three per key
press, plus two per row of soft drop ([place_frames](../../chainbot/engine.py#L711)). That saves all the key presses and
the frames in between.

## Built on the same session

| Feature | How |
|---|---|
| Hints | A `ThinkJob` with *your* observation and a longer budget. On request, the same steering plays the move for you. |
| Undo | At the start of each of your turns a deep copy of the match is kept. This is possible because `Match` holds the whole state, and the sequence of pieces depends on the seed only. |
| Untimed mode | The clock stands still while you think. The AI gets an adjustable number of moves for each of yours. |
| Replays | Every placement together with what the player saw at that moment, as compressed JSON ([replay.py](../../chainbot/replay.py)). You can step through the game, and neural bots learn from it: your moves are their examples ([lesson 22](22-training.md)). |

The **labs**, practice fields with an editor and challenges ([chainbot/lab](../../chainbot/lab)), are the exception. The
Tetris Lab runs a normal match with one player, but the Puyo Lab has an engine of its own, because it allows other field
sizes. For a hint on a standard field, it copies the position into a normal `Match` and asks the normal AI.

## Players are strings

Each seat is described by a short text, and [make_agent](../../chainbot/session.py#L33) turns it into a player:

| Text | Player |
|---|---|
| `human` | you |
| `search:6.5`, `tsearch:6.5` | search AI for Puyo or Tetris at this difficulty |
| `search:aggressive:4` | a style at a difficulty |
| `custom:<id>`, `tcustom:<id>` | a personality from the editor |
| `bot:<id>` | a neural bot |

All of them have a method `start(observation)` that returns a session with `step()` and `best()`. If you write your own
AI, this is all it needs. It is a small interface, and window, tools and training work with everything that has it.

## The console link

[switchlink](../../switchlink/README.md) is a separate program that uses the same AIs on a real console: camera picture
→ cells → observation → AI → key presses → controller. Only the two ends are new, and `plan_inputs` is reused for the
presses. So far it has been tested only with a simulated console, never with a real one.

## Try it

First the planners, then one pair in slow motion.

```python
import time

from chainbot import core
from chainbot.ai.controller import AIController
from chainbot.ai.search import SearchAI
from chainbot.engine import SPAWN_X, SPAWN_Y, Match, plan_inputs
from chainbot.tetris import core as tc
from chainbot.tetris.engine import plan_path
from chainbot.tetris.rules import SPAWN_X as TX, SPAWN_Y as TY, T, TS_FULL, TS_NONE

# L, R: left, right.  A, B: turn left, turn right.  D: soft drop to the floor
print("pair to column 6, upside down:", plan_inputs(core.new_board(), SPAWN_X, SPAWN_Y, 0, 5, 2))
wall = core.new_board()
wall[3, :13] = 1                                           # column 4 is full to the top
print("the same behind a full column:", plan_inputs(wall, SPAWN_X, SPAWN_Y, 0, 5, 2))

def field(text):
    b = tc.new_board()
    for y, row in enumerate(reversed(text.split())):
        b[y] = sum(1 << x for x, ch in enumerate(row) if ch == "X")
    return b

slot = field("XXX..XXXXX XX...XXXXX XXX.XXXXXX")           # the slot from lesson 13
print("T laid on top of the slot:    ", plan_path(slot, T, TX, TY, 0, (3, 3, 0, TS_NONE)))
print("T-spin into the slot:         ", plan_path(slot, T, TX, TY, 0, (3, 1, 2, TS_FULL)))

m = Match(seed=5, n_players=1)
ai = AIController(SearchAI("hard", seed=2), 0)
p, before = m.players[0], []
while p.moves < 1:
    ai.update(m)                                           # sets the keys for this frame
    while not (ai.job is None or ai.job.done):
        time.sleep(0.001)                                  # in the window the game would go on meanwhile
    keys = [k for k in ("left", "right", "cw", "ccw", "down") if getattr(p.inp, k)]
    for k in keys:
        if k not in before:
            print(f"frame {m.frame:2}: {k}")
    before = keys
    m.tick()
print(f"frame {m.frame:2}: placed in column {ai.decision.x + 1}")
```

```text
pair to column 6, upside down: ['R', 'R', 'R', 'A', 'A']
the same behind a full column: None
T laid on top of the slot:     ['L', 'D']
T-spin into the slot:          ['A', 'D', 'A']
frame  2: left
frame  5: left
frame  6: down
frame 29: placed in column 1
```

## Check yourself

1. Why is the path planned again before each key press, and not once for the whole piece?
2. A search with a budget of 500 ms is finished after 30 ms. Why do we give it 500 ms at all?
3. What would go wrong with undo if the random generator for the pieces were a global variable?

<details><summary>Answers</summary>

1. The world changes in between. The piece falls, and at another height a wall kick or a high column can have another
   effect.
2. The budget is a safety limit for slow or busy computers. The search ends by itself as soon as all its futures are
   calculated.
3. The copy would not contain its state. After an undo the next pairs would be different, and you could simply repeat a
   move until the right pieces come.

</details>

[← 24. Trial and error](24-trial-and-error.md) · [Contents](README.md) · [26. One decision from start to end →](26-one-decision-from-start-to-end.md)
