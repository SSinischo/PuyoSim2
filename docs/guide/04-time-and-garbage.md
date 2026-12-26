# 4. Time and garbage

[← 3. The rules kernel](03-the-rules-kernel.md) · [Contents](README.md) · [5. Measuring strength →](05-measuring-strength.md)

*After this lesson you know how a match runs, how an attack travels from one field to the other, and why the ratio of
two durations shapes every decision the Puyo AI makes.*

## A turn is a state machine

[Player](../../chainbot/engine.py#L149) in engine.py moves through a handful of phases, and each one except the first
ends after a fixed number of frames (60 frames are one second):

```
SPAWN ──> FALL ──> SETTLE ──> a group of four? ──no──> garbage due? ──> SPAWN
                                 │ yes     ^
                                 v         │
                                POP ───> DROP
```

One round through POP and DROP is one link of a chain. The durations live in [Timing](../../chainbot/rules.py#L151).
They were measured frame by frame on a video of Puyo Puyo Tetris 2:

| Phase | Frames |
|---|---|
| FALL | until the pair lands: 2 per row while the player holds down, 16 otherwise |
| SETTLE | 24, longer when one blob of the pair falls further than the other |
| POP | 47 |
| DROP | 2 for every row the blobs fall, and 31 to come to rest |
| before the next pair | 4 |

## Two clocks

The same players and the same phases are driven in two ways ([Match](../../chainbot/engine.py#L352)).

- [tick()](../../chainbot/engine.py#L649) moves the match on by one frame. The app calls it 60 times a second, and the
  pair is steered by key presses.
- [advance()](../../chainbot/engine.py#L687) is for games without a window. Between two phase ends nothing can change,
  so it jumps straight to the next one. Simulations that work like this are called *event-driven*. A placement is given
  all at once, and [place_frames](../../chainbot/engine.py#L711) works out how long a quick player would have needed for
  it.

Everything that is a rule, from landing to the garbage, is the same code in both.

## The path of an attack

Points become garbage while the chain runs, link by link, in [on_pop](../../chainbot/engine.py#L410). For the opponent
that garbage waits in two places:

1. `incoming`: the chain is still running. The garbage is announced but cannot fall yet.
2. `pending`: the chain has ended. This garbage falls after the opponent's next placement, at most 30 blobs at once.

The opponent can defend with a chain of their own. Its garbage first cancels what is waiting for them, `pending` before
`incoming`, and only the rest is sent. This is called **offsetting**. Garbage falls only after the chain of a placement
has done its offsetting. (Those are the rules of Puyo Puyo Tsu. Under Fever rules, a setting of the app, garbage also
waits as long as every placement pops something.)

![One chain and the time it gives the opponent](figures/attack-timeline.svg)

## The number that matters

A link takes **82 frames** when blobs fall two rows. A placement takes a quick player about **48 frames**. So while a
chain runs, the opponent places about **1.7 pairs per link**.

A ten-link chain is announced 13.7 seconds before its garbage can fall, time for 17 more pairs. Whoever is attacked sees
it coming and goes on building all the while. Firing first is therefore not simply good. It hands the opponent time and
complete knowledge of what is on its way. When that is worth it is the question of [lesson 10](10-when-to-fire.md).

Observations contain this. `opp_eta` tells how many frames the opponent's running chain still needs, and
`incoming_final` how much garbage will be due when it ends. Both come from
[chain_projection](../../chainbot/engine.py#L533), which plays the running chain to its end on a copy of the field. That
is not cheating: anyone can count the links of a chain that has started.

## What we learned on the way

An early version of the program assumed about 48 frames per link. Then the video gave 82, which changes the answer to
"how much can they build while my chain runs?" by two thirds. The old number was a constant inside the AIs, so they
would have gone on believing it. Since then the observation carries the pace of the match (`link_frames` and
`move_frames`), and every AI reads it from there.

The general lesson is that a simulator's assumptions end up in every AI tuned on it. So they are kept in one place, with
their source beside them, and results from before such a change are not compared with later ones.

## Try it

The field from [lesson 2](02-puyo-rules-as-numbers.md) attacks a player who simply keeps placing pairs. The numbers on
the left are frames.

```python
from chainbot import core
from chainbot.engine import Match

def field(*rows):
    b = core.new_board()
    for y, row in enumerate(reversed(rows)):
        for x, ch in enumerate(row):
            b[x, y] = ".RGBYP#".index(ch)
    return b

m = Match(seed=1)
m.seq[0] = 3, 4                                                  # the first pair: blue and yellow
m.players[0].board[:] = field(".RG...", "RGB...", "RGB...", "RGB...")
plan = {0: iter([3, 4, 4]), 1: iter([0, 0, 0, 1, 1, 1])}         # columns, always upright
seen = 0
while not m.players[1].received:
    i = m.advance()
    m.apply_move(i, next(plan[i]), 0)
    m.advance()
    for frame, player, what, data in m.events[seen:]:
        print(f"{frame:4}  player {player}  {what}  {data or ''}".rstrip())
    seen = len(m.events)
```

```text
   0  player 0  spawn
   0  player 1  spawn
  51  player 0  chain  (1, 40)
  58  player 1  spawn
 112  player 1  spawn
 135  player 0  chain  (2, 320)
 162  player 1  spawn
 217  player 1  spawn
 219  player 0  chain  (3, 640)
 268  player 1  spawn
 297  player 0  chain_end  (3, 1000, 14)
 301  player 0  spawn
 311  player 1  garbage  14
 359  player 0  spawn
```

Player 1 placed six pairs before the 14 garbage came down.

## Check yourself

1. You have 12 garbage pending and 20 incoming, and you fire a chain worth 25. What is left, and what do you send?
2. Why may `advance()` skip frames while `tick()` may not?
3. A player fires a ten-link chain. The opponent already has a ten-link chain ready. Who is better off?

<details><summary>Answers</summary>

1. The first 12 cancel everything pending, the other 13 cancel part of the incoming garbage. 7 incoming are left, and
   nothing is sent.
2. In a live game a key can be pressed at any frame. Without a window a placement is decided all at once, so nothing can
   happen before the next phase ends.
3. The opponent. They see the attack, have time for some 17 more pairs, make their own chain longer, and answer with
   more than they received.

</details>

[← 3. The rules kernel](03-the-rules-kernel.md) · [Contents](README.md) · [5. Measuring strength →](05-measuring-strength.md)
