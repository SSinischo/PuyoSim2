# 13. The rules of Tetris

[← 12. Making it fast](12-making-it-fast.md) · [Contents](README.md) · [14. Where can this piece go? →](14-tetris-move-generation.md)

*After this lesson you can work out what a Tetris attack is worth, and why every strong player builds for T-spins.*

The second half of the program plays Tetris by the rules of Puyo Puyo Tetris 2, against another Tetris player or against
Puyo. The architecture is the same as before: a rules kernel ([tetris/core.py](../../chainbot/tetris/core.py)), an
engine ([tetris/engine.py](../../chainbot/tetris/engine.py)), a search. If you came here directly, read lessons
[lesson 1](01-the-whole-program.md), [lesson 5](05-measuring-strength.md) and [lesson 6](06-beam-search.md) first.

## The field is a list of rows

A field is 10 columns wide. 20 rows are visible, and 20 more are hidden above them. Each row is one 16-bit number in
which bit $x$ says whether column $x$ is filled. So "is the row full?" is a single comparison with $2^{10} - 1 = 1023$,
and clearing it means copying the rows above down by one. Colours do not matter to the rules; they are kept separately
for drawing.

The seven pieces I, O, T, S, Z, J, L come in **bags** ("7-bag"): all seven in random order, then the next seven. So the
next pieces are less random than in Puyo. After six pieces the seventh is certain, and between two I pieces there are
never more than twelve others. You see five pieces ahead, and one more can be kept in the **hold** slot and exchanged
once per turn.

## Rotation can move a piece

Turning a piece near a wall or in a narrow gap would often be blocked. The standard rules (SRS, "Super Rotation System")
therefore try five positions: first the plain rotation, then four small shifts, the *wall kicks*. The first one that
fits is taken ([rotate](../../chainbot/tetris/core.py#L91), tables in
[tetris/rules.py](../../chainbot/tetris/rules.py#L66)). Kicks can turn a piece into a place it could never fall into.

## T-spins

This is the basis of the strongest regular attack. A T counts as **T-spin** if its last movement was a rotation and at
least three of the four cells diagonal to its centre are filled ([tspin_kind](../../chainbot/tetris/core.py#L115)):

![A T-spin double: the T drops in upright, turns under the overhang and clears two rows](figures/tspin.svg)

It is a *full* T-spin if both diagonal cells on the side it points to are filled, otherwise a *mini*, which is worth far
less.

## What is an attack worth?

Clearing rows sends garbage rows to the opponent. A row has ten cells and a piece four, so each cleared row costs 2.5
pieces. That gives the last column:

| Clear | rows | attack | attack per piece |
|---|---|---|---|
| single | 1 | 0 | 0 |
| double | 2 | 1 | 0.20 |
| triple | 3 | 2 | 0.27 |
| Tetris (four rows with an I) | 4 | 4 | 0.40 |
| T-spin single | 1 | 2 | 0.80 |
| T-spin double | 2 | 4 | 0.80 |
| T-spin triple | 3 | 6 | 0.80 |
| perfect clear (field empty) | mostly 4 | 10 | 1.00 |

A row cleared by a T-spin is worth twice as much as one cleared by a Tetris. The catch is that there is only one T in
every bag. Three bonuses come on top:

- **Back-to-back:** Tetrises and T-spins without an ordinary clear in between send one more each.
- **Combos:** clearing with every piece in a row adds 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, … rows. Sixteen in a row
  add 49 rows. This is the point of the "4-wide" pattern ([lesson 17](17-openers-and-patterns.md)).
- Your attack first **cancels** garbage that is waiting to rise on your side, as in Puyo.

Garbage rows rise when you place a piece, at most seven at a time. Each has one hole. It usually stays in the same
column within an attack (the chance to move is 30% per row) and changes with a new attack (90%).

## Time

A piece costs a few frames for the inputs plus 7 until the next one appears. A clear costs 36 to 46 frames extra,
several times as long as placing a quick piece. So weak clears also waste time. We measured these numbers frame by frame
in a recorded game.

## Attacking a Puyo player

Garbage rows mean nothing on a Puyo field. Here the attack fills a **gauge**, and as soon as a piece clears nothing, the
gauge is converted into garbage blobs and sent:

| Gauge | 4 | 10 | 20 | 40 | 60 |
|---|---|---|---|---|---|
| Garbage blobs | 8 | 28 | 92 | 482 | 1,272 |

From 10 upwards, doubling the gauge more than triples the garbage. As in Puyo, waiting is rewarded, and as in Puyo it is
risky. In the other direction, four garbage blobs make one row. [Lesson 18](18-puyo-against-tetris.md) is about these
games.

## Try it

The T-spin from the picture, step by step.

```python
import numpy as np
from chainbot.tetris import core as tc
from chainbot.tetris.rules import CELLS, T

def field(text):
    b = tc.new_board()
    for y, row in enumerate(reversed(text.split())):
        b[y] = sum(1 << x for x, ch in enumerate(row) if ch == "X")
    return b

def show(b, rows, piece=()):
    for y in reversed(range(rows)):
        print("  ", "".join("T" if (x, y) in piece else ".X"[b[y] >> x & 1] for x in range(10)))

def cells(rot, x, y):
    return [(int(x + dx), int(y + dy)) for dx, dy in CELLS[T, rot]]

b = field("XXX..XXXXX XX...XXXXX XXX.XXXXXX")
y = tc.drop_y(b, T, 1, 3, 20)                       # upright, pointing right, centre in the fourth column
print("dropped:")
show(b, 3, cells(1, 3, y))
new = np.zeros(4, np.int64)
tc.rotate(b, T, 1, 3, y, 0, new)                    # clockwise
x, y, rot, kick = (int(v) for v in new)
print("rotated:")
show(b, 3, cells(rot, x, y))
spin = tc.tspin_kind(b, T, rot, x, y, True, kick, True)
rows = bin(tc.lock(b, T, rot, x, y)).count("1")
result = np.zeros(6, np.int64)
for name, b2b in (("first", 0), ("back-to-back", 1)):
    tc.attack(rows, spin, b2b, -1, False, tc.attack_params(), result)
    print(f"{name}: {rows} rows, spin kind {spin} (2 = full), attack {result[0]}, on the gauge {result[1]}")
print("left over:")
show(b, 1)
```

```text
dropped:
   XXXT.XXXXX
   XX.TTXXXXX
   XXXTXXXXXX
rotated:
   XXX..XXXXX
   XXTTTXXXXX
   XXXTXXXXXX
first: 2 rows, spin kind 2 (2 = full), attack 4, on the gauge 3
back-to-back: 2 rows, spin kind 2 (2 = full), attack 5, on the gauge 4
left over:
   XXX..XXXXX
```

## Check yourself

1. Suppose you clear a back-to-back T-spin double with every T. How much attack per piece is that, and how many rows per
   bag are left for other clears?
2. Why is a triple so bad in this table, although it clears three rows?
3. A gauge of 10 is sent as 28 blobs. How much more do you send if you save up two such attacks and send them at once?

<details><summary>Answers</summary>

1. Seven pieces give $5/7 \approx 0.71$. They fill $28/10 = 2.8$ rows, two of which go into the T-spin. The other 0.8
   rows per bag can become a Tetris every five bags.
2. One more row would have made it a Tetris with twice the attack, and the same three rows cleared by a T-spin give
   three times as much.
3. A gauge of 20 is 92 blobs, against $2 \times 28 = 56$.

</details>

[← 12. Making it fast](12-making-it-fast.md) · [Contents](README.md) · [14. Where can this piece go? →](14-tetris-move-generation.md)
