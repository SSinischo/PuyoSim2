# 2. Puyo rules as numbers

[← 1. The whole program](01-the-whole-program.md) · [Contents](README.md) · [3. The rules kernel →](03-the-rules-kernel.md)

*After this lesson you can compute what a chain is worth by hand, and you know why the whole game is about long ones.*

All constants of this lesson are at the top of [rules.py](../../chainbot/rules.py).

## Field and pairs

The field has 6 columns and 13 rows. Twelve rows are visible. The thirteenth is hidden above them: blobs can lie there,
but they neither connect nor pop until something lets them fall.

A piece is a **pair** of blobs. The *axis* blob appears in the third column, in the top visible row; its *partner* sits
above it and turns around it. If that cell of the third column is filled when a new pair should appear, the player has
lost.

A placement is a column for the axis and one of four rotations (partner up, right, down, left). That would be 24, but a
partner pointing right does not fit in the last column and one pointing left does not fit in the first, so there are
**22 placements**. The program numbers them 0 to 21 ([MOVE_X](../../chainbot/rules.py#L19),
[MOVE_ROT](../../chainbot/rules.py#L20)). A pair of one colour has only 11, because turning it by 180° changes nothing.

After landing, the two blobs fall separately. That is why a pair laid flat across a step ends up at two heights.

## A chain

Whenever four or more blobs of a colour touch along their sides, the group disappears, garbage blobs beside it disappear
too, and everything above falls. If that makes new groups, they pop as well, and so on. Each round is a **link**; the
whole sequence is a **chain**. The example below will follow us through several lessons. One blue blob in the fourth
column sets off three links:

![A three-link chain, step by step](figures/chain-steps.svg)

## What a link scores

$$\text{points} = 10 \times \text{blobs popped} \times \min(999,\ \max(1,\ P + C + G))$$

- $P$ is the **chain power**: 0, 8, 16, 32, 64 for links 1 to 5, then 32 more for every further link.
- $C$ is the **colour bonus**: 0, 3, 6, 12 for 1, 2, 3, 4 colours popping in the same link.
- $G$ adds a **group bonus** for every group larger than four: 2 for five blobs, 3 for six, up to 10 for eleven or more.

A plain chain, one group of four in each link, therefore scores:

| Links | Points of the last link | Total | Garbage |
|---:|---:|---:|---:|
| 1 | 40 | 40 | 0 |
| 2 | 320 | 360 | 5 |
| 3 | 640 | 1,000 | 14 |
| 4 | 1,280 | 2,280 | 32 |
| 5 | 2,560 | 4,840 | 69 |
| 6 | 3,840 | 8,680 | 124 |
| 8 | 6,400 | 20,200 | 288 |
| 10 | 8,960 | 36,840 | 526 |
| 12 | 11,520 | 58,600 | 837 |

The last column is the total divided by 70, the price of one garbage blob, called the **target points**
([target_points](../../chainbot/rules.py#L48)).

Look at how fast this grows. Up to the fifth link, each link is worth more than all the links before it together. From
three links on, the total is exactly $640(n-2)(n-3) + 1000$, so it is quadratic in the length. And the field shows only
72 cells: a five-link chain, made of 20 blobs, sends 69 garbage and all but fills an empty field. The bonuses are small
change beside the chain power. Popping two colours at once in link 10 adds 3 to a factor of 224.

This is why Puyo is a building game. For twenty or thirty pairs nothing pops, and then one placement is worth tens of
thousands of points. It is also what makes the game hard for a search: the reward lies far beyond the moves it can try
([lesson 7](07-chain-potential.md)).

## The other numbers

- Garbage falls at most **30** at a time; the rest waits for the next turn.
- **Margin time**: after 96 seconds a garbage blob gets cheaper every 16 seconds (70, 52, 35, 26, 17, 13, 8 points…), so
  long games end ([target_at](../../chainbot/rules.py#L69)).
- **All clear**: emptying your field adds 2,100 points, 30 garbage, to your next chain.
- Both players get the **same sequence of pairs**. It is shuffled so that all four colours come about equally often
  over the whole sequence. The first two pairs use only three colours: they are drawn separately and written over the
  start of the sequence, as the real games do it ([make_sequence](../../chainbot/rules.py#L261)).

## Try it

This runs the chain from the picture with the program's own functions. `field` turns a drawing into a board; later
examples use it again.

```python
import numpy as np
from chainbot import core

def field(*rows):
    """A field from text, top row first. R G B Y P are colours, # is garbage."""
    b = core.new_board()
    for y, row in enumerate(reversed(rows)):
        for x, ch in enumerate(row):
            b[x, y] = ".RGBYP#".index(ch)
    return b

b = field(".RG...",
          "RGB...",
          "RGB...",
          "RGB...")
heights = np.zeros(6, np.int32)
core.get_heights(b, heights)
core.place(b, heights, 3, 0, 3, 4)      # column 4 (counted from 0), partner up, blue axis, yellow partner

mark, fall = np.zeros((6, 13), np.int8), np.zeros((6, 13), np.int8)
link = total = 0
while True:
    points, blobs = core.find_pops(b, mark, link + 1)
    if blobs == 0:
        break
    link, total = link + 1, total + points
    print(f"link {link}: {blobs} blobs, {points} points")
    core.remove_marked(b, mark)
    core.gravity(b, fall)
print(f"{total} points, {total // 70} garbage")
```

```text
link 1: 4 blobs, 40 points
link 2: 4 blobs, 320 points
link 3: 4 blobs, 640 points
1000 points, 14 garbage
```

## Check yourself

1. In the third link of a chain, five red and four blue blobs pop at once. How many points is that?
2. You may add one more link to your 7-link chain, or make its last group six blobs instead of four. Which is better?
3. What becomes of a blob dropped on a column that is already 12 blobs high? And on one that is 13 high?

<details><summary>Answers</summary>

1. $10 \times 9 \times (16 + 3 + 2) = 1890$.
2. The link, by far. An eighth link adds 6,400 points. Two more blobs in the seventh link make it
   $10 \times 6 \times (128 + 3) = 7{,}860$ instead of 5,120, which adds 2,740.
3. On 12 it lands in the hidden row, where it connects to nothing until something below it pops. On 13 there is no cell
   left and it vanishes ([drop_blob](../../chainbot/core.py#L94)). In the third column 12 is already too high: the next
   pair cannot appear.

</details>

[← 1. The whole program](01-the-whole-program.md) · [Contents](README.md) · [3. The rules kernel →](03-the-rules-kernel.md)
