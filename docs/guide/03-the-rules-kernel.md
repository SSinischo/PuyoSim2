# 3. The rules kernel

[← 2. Puyo rules as numbers](02-puyo-rules-as-numbers.md) · [Contents](README.md) · [4. Time and garbage →](04-time-and-garbage.md)

*After this lesson you can read [core.py](../../chainbot/core.py), the 400 lines that everything else stands on.*

## A field is a small array

A Puyo field is a NumPy array of 6 × 13 small integers, indexed `[column, row]`, with row 0 at the bottom. 0 is empty, 1
to 5 are colours, 6 is garbage. Columns come first because gravity, stacking and dropping all work on one column at a
time, and this way a column lies in one piece in memory.

Most functions also take `hs`, the height of each column. Dropping a blob is then two assignments: write the colour at
`[x, hs[x]]` and raise `hs[x]` by one.

| Function | What it does |
|---|---|
| [place](../../chainbot/core.py#L105) | drops the two blobs of a pair, the lower one first |
| [find_pops](../../chainbot/core.py#L224) | marks every group of four or more and the garbage beside it, and returns the points |
| [remove_marked](../../chainbot/core.py#L234) | empties the marked cells |
| [gravity](../../chainbot/core.py#L243) | lets everything fall and reports how far, for the animation |
| [resolve](../../chainbot/core.py#L299) | repeats the three above until nothing pops: a whole chain |
| [resolve_fast](../../chainbot/core.py#L263) | the same without fall distances, for the search |
| [drop_garbage](../../chainbot/core.py#L328) | drops garbage: full rows, then the rest into random columns |
| [legal_moves](../../chainbot/core.py#L356) | which of the 22 placements can be reached |

## Finding groups

Which cells belong to the same group is a question of connected components, and
[group_size_at](../../chainbot/core.py#L122) answers it with a flood fill. Starting from one cell, it keeps a queue,
takes a cell out, and adds every neighbour of the same colour that it has not seen yet. Two details are worth noticing.

- **The queue is the answer.** Cells are never removed from it, an index just walks along it. When the walk ends, the
  list holds exactly the cells of the group.
- **Visited cells carry the negative colour** while the fill runs. The usual alternative, a second array of flags, would
  have to be cleared before every call.

A blob without a neighbour of its own colour cannot be part of a group, so [_find_pops_g](../../chainbot/core.py#L159)
looks at the four neighbours first and starts a fill only where there is one.

Gravity is a single pass up each column with two positions, one reading and one writing. Whatever is read is written to
the lowest free cell. This is the same trick as removing elements from a list in place, and it needs no extra memory.

## Which placements are legal

A pair does not simply appear in its column; somebody has to steer it there. The rule in
[legal_moves](../../chainbot/core.py#L356) is this: starting from the third column, walk left and right until a column
is filled to the top visible row. Only columns inside that walk can be used, and both blobs must stay inside it.

This is deliberately careful. With good timing a player can sometimes turn a pair over the edge of a full column. The
program does not count on it. If it did, a search might plan a move that the steering code cannot carry out
([lesson 25](25-from-decision-to-buttons.md)), and that is a worse mistake than missing a rare placement.

## Fast, and only one

The functions are ordinary Python, compiled to machine code by [numba](https://numba.pydata.org) when they are first
used. Playing the three-link chain of [lesson 2](02-puyo-rules-as-numbers.md) through takes about 1 microsecond compiled
and about 140 in plain Python. A search tries hundreds of thousands of placements for a single decision, so this is the
difference between a strong AI and none.

There is one implementation of the rules, and everybody uses it: the game you play, the headless matches, the search,
the training of the neural bots. An AI can therefore never believe in a rule that the game does not have. Later the
program gains a second, much faster form of the same rules ([lesson 11](11-bitboards.md)). It is allowed to exist only
because the tests check it against this one on thousands of fields. This first version is the *reference*.

## Try it

A good way to understand a kernel is to write the slow and obvious version and compare. Tests like this one, where two
implementations check each other, are called *differential tests*, and this project relies on them.

```python
import numpy as np
from chainbot import core
from chainbot.rules import CHAIN_POWER, COLOR_BONUS, GROUP_BONUS

def simple_chain(b):
    """Points of a whole chain, written for clarity."""
    total = link = 0
    while True:
        groups, seen = [], set()
        for x in range(6):
            for y in range(12):                                  # the hidden row never pops
                if (x, y) in seen or b[x, y] in (0, 6):
                    continue
                group, todo = set(), [(x, y)]
                while todo:
                    cx, cy = todo.pop()
                    if (cx, cy) in group:
                        continue
                    group.add((cx, cy))
                    for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                        if 0 <= nx < 6 and 0 <= ny < 12 and b[nx, ny] == b[x, y]:
                            todo.append((nx, ny))
                seen |= group
                if len(group) >= 4:
                    groups.append(group)
        if not groups:
            return total, link
        link += 1
        colours = {int(b[next(iter(g))]) for g in groups}
        bonus = CHAIN_POWER[link - 1] + COLOR_BONUS[len(colours)] + sum(GROUP_BONUS[min(len(g), 11)] for g in groups)
        total += 10 * sum(len(g) for g in groups) * max(1, min(999, int(bonus)))
        gone = set().union(*groups)
        for x, y in list(gone):
            for c in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= c[0] < 6 and 0 <= c[1] < 12 and b[c] == 6:
                    gone.add(c)
        for x in range(6):
            rest = [b[x, y] for y in range(13) if (x, y) not in gone and b[x, y]]
            b[x] = rest + [0] * (13 - len(rest))

rng = np.random.default_rng(1)
mark, fall, info = np.zeros((6, 13), np.int8), np.zeros((6, 13), np.int8), np.zeros(4, np.int32)
different = longest = 0
for _ in range(3000):
    b = core.new_board()
    for x in range(6):
        h = rng.integers(0, 14)
        b[x, :h] = rng.choice([1, 2, 3, 4, 6], h, p=[.22, .22, .22, .22, .12])
    slow = simple_chain(b.copy())
    fast = core.resolve(b, mark, fall, info, 0), int(info[0])
    different += slow != fast
    longest = max(longest, fast[1])
print(f"3000 random fields, {different} differences, longest chain {longest}")
```

```text
3000 random fields, 0 differences, longest chain 6
```

## Check yourself

1. `group_size_at` ends with a loop over the cells it found. What is it for?
2. Column 5 is filled to the top visible row, and all others are low. How many of the 22 placements remain?
3. Why does `find_pops` need to know which link of the chain this is?

<details><summary>Answers</summary>

1. It gives the cells their positive colour back, so that the field is unchanged after the call.
2. Columns 1 to 4 are left. Four placements with the partner up, four with it down, and three each for right and
   left: 14.
3. Only for the points: the chain power depends on it. The groups are the same either way.

</details>

[← 2. Puyo rules as numbers](02-puyo-rules-as-numbers.md) · [Contents](README.md) · [4. Time and garbage →](04-time-and-garbage.md)
