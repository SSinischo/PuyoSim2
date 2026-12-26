# 11. Bitboards

[← 10. When to fire](10-when-to-fire.md) · [Contents](README.md) · [12. Making it fast →](12-making-it-fast.md)

*After this lesson you can read [bits.py](../../chainbot/ai/bits.py), and you know why the search finds groups of four
without ever looking at a single cell.*

The rules kernel of [lesson 3](03-the-rules-kernel.md) walks through the cells of a field one after another. The search
uses a second implementation of the same rules, in which one machine instruction works on up to 64 cells at once. This
lesson is about three tricks. Each of them replaces a loop with a handful of bit operations.

## A field in six words

A cell holds a number from 0 to 6, which needs three bits. Take all the lowest bits of the field and put them into one
bit pattern, the middle bits into a second one and the highest bits into a third. Each of these *planes* needs
$6 \times 16$ bits, which is two 64-bit words:

![Where the cells of the field live in the two words of a plane](figures/bit-layout.svg)

A column gets 16 bits although only 13 rows are in use. So moving a whole field up by one row is a shift by 1, and
moving it one column to the right is a shift by 16. Blobs that are shifted off the top of a column end up in the unused
bits, not in the next column, and a mask removes them.

Red is $1 = 001_2$, so the red cells are the ones set in the first plane and clear in the others: `p0 & ~p1 & ~p2`. That
is what [colour](../../chainbot/ai/bits.py#L237) computes.

## Trick 1: which neighbours have the same colour?

Two cells have the same colour if they agree in all three planes. The exclusive or `p ^ (p << 1)` compares every cell
with the one below it, in one step: the result is 0 exactly where the two bits are equal. Do that for the three planes,
combine the results, drop empty cells and garbage, and you have a pattern $U$ of all blobs that sit on a blob of their
own colour. A shift by 16 gives the same for the left neighbour ([same_colour](../../chainbot/ai/bits.py#L275)).

Shift $U$ down by one and you get the blobs that have an equal one *above* them. With the four patterns below, above,
left and right you can count: a few ANDs and ORs tell which blobs have at least two equal neighbours and which have at
least three ([two_or_three](../../chainbot/ai/bits.py#L299)). All colours are handled at the same time.

## Trick 2: groups of four without a flood fill

Which blobs pop? Normally you find the groups with a flood fill and count them. But the only question is whether a group
has *at least four* cells, and there is a local test for that:

> A connected group has four or more cells exactly if it contains a cell with three or more neighbours in the group,
or > two adjacent cells with at least two neighbours each.

*Proof.* If one cell has three neighbours, that makes four cells. If $a$ and $b$ are adjacent and each has another
neighbour, $a'$ and $b'$, then these are different cells: were they the same, $a$, $b$ and $a'$ would form a triangle,
and a grid has none (colour it like a chessboard: neighbours always differ). So again there are four. Conversely, a
group in which nobody has three neighbours is a path or a ring. A path of four or more has two adjacent inner cells, and
in a ring every cell has two neighbours. $\square$

Call the cells found by this test the *core*. Every other cell of a large group is next to a core cell (question 2
below). So the whole algorithm is: find the core, add its neighbours of the same colour, done. That is a few dozen
operations on whole words, without recursion and without a list of visited cells. See the comment in
[chain](../../chainbot/ai/bits.py#L372).

## Trick 3: gravity with two instructions

When blobs disappear, the others fall. Think of a column as a string of bits: the holes must be removed and everything
above moves down. Modern processors have an instruction for exactly this:

- `pext(p, k)` collects the bits of $p$ at the positions marked in $k$ and pushes them together at the low end.
- `pdep(q, d)` does the reverse: it deals the low bits of $q$ out to the positions marked in $d$.

Let $k$ mark the cells that stay, and let $d$ mark the same number of cells in each column, filled from the bottom.
Extract with $k$, deposit with $d$, once per plane, and four columns have fallen
([settle](../../chainbot/ai/bits.py#L355)). For processors without these instructions there is a slower replacement in
software.

## What it brought

Both kernels, playing out the same chain (measured inside compiled code, so without the cost of a call from Python):

| | rules kernel | bitboards |
|---|---|---|
| 3 links | 414 ns | 42 ns |
| 11 links | 3,431 ns | 149 ns |

The first version of the bitboards made the searches 4 to 6 times faster. Two days later a second version doubled the
speed again. It stores planes, where the first one had a pattern for every colour, and it introduced the core trick.

Two implementations of one set of rules are a risk. That is why the slow one remains the reference: the engine uses it,
and [test_bitboards.py](../../tests/test_bitboards.py) plays thousands of random fields through both. You can do the
same.

## Try it

```python
import numpy as np
from chainbot import core
from chainbot.ai import bits
from chainbot.rules import W, H

def field(text):
    b = core.new_board()
    for y, row in enumerate(reversed(text.split())):
        for x, ch in enumerate(row):
            b[x, y] = ".RGBYP#".index(ch)
    return b

words = np.zeros(bits.NW, np.uint64)
bits.from_board(field(".RG... RGB... RGBY.. RGBB.."), words)
red, _ = bits.colour(words, 1)
columns = [f"{int(red):064b}"[i:i + 16] for i in (48, 32, 16, 0)]
print("red in columns 1 to 4, lowest row on the right:")
for c in columns:
    print("  ", c)
print("points, links, popped blobs:", bits.chain(words, 0))

rng = np.random.default_rng(1)
mark, fall = np.zeros((2, W, H), np.int8)
info = np.zeros(4, np.int32)
equal = 0
for _ in range(20_000):
    b = core.new_board()
    for x in range(W):                                          # random columns of three colours and some garbage
        h = rng.integers(0, H + 1)
        b[x, :h] = rng.choice([1, 2, 3, 6], size=h, p=[.3, .3, .3, .1])
    bits.from_board(b, words)
    points = core.resolve(b, mark, fall, info, 0)               # slow kernel: b is now the field after the chain
    result = bits.chain(words, 0)
    after = core.new_board()
    bits.to_board(words, after)
    equal += result == (points, info[0], info[1]) and (after == b).all()
print(f"{equal:,} of 20,000 random fields: same points, same links, same field afterwards")
```

```text
red in columns 1 to 4, lowest row on the right:
   0000000000000111
   0000000000001000
   0000000000000000
   0000000000000000
points, links, popped blobs: (1000, 3, 12)
20,000 of 20,000 random fields: same points, same links, same field afterwards
```

## Check yourself

1. Why does `p << 16` need extra care between the fourth and the fifth column?
2. Show that every cell of a group with four or more cells is in the core or next to a core cell.
3. The trick answers "at least four?". Which part of the score still needs the exact size of every group, and how does
   the code avoid the work most of the time?

<details><summary>Answers</summary>

1. They live in different words. The bits that leave the first word at the top must enter the second one at the bottom,
   which is what the `>> 48` in the code does.
2. Take a cell $c$ outside the core. If it had two neighbours, none of these could have a second neighbour, because then
   both would be in the core. The group would be $c$ and two others: three cells, a contradiction. So $c$ has one
   neighbour $d$. The group goes on beyond $d$. If $d$ has three neighbours, it is in the core. If it has two, $c$ and
   $e$, then $e$ must have another neighbour, since the group has at least four cells. So $d$ and $e$ are adjacent with
   two neighbours each, and $d$ is in the core.
3. The bonus for large groups. If fewer than eight blobs pop, they form a single group, so its size is the number of set
   bits. Otherwise the blobs are counted per colour, and only when one colour has eight or more is a flood fill needed
   ([split_bonus](../../chainbot/ai/bits.py#L312)).

</details>

[← 10. When to fire](10-when-to-fire.md) · [Contents](README.md) · [12. Making it fast →](12-making-it-fast.md)
