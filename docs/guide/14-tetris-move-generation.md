# 14. Where can this piece go?

[← 13. The rules of Tetris](13-tetris-rules.md) · [Contents](README.md) · [15. Judging a Tetris field →](15-tetris-evaluation.md)

*After this lesson you know how the program finds every place a Tetris piece can reach, first as a textbook graph search
and then with whole columns at a time.*

In Puyo the list of moves is a table with 22 entries. In Tetris it depends on the field. A piece can slide under an
overhang once it lies on the ground, or turn into a gap with a kick. The interesting moves, above all the T-spins, are
exactly those that a simple "choose a column and drop" would miss.

## A graph search

Think of a graph. A node is a position of the piece: rotation centre $(x, y)$ and orientation. An edge is something the
player can do: one step left or right, a turn in either direction with kicks, a drop to the floor. Start where the piece
appears and visit everything that can be reached, breadth first. Every node in which the piece cannot go further down is
a possible placement. That is all there is to [movegen](../../chainbot/tetris/core.py#L284).

Three details matter:

- **How you got there counts.** The same resting place of a T is a T-spin if the last step was a turn, and an ordinary
  placement if it was a shift or a drop. So a node also carries a flag: 0 for shift or drop, 1 for a turn, 2 for a turn
  by the last of the five kicks, which always makes a full T-spin. In all, there are 7,392 nodes.
- **Different nodes, same result.** An S piece looks the same after a half turn. Placements that cover the same cells
  with the same kind of spin count once.
- **A simplification.** A drop goes all the way down. In the game you could also stop a soft drop halfway and slide a
  piece into a gap in the wall of a deep well. Our AIs never try that. It is rarely useful, and leaving it out keeps the
  graph small.

## The same search with whole columns

The search runs this for every field it looks at, thousands of times per decision, so it needed the treatment of
[lesson 11](11-bitboards.md). The fast version stores the field by columns: ten 64-bit words, with row $y$ in bit $y$.
The idea is to stop asking "does the piece fit at $(x, y)$?" and to ask "at *which heights* does it fit in column $x$?",
which one word can answer.

**Fitting.** A piece has four cells. The cell at offset $(d_x, d_y)$ collides at height $y$ if bit $y + d_y$ of column
$x + d_x$ is set. Shift that column by $d_y$ and you have the collisions of this cell for all heights at once. OR the
four cells together, and you have a word `blk` of all heights at which the piece does *not* fit
([fit_words](../../chainbot/tetris/bitcore.py#L62)).

**Moving.** For each orientation $r$ and column $x$, one word $R_{r,x}$ holds the heights reached so far. If $N$ is the
set of new ones, then a step to the right is

$$R_{r,x+1} \leftarrow R_{r,x+1} \;\cup\; (N \setminus \mathrm{blk}_{r,x+1}),$$

one AND and one OR, no matter how many heights are in $N$. Kicks work the same way with an additional shift. Because the
first kick that fits wins, the heights that have already turned are removed before the next kick is tried.

**T-spins.** The flag becomes three words instead of one, and even the three-corner rule is evaluated for all heights at
once, from the columns left and right of the centre ([moves](../../chainbot/tetris/bitcore.py#L91)).

The graph has not changed, but there are now only $4 \times 14 = 56$ nodes, each standing for a whole column of
positions. On random fields this takes 1.7 µs per piece instead of 8.2. Clearing rows is one `pext` per column, the
instruction we know from [lesson 11](11-bitboards.md) ([lock_cols](../../chainbot/tetris/bitcore.py#L319)).

## Easy moves and hard moves

All placements in the list are legal, but not equally easy. "Turn, shift, hard drop" takes a few frames. Sliding under
an overhang means waiting until the piece has come down. So `moves` also marks the *direct* placements, and the search
subtracts a little for each input, more for the others. Which buttons to press is worked out only for the placement that
was finally chosen ([lesson 25](25-from-decision-to-buttons.md)).

## Try it

Here is the graph search in plain Python, compared with the kernel.

```python
from collections import deque
import numpy as np
from chainbot.tetris import core as tc
from chainbot.tetris.rules import PIECE_NAMES, SPAWN_X, SPAWN_Y

def placements(board, piece):
    start = (SPAWN_X, SPAWN_Y, 0)
    todo, seen, found = deque([start]), {start}, set()
    turned = np.zeros(4, np.int32)
    while todo:
        x, y, rot = todo.popleft()
        if not tc.fits(board, piece, rot, x, y - 1):                         # cannot go down: a placement
            found.add(frozenset(tc.piece_cells(piece, rot, x, y)))
        steps = [(x + d, y, rot) for d in (-1, 1) if tc.fits(board, piece, rot, x + d, y)]
        steps.append((x, tc.drop_y(board, piece, rot, x, y), rot))
        for direction in (0, 1):
            if tc.rotate(board, piece, rot, x, y, direction, turned):
                steps.append(tuple(int(v) for v in turned[:3]))
        for s in steps:
            if s not in seen:
                seen.add(s)
                todo.append(s)
    return found

def field(text):
    b = tc.new_board()
    for y, row in enumerate(reversed(text.split())):
        b[y] = sum(1 << x for x, ch in enumerate(row) if ch == "X")
    return b

kernel = tc.MoveGen()
for name, b in (("empty field", tc.new_board()), ("with an overhang", field("XXX..XXXXX XX...XXXXX XXX.XXXXXX"))):
    counts = []
    for piece, letter in enumerate(PIECE_NAMES):
        mine = placements(b, piece)
        theirs = {frozenset(tc.piece_cells(piece, r, x, y)) for x, y, r, _ in kernel.run(b, piece)}
        assert mine == theirs
        counts.append(f"{letter} {len(mine)}")
    print(f"{name}: {', '.join(counts)}")
```

```text
empty field: I 17, O 9, T 34, S 17, Z 17, J 34, L 34
with an overhang: I 17, O 9, T 37, S 18, Z 17, J 35, L 35
```

## Check yourself

1. Why are there 34 placements for L, J and T on an empty field and only 17 for S, Z and I?
2. The search looks ahead six pieces at Strong and can use the hold slot. Roughly how many lines would a complete search
   have to look at?
3. `fit_words` treats walls and floor as filled cells. What does that save?

<details><summary>Answers</summary>

1. L, J and T have four different orientations with $8 + 9 + 8 + 9 = 34$ columns. S, Z and I have only two that differ.
2. With some 25 placements per piece and two pieces to choose from, about 50 per step:
   $50^6 \approx 1.6 \times 10^{10}$. Hence the beam again ([lesson 16](16-tetris-search.md)).
3. Separate checks for the edges. A position outside the field simply collides with a wall that is made of bits.

</details>

[← 13. The rules of Tetris](13-tetris-rules.md) · [Contents](README.md) · [15. Judging a Tetris field →](15-tetris-evaluation.md)
