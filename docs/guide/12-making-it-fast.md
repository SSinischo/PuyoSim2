# 12. Making it fast

[← 11. Bitboards](11-bitboards.md) · [Contents](README.md) · [13. The rules of Tetris →](13-tetris-rules.md)

*After this lesson you know what the odd-looking options and tables in the kernels are for, and how to make a program
faster without changing a single decision.*

## Why bother?

A Strong decision tries about 265,000 placements. In plain Python, at more than 100 microseconds each, that would take
half a minute. Live, the answer has to be there almost as soon as the pair appears. And whoever tunes the AI plays
thousands of games. With a slow program you cannot find a 2% improvement, because you cannot afford the games that would
show it ([lesson 5](05-measuring-strength.md)). Speed was the precondition for most of the progress in this project.

This is how the time for one decision fell, in the order in which it happened:

| Step | Idea | Effect |
|---|---|---|
| compiled kernels | translate Python to machine code with [numba](https://numba.pydata.org) | 1 µs instead of 137 µs for a small chain |
| no repeated work | shared beginning, remembered evaluations, tables | Strong 230 → 168 ms |
| threads | sampled futures are independent of each other | Strong 108 → 24 ms, Max 391 → 116 ms |
| bitboards | 64 cells at once ([lesson 11](11-bitboards.md)) | kernels 4 to 6 times faster |
| second round | bit planes, no hidden bookkeeping, no full sorting | Strong 256 → 122 ms on one thread |

(The rows do not connect to each other, because in between the levels were made to think wider and deeper. Every row
compares the same search before and after.)

## Do not do the same work twice

**Shared beginning.** All sampled futures start with the same three visible pairs. That part is searched once
([lesson 9](09-the-unseen-pairs.md)).

**Remembered evaluations.** Different moves can lead to the same field, for example when two equal pairs swap places. In
Puyo about every tenth candidate is such a copy. In Tetris it is 40 to 70%, because the hold slot lets you place the
same pieces in several orders. The beam keeps a hash table of the fields it has met at the current depth. A field that
comes up again is not evaluated again, and only the better of the two lines survives. Otherwise the beam would fill up
with copies and lose the variety it exists for.

**Tables.** The probabilities of [lesson 9](09-the-unseen-pairs.md) depend on two small whole numbers, so they are
computed once when the program starts.

## A hash that wasn't random enough

The table does not store fields, only a 64-bit hash of each. If two different fields have the same hash, the search
takes one for the other. How likely is that? For $n$ random hashes, the expected number of collisions is about

$$\binom{n}{2} \cdot 2^{-64} \approx \frac{(4.3 \times 10^6)^2}{2 \cdot 1.8 \times 10^{19}} \approx 5 \times 10^{-7}
\quad\text{for } n = 4.3 \text{ million.}$$

We counted: 600. The hash function multiplied and shifted in a way that looked thorough, but fields in a search are very
similar to one another, and small differences cancelled out. So now and then the search used a wrong value or threw away
a good line. Nobody had noticed, because the AI still played well.

The new function multiplies pairs of words to 128-bit products and combines both halves
([mix](../../chainbot/ai/bits.py#L141), [field_hash](../../chainbot/ai/bits.py#L477)). It has no collisions in the same
test. The lesson: a probability argument is worth only as much as its assumption, here "random hashes". Count.

## What numba hides

Two costs do not show in the source code.

- **Reference counting.** Numba counts how many places use an array, to know when it can be freed. This happens with
  atomic instructions, which are slow. For a function as small as "put a pair on the field" the counting took 56
  nanoseconds and the work 4.5. Functions that only touch arrays of their caller do not need it. They are compiled with
  the options `LEAF` ([core.py](../../chainbot/core.py#L64)), which switch it off.
- **Allocating memory in a loop.** The beams allocate everything once and then run in a loop that allocates nothing
  ([_beam_loop](../../chainbot/ai/search_core.py#L842)). This explains the long parameter lists.

Compiling takes a while, so the machine code is kept in `.numba_cache`. Numba notices when a function's own file has
changed, but not when a function from *another* file that was built into it has. That could leave you testing old code.
So the folder is named after a hash of all kernel sources ([_kernel_cache_dir](../../chainbot/core.py#L16)): change
anything and everything is compiled again.

## Do not sort what you throw away

At each depth the beam has some 2,500 candidates and keeps 128. Sorting them all is wasteful. Quickselect finds the
128th best value in linear time ([kth_largest](../../chainbot/ai/bits.py#L149)), and only the survivors are sorted. When
two values are equal, the order of creation decides. Without such a rule, "the same search" could give different moves,
and the next section would be impossible.

## How do you know that nothing broke?

An optimised kernel must make **the same decisions** as the old one, not similar ones. That is easy to test and very
strict: play games with fixed seeds, and compare every move. For the last round these were 1,231 decisions in Puyo and
1,440 in Tetris.

Threads could spoil this, because nobody knows which one finishes first. Therefore all random pairs are drawn *before*
the threads start, and the results are collected in a fixed order. In benchmarks every AI uses a single thread anyway:
the games themselves run in parallel, one per processor core.

## Speed into strength

With unchanged settings a faster AI does not play better. The time has to be spent. With the bitboards, Hard and the
stronger levels got wider and deeper searches and new weights. The new Strong beat the old one 106 to 22.

## Try it

How many different fields do two and three pairs lead to? And does the number of threads change a decision?

```python
import numpy as np
from chainbot import core
from chainbot.ai.search import SearchAI
from chainbot.engine import Match
from chainbot.rules import MOVE_ROT, MOVE_X, W

def after(board, pair):
    for x, rot in zip(MOVE_X, MOVE_ROT):
        b, heights = board.copy(), np.zeros(W, np.int32)
        core.get_heights(b, heights)
        core.place(b, heights, x, rot, *pair)
        yield b

fields, orders = [core.new_board()], 1
for pair in [(1, 2), (2, 3), (1, 4)]:
    results = [b for f in fields for b in after(f, pair)]
    orders *= len(MOVE_X)
    fields = list({b.tobytes(): b for b in results}.values())
    print(f"after {pair}: {orders:6,} orders of moves, {len(fields):5,} different fields")

m = Match(seed=5)
m.advance()
for threads in (1, 8):
    d = SearchAI("strong", seed=1, threads=threads).decide(m.observe(0), budget_ms=60_000)
    print(f"{threads} thread(s): move {d.move}, value {d.value:.6f}, plan {d.plan[:4]}")
```

```text
after (1, 2):     22 orders of moves,    22 different fields
after (2, 3):    484 orders of moves,   460 different fields
after (1, 4): 10,648 orders of moves, 9,808 different fields
1 thread(s): move 0, value 5316.422895, plan [0, 0, 0]
8 thread(s): move 0, value 5316.422895, plan [0, 0, 0]
```

And the time (yours will differ):

```python
# varies
import time
from chainbot.ai.search import SearchAI
from chainbot.engine import Match

m = Match(seed=5)
m.advance()
SearchAI("hard", seed=1).decide(m.observe(0), budget_ms=60_000)        # loads the compiled code
for level in ("hard", "strong", "max"):
    for threads in (1, 8):
        start = time.perf_counter()
        for seed in range(5):
            SearchAI(level, seed=seed, threads=threads).decide(m.observe(0), budget_ms=60_000)
        print(f"{level:6} {threads} thread(s): {(time.perf_counter() - start) / 5 * 1000:5.0f} ms")
```

```text
hard   1 thread(s):     4 ms
hard   8 thread(s):     2 ms
strong 1 thread(s):    85 ms
strong 8 thread(s):    18 ms
max    1 thread(s):   238 ms
max    8 thread(s):    42 ms
```

## Check yourself

1. Why does the table use the hash alone and not compare the fields themselves?
2. Eight threads make Strong four times faster, not eight times. Give two reasons.
3. A new kernel makes 99.9% of its decisions like the old one. Is that good enough?

<details><summary>Answers</summary>

1. Comparing six words for every hit costs time and memory. With a good 64-bit hash, an error is so unlikely that it
   does not matter. With a bad one it does.
2. The visible pairs are searched before the threads start and the decision is made after they finish, both on one
   thread (Amdahl's law). And there are 12 futures for 8 threads, so in the second round half of them have nothing to
   do.
3. It means there is a bug or an unfixed order for equal values. Both should be found before you go on, because
   otherwise you can never again tell a harmless difference from a new error.

</details>

[← 11. Bitboards](11-bitboards.md) · [Contents](README.md) · [13. The rules of Tetris →](13-tetris-rules.md)
