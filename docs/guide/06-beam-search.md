# 6. Beam search

[← 5. Measuring strength](05-measuring-strength.md) · [Contents](README.md) · [7. Chain potential →](07-chain-potential.md)

*After this lesson you know how the Puyo AI looks twelve moves ahead when even four moves have hundreds of thousands of
outcomes.*

## The tree is too big

A pair can go to 22 places. The three visible pairs already allow about $22^3 \approx 10{,}000$ sequences, a fourth pair
makes it 234,000, and twelve pairs $10^{16}$. Trying everything ends at three or four moves, and a good chain needs
twenty or more.

The other extreme is to be greedy: take the best-looking placement, then the next. That is fast and short-sighted. A
chain is built from placements that look pointless for a while.

**Beam search** lies between the two. It walks the tree level by level (each level is called a *ply*) but keeps only the
best few fields of every level. How many is the **width** $w$ of the beam:

1. Start with the current field.
2. Put the next pair on every kept field in every legal way.
3. Give each of the results a value ([lesson 8](08-judging-a-field.md)).
4. Keep the $w$ best, drop the rest, and go back to step 2 with the pair after that.

![Beam search with width 3](figures/beam-search.svg)

The cost is now at most $\text{depth} \times w \times 22$ fields instead of $22^{\text{depth}}$. The Strong level
searches 12 plies with a width of 128, up to 34,000 fields. Beam search gives no guarantee: if the best line looks poor
at some point, it is lost. A wider beam is insurance against that, and one of the things the stronger levels buy with
their time:

| Level | Beginner | Easy | Normal | Hard | Strong | Maximum |
|---|---|---|---|---|---|---|
| Width × depth | 4 × 1 | 24 × 2 | 24 × 3 | 24 × 8 | 128 × 12 | 256 × 13 |

## What our beam does beyond the textbook

The loop is [_beam_loop](../../chainbot/ai/search_core.py#L842); its docstring lists the steps of one ply.

**It answers per first move.** We do not want the best line, we want to know which placement to make *now*, and later we
will average over several possible futures ([lesson 9](09-the-unseen-pairs.md)). So every line remembers the first move
it began with, and the result is a table with 22 rows: for each first move, the best value reached at the last ply and
the line that got there.

**The same field counts once.** Two placements in the other order often give the same field. From an empty field, three
pairs allowed 5,324 sequences in one test but only 3,102 different fields. Without care the beam fills up with copies of
its favourite. So each field gets a 64-bit hash, and a hash table admits it to the next ply only once. It also spares a
second evaluation.

**Firing ends a line.** When a placement sets off a chain of two or more links, that line stops and its points are noted
separately (`out_fire`). "How much could I build?" and "what could I fire, and when?" are different questions, and
[lesson 10](10-when-to-fire.md) needs both answers.

**Dead lines and dropped lines stay comparable.** If every continuation of a first move loses, that move gets
[DEAD_VAL](../../chainbot/ai/search_core.py#L22), far below any real field. If its lines merely fell out of the beam, it
may not rank above a move that survived to the end. That sounds obvious, and it was once a bug: a move whose
continuations had all died kept the good value of an earlier ply and won. Fixing it was part of a round of repairs that
beat the old Strong in 164 of 256 games.

## Try it

How much does width buy? This lets the beam place twelve pairs on an empty field, for 50 different sequences, and looks
at the biggest chain waiting to be triggered in the end.

```python
import numpy as np
from chainbot import core
from chainbot.ai import search
from chainbot.rules import make_sequence

weights = search.PRESETS["strong"].weights()
for width in (1, 4, 16, 64, 256):
    links, fields = [], 0
    for seed in range(50):
        beam = search._Beam()
        fields += beam.run(core.new_board(), make_sequence(seed, 4)[:12], 12, width, weights, 4)
        best = beam.val.argmax()                    # one value for each of the 22 first moves
        links.append(beam.pot[best, 1])
    print(f"width {width:3}: {np.mean(links):.1f} links after 12 pairs, {fields // 50:6,} fields searched")
```

```text
width   1: 2.5 links after 12 pairs,    232 fields searched
width   4: 3.3 links after 12 pairs,    871 fields searched
width  16: 4.0 links after 12 pairs,  3,405 fields searched
width  64: 4.5 links after 12 pairs, 12,810 fields searched
width 256: 4.9 links after 12 pairs, 49,640 fields searched
```

Each fourfold step in width brings about half a link more, a bit more at the narrow end. The gain grows only with the logarithm of the work,
which is typical for such searches. That is why making the search twice as fast ([lesson 12](12-making-it-fast.md)) is
welcome but no miracle.

## Check yourself

1. What is beam search with width 1? And with unlimited width?
2. Why does a line that fires a big chain not simply compete with the building lines for a place in the beam?
3. Both players see three pairs. Where do the pairs for plies 4 to 12 come from?

<details><summary>Answers</summary>

1. Width 1 is the greedy method. Unlimited width is exhaustive breadth-first search.
2. After firing, its field is nearly empty and would look poor beside the others, although it may be the best thing to
   do. Its worth depends on the opponent, which the field value knows nothing about. So it is set aside for a separate
   decision.
3. They are made up at random, several times over, and the results are averaged. That is
   [lesson 9](09-the-unseen-pairs.md).

</details>

[← 5. Measuring strength](05-measuring-strength.md) · [Contents](README.md) · [7. Chain potential →](07-chain-potential.md)
