# 7. Chain potential

[← 6. Beam search](06-beam-search.md) · [Contents](README.md) · [8. Judging a field →](08-judging-a-field.md)

*After this lesson you know the one idea that makes the Puyo AI build: how it can see an eleven-link chain in a field
where nothing pops.*

## The reward is too far away

The search of [lesson 6](06-beam-search.md) looks at most 12 or 13 pairs ahead, and the last nine or ten of those are
guesses. A big chain takes some thirty pairs to build. While it grows, the score hardly moves: a few points for dropping
blobs quickly, nothing else. A search that only counted points would find every quiet placement equally worthless and
would pop four blobs whenever it could.

In the language of reinforcement learning this is a problem of *sparse rewards*. The usual cure is a function that
recognises progress before the reward arrives. For Puyo there is an unusually good one.

## Do not recognise the chain. Try it.

A well-built chain stands on the field complete, like a row of dominoes. All it lacks is the blob that knocks over the
first one. So the AI asks a simple question about every field:

> What is the biggest chain that one or two more blobs of a colour, dropped into one column, would set off?

It answers by experiment. For each column that can be reached and each colour, it drops one blob on top, and if that
does not complete a group, a second one. If a group of four forms, it runs the whole chain with the exact rules and
notes the points. The largest result is the field's **potential**. With 6 columns, 4 colours and 1 or 2 blobs, that
makes at most 48 experiments per field.

![A field with an eleven-link chain waiting for one yellow blob](figures/potential.svg)

Nothing here knows what a good shape is. The rules themselves say what the field is worth, and any structure that works
counts, including ones no human would build. The well-known patterns of human play, such as stairs and sandwiches,
appear in the AI's fields without any rule asking for them. They are simply what longer chains look like.

Because the potential rises with nearly every good placement, the distant reward has turned into a slope the beam search
can climb: a three-link potential becomes a four-link one, and so on.

## How the code does it

[_potential_bits](../../chainbot/ai/search_core.py#L523) is the version the search uses. It is called for every field,
so it avoids all needless work:

- A new blob can only complete a group with a colour that touches the place where it lands. All other colours are
  skipped.
- The first link is known already, because the group has just been found. It is taken off the field directly, and only
  from the second link on does the general chain code run.
- The result is kept for each colour separately (`pc`). The question of [lesson 9](09-the-unseen-pairs.md), whether the
  right colour will actually come, needs that.

A chain that still lacks two blobs counts a little less than one lacking only one: 80% in the original weights. Tuning
later set that factor to about 1 ([lesson 8](08-judging-a-field.md), [lesson 23](23-tuning.md)).

The app shows you the same function. "Chain trigger view" (key T) outlines the group that would start the biggest chain
on your own field; it comes from [find_trigger](../../chainbot/ai/search.py#L237).

## What it cannot see

- **Chains that need more.** A chain waiting for three blobs, or for blobs in two different columns, does not count.
- **Material without a trigger.** Three blobs of a colour in a good place are progress, but until they are part of a
  chain that can be started, the potential does not move. The other terms of the evaluation fill this gap
  ([lesson 8](08-judging-a-field.md)).
- **Whether it is time.** The potential says how big the chain is, not whether firing it now wins the game
  ([lesson 10](10-when-to-fire.md)).

We tried to look further by also testing how one more blob would *extend* the chain. It cost time and brought nothing:
49.6% of 512 matches. A likely reason: the beam search looks ahead already, and an evaluation that does the same mostly
repeats its work.

## Try it

A solo game at difficulty 8.5. The score stays flat while the chain grows, and then everything comes at once.

```python
from chainbot.ai.search import SearchAI, find_trigger
from chainbot.engine import Match

m = Match(seed=5, kinds=["puyo"])
ai = SearchAI("8.5", seed=1)
player = m.players[0]
m.advance()
for pair in range(1, 60):
    d = ai.decide(m.observe(0))
    m.apply_move(0, d.x, d.rot)
    m.advance()
    if d.intent != "build":
        print(f"pair {pair}: {d.intent}! score {player.score:,}")
        break
    if pair % 4 == 0:
        t = find_trigger(player.board, max_extra=2)
        print(f"pair {pair:2}: score {player.score:4}, waiting: {t['chain']:2} links, {t['score']:6,} points")
```

```text
pair  4: score   38, waiting:  1 links,     40 points
pair  8: score   79, waiting:  2 links,    540 points
pair 12: score  111, waiting:  3 links,  1,180 points
pair 16: score  139, waiting:  5 links,  6,580 points
pair 20: score  161, waiting:  8 links, 23,320 points
pair 24: score  176, waiting:  9 links, 30,900 points
pair 28: score  226, waiting: 10 links, 44,640 points
pair 31: fire! score 60,413
```

## Check yourself

1. A field holds two separate chains: one of 6 links and one of 4. What is its potential?
2. Why is it enough to drop the test blobs on top of a column? Could a chain not be triggered in the middle?
3. The potential of a field drops from 9 links to 2 after a placement, although nothing popped. What has probably
   happened?

<details><summary>Answers</summary>

1. The points of the 6-link chain. The smaller one is ignored (a separate weight for the best chain of *another* colour
   exists, but it is off by default).
2. New blobs can only arrive from above. What happens in the middle happens by itself once the first group pops.
3. The pair was laid on the spot where the trigger belongs. The chain is still there, but buried.

</details>

[← 6. Beam search](06-beam-search.md) · [Contents](README.md) · [8. Judging a field →](08-judging-a-field.md)
