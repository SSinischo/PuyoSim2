# 10. When to fire

[← 9. The unseen pairs](09-the-unseen-pairs.md) · [Contents](README.md) · [11. Bitboards →](11-bitboards.md)

*After this lesson you know the rules that decide between firing and building on, and the experiment they come from.*

## The dilemma

A finished chain is a loaded gun, and the opponent can see it. Fire, and they get about 1.7 pairs of time per link and
full knowledge of what is coming ([lesson 4](04-time-and-garbage.md)). Wait, and your chain grows, but so does theirs,
and they may fire first.

How much depends on this? In games between two Strong AIs, the player who fires the first chain of seven links or more
wins 60%. If the answer to it stays below 90% of its size, the answering player almost always loses. If the answer is
more than 110%, they win 94%. One decision settles most games.

A search cannot solve this by itself, since it looks at one field only. So the AI has a second part, a list of rules
that takes the results of the search and chooses. It is [_decide](../../chainbot/ai/search.py#L685). The first rule that
applies wins.

## What can they answer?

Before firing, the AI puts itself in the opponent's seat ([_opp_response](../../chainbot/ai/search.py#L548)):

1. Take their field, as it will be when any chain of theirs has finished.
2. Work out how many pairs they can place before the garbage lands: [resolve_turns](../../chainbot/ai/search.py#L43) is
   $1 + \lfloor \text{links} \times 82/48 \rfloor$, so 19 for an 11-link chain.
3. Run a small beam search on *their* field for that many moves (12 at most), with the pairs they can see and random
   ones after that. Do it three times and take the **largest** chain found.

The largest and not the average, because the two errors do not cost the same. Overestimating the opponent delays an
attack. Underestimating them loses the game.

## The rules

Let $S$ be the points of our best chain now, $N$ what remains of it after cancelling garbage that is on its way to us,
$A$ their expected answer, and $P$ the *promise*: the chain we can expect if we build on, taken from the sampled futures
of [lesson 9](09-the-unseen-pairs.md).

| Rule | Fires when |
|---|---|
| Kill | $N - A$ is enough garbage to fill their spawn column, and the chain is either nearly grown ($S \ge 0.85\,P$) or far ahead ($N \ge 1.3\,A$) |
| Fire | $1.08\,S \ge P$: it can hardly grow any more; and $N \ge 0.95\,A$: it matches their answer |
| Crowded | our own field is nearly full and nothing better is coming: $S \ge 1.2\,P$ |
| otherwise | build on |

Under attack, other rules come first. If garbage is on its way:

- A chain that cancels **all** of it is fired. If a small one is enough and leaves the main chain standing, the small
  one is used.
- If nothing suffices yet and the opponent's chain is still running, the AI goes on building, but only as long as the
  futures promise a bigger chain *before the garbage lands* than it can fire now.
- When time runs out, a partial answer is better than none if the garbage would be fatal, or if it removes at least
  half.
- Fewer than six garbage blobs, less than one row, are simply accepted, unless they would be fatal.

All this is for the levels from Normal up. Beginner and Easy fire as soon as a chain reaches a fixed size (40 and 900
points).

## An experiment with a coin

The numbers 0.85, 1.3, 0.95 and 1.2 were not thought up. The old rules had other ones, chosen by hand, and every attempt
to improve them by playing matches failed: other safety factors scored 39 to 48%, other limits for a crowded field 40 to
46%.

Then we turned the question round. In 13,400 games, once per game, at a moment when a chain could be fired, **a coin**
decided between firing and building on. We recorded the situation and who won. Since the coin knows nothing about the
situation, any difference between the two groups is caused by the decision. This is a randomised controlled trial, as in
medicine, and one set of games answers questions about every rule at once:

- Firing because the spawn column was high won 15% of the time. Building on in the same situation won 30%. The rule had
  it backwards.
- Killing with a chain that could still grow a lot won 84%, waiting 89%.
- With a grown chain, firing was better from about 95% of the opponent's expected answer onwards.

The new rules were read off these tables. In new games Hard then won 56.2 ± 1.1% and Strong 55.9 ± 1.8% against their
former selves. The same experiment against Tetris players gained nine points ([lesson 18](18-puyo-against-tetris.md)).

## Try it

The same field, three opponents. Only their field differs.

```python
from chainbot import core
from chainbot.ai.search import SearchAI
from chainbot.engine import Match

def field(text):
    b = core.new_board()
    for y, row in enumerate(reversed(text.split())):
        for x, ch in enumerate(row):
            b[x, y] = ".RGBYP#".index(ch)
    return b

big = field(".B...R BB...Y YY..YR YG.RGR RG.RRB RG.GYY BYYRRY BYGBGB RRBYBB RBBRGG YYYBGR RGGGBB")
small = field(".RG... RGB... RGB... RGB...")

for name, theirs in (("nothing", core.new_board()), ("three links", small), ("eleven links", big)):
    m = Match(seed=3)
    m.seq[0], m.seq[1], m.seq[2] = (4, 1), (2, 3), (1, 1)          # the first pair brings the yellow trigger
    m.players[0].board[:], m.players[1].board[:] = big, theirs
    m.advance()
    d = SearchAI("9.6", seed=1).decide(m.observe(0), budget_ms=60_000)
    reasons = d.note.split("; ")
    print(f"they have {name}: {d.intent}")
    print("  ", reasons[1] if d.intent == "kill" else reasons[0])
```

```text
they have nothing: kill
   in the 19 moves it takes to resolve, their best answer is about 40
they have three links: kill
   in the 19 moves it takes to resolve, their best answer is about 140
they have eleven links: build
   potential now 11-chain (52,680 pts, 1 blob away)
```

Against an equal chain it builds on. The opponent would see the attack and answer it in full.

## Check yourself

1. Why does the AI compare its chain with the *promise*, and not simply fire at, say, 40,000 points?
2. You fire a chain worth 300 garbage. The opponent is expected to answer with 250 and has 60 free cells below the spawn
   point's height. Is it a kill?
3. Someone proposes: "Let us log 13,400 normal games and compare the ones where the AI fired early with the others."
   What is wrong with that?

<details><summary>Answers</summary>

1. The right size depends on the situation. A chain of 40,000 points is grown on a full field and half-grown on one with
   plenty of room. Fixed thresholds are what the weak levels use, and against Tetris one of them cost 17 points of win
   rate every time it fired ([lesson 18](18-puyo-against-tetris.md)).
2. No. 50 garbage would get through, and about 60 are needed.
3. The AI fired early in those games *for a reason*, for example because it was in trouble. The groups differ in more
   than the decision. Only the coin makes them comparable.

</details>

[← 9. The unseen pairs](09-the-unseen-pairs.md) · [Contents](README.md) · [11. Bitboards →](11-bitboards.md)
