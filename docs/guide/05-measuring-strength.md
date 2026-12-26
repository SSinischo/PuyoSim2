# 5. Measuring strength

[← 4. Time and garbage](04-time-and-garbage.md) · [Contents](README.md) · [6. Beam search →](06-beam-search.md)

*After this lesson you can read every result in this guide and judge how much it proves.*

Nearly every design decision in this program was made by letting the new version play the old one. That is only worth
something if you know how far such a result can be off, so this lesson comes before any AI.

## A score is a noisy number

Suppose version A wins with probability $p$. Each game is a coin flip with a standard deviation of at most one half, so
the measured win rate over $n$ games has a **standard error** (SE) of about $50/\sqrt n$ percentage points:

| Games | 64 | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 |
|---|---|---|---|---|---|---|---|
| SE (points) | 6.2 | 4.4 | 3.1 | 2.2 | 1.6 | 1.1 | 0.8 |

About two thirds of all measurements land within one SE of the truth and 95% within two. "55% of 64 games" is therefore
quite compatible with two equal players. Precision is expensive, too: to see a 5-point advantage at two standard errors
you need 400 games, a 2-point advantage takes 2,500, and a 1-point advantage 10,000. When this guide writes 54.2 ± 1.1%,
the second number is the SE.

## Comparing like with like

- **Same pieces, both seats.** Every sequence of pieces is played twice with the seats swapped, so neither side gains
  from a lucky sequence or a seat ([versus](../../tools/benchmark.py#L124)).
- **Old and new in the same engine.** [compare_versions](../../tools/compare_versions.py) takes the AI from any earlier
  commit, loads it under another name (`chainbot_old`) and lets it play the current one. Only the AIs differ.
- **No clock.** In those comparisons every search finishes its full work, however long it takes. With a time limit, a
  busy computer would play worse, and you would be measuring the computer.

## Ratings

Win rates do not add up: if A beats B 75% of the time and B beats C 75% of the time, A does not beat C 150% of the time.
**Elo ratings** do add up. A lead of $d$ points means a win probability of

$$p = \frac{1}{1 + 10^{-d/400}}$$

so 55% is a lead of 35 points, 64% is 100, 75% is 191 and 91% is 400. To rate a player from results against several
opponents, [fit_rating](../../chainbot/ai/levels.py#L141) looks for the rating under which those results are most
likely. Ratings assume that strength is a single number, and for these AIs that is only roughly true: one of them may
beat its neighbour and still be easier prey for a third.

## Deciding when to stop

A neural bot in training replaces its old network only if the new one proves better. The obvious test is "at least 55%
of 40 games". It is a poor one:

![How often three tests promote a candidate, by its true win rate](figures/promotion-tests.svg)

An equally strong network passes it 32% of the time, just by luck. With 256 games the figure is 6%, but then every
hopeless candidate costs 256 games. The trainer uses Wald's **sequential probability ratio test**
([sprt](../../chainbot/nn/train.py#L189)). After each batch of 64 games it adds up how much more likely the results are
if the candidate scores 60% than if it scores 50%. As soon as that evidence is strong enough in either direction, it
stops. The error rates are those of the 256-game test, but an equal candidate is sent home after 151 games on average,
and one that scores 45% after 99.

## The best of many looks better than it is

This is the trap we fell into most often. Try twenty changes that do *nothing* and play 64 games for each. The best of
them will show about 62%. You chose it because it was lucky, and new games do not know that (the *winner's curse*).
Three examples from the project's own history:

| Idea | First games | New games |
|---|---|---|
| Prefer risky chains | 65.6% of 64 | 54.0% of 100 |
| Take every perfect clear that is certain (Tetris) | 62.5% of 112 | 46.1% of 128 |
| Pop a spare group instead of firing first | 56.5% of 448 | 47.5% of 512 |

So there is one iron rule: **judge a change by games that played no part in choosing it.** The same thought is behind
training and test sets in machine learning. The tuning tools of [lesson 23](23-tuning.md) have a separate `check`
command for it, with new piece sequences.

## Try it

```python
from math import comb
import numpy as np

def passes(wins_needed, games, p):
    """Probability of at least so many wins."""
    return sum(comb(games, k) * p**k * (1 - p)**(games - k) for k in range(wins_needed, games + 1))

for games, needed in ((40, 22), (256, 141)):                       # 55%, rounded up
    print(f"{games} games: an equal player passes {passes(needed, games, .5):.0%} of the time, "
          f"a 60% player {passes(needed, games, .6):.0%}")

rng = np.random.default_rng(0)
scores = rng.binomial(64, 0.5, size=(100_000, 20)) / 64             # 20 useless ideas, 64 games each
print(f"best of 20 useless ideas: {scores.max(axis=1).mean():.0%} on average")
```

```text
40 games: an equal player passes 32% of the time, a 60% player 79%
256 games: an equal player passes 6% of the time, a 60% player 95%
best of 20 useless ideas: 62% on average
```

To measure two real AIs against each other, use the benchmark. This is 20 games and takes less than a minute:

```
.venv\Scripts\python -m tools.benchmark --a search:5 --b search:4 --games 20
```

## Check yourself

1. A change scores 53% in 512 games. Would you keep it?
2. Why is it not enough to give each AI the same pieces? Why swap the seats as well?
3. You tuned a setting on 2,000 games and it now wins 54% of those same games. What can you say about it?

<details><summary>Answers</summary>

1. Not on that evidence. 53 is 1.4 SE above 50, and even a useless change does that well about one time in eleven. If it
   was the only idea you tried, play more games; if it was the best of several, it means still less.
2. In a match the two players already get the same pieces. Swapping removes whatever else distinguishes the seats, for
   example who is asked first when both have a new piece in the same frame.
3. Next to nothing yet. The setting was chosen because it did well in exactly those games. Play new ones.

</details>

[← 4. Time and garbage](04-time-and-garbage.md) · [Contents](README.md) · [6. Beam search →](06-beam-search.md)
