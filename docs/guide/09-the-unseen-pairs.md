# 9. The unseen pairs

[← 8. Judging a field](08-judging-a-field.md) · [Contents](README.md) · [10. When to fire →](10-when-to-fire.md)

*After this lesson you know the three places where the AI deals with chance, and one small formula that you can derive
yourself.*

You see three pairs. Everything after them is random: with four colours there are 16 equally likely ordered pairs, and
nothing before gives a hint about them. A chain that waits for yellow may get its yellow blob in the next pair or in
five pairs' time. The AI takes this into account in three ways.

## 1. Sampled futures

The search of [lesson 6](06-beam-search.md) needs concrete pairs. So the AI makes some up. It extends the three visible
pairs with random ones to a depth of 12, searches this future as if it were certain, and writes down the value of each
first move. Then it does the same with other random pairs, 12 times in all at Strong, and averages
([_futures](../../chainbot/ai/search.py#L663), [_record_future](../../chainbot/ai/search.py#L643)). A placement that is
good in most futures wins over one that is brilliant in a single one.

Three details make this work well:

- **The common part is searched once.** All futures share the three visible pairs, so the beam over those is kept, and
  each future continues from it ([beam_prefix](../../chainbot/ai/search_core.py#L1097),
  [beam_resume](../../chainbot/ai/search_core.py#L1112)).
- **The first unseen pair is not left to chance.** With 12 independent draws, some of the 16 pair types come up twice
  and others not at all, and which ones is pure noise. Instead the futures walk through a shuffled list of all types, so
  the 12 futures begin with 12 different ones ([_sample_future](../../chainbot/ai/search.py#L622)). Statisticians call
  this *stratified sampling*.
- **A future counts the chain it fires.** If the made-up pairs contain the trigger, the line may fire within the search,
  and the future is then worth at least those points. A chain whose colour does not turn up fires in fewer futures and
  so counts for less.

There is a known flaw in this method. Inside each future the search *knows* the random pairs and plays perfectly for
them. In reality you must place the current pair before you learn what comes. Averaging over such clairvoyant games
overrates positions that would need the right guess, and it never sees a reason to keep two options open. The next two
parts are there to correct this.

## 2. A discount in the evaluation

Suppose a field holds chains that different colours would trigger, and $k$ more blobs will come before the field is
full. What is the best chain worth on average?

Sort the $n$ colours by the points they would release, $v_1 \ge v_2 \ge \dots \ge v_n$. We collect exactly $v_i$ if
colour $i$ comes up at least once among the $k$ blobs and none of the better colours does. The probability that none of
the first $j$ colours comes is $\left(\frac{n-j}{n}\right)^k$. So

$$P(\text{we collect } v_i) = \left(\frac{n-i+1}{n}\right)^k - \left(\frac{n-i}{n}\right)^k,
\qquad E = \sum_{i=1}^{n} v_i\, P(\text{we collect } v_i).$$

A chain that only one of four colours can start is worth $1-(3/4)^k$ of its points; one that two colours can start,
$1-(1/2)^k$:

![What remains of a chain's value when only a few blobs are still to come](figures/trigger-colours.svg)

With an empty field, $k$ is large and nothing changes. On a full one, a chain waiting for a single colour loses a good
part of its value, and the search starts to prefer a second trigger. The function is
[_expected_fire_s](../../chainbot/ai/search_core.py#L250). It reads the probabilities from a table, because it runs for
every field.

## 3. One pair ahead, exactly

After the three visible pairs, the first unseen one can be handled without any guessing: 16 types, 22 placements each.
For the field at the end of each first move's best line, [pair_fires](../../chainbot/ai/search_core.py#L1157) tries them
all. The average of the points counts a little in the decision, and the note beside an AI's move tells you the result:
"5 of 16 unseen pairs fire the 9-chain".

## Was it worth it?

Here is an honest answer. Switching off the discount or the exact pair changed the win rate between two equal AIs by
less than 300 games could show, about 3 points. Playing alone, the differences are measurable: without counting the
chain a future fires, the first big chain was 16% smaller, and without the discount 3% smaller.

So a correct and rather pretty formula brought almost nothing in matches. That happens a lot. What it did buy is
behaviour that makes sense near the edge, and the numbers in the notes.

## Try it

Do you trust the formula? Compare it with 400,000 random draws.

```python
import numpy as np
from chainbot.ai import search_core as sc

points = {1: 20_200, 3: 4_840, 4: 1_000}               # red starts 8 links, blue 5, yellow 3, green nothing
per_colour = np.zeros(16, np.int32)
for colour, p in points.items():
    per_colour[colour] = p

rng = np.random.default_rng(0)
for k in (1, 2, 4, 8, 16):
    formula = sc.expected_fire(per_colour, 4, 1.0, float(k))
    draws = rng.integers(1, 5, size=(400_000, k))       # k blobs of random colours
    simulated = per_colour[draws].max(axis=1).mean()
    print(f"{k:2} blobs to come: formula {formula:7,.0f}, simulation {simulated:7,.0f}")
```

```text
 1 blobs to come: formula   6,510, simulation   6,489
 2 blobs to come: formula  10,538, simulation  10,521
 4 blobs to come: formula  15,096, simulation  15,093
 8 blobs to come: formula  18,647, simulation  18,651
16 blobs to come: formula  20,046, simulation  20,046
```

## Check yourself

1. Two colours can start a chain, and three more blobs fit on the field. How likely is it that the chain gets started?
2. Why is only the *first* unseen pair stratified, not all of them?
3. The Cheater level sees twelve real pairs. Which of the three parts does it still need?

<details><summary>Answers</summary>

1. $1 - (1/2)^3 = 87.5\%$.
2. Two pairs already have 256 combinations, far more than the 12 futures, so they cannot be covered evenly. The first
   one also matters most, because it decides about the next chance to fire.
3. Not the sampled futures, because the pairs it plans with are certain. The discount and the exact look at the first
   unseen pair still apply, but to the fields at the end of its plan, twelve pairs from now.

</details>

[← 8. Judging a field](08-judging-a-field.md) · [Contents](README.md) · [10. When to fire →](10-when-to-fire.md)
