# 19. Difficulty from 1 to 10

[← 18. Puyo against Tetris](18-puyo-against-tetris.md) · [Contents](README.md) · [20. Styles and personalities →](20-styles-and-personalities.md)

*After this lesson you know how to make an AI weaker on purpose, and why ten even steps are harder to build than one
strong player.*

## Three ways to be worse

There is only one search AI per game. The levels are sets of parameters for it, called *presets*
([Preset](../../chainbot/ai/search.py#L99), [TPreset](../../chainbot/tetris/search.py#L142)):

| Puyo | visible pairs used | width × depth | futures | misjudgement | slips | fires |
|---|---|---|---|---|---|---|
| Beginner | 1 | 4 × 1 | – | 500 | 12% | from 40 points |
| Easy | 2 | 8 × 2 | – | 150 | 4% | from 900 points |
| Normal | 3 | 6 × 3 | – | 600 | 8% | on judgement |
| Hard | 3 | 24 × 8 | 4 | 120 | – | on judgement |
| Strong | 3 | 128 × 12 | 12 | – | – | on judgement |
| Maximum | 3 | 256 × 13 | 16 | – | – | on judgement |

You can see three kinds of weakness in it:

- **Thinking less:** a smaller search, fewer visible pairs.
- **Judging badly:** random noise is added to the value of every move. If two moves are close, the AI often takes the
  wrong one; an obvious move it still finds. This feels human.
- **Slipping:** with a small probability it plays a random legal move that does not lose at once.

And there is one with style: Beginner and Easy fire small chains at once, as beginners do. That is not a weaker search
but a different plan.

## The jumps were too big

At first there were only the names, and playing against them showed the problem: if Normal is too easy and Hard is too
hard, there is nothing in between. So the levels became a number from 1 to 10, with steps of a tenth.

**Blending.** Put the levels on a line: Beginner at 0, Easy at 1, …, Maximum at 5. A position of 2.35 means "35% of the
way from Normal to Hard". Every setting is mixed in this proportion ([blend](../../chainbot/ai/levels.py#L23)). For most
of them that is a straight line. For sizes like the beam width it is geometric, because doubling has the same effect
everywhere: halfway from 16 to 64 is 32, not 40.

**Dithering.** But what is halfway between a depth of 3 and 4? When we simply rounded, there were jumps. In Tetris, "may
use hold and sees a second piece" was worth about 800 rating points in one go. The solution comes from printing, where
black dots give grey: for a position halfway between, the AI searches 4 deep on *half of its moves* and 3 deep on the
others ([this_move](../../chainbot/ai/levels.py#L54)). Rules that are only on or off, for example "check the opponent's
answer before firing", are mixed in the same way.

**Spacing.** Now everything between the levels is continuous, but not even. A step from 1 to 2 on the line could be ten
times as large as the one from 4 to 5. Here Elo ratings help ([lesson 5](05-measuring-strength.md)), because they add
up: if B is 100 points above A and C 100 above B, then C is 200 above A. So we measured the difference between many
neighbouring positions, added them up, and placed the ten difficulties at equal distances. The result is the table of
points in [SCALE](../../chainbot/ai/search.py#L220), with straight lines between them.

One step in Puyo is about 190 points, in Tetris 420:

$$P(\text{win}) = \frac{1}{1 + 10^{-190/400}} = 75\%, \qquad \frac{1}{1 + 10^{-420/400}} = 92\%.$$

Measured afterwards in new games: 72 to 79% per step in Puyo, 87 to 96% in Tetris. The steps are larger in Tetris
because the distance from the weakest to the strongest level is: nine steps of 420 points against nine of 190.

## Improvement breaks the scale

When Hard became stronger ([lesson 10](10-when-to-fire.md)) and Normal did not, level 8 suddenly beat level 7 in 84% of
the games. The cause was not only the distance. The new weights were switched on at a difficulty of 7.58, on or off, and
that alone was a jump of 139 points between two neighbouring tenths. Now they are blended in gradually, and the line was
measured again.

This belongs to the cost of every improvement: whoever makes one level better has to check the whole scale. The command
is `tools.benchmark --steps`.

## Rating a stranger

Neural bots have no place on the line. They play against several levels whose rating is known, and we look for the
rating that makes these results *most likely* ([fit_rating](../../chainbot/ai/levels.py#L141)). An earlier method took
the average of the ratings from each single opponent. It put strong bots 150 to 200 points too low, because 20 wins out
of 20 against Easy only say "at least this good" and not "exactly this good".

## Try it

```python
from collections import Counter
import numpy as np
from chainbot.ai import levels
from chainbot.ai.search import SCALE

for level in (2, 4, 6, 7, 8, 9):
    p = SCALE.at(level)
    print(f"difficulty {level}: width {p.width:3}, depth {p.depth}, futures {p.futures}, "
          f"misjudgement {p.noise:3.0f}, slips {p.blunder:.0%}, tuned weights {p.tuned:.0%}")

rng = np.random.default_rng(0)
p = SCALE.at(7)
print("difficulty 7, mixed settings:", [(name, value, round(share, 2)) for name, value, share in p.dither])
depths = Counter(levels.this_move(p, rng).depth for _ in range(10_000))
print("depths used in 10,000 moves:", dict(sorted(depths.items())))
```

```text
difficulty 2: width   4, depth 1, futures 0, misjudgement 480, slips 12%, tuned weights 0%
difficulty 4: width   6, depth 1, futures 0, misjudgement 282, slips 7%, tuned weights 0%
difficulty 6: width   7, depth 3, futures 0, misjudgement 562, slips 7%, tuned weights 8%
difficulty 7: width  11, depth 5, futures 1, misjudgement 380, slips 4%, tuned weights 46%
difficulty 8: width  19, depth 7, futures 3, misjudgement 209, slips 1%, tuned weights 81%
difficulty 9: width  45, depth 9, futures 7, misjudgement  74, slips 0%, tuned weights 100%
difficulty 7, mixed settings: [('depth', 6, 0.29), ('futures', 2, 0.83)]
depths used in 10,000 moves: {5: 7084, 6: 2916}
```

## Check yourself

1. Why not simply give every level the strong search and more noise?
2. Difficulty 7 beats 6 in 75% of the games, and 8 beats 7 in 75%. How often does 8 beat 6?
3. Dithering chooses the depth again for each move. What would change if the AI chose once per game?

<details><summary>Answers</summary>

1. It would work as a scale of strength, but it would play brilliantly and then stupidly. A weak player who sees little
   and plans short is more pleasant to play against, and faster to compute.
2. 380 points: $1/(1+10^{-380/400}) = 90\%$.
3. The average strength would be similar, but some games would be easy and others hard. A person playing against it
   would not find a level that fits.

</details>

[← 18. Puyo against Tetris](18-puyo-against-tetris.md) · [Contents](README.md) · [20. Styles and personalities →](20-styles-and-personalities.md)
