# 8. Judging a field

[← 7. Chain potential](07-chain-potential.md) · [Contents](README.md) · [9. The unseen pairs →](09-the-unseen-pairs.md)

*After this lesson you can read the evaluation function, and you know why a big number in it is a danger.*

## A sum of small opinions

The value of a field is a weighted sum of features, in points of the game:

$$V(\text{field}) = \sum_i w_i\, f_i(\text{field})$$

The first and heaviest feature is the potential of [lesson 7](07-chain-potential.md). The others say how easy the field
will be to extend, because the potential alone is a staircase: it moves only when a whole link is added. The features
are computed in [_eval_bits](../../chainbot/ai/search_core.py#L631); the weights and what each is for are listed in
[default_weights](../../chainbot/ai/search_core.py#L25). These are the important ones, with the weights we first chose
by hand and the ones a program later found from 40,300 matches ([lesson 23](23-tuning.md)):

| Feature | By hand | From matches |
|---|---:|---:|
| Links of the waiting chain, each | 150 | 264 |
| Row in which its trigger lies, per row above the floor | 0 | 313 |
| Blobs it pops beyond four per link (waste), each | −250 | −55 |
| Neighbouring blobs of one colour, per pair | 14 | 83 |
| Groups of three, each | 0 | 125 |
| Garbage on the field, per blob | −30 | −27 |
| Height difference between neighbouring columns, per row | −14 | −3.4 |
| Distance from a shallow bowl shape, per row | 0 | −31 |
| Wells deeper than two rows, per row | −25 | −272 |
| Spawn column above 7 rows, per row squared | −1,200 | −74 |
| Tallest column above 10 rows, per row | −120 | −197 |
| Popping a single group for nothing | −350 | −699 |

Some of this is plain Puyo wisdom. Pairs of neighbours and groups of three are the raw material of links. A trigger high
up leaves room to build below it. The field should be a little lower in the middle, because the pairs arrive there. The
third column must stay open, or the game is over.

## The danger of big numbers

An early version simply added the potential in points. Look at what that does. Going from nine to ten links is worth
8,960 points. Letting the third column grow from nine rows to ten costs $1200 \times (3^2 - 2^2) = 6{,}000$. So the sum
says: build the tower, it gets you another link. An AI that believes this ends up with a magnificent chain in a field
that has just closed over it.

Raising the penalty only moves the problem to a later link, because every further link is worth more points than the
last one. The repair was to change the *scale*. Above a threshold $T$ the potential counts on a logarithm:

$$g(p) = \begin{cases} p & p \le T \\ T\,(1 + \ln(p/T)) & p > T \end{cases}$$

Value and slope are continuous at $T$, so nothing jumps there. This is what one more link is then worth:

| One more link | in points | with $T = 3000$ (by hand) | with $T = 807$ (from matches) |
|---|---:|---:|---:|
| from 5 to 6 | 3,840 | 1,752 | 471 |
| from 9 to 10 | 8,960 | 836 | 225 |
| from 11 to 12 | 11,520 | 657 | 177 |

Now each further link is worth a little *less*, never enough to pay for a tower on the third column, and all features
live on the same scale. This change and the timing of [lesson 10](10-when-to-fire.md) brought the largest gains of the
early program. If you design an evaluation yourself, remember it: ask of every term how large it can get, and what it
will outvote when it does.

## What tuning taught us

Compare the two columns of weights. We had feared for the third column 16 times too much and given raw material six
times too little. Nobody had thought of the trigger's height at all.

But do not read too much into a single number. The features overlap. The penalty for an uneven surface fell to almost
nothing, probably because the new bowl term took over its job. What has a meaning is the sum, and a weight only in the
company of the others.

There are several complete sets: one for building alone, one for matches against Puyo, one against Tetris
([VS_PUYO_TUNED](../../chainbot/ai/search.py#L93), [VS_TETRIS_TUNED](../../chainbot/ai/search.py#L86)). A session picks
one by the opponent ([_judge_by](../../chainbot/ai/search.py#L423)). Beginner, Easy and Normal still use the hand-made
set, which is one of the things that make them weaker.

## Why a sum?

A sum cannot say "a deep well is bad unless it is part of the chain". A neural network could
([lesson 21](21-neural-bots.md)). But the search needs only about 0.3 microseconds for a whole field, from placing the
pair to the finished value, while our networks take some 100 microseconds per field when they judge the results of one
move. That difference buys search depth. And when the AI does something odd, you can print the terms and see which one
was responsible, as in the next example.

## Try it

This is the field from the picture in [lesson 7](07-chain-potential.md). Setting a weight to zero shows what its feature
contributes.

```python
from chainbot import core
from chainbot.ai import search, search_core as sc

rows = """
.B...R
BB...Y
YY..YR
YG.RGR
RG.RRB
RG.GYY
BYYRRY
BYGBGB
RRBYBB
RBBRGG
YYYBGR
RGGGBB""".split()
b = core.new_board()
for y, row in enumerate(reversed(rows)):
    for x, ch in enumerate(row):
        b[x, y] = ".RGBYP#".index(ch)

s = search._Scratch()
core.get_heights(b, s.hs)

def value(weights):
    return sc.evaluate(b, s.hs, weights, 4, s.grp, s.wb, s.mark, s.fall, s.info, s.pot)

w = search.PRESETS["strong"].weights(search.VS_PUYO_TUNED)
print(f"{'whole field':32}{value(w):7.0f}")
for name, i in (("the chain, on the log scale", 0), ("its links", 2), ("height of its trigger", 30),
                ("wasted blobs", 24), ("neighbours", 3), ("groups of three", 29), ("GTR form", 13),
                ("uneven surface", 4), ("not a bowl", 34), ("deep wells", 8), ("tall columns", 7)):
    without = w.copy()
    without[i] = 0
    print(f"{name:32}{value(w) - value(without):+7.0f}")
```

```text
whole field                       11756
the chain, on the log scale       +4254
its links                         +2904
height of its trigger             +1878
wasted blobs                       -555
neighbours                        +2407
groups of three                   +1500
GTR form                             +0
uneven surface                      -44
not a bowl                         -184
deep wells                         -272
tall columns                       -394
```

## Check yourself

1. Why is the logarithm applied only above a threshold, and not everywhere?
2. The spawn-column penalty is squared. What would be different with a linear one of similar size?
3. You add a feature with the weight 5,000 for "a GTR is on the field". What do you expect to happen?

<details><summary>Answers</summary>

1. Near zero a logarithm falls without limit, so tiny chains would get absurdly large (negative) values. For small
   chains plain points work well.
2. A linear penalty treats the step from 7 to 8 rows like the step from 10 to 11. The square hardly minds the first one
   and strongly resists the last, which is the one that kills.
3. It would outvote everything else: the AI would build a GTR at any price and avoid ever popping it. This happened with
   the openers ([lesson 17](17-openers-and-patterns.md)): a bonus of 1,500 per cell cost strength, 1,000 did not.

</details>

[← 7. Chain potential](07-chain-potential.md) · [Contents](README.md) · [9. The unseen pairs →](09-the-unseen-pairs.md)
