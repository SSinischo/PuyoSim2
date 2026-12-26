# 20. Styles and personalities

[← 19. Difficulty from 1 to 10](19-difficulty.md) · [Contents](README.md) · [21. Neural bots: what the network sees →](21-neural-bots.md)

*After this lesson you can read a personality as a small list of changed numbers, and you know why such a list needs a
test of its own.*

## Same algorithm, different taste

An AI with a personality uses the same search, the same evaluation function and the same rules for firing as every
other. Only some numbers are different. In the code a [Personality](../../chainbot/ai/personality.py#L202) consists of a
base level and a dictionary of changed values. Everything the editor in the app can change is listed in
[PARAMS](../../chainbot/ai/personality.py#L61).

There are two kinds of values: the weights of [lesson 8](08-judging-a-field.md) (`w4`, `w24`, …), which decide what a
field is worth to the AI, and settings of the decision rules of [lesson 10](10-when-to-fire.md), for example when it
harasses.

### Puyo

| Personality | What is changed | What you see |
|---|---|---|
| All-Clear Hunter | an empty field is worth 20,000 points | tries to clear everything in the opening |
| Crusher | early attacks and harassment on, a second trigger is valued | many quick chains of two or three |
| Counter Fighter | accepts two rows of garbage, keeps a chain ready after your all clear | waits for your mistake |
| Tower Builder | bumps, deep wells and tall columns cost little or nothing, no "bowl" | towers at the walls |
| Power Chainer | blobs that pop beyond four per link are a bonus, not waste | fewer links, larger groups |
| GTR Purist | strong bonus for GTR | builds towards a GTR in a bottom corner |
| Misuken GTR, Fron, Kamaitachi, Flat Stacker | one fixed opener ([lesson 17](17-openers-and-patterns.md)) | the same opening in every game |
| Marathon Builder | very patient, links count more | chains as long as possible |

### Tetris

The Tetris AI first has *styles*, which change its goals ([STYLES](../../chainbot/tetris/search.py#L94)): T-spins,
Tetrises, 4-wide, perfect clears, Aggressive, Defensive. The personalities build on these
([tpersonality.py](../../chainbot/tetris/tpersonality.py#L230)):

| Personality | Base | What is changed |
|---|---|---|
| Spin Doctor | T-spin style | T-spin triples count even more |
| Tetris Purist | Tetris style | T-spins count nothing, singles cost more |
| Combo King | 4-wide | higher towers, longer combos |
| Perfect-Clear Hunter | perfect clears | 9,000 instead of 6,000 for a perfect clear |
| Turtle | Defensive | cancelling and safety count more |
| Speed Demon | Hard | no reaction delay, every row sent counts, slips |
| Casual | Normal | slow, no interest in T-spins |

## Style is not strength

When we first measured the Puyo personalities, each played 64 games against the Strong of the time. Most of them ended
near 50%: All-Clear Hunter and Counter Fighter 52%, GTR Purist 50%, Crusher 47%, Tower Builder 44%, Power Chainer 42%.
With 64 games one standard error is 6 points, so only the Marathon Builder stands out, at 62.5%. It was also the only
one that searched more, not just differently.

Tactics from guides for human players, such as following up an attack or absorbing garbage, also gave exactly 50%
between two search AIs. That does not mean they are useless. It means that the search already finds what is good about
them when it is good.

## When a personality loses its character

In December the weights of the strong levels were tuned ([lesson 23](23-tuning.md)). The personalities use these levels
as their base, and nobody changed them. Afterwards:

- The All-Clear Hunter reached an all clear in the opening in 10% of its games. Its bonus had become small compared with
  the new weights. Now it is large enough for 36%.
- The Crusher harassed 0.17 times per game. Now 0.97 times.
- The Tower Builder's towers were flattened by a term that had been off when the personality was made, the "bowl shape".

No test had failed. The win rate did not show it either: the Crusher won 40% against Strong before and after its repair.
A list of changed values says only how something *differs* from its base. If the base moves, the result moves too. So a
personality needs a test for its **behaviour**, not for its strength: all clears per game, harassments per game, height
of the towers. These are the numbers you just read.

Sometimes the description was wrong and not the AI. "Defensive" and "Turtle" in Tetris promised a low stack. We counted:
on average it was 8.9 rows, higher than Strong's 7.9, and they cancelled less garbage, not more. Changing the weights
hardly helped, so now the text says what they really do.

## Risk as a character trait

An AI that averages over futures is neutral to risk. A cautious player would look more at the bad futures, a gambler at
the good ones. This can be stated precisely. The *conditional value at risk* (CVaR) is the mean of the worst third of
the futures. The parameter `risk_aversion` mixes it with the ordinary mean, or, if negative, the mean of the best third.

It turned out that caution does not pay: 44 to 45%. The gambler won 65.6% of its first 64 games. We ran another 100:
54%. So the default is zero, and the parameter is there for people who want to build a character.

## Try it

Four characters get the same 20 pairs.

```python
import numpy as np
from chainbot.engine import Match
from chainbot.rules import MOVE_ROT, MOVE_X
from chainbot.session import make_agent

players = {"strong": "search:strong", "tower": "custom:builtin-tower", "gtr": "custom:builtin-gtr", "flat": "custom:builtin-flat"}
pictures = []
for spec in players.values():
    m = Match(kinds=["puyo"], seed=7)
    ai = make_agent(spec)
    ai.rng = np.random.default_rng(1)                       # the same dice for everybody
    for _ in range(20):
        m.advance()
        d = ai.decide(m.observe(0), budget_ms=60_000)
        m.apply_move(0, int(MOVE_X[d.move]), int(MOVE_ROT[d.move]))
    m.advance()
    b = m.players[0].board
    pictures.append(["".join(".RGBYP#"[c] for c in b[:, y]) for y in reversed(range(12))])
print("   ".join(f"{name:6}" for name in players))
for rows in zip(*pictures):
    print("   ".join(rows))
```

```text
strong   tower    gtr      flat
......   Y.....   ......   ......
......   B.....   ......   ......
......   G.....   ......   ......
......   Y.....   ......   G.....
YG...R   YR....   ....G.   RG....
YY...G   YGGR..   ..RYB.   YBBY..
RR.BBG   GRGB..   YBGGGR   YGYB..
RG.RYB   RRYB..   BBRRYY   YGGY.B
GBBYGG   GGYR..   YGRGGY   GYRYRR
GBYBRY   GBYGRB   YYGYGB   GGRYGR
GYGGRY   YBBYYY   RGRYBB   RRYBBB
RYYGRY   YRRGGG   GGRRYY   GGRYYG
```

The GTR is in the bottom right corner of the third field: two yellow, on them two blue with a yellow beside, and one
more blue on top.

## Check yourself

1. You want an AI that never fires chains of fewer than six links. Is that a weight or a setting of the rules?
2. Power Chainer has $w_{24} = -150$, Strong $+55$. What does the change of sign mean?
3. The base level gets better. Which personality test would you run first?

<details><summary>Answers</summary>

1. A setting of the rules (a minimum score to fire). Weights decide how fields are built, not when to fire.
2. In Strong, extra blobs in a link are waste and cost points. In the Power Chainer they earn points.
3. The one for the behaviour that defines it, for example all clears per game for the All-Clear Hunter.

</details>

[← 19. Difficulty from 1 to 10](19-difficulty.md) · [Contents](README.md) · [21. Neural bots: what the network sees →](21-neural-bots.md)
