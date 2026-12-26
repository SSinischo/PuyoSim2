# 21. Neural bots: what the network sees

[← 20. Styles and personalities](20-styles-and-personalities.md) · [Contents](README.md) · [22. Training a bot →](22-training.md)

*After this lesson you know which part of the thinking a neural bot has learned, which part is still computed exactly,
and why this division matters more than the size of the network.*

So far people have decided what is good: they invented the features of [lesson 8](08-judging-a-field.md) and
[lesson 15](15-tetris-evaluation.md), and tuning only set the numbers. The program contains a second kind of AI in which
a neural network judges the fields. This lesson is about how it plays, the next one about how it learns. If you have
never trained a network, all you need is this: it is a function with hundreds of thousands of adjustable numbers, and
training changes these numbers so that the output for many examples gets closer to the desired one.

## Judge the result, not the move

The obvious design would be: show the network the field and the pair, let it name one of the 22 placements. We tried it.
On positions it had not seen before, it chose the same move as its teacher in 12% of the cases.

The better design uses what we already have. The rules are known exactly, so nobody has to learn them. We carry out
**every legal placement** with the rules kernel, including the chain it may start, and show the network the up to 22
*resulting fields* (**afterstates**). It gives every one a number, and the best one wins. With the same data the
agreement rose to 37%.

Why is that so much easier to learn? "Is this a good field?" is one question that applies everywhere. "Which column?" is
a new question for every field and every pair, and to answer it the network would first have to learn in its head how
blobs fall and pop. **Never let a network learn what you can compute.**

## The input

![What goes into the network and what comes out](figures/network.svg)

- **Two fields as images.** Your own field and the opponent's, each split into six layers: one for each colour and one
  for garbage, with a 1 where such a blob lies. Why not simply the numbers 1 to 6? Because then "blue = 3" would be the
  average of "green = 2" and "yellow = 4". Colours have no order, and separate layers do not suggest one
  ([encode](../../chainbot/nn/model.py#L71)).
- **A list of numbers.** The next pairs, garbage on its way, scores, time, all clear. Large quantities are given on a
  logarithmic scale. The first version cut off garbage at 120, so an attack of 400 looked like one of 900, although this
  difference decides games ([glog](../../chainbot/nn/features.py#L31)).

The network itself is a small residual network ([Net](../../chainbot/nn/model.py#L53)): convolutions with 3 × 3 windows
that slide over both fields, in six blocks with a shortcut around each. The list of numbers is added in every block,
because the same field means something different when garbage is about to fall. The medium size has 549,000 parameters.

## Two answers

For each resulting field the network gives two numbers:

- a **preference** (`pref`): how much it looks like something the teacher would choose. A softmax turns the 22
  preferences into probabilities;
- a **value** between −1 and 1: who is going to win from here?

The move is the one with the largest $\text{pref} + c \cdot \text{value}$. The preference is the instinct, which builds
well. The value looks at the whole game and knows when it is time to fire. How much each of them should count was tried
out, against Strong at the time:

| $c$ | 2 | 6 | 15 | 40 | 200 |
|---|---|---|---|---|---|
| win rate | 34% | 33% | 45% | 12% | 17% |

Neither instinct alone nor calculation alone is good.

## Search facts

A bot that sees only fields has to recognise chains with its eyes. That is hard: a single blob in the wrong place
destroys a ten-chain, and the picture hardly changes. The second generation therefore gets help. For every candidate
move a small search runs (width 16, depth 6, three futures) and reports 25 **facts**
([facts.py](../../chainbot/nn/facts.py#L25)): the chain it fires now, the chain it can become, the number of unseen
pairs that fire it, the opponent's best answer, the garbage that would bury them, whether the move survives what is
coming, and so on.

Facts are not commands. No rule says "fire now". The network still decides itself, but on the basis of numbers that are
correct.

How much does it help? We let two of the included bots play 64 games against each other:

| | parameters | facts | result |
|---|---|---|---|
| Survival Bot | 549,000 | yes | 57 wins |
| Strong NN Bot | 1,852,000 | no | 7 wins |

The network that is three times larger lost. In Tetris the picture is the same: the first bot without facts stopped
improving at a rating of 897. With facts, the very first version already reached 1,410.

## An honest assessment

Our neural bots are not the strongest players here. A bot with facts ends up about as strong as the search that taught
it, and a larger network did not change that. There are two reasons. When it judges one move, the network needs some 100
microseconds per field, and the search 0.3 ([lesson 8](08-judging-a-field.md)). So Strong can try 265,000 placements for
a decision, while the network looks at 22 results. And the evaluation by hand is not simple at all: it plays through
every possible chain ([lesson 7](07-chain-potential.md)).

The bots are worthwhile all the same: they play differently, they can learn from your own games, and they show clearly
what learning can and cannot do.

## Try it

You met these positions in [lesson 10](10-when-to-fire.md). Now ask the Survival Bot. "Instinct" is the preference as a
probability, "win" is the value.

```python
from chainbot import core
from chainbot.engine import Match
from chainbot.nn.store import BotStore
import numpy as np

def field(text):
    b = core.new_board()
    for y, row in enumerate(reversed(text.split())):
        for x, ch in enumerate(row):
            b[x, y] = ".RGBYP#".index(ch)
    return b

big = field(".B...R BB...Y YY..YR YG.RGR RG.RRB RG.GYY BYYRRY BYGBGB RRBYBB RBBRGG YYYBGR RGGGBB")
small = field(".RG... RGB... RGB... RGB...")
empty = core.new_board()

bot = BotStore().load_agent("survival-820252", device="cpu")
bot.rng = np.random.default_rng(1)
for name, mine, theirs in (("big chain against an empty field", big, empty), ("big chain against the same chain", big, big),
                           ("small chain against a big one", small, big)):
    m = Match(seed=3)
    m.seq[0], m.seq[1], m.seq[2] = (4, 1), (2, 3), (1, 1)
    m.players[0].board[:], m.players[1].board[:] = mine, theirs
    m.advance()
    d = bot.decide(m.observe(0), budget_ms=60_000)
    print(f"{name}: {d.intent}, instinct {d.confidence:.0%}, win {d.win:.0%}")
```

```text
big chain against an empty field: fire, instinct 44%, win 100%
big chain against the same chain: build, instinct 33%, win 32%
small chain against a big one: build, instinct 7%, win 1%
```

Nobody has programmed the rules of [lesson 10](10-when-to-fire.md) into the bot. It picked this up from the games of its
teacher and from who won them.

## Check yourself

1. The network judges all 22 results of a move. Why not also all results of the next pair?
2. Swap two colours everywhere in a field. What should happen to the output of the network, and does our design
   guarantee it?
3. Give the bot a larger search for its facts than the one it learned with. It plays *worse*. How can that be?

<details><summary>Answers</summary>

1. It is possible. Bots without facts do that in their stronger modes: up to $22 \times 22 = 484$ fields. In the version
   with facts the search does the looking ahead, at a thousandth of the price.
2. Nothing should change, since no colour is special. The design does not guarantee it. In training the colours are
   therefore shuffled at random ([lesson 22](22-training.md)), so that the network learns it.
3. It learned what the numbers mean for a small search. A larger one finds longer chains, so all its facts are shifted:
   "could grow to a 9-chain" no longer means the same. Training and playing must use the same kind of input.

</details>

[← 20. Styles and personalities](20-styles-and-personalities.md) · [Contents](README.md) · [22. Training a bot →](22-training.md)
