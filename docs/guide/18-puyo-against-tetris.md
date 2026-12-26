# 18. Puyo against Tetris

[← 17. Openers and patterns](17-openers-and-patterns.md) · [Contents](README.md) · [19. Difficulty from 1 to 10 →](19-difficulty.md)

*After this lesson you know what happens when two different games meet, and why a correct picture of the opponent was
worth more than any tuning.*

## The exchange rate

Both players follow their own rules. Only the attacks are converted:

| | Puyo attacks Tetris | Tetris attacks Puyo |
|---|---|---|
| unit | 4 garbage blobs = 1 row | gauge → blobs by table ([lesson 13](13-tetris-rules.md)) |
| when it is sent | when the chain is over | when a piece clears nothing |
| when it arrives | after the opponent's next piece, at most 7 rows per piece | 40 frames later, at most 30 blobs per pair |

The styles are as different as can be. Puyo builds for half a minute and fires once. Tetris sends something small every
few seconds. Neither the "wait and grow" of [lesson 10](10-when-to-fire.md) nor its picture of the opponent fits this
match.

## How big does a chain have to be?

While a Puyo chain resolves, the Tetris player keeps placing pieces, and each one cancels a bit of the attack. We
measured and tuned: about one piece every 32 frames, worth 0.67 rows on average. So for a plain chain of $n$ links, the
example below computes what is left when it lands.

Hardly anything is left of a chain of four. A chain of six fills an empty field to the top. Building a chain of twelve
against Tetris is a waste of time. The right question is not "how big can it get?" but "is it enough to bury them
*now*?"

The search therefore gets different numbers when the opponent plays Tetris
([VS_TETRIS_PRESET](../../chainbot/ai/search.py#L88) and the weights beside it). It keeps the spawn column free at
almost any price and builds up along the walls. It accepts up to two rows of garbage without answering. And it fires
when the attack is enough to bury the opponent, or when the chain can hardly grow any more.

## Seeing the other game

Each AI knows only its own game. The Puyo AI is shown the Tetris field as a Puyo field filled with garbage up to the
height of the stack, plus one number that matters: how much garbage still fits in
([observe](../../chainbot/engine.py#L549)). The Tetris AI sees the height of the Puyo field and the garbage waiting
there. It gives a large bonus for releasing the gauge when that would be fatal.

## Four corrections

At first, Puyo Strong won 42% of its games against the same Tetris AI. This is what happened in two days at the end of
December. Each step was measured on new games:

| What was wrong | Puyo wins |
|---|---|
| The AI believed that an attack stored in the opponent's gauge would fall after the next pair. Really it falls when their combo ends, usually two to four pairs later. | 41.8 → 54.8% |
| Garbage that had been sent was never answered, the stored part was subtracted from our own chain, and what waited for the opponent counted twice. | 52.0 → 54.9% |
| "Fire when the chain is big enough" (4,500 points). A coin trial with 10,000 games showed: every time this rule fired, it cost 17 ± 4 points of win rate. | 57.6 → 66.8% |
| All settings had been chosen for Puyo opponents. Now they are tuned together on matches against Tetris. | 63.6 → 70.5% |

(Each row has its own baseline, because the size of the search and the opponent differed. Compare only within a row.)

Look at the first row. No search, no weight and no kernel got better there. The program had simply simulated a world
that does not exist. It thought it was about to be hit all the time, and gave up good positions for it. **A deeper
search in a wrong model only makes you more certain of the wrong move.** When an AI plays strangely, check first what it
believes.

The bug was found by measuring: we recorded after which placement stored garbage really fell. After the first 7%, the
second 47%, the third 21%, later 25%. These numbers are in the code now. Each sampled future draws one of them
([STORED_FALLS](../../chainbot/ai/search.py#L72)).

## The other side learned, too

The Tetris AI also got its own weights against Puyo (`VS_PUYO` in
[tetris/search.py](../../chainbot/tetris/search.py#L82)). With them Strong went from 48.8 to 58.2%. The biggest change
is the penalty for clearing a single row, −251 instead of −150. A single adds nothing to the gauge and takes 36 frames.

## So who is better?

The same level on both sides, 256 games each:

| | Puyo wins |
|---|---|
| Normal | 62.5% |
| Hard | 68.4% |
| Strong | 41.0% |

Among strong human players Tetris is considered the favourite, mainly because of its speed. That is what we see at
Strong: about 1.7 pieces per second. The slower levels lose. So part of the answer lies not in the algorithms but in one
number, the reaction delay ([lesson 16](16-tetris-search.md)).

## Try it

```python
from chainbot.ai.search import NUISANCE_PER_LINE, TETRIS_ANSWER_PER_PIECE, TETRIS_PIECE_FRAMES

LINK, MOVE = 82, 48                                          # frames per link and per pair
print("links  points  blobs  cancelled meanwhile  rows left")
for n in range(3, 9):
    points = 640 * (n - 2) * (n - 3) + 1000                  # a plain chain, see lesson 2
    frames = (1 + n * LINK // MOVE) * MOVE
    pieces = frames / TETRIS_PIECE_FRAMES
    cancelled = int(pieces * TETRIS_ANSWER_PER_PIECE * NUISANCE_PER_LINE)
    rows = max(0, points // 70 - cancelled) / NUISANCE_PER_LINE
    print(f"{n:5} {points:7,} {points // 70:6} {cancelled:20} {rows:10.0f}")
```

```text
links  points  blobs  cancelled meanwhile  rows left
    3   1,000     14                   24          0
    4   2,280     32                   28          1
    5   4,840     69                   36          8
    6   8,680    124                   44         20
    7  13,800    197                   48         37
    8  20,200    288                   56         58
```

## Check yourself

1. A Tetris player's stack is 13 rows high. How many links are needed to bury them?
2. Why does the Tetris player's rule "send when a piece clears nothing" reward combos twice?
3. The first correction gained 13 points, the tuning of all settings 7. Does this mean that modelling is always more
   important than tuning?

<details><summary>Answers</summary>

1. Seven rows of room are left. Five links leave eight rows, so five are enough.
2. The combo adds to the gauge with every clear, and as long as it runs everything is collected in one large attack. The
   table grows faster than linearly.
3. No, only that this error was large. But the order matters: weights tuned in a wrong model adapt to its errors.

</details>

[← 17. Openers and patterns](17-openers-and-patterns.md) · [Contents](README.md) · [19. Difficulty from 1 to 10 →](19-difficulty.md)
