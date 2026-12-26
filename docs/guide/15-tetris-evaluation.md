# 15. Judging a Tetris field

[← 14. Where can this piece go?](14-tetris-move-generation.md) · [Contents](README.md) · [16. The Tetris search →](16-tetris-search.md)

*After this lesson you know what the Tetris AI likes and dislikes, and why it is punished for clearing a line.*

The Tetris evaluation has the same form as the one in [lesson 8](08-judging-a-field.md), a weighted sum of features.
What goes into it is different. In Puyo the value of a field is hidden in its chains, and you have to try them out to
see it. In Tetris you can read it off the shape.

It started from the published weights of [Cold Clear](https://github.com/MinusKelvin/cold-clear), a well-known bot for
Puyo Puyo Tetris, and has been extended and tuned since.

## Two kinds of value

A line of play is judged by adding two things:

- **Rewards** along the way, for what each placement *does*: clear rows, make a T-spin, waste a T
  ([reward](../../chainbot/tetris/search_core.py#L327)).
- **The value of the field** at the end of the line, for what it still *promises*
  ([_eval_hs](../../chainbot/tetris/search_core.py#L156), and with columns
  [eval_cols](../../chainbot/tetris/bitcore.py#L433)).

The two must fit together. A finished T-spin slot on the field is worth 248, using it brings 374. If it were the other
way round, the AI would build the slot, admire it and never use it. A promise has to be worth less than keeping it. You
saw the same problem in Puyo with the chain that was never fired.

## What a field is worth

![Two Tetris fields with the features the evaluation looks at](figures/tetris-features.svg)

| Feature | Weight | Why |
|---|---|---|
| height of the highest column | −56 per row, much more above 10 and 15 | less room, less time |
| height of the four columns where pieces appear | −60 per row above 11, −222 above 15 | here the game is lost |
| height plus waiting garbage, above 10 | −15 × square | the danger grows quickly |
| differences between neighbouring columns | −20 per step, −8 × square | uneven ground fits fewer pieces |
| changes between filled and empty along the rows | −6 each | ragged rows are hard to complete |
| closed holes | −172 each | the rows above must go before the hole can be filled |
| overhangs (reachable from the side) | −36 each | a hole you can still slide into |
| blocks on top of a hole | −17 each | how much work is needed to reach it |
| depth of the *well*, the lowest column | +55 per row that is full except for the well | ready for a Tetris |
| slot for a T-spin single / double / triple | +154 / +248 / +369 | only if a T is coming |

(The numbers are those of Hard and the stronger levels, rounded.)

The last row is a pattern search: does the field contain a notch with an overhang on exactly one side, into which a T
could turn, and how many rows would it clear ([tslots](../../chainbot/tetris/search_core.py#L58))? In Puyo, chains come
in countless shapes, so we find them by experiment. In Tetris there are few enough useful structures to describe them.

## What a move is worth

| Move | Reward |
|---|---|
| single / double / triple | −150 / −95 / −52 |
| Tetris | +367 |
| T-spin single / double / triple | +73 / +374 / +633 |
| perfect clear | +1,015 |
| second Tetris or T-spin in a row (back-to-back) | +149 |
| each extra row sent by a combo | +162 |
| a T used without a T-spin | −130 |
| a piece that cannot simply be dropped | −34 |

Yes, clearing one, two or three rows costs points. It is a waste of rows. The AI does it anyway when the field gets
better by more than that, for example because the stack is high or a hole is opened. The penalty means "not without a
reason".

Note also what is *not* there: the number of rows sent has a weight of only 3. The rewards for the kinds of clears imply
it already. The Aggressive style raises it to 70 ([lesson 20](20-styles-and-personalities.md)).

## Things that did not work

- **Looking for hidden slots.** We extended the pattern search to slots for a T-spin triple under the stack. It found
  caves that no piece could get to, and the AI won 41% against its former self.
- **Rewarding half-finished triples** in the T-spin style. The AI then made 1.2 to 1.5 triples per game instead of 0.05,
  and won 34 to 42% against its former self. Setting them up took too long.
- **Tuning alone, without an opponent.** A set of weights that did better with scripted garbage won 43% of real matches.
  Later we tuned on matches from the start ([lesson 23](23-tuning.md)).

The second one is worth remembering. We got exactly the spectacular behaviour that we had asked for, and it was bad.

## Try it

Three fields with 24 filled cells each. Which one would you like to have?

```python
from chainbot.tetris import core as tc, search_core as sc
from chainbot.tetris.search import WEIGHT_NAMES, weight_vector

def field(text):
    b = tc.new_board()
    for y, row in enumerate(reversed(text.split())):
        b[y] = sum(1 << x for x, ch in enumerate(row) if ch == "X")
    return b

groups = {"height": ("height", "top_", "jeopardy", "centre"), "surface": ("bumpiness", "row_"),
          "holes": ("cavity", "overhang", "covered"), "well": ("well_",), "T-slot": ("tslot", "tst_")}
fields = {"neat with a well": "XXXXXX.... XXXXXXXXX. XXXXXXXXX.",
          "with a T-slot": "XXX..XXXXX XX...XXXXX XXX.XXXXXX",
          "with a closed hole": "XXXXXXX... XXXXXXXXX. XXXX.XXXX."}
w = weight_vector(tuned=True)
print(f"{'':20}", *(f"{g:>8}" for g in groups), f"{'total':>8}")
for name, text in fields.items():
    b, row = field(text), []
    total = sc.evaluate(b, w, 1, 0)                               # 1: a T is coming; 0: no garbage waiting
    for prefixes in groups.values():
        without = w.copy()
        for i, n in enumerate(WEIGHT_NAMES):
            if n.startswith(prefixes):
                without[i] = 0
        row.append(total - sc.evaluate(b, without, 1, 0))         # what this group of terms contributes
    print(f"{name:20}", *(f"{v:8.0f}" for v in row), f"{total:8.0f}")
```

```text
                       height  surface    holes     well   T-slot    total
neat with a well         -167      -64        0      132        0      -99
with a T-slot            -167     -180      -56      103      238      -62
with a closed hole       -167      -76     -215        0        0     -458
```

With a T on its way, the field with the slot is the best, although its surface is the worst. Without a T the slot is
worth nothing, and the neat field is far ahead.

## Check yourself

1. Why is there no weight for "number of filled cells"?
2. What would the AI do if the reward for a Tetris were lower than the value of the well it uses up?
3. The value of a T-slot is only counted if a T is coming. How can the search know that?

<details><summary>Answers</summary>

1. After the same number of pieces and cleared rows it is the same for all fields, so it cannot decide anything. Height
   and the clears cover the rest.
2. It would keep the well and stack higher, until the penalties for height outweigh it.
3. The search looks at the pieces that remain after the line it has just examined: the hold slot and the rest of the
   queue. A T beyond that is unknown, except for what the bag tells you.

</details>

[← 14. Where can this piece go?](14-tetris-move-generation.md) · [Contents](README.md) · [16. The Tetris search →](16-tetris-search.md)
