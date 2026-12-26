# 17. Openers and patterns

[← 16. The Tetris search](16-tetris-search.md) · [Contents](README.md) · [18. Puyo against Tetris →](18-puyo-against-tetris.md)

*After this lesson you know when it pays to put human knowledge into a search, and three different ways of doing it.*

Good players do not calculate their first moves. They know shapes with names: GTR in Puyo, TKI or 4-wide in Tetris. We
took these shapes from the community wikis. The question is how to teach them to a program that thinks by searching.

![Three patterns: a GTR in Puyo, the TKI opener and the centre 4-wide in Tetris](figures/patterns.svg)

## Way 1: a bonus in the evaluation

A Puyo form is stored as a drawing with letters: the same letter means the same colour, different letters mean different
colours ([forms.py](../../chainbot/ai/forms.py#L37)). While a game is young, every blob that fits the chosen form earns
a bonus. The search then builds the form by itself, and if the pairs do not suit it, it builds what it can. This is easy
to add to an existing program.

The weak point is the size of the bonus. For a while it was 150 points per blob. Then the other weights were tuned, and
most openers were rarely finished any more, "Flat stacking" never. Nobody had touched the bonus, but everything around
it had grown. At 1,000 points Flat stacking is finished in 86% of the games. At 1,500 the AI pays too much for the form
and wins only 43%. A bonus means nothing by itself, only in comparison with everything else.

Do openers make the AI stronger? No. With random openers Strong scores 50 ± 2% against itself without them. They change
how a game *looks*, which is a good reason to have them, but a different one.

There is a surprise in this. For a while a small bonus made Strong build a GTR in 79% of its games. After the big tuning
([lesson 23](23-tuning.md)) it was 6%, and its chains were longer than before. A GTR is an excellent idea for a human:
easy to recognise and to extend. A search does not need shapes that are easy to remember.

## Way 2: follow a plan without searching

For Tetris openers the bonus came first, too. It did not cost any strength, but it let the AI wander from one drawing to
the next instead of following one opener, and a human watching did not recognise anything. So now there is an **opening
book** ([openbook.py](../../chainbot/tetris/openbook.py)). It holds 354 *stages*, taken from 20 openers. A stage is a
drawing divided into **slots**: the exact four cells for one particular piece.

The idea that makes it work: the AI does not remember what it is building. It looks at the field and asks which stages
it can be: the cells of the previous stage plus some completely filled slots. So nothing goes wrong after a misplaced
piece or garbage, and the same code gives hints to a human player.

A small depth-first search then looks for the stage in which the known pieces fill the most slots in a row
([plan_stage](../../chainbot/tetris/openbook.py#L469)). This needs almost no time, so the AI reacts faster here than
usual, like a player who knows the opening by heart.

The 4-wide works in a similar way, with a rule instead of a book ([fourwide.py](../../chainbot/tetris/fourwide.py)):
build two clean towers of three columns and leave the middle four free. Once the towers stand, almost every piece in the
middle clears a row and the combo grows. With the rule, the 4-wide style won 73% against its version without it. Against
Strong it wins 38%, up from 16%.

Why could the search not find that by itself? Because its horizon is too near. It sees some ten pieces ahead. The towers
take more than twenty, and until the combo starts, they only look high and dangerous. **When the reward lies beyond the
horizon, search does not help. You need either a value that announces it, or a rule.**

## Way 3: solve it exactly

A perfect clear leaves the field empty. It is worth 10 rows, and a beam search is bad at it, because the fields on the
way there look ugly. But the problem is small: at most four rows and five pieces. So a depth-first search tries
everything ([pcfind.py](../../chainbot/tetris/pcfind.py)). Two ideas keep it fast:

- Every piece has four cells. If a wall separates the empty cells and the number on one side is not a multiple of four,
  no solution exists.
- Fields that have failed before are remembered and not searched twice.

It takes 0.01 milliseconds as a rule. On the perfect-clear opener, the first perfect clear now succeeds in 75% of the
openings instead of 11%.

## Which way when?

| | good if | weak point |
|---|---|---|
| bonus | the pattern may be built approximately | needs the right size, and that changes |
| plan or rule | the pattern is exact and pays off late | is rigid; you must know when to leave it |
| exact solver | the problem is small and yes/no | explodes when it grows |

The program uses all three. And they work together: as soon as the book has nothing more to say, the search takes over,
on a field that the book has prepared.

## Try it

Watch the AI open with TKI.

```python
from chainbot.engine import Match
from chainbot.tetris.rules import PIECE_NAMES
from chainbot.tetris.search import TetrisSearchAI

m = Match(kinds=["tetris"], seed=1)
ai = TetrisSearchAI("openers", seed=1)
ai.follow.set_choice("TKI")

def show():
    colours = m.players[0].colors                         # 0 = empty, 1 to 7 = the piece the cell came from
    for y in reversed(range(4)):
        print("  ", "".join("." if c == 0 else PIECE_NAMES[c - 1] for c in colours[:, y]))

for k in range(7):
    m.advance()
    if k == 6:
        print("before the T:")
        show()
    d = ai.decide(m.observe(0), budget_ms=60_000)
    print(f"{PIECE_NAMES[d.piece]}{' from hold' if d.move.hold else ''}: {d.note}")
    m.apply_move(0, d.move)
m.advance()
print("after the T:")
show()
```

```text
O from hold: opener: TKI 3, Fonzie, 0/7 placed, 6 more in the book
S: opener: TKI 3, Fonzie, 1/7 placed, finishes it; then T-spin double
L: opener: TKI 3, Fonzie, 2/7 placed, finishes it; then T-spin double
J from hold: opener: TKI 3, Fonzie, 3/7 placed, finishes it; then T-spin double
I: opener: TKI 3, Fonzie, 4/7 placed, finishes it; then T-spin double
Z: opener: TKI 3, Fonzie, 5/7 placed, finishes it; then T-spin double
before the T:
   .......J..
   L..ZZ.SJJJ
   L...ZZSSOO
   LL.IIIISOO
T from hold: opener: TKI 3, Fonzie, 6/7 placed, finishes it; T-spin double, sends 4
after the T:
   ..........
   ..........
   .......J..
   L..ZZ.SJJJ
```

## Check yourself

1. Why does the opener bonus fade out during the game?
2. The empty part of a field is cut into two areas with 6 and 10 cells. Can it be filled with pieces?
3. How could you teach the search to build a 4-wide without a rule, using only the evaluation?

<details><summary>Answers</summary>

1. The form is the beginning of a chain. After about 36 blobs it has done its job, and other things matter more.
2. No. Neither 6 nor 10 is a multiple of four.
3. Give the half-finished towers a value that grows with their height, so that every step is rewarded. The 4-wide style
   does that as well (`wide_well`), for the time after the rule has ended.

</details>

[← 16. The Tetris search](16-tetris-search.md) · [Contents](README.md) · [18. Puyo against Tetris →](18-puyo-against-tetris.md)
