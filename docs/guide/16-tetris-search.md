# 16. The Tetris search

[← 15. Judging a Tetris field](15-tetris-evaluation.md) · [Contents](README.md) · [17. Openers and patterns →](17-openers-and-patterns.md)

*After this lesson you know what changes when the beam search moves from Puyo to Tetris, and in which order the AI tries
its ideas.*

You know the skeleton from [lesson 6](06-beam-search.md): keep the best few fields, expand each of them by one piece,
keep the best again, and record for every *first* move the best value found under it. You also know the sampled futures
of [lesson 9](09-the-unseen-pairs.md). The Tetris AI ([BeamSearch](../../chainbot/tetris/bitcore.py#L1013),
[TSearchSession](../../chainbot/tetris/search.py#L395)) works the same way. Look at the differences.

## The state is more than the field

In Puyo a node of the search is a field and the points so far. In Tetris the future also depends on the piece in the
hold slot, on whether the next Tetris would be back-to-back, on the running combo, on how many pieces of the queue are
used up, and on garbage. So every node carries ten more integers (`N_HOLD`, `N_B2B`, `N_COMBO`, …). Two nodes are
duplicates only if the field *and* these numbers agree.

**Hold doubles the branching.** For each node the search places the current piece in every way, and then the held one.
If nothing is held yet, the next piece comes out instead and *two* pieces of the queue are gone.

This innocent detail hid a bug for some time. With six known pieces and a depth of six, a line that used the empty hold
ran out of pieces before the last step. It received the value "no move left", minus a billion. So Strong never held a
piece during the first bag. It still played well, which is why such bugs live long. Now the depth is one less in this
case, so that all lines are the same length. Compare only lines of equal length: the rule applies to every search.

## Garbage with an unknown hole

Garbage rows that rise under the field have a hole, but nobody knows in which column until they appear. An early version
guessed a column. It was wrong nine times out of ten, and worse, the search built plans around the imaginary hole.

Now the search leaves the field as it is and only remembers *how many rows higher* everything stands (`N_GRISE`). The
height features and the check whether a new piece still fits use the raised height. That is all we know, so that is all
it uses.

## Rewards pile up

In Puyo what counts is the one big chain at the end. In Tetris a line collects many small rewards: a slot here, a T-spin
there. The value of a node is

$$\text{value} = \underbrace{\sum_{\text{moves}} \text{reward}}_{\text{already earned}} + \underbrace{\text{eval}(\text{field})}_{\text{still promised}}
 + \text{back-to-back}.$$

Some rewards depend on the opponent. If they stand high, every row sent counts extra, and a row that would bring them
over the top counts a lot more.

## Sampled futures from a bag

After the five visible pieces, the search continues with made-up ones, drawn as the game would draw them: first the rest
of the current bag, then a new bag. If only one piece of the bag is left, it is certain, and it is simply added to the
known ones.

Here a problem appears that Puyo also had to solve. We average the value of each first move over the futures. But in
some futures *all* lines of a first move drop out of the beam. What is its value there? "Minus infinity" would let a
single future decide. Ignoring that future would reward the move for failing. The answer: it is worth as much less than
the worst line in the beam as it was at the moment it dropped out (`first_gap`). This is a guess, but one that keeps the
order and the size of the differences reasonable.

## Several ideas, one after another

Before it searches, the AI asks whether something better than a search applies
([step](../../chainbot/tetris/search.py#L477)):

1. **A perfect clear.** If the field comes from the perfect-clear opener, a separate solver looks for an exact solution.
2. **The opening book.** If the pieces suit a known opening, follow it.
3. **The 4-wide rule**, for the style that uses it.
4. **The beam search** in all other cases.

The first three are the subject of [lesson 17](17-openers-and-patterns.md). They are not just shortcuts: a beam keeps
what *looks* good, and the way to a perfect clear often looks bad until the last piece.

## Time is part of the strength

| Level | width × depth | futures × pieces | reaction in frames |
|---|---|---|---|
| Beginner | 3 × 1, no hold | – | 70 |
| Easy | 6 × 2 | – | 45 |
| Normal | 16 × 3 | – | 32 |
| Hard | 56 × 5 | 3 × 3 | 24 |
| Strong | 160 × 6 | 8 × 5 | 16 |
| Maximum | 320 × 6 | 16 × 6 | 10 |

(from [PRESETS](../../chainbot/tetris/search.py#L180))

Whoever places more pieces sends more rows, so the level also decides how long the AI waits before it moves a new piece.
The search is finished well within that time. The delay keeps the AI at a human pace: Strong places about 1.6 pieces per
second, and the top player in our reference video 1.5. Its effect is large. Against Tetris Strong, Puyo Strong wins 41%
of the games. If Tetris Strong waited 8 frames instead of 16, it would be 17%, and without any delay 2%.

## Try it

One field, one queue, four levels. Read the notes: they describe the plan.

```python
from chainbot.engine import Match
from chainbot.tetris.rules import PIECE_NAMES
from chainbot.tetris.search import TetrisSearchAI

rows = "XXX.....XX XXX....XXX XXX..XXXXX XX...XXXXX XXX.XXXXXX".split()
m = Match(seed=11, kinds=["tetris", "tetris"])
m.advance()
for y, row in enumerate(reversed(rows)):
    m.players[0].board[y] = sum(1 << x for x, ch in enumerate(row) if ch == "X")
o = m.observe(0)
print("piece", PIECE_NAMES[o.piece], "- next", " ".join(PIECE_NAMES[q] for q in o.queue))
for level in ("beginner", "normal", "strong", "max"):
    d = TetrisSearchAI(level, seed=1).decide(o, budget_ms=60_000)
    print(f"{level}: column {d.move.x + 1}, row {d.move.y + 1}, turned {d.move.rot} times\n   {d.note}")
```

```text
piece S - next Z L I O T
beginner: column 8, row 5, turned 0 times
   leaves a T-spin double slot; looked 1 piece ahead
normal: column 7, row 4, turned 0 times
   leaves a T-spin double slot; then single, double, 1 combo; looked 3 pieces ahead
strong: column 7, row 4, turned 0 times
   leaves a T-spin double slot; opener: MKO; then single, T-spin double; looked 6 pieces ahead, 8 sampled futures
max: column 7, row 4, turned 0 times
   leaves a T-spin double slot; then single, Tetris; looked 6 pieces ahead, 16 sampled futures
```

The T is the last piece of the queue. Normal cannot see it yet.

## Check yourself

1. How many placements does Strong try for each step of depth, roughly?
2. Why does the search add the reward of a move to the line, but use the value of the field only at the end?
3. Which information about the garbage does the search have, and which does it not have?

<details><summary>Answers</summary>

1. 160 nodes, two pieces each, some 25 placements per piece: about 8,000.
2. A reward has been earned and stays. The value of a field is a promise. Adding it at every step would count the same
   promise again and again.
3. It knows how many rows are waiting and how much of them each attack cancels. It does not know the column of the hole.

</details>

[← 15. Judging a Tetris field](15-tetris-evaluation.md) · [Contents](README.md) · [17. Openers and patterns →](17-openers-and-patterns.md)
