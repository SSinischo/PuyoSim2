# 1. The whole program

[Contents](README.md) · [2. Puyo rules as numbers →](02-puyo-rules-as-numbers.md)

*After this lesson you know the parts of the program, what they hand to each other, and where each one lives in the
code.*

ChainBot is two games in one. In **Puyo**, pairs of coloured blobs fall into a field six columns wide, and four or more
connected blobs of a colour pop. In **Tetris**, pieces of four cells fill rows, and full rows clear. A match has two
seats, each seat plays either game, and both games attack the other player by sending garbage into their field. A seat
can be taken by you, by a **search AI** that looks ahead, or by a **neural bot** that has learned from games.

![The parts of the program and what passes between them](figures/program-map.svg)

## The layers

| Layer | Files | What it knows |
|---|---|---|
| Rules | [rules.py](../../chainbot/rules.py), [core.py](../../chainbot/core.py), [tetris/rules.py](../../chainbot/tetris/rules.py), [tetris/core.py](../../chainbot/tetris/core.py) | What is legal, what pops or clears, what it scores. Functions on arrays, nothing else. |
| Engine | [engine.py](../../chainbot/engine.py), [tetris/engine.py](../../chainbot/tetris/engine.py) | Time: whose turn it is, how long everything takes, and when garbage passes between the players. |
| Players | [ai/](../../chainbot/ai), [tetris/search.py](../../chainbot/tetris/search.py), [nn/](../../chainbot/nn), [tetris/nn.py](../../chainbot/tetris/nn.py) | How to choose a placement. |
| Session | [session.py](../../chainbot/session.py), [ai/controller.py](../../chainbot/ai/controller.py), [lab/](../../chainbot/lab) | One live game or practice lab: your keys, the AIs, hints, undo, recording. |
| Window | [ui/](../../chainbot/ui) | How to draw a session. |
| Tools | [tools/](../../tools) | How to play thousands of games without a window, to measure an AI or to improve it. |

A layer uses the ones above it in this table and knows nothing about the ones below. The rules have no idea that time
exists; the engine has no idea what an AI is. Because of that, the tools can run games with the first three layers
alone. A whole game between two quick AIs then takes a few hundredths of a second, and almost everything you will read
about in this guide was decided by playing such games in the thousands.

## One decision

Whatever sits in a seat, a turn always goes round the same loop:

1. The **engine** runs until a player has a new piece to place.
2. It writes an **observation** ([Obs](../../chainbot/engine.py#L134)): both fields, the next three pairs, the garbage
   waiting, the time. It holds only what a person in that seat could see.
3. The **agent** turns the observation into a **decision** ([Decision](../../chainbot/ai/base.py#L19)): a column and a
   rotation, and also the reasons, such as the intent ("build", "fire", "counter"), the planned next moves and the
   runner-up placements.
4. The placement goes back to the engine. In a live game it arrives as key presses; in a measurement it is applied after
   the time those presses would have taken.

The function [play_headless](../../chainbot/engine.py#L760) at the end of engine.py is this loop and nothing more. It is
a good first piece of code to read.

Every agent has the same small interface, [Agent](../../chainbot/ai/base.py#L92). `decide(obs)` returns a decision.
Behind it is a [Session](../../chainbot/ai/base.py#L81) whose `step()` does one bounded piece of thinking and whose
`best()` can be asked for an answer at any moment. An algorithm built like this is called an *anytime* algorithm. The
game uses it to cap the thinking time, and the hints use it to keep improving while you hesitate.

## Three questions

Everything else in the program answers one of three questions, and the guide follows them.

- **Which futures are possible?** A search tries placements, then placements after those ([lesson 6](06-beam-search.md),
  [lesson 14](14-tetris-move-generation.md), [lesson 16](16-tetris-search.md)).
- **How good is a field?** A search cannot look to the end of the game, so something has to judge the fields where it
  stops: a hand-made formula ([lesson 7](07-chain-potential.md), [lesson 8](08-judging-a-field.md),
  [lesson 15](15-tetris-evaluation.md)) or a neural network ([lesson 21](21-neural-bots.md)).
- **Is the new version really better?** Games are noisy, and most ideas that sound good turn out to be worth nothing
  ([lesson 5](05-measuring-strength.md), [lesson 23](23-tuning.md), [lesson 24](24-trial-and-error.md)).

## Try it

Put this in a file in the project folder, for example `try.py`, and run it with `.venv\Scripts\python try.py`. The first
run compiles the rules and takes some seconds longer.

```python
from chainbot.engine import play_headless
from chainbot.ai.search import SearchAI

m = play_headless([SearchAI("5", seed=1), SearchAI("3", seed=2)], seed=3)
print("winner: player", m.winner, "after", m.frame // 60, "seconds of game time")
for p in m.players:
    print(p.moves, "pairs placed, longest chain", p.max_chain)
```

```text
winner: player 0 after 38 seconds of game time
30 pairs placed, longest chain 4
31 pairs placed, longest chain 2
```

`"5"` and `"3"` are difficulties on a scale from 1 to 10 ([lesson 19](19-difficulty.md)). The same seeds give the same
game every time, which matters more than it seems: a result you can repeat is a result you can debug.

## Check yourself

1. Why does the engine hand an agent an `Obs` instead of the `Match` itself?
2. The tools never open a window. What else do they leave out, and why can they?

<details><summary>Answers</summary>

1. So that an AI cannot look at anything a person could not see, such as pairs that are still to come. (The Cheater
   level does, on purpose: the observation has a separate field for it, `cheat_pairs`, and no other level reads it.)
2. The live session with its keys, hints and undo. Nothing in the rules, the engine or the players refers to a session
   or a window, so nothing is missing without them.

</details>

[Contents](README.md) · [2. Puyo rules as numbers →](02-puyo-rules-as-numbers.md)
