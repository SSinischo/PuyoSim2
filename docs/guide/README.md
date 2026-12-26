# How the Puyo and Tetris AIs work

This guide explains the program behind ChainBot in 26 short lessons: the rules, the searches, the neural bots, the
personalities, and how we found out what works and what does not.

You should be able to read Python and know what a graph search, a probability and a logarithm are. You do not need to
know Puyo or Tetris, and nothing about game AI is assumed. Every decision that is not obvious gets a reason: usually a
measurement, sometimes an experiment that went wrong.

![The parts of the program](figures/program-map.svg)

## The lessons

**The ground everything stands on**

1. [The whole program](01-the-whole-program.md): the parts and what they hand to each other
2. [Puyo rules as numbers](02-puyo-rules-as-numbers.md): what a chain is worth
3. [The rules kernel](03-the-rules-kernel.md): falling, popping and scoring in compiled Python
4. [Time and garbage](04-time-and-garbage.md): how a match runs, and what attacks cost
5. [Measuring strength](05-measuring-strength.md): how sure can we be that a change is good?

**How the Puyo AI thinks**

6. [Beam search](06-beam-search.md): looking twelve moves ahead
7. [Chain potential](07-chain-potential.md): seeing a chain where nothing pops yet
8. [Judging a field](08-judging-a-field.md): the evaluation function
9. [The unseen pairs](09-the-unseen-pairs.md): dealing with chance
10. [When to fire](10-when-to-fire.md): the decision that wins or loses the game

**Speed**

11. [Bitboards](11-bitboards.md): whole fields in six machine words
12. [Making it fast](12-making-it-fast.md): hashing, selecting, compiling, threads

**How the Tetris AI thinks**

13. [The rules of Tetris](13-tetris-rules.md): spins, combos and what they send
14. [Where can this piece go?](14-tetris-move-generation.md): move generation
15. [Judging a Tetris field](15-tetris-evaluation.md): wells, holes and T-slots
16. [The Tetris search](16-tetris-search.md): one engine, other settings
17. [Openers and patterns](17-openers-and-patterns.md): human knowledge as rules

**Different games, different players**

18. [Puyo against Tetris](18-puyo-against-tetris.md): why a wrong picture of the opponent is so expensive
19. [Difficulty from 1 to 10](19-difficulty.md): being weaker on purpose
20. [Styles and personalities](20-styles-and-personalities.md): the same machine with other goals

**Learning, tuning, going wrong**

21. [Neural bots: what the network sees](21-neural-bots.md)
22. [Training a bot](22-training.md): imitation, self-play and a gate
23. [Tuning](23-tuning.md): finding good numbers in the noise
24. [Trial and error](24-trial-and-error.md): the history of the project and its failures

**Putting it together**

25. [From decision to buttons](25-from-decision-to-buttons.md): the running game
26. [One decision from start to end](26-one-decision-from-start-to-end.md): everything at once, and where to continue

The [glossary](glossary.md) explains the terms and says which file answers which question.

## Shortcuts

The lessons build on each other, so reading them in order works best. If you are only interested in one thing:

| You want to know ... | Lessons |
|---|---|
| how the Puyo AI works | 1–10, then 26 |
| how the Tetris AI works | 1, 5, 6, 13–17 |
| about machine learning | 1, 5–7, 9, 21–23 |
| how to find out what makes an AI better | 5, 10, 18, 23, 24 |
| how to make Python as fast as C | 3, 11, 12, 14 |

## How to use a lesson

Each one takes about ten minutes to read and ends with a program to try and a few questions with answers.

- **Running the examples.** Copy the code into a file in the project folder, for example `try.py`, and start it with
  `.venv\Scripts\python try.py`. The very first run compiles the kernels, which can take a minute. After that they come
  from a cache. The output below each program is from a real run.
- **Links into the code** lead to the line where a function begins. When the code has changed since, search for the name
  instead.
- **Numbers with ±.** The second number is one standard error ([lesson 5](05-measuring-strength.md)). "54.2 ± 1.1%"
  means that the true value lies between 52 and 56.4% with a probability of about 95%.
- **"Points"** are either points of the game score or percentage points of the win rate. The context tells which.

The [README of the project](../../README.md) describes the program from the user's side and has the full tables of
measurements. [HANDOFF_AI_IMPROVEMENTS.md](../../HANDOFF_AI_IMPROVEMENTS.md) is the log of the work on the search AIs.
The pictures are drawn by [make_figures.py](figures/make_figures.py), most of them with the real kernels.
