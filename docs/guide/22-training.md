# 22. Training a bot

[← 21. Neural bots: what the network sees](21-neural-bots.md) · [Contents](README.md) · [23. Tuning →](23-tuning.md)

*After this lesson you know the three stages in which a bot learns, how the program prevents it from getting worse, and
you will have trained a small network yourself.*

![The training loop: imitation, self-play, learning, gate](figures/training-loop.svg)

## What the network learns from

One training example is one decision in one game ([make_row](../../chainbot/nn/train.py#L151)). It contains the
resulting fields of all legal moves, and two answers:

- a **target distribution** $\pi$ over the moves: which would have been good?
- a **result** $z$ between −1 and 1: how did the game end?

The network gives a probability $p_m$ for every move (softmax of the preferences) and a value $v$ for the field after
the move that was played. The error that training makes smaller is

$$L = \underbrace{-\sum_m \pi_m \log p_m}_{\text{choose like the target}} + \underbrace{(v - z)^2}_{\text{predict the winner}} + \ldots$$

(The dots stand for a third output that nobody uses for playing any more: the direct choice of a column from
[lesson 21](21-neural-bots.md).)

## Stage 1: imitation

At the beginning the network knows nothing, and games between two players who know nothing teach little. So first it
copies a teacher: 600 games of a search AI against a mix of opponents, some of which attack early all the time. The
teacher is the *planner*, Strong's rules on exactly the small search that supplies the bot's facts
([generate_expert](../../chainbot/nn/train.py#L363)). It also learns from your own recorded games if you like.

**Shuffled colours.** No colour is special. So before every training step the colours of each example are exchanged at
random. From one position this makes up to 24 different ones for free. The example below shows what that does.

## Stage 2: self-play

Then the bot plays, 64 games at a time. Against whom ([selfplay_cycle](../../chainbot/nn/train.py#L815))?

- 35% against itself, and 20% against "harassers" that send small chains all the time.
- 10% against Tetris players.
- The rest against older versions of itself and the levels of the search AI. An opponent against which it scores $s$ is
  chosen with a weight of $(1-s)^2 + 0.05$. So it practises where it loses, and forgets nothing completely.

The *targets* must be better than what the network does already, otherwise it only confirms itself. We take its own
preferences and shift them by the values: $\pi \propto \exp(\text{pref} + c \cdot v)$. If a move leads to a field that
the bot itself considers won, its preference should rise. As long as the rating is below 1,300, the teacher also
corrects a fifth of the positions. The difference to stage 1 is that these are positions the *bot* got into, with its
own mistakes, which never occur in the teacher's games (an idea known as DAgger).

The *result* of a long game says little about one early move. So the target for the value is a mixture of the final
result and the bot's own later estimates (a λ-return with $\lambda = 0.95$).

## Stage 3: the gate

More training does not always make a bot better. So the copy that is learning, the *candidate*, must regularly play the
current best version. Only if it passes the sequential test of [lesson 5](05-measuring-strength.md) does it become the
new version ([evaluate](../../chainbot/nn/train.py#L912)). Otherwise training goes on, and the bot you play against
stays the same.

The first gate was "at least 55% in 48 games". An equally strong candidate passes this in 24% of the cases, by luck.
With one test after another, the "progress" would have consisted mainly of lucky draws. The sequential test lets 6%
through.

## What we learned from training

- **The teacher is the ceiling.** Against Strong the planner itself wins 39%, and its student 42%. A larger network
  scored 43%. Self-play for one or two thousand games added little.
- **A better teacher can make a worse student.** The Maximum level beat Strong 62%. A bot that copied it won 24%.
  Maximum saw things in its large search that the bot's facts did not contain. To the student these moves looked
  arbitrary. Teacher and student have to see the same thing.
- **Look at the lost games.** Early bots lost to quick attacks although they had a chain "ready in two moves". The
  garbage simply came first, and nothing in the input said when. With four new facts about it, the score against the
  quick attackers rose from 88 to 92% and from 81 to 87%.
- **Find the slow part.** The graphics card waits most of the time, because the games need the processor. And a learning
  step became three times faster with 16-bit numbers and batches of one fixed size: the card had been tuning itself anew
  for every new size.

Tetris bots work in the same way ([tetris/train.py](../../chainbot/tetris/train.py)), with one placement per example and
a search AI of your choice as teacher.

## Try it

Here is stage 1 in a small format: 40 games of Hard as examples, a small network, 300 steps. We measure on games it has
not seen how often it chooses the same move as its teacher. By chance that would be about 5%. (About 20 seconds with a
graphics card, some minutes without.)

```python
# varies
import numpy as np
import torch
import torch.nn.functional as F
from chainbot.ai.search import SearchAI
from chainbot.engine import Match
from chainbot.nn.agent import stack_children
from chainbot.nn.features import Featurizer
from chainbot.nn.model import make_net, pick_device
from chainbot.rules import MOVE_ROT, MOVE_X

def examples(seeds):
    """(results of all legal moves, number of the teacher's move) for every decision."""
    fz, out = Featurizer(), []
    for seed in seeds:
        m, teacher = Match(seed=seed), SearchAI("hard", seed=seed)
        for _ in range(60):
            i = m.advance()
            if i is None:
                break
            o = m.observe(i)
            d = teacher.decide(o, budget_ms=60_000)
            state = fz.state(o)
            results = fz.expand(state)
            out.append((stack_children(fz.arrays(state), results), list(results.moves).index(d.move)))
            m.apply_move(i, int(MOVE_X[d.move]), int(MOVE_ROT[d.move]))
    return out

def shuffled(example):
    (after, opponent, pairs, numbers), move = example
    names = np.concatenate([[0], rng.permutation(4) + 1, [5, 6]]).astype(np.int8)
    return (names[after], names[opponent], names[pairs], numbers), move

def preferences(net, batch):
    fields = [torch.from_numpy(np.concatenate([x[k] for x, _ in batch])).to(device) for k in range(4)]
    _, _, pref = net(*fields)
    rows, pos = torch.full((len(batch), 22), -1e9, device=device), 0
    for r, (x, _) in enumerate(batch):
        rows[r, :len(x[0])] = pref[pos:pos + len(x[0])]
        pos += len(x[0])
    return rows

def agreement(net, data):
    net.eval()
    with torch.no_grad():
        hits = [int(row.argmax()) == move for k in range(0, len(data), 64)
                for row, (_, move) in zip(preferences(net, data[k:k + 64]), data[k:k + 64])]
    net.train()
    return np.mean(hits)

device = pick_device()
train, test = examples(range(40)), examples(range(1000, 1008))
for shuffle in (False, True):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = make_net("small").to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    print(f"{len(train)} examples, colours {'shuffled' if shuffle else 'as they are'}")
    print(f"  untrained: {agreement(net, test):.0%} like the teacher")
    for step in range(1, 301):
        batch = [train[i] for i in rng.integers(len(train), size=32)]
        if shuffle:
            batch = [shuffled(x) for x in batch]
        target = torch.tensor([move for _, move in batch], device=device)
        loss = F.cross_entropy(preferences(net, batch), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"  after {step} steps: error {loss.item():.2f}, {agreement(net, test):.0%} like the teacher")
```

```text
2400 examples, colours as they are
  untrained: 5% like the teacher
  after 100 steps: error 1.53, 28% like the teacher
  after 200 steps: error 1.52, 30% like the teacher
  after 300 steps: error 1.18, 28% like the teacher
2400 examples, colours shuffled
  untrained: 5% like the teacher
  after 100 steps: error 1.93, 34% like the teacher
  after 200 steps: error 2.02, 34% like the teacher
  after 300 steps: error 1.99, 36% like the teacher
```

Without shuffling, the error on the training examples falls quickly, but on new games the network does not get any
better. It learns the examples by heart. With shuffled colours that is harder, and it has to understand something.

## Check yourself

1. Why are the harassers in the mix, although a bot in a normal game rarely meets such opponents?
2. The bot plays 35% of its games against itself. What does the λ-return use as "later estimates" in them, and what is
   dangerous about that?
3. A candidate wins 53% of 256 games. The sequential test is undecided. What happens?

<details><summary>Answers</summary>

1. Otherwise it would learn a way of building that only works if it is left in peace. Whoever finds this out wins every
   game.
2. The value the network itself gives to later fields. If it is wrong there, it learns from its own mistake. The real
   result keeps this in check: it is passed back from the end of the game, and every step keeps 95% of it.
3. After the last game the simple rule applies again: at least 55%. So it is not promoted, and training goes on.

</details>

[← 21. Neural bots: what the network sees](21-neural-bots.md) · [Contents](README.md) · [23. Tuning →](23-tuning.md)
