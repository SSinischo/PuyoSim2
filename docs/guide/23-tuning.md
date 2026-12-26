# 23. Tuning

[← 22. Training a bot](22-training.md) · [Contents](README.md) · [24. Trial and error →](24-trial-and-error.md)

*After this lesson you know three ways to find good numbers in the face of heavy noise, and why the winner of a
selection is almost always worse than it looks.*

The Puyo evaluation has more than thirty weights, Tetris 46. The rules for firing add another handful. Whether a change
is good is shown by matches. A match gives only one bit, and a lot of that is luck. With 1,000 games one standard error
is still 1.6 points ([lesson 5](05-measuring-strength.md)). Trying one weight after another, each up and down, with
10,000 games each, would take almost a million games.

There are better ways. We used three.

## Way 1: measure something less noisy

A match mixes building, firing, garbage and luck. If you only want to improve the *building*, let the AI play alone. It
gets a score for the biggest chain it could fire after 24 and after 30 seconds, which is when matches between strong AIs
are decided:

$$\text{score} = \text{mean of } \log_2(1 + \text{points} / 70).$$

160 paired games of this kind are as informative as about 190 matches and take a fraction of the time
([tune_puyo.py](../../tools/tune_puyo.py)).

On this measure we ran an evolution strategy, **CMA-ES** ([evolve.py](../../tools/evolve.py)). It is simple in outline:
draw 16 sets of weights from a normal distribution around the current mean. Let all of them play *the same* games. Move
the mean towards the better half, and stretch the distribution in the direction that was successful. Repeat. The new
weights won 88 to 40 against the old Strong, with the same size of search.

The danger lies in the measure itself. We did the same in Tetris: alone, against garbage that followed a script. The new
weights sent 6 to 7% more, and then won 43% of 288 real matches. They had learned to be good at the test. **A substitute
for the real goal must be checked against the real goal.**

## Way 2: all settings at once, on matches

Imagine the strength as a landscape over 46 dimensions. We want to know in which direction it goes up. The natural idea
is to test each direction on its own. The better idea is called **SPSA** ([climb](../../tools/spsa.py#L15)):

1. Toss a coin for every setting: a bit up or a bit down. This gives a nudge $e = (\pm 1, \pm 1, \ldots)$.
2. Let the AI with $x + e$ play against the AI with $x - e$, on the same pieces. The result is $y$.
3. Repeat this thousands of times. For setting $i$, the mean of $y \cdot e_i$ shows whether "up" tended to win.

Why does this work, although everything is changed at the same time? Because the coins are independent. For setting $i$,
half of the games with "up" have any other setting up and half down, so the others cancel out:

$$\mathbb{E}[y \cdot e_i] \approx \sum_j s_j\, \mathbb{E}[e_i e_j] = s_i, \qquad \text{since } \mathbb{E}[e_i e_j] = 0 \text{ for } i \ne j.$$

The point is that **every game says something about every setting**. With 46 settings, each slope is based on 46 times
as many games as if you tested one after the other. You get the whole gradient for the price of one component.

| What was tuned on matches | games | check on new pieces |
|---|---|---|
| Puyo against Tetris | 44,800 | 63.6 → 70.5% |
| Tetris against Tetris | 36,400 | 54.7 ± 1.1% |
| Tetris against Puyo | 31,400 | 48.8 → 58.2% |
| Puyo against Puyo | 40,300 | Hard 54.2 ± 1.1%, Strong 51.3 ± 1.8% |

Two practical details: the search is small during tuning, so that many games fit into the night, and the result is the
average over the second half of the walk, because single points of the walk jitter.

## Way 3: ask a question with a coin

SPSA finds values for numbers. It cannot tell you that a *rule* is wrong. For that we used the trials of
[lesson 10](10-when-to-fire.md): at the moment in question a coin decides what the AI does, and later you compare how
the two groups fared. Looking at the results by situation shows not only whether but also *when* the rule is wrong. This
is how "fire when the chain is big enough" was exposed.

## The winner's curse

Suppose you try ten variants, 128 games each, and all ten are worthless. The best of them will win 57% on average, just
by luck. If you now say "57%, we take that one", you have been fooled by your own selection.

This happened here more than once. A rule for standoffs won 56.5% of 448 games, and then 47.5% of 512 new ones. A cap on
the value of a chain was 1.9 points better at first sight and 0.3 worse in 4,096 new games. Three variants led by 2
points after 1,000 games, and after some thousand more all three leads were gone.

That is why the tools have two commands. `tune` searches. `check` lets the result play on **new** pieces against the
settings in use. Only the second number counts.

## Which way when?

| Question | Method |
|---|---|
| Is A better than B? | paired matches, sequential test ([lesson 5](05-measuring-strength.md)) |
| How large should these forty numbers be? | SPSA on matches |
| ... and there is a cheap measure that follows strength | CMA-ES on this measure, then matches |
| Is this rule right, and in which situations? | trials with a coin |

## Try it

A toy world with 40 settings. The strength falls with the distance from an optimum that the tuner does not know, and
games are decided by the Elo formula. Both methods get 24,000 games.

```python
import numpy as np

rng = np.random.default_rng(0)
N, GAMES = 40, 24_000
optimum = rng.normal(size=N) * 1.5

def strength(x):                                       # rating points, 0 = perfect
    return -2.0 * np.sum((x - optimum) ** 2, axis=-1)

def duel(a, b):                                        # +1: a wins, -1: b wins
    p = 1 / (1 + 10 ** (-(strength(a) - strength(b)) / 400))
    return np.where(rng.random(p.shape) < p, 1.0, -1.0)

print(f"at the start: {strength(np.zeros(N)):.0f}")

x, k = np.zeros(N), GAMES // N
for i in range(N):                                     # one setting after another
    nudge = np.eye(N)[i]
    y = duel(np.tile(x + nudge, (k, 1)), np.tile(x - nudge, (k, 1)))
    x[i] += np.sign(y.mean())
print(f"one after another: {strength(x):.0f}")

x, walk = np.zeros(N), []
for step in range(100):                                # all at once
    nudges = rng.choice([-1.0, 1.0], size=(GAMES // 100, N))
    y = duel(x + nudges, x - nudges)
    x = x + 6 / (1 + 2 * step / 100) * (y @ nudges) / len(y)
    walk.append(x)
print(f"all at once: {strength(np.mean(walk[50:], axis=0)):.0f}")

for n in (128, 1024):                                  # ten variants, none of them better
    wins = rng.binomial(n, 0.5, size=(20_000, 10)) / n
    print(f"the best of ten equal variants after {n} games: {wins.max(axis=1).mean():.1%}")
```

```text
at the start: -112
one after another: -100
all at once: -9
the best of ten equal variants after 128 games: 56.8%
the best of ten equal variants after 1024 games: 52.4%
```

## Check yourself

1. Why do the two opponents in SPSA get *opposite* nudges and not simply one nudged AI against one without?
2. After tuning, a weight has moved from 24 to 27. Is the 27 a finding?
3. You have tested 20 ideas, and one won 55% of 512 games. What do you do?

<details><summary>Answers</summary>

1. The difference between the two is twice as large, so the slope stands out more clearly from the noise. And both have
   the same distance from the current settings.
2. Not by itself. Tuning shows that the *whole set* is better. Single weights can drift along by chance or balance each
   other out.
3. Play it again on new pieces, with more games. One standard error at 512 games is 2.2 points, and of 20 worthless
   ideas the best often lies two of them above 50%.

</details>

[← 22. Training a bot](22-training.md) · [Contents](README.md) · [24. Trial and error →](24-trial-and-error.md)
