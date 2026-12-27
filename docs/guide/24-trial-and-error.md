# 24. Trial and error

[← 23. Tuning](23-tuning.md) · [Contents](README.md) · [25. From decision to buttons →](25-from-decision-to-buttons.md)

*After this lesson you know how the program got to where it is, which ideas failed on the way, and what the failures
have in common.*

Finished code shows only the ideas that survived. This lesson is about the others as well. They are recorded in the
commit messages, in the [README](../../README.md) and in [HANDOFF_AI_IMPROVEMENTS.md](../../HANDOFF_AI_IMPROVEMENTS.md),
most of them with their results.

## The phases

| 2026 | What happened | Result |
|---|---|---|
| until 19 November | Search AI for Puyo, first neural bots, timing measured on a video of the real game | first commit in the repository |
| 19–20 November | Personalities. The whole Tetris side and matches between the two games. First tuning: 211 random mutations of the Tetris weights, 5 of them accepted | tuned weights win 57.0% of 256 against Cold Clear's |
| 22–24 November | First review of both AIs: bugs, faster kernels, threads. Then the opening book and the 4-wide builder | Tetris Strong 59.8%, Puyo Strong 64.1% of 256 against the version before |
| 22 December | Bitboards, Puyo weights tuned alone, sampled futures for Tetris, difficulty from 1 to 10 | Puyo Strong 83%, Tetris Strong 74% of 128 |
| 24–25 December | Trials with a coin, tuning on matches, a correct model of when garbage lands | Puyo Strong 63.7% of 256; against Tetris Strong 41.0% instead of 23.8% |

The old versions can still be played, because git keeps them. We let today's Hard level play its own ancestors, 128
games each (± 4.4):

| Today's Hard against the Hard of ... | Puyo | Tetris |
|---|---|---|
| 22 November (`5f48334`) | 92% | 88% |
| 19 December (`62d8d3d`) | 84% | 85% |
| 24 December (`105a66b`) | 60% | 54% |

## Five ways to be wrong

**1. The AI believes something false.** This is the most expensive kind of mistake, and the hardest to see, because the
AI plays sensibly *in the world it believes in*.

- Lines stored by a Tetris player were thought to fall after the next pair ([lesson 18](18-puyo-against-tetris.md)). The
  correction gained 13 points. Three days before, ten variants of the settings had been tried against the same weakness,
  and none of them held up.
- The defence counted on 48 frames per move. Measured in games, it was about 60. The AI therefore answered attacks one
  move too late and could be buried with a finished chain of ten on its field. It now reckons with 1.25 times the
  nominal value.
- Garbage in Tetris was simulated with a guessed hole column. The guess was wrong nine times out of ten, and the search
  built towards wells that did not exist.
- "Early crush", an attack in the first seconds, ignored what the opponent can build while the attack is under way. It
  won 11 to 17% against Strong until the opponent's best answer was included.

**2. Something is not connected.** A search AI hides its bugs well. It does not crash, it just plays a little worse.

- The weight for keeping a back-to-back existed, could be set in the editor, and was read by nobody.
- At the start of a game, the deeper Tetris levels never held a piece. The first hold uses up two pieces, so such a line
  ran out of known pieces at the last step, and that was punished with minus one billion.
- A first move whose continuations had all died kept the good value from an earlier step, and could beat moves that were
  still alive.
- The hash function for Puyo fields gave 600 of 4.3 million fields the same value as another one.
- The Crusher personality was supposed to harass the opponent. Counting showed 0.17 attacks per game. After the
  correction it is 0.97.

**3. The test is not the goal.** Tetris weights tuned against scripted garbage sent more and lost the matches
([lesson 23](23-tuning.md)). A change to the Puyo evaluation made the first chain 45% bigger, and the win rate between
equals did not move until the timing of the attack was right, too. A stronger teacher made a *worse* student: a network
that imitated Maximum won 24% against Strong, less than one that imitated the search its own inputs came from
([lesson 22](22-training.md)).

**4. Luck looks like skill.** You have seen the examples in [lesson 5](05-measuring-strength.md) and
[lesson 23](23-tuning.md). The most instructive one goes the other way: the Aggressive style seemed to have lost
strength, 44.3% of 512 games against its old version. After 2,816 games it was 49.3%, no change at all.

**5. More is not better.** More futures, wider beams, bigger networks: sometimes they help, and every time they cost.

- In November, Maximum with 16 instead of 10 futures won 40% of 160 games, with and without a time limit. We do not know
  why. It went back to 10. (Today's Maximum searches much more widely and uses 16 again.)
- A larger neural network (10 blocks of 96 channels): 43% against Strong, no better than the medium one.
- Tetris Strong with 320 fields and 16 futures: 71 to 57 wins for 4.5 times the thinking time.
- A neural network helping the search to evaluate: 52.6% of 192 games, within the noise, for 11 to 16 ms more per move.
  It remains as an option in the editor of the personalities, switched off.

## Where the gains came from

The last round, sorted by size:

| Change | Kind | Points |
|---|---|---|
| Puyo against Tetris: stored lines land when they really do | belief | +13.0 |
| Tetris against Puyo: weights of its own | numbers | +9.4 |
| Puyo against Tetris: when to fire | rule | +9.2 |
| Puyo against Tetris: all settings | numbers | +6.9 |
| Puyo against Puyo: when to fire (Hard) | rule | +6.2 |
| Tetris against Tetris: weights | numbers | +4.7 |
| Puyo against Puyo: weights (Hard) | numbers | +4.2 |

Tuning brings a lot, but weights that are tuned in a wrong world adapt to its errors. So the order for next time is:
first beliefs, then rules, then numbers.

## What we took from it

1. **Compare what the AI expects with what happens.** This finds false beliefs. The example below does it in 40 lines.
2. **Count behaviour, not only wins.** How often does the harasser harass? How often is the opener finished?
3. **Keep the old version playable** and let every change prove itself against it, on new pieces.
4. **If only the speed is supposed to change, demand identical decisions.** The kernels of 24 December were compared
   with the old ones on 1,231 Puyo and 1,440 Tetris decisions.
5. **Write down what failed, with the number.** Otherwise somebody will have the same good idea again next month.

## Try it

Our most valuable measurement, in small: how many pairs do we place between the moment a Tetris opponent starts to store
lines and the moment they fall on us?

```python
from collections import Counter

from chainbot.ai.search import SearchAI
from chainbot.engine import Match
from chainbot.tetris.search import TetrisSearchAI

lands = Counter()
for seed in range(20):
    m = Match(seed=seed, kinds=["puyo", "tetris"])
    ais = [SearchAI("hard", seed=seed), TetrisSearchAI("hard", seed=seed)]
    placed = None                                      # our placements since they began to store lines
    while (i := m.advance()) is not None:
        obs = m.observe(i)
        if i == 0:
            fell = any(kind == "garbage" and who == 0 for _, who, kind, _ in m.events)
            m.events.clear()
            if fell and placed is not None:
                lands[min(placed, 5)] += 1
                placed = None
            if placed is None and obs.pending == 0 and obs.incoming_final > 0:
                placed = 0                             # nothing on its way, but something is stored
        d = ais[i].decide(obs, budget_ms=60_000)
        if i == 0:
            m.apply_move(0, d.x, d.rot)
            placed = None if placed is None else placed + 1
        else:
            m.apply_move(1, d.move)

for n in sorted(lands):
    print(f"after placement {n}{' or later' if n == 5 else '':9} {lands[n] / lands.total():4.0%}")
```

```text
after placement 1           18%
after placement 2           68%
after placement 3           10%
after placement 4            3%
after placement 5 or later   1%
```

The old model said "always after the first".

And if you want to travel back in time (the first call compiles the old version and takes a minute longer):

```
.venv\Scripts\python -m tools.compare_versions --rev 62d8d3d --games 64 search:hard
```

## Check yourself

1. The bug with the unread weight had no symptom. How could you find such bugs systematically?
2. Why does it make sense to write down that an idea scored 49.6% in 512 games, although nothing of it is left in the
   code?
3. Your AI loses to a new kind of opponent. In which order do you proceed?

<details><summary>Answers</summary>

1. Change each setting to an extreme value and check that the decisions change. A setting without any effect is
   suspicious.
2. It saves the next person the work, and it says how sure we are: ± 2.2 points. A real gain of 1 point is not excluded,
   one of 8 is.
3. First compare what it believes about the opponent with what happens. Then test the rules that decide in the critical
   moments, with a coin. Tune the numbers last.

</details>

[← 23. Tuning](23-tuning.md) · [Contents](README.md) · [25. From decision to buttons →](25-from-decision-to-buttons.md)
