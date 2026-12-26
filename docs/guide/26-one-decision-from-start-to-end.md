# 26. One decision from start to end

[← 25. From decision to buttons](25-from-decision-to-buttons.md) · [Contents](README.md)

*After this lesson you have seen every part of the program work on one real decision, and you know where you could
continue.*

Two Strong AIs are playing each other, seed 101. After 29 seconds both have packed fields, and player 2 gets the pair
yellow/blue. On the left their field, on the right player 1's:

```
B....B    B....R
GG...B    G...RG
YBB.YR    Y....G
YGYBYG    YG..BG
GGYGRR    GG..RR
YYRYRY    YY.GYR
YGRGYY    YGYBBB
GBGRBB    GBGRRY
GGBRYR    GGBRYR
BRBGYR    BRBGYR
YYGGYR    YYGGBR
YGBRGB    YGBRBY
RGGRRB    RGGRRG
```

(The lower rows are nearly the same. Both see the same pairs and think in the same way.) What should player 2 do?

## The way to the answer

**The observation** ([lesson 1](01-the-whole-program.md), [lesson 4](04-time-and-garbage.md)). The engine stops because
a player has to choose. The AI receives a copy of both fields, three visible pairs and the information that no garbage
is on its way. It does not see the pairs after that.

**Certain knowledge** ([lesson 3](03-the-rules-kernel.md), [lesson 11](11-bitboards.md)). The bitboard kernels try every
placement. Three columns are full to the top, so only 10 of 22 are possible. Three of them fire a chain at once. The
biggest has 11 links and brings 77,780 points.

**The visible pairs** ([lesson 6](06-beam-search.md), [lesson 7](07-chain-potential.md),
[lesson 8](08-judging-a-field.md)). A beam search 128 fields wide goes through the three known pairs. Each field gets
its number: what the biggest chain is that one or two more blobs would fire, how the columns stand, whether the spawn
column is in danger.

**The unseen pairs** ([lesson 9](09-the-unseen-pairs.md)). Twelve sampled futures extend the search to twelve pairs. On
average the best building move still holds a chain of 48,952 points at the end. This is the *promise*, and it is much
smaller than what can be fired now. The field is full, and every further pair is more likely to bury the trigger than to
extend the chain.

**The opponent** ([lesson 10](10-when-to-fire.md)). An 11-link chain takes 15 seconds, which is 19 moves for the other
side. A small beam search on player 1's field expects an answer of 81,690 points. That is more than our chain brings.

**The rules** ([lesson 10](10-when-to-fire.md)). In this order:

1. *Kill?* 1,111 blobs against an expected answer of 1,167: nothing would be left. No.
2. *Fire?* Two conditions. The chain is fully grown: $1.08 \cdot 77{,}780 \ge 48{,}952$, yes. It matches the answer:
   $77{,}780 \ge 0.95 \cdot 81{,}690 = 77{,}606$. Yes, by 174 points.

The first rule that applies wins: **fire**.

**The keys** ([lesson 25](25-from-decision-to-buttons.md)). The placement is turned into a turn to the left and a step
to the right. The whole decision has taken a few milliseconds.

## And was it right?

Player 1 saw the attack and built on for six seconds, exactly as the model expects. Then they fired 11 links for 71,730
points. This is less than the expected 81,690, and less than our 77,780. 86 blobs remained after cancelling. They fell
in three portions of up to 30, and player 1 had nothing left to answer them with. At second 55 player 2 won.

One game proves nothing ([lesson 5](05-measuring-strength.md)). The rule with the 0.95 came from 13,400 coin tosses, and
that is why it is trusted. But the example shows how thin the line is, and how many parts have to be right. If one link
lasted 48 frames instead of 82, as the program once believed, the opponent would have been given 12 moves instead of 19.
Then the expected answer would have been smaller, and perhaps the rule would have fired earlier in the game, with a
smaller chain.

## What holds it all together

If you want to take ten ideas with you:

1. One set of rules, used by everything: game, search, training, tests. ([lesson 3](03-the-rules-kernel.md))
2. Whoever cannot look to the end needs a number for unfinished positions. ([lesson 7](07-chain-potential.md),
   [lesson 8](08-judging-a-field.md), [lesson 15](15-tetris-evaluation.md))
3. Beam search: keep the best few and accept that something is lost. ([lesson 6](06-beam-search.md))
4. Unknown future: play it out several times and take the average. ([lesson 9](09-the-unseen-pairs.md))
5. Time is a resource. Whoever attacks gives the other side time. ([lesson 4](04-time-and-garbage.md),
   [lesson 10](10-when-to-fire.md))
6. Data layout decides about speed. ([lesson 11](11-bitboards.md), [lesson 12](12-making-it-fast.md))
7. A model that is wrong costs more than a shallow search. ([lesson 18](18-puyo-against-tetris.md),
   [lesson 24](24-trial-and-error.md))
8. Difficulty and style are changes to the same machine, not separate machines. ([lesson 19](19-difficulty.md),
   [lesson 20](20-styles-and-personalities.md))
9. A network learns from judgements that somebody else has paid for. ([lesson 21](21-neural-bots.md),
   [lesson 22](22-training.md))
10. Nothing counts until it has won on new pieces. ([lesson 5](05-measuring-strength.md), [lesson 23](23-tuning.md))

## Where you could continue

**An afternoon**
- Check the opponent model. Record in 100 games what `_opp_response` expects and what really comes. Is it too high or
  too low on average?
- Write your own player: a class with `start`, and a session with `step` and `best`. Even "always the lowest column" is
  a beginning. Let [fit_rating](../../chainbot/ai/levels.py#L141) tell you its strength.

**A weekend**
- Ask a new question with a coin: attacks of fewer than six blobs are simply accepted ([lesson 10](10-when-to-fire.md)).
  Is that right?
- In November, 16 futures were clearly worse than 10 for Maximum ([lesson 24](24-trial-and-error.md)), and nobody knows
  why. Today it uses 16 with a wider beam. Is that still too many?

**A project**
- The neural bots have not been trained again since the search AIs became so much stronger. What do they reach with
  today's teachers?
- The search plans for one player. The opponent appears in it only as falling garbage and as an estimated answer. A
  search in which both sides react to each other would be a different kind of program.

A map of the files is in the [glossary](glossary.md).

## Try it

The whole story as a program. It plays the game up to the decision, takes it apart and lets it continue.

```python
import numpy as np

from chainbot.ai.search import FIRE_AHEAD, SearchAI, resolve_turns
from chainbot.engine import SPAWN_X, SPAWN_Y, Match, plan_inputs

def play_on(m, ais, stop=None):
    """Play until player and pair number are those in `stop`, or to the end."""
    while (i := m.advance()) is not None and (i, m.players[i].moves) != stop:
        d = ais[i].decide(m.observe(i), budget_ms=60_000)
        if d.score >= 1000 and d.intent != "build":
            print(f"   second {m.frame / 60:.0f}: player {i + 1} fires {d.chain} links, {d.score:,} points")
        m.apply_move(i, d.x, d.rot)

m = Match(seed=101)
ais = [SearchAI("strong", seed=202), SearchAI("strong", seed=203)]
play_on(m, ais, stop=(1, 35))

obs = m.observe(1)
print(f"second {m.frame / 60:.0f}, visible pairs {obs.pairs}, garbage on its way: {obs.incoming_final}")
s = ais[1].start(obs)
while s.step():                                      # first what is certain, then one batch of futures after another
    pass
now, links = int(s.r_score.max()), int(s.r_chain.max())
print(f"placements: {s.r_legal.sum()}, firing: {(s.r_chain >= 2).sum()}, the best: {links} links, {now:,} points")
promise = (s.fut_adj / np.maximum(s.fut_cnt, 1)).max()
print(f"{s.n_fut} futures: building on promises {promise:,.0f}")
turns = resolve_turns(obs, links)
answer = s._opp_response(turns)
print(f"the opponent has {turns} moves for an answer of about {answer:,}")
print(f"grown: {now * s.p.grow_ratio >= promise}, matches the answer: {now >= FIRE_AHEAD * answer}")
d = s.best()
print(f"decision: {d.intent}, column {d.x + 1}, keys {plan_inputs(obs.board, SPAWN_X, SPAWN_Y, 0, d.x, d.rot)}")

m.apply_move(1, d.x, d.rot)
play_on(m, ais)
print(f"   second {m.frame / 60:.0f}: player {m.winner + 1} wins")
```

```text
second 29, visible pairs [(4, 3), (2, 2), (3, 4)], garbage on its way: 0
placements: 10, firing: 3, the best: 11 links, 77,780 points
12 futures: building on promises 48,952
the opponent has 19 moves for an answer of about 81,690
grown: True, matches the answer: True
decision: fire, column 5, keys ['A', 'R']
   second 35: player 1 fires 11 links, 71,730 points
   second 55: player 2 fires 3 links, 1,000 points
   second 55: player 2 wins
```

## Check yourself

1. Suppose player 1's answer had been estimated at 82,000 points. What would the AI have done?
2. Which of the numbers in this lesson are certain, and which are estimates?
3. You want to improve the program. What do you do first?

<details><summary>Answers</summary>

1. $0.95 \cdot 82{,}000 = 77{,}900$, so the second condition fails. The next rule asks whether the field is crowded and
   nothing better is coming: the spawn column is 11 high, and $77{,}780 \ge 1.2 \cdot 48{,}952 = 58{,}742$. So it would
   have fired anyway, only with another reason.
2. Certain are the placements, the points of our chain and the time it takes. Estimates are the promise and the answer.
   The weights and thresholds were found by experiments.
3. Measure. Then look for something the program believes that is not true.

</details>

[← 25. From decision to buttons](25-from-decision-to-buttons.md) · [Contents](README.md)
