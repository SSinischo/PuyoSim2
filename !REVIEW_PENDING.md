# ⚠️ REVIEW PENDING: Puyo opening-pair fix (2026-12-27)

The change is committed and its tests pass, but **nobody has reviewed it**. Scott wants the review done by a
**different model** from the one that wrote it (Claude Sonnet 5.6). Delete this file when the review is done.

To start, tell the reviewer: *"Read !REVIEW_PENDING.md and do the review."*

## The change

| Repo | Commit | Tests at commit time | Pushed |
|---|---|---|---|
| PuyoBot2 (this one) | `571ae18` | `python -m pytest -q`: 266 passed | no |
| `../PuyoSim2_Web` | `6c169cd` | `npm test`: 67 passed; `npx tsc --noEmit`: clean | no (pushing deploys the live site) |

**Bug:** `make_sequence` (`chainbot/rules.py`) limited the first two pairs to three colours by swapping the fourth
colour into the next free places. It piled up in pair 3: 77% and 53% of that pair's two puyos instead of 25%.

**Fix:** the first two pairs are now copied from a separately shuffled three-colour pool and overwrite what was there.
The web version's `makeSequence` (`src/puyo/rules.ts`) got the same fix.

**Why the diff is large:** every seed now deals different opening pairs, so recorded results of seeded games changed.

**Sources for the real games' rule:**
[20th Anniversary](https://puyonexus.com/wiki/Puyo_Puyo!!_20th_Anniversary/Upcoming_Pair_Randomizer) (also used by
Champions, says the wiki), [Tsu](https://puyonexus.com/wiki/Puyo_Puyo_Tsu/Upcoming_Pair_Randomizer) (has extra quirks,
deliberately not copied). No rule was found about two pairs of the same colour.

## What to check

1. **The fix itself**, in both repos, and the new test `test_the_pairs_after_the_opening_are_not_skewed_by_it`.
2. **Test changes made so that existing tests pass again.** Make sure none of them hides a real problem.
   - `tests/test_personality.py`: default seed of `_three_chain` 1 → 2. On seed 1 the early-crush case now gives
     "build" instead of "harass". It passed on 11 of the seeds 1-15.
   - `tests/test_nn.py`: replay test seed 3 → 8. Seed 3 now ends with a recorded move that never locked. Seed 4 failed
     because the test's second game uses it, and replay file names are time plus seed, so one overwrote the other.
     That naming could also bite outside the tests.
   - `tests/test_timing.py`: now sets the partner's colour, because the seed's first pair became a double.
3. **Guide text** in `docs/guide/`: lessons 01, 02, 06, 07, 12, 20, 22, 24, 26.
   - Lesson 26 was largely rewritten around a new game (seed 1179), picked by searching for one that tells the same
     story as before. Check its claims against what its program prints. Its sentence "a few milliseconds" was there
     already and looks too low (lesson 12 times Strong at 18-85 ms).
   - Lesson 20 moved to seed 1; check the description of the GTR in the picture.
4. **Not measured:** whether the AIs, tuned with the skewed third pair, are now any weaker or stronger.
