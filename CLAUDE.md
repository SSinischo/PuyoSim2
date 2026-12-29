# Project rules

## Mirror desktop changes in the web app

Every change to this desktop app is also made in the web version, as part of the same task and without being asked:
`C:/Users/scott/Desktop/PuyoSim2_Web`, a separate git repo (TypeScript + Vite). The task is not done until both have it.

- Covers behaviour, rules, timing, AIs, UI, keys, texts and fixes. Its README lists which desktop module is ported where.
- When the AIs, presets, personalities or openers change, follow the README's section "The AIs, and keeping them up to
  date with the desktop app": the two export scripts, then `npm test`.
- Fit the change to the web: it also runs on iPhone and iPad, where there is no keyboard.
- Test it there too: `npm test`, `npm run build`, and a look at the page in a browser for anything visible.
- Commit in both repos. Pushing the web repo's `main` deploys the live site, so push only when asked to.
- Not ported, so nothing to mirror: the neural bots and their training, `switchlink/`, and the tuning and benchmark tools.
  If something else can't be mirrored, or makes no sense there, say so in the report instead of skipping it silently.
