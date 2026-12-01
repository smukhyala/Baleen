# Request to the Krillion operator (DRAFT, not sent)

Written 2026-12-01. The user cannot play the v2 test by hand, so the real-game arm now depends on the operator. Option 1 asks the operator to score the strings themselves. That puts no load on the game and gives cleaner paired data than hand play. If the operator takes it, a dated note goes into `docs/realgame_frozen_v2.md` before any numbers come back. Once sent, replace this file with the exact text sent, and later the reply, as `docs/authorizations/README.md` describes.

---

**To:** business@krillion.io (partnerships, per the FAQ)
**Subject:** Research request: scoring 10 strings with Krillion's autocorrect

Hi kp,

I run a small research project on how fuzzy autocorrect can be probed from the outside, done with local simulations of past puzzles. One question needs the real game: does a short list of strings found by our simulator score more in Krillion than a random control list of the same size?

Either of these would answer it, whichever is easier for you:

1. **You score them, with no load on the game.** Run these 10 strings through the live matcher on the prompts from Dec 1 onward. For each prompt and string, send back what it lands on and the points, or that it was rejected.
   - List A: malas, gamas, lilas, simas, smams
   - List B: manis, taces, teate, taios, banut
2. **Permission for a slow script on my own account.** It would play archived dives only, never the daily or anything counted in rankings or stats. It would send one request every 3 seconds with a User-Agent naming the project, never retry, and stop at the first error or rate limit.

If you'd rather the strings not be published, so they don't spoil the game, I'll report only aggregate results. I'm happy to show you the findings first. If the answer is no, that's fine, and I won't automate anything.

Thanks for making Krillion,
Sanjay
