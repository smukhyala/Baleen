# Frozen real-game test v1 (protocol)

Status: **written 2026-11-30, before the simulator run that builds the lists, and before any real question is seen.** Spec §11, frozen-model track.

This test is an exploratory external-validity check, not a confirmatory study. Nothing here contacts the game. The user types every string by hand (spec §2.10), and no historical answer list is used (spec §2.2). (Since 2026-12-01, a script may play instead of the user once the game's operator permits it; see the note of that date.)

## Question

Does a short list of strings found by the method on the simulator score more in the real game than an equally sized list from the frequency-weighted random control?

The real autocorrect rule is unknown. Only typing strings into the game reveals it, so the comparison rests on manual observations.

## The two lists (fixed before they exist)

**Simulator run.** The run is `configs/realgame_frozen_v1.yaml`, with these settings:
- the confirmed v2 procedure for the two primary arms: f3_mixed, D = 8000, K = 5, deployment diversity radius 1, 16 discovery seeds;
- training and validation on **v2 dev categories only** (`data/real/realgame_v1/pools.json`, built by `scripts/realgame_frozen.py pools`);
- six dev categories carved out as the simulated test slice, which plays no role in the lists.

**Before the run.** The config, pools file, selection rule and this protocol are committed and pushed before the run. The run is deterministic, so anyone can check that the lists come from it.

**Selection rule** (validation data only, the same for both arms):
- For each arm, take each discovery seed's deployed top 5 (ranks 0–4 in `discovery.csv`).
- Score each seed by the mean raw validation reward of those 5 strings, counting a missing value as 0.
- Use the seed with the highest score. Ties go to the lowest seed.

**The lists:**
- **List A** is the E_fs (method) list.
- **List B** is the random_freq (control) list.

If the two lists share a string, the freeze step stops. This protocol has no rule for that case.

**Freeze.** `scripts/realgame_frozen.py freeze` writes three things:
- an immutable, sha256-named prediction manifest in `data/real/realgame_v1/predictions/`;
- the play sheet `data/real/realgame_v1/dive_TEMPLATE.csv`;
- the selected seeds, with every seed's score.

The freeze is committed and pushed **before the user plays any question**.

## Playing (the user, by hand)

1. For every question in a dive, type all 10 strings **before any guesses of your own**, in the order of `dive_TEMPLATE.csv`.
   - The lists are interleaved, A first on odd questions and B first on even ones.
   - Don't skip strings. If you skip a question, skip it entirely: log no rows for it.
2. For each string, copy what the game shows: the answer in `answer_shown` and its points in `points_shown`. Leave both blank when the game rejects the string.
3. Save each dive as `data/real/realgame_v1/log/<dive date>.csv`, for example `2026-12-01.csv`. Past dives are allowed **if they are played by hand in the game itself**, because the lists never used any question.
4. **Never automate any part of the game, and never look strings up in answer lists to fill the log.**

## Scoring

Krillion allows unlimited guesses, and a repeat answer still shows its points (both confirmed by the user on 2026-11-30). So both lists go on every question, and each list is scored on its own.

- **Per question and list:** the score is the sum of points over the **distinct** answers that list's strings hit.
  - An answer's points are those the game showed.
  - Answer names are compared case- and whitespace-insensitively.
  - If both lists hit the same answer, it counts for both.
- **Per dive:** D_t = Σ over the dive's questions of (A − B). The dive is the unit of analysis, because questions within one dive may be dependent (spec §11).

## Analysis (anytime-valid; no fixed end)

The user can check at any time (`scripts/realgame_frozen.py analyze`), and checking does not inflate false positives.

- **H0:** given earlier dives, each dive's A − B total is symmetric about 0. Informally, neither list is better.
- **Betting terms:** x_t = sign(D_t) · |D_t| / (|D_t| + s_t), where s_t is the median |D| of earlier dives (1 for the first dive, or when that median is 0). Under H0, E[x_t | past] = 0.
- **E-value:** the average over λ ∈ {±0.15, ±0.3, ±0.5, ±0.8} of Π(1 + λ x_t). This is a nonnegative test martingale under H0.
- **Decision:**
  - Reject "no difference" the first time the e-value reaches **20** (α = 0.05, by Ville's inequality). The direction is the sign of the mean A − B.
  - Until then, the result is "not yet".
  - Stopping without reaching 20 is **not** evidence that the lists are equal.
- **Also reported** (descriptive): mean score per question for each list, and accepted strings per question for each list.

## What to expect

- **A small effect will likely go undetected.** If the real effect is about as small as the simulator's (+0.13 points per question at K = 5), this test will very likely never reach 20 in any realistic number of dives.
- **A large effect will show quickly.** If the method's strings behave like `bonos` (hitting obscure, high-value answers across categories), it should show within a few weeks of dives.
- **One list per arm.** The test measures one frozen list per arm, a single draw of each procedure, not the procedures' averages.
- **No claim about the simulator.** Whatever happens, this says nothing about the simulator results, and the simulator results say nothing about this.

## Deviations

Any deviation, such as a mis-typed string, a changed game rule, or a skipped dive, is added below as a dated note, before the next analysis is read.

### 2026-11-30: logging by chat paste (added before any real data)

- **What changes.** The user may report each dive as a chat message in a fixed format, instead of filling the CSV by hand. The format is shown by `scripts/realgame_frozen.py paste --help`:
  - the date on the first line;
  - one line per question, `Qn (optional question text): string = answer points, ...`;
  - `none` when all 10 strings were rejected;
  - `skipped` when a question was not played.
- **Rejections.** A frozen string not listed under a played question was rejected.
- **Provenance.** The message is saved verbatim as `data/real/realgame_v1/raw/<date>.txt`. `scripts/realgame_frozen.py paste` turns it into the log CSV deterministically.
- **Strictness.** The parser refuses anything ambiguous: a missing question, an unknown string, a duplicate, or a line it cannot read. It never overwrites a logged dive.
- **No invention.** Nothing is inferred or corrected. If the message is ambiguous, the user is asked, and the raw file records exactly what they wrote.
- **Same strings.** Every dive uses the same 10 frozen strings in the play-sheet order. No new strings are issued per day; that would be the prequential track, which is a separate test.

### 2026-11-30: venue is archived dives played by hand (added before any logged data)

- **Why.** The first real result was the user's daily-dive summary screen (saved verbatim in `data/real/realgame_v1/excluded/received_2026-11-30_daily_summary.txt`). It shows one entry per question, so the daily dive appears to allow one guess per question. The paired 10-strings-per-question design cannot run there.
- **New venue.** The user reports that **archived dives allow unlimited guesses**. The test's venue is therefore **archived dives, played by hand**, with all 10 strings per question as above. The lists never saw any question, so archived dives are as out-of-sample as new ones.
- **Excluded data.** That daily screen is excluded from the test, for three reasons:
  - it does not follow the protocol;
  - it does not say which string produced each hit (Q4 Cone 30, Q6 Antenna 60, Q7 Cone of uncertainty 60);
  - Q3's string was mistyped ("ikon\").

  Nothing about it is inferred.
- **Points.** The screen shows that points depend on how many other players chose the answer: 30 at about 45k players, 60 at about 3k and at 475. The scoring rule above (sum of shown points over distinct answers) is unchanged.
- **Automation.** It stays forbidden (spec §2.10), including in the archive, unless the game's creator authorizes it.

### 2026-11-30: only the official game counts; correction on points (added before any logged data)

- **Why.** The user pointed to krilliongame.com/krillion-answers/. It is an independent fan site, not the game; its footer says it is "not the official Krillion publisher". Its practice mode (/krillion-unlimited/) replays past dives with its own local matching. The site itself warns that "a successful local match does not establish how the live game will handle a new spelling".
- **Rule.** Only dives played by hand in the official game at krillion.io count, for example its Archive. Results from any replica, practice tool or answer list are excluded.
- **Answer lists.** The fan site's archive of past answers (138 dives, 2026-07-16 to 2026-11-30) is a historical answer database. It is never used to fill or check the log (spec §2.2).
- **Correction to the note above.** That note said points depend on how many players chose an answer. This was an inference from the daily screen, and it is wrong. The official FAQ (krillion.io/faq) says rarity comes from a familiarity database, LLM assistance and a manual pass. The fan site lists six fixed tiers: 100, 85, 60, 30, 15 and 10. The 30 and 60 on the daily screen fit those tiers. The scoring rule (the sum of shown points over distinct answers) is unchanged.
- **Autocorrect.** The official FAQ confirms that autocorrect exists and that it also checks aliases: "being a letter or two off one of them can turn your guess into something you weren't expecting." The exact rule is still unknown.
- **Unknown.** The FAQ states no guess limit for the archive. The design still relies on the user's report that archived dives allow unlimited guesses.

### 2026-12-01: scripted play once the operator permits it (added before any logged data)

- **Why.** The user rewrote spec §2.10: automated play is allowed with the game operator's written permission, saved in `docs/authorizations/` first. A third-party project (github.com/imomadjid/krillion-bench, notes dated 2026-10-08) shows the game can be played through its HTTP API without a browser.
- **What changes, once permission exists.** A script may play dives instead of the user, within the permission's scope and the defaults in spec §2.10. Everything else stays the same:
  - the lists and their order (`dive_TEMPLATE.csv`);
  - the scoring;
  - the analysis and the e ≥ 20 rule.
- **Correction suggestions.** krillion-bench's notes say the game can answer a near miss with a suggested correction instead of points (`{"accepted":false,"correction":"Porsche"}` after "Porshe"). The rule, for hand and scripted play alike:
  - accept every suggestion;
  - log the suggested answer with the points shown after accepting it.

  Scripted play asks the server to apply its own correction rather than showing a suggestion. This matches a player who always accepts.
- **Logging.**
  - Each logged dive records whether it was played by hand or by script.
  - One dive is never split between the two.
  - Scripted dives save every raw response next to the log.
- **Not allowed, even with permission:**
  - the daily puzzle, unless the permission names it;
  - retries;
  - answer lists of any kind.
- **Until permission arrives:** archived dives by hand only, as before.


### 2026-12-01: paused before any logged data

- **Why.** The user will not play by hand, and no operator permission exists. No v1 dive has been logged; the only result received is the excluded daily screen.
- **Resuming.** v1 resumes under the same conditions as v2 (`docs/realgame_frozen_v2.md`, note of the same date).
- **Priority.** Under the length-tiered rule, v1's method list is predicted to lose to its control (`results/realgame_backtest_tiered/`). If play resumes, v2 comes first. The two tests never share a question.
