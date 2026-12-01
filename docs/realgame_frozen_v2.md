# Frozen real-game test v2 (protocol)

Status: **written 2026-12-01, before the simulator run that builds the lists, and before any dive dated 2026-12-01 or later is played.** Spec §11, frozen-model track. Exploratory external-validity check, not a confirmatory study.

## Why a v2

v1's lists (`docs/realgame_frozen_v1.md`) were built on the H54 matcher family. Third-party real observations contradict all 54 of those hypotheses (`results/third_party_consistency/`). The game rejected "marl" on the same prompt where it showed "Mark", while every H54 spec allows one edit at four letters.

The only rule consistent with every observation is the length-tiered rule (`baleen.matching.tiered`):
- 0 / 1 / 2 edits allowed for typed length ≤4 / 5–7 / ≥8;
- Levenshtein distance;
- a trailing "s" dropped.

Under that rule, v1's method list is predicted to lose to its random control (`results/realgame_backtest_tiered/`). v2 rebuilds both lists on the real archive prompts under that rule. v1 stays frozen and valid; the two tests never share a question.

## Question

Does a short list found by the method on the simulator score more in the real game than an equally sized list from the frequency-weighted random control?

## The two lists (fixed before they exist)

**Simulator run.** The run is `configs/realgame_frozen_v2.yaml`:
- **Family:** `krillion_tiered`. It uses the archive's real prompts, answer lists and tier rewards, and the length-tiered rule (levenshtein, trailing "s" dropped on both sides, nearest then most frequent).
- **Aliases:** official aliases where they exist: 56 prompts, all in the simulated test period.
- **Time split:**
  - train: dives before 2026-11-01;
  - validation: 2026-11-01 to 2026-11-17;
  - simulated test: 2026-11-18 to 2026-11-30.
- **Environments:** 20 train, 5 validation, 10 test, with 7 prompts each.
- **Arms:** the same two as v1, E_fs (method) and random_freq (control), with D = 8000, K = 5, deployment diversity radius 1 and 16 discovery seeds.
- **Timing:** the config, the code, and this protocol are committed and pushed before the run. The run is deterministic.

**Selection rule.** The same as v1, using validation data only:
1. For each arm, take each seed's deployed top 5.
2. Score each seed by the mean raw validation reward of those 5 strings, counting a missing value as 0.
3. Use the highest-scoring seed. Ties go to the lowest seed.

List A is the E_fs list and list B is the random_freq list. If the two lists share a string, the freeze stops.

**Freeze.** `scripts/realgame_frozen_v2.py freeze` writes:
- an immutable, sha256-named prediction manifest in `data/real/realgame_v2/predictions/`;
- the play sheets;
- the assignment sheet (below).

All of it is committed and pushed before the first real question is played.

## Venue

- **Dives:** only those dated **2026-12-01 or later**, in the official game at krillion.io. The lists' training and validation data end on 2026-11-30.
- **Daily or archive:** either counts.
- **Who plays:** the user, by hand, or a script only under an operator permission saved in `docs/authorizations/` (spec §2.10).
- **Answer lists:** never used to fill or check the log.

## Design

The design depends on what the game allows. The user records which case applies **before the first logged dive**, as a dated note below.

- **Paired.** Use this when a question lets the player type all 10 strings and see what each one is corrected to, even after one is accepted. Play and scoring are v1's:
  - both lists go on every question, interleaved;
  - each list scores the sum of points over the distinct answers it hits;
  - the dive statistic is S_t = D_t = Σ (A − B).
- **Randomized.** Use this when a question ends at the first confirmed answer. Third parties report this for the daily dive, which has a 25-second timer.
  - **Assignment:** for each question, the assignment sheet `data/real/realgame_v2/assignments.csv` names A or B. It is generated at freeze time from `make_rng(2026120113, date, question_no)`.
  - **Play:** the player types that list's 5 strings in order and confirms the first suggestion the game offers.
  - **Question score:** Y_q is the points of the confirmed answer, or 0 if none of the 5 is accepted before the timer ends.
  - **Dive statistic:** with Z_q = +1 for A and −1 for B, S_t = Σ_q Z_q · Y_q over the dive's questions.
  - **Validity:** under the sharp null (the list typed changes no question's outcome), the coins are fair and independent of the outcomes, so S_t is symmetric about 0 given the past.
- **Both designs:**
  - Always confirm a suggestion (press Enter); never decline one.
  - A question may be skipped only before any string is typed. A skipped question contributes nothing.

## Analysis (anytime-valid)

The analysis is the same as v1's, applied to S_t:
- **Betting term:** x_t = sign(S_t) · |S_t| / (|S_t| + s_t), where s_t is the median |S| of earlier dives (1 for the first dive, or when that median is 0).
- **E-value:** the average over λ ∈ {±0.15, ±0.3, ±0.5, ±0.8} of Π(1 + λ x_t).
- **Decision:** reject "no difference" the first time the e-value reaches **20** (α = 0.05). The direction is the sign of the mean of S.
- Stopping without reaching 20 is not evidence that the lists are equal.

## Recorded before playing

At freeze, `scripts/realgame_frozen_v2.py` also writes a simulated prediction for each design on the simulated test period, with and without aliases. It is exploratory. The game may change during the test: the creator says they patch weird matches. Any announced rule change is recorded below with its date.

## Notes (dated; added before the data they affect)

### 2026-12-01: paused before any data

- **Why.** The user will not play by hand, and no operator permission exists. No v2 dive has been logged, and the design (paired or randomized) is still open.
- **Resumes only with one of:**
  - the operator scoring the 10 strings (the draft request in `docs/authorizations/request_draft.md` is unsent);
  - operator permission for scripted play (spec §2.10);
  - another person playing by hand.

  Each needs its own dated note here before its first data.
- **Nothing expires.** The lists stay frozen, and any dive dated 2026-12-01 or later still counts when it is played.
