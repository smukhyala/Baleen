# Roadmap (revised end of session 1, from actual results)

Session-1 evidence is in `docs/results/session1.md`; the independent audit is in `docs/review_session1.md`.

## What session 1 established
- **Infrastructure is trustworthy.**
  - The firewall enforces constraint 1 statically and dynamically, and taint testing randomizes both text and length.
  - Experiments use matched seeds and environments and equal budgets.
  - The primary endpoint was pre-registered and its integrity independently verified.
  - The determinism tests pass.
- **The pre-registered H2 holds only against uniform random search.**
  - A plain English letter-frequency prior is the strongest method in every non-null setting.
  - On f1, the evidence rests on 6 overlapping category partitions.
- **System identification is fast when the hypothesis space is right.** It needs a median of 2–3 EIG probes.
  - But it applies only where accepted inputs (anchors) can be found.
  - Its posterior is overconfident under misspecification.
  - It has not yet improved downstream decisions (H5).
- **Adaptive bandits did not beat a fixed validation ranking** in short deployment runs (H4). The comparison has known confounds: model information, which Exp-2b addresses, and untuned priors.
- **f4 does not yet test discovery of latent structure.** No method recovers the planted morphemes, even though submitting them directly would earn about 7× as much as length-matched random strings.
- **The universal-string criterion failed its null controls.**

## Progress after session 1 (same day, 17:30–18:15)

All of this ran on development or validation data only; the sealed confirmatory pool was never touched.

- **Benchmark v2** (`4c6ccbb`, Agent A3):
  - 439-category lexicon.
  - Sealed pools: 211 dev and 228 confirmatory, with no member shared with v1.
  - Opt-in salted question ids.
  - Redesigned f4 options: `dose_mode: replace`, `match_lengths`, `base_language: random`.
  - Session-1 environments are bit-identical (pinned test).
- **Runner features:**
  - `split_mode: pooled`, with independent per-partition test slices from a sealed pool (`87e1344`).
  - `seed_scope: partition`, for paired dose comparisons; session-1 f4 doses had used different worlds (`6b78bba`).
  - `near_duplicate_against: [train, val]` (`8f3218d`).
- **Bandit prior tuning** (validation only, `477fb44`, Agent C2):
  - Tuned priors remove the session-1 Thompson and UCB artifacts.
  - But no adaptive policy beats `fixed_ranking` on held-out validation instances, because the policies start from the model prior, which itself ranks worse than validation means. **A fair H4 test must seed policies with the validation prior.**
- **Dev-only pilot on independent partitions** (`d00a00b`):
  - E_fs − random_freq = +0.56 per question at K = 5 (t p = 0.006, 14 partitions), and ≈ 0 at K = 20.
  - Between-cluster SD is 0.64.
  - *Superseded:* the first draft design (25 × 9) was replaced after the replicates below.
- **Universal-string criterion v2** (`263758d`, Agent B3):
  - It passes null calibration, with 0 claims on f1_strict and f4 p0 in every evaluation mode.
  - But it is **nearly powerless at session-1 sizes**: the true planted f4 morphemes are claimed in only 1 of 30 worlds. With about 6 untouched validation categories per run, no lower bound can clear the threshold.
  - **Power curve** (`c79fa48`, Agent B4): more untouched scoring categories raise detection, **and also raise false claims in structureless worlds**. At C = 80 the redesigned f4 p0 makes claims in 8 of 60 worlds. The single-letter reference cannot absorb English-like letter-pair advantages.
  - Only C = 40 meets both targets: m = 20, with m = 5 at the null boundary. This holds for the *oracle* strings. With strings that discovery actually found, detection is only 0.05–0.25 (`found_summary.csv`).
  - **Bigram reference tried** (`5021f06`, Agent B4). Nulls pass at C = 80, but detection collapses (0.05 / 0.53). A bigram model fitted to the tested strings reproduces 3–4-letter morphemes, so the threshold rises above their own acceptance.
  - **Current best:** the unigram reference at **C = 40**, which gives detection 0.93 / 0.83 and every null ≤ 0.05 on new seeds. If universal-string claims are wanted in the v2 confirmatory study, pre-specify 40 of the 228 confirmatory categories as the scoring set and a tested set of m = 20 (or 5).
  - **Leave-one-out tried** (`ba253b0`, Agent B5). It stops self-copying, but the pooled same-length threshold still leaks: other tested strings' models rebuild the morpheme. C = 80 detection is only 0.15 / 0.60.
    - A post-hoc leave-length-out variant restores detection but breaks the nulls (13–22%). There appears to be a flexibility trade-off.
    - **Next:** a reference fitted on an *independent* corpus of discovered strings, never the tested set. Until then, use unigram at C ≤ 40.
- **v2 design revision** (`c08b5c5` → `8f2ebfc`):
  - Six dev-only replicates showed the first pilot's +0.56 was an optimistic draw. Size-matched replicates give +0.22.
  - The variance is discovery-seed noise.
  - The draft was redesigned to **38 × 6 (all 228 confirmatory categories) × 16 discovery seeds**. Power is 0.99 at Δ = 0.15 and 0.81 at Δ = 0.10, corrected to the design's 10 test environments (review E2 1.1).
  - A dev-only 16-seed dress rehearsal is consistent with the SD model: 0.177 observed, against a corrected 0.185–0.210 predicted. It is a weak test, since the 16-cluster CI is about 0.13–0.28.
  - The pre-registered analysis code (`baleen.evaluation.confirmatory`) and unrunnable config templates are committed.
  - The independent review (`docs/review_postsession.md`) found 3 blockers and 7 majors. All were addressed: the seed rule, the run protocol, completeness checks, registration pins, pools verification, the power correction and the sealing disclosure.
  - A round-2 review (`docs/review_postsession_round2.md`, Agent E3) found 4 more majors: unpinned contexts, no output anchors, grindable seeds, and a non-executable step 7. All were fixed and re-verified by **protocol dry run v2**, which passed end to end.
  - **Registered 2026-11-29 after user sign-off. Completed 2026-11-30:**
    - **Primary supported:** E_fs − random_freq = +0.132 per question, CI [+0.066, +0.199], p = 1e-4. The CI does not exclude effects below the smallest effect of interest (0.10).
    - **Secondaries:** 4 of 5 are Holm-significant. The D = 2000 contrast is not.
    - **Details:** `results/confirm_v2_f3/analysis/decision.md` and `docs/experiment_log.md`.
- **Redesigned f4:** the planted dose lowers *acceptance*; it is not crowding (`results/pilot_v2/f4_dose_mechanism.csv`).
  - **Cause:** morphemes are sampled from unigram letter frequencies, so planted answers have un-English letter pairs. They score −3.05 vs −2.64 nats per transition (`results/pilot_v2/f4_english_likeness.csv`).
  - **f4 v3** (`74da441`, Agent A4): `morpheme_source: bigram` halves the English-likeness confound. The remainder comes from the splice junctions.
  - **Dose pilot on f4 v3** (`3355b43`, synthetic, exploratory): **search now finds the planted structure.**
    - E_fs's top-5 strings contain a planted morpheme 34.8% of the time at p = 0.4, against 1.5% with the same bank at p = 0. Relative to random_freq, the containment dose change is +0.24, p = 8.5e-7, 20/20 partitions.
    - **But there is no reward gain.** The score-gap dose change is +0.28 at K = 5 (p = 0.15). That is consistent with morpheme hits colliding on the same answers: the distinct-answer share of accepted submissions falls from 0.83 to 0.78. Answer-aware recovery is about the same at p = 0 and p = 0.4, though, so the collision loss does not depend on the dose.
    - **Next:**
      - Answer-diversity-aware deployment, e.g. predicting answer collisions from the agent's own discovery logs. This is a concrete lever for H5.
        - **Edit-distance diversity is not enough** (`results/pilot_v2_radius/`, paired, discovery identical). Radius 0 is much worse than 1 (f4 v3 p = 0.4: −0.73 at K = 5, p = 7e-5), but radius 2 or 3 adds nothing significant.
        - Morpheme-sharing strings can be more than 3 edits apart.
        - **Substring-aware diversity is no better** (`pool_diversity_ngram`, `d8121f5`). Shared-3-gram deferral *hurts* in the planted world (f4 v3 p = 0.4, K = 5: −0.31, p = 0.008), because it pushes the best, morpheme-bearing strings out of the top 5. Shared-4-gram deferral changes nothing significant.
        - **Conclusion:** the input-space diversity heuristics tried did not reliably help against collisions in answer space. One exception: shared-3-gram deferral raised the f3 K = 20 gap by +0.32 (p = 0.045, uncorrected). The remaining levers need answer-level information: the adaptive regime's revealed answers (`sysid_dedup`), or a model of P(same answer | string pair).
        - **Answer-aware static selection works, modestly** (`scripts/answer_aware_selection.py`, `results/answer_aware/`). This is an offline counterfactual, exact on 182,400 test questions: the baseline reproduces the runner with 0 mismatches.
          - It greedily picks K = 5 of the deployed top 20, discounting validation answers already covered.
          - **f3 dev:** E_fs gains +0.053 per question pooled over D (p = 0.005). At the primary D = 8000 it is **+0.048 (p = 0.085)**. random_freq gains about 0, and the reranking-only control is exactly 0.
          - **f4 v3:** E_fs gains +0.36 (p ≤ 0.03).
          - The truth oracle's best 5 of 20 is about 2.5× higher, but that headroom is question-specific.
          - **Implemented** as the opt-in `deployment_rule: answer_aware` (`29ff171`; documented in CLAUDE.md as the second sanctioned answer-informed path). The online rule reproduces the offline counterfactual **exactly**: 0 mismatches over 320 units at K = 5 and 19,200 questions at K = 20 (`results/answer_aware/online_check.csv`).
          - Using it in a confirmatory study is a user decision (decision 5 in the v2 draft).
      - **Junction-conditioned planting** (`98e7eac`, Agent A5, `junction: conditioned`). It cuts the residual confound by about 58% (p = 0.4 all-member shift −0.078 → −0.033 nats per transition). Start/end junctions remain.
        - **Next:** position weighting by morpheme fit, a design change to the uniform position rule.

## Next session, in priority order
1. **Confirmatory benchmark v2: built, registered (2026-11-29) and run (2026-11-30).** Its sealed pool is now spent. Benchmark v3 (236 sealed categories) is the next confirmatory pool.
   - *Done in v2 (above):* the larger category bank, sealed pools and burned-seed handling. The items below are the session-1 plan, kept for the record.
   - **A new test seed.** Declare the session-1 test split burned (done in `docs/hypotheses.md`).
   - **Redesigned f4:**
     - morphemes *replace* characters rather than being inserted;
     - member lengths are matched across doses;
     - near-duplicate exclusion is equalized across doses;
     - add a non-English base model, so there is a true null for "English-likeness";
     - add a planted-structure recovery metric.
   - **Universal-string criterion v2:**
     - count per category (k of categories, not of instances);
     - use a frequency-matched reference;
     - add a minimum-threshold floor;
     - require ≤ 5% false claims on null worlds *before* using it.
2. **The next confirmatory question: search beyond the prior.** Pre-register frequency-seeded evolution (with and without a surrogate) against frequency-weighted random search, using Exp-1b only to choose the budget. See the report's "Recommended next experiment". **Registered 2026-11-29** (user sign-off on all six decisions, as recommended): `docs/preregistration_v2.md`.
   - **Done 2026-11-30: supported on f3_mixed at K = 5, D = 8000.**
   - The f1_fuzzy secondary (same test categories, not independent) is borderline (Holm p = 0.045).
   - The gain is confined to K = 5, D = 8000. There is none at K = 5, D = 2000, and none detectable at K = 20, D = 8000. At K = 20, D = 2000 the method is clearly worse than the prior (−0.369, p = 1.6e-06, post hoc; audit M1).
   - **Open:** why search loses at small D and large K. Candidates: a narrower deployed pool than random search, and answer collisions. Does the K = 5, D = 8000 gain hold on v3?
3. **Adaptive deployment, done fairly.** Priors are tuned (`results/tuning/`). The validation-prior test has also run (`d741986`, Agent C3, dev only) and is **inconclusive**:
   - With the prior aligned to the deployed pool order (`empirical_mean: pool_rank`), tuned adaptive policies are +0.06 to +0.09 per question vs `fixed_ranking` at K = 5 on held-out replicates (best Holm p = 0.12).
   - The raw prior's losses at large K were an ordering artifact. Diversity reordering moves near-duplicates, so the raw prior and `fixed_ranking` disagree.
   - On **size-matched** pools, `random_pool` is only 0.12 below `fixed_ranking`, so the ranking carries little signal there. On **random** pools (larger test categories), `random_pool` is −0.28 (p = 0.002), and the rank-aligned tuned policies are within ±0.05 of `fixed_ranking` (all n.s.). Tuned *model-prior* Thompson remains −0.65 (Holm p = 0.0004; C2).
   - Remaining ideas:
     - Use longer deployment runs; there are 6 questions per test environment now.
     - Use richer online features than length and suffix, so per-environment matcher learning has something to work with.
     - Power any confirmatory H4 the way v2 is powered, with many discovery seeds.
4. **System ID → decisions (H5).**
   - Add misfit detection or tempering for misspecified matchers.
   - Model the probability that an unrevealed answer wins, using pool-size priors rather than the constant π_new.
   - Find decision levers with more headroom than deduplication, which was 1–3% of submissions. Examples: choosing string length or shape for the identified threshold, and stopping rules.
   - Revisit the composite acquisition `E[r] + β·σ + γ·EIG` (spec §8.3).
5. **Generative models (H6).** These come after item 2 shows search adds value.
   - A character GRU baseline, then a small transformer.
   - Compare character, byte and subword representations, measuring tokenizer length separately from character count (spec constraint 12).
6. **RL (§8.4).** Only if a sequential advantage over contextual bandits is plausible, i.e. after items 3–4.
7. **Real-game external validity (§11).**
   - Use only manual or authorized observations, through `scripts/ingest_manual.py`.
   - Freeze prediction manifests with `scripts/freeze_predictions.py`, and run frozen and prequential tracks.
   - **Never automate requests to the live game.**
8. **Real-category simulation: the Krillion archive** (built 2026-11-30, `environments/krillion_archive.py`).
   - **What it is.** Real prompts, answer lists and tier rewards from 138 archived dives, under a *hypothesized* matcher. Families: `krillion_fuzzy` and `krillion_mixed`. Split with `split_mode: temporal` (earlier dives for train, later dives for test).
   - **Why it matters.** It closes the largest known realism gap: real prompts can have tens of thousands of answers, while the OEWN categories have 10–400.
   - **What it cannot do.** It still guesses the matcher, has no game aliases, and cannot replace hand-played dives.
   - **Next.**
     - Re-run the confirmed v2 procedure (E_fs vs random_freq) on it, under a pre-registered time split.
     - Ask which matcher hypotheses make the real answer lists look like the hand-played observations, once those exist.
     - Keep any archive dives used for hand-played real tests out of the training period. For example, build lists on dives before `test_from` and play dives from on or after it.

## Exploratory results of 2026-11-29 (merged into `main` 2026-11-30, after the v2 run)
- **H4: drop.**
  - Rank-prior adaptive policies are about 0 vs `fixed_ranking` at K = 5 with 16 seeds, and an effect ≥ 0.05 is ruled out (`explore/h4-powered`).
  - The only lead is greedy_rank at K = 20, at +0.057. Any future H4 study should target it, labelled as post-hoc.
- **Universal criterion: no usable reference at C = 80 yet.**
  - The independent-corpus bigram is too strict, with detection 0.64–0.67. The unigram reference is too lax (nulls up to 0.115).
  - Keep C ≤ 40, or try a corpus of *unoptimised* accepted strings (`explore/universal-v5`).
- **Benchmark v3 sealed pool built:** 236 confirmatory and 157 dev categories (`explore/v3-benchmark`). The sealed-pool guards now cover v3 (`83fdce7`).
- **X1–X6** (code fixed at `640f08b` before any confirmatory data) ran once after `decision.md` (`fa2de61`, `results/v2_exploratory/`). Results are summarised in `docs/experiment_log.md`, 2026-11-30.

## Engineering debt (from the review; deferred deliberately)
- **Salt `question_id`.** It currently equals the WordNet synset id. Agent code cannot use it, because WordNet imports are banned, but salting removes the channel. This changes RNG draws, so it waits for benchmark v2.
- **Exclude near-duplicates against validation as well as train** (`against=("train", "val")`).
- **Run a masked-reward experiment variant** (`reward_reveal: random`) so the masked code paths are exercised outside unit tests.
- ~~Extend the determinism test to the adaptive regime with an ensemble model on f4.~~ Done (`248d737`).
- **Speed up HGB ensembles,** which are slow under multiprocessing, before using them at scale.
- **Harden the confirmatory analysis before v3** (audit `docs/review_v2_confirmatory.md`, m3 and m5):
  - verify all of each run's manifest anchors, not only config, episodes and environments;
  - recompute the config hash from `config.yaml`;
  - rehash the pools file and check the test categories against the sealed list, instead of trusting the manifest's self-report.
