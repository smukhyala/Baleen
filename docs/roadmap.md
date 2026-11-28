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

## Next session, in priority order
1. **Confirmatory benchmark v2: build first, then pre-register.**
   - **A larger category bank** (for example a deeper WordNet traversal, or a second licensed source). Hold out a disjoint set of categories that no pilot, development run or test has touched, for ≥ 20 disjoint test partitions.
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
2. **The next confirmatory question: search beyond the prior.** Pre-register frequency-seeded evolution (with and without a surrogate) against frequency-weighted random search, using Exp-1b only to choose the budget. See the report's "Recommended next experiment".
3. **Adaptive deployment, done fairly.**
   - Fit reward models on train + validation (Exp-2b already does this).
   - Tune bandit priors on validation pilots.
   - Use longer deployment runs, since about 9 questions is short.
   - Add a train-only ranking arm.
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

## Engineering debt (from the review; deferred deliberately)
- **Salt `question_id`.** It currently equals the WordNet synset id. Agent code cannot use it, because WordNet imports are banned, but salting removes the channel. This changes RNG draws, so it waits for benchmark v2.
- **Exclude near-duplicates against validation as well as train** (`against=("train", "val")`).
- **Run a masked-reward experiment variant** (`reward_reveal: random`) so the masked code paths are exercised outside unit tests.
- ~~Extend the determinism test to the adaptive regime with an ensemble model on f4.~~ Done (`248d737`).
- **Speed up HGB ensembles,** which are slow under multiprocessing, before using them at scale.
