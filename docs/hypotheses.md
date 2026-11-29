# Hypotheses and pre-registration

Every hypothesis is tested, not assumed. Negative results are reported as results. The
operationalizations below fix *what would count as evidence* before any test-split run.

## Operationalizations (session 1)

| ID | Hypothesis (spec §14) | Session-1 operationalization | Status |
|---|---|---|---|
| H1 | Successful strings occupy nonuniform regions of character space | Compare top-pool strings with length-matched uniform random strings: suffix/prefix n-gram enrichment (binomial test, Holm), CV-pattern distribution, edit-neighborhood density. Run the universal-claim test (below) with its false-claim rate on null worlds. | Exploratory |
| H2 | Evolution finds more transferable high-reward strings than random under equal budgets | **Primary endpoint**, below. Secondary: the same contrast at other K/D, families and generators. | **Pre-registered** |
| H3 | Learned reward models improve candidate selection in unseen contexts | Adaptive regime, same pool: model-prior policies vs. the empirical-prior ranking on held-out categories. | Exploratory (preliminary) |
| H4 | Adaptive exploration beats fixed rankings on query efficiency | Adaptive regime: greedy / ε-greedy / UCB / Thompson vs. `fixed_ranking`, at equal K per question. | Exploratory |
| H5 | System-ID information improves downstream decisions | Stretch (Exp-5): EIG-probe arm vs. no-probe and random-probe arms at equal total K, with the f1 falsification control. | Stretch / next |
| H6 | Char-level generators generalize better than subword-based | Not tested in session 1 (no generative model yet). | Deferred |
| H7 | Context conditioning helps in some families and hurts in others | Preliminary only: reward model `use_context=True` vs. `False`, per family. | Exploratory (preliminary) |
| H8 | Synthetic performance need not transfer to real systems | Untestable without real observations. Only the ingestion and frozen-manifest tooling is built. | Untestable now |

## Universal-string criterion (pre-registered)

A string is **universal** if both hold on validation environments:
- The lower bound of its 95% Wilson CI for cross-category acceptance rate exceeds the 95th
  percentile of the acceptance rate of length-matched uniform random strings.
- That percentile is computed on the same validation environments.

"No universal strings found" is a valid outcome. We report:
- the false-claim rate on null worlds: `f4_latent` with `p_shared = 0`, and `f1_strict`
- the detection rate as a function of `p_shared`

## Primary endpoint (FINAL; committed before any test-split run)

**What is compared**
- **Contrast:** Δ = mean `episode_score(evolution) − episode_score(random_uniform)`.
- **Metric:** `episode_score` is the sum of credited TRUE reward over the distinct canonical
  answers of one test question, taken from the truth table. It is never computed from revealed
  rewards.
- **Setting:** static-transfer regime, K = 5 submissions per question, discovery budget D = 2000.

**Families**, each tested separately:
- `f1_fuzzy`, from `configs/exp01_f1_fuzzy.yaml`
- `f4_latent` with `p_shared = 0.4`, from `configs/exp01_f4_latent.yaml`, variant `p_shared=0.4`

**Methods (frozen)**
- `evolution`: `{pop: 16, offspring: 32, immigrants: 0.25}`, with all other evolution params
  at their defaults (m = 4, rerank 20% of D on 8 val questions, pool 128).
- `random_uniform`: `random_search` with the uniform generator and the same m, rerank and pool
  settings.
- Both pools are deployed with `pool_diversity_radius = 1`. These choices come from validation
  pilots (`results/pilot/`, `docs/experiment_log.md`).

**Replication**
- **f1:** 6 category partitions × 30 test environments, with 5 discovery seeds.
- **f4:** 30 independent worlds × 10 test environments, with 3 discovery seeds.
- **Seeds:** `root_seed = 20261127` and `test_seed = 31415926`. The test seed was never used
  before this commit.
- **Near-duplicates:** test-split members within edit distance 1 of any train member are
  excluded from test environments.

**Test**
- Paired hierarchical cluster bootstrap with leaves = (partition or world, test env).
  Each leaf's value is averaged over its questions and discovery seeds.
- 2000 resamples, seed 20261127, via `scripts/analyze_exp01.py`.

**Multiplicity:** Holm correction across the two families.

**Decision rule**
- H2 is **supported** in a family if Holm-adjusted p < 0.05 and Δ > 0.
- It is **contradicted** if Holm-adjusted p < 0.05 and Δ < 0.
- Otherwise it is **inconclusive**.

**Secondary analyses (exploratory)**
- Every other (family, variant, D, K, method) contrast against `random_uniform` in Exp-1.
  Holm correction is applied across all of them together.
- All of Exp-2, Exp-3 and Exp-4.

**Config hashes at registration** (`ExperimentConfig.config_hash()`, which excludes `n_workers`):

| Config | Hash |
|---|---|
| exp01_f1_fuzzy | `34a208d6ad2af4231659b619e08c33109c5a6674819ff8b5aa036f419db0b536` |
| exp01_f1_strict | `715b09fd9f74f86d2e547e273a66d8220f0b76951339e17ecc28afa2a950bdf0` |
| exp01_f2_aliases | `22fd0c8b6e06c97549f07ca1aa0a9f4f5526da26451148689299c67a1aa8ecec` |
| exp01_f3_mixed | `140a0cea423b35c10085008fdc0ca76f46600a06b85841ee2af4b161bed775cc` |
| exp01_f3_misspec | `66ca014cb02eec3e2aa99c8161d1f245c1d9dde05ccb31a705a427a9f5bcbcc7` |
| exp01_f4_latent | `84104c4c61c09b5e095c57e6c983404dccf7dcb54f44e3071bc39a2e6bd063ae` |

## Post-registration status (added after Exp-1; see `docs/review_session1.md`)

- **The test split is burned for confirmatory use.** Test seed `31415926`, together with the category partitions derived from `root_seed 20261127`, has now been used:
  - by the confirmatory Exp-1
  - by exploratory Exp-2, 2b, 3, 4 and 5
  - by Exp-1b, which was designed after seeing Exp-1
  - by diagnostics

  The next confirmatory test needs a **new test seed and unseen categories** (a larger category bank, or a disjoint held-out category set), registered beforehand.
- **Deviations from the registered analysis**, all disclosed in the report:
  1. The primary decision uses the registered bootstrap rule, unchanged. Cluster-level robustness checks (t-test with df = clusters − 1, exact sign-flip) were added after the independent review: f1 has only 6 overlapping category partitions, so the bootstrap is anti-conservative there.
  2. **Secondary contrasts.**
     - Multiplicity control uses cluster-level t-test p-values in place of bootstrap p-values, which cannot resolve below 0.001.
     - A second, post-hoc Holm family against `random_freq` (the strongest observed baseline) was added after seeing Exp-1.
     - `fixed_known` contrasts at K > 3 were removed, because those comparisons are not equal-budget.
  3. **Universal-string criterion.** The implementation uses one-sided Clopper–Pearson with Bonferroni across strings, not the Wilson bound stated above. It failed its null controls and is not used for claims.
  4. **Exp-4 was rerun in a single pass with all discovery seeds.** The universal-string criterion was additionally applied on held-out test categories, because validation categories had been used for reranking.

## Post-session exploratory follow-ups (dev pool or validation only; no test split used)

These are exploratory. None of them changes a session-1 decision.

- **H4** (adaptive vs fixed ranking).
  - With tuned priors (`results/tuning/`), the Thompson and UCB artifacts disappear. With a validation prior aligned to the deployed pool order (`results/h4_valprior/`), tuned adaptive policies are +0.06 to +0.09 per question at K = 5 on held-out size-matched dev replicates, with best Holm p = 0.12. On random pools they are within ±0.05, all n.s.
  - Status: **inconclusive**. Not contradicted.
- **Universal-string criterion.**
  - v2 (`results/universal_v2/`) passes null calibration but has little power at session-1 sizes.
  - With the unigram reference it meets both targets only at C = 40 untouched categories (`results/universal_v2_power/`, `results/universal_v3_reference/`). A bigram reference fitted to the tested strings loses detection.
  - Not yet usable for confirmatory claims beyond that configuration.
- **H1** (planted-structure discovery), on f4 v3 with English-like morphemes.
  - Discovered pools are strongly enriched for planted morphemes relative to a same-bank chance control and to random_freq (`results/pilot_v2_secondary/f4_v3_dose_containment.csv`).
  - Enrichment does not raise held-out reward. That is consistent with hits colliding on the same answers, but answer-aware recovery does not depend on the dose.
  - Status: **structure is found but not converted into reward.** This is synthetic evidence only.
- **H2-successor** (search vs frequency prior). The registered confirmatory design (signed off 2026-11-29), with power and analysis code, is in `docs/preregistration_v2.md`. It is **not registered**.
