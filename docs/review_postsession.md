# Independent review: post-session work and the draft v2 pre-registration

Reviewer: Agent E2, read-only, 2026-11-27. Scope: commits `87e1344..HEAD` (49 commits, HEAD `778be7a`),
centred on `docs/preregistration_v2_draft.md`. All probes were run outside the repo, with outputs in
the session scratchpad. No repo file other than this one was written.

Severity scale:
- **blocker**: must be fixed before the user signs and the draft is registered;
- **major**: a wrong number, a missing safeguard, or a claim that should change before registration;
- **minor**: wording, stale text, or a small code issue;
- **note**: for the record, no action required.

## Summary of the verdict

The core design is sound. It has a single primary contrast, a partition-level t-test, all 228 sealed
categories used once in disjoint slices, and pre-written analysis code. Almost every number in the
draft matches its source. No run or analysis built environments that any method queried on
confirmatory categories, and none scored strings on them (section 3).

Before sign-off, however, three things are missing or broken:
- a verifiable seed procedure;
- rules for failed, incomplete or repeated runs;
- an analysis-code completeness check that actually refuses incomplete runs.

Further issues should be corrected at the same time:
- the power model uses a within-seed variance measured at 30 test environments, while the design
  uses 10;
- "hashes are verified on load" is false on the confirmatory code path;
- the claims that the sealed pool was "never touched" are too absolute. A diagnostic and two unit
  tests read confirmatory member strings;
- the Holm family size depends on an optional command-line flag;
- nothing ties the analysed run to the registered commit and config hash.

---

## 1. Numbers in `docs/preregistration_v2_draft.md`

These were verified against their sources (CSV/JSON row-level, or recomputed from `episodes.csv`):
- **Lexicon and pools:** 439 categories, sha256 `d73122c3…`, pools 211/228.
- **Pool sizes:** 22.1 vs 22.2 members; dev mean 51.5 (`results/pilot_v2/pools/pool_sizes.csv`).
- **First pilot:** +0.564, p = 0.006, recomputed from `results/pilot_v2/run/episodes.csv` because
  no summary CSV is committed.
- **Replicates:** the whole replicate table, the K = 20 values and the D = 2000 values.
- **Variance:** the per-seed effects, the variance levers, and the 7,680-row reproduction.
- **Power:** the within-seed variance 0.424, the pooled planning effect 0.158, and every cell of
  `design_power.csv`.
- **Secondary families:** the f1 and f4 values; the f4 mechanism values; −3.04/−2.63/−2.64.
- **Rehearsal:** primary and guard values, Holm p values, 16/16 partitions positive, 883 s.
- **Radius:** every value in `radius_contrasts.csv`.
- **Universal:** v3 unigram detection 0.933/0.833 at C = 40.
- **Answer-aware:** +0.053 / −0.001.
- **Manifests:** all 27 runner manifests under `results/pilot_v2*` are clean, with 0 validation
  errors.

### 1.1 [major] The power model's variance input comes from 30 test environments; the design uses 10
- **Where:** `scripts/pilot_v2.py:397-406` (`design`), `:462-463` (`rehearsal`); draft lines 116,
  123-130, 162-163, 203-204.
- **Evidence:** `design()` measures the within-partition seed variance on the whole
  `size_matched_r0_wide` run, which has 30 test environments per partition. The proposed design (and
  the rehearsal) has `n_envs.test: 10`. Recomputed on the first 10 environments of the same run
  (K = 5, D = 8000), the variance is **0.548**, against 0.424.

  | Quantity, 38 × 6, 16 seeds | Draft (30-env variance) | Corrected (10-env variance) |
  |---|---|---|
  | Predicted SD, floor 0 / floor 0.10 | 0.163 / 0.191 | 0.185 / 0.210 |
  | Power at Δ = 0.15, floor 0.10 | 0.997 | 0.990 |
  | Power at Δ = 0.10, floor 0.10 | 0.88 | 0.81 |
  | Co-primary (α = 0.025) at Δ = 0.15 / 0.10 | 0.99 / 0.81 | 0.977 / 0.72 |
  | 38 × 6, 8 seeds, at Δ = 0.15 / 0.10 | 0.95 / 0.67 | 0.90 / 0.57 |

  The rehearsal's observed SD of 0.177 now falls slightly *below* the corrected band, not inside it.
- **Impact:** the Δ = 0.15 conclusion survives. The Δ = 0.10 and co-primary numbers that the user is
  asked to decide on are optimistic.
- **Fix:** in `design()`, filter `env_index < 10` (or pass the design's `n_envs.test`) before
  computing `within`. Regenerate `design_power.csv` and `design_power_inputs.json`, and update draft
  lines 116, 127-130, 162-163 and 203-204.

### 1.2 [major] The universal-string option (decision 4) quotes oracle power only
- **Where:** draft lines 208-216; `docs/roadmap.md:47-49`.
- **Evidence:** `results/universal_v2_power/found_summary.csv`, at C = 40, using the strings that
  were actually discovered (not the planted oracle):
  - planted-world claim rates are 0.25 and 0.10 for E_fs (m = 5 and 20), and 0.15 and 0.05 for
    random_freq (n = 20 replicates each; Wilson upper bounds 0.24-0.47);
  - all `meets_target = false`.

  The null claim is also weaker than stated:
  - "Every null ≤ 0.05" holds for point estimates only. For example, 1/20 has a Wilson upper bound
    of 0.236.
  - The power curve itself shows false claims rising with C (8 of 60 worlds at C = 80;
    `docs/roadmap.md:46`). That means the reference is miscalibrated, and C = 40 passes mainly
    because there is less power to see the miscalibration.
  - All of the evidence is from synthetic f4, while the primary family is f3.
- **Fix:** if the option stays, present the found-string power (about 0.05-0.25) and the Wilson
  intervals next to the oracle figures. State that the null calibration degrades with C. Recommend
  not registering it in v2, or registering it as explicitly exploratory. If it is registered, also
  specify:
  - which m strings are tested (frozen from which dev-only runs, before registration);
  - that the 40 categories are a seeded subset of the 228 that the primary also uses;
  - that the result is therefore not independent of the primary.

### 1.3 [minor] The seed-0 explanation is false beyond the first pilot
- **Where:** draft line 119.
- **Evidence:** per-seed E_fs − random_freq at K = 5, D = 8000. The first number is seed 0, the
  second seed 1:

  | Run | Seed 0 | Seed 1 |
  |---|---|---|
  | first pilot | 0.944 | 0.183 |
  | sm_r0 | 0.306 | 0.301 |
  | sm_r1 | 0.285 | 0.100 |
  | sm_r2 | 0.029 | 0.320 |
  | random_r0 | −0.009 | 0.169 |
  | random_r1 | 0.048 | 0.360 |
  | random_r2 | 0.357 | 0.459 |

  In the rehearsal, seed 0 gives 0.113, below the 16-seed mean of 0.273. Discovery RNGs are keyed by
  `root_seed` (`runner.py:410`), so seed 0 is a fresh draw in every pilot. I also checked that there
  is no stream correlation across partitions: E_fs seed-0 pools share on average 0.008 strings
  between partitions.
- **Fix:** say "the first pilot's seed 0 (+0.94) explains much of its optimism".

### 1.4 [minor] The rehearsal is less "out of sample" than stated
- **Where:** draft lines 162-163, 172-173.
- **Evidence:**
  - `configs/pilot_v2/rehearsal_16seeds.yaml` uses exactly `results/pilot_v2/pools/size_matched_r2.json`,
    replicate r2's pseudo-pool. It does not merely overlap it.
  - The three size-matched pseudo-pools share 63-68 of 96 test categories pairwise, and 47 are
    common to all three.
  - A single SD estimate from 16 clusters (0.177) has a χ² 95% CI of about [0.13, 0.28]. That
    interval contains the conservative 0.257 and the K = 20 SD of 0.277.
- **Fix:** say "uses r2's pseudo-pool with new seeds", and "consistent with the power model (the
  test is weak: 95% CI for the SD 0.13-0.28)". Give the 63-68/96 overlap in the Limitations.

### 1.5 [minor] The pilot training distribution differs from the confirmatory one
- **Where:** draft lines 94-96 ("so that its pseudo-test categories match the real test
  difficulty").
- **Evidence:** in `pool_sizes.csv`, the size-matched pilots train/validate on 115 dev categories
  with a mean of **76.0** members. The confirmatory run trains on all 211 dev categories, with a mean
  of **51.5**. The pilots therefore matched the test side but not the training side.
- **Fix:** add this to Limitations. It is a reason the planning effect may not transfer, and an
  extra argument for planning on 0.15 rather than 0.27.

### 1.6 [minor] The compute estimate is low
- **Where:** draft lines 87-88.
- **Evidence:** the rehearsal ran 2,560 units in 883 s on 6 workers (0.345 s per unit). 6,080 units
  then take about 35 min, not 25-30. The 0.25 s per unit rate comes from the 2-seed replicates.
- **Fix:** quote about 35 min, plus the f1 run.

### 1.7 [minor] The answer-aware gain pools both budgets
- **Where:** draft line 218.
- **Evidence:** the +0.05 pools D = 2000 and D = 8000. At the primary D = 8000, E_fs gains +0.048
  (p = 0.085) and random_freq +0.010, so the contrast would widen by about +0.04 and not
  significantly.
- **Fix:** quote the D = 8000 values.

### 1.8 [minor] Statements with no source or partial scope
- Line 146, "so is the duplicate ratio": there is no such column in `f4_dose_mechanism.csv`. The
  implied distinct/accepted ratio moves 0.79 → 0.77 (E_fs) and 0.92 → 0.89 (random_freq). Add the
  column or drop the clause.
- Line 133, "None is negative": this is true for size-matched pools only. The random-pool K = 20
  values are −0.49, −0.18 and −0.13. State the scope; this matters for the guard.
- Line 56, "≈ 0 or negative at D = 2000": the pilots show +0.174, +0.005 and +0.047, with +0.039 in
  the rehearsal. Say "small and unstable".
- Line 180, the claim that ngram deferral "does not raise it at K = 5": it omits that shared-3-gram
  deferral moved the f3 K = 20 gap by +0.32 (p = 0.045). Report both K.
- Lines 78-82, the burned-seed list: it is incomplete. See finding 2.1.

---

## 2. Design validity

### 2.1 [blocker] There is no seed procedure, and the root seed can be previewed on dev
- **Where:** draft lines 78-82; `docs/preregistration_v2_configs/*.template` lines 7-8;
  `src/baleen/evaluation/config.py:150` (the only seed check is `test_seed != root_seed`).
- **Evidence:**
  - The draft says only "a new root_seed and test_seed, chosen at registration".
  - Train/val splits and every discovery stream depend only on `root_seed` and the **dev** pool
    (`runner.py:188, 198, 410, 414`).
  - Anyone could therefore run the full confirmatory discovery phase on dev for several candidate
    root seeds, inspect validation performance, and pick a favourable one, all without touching the
    sealed pool.
  - The list of seeds that must never be used is also incomplete. It omits:
    - the universal studies: 5772156/7, 6180339/40, 1414213, 2236067/8, 1732050/1, 2645751;
    - f4_v3_check: 880341/2;
    - tuning: 27182818;
    - the pilot pool-carving seeds 424242/3;
    - `scripts/pilot.py`: 555;
    - a config with root 1 / test 1001.
  - No code rejects reused seeds.
- **Fix:**
  - Register a deterministic, non-choosable rule. For example:
    `root_seed, test_seed = derive_seed(int(sha256(<registration commit's preregistration_v2.md
    with the seed fields reading "derived">)[:8], 16), "root"/"test")`, or a public randomness-beacon
    value at a stated time after the registration commit.
  - Commit a `data/burned_seeds.txt` that lists every seed used so far.
  - Add a config validator or test that rejects any seed on the list.

### 2.2 [blocker] There are no rules for failed, incomplete, repeated or deviating runs
- **Where:** the draft has no section on these; `scripts/analyze_confirm_v2.py:29-37`.
- **Evidence:** the draft never says what happens if:
  - the run crashes. The runner fails closed: any unit exception aborts the whole run
    (`runner.py:998-1000`).
  - the manifest is dirty or reports validation errors. The script refuses it, but the draft
    gives no next step.
  - a bug is found after the run starts.
  - the run is executed more than once.
  - a test category loses all its members to near-duplicate exclusion.
    `families.py:239-250` then produces a zero-answer question, scored 0 for both arms, which
    silently dilutes Δ. The pool manifest reports 453 confirmatory surfaces within edit 1 of v1
    members, and v1 sits in dev.
  - the f1 secondary run fails while f3 succeeds.

  There is also no code-freeze statement: the run's git SHA and config hash are not tied to the
  registration commit.
- **Fix:** add a "Run protocol and deviations" section that states:
  1. The confirmatory runs execute exactly once, from a clean checkout at the registration commit
     (or a named descendant that changes no `src/`, `configs/` or `scripts/`), with the registered
     config hashes.
  2. On a crash or validation error, the identical config is rerun from scratch. Every attempt is
     reported. Because outputs are deterministic, a successful rerun must be byte-identical to any
     partial output.
  3. Any code change after registration is a dated, documented amendment made before any analysis
     output is read.
  4. Zero-answer test questions are kept as observed. Their count is reported from
     `n_excluded_by_category`, which the analysis outputs.
  5. If the f1 run cannot be completed, the Holm family still has five members, with p = 1 for the
     missing one.
  6. All secondaries are reported regardless of outcome.

### 2.3 [major] State the estimand; under it, the independence assumption is acceptable
- **Where:** draft lines 184-188; `src/baleen/data/splits.py:269-270` (docstring "i.e. independent
  clusters").
- **Evidence:** conditional on the fixed dev pool and lexicon, each partition's inputs are drawn
  separately:
  - its train/val split (`derive_seed(root, "split", …, partition)`);
  - its discovery streams (keyed by partition);
  - its test environments (keyed by `test_seed` and partition);
  - its test slice, which is a without-replacement draw from the sealed pool. That makes the slices
    exchangeable and weakly negatively correlated, which is conservative.

  The partition means are therefore exchangeable and essentially independent *given the dev pool*.
  The shared dev pool does not make the t-test optimistic for that estimand. It limits the claim's
  scope: the result is "with discovery trained on this dev pool". The current Limitations text
  implies an unquantified optimism instead.
- **Fix:** add an "Estimand" paragraph: "the mean, over the 228 sealed categories and over random
  train/val splits of the fixed 211-category dev pool, of the per-question episode-score difference".
  Reword Limitations so the shared dev pool is a scope restriction, not a violated assumption. Fix
  the `splits.py` docstring.

### 2.4 [note] Other design parameters
- **38 × 6 × 16, α = 0.05, t-test on partition means.** These are justified by the pilots:
  - the between-partition component is about 0, so more clusters and more seeds beat more
    categories per cluster;
  - each partition mean averages 960 question-episodes, so normality is fine;
  - 38 clusters with df 37 is comfortable.
- **Planning effect 0.15.** This is defensible. It sits below the pooled pilot estimate of 0.158
  and far below the rehearsal's 0.273. Given 1.5, 0.10 should also be reported as the smallest
  effect of interest. For scale, the rehearsal's random_freq scores 1.04 per question at K = 5,
  D = 8000, so 0.15 is about 14% of it and 0.10 about 10%.
- **The guard has little power.** The K = 20 SD is 0.277 at 16 seeds, so it can flag only large
  negative effects. Say so.
- **No reserve categories.** Using all 228 sealed categories leaves none for a later confirmatory
  replication. That is a conscious trade, and the user should know it.
- **Common random numbers across arms.** The discovery RNG has no method component
  (`runner.py:410, 414`), so arms share streams within (partition, budget, seed). This is fine and
  helps pairing. Mention it in the methods.

### 2.5 [minor] Secondary status is ambiguous
- **Where:** draft line 52, "Holm-corrected as one family; exploratory status otherwise".
- **Fix:** state whether a Holm-significant secondary counts as a confirmatory finding at
  α_FWER = 0.05 (it should), and that everything else is exploratory.

---

## 3. Sealed-pool integrity

### 3.1 Verified: no run or analysis used confirmatory categories
- `data/lexicons/` changed only in `2c37f03` and `4c6ccbb`. The current hashes match
  `v2_pools.manifest.json`: pools file `d1292757…`, confirmatory list `d9b5ed5a…`, lexicon
  `d73122c3…`.
- All 7 pseudo-pool files under `results/pilot_v2/pools/` are subsets of dev, with 0 confirmatory
  ids.
- Every pooled config in `configs/` uses `category_pool: dev`. The universal v2/v3 scripts use
  `NAT_POOLS = results/pilot_v2/pools/size_matched_r0.json`, a dev-only pool.
- A regex scan of every text file in `results/`, `configs/`, `scripts/`, `src/`, `tests/` and
  `docs/` finds 211 distinct `oewn-` ids, exactly the dev pool, and **0 confirmatory ids**.
- A scan of 54 `splits.json` and 61 parquet files, for both raw and salted question ids, finds
  0 hits. A positive control on `size_matched_r2` recovers all 211 salted dev ids, so the scan would
  have caught a hit.

### 3.2 [major] The sealing claims are too absolute: two undisclosed touches of confirmatory members
Neither touch can bias the confirmatory result. Both contradict "the sealed pool was never touched"
(line 90) and need to be disclosed next to "has never been queried" (line 7). Both lines would be
registered.

- **(a) `scripts/f4_dose_diagnostic.py:33, 48-68`.** `fit_bigram()` reads **every** member of
  `oewn_categories_v2.jsonl`, including the 5,052 confirmatory members (32% of the corpus), to fit
  the English letter-bigram. That fit produces the −3.04/−2.63/−2.64 figures cited at draft lines
  152-153. It is aggregate letter statistics in a diagnostic of a synthetic environment, and it
  feeds no agent or design choice. It is still a read of sealed member strings that the draft does
  not disclose.
- **(b) `tests/environments/test_benchmark_v2.py:225-244` and `:261-290`.** These tests build
  environments on real confirmatory categories (`pools["confirmatory"][:3]` and `[:5]`, in f1/f3
  families). They read `_answer_pool` and `_hidden_spec` on every `make test`. Nothing is
  submitted, scored or saved, so "never queried" survives in a narrow sense, but "never touched"
  does not.
- **Fix:**
  - Refit (a) on `load_pooled_lexicon("dev")` (as `f4_v3_check` already does), rerun it and update
    lines 152-153.
  - Switch (b) to dev ids, or to a synthetic pools file.
  - Change lines 7 and 90 to an exact disclosure: "no environment built from confirmatory
    categories was ever queried by any method. Confirmatory member strings were read only by
    (i) the pool builder, (ii) unit tests of pool filtering, and (iii) [if not refitted] the f4
    bigram diagnostic. Confirmatory member *counts* were read by `size_matched`."

### 3.3 [note] Reading member counts is acceptable, but describe it exactly
- `scripts/pilot_v2.py:61-66, 79-103` loads every member in order to take `len`. It then uses the
  228 counts through quantiles to size-match the pseudo-test pools. Reading the counts is
  acceptable:
  - they are outcome-free;
  - they were already summarised in the sealed manifest (`n_members_confirmatory` = 5,052);
  - all 228 categories are used, so the counts cannot drive any selection of categories.
- Line 95 should say "the confirmatory pool's member-count **distribution** (quantiles)".
- The builder's `confirmatory_near_v1` statistics (142 categories, 453 surfaces within edit 1 of
  v1) also read member strings at sealing time. That is legitimate, but worth one line.

### 3.4 [minor] No dev/confirmatory disjointness guard on the run path
- **Where:** `src/baleen/data/splits.py:294-298` (`assignment[cid] = "test"` after copying the dev assignment).
- **Evidence:** `pooled_category_split` overwrites a dev train/val assignment with `"test"` when an
  id is in both pools. The disjointness check exists only in `load_category_pools`, which the run
  path never calls (see 5.1). The real file is disjoint (211 + 228 = 439), so there is no current
  impact.
- **Fix:** raise if `set(dev) & set(confirmatory)`.

---

## 4. The pre-registered analysis code

### 4.1 [blocker] Incomplete runs pass silently
- **Where:** `src/baleen/evaluation/confirmatory.py:100-127`; `src/baleen/evaluation/stats.py:40-44`.
- **Evidence:** `contrast_leaves` raises only if an arm is absent from a leaf that exists. My probe
  (`/private/tmp/claude-501/-Users-sanjay-projects-ProjOTW-Baleen/13017fdc-b840-4d82-8b3c-d0e93593fce6/scratchpad/e2/incomplete_probe.py`, built on the test file's `_episodes` helper) produced a
  decision with no error in each of these cases:
  - **(a)** a whole partition missing: the analysis ran on 9 clusters.
  - **(b)** one arm missing one discovery seed in one partition.
  - **(c)** one arm missing a question.
  - **(d)** a NaN `episode_score` in one row. `_leaf_frame` turns NaN into null and *drops the
    whole leaf*.
  - **(e)** a null score, which `mean()` ignores.
  - **(f)** duplicated rows, for example from an appended rerun.

  The draft relies on "refusal of incomplete runs", and the decision would still print. In practice,
  the runner aborts on unit exceptions, so this mainly guards against manual concatenation or edits.
  It is the registered code, though, and must be right before it is frozen.
- **Fix:** before any contrast, check the full grid against the config:
  - exactly `partitions` × `n_envs.test` × arms × `seeds` × questions × |D| × |K| rows;
  - one row per key;
  - no null or NaN `episode_score`;
  - a single variant, regime and policy;
  - partitions `0..partitions-1`.

  Raise on any deviation. Add tests for (a)-(f).

### 4.2 [major] The Holm family size is an analyst choice
- **Where:** `scripts/analyze_confirm_v2.py:60, 67-73`; `confirmatory.py:157-160`.
- **Evidence:** the f1_fuzzy secondary (draft line 57) joins the family only when `--extra` is
  passed. Running without it gives a 4-member family with smaller Holm adjustments, and nothing
  records that f1 was registered.
- **Fix:** for a non-rehearsal run, require exactly the registered extra family. For example, read
  the f1 run path from the registered config, or refuse if `--extra f1_fuzzy=` is absent. Write the
  family size to `decision.md`. Also check that the extra run uses the same `category_pools` and a
  different `test_seed`.

### 4.3 [major] No check ties the analysed run to the registration
- **Where:** `scripts/analyze_confirm_v2.py:29-37, 64-66`.
- **Evidence:** the script checks `dirty` and validation errors only. It never checks the following:
  - that `manifest.git.sha` is the registration commit or an allowed descendant;
  - that `manifest.config_hash` equals the registered hash;
  - that `category_pools` is `data/lexicons/v2_pools.json`.

  Any run whose name does not start with `pilot_` is labelled **CONFIRMATORY**, including dev-only
  analyses such as h4 or universal runs, should someone point the script at them.
- **Fix:** pin the registered config hash(es) and commit in `confirmatory.py` constants at
  registration and refuse on a mismatch. Label a run CONFIRMATORY only when its pools file is the
  sealed one and the hash matches. Otherwise label it "NOT CONFIRMATORY".

### 4.4 [minor] Analysis code that is correct, and small issues

Verified correct against the draft:
- the contrast weights (main effects ±0.5, interaction ±1; `confirmatory.py:59-62`);
- the two-sided t-test with df = k − 1;
- the decision rule;
- the guard, which triggers only on p < 0.05 with mean < 0;
- Holm applied only to secondaries, so the primary is never adjusted;
- the dirty and validation refusals;
- the analysis seed, which equals `test_seed`;
- order invariance;
- leaf → partition averaging, equal-weighted when balanced.

Small issues:
- The sign-flip test for k > 16 uses `np.random.default_rng(seed)` (`stats.py:240`), not
  `baleen.core.seeding`, which breaks the project convention.
- No test covers the refusal paths of `analyze_confirm_v2.py`.
- `tests/evaluation/test_confirmatory.py:37` uses `isinstance`, which the project conventions
  discourage.
- The usage string at `scripts/pilot_v2.py:473` omits `design` and `rehearsal`.

---

## 5. Splits and seeds

### 5.1 [major] "Its hashes are verified on load" is false on the confirmatory path
- **Where:** draft line 66; `src/baleen/evaluation/runner.py:172`;
  `src/baleen/environments/families.py:327-329`; `src/baleen/evaluation/config.py:187-199`.
- **Evidence:**
  - The templates set `category_pool: all`, so the family loads the full lexicon through
    `load_natural_lexicon` without the pool check.
  - `_pooled_split` reads `cfg.category_pools` with a bare `json.loads`.
  - The hash, lexicon-sha and dev∩confirmatory checks live only in
    `lexicon.load_category_pools` (`lexicon.py:400-421`), which this path never calls.
  - `config_hash` hashes the pools *path*, not its contents.
  - An edited pool file would be caught only by the manifest's git dirty flag, or by git history if
    the edit were committed.
- **Fix:** in `_pooled_split`, load the pools through `load_category_pools(cfg.category_pools)`
  when the path is the sealed file. Otherwise, at least verify the stored `*_sha256` fields and
  disjointness for every pools file. Record the pools-file sha256 in the manifest. Until then, delete
  the claim from line 66.

### 5.2 Verified
- **Leakage between dev and confirmatory:**
  - The pools are member-disjoint and id-disjoint by construction (211 + 228 = 439; v1-sharing
    categories are burned to dev).
  - Train/val come only from dev (`splits.py:277-282`).
  - Test members within edit 1 of any train/val member are excluded from test environments
    (`runner.py:213-217`, `families.py:224-243`).
  - Environments use only their own categories' members (`families.py:235-262`), so confirmatory
    members never enter train or val environments.
- **Overlap between partitions:** test slices never overlap. One permutation, keyed by
  (`test_seed`, "test_slices", variant), is shared by all partitions, and each partition takes
  consecutive blocks (`splits.py:283-292`). This is pinned at runner level by
  `tests/evaluation/test_runner.py:396` and for the exact 38 × 6 fit by
  `tests/data/test_splits.py:209` (synthetic pools only).
- **Streams:** splits and train/val instances branch from `root_seed`; test slices, test instances
  and episodes branch from `test_seed`.
- **`seed_scope: partition`:**
  - It replaces only the variant component of each key with a constant. Partition, budget, seed and
    env stay in the keys, so it cannot correlate partitions or leak across splits.
  - Its only effect is to pair variants. That is intended for f4 doses and absent from the
    confirmatory templates, which use the default `variant` scope with a single variant.
  - Caveat (note): when variants change the universe, as some f4 dose params do, a "paired" split
    may still differ.

### 5.3 [note] Template differences from the rehearsal
- The templates use `category_pool: all` with the sealed pools, while the rehearsal used
  `category_pool: dev` with a pseudo-pool file. The rehearsal therefore did not exercise the exact
  confirmatory loading path, which is where 5.1 lives.
- After 5.1 is fixed, a cheap check would help: build the 38 splits for the registered config and
  compare the split sha256s, without constructing environments or reading members.

---

## 6. Spec §2 constraints in the new code

### 6.1 Verified
`.venv/bin/python -m pytest tests/test_firewall.py tests/test_taint.py` gives **20 passed**.
`tests/evaluation/test_confirmatory.py` and `tests/data/test_splits.py` give 22 passed.

- **`scripts/answer_aware_selection.py`.**
  - It uses only the opaque `answer_id` of *validation* rerank rows (`access.py:363` exposes only
    that) to choose among already-discovered pool strings. It never reads `answer_text` and never
    generates a string.
  - It reads test truth only to evaluate.
  - It is offline analysis on dev-only runs, documented in CLAUDE.md. It is consistent with
    spec §2.1-2.4.
- **`empirical_mean` policy:** uses pool statistics only.
- **f4 `morpheme_source`:** the bigram source is a wordfreq English list on the environment side,
  so agents never see it.
- **`ENGLISH_LETTER_FREQ`** (freq_weighted): hardcoded from published English letter frequencies,
  not fitted on any lexicon.
- **Universal criterion v2/v3** (`src/baleen/analysis/structure.py`): pure statistics on
  feedback.
- **`pool_diversity_ngram`:** input strings only.

### 6.2 [minor] The taint test does not cover the primary arm or the new policy
- **Where:** `tests/test_taint.py:64-87`.
- **Evidence:**
  - `DISCOVERY_SPECS` has no `evolution` with `init_generator: freq_weighted`, the generator that
    E_fu and E_fs, the primary arm, use.
  - `POLICY_SPECS` has no `empirical_mean` (`pool_rank`) and none of the post-session policies.
  - The reviewer's scratch taint tests on these specs passed 7/7, so there is no current leak, but
    the guarantee is not pinned.
- **Fix:** add the E_fs spec (`init_generator: freq_weighted` + `surrogate: logreg`) and
  `empirical_mean` to the two dicts.

### 6.3 [note] Firewall scope and masked rewards
- **Firewall scope:** `tests/test_firewall.py:13, 140` scans only `src/baleen`. The universal
  scripts call `_resolve` and read hidden morphemes as a labelled evaluator-side oracle
  (`universal_v2_power.py:320, 487`; `universal_v3_reference.py:271, 419`). That is legitimate but
  enforced by convention only. Consider a `scripts/` allow-list in the firewall test.
- **Masked rewards:** `scripts/answer_aware_selection.py:135, 142` imputes a masked (`None`) reward
  as 0, against the CLAUDE.md rule. There is no current impact (0 nulls in 227,840 rerank rows).
  Skip `None` instead.
- **Decision 4:** if it is adopted, the tested strings must come from discovery output, never from
  the oracle morphemes (see 1.2).

---

## 7. Claims in roadmap, hypotheses and experiment log

- **[minor]** `docs/hypotheses.md:118`, `docs/experiment_log.md:105`, `docs/roadmap.md:63`: the
  statement that reward does not rise *because* hits collide is too strong.
  - Evidence: answer-aware recovery is the same at p = 0 and p = 0.4 (+0.357 vs +0.361,
    `f4_v3_dose_summary.csv`), so the collision loss does not depend on the dose.
  - Fix: say "consistent with".
- **[minor]** `docs/roadmap.md:96`, `docs/hypotheses.md:110` (H4 validation prior): these quote the
  size-matched scope only.
  - On random pools, `random_pool` is −0.28 vs `fixed_ranking` (p = 0.002), so "the ranking carries
    little signal" does not hold there.
  - Tuned model-prior Thompson is still −0.65 vs `fixed_ranking` (Holm p = 0.0004).
  - Fix: state the scope and add the random-pool rows.
- **[minor]** `docs/roadmap.md:69`, `docs/experiment_log.md:106`: "cannot fix" and "add nothing"
  are too strong.
  - Shared-3-gram deferral moved the f3 K = 20 gap by +0.32 (p = 0.045) and the f4 gap by −0.31
    (p = 0.008).
  - Fix: "the heuristics tried did not reliably help".
- **[minor]** `docs/roadmap.md:47` vs `:49`: line 47 says "only C = 40 with m = 20"; line 49 and the
  draft say m = 20 (or 5). Make them consistent.
- **[note]** `docs/experiment_log.md:107`: "about +5% for evolution arms" holds for E_fs (4.7%) and
  E_us (4.6%). E_uu is 3.9%, and E_fu is 2.5% (p = 0.10).
- **[note]** Stale text that later entries supersede:
  - `docs/roadmap.md:42` (the 25 × 9 design "awaits sign-off");
  - `docs/roadmap.md:79`;
  - `docs/experiment_log.md:95`.
- **[note]** `docs/roadmap.md:44`: null calibration in `val_unreranked` mode passes trivially,
  because a claim was possible in only 0-7.5% of runs.
- Verified: roadmap containment (34.8%, 1.5%, +0.24, p = 8.5e-7), 0.83 → 0.78, bigram 0.05/0.53,
  182,400 questions, and H4 +0.06-0.09 (Holm p = 0.12).

---

## Finding counts

| Severity | Count | Findings |
|---|---|---|
| blocker | 3 | 2.1, 2.2, 4.1 |
| major | 7 | 1.1, 1.2, 2.3, 3.2, 4.2, 4.3, 5.1 |
| minor | 14 | 1.3-1.8, 2.5, 3.4, 4.4, 6.2, and four in section 7 |
| note | 7 | 2.4, 3.3, 5.3, 6.3, and three in section 7 |

## Verdict

**Not yet ready for sign-off. It will be ready once the three blockers are fixed and the majors are
addressed.** None of the issues invalidates the design.

**What holds up:**
- the primary contrast, the unit of analysis, the test and the decision rule;
- the 38 × 6 × 16 size;
- the 0.15 planning effect;
- the dev/confirmatory separation.

**Power after correction.** With the 10-environment variance (1.1), power at Δ = 0.15 is still
0.99. At Δ = 0.10 it falls to about 0.81 (f3 alone), or about 0.72 under the co-primary option. The
user should see these corrected numbers before deciding on item 1.

**What the blockers are.** They are procedural, and each is cheap to fix:
- **2.1:** a non-choosable seed rule plus a burned-seed list and validator;
- **2.2:** a run, failure and deviation protocol;
- **4.1:** a full-grid completeness check, with tests, in `confirmatory.py`.

**The majors that change registered text:**
- 1.1: the power numbers;
- 1.2: the universal option, which should be dropped or marked exploratory;
- 2.3: the estimand paragraph;
- 3.2: exact sealing disclosure;
- 5.1: the hash claim, or better, the code fix.

**The majors that change the frozen analysis code:**
- 4.2: a fixed Holm family;
- 4.3: pinning the registered commit and config hash.

Once these are done, re-run `scripts/pilot_v2.py design` and `rehearsal`, plus the rehearsal
analysis, from a clean commit. That confirms that the frozen code reproduces the rehearsal outputs
byte-identically before the final registration commit.

---

## Supervisor triage (added after the review; the reviewer's text above is unchanged)

Each finding was verified before it was fixed.

| Finding | Severity | Resolution |
|---|---|---|
| 2.1 seed procedure | blocker | **Fixed** (`173159d`). `data/burned_seeds.txt` (47 seeds) is generated by `scripts/burned_seeds.py`, and a test requires every committed config's seeds to be in it. `ExperimentConfig` rejects burned seeds in `confirm_*` configs. The seed rule is non-choosable: derived from the sha256 of the committed pre-registration (`registration_seeds`, `scripts/registration_seeds.py`, with `--suffix f1` for the secondary run). |
| 2.2 run protocol | blocker | **Fixed** (draft `c111cd1`): a "Registration and run protocol" section. |
| 4.1 incomplete runs pass | blocker | **Fixed** (`f3e4bc0`). `check_complete` covers data-only checks plus the registered `GridSpec`. Tests reproduce all six cases (a)–(f). The real rehearsal passes the check with unchanged results. |
| 1.1 power at 30 envs | major | **Fixed** (`be8c698`). The variance is now measured at 10 environments (0.548). The draft's numbers are corrected: 0.99 / 0.81, co-primary 0.98 / 0.72, rehearsal SD 0.177 against a 0.185–0.210 band. |
| 1.2 universal option | major | **Fixed** (draft). Found-string detection (0.05–0.25), Wilson bounds and C-dependent miscalibration are now shown. The recommendation is now *not* to register it in v2. |
| 2.3 estimand | major | **Fixed** (draft "Estimand"; `splits.py` docstring `6254e4e`). |
| 3.2 sealing claims | major | **Fixed** (`3d30e19`). The diagnostic was refitted on the dev pool (−3.05 / −2.64, essentially unchanged). `test_benchmark_v2` builds only dev environments. The draft carries an exact "Sealed-pool disclosure". |
| 4.2 Holm family size | major | **Fixed** (`f3e4bc0`). A confirmatory analysis must include exactly `REGISTERED_EXTRA_FAMILIES = ("f1_fuzzy",)`, with the same pools and its own test seed. The family size is written to `decision.md`. |
| 4.3 registration tie | major | **Fixed** (`f3e4bc0`). CONFIRMATORY requires the sealed pools path and a config hash in `REGISTERED_CONFIG_HASHES`, which stays empty until the completion commit. Every other run is labelled NOT CONFIRMATORY. |
| 5.1 hashes not verified | major | **Fixed** (`6254e4e`). `load_verified_pools` on the run path, the manifest records `category_pools_sha256`, and a test checks the real sealed file and a tampered copy. |
| 1.3–1.8, 2.5 wording | minor | **Fixed** (draft `c111cd1`). Answer-aware D = 8000 values are now in a committed CSV (`results/answer_aware/*_summary.csv`, split by D). |
| 3.4 disjointness guard | minor | **Fixed** (`6254e4e`), with a test. |
| 4.4 small issues | minor | `isinstance` removed from the test helper (`f3e4bc0`), and the `pilot_v2.py` usage string fixed (`be8c698`). **Deferred:** the sign-flip RNG convention (`stats.py:240`). Changing it would alter committed session-1 Monte-Carlo p-values; it does not affect the v2 primary decision, which uses the t-test. |
| 6.2 taint coverage | minor | **Fixed** (this commit's predecessor): E_fu/E_fs-style arms and `pool_rank` policies were added. |
| 6.3 masked-reward imputation | note | **Fixed** (`c111cd1`): masked rewards are skipped in `answer_aware_selection.py`. Firewall scope for `scripts/` is **deferred** (it is convention-only, as noted). |
| §7 claim wording | minor | **Fixed** (`c111cd1`): "consistent with", H4 random-pool scope, "did not reliably help", m = 20 / 5 consistency, stale text marked superseded. |
| 5.3 split dry-run | note | **Deferred.** Building the registered splits needs member sets for near-duplicate exclusion, i.e. reading confirmatory members. It is left to the single registered run. |
