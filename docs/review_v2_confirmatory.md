# Independent audit of the v2 confirmatory study (Agent E4, 2026-11-30)

Scope: the pre-registered v2 study, registered at `057b084` and completed at `84d2885` → `5f2c439`.
The audit was read-only. No `confirm_*` config was run, no environment was built from sealed
categories, and `scripts/v2_exploratory.py` was not run. The only file written in the repo is this
report. Scratch code and outputs are in
`/private/tmp/claude-501/-Users-sanjay-projects-ProjOTW-Baleen/13017fdc-b840-4d82-8b3c-d0e93593fce6/scratchpad/audit_e4/`.

## Verdict

**The registered conclusion stands.**

- **Primary:** supported on f3_mixed at K = 5, D = 8000.
  - Δ = +0.131689 per question, t(37) = 4.3606, two-sided p = 9.955e-05, 28/38 partitions positive.
  - I reproduced this independently from `episodes.csv`, with code that does not import `baleen`.
  - It is robust:
    - Wilcoxon signed-rank p = 1.6e-04 (not registered);
    - the leave-one-partition-out mean ranges from 0.119 to 0.142;
    - Shapiro p = 0.77 on the partition means, so the t-test is appropriate.
- **Guard (K = 20):** not triggered.
- **Holm family:** 4 of 5 secondaries are significant, exactly as reported.
- **Integrity:** every protocol and integrity check I could run passed. The seeds, config hashes,
  completion diff, 18 output anchors, pools digest and sealed test categories all check out, and
  the registered analysis reproduces byte for byte.

I found **no blocker**. The problems are in how the results are summarised, not in the
confirmatory result itself:

- **One major.** The written claims omit a strong reversal at K = 20, D = 2000.
- **Five minors.**
- **Thirteen notes.**

Disclosure: before my recomputation I read the commit messages of `a8b26e5` and `fa2de61`, which
state the headline numbers. I did not open `decision.md`, `primary.csv`, `secondary.csv` or the
2026-11-30 log entry until my own results were saved (`indep_results.csv`). My code was written
from the registered text and the `episodes.csv` schema only.

## Findings

| # | Severity | Finding |
|---|---|---|
| M1 | **major** | The claims omit that search loses badly to the prior at K = 20, D = 2000 |
| m1 | minor | The f1_fuzzy secondary is called a "replication" |
| m2 | minor | The significant negative interaction is reported but not interpreted |
| m3 | minor | `decision.md` says "outputs match the manifest's sha256 anchors", but the script checks 3 of 9 |
| m4 | minor | X5's lineage dedup removes nothing, and its Fisher p-values are pseudo-replicated |
| m5 | minor | The CONFIRMATORY label trusts manifest self-reports for the config hash and pools digest |
| n1–n13 | note | See "Notes" |

### M1 (major): the claims omit that search loses badly to the prior at K = 20, D = 2000

- **The X3 bullet** (`docs/experiment_log.md:255`) says "At K = 20 the arms are close: E_fu 2.73,
  random_freq 2.70, E_fs 2.69". Those are the **D = 8000** values, and the D is not stated.
- **At D = 2000, K = 20,** `results/v2_exploratory/x3_kd_profile.csv` has random_freq at **2.388** and
  E_fs at **2.019**.
  - My post-hoc paired, partition-level t-test, labelled exploratory, gives E_fs − random_freq =
    **−0.369 per question, t(37) = −5.70, p = 1.6e-06, with 5/38 partitions positive**
    (`posthoc_out.txt`).
  - That would survive any correction over the 4 K×D cells.
- **The roadmap** (`docs/roadmap.md:105`) says "There is no advantage at D = 2000, and no detectable
  one at K = 20". That reads as a null. In fact, at D = 2000 the search arm is significantly worse
  than the prior at K = 20.
- **The full profile, E_fs − random_freq:**

  | | D = 2000 | D = 8000 |
  |---|---|---|
  | K = 5 | −0.039 (Holm p = 0.125) | **+0.132 (supported)** |
  | K = 20 | **−0.369 (post hoc, p = 1.6e-06)** | −0.009 (p = 0.90) |

  The registered effect is confined to one of the four K×D cells.
- **The registered decision is unaffected.** The estimand is K = 5, D = 8000, and the guard was
  registered at D = 8000 only.
- **Still, the omission matters.** Any summary of the form "search adds value beyond the prior" must
  carry this scope.
- **Fix:** state the D in the X3 bullet, and add the K = 20, D = 2000 cell to the roadmap and the log
  as an exploratory observation.

### m1 (minor): the f1_fuzzy secondary is called a "replication"

- **Where:** `docs/experiment_log.md:243` ("f1_fuzzy replication") and `docs/roadmap.md:104`.
- **Why it is wrong:** the registered text (secondary 3) says f1 "is not independent of the primary,
  because it uses the same test categories". It also shares the dev pool and all code.
- **Its margin is thin.**
  - Holm p = 0.0447, just under 0.05.
  - A non-registered two-stage bootstrap of mine, resampling partitions and then discovery seeds,
    gives [−0.006, +0.181], which crosses 0.
- **Fix:** call it "the registered f1_fuzzy secondary" and say it is borderline.

### m2 (minor): the significant negative interaction is reported but not interpreted

- **The result:** the interaction is −0.153 (Holm p = 0.0012). The dev rehearsal had +0.045.
- **What it means:** the surrogate helps much less under frequency initialisation. These simple
  effects are post hoc, at K = 5, D = 8000:

  | Contrast | Δ | p | Partitions positive |
  |---|---|---|---|
  | E_fs − E_fu | +0.061 | 0.033 | 27/38 |
  | E_us − E_uu | +0.213 | 2.0e-09 | 33/38 |

- **Why it matters:**
  - The "surrogate main effect +0.137" averages over these two simple effects. A reader could take
    it as the surrogate adding +0.137 on top of the frequency prior. Within the primary arm it adds
    about +0.06.
  - The primary +0.132 splits roughly into evolution itself and the surrogate:

    | Part | Contrast | Δ | p (post hoc) |
    |---|---|---|---|
    | Evolution | E_fu − random_freq | +0.071 | 0.023 |
    | Surrogate | E_fs − E_fu | +0.061 | 0.033 |

- **Where:** `docs/experiment_log.md:241` lists the interaction with no reading of its sign.

### m3 (minor): `decision.md` says "outputs match the manifest's sha256 anchors", but the script checks 3 of 9

- **What the script checks:** `scripts/analyze_confirm_v2.py:58` (`ANCHORED`) and `:106-113` verify
  only `config.yaml`, `episodes.csv` and `environments.csv`.
- **Unchecked:** `summary.csv`, `discovery.csv`, `splits.json`, `observations_summary.csv` and both
  `raw/*.parquet`.
- **Against the registration:** protocol step 8 says "The script refuses outputs that differ from the
  manifest's hashes". That is broader than what the script does.
- **No impact here:** I hashed all 9 anchored outputs of both runs, and there are 0 mismatches.
- The unchecked files are not read by the registered analysis. They are, however, read by X2, X3
  and X5, and `scripts/v2_exploratory.py` does verify its own inputs.

### m4 (minor): X5's lineage dedup removes nothing, and its Fisher p-values are pseudo-replicated

- **The no-op.** `results/v2_exploratory/x5_summary.csv` has `n_representatives` = `n_deployed` =
  12,160 for both arms.
  - The cause: `lineage_representatives` (`scripts/v2_exploratory.py:498-504`) collapses
    edit-distance-1 families *within a (partition, seed) unit*. The deployed order was already
    diversified with `pool_diversity_radius = 1`, so within-unit distance-1 dedup is vacuous by
    construction.
  - Exact duplicate strings across units are also kept: 12,160 deployed vs 11,753 unique for E_fs,
    and 11,707 unique for random_freq.
- **The pseudo-replication.** The 50 "Holm-significant" CV patterns (`x5_cv_patterns.csv`) and the 88
  significant affixes (`x5_affix_enrichment.csv`) treat strings as independent.
- **The caveats.**
  - The anti-conservative caveat appears in `docs/experiment_log.md:260` and in the `fa2de61`
    message.
  - It does **not** appear in the CSVs or in `results/v2_exploratory/README.md:22-23`, whose
    descriptions imply a working lineage dedup.
- **The direction holds.** The English-like endings are real in the counts: "-ine" 252 vs 41. Only
  the p-values cannot be interpreted.

### m5 (minor): the CONFIRMATORY label trusts manifest self-reports for the config hash and pools digest

- **What the label reads:** `run_status` takes `config_hash` and `category_pools_sha256` from
  `manifest.json` (`scripts/analyze_confirm_v2.py:90-97`).
  - It does not recompute the hash from `config.yaml`.
  - It does not rehash the pools file.
  - It does not check the test categories against the sealed confirmatory list. That check lives
    only in the runner's `load_verified_pools`.
- **Why that is weak:** a self-consistent forged manifest would pass.
- **Why it is safe here:**
  - The manifests were committed and pushed before the analysis.
  - I recomputed both config hashes from `results/*/config.yaml` with the frozen code.
  - I rehashed the pools file and checked the test categories directly (see "Integrity checks").

### Notes

- **n1. Push-time source.**
  - The registered rule names the PushEvent `created_at` from the events API. That API was empty at
    registration, so the activity API time, 18:21:34Z, was used.
  - The switch was documented before the beacon, in `1a3cc8a`, pushed 18:24:51Z.
  - The events API now shows the PushEvent at **18:21:35Z**.
  - Both times give round 34419844, published 18:21:36Z.
  - The margin is about 1 s: a push time of 18:21:37Z or later would have given round 34419845.
  - No effect.
- **n2. Beacon.**
  - sha256(signature) equals the recorded randomness (verified).
  - The BLS signature, and the fact that this is the real quicknet value, are not verified (see
    "Not verified").
- **n3. Burned seeds.**
  - The 7 unlisted seeds were disclosed before the beacon (`2793244`).
  - None of the four derived seeds is among them (I re-derived the seeds myself).
  - The burned list at `84d2885` is byte-identical to the one at `057b084` (55 seeds).
  - At HEAD (90 lines) the list holds the 4 confirmatory seeds, the X4/X6 seeds and all 7
    previously unlisted seeds.
  - `check_launch_seeds` refuses both configs at HEAD.
- **n4. Single execution.**
  - The run worktrees have been removed (`git worktree list` shows only `main`).
  - No other `manifest.json` under `~/projects/ProjOTW` or `/private/tmp` carries either registered
    hash, and there is no other `confirm_v2*` directory.
  - Single execution therefore rests on the absence of evidence.
  - Mitigation: the code (commit check), seeds (beacon) and outputs (deterministic) are all pinned,
    so a repeat could not have produced a different result to choose from.
- **n5. Editable install.**
  - `.venv/.../_editable_impl_baleen.pth` points at the *main checkout's* `src/`.
  - The runner takes git state from the imported module's repo
    (`runner.py:1211-1212`, `default_repo_root`).
  - So a run launched from a worktree without `PYTHONPATH=src` records the main checkout's sha and
    dirty flag, not the worktree's.
  - The record is self-consistent: it describes the tree the code came from, and that tree was clean
    at `84d2885` either way. Still, the "own clean worktree" claim is not what guarantees
    cleanliness; the manifest is.
- **n6. Bootstrap design.**
  - The registered two-stage bootstrap resamples partitions and then environments
    (`stats.py:60-79`). That double-counts environment noise, so it is mildly conservative.
  - The CIs compare as follows:

    | Interval | Range |
    |---|---|
    | Registered two-stage | [+0.066, +0.199] |
    | Partition-only | [+0.074, +0.191] |
    | t-interval | [+0.071, +0.193] |

  - The decision uses the t-test, so this does not matter for the result.
- **n7. The guard is less powerful than planned.**
  - The observed between-partition SD at K = 20 is **0.431**, against the 0.28 assumed in the
    registration.
  - So the guard can flag only effects below about −0.20.
  - The log does say the guard has low power and reports its CI.
- **n8. The v3 builder read v2 sealed strings after registration.**
  - The v3 builder (`427e038`, 2026-11-29T20:45Z, after registration and before the run) read v2
    *confirmatory* member surfaces, question texts and ids as an exclusion set
    (`scripts/build_lexicon.py:182-186`).
  - This is not in the v2 "Sealed-pool disclosure", which predates it.
  - It did not change any v2 code or config, so it cannot have influenced the v2 run. It should be
    added to the disclosure record.
- **n9. Anchoring of the X1–X6 code.**
  - `640f08b` sat on an unpushed branch. Its only public anchor before the beacon is the 7-hex short
    sha in `87c8ee8` (in the message, `experiment_log.md`, `roadmap.md` and the plan), pushed
    2026-11-30T06:29:16Z.
  - That is adequate but weaker than a full sha.
  - X1 records the sha256 of `analysis/primary.csv` (917ad838…). This proves X ran after the
    registered analysis output existed.
- **n10. Zero-answer rule.**
  - The code uses `oracle_upper == 0` (`analyze_confirm_v2.py:207-208`) as a stand-in for "all
    members excluded as near-duplicates".
  - Both give 0 of 2,280: no test category loses all its members, and the minimum remaining is 4.
- **n11. X6 pairing.**
  - X6 pairs by category id. But each category sits in a different partition, train/val split and
    set of discovery streams in f1 than in f3: 0 of 38 test slices are identical.
  - So the pairing removes only category difficulty (Pearson 0.09). The CSV's note does flag the CI
    as optimistic.
- **n12. X3 CIs are unpaired, per-arm CIs.** Their heavy overlap (E_fs [0.85, 1.17] vs random_freq
  [0.73, 1.03]) must not be read as "no difference".
- **n13. Working tree.**
  - During the audit another process created `docs/results/v2_confirmatory.md`,
    `docs/results/figures/v2_*.png` and `scripts/make_report_v2.py`, and modified `Makefile`.
  - The file mtimes are 11:49:33–11:49:44 PST, before my first test run.
  - These are not mine and were not audited. They appear in `git status` next to this report.

## Integrity checks: all pass

### 1. Protocol timeline

All times are UTC. Push times come from `gh api repos/smukhyala/Baleen/activity`.

| Event | Time |
|---|---|
| Registration push (`b70e035→057b084`) | 11-29 18:21:34 |
| Beacon round pinned (`1a3cc8a`) | 11-29 18:24:51 |
| Exploratory plan (`c1f9f04`) | 11-29 18:43:00 |
| Unlisted-seed disclosure (`2793244`, `c44382f`) | 11-30 01:14 |
| X code anchor (`87c8ee8`) | 11-30 06:29:16 |
| **Beacon 34419844 published** | 11-30 18:21:36 |
| Completion commit `84d2885` (committed 18:30:30) | pushed 11-30 18:30:39 |
| Runs (manifest times) | f3 18:31:41–18:58:10; f1 18:31:44–18:44:15 |
| Manifests `e27df5f` | pushed 18:58:50 |
| Seeds burned `8dbb9c7` | pushed 18:59:01 |
| Analysis (stated run time 18:59:08) `a8b26e5` | pushed 18:59:43 |
| X1–X6 (stated 19:00:04–19:00:40) `fa2de61` and merges | pushed 19:12:45 |

- The order is correct.
- Round 34419844 is the first quicknet round at least 24 h after the push. Its publish time is
  genesis 1692803367 + (r − 1) × 3 = 18:21:36Z, and the 24 h target is 18:21:34Z (or 18:21:35Z).
- sha256(signature) = `9256882a…5025` = the randomness.

### 2. Seeds

I re-derived the seeds with my own implementation (`seeds.py`: sha256 of the `057b084` blob,
`9d8d59ca…a856`, plus the beacon, then a blake2b-8 `derive_seed`, re-implemented from its
definition). I also ran the frozen code from `git archive 84d2885`.

| Run | Seeds | Attempt |
|---|---|---|
| f3 | 9196414729618331739 / 872097536786500358 | 0 |
| f1 (suffix "f1") | 5331804096266120241 / 2121913605955450523 | 0 |

- Both methods agree with each other and with the configs.
- None of the four seeds is burned or among the 7 unlisted seeds.

### 3. Completion diff

- `git diff --name-status 057b084 84d2885 -- src configs scripts` gives exactly the 3
  `COMPLETION_PATHS`:
  - the two configs, added;
  - `confirmatory.py`, with only `REGISTERED_ROLES` and `REGISTRATION_COMMIT` changed.
- `data/burned_seeds.txt` is unchanged.
- Each config equals its `057b084` template apart from the comment header and the two seed lines.
  The templates at HEAD equal the `057b084` templates.
- Frozen-code `config_hash()`:
  - f3 is `88a6f654…b4dd`;
  - f1 is `b9b6b166…f2cf`.

  Both equal `REGISTERED_ROLES`, and both are also reproduced from `results/*/config.yaml`.
- `84d2885..a8b26e5` changes only `data/burned_seeds.txt` and `results/`, so the analysis ran on the
  completion code.
- `confirmatory.py`, `stats.py` and `analyze_confirm_v2.py` are unchanged from `84d2885` to HEAD.

### 4. Run integrity

- **Both manifests:**
  - git `84d28854…`, `dirty: false`;
  - 0 validation errors and 0 duplicate observation ids;
  - all within budget, and the reported query counts match the metered ones;
  - the pools digest equals `SEALED_POOLS_SHA256` `d1292757…430e`;
  - the pools file rehashes to the same value;
  - its confirmatory and dev id hashes verify under the sorted-newline rule.
- **Output anchors:** all 9 `output_sha256` per run match the files on disk (18 of 18, including the
  ~1.9 GB of raw parquet).
- **Splits** (both runs, all 38 partitions):
  - the test ids are exactly the 228 sealed confirmatory ids, each used once;
  - train ∪ val is exactly the 211 dev ids;
  - confirmatory ∩ dev = ∅.
- **Grid:** f3 has 729,600 rows (38 × 5 × 2 × 16 × 2 × 10 × 6), and f1 has 145,920 rows. The
  observation counts add up:

  | Run | discovery (train) | rerank (val) | test (test) | Total |
  |---|---|---|---|---|
  | f3 | 26,071,040 | 4,328,960 | 7,296,000 | 37,696,000 (= manifest) |

- **Episode scores:** recomputed from `raw/observations.parquet` joined with `raw/truth.parquet` for
  all 145,920 f1 episodes, and for all 145,920 f3 E_fs/random_freq episodes at D = 8000. Max |diff|
  = 0.

### 5. Independent recomputation

Done with `indep_analysis.py`, which pairs on (partition, D, seed, K, env_id, question_id) and asserts
the pairing is complete.

| Contrast | Mine | `primary/secondary.csv` | \|Δmean\| | \|Δp\| |
|---|---|---|---|---|
| primary K5 D8000 | +0.131689, p 9.955e-05, 28/38 | same | 2.3e-13 | 3.2e-13 |
| guard K20 D8000 | −0.009019, p 0.8981, 16/38 | same | 1.2e-13 | 2.1e-13 |
| init main | +0.197053, p 2.80e-09, Holm 1.40e-08 | same | 4.4e-13 | 3.8e-14 |
| surrogate main | +0.136938, p 1.31e-08, Holm 5.24e-08 | same | 3.9e-13 | 1.8e-13 |
| interaction (diff of diffs) | −0.152769, p 4.04e-04, Holm 1.21e-03 | same | 1.2e-13 | 2.5e-13 |
| primary at D = 2000 | −0.039117, p 0.1248, Holm 0.1248 | same | 4.0e-13 | 1.2e-13 |
| f1 primary | +0.088843, p 0.02233, Holm 0.04467 | same | 3.9e-13 | 3.6e-13 |

- **Deterministic quantities.** All differences are below 5e-13, well within the CSV's rounding to
  12 places.
- **Sign-flip p-values and bootstrap CIs** differ by more than 1e-9, as expected:
  - they are Monte Carlo quantities with different RNGs;
  - my bootstrap designs also differ from the registered partition → environment design.
  For example, the primary sign-flip p is 9.0e-05 for me and 1.1e-04 for them.
- **Byte-for-byte rerun.** `scripts/analyze_confirm_v2.py` from the `84d2885` tree, run on scratch
  copies of both run directories, reproduces `decision.md`, `primary.csv` and `secondary.csv`
  exactly. The sha256s are `3fde70dd…`, `917ad838…` and `fed6b0f0…`.
- **Adversarial checks** (on copies): the script refuses a missing f1 family and a one-byte change to
  `episodes.csv`. A wrong pools digest drops the label to NOT CONFIRMATORY.

### 6. Analysis vs registration

The analysis matches the registration on each element. The only gaps are m3, m5, n6 and n10.

| Element | Registered | Code |
|---|---|---|
| Estimand | E_fs − baseline, K = 5, D = 8000, f3 | `confirmatory.py:105`, `analyze` at `:304` |
| Unit | partition | yes |
| Leaves | (partition, env_id) leaf means over seeds × questions, then partition means | yes; identical to the row mean because the grid is balanced, which I checked |
| Test | two-sided one-sample t, df 37 | `stats.py:228-233` |
| Decision | supported / contradicted / inconclusive | `confirmatory.py:222-230` |
| Guard | t p < 0.05 and mean < 0 | `confirmatory.py:324` |
| Holm | 5 members, t p-values | yes; `stats.py:167-179` matches my implementation |
| Zero-answer rule | count reported | yes (n10) |
| Label conditions | name, pools path and digest, role hash, commit-diff ⊆ `COMPLETION_PATHS` | yes (m5) |
| Completeness | full grid and contexts | `check_complete` |
| Extra family | exactly `f1_fuzzy`, with its own test_seed | yes |

- **Design and leakage.**
  - The frequency table is a hardcoded published constant (`generators/random.py:24-27`).
  - The init generator also supplies immigrants and fill-up children, matching the registered 2×2
    (`evolutionary.py:25, 199, 260`).
  - The `deployment_rule` defaults to `order`.

### 7. Leakage and firewall

- **Tests:** `tests/test_firewall.py` and `tests/test_taint.py` give 24 passed, both on the `84d2885`
  tree and at HEAD.
- **Run path:**
  - discovery sees only train and val environments through `DiscoveryAccess`;
  - `training_evaluations` raises on any test env;
  - the static deployment list is fixed before test, with truth used only in the metrics;
  - in the raw logs, every discovery query is on train, every rerank on val and every test on test.
- **Leak scan:** I ran `git grep -F -f <228 sealed ids>` over all 290 commits in `git rev-list --all`.
  - Before `e27df5f`, sealed ids appear only in `oewn_categories_v2.jsonl` and `v2_pools.json`.
  - They also appear in `oewn_categories_v3.jsonl`, but only as 23 member synset ids, never as a
    category (see n8).
  - Every commit containing `results/confirm_v2_*` descends from `e27df5f`.
- **Other explore branches:** `h4_powered` and `universal_v5` use `category_pool: dev`.

### 8. X1–X6

- **Code identity.** `git diff 640f08b fa2de61 -- scripts src tests configs` is empty. The branch's
  `src/` equals `84d2885` apart from the two registration pins.
- **Timing.** The plan (`c1f9f04`) predates the beacon.
- **Coverage.** X1–X6 match the plan rows.
- **Labelling.**
  - Every row is labelled EXPLORATORY.
  - X1's SD of 0.186 equals my value.
  - X4 re-draws matchers via the same RNG path as `make_environment` (`families.py:230`).
- **Problems:** m4 (X5), n11 (X6) and n12 (X3).

### 9. Claims

- **Correct and well scoped:**
  - "The point estimate exceeds … 0.10, but the CI does not exclude effects below it" (log :232;
    roadmap :62).
  - The guard is described as low-powered, with its CI.
  - "It says nothing about the real game."
  - All X1, X2, X4 and X6 numbers match their CSVs.
- **Problems:** M1, m1, m2, m3 and m4.

## Commands run

All are read-only except the report. `S` is the scratch dir above.

```bash
git log/show --stat <sha>; git diff 057b084 HEAD -- docs/preregistration_v2.md
gh api 'repos/smukhyala/Baleen/activity?per_page=100' --paginate; gh api 'repos/smukhyala/Baleen/events?per_page=100'
python3 (beacon round arithmetic; sha256(signature))
git show 057b084:docs/preregistration_v2.md > $S/prereg_057b084.md; .venv/bin/python $S/seeds.py $S
git archive 84d2885 | tar -x -C $S/tree_84d2885   # and 057b084; frozen code without touching the checkout
(cd $S/tree_84d2885; PYTHONPATH=src python -c 'registration_seeds(...)'; 'ExperimentConfig.from_yaml(...).config_hash()')
git diff --name-status 057b084 84d2885 -- src configs scripts; diff <(git show 057b084:<template>) <(git show 84d2885:<config>)
python3 (sha256 of all manifest outputs; pools id-hash rule; split vs sealed/dev ids)
POLARS_MAX_THREADS=4 .venv/bin/python -I $S/indep_analysis.py $S        # independent recomputation (no baleen import)
cp results/confirm_v2_{f3,f1}/{config.yaml,manifest.json,*.csv,splits.json} $S/rerun/...
(cd $S/rerun; GIT_DIR=<repo>/.git PYTHONPATH=$S/tree_84d2885/src POLARS_MAX_THREADS=1 python $S/tree_84d2885/scripts/analyze_confirm_v2.py confirm_v2_f3 --extra f1_fuzzy=confirm_v2_f1); cmp ...
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests/test_firewall.py tests/test_taint.py   # tree and HEAD
git rev-list --all | while read c; do git grep -l -F -f $S/conf_ids.txt $c; done; git merge-base --is-ancestor e27df5f <c>
python $S/score_check.py confirm_v2_{f1,f3} E_fs,random_freq 8000      # episode_score from raw parquet
python $S/posthoc.py $S                                                # exploratory cells, LOO, Wilcoxon
python -c 'check_launch_seeds(...)'                                    # relaunch refusal at HEAD
adversarial copies in $S/adv (missing extra family; tampered episodes.csv; wrong pools digest)
git status --short
```

## Not verified

- **The beacon value itself.**
  - I made no network request to drand, as the audit rules require. So I did not confirm that
    `9256882a…` is the published quicknet round 34419844, or verify the BLS signature.
  - Anyone can check with one fetch of
    `https://api.drand.sh/52db9ba7…/public/34419844`.
  - Everything downstream (seeds, configs, run) is consistent with that value.
- **No seed preview, and single execution.**
  - Nothing can establish that no one previewed seeds on dev, or ran extra attempts, in the 9
    minutes between the beacon and the completion commit or in the deleted run worktrees (n4).
  - Determinism limits what such an attempt could gain.
- **Which source tree the runs imported** (worktree or main checkout), because of the editable
  `.pth` (n5). Both were at `84d2885`.
- **The completion commit's "1110 tests passed".** I did not run the full suite: some tests need git
  state and could write into the repo.
- **X1–X6 run times and the X branch's run environment.** These are self-reported. The X1 input hash
  of `primary.csv` shows only that X ran after the analysis output existed.
- **The hidden-matcher draws behind X4.** I checked the RNG path, but did not rebuild the
  environments to compare specs, since that would mean building sealed environments.
