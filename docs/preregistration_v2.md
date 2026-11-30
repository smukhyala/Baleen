# Pre-registration v2: does search add value beyond a letter-frequency prior?

> **Status: REGISTERED.** This file, as committed in the registration commit, is the
> pre-registration. The user signed off on every decision on 2026-11-29 (see "Decisions" at the
> end). No confirmatory run is permitted until the completion commit (protocol step 2) exists, and
> each registered config then runs exactly once.
>
> Every input below comes from session 1, which is exploratory and on a burned split, or from
> **dev-pool-only** pilots. **No environment built from confirmatory categories has ever been
> queried by any method, and no string has been scored on one.** The full disclosure of what has
> read the sealed pool is in "Sealed-pool disclosure" below.
>
> This text addresses two independent reviews: `docs/review_postsession.md` (Agent E2: 3
> blockers, 7 majors) and `docs/review_postsession_round2.md` (Agent E3: 4 majors, 7 minors).

## Registered seed fields

```
root_seed: DERIVED
test_seed: DERIVED
f1 root_seed: DERIVED (suffix f1)
f1 test_seed: DERIVED (suffix f1)
```

The values are derived after registration by the rule in "Seeds" and filled in only by the
completion commit.

## Question

Session 1 found that:

- Evolution beats *uniform* random search (pre-registered H2).
- Evolution loses to *frequency-weighted* random search.
- With a larger budget, there are mixed post-hoc signs that surrogate-assisted evolution seeded with
  the frequency prior beats that prior (Exp-1b).

The confirmatory question: **with an equal discovery budget, does input-space search improve
held-out reward over a simple English letter-frequency prior?**

## Estimand

The estimand is the mean per-question episode-score difference, E-fs − baseline, at K = 5 and
D = 8000. The mean is taken over the 228 sealed confirmatory categories, over random train/val
splits of the **fixed** 211-category dev pool, and over discovery randomness.

The claim is therefore *conditional on this dev pool*: discovery trained on these categories,
evaluated on unseen ones. Given the dev pool, partitions are exchangeable and conditionally
independent. Each has its own train/val split, its own discovery streams and its own test
environments, and the test slices are disjoint draws without replacement from the sealed pool.

## Design: 2×2 plus baseline

| Arm | Initial population / immigrants | Surrogate pre-screening |
|---|---|---|
| E-uu | uniform | off |
| E-us | uniform | on (logreg) |
| E-fu | frequency-weighted | off |
| E-fs | frequency-weighted | on |
| **baseline** | `random_search` with the `freq_weighted` generator | — |

- Evolution params are `pop 16, offspring 32, immigrants 0.25`, frozen in session 1.
- Deployment order uses `pool_diversity_radius = 1`, the session-1 rule. Pilot 8 supports it.
- The static regime is used throughout.
- **Common random numbers.** The discovery RNG has no method component, so all arms share streams
  within each (partition, budget, seed). This helps pairing.

## Primary endpoint (one contrast)

- **Contrast:** Δ = episode_score(E-fs) − episode_score(baseline), at K = 5, D = 8000, on **f3_mixed**.
  - The matcher is hidden and drawn per environment, which makes this the closest synthetic analogue
    of an unknown real system.
- **Unit of analysis:** the partition. Each partition's paired difference is averaged over its
  16 discovery seeds × 10 test environments × 6 test categories.
- **Test:** a two-sided one-sample t-test on the 38 per-partition means (df = 37), at **α = 0.05**.
  - Also reported: the hierarchical cluster bootstrap CI and a Monte-Carlo sign-flip p.
- **Decision:**
  - **supported** if p < 0.05 and Δ > 0
  - **contradicted** if p < 0.05 and Δ < 0
  - otherwise **inconclusive**
- **Guard:** the same contrast at K = 20. If that is significantly negative (p < 0.05), the conclusion
  must say the effect depends on K.
  - The guard has **low power**: the K = 20 SD is 0.28 at 16 seeds. It can flag only large
    negative effects.
- **Smallest effect of interest:** 0.10 per question, about 10% of the baseline's per-question
  score.
- **The code is frozen:** `baleen.evaluation.confirmatory` and `scripts/analyze_confirm_v2.py`.
  - It refuses dirty, invalid or incomplete runs: it checks the full grid against the run's config.
  - A confirmatory analysis must include exactly the registered secondary family.
  - A run is labelled CONFIRMATORY only if all of these hold:
    - it is a `confirm_*` run on the sealed pools file, whose digest equals the pinned
      `SEALED_POOLS_SHA256`;
    - its config hash equals the registered hash for its role;
    - its commit differs from the registration commit only in the completion paths.
  - Its outputs must match the sha256 anchors in its manifest.

## Secondary analyses (one Holm family of 5, at FWER 0.05)

A Holm-significant secondary counts as a confirmatory finding at familywise α = 0.05. Everything
else is exploratory.

1. **2×2 effects** on f3_mixed at K = 5, D = 8000: the initialization main effect, the surrogate
   main effect, and their interaction (3 tests).
2. **Budget dependence:** the primary contrast at D = 2000. Pilot effects there are small and
   unstable: +0.174, +0.005, +0.047, and +0.039 in the rehearsal.
3. **f1_fuzzy v2:** the primary contrast, in a separate registered run (`confirm_v2_f1`) on the same
   sealed pool with its own seeds. It is not independent of the primary, because it uses the same
   test categories.

All secondaries are reported regardless of outcome. The redesigned f4 is **exploratory only**.

## Data and splits

- **Lexicon:** v2 (`data/lexicons/oewn_categories_v2.jsonl`, 439 categories, sha256 `d73122c3…`).
- **Family:** `f3_mixed` with params `{lexicon: v2, category_pool: all, salt_question_ids: true}`.
- **Split:** `split_mode: pooled`, using the sealed `data/lexicons/v2_pools.json`.
  - On the run path, `load_verified_pools` checks the id hashes, the lexicon hash and
    disjointness (`6254e4e`). It refuses the sealed path if the hash fields are stripped.
  - The run manifest records the pools file's sha256. The analysis requires it to equal the pinned
    `SEALED_POOLS_SHA256` (`d1292757…`, from `v2_pools.manifest.json`).
  - Train/val categories come from the **dev** pool (211).
  - The test categories for partition p are a **disjoint** 6-category slice of the
    **confirmatory** pool (228, with no member shared with v1).
  - **38 partitions × 6 = all 228 confirmatory categories, each used exactly once**, pinned by
    `tests/data/test_splits.py::test_pooled_split_exact_fit_uses_every_confirmatory_category_once`.
  - **Trade-off:** this leaves no sealed categories in reserve for a later replication. That is a
    conscious choice.
- **Replication:** 16 discovery seeds per (partition, arm, D) and 10 test environments per
  partition, with `n_envs: {train: 10, val: 5, test: 10}`.
- **Budgets and K:** D ∈ {2000, 8000}, K ∈ {5, 20}.
- **Leakage defenses:**
  - `salt_question_ids: true`
  - `near_duplicate_against: [train, val]`
  - the firewall and taint tests, unchanged
- **Compute:** 38 × 5 arms × 16 seeds × 2 budgets = 6,080 discovery units. The rehearsal rate was
  0.345 s per unit on 6 workers, so this is about **35 minutes**. The f1 run adds 38 × 2 × 16 =
  1,216 units.

## Clarification, 2026-11-29 (after the registration commit, before the beacon exists)

- **The push.** The registration commit is `057b084f6fa4a2407711c19421577012b516dd4c`.
- **The push time.** The public events API (`gh api repos/smukhyala/Baleen/events`) returned no
  events when checked at 2026-11-29T18:24Z. The repository activity API
  (`gh api repos/smukhyala/Baleen/activity`) records the push of `b70e035..057b084` to
  `refs/heads/main` at **2026-11-29T18:21:34Z**. That timestamp is the registered push time.
- **The beacon round,** from `scripts/beacon_round.py --push-time 2026-11-29T18:21:34Z`, is
  **quicknet round 34419844**, published at 2026-11-30T18:21:36Z. Its URL is
  `https://api.drand.sh/52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971/public/34419844`.
- **Fixed now.** The round is fixed here, before it exists, so no later choice of time source
  remains. The seeds are still derived from the registration commit's blob of this file, so this
  note does not change them.

## Clarification, 2026-11-29 (burned-seed list incomplete; found before the beacon exists)

- **The gap.** An exploratory agent and a supervisor scan found **7 seeds used by committed
  scripts but missing from `data/burned_seeds.txt`**:
  - 3316624, 3316625, 3605551, 3605552 and 4123105, from `scripts/universal_v4_reference.py`;
  - 880441 and 880442, from `scripts/f4_v4_check.py`.

  `scripts/burned_seeds.py` did not pick them up, because those scripts store their seeds in
  constants and manifests under other keys. So the registered statement that the list holds
  "every seed used so far" was wrong by these 7.
- **Effect on the seeds: none in practice.** Derived seeds are 63-bit values, so a collision with
  these 7-digit seeds has negligible probability.
- **Check at derivation.** At derivation the completion step will check that none of the four
  derived seeds is one of the 7, and record that check in the completion commit message.
- **Fixing the generator.** `scripts/burned_seeds.py` is frozen (a `scripts/` path), so its fix
  lands only after the confirmatory run.

## Seeds (non-choosable; review E2 2.1, round-2 N3)

- **Derivation.** In the final pre-registration text, the `root_seed` and `test_seed` fields read
  **DERIVED**. The seeds are computed **once**, by `scripts/registration_seeds.py`, which calls
  `baleen.evaluation.registration.registration_seeds`. The inputs are:
  - the sha256 of the **committed blob**, read with `git show <registration sha>:<path>`;
  - a **public beacon value that does not exist at commit time**: the `randomness` field (hex) of
    one round of the drand League of Entropy mainnet **quicknet** chain (chain hash
    `52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971`, genesis 1692803367,
    period 3 s). The round is the **first one published at least 24 h after the GitHub push time
    of the registration commit**. The push time is the `created_at` of the PushEvent that carried
    the commit to `origin` (`gh api repos/smukhyala/Baleen/events`).
    `scripts/beacon_round.py --push-time <created_at>` computes the round number
    (`registration.target_beacon_round`).

  The user fetches the beacon by hand from `https://api.drand.sh/<chain hash>/public/<round>`. The
  push time, round number and beacon value all go in the completion commit message. The text
  therefore cannot be ground toward a seed before the commit. Burned or coinciding values are
  skipped deterministically.
- **Previewing is prohibited.** Nobody may run discovery for candidate seeds on dev before the
  derivation.
- **Burned seeds.** `data/burned_seeds.txt` lists every seed used so far: 55 at
  registration, from configs, run manifests and script constants.
  - A test fails if any committed non-`confirm_` config's seeds are missing from it.
  - `confirm_*` seeds are burned through their run manifests once they have run.
  - **Launching** any `confirm_*` or sealed-pool run on a burned seed is refused (`check_launch_seeds`
    in `run_experiment`). A completed confirmatory run therefore cannot be relaunched, while its
    config still loads for audit.
- **The f1 run** uses its own seeds, from the same rule with `--suffix f1`.

## Registration and run protocol (review E2 2.2, round-2 N4, N7, N9, N10)

1. **Registration commit.** It contains the final text of this document, with the user's decisions
   and the seed fields reading DERIVED. Push it.
2. **Completion commit,** made after the beacon round exists. It may change only:
   - the two configs: `configs/confirm_v2_f3.yaml` and `configs/confirm_v2_f1.yaml`, copied from
     `docs/preregistration_v2_configs/`, with the derived seeds filled in;
   - in `src/baleen/evaluation/confirmatory.py`:
     - `REGISTERED_ROLES = {"primary": <f3 hash>, "f1_fuzzy": <f1 hash>}`, where each hash comes
       from `ExperimentConfig.from_yaml(path).config_hash()`;
     - `REGISTRATION_COMMIT = <registration sha>`;
   - `data/burned_seeds.txt`, regenerated with `scripts/burned_seeds.py`. Both the drand round
     number and the beacon value go in the commit message.

   These are the `COMPLETION_PATHS`. The analysis refuses a run whose commit differs from the
   registration commit anywhere else in `src/`, `configs/` or `scripts/`.
3. **Single execution.** Each confirmatory config runs **once**, from a clean checkout of the
   completion commit.
   - The manifest must show `dirty: false` and 0 validation errors.
   - It records the sha256 of every output, which is the integrity anchor for the gitignored
     `episodes.csv`.
   - **Commit the run's manifest immediately, before any analysis.** Every results directory that
     carries a registered config hash is reported.
4. **Crashes and validation errors.** The runner fails closed, and a crashed run writes no
   manifest.
   - On a crash, the identical config is rerun from scratch, at most twice. Every attempt is
     reported.
   - Because outputs are deterministic, a successful rerun must match any partial outputs byte for
     byte. If it does not, the study is halted and reported as such.
5. **Amendments.** A code change after the completion commit requires a dated, documented amendment,
   made **before any analysis output is read**.
6. **Zero-answer test questions** (all members excluded as near-duplicates) are kept as observed.
   `decision.md` reports their count.
7. **A failed f1 run.** If the f1 run cannot complete, analyse with
   `--missing-family f1_fuzzy=<f1 run dir>`. The directory must contain the registered f1 config and
   no manifest. f1 then enters the Holm family of 5 with p = 1, and this is reported.
8. **Analysis.** Run `scripts/analyze_confirm_v2.py results/confirm_v2_f3 --extra f1_fuzzy=results/confirm_v2_f1`
   once, and report `decision.md` in full. The script refuses outputs that differ from the
   manifest's hashes, and requires the exact registered grid and test contexts.

## Sealed-pool disclosure (review E2 3.2)

- **What read confirmatory member strings or counts:**
  - the pool builder, at sealing time. It also computed the `confirmatory_near_v1` statistics;
  - `scripts/pilot_v2.py size_matched`, which read only the member-count **distribution** (its
    quantiles) to size-match pseudo-pools. All 228 categories are used, so the counts cannot drive
    any category selection;
  - until `3d30e19`: the f4 bigram diagnostic, which used aggregate letter-pair counts over the
    whole lexicon, and two unit tests that built, but never queried, environments on 3–5
    confirmatory categories.
- **Fixes:** both were switched to the dev pool.
- **Still reading:** two unit tests construct a `category_pool="confirmatory"` family, which
  *parses* confirmatory member strings before refusing dev ids. The strings are never used
  (round-2 N13).
- **Every v2 run with `category_pool: all`** loads the full lexicon file. That includes the protocol
  dry runs, which built no confirmatory environment.
- **What has never happened:** no method has queried a confirmatory environment, and no string has
  been scored on a confirmatory category. The independent scan in review §3.1 found 0 confirmatory
  ids in any committed text, split file or parquet log.

## Evidence behind the numbers (dev pool only)

All pilot results are committed under `results/pilot_v2*/`, produced by `scripts/pilot_v2.py` and
the scripts named below. All runner manifests are clean (`dirty: false`) and report 0 validation
errors.

**Pseudo-pools** are carved from the **dev** pool. The `size_matched` mode matches the confirmatory
member-count distribution on the test side (mean 22.1 vs 22.2 members). The training side is *not*
matched: pilots train on 115 dev categories with mean 76.0 members, while the confirmatory run
trains on all 211, mean 51.5 (`results/pilot_v2/pools/pool_sizes.csv`).

**1. The first pilot was an optimistic draw.**
- The first pilot (`configs/pilot_v2_f3.yaml`; random pseudo-pools; 14 partitions; seeds 0–1)
  estimated +0.564 (p = 0.006).
  - Its seed 0 alone gave +0.94 (seed 1: +0.18; review §1.3), which explains much of the optimism.
  - In later pilots, seed 0 is an ordinary fresh draw.
- Six fresh replicates (16 partitions × 6 categories, 2 seeds; `results/pilot_v2/replicates.csv`)
  gave, for E_fs − random_freq at K = 5, D = 8000:

  | Pseudo-pools | Replicate effects | Mean | Pooled between-cluster SD | Replicates with p < 0.05 |
  |---|---|---|---|---|
  | random | +0.080, +0.204, +0.408 | +0.231 | 0.65 | 1 of 3 |
  | size-matched | +0.304, +0.193, +0.174 | +0.224 | 0.45 | 1 of 3 |

- The size-matched pseudo-pools share 63–68 of 96 test categories pairwise, so they are not
  independent replicates.

**2. Almost all of the variance is discovery randomness** (`size_matched_r0_wide`: the r0 superset
with 30 test environments and 4 discovery seeds).
- The (10 envs, 2 seeds) subset reproduces `size_matched_r0` exactly: 7,680 rows, 0 mismatches.
- Per-seed effects (`variance_per_seed.csv`) are +0.42, +0.11, −0.04 and +0.03.
- The between-cluster SD (`variance_levers.csv`) falls from 0.42 to 0.22 going from 2 to 4 seeds,
  and barely moves going from 10 to 30 test environments (0.42 → 0.39).
- **The within-partition seed variance at the design's 10 test environments is 0.548**
  (`design_power_inputs.json`; corrected from 0.424 per review E2 1.1). The implied
  between-partition component is about 0.
- So discovery seeds, which cost no sealed categories, are the lever that matters.

**3. Planning effect: 0.15.**
- The seed-weighted mean of all size-matched estimates is +0.169.
- The plan sits below that and far below the rehearsal's +0.273. Training-side mismatch and
  regression to the mean both argue against planning higher.

**4. Power** (`results/pilot_v2/design_power.csv`, two-sided):

| Design | SD assumption | α = 0.05, Δ = 0.15 | α = 0.05, Δ = 0.10 |
|---|---|---|---|
| 25 × 9, 2 seeds (earlier draft) | seed-scaled, floor 0.10 | 0.27 | 0.15 |
| 38 × 6, 8 seeds | seed-scaled, floor 0.10 | 0.89 | 0.57 |
| **38 × 6, 16 seeds (proposed)** | seed-scaled, floor 0.10 (SD 0.210) | **0.99** | **0.81** |
| 38 × 6, 16 seeds | seed-scaled, floor 0 (SD 0.185) | 0.998 | 0.90 |
| 38 × 6, 16 seeds | most conservative: observed 4-seed SD 0.257, no further scaling | 0.94 | 0.65 |

**5. Guard and budget.**
- **K = 20, size-matched pools:** +0.135, +0.056, +0.105 (2 seeds), +0.108 (4 seeds).
- **K = 20, random pools:** −0.49, −0.18, −0.13, none significant (`replicates.csv`). These pools
  have larger test categories. A negative K = 20 effect is therefore plausible, and that is why the
  guard is registered.
- **D = 2000:** small and unstable (see Secondary 2).

**6. Secondary families** (`results/pilot_v2/secondary_families.csv`).
- **f1_fuzzy v2** (size-matched, 3 replicates): +0.307 (p = 0.008), +0.366 (p = 0.013), +0.145
  (p = 0.31).
- **Redesigned f4** (exploratory only):
  - The planted dose **lowers** both methods' scores (random_freq −0.69 at K = 5, p = 0.046), and
    the search-vs-prior gap does not move (+0.13, p = 0.78). The SD is 1.2–3.0.
  - Mechanism (`results/pilot_v2/f4_dose_mechanism.csv`):
    - The oracle upper bound is unchanged (47.87 vs 47.76).
    - **Acceptance** drops: E_fs 0.321 → 0.292, random_freq 0.257 → 0.232.
    - The distinct-to-accepted ratio barely moves: 0.79 → 0.77 for E_fs, 0.92 → 0.89 for
      random_freq.
  - Unigram-sampled morphemes make planted answers un-English. Under a letter-bigram model fitted on
    the **dev pool**, they score −3.05 vs −2.64 nats per transition
    (`results/pilot_v2/f4_english_likeness.csv`).

**7. Dress rehearsal** (`configs/pilot_v2/rehearsal_16seeds.yaml`).
- **Setup:** r2's size-matched pseudo-pool with new seeds; 16 partitions × 6; 16 discovery seeds;
  all 5 arms.
  - Clean at `1ea7097`; 0 validation errors; 883 s on 6 workers.
  - Analysed with the pre-registered code. Re-analysis after the review's fixes passes the
    full-grid completeness check with unchanged results.
- **SD:** the observed between-cluster SD at 16 seeds is 0.177, slightly *below* the corrected
  predicted band of 0.185–0.210. That is consistent with the model, but weak evidence: the
  95% CI for a 16-cluster SD is about 0.13–0.28.
- **Results** (dev only, not a confirmatory result):
  - **Primary:** +0.273 [95% CI +0.172, +0.380], t p = 1.9e-5, 16/16 partitions positive.
  - **K = 20 guard:** +0.011 (p = 0.87).
  - **Secondaries:**
    - init main effect +0.231 (Holm p = 0.001)
    - surrogate main effect +0.122 (Holm p = 0.005)
    - interaction +0.045 (Holm p = 0.78)
    - D = 2000: +0.039 (Holm p = 0.78)

**8. Deployment rule** (`scripts/diversity_radius.py`, `results/pilot_v2_radius/`). Paired variants
of `size_matched_r0`, with discovery verified identical across variants.
- **Radius 0** (no reordering) lowers the primary contrast at K = 20: −0.34, p = 0.017.
- **Radius 2 or 3** does not raise it: K = 5 +0.01 (p = 0.63) and −0.01 (p = 0.87).
- **Shared-3-gram deferral:** K = 5 −0.06 (p = 0.38), but K = 20 +0.32 (p = 0.045, one of about
  20 uncorrected comparisons).
- **Shared-4-gram deferral:** no significant change.
- So radius 1 is kept.

**9. Protocol dry run** (`scripts/dryrun_confirm_v2.py`; `results/dryrun_v2/`; review E2 note 5.3).
- **What it exercised:** the *exact* confirmatory code path, on a sealed-format pools file whose two
  lists are both v2 **dev** categories:
  - `category_pool: all`;
  - verified pools loading;
  - seeds derived by the registration rule;
  - `confirm_*` seed validation;
  - the f1 extra-family requirement;
  - the full-grid completeness check;
  - labelling.
- **The protocol bug it found:** regenerating the burned list burned the configs' own seeds, which
  the validator then rejected. This is fixed (`c428b75`).
- **After the fix:**
  - Both runs are clean at `c428b75` with 0 validation errors, and their manifests record the
    pools-file sha256.
  - All 211 category ids in every split are dev ids.
  - The analysis is labelled NOT CONFIRMATORY, correctly, since the pools path is not the sealed
    file. The Holm family has 5 members.
- **Results** (dev only, 4 seeds): primary +0.187 (p = 0.034); f1 +0.337 (Holm p = 0.001).
- Like every v2 run, the dry run loaded the full lexicon file, but it built no environment from a
  confirmatory category.

**10. Protocol dry run v2** (`confirm_dryrun2_*`). It repeats item 9 with every round-2 fix in
place.
- **Setup:** seeds derived with a (stand-in) beacon; both runs clean at `9922743`.
- **What held:**
  - Each manifest anchors its 9 outputs by sha256, and the analysis verified them.
  - The exact test contexts and the full grid were checked, and all split ids are dev ids.
  - The run is labelled NOT CONFIRMATORY, the Holm family has 5 members, and the zero-answer count
    is reported (0 of 960).
  - **Relaunching the completed config is refused** once its seeds are burned.

## Limitations

- **Scope.** The result is conditional on the fixed dev pool (see Estimand). It does not cover
  discovery trained on other category sets.
- **Pilot dependence.** The pilot replicates share dev categories, so their spread understates the
  uncertainty. Power is therefore also reported at Δ = 0.10, the smallest effect of interest.
- **Training-side mismatch.** The pilots trained on larger categories than the confirmatory run
  will, so the planning effect may not transfer.
- **SD model.** It assumes independent seed noise, with a floor of 0.10 for the between-partition
  component. The most conservative row does not scale with seeds at all.
- **Synthetic only.** These results establish nothing about the real game (spec §2.11).

## Decisions (signed off by the user on 2026-11-29)

1. **Primary family: f3_mixed alone**, as specified above. Rejected alternatives: f1_fuzzy alone,
   which has a single fixed matcher; f1 and f3 as co-primaries with Holm at α = 0.025 each, which
   would give f3 power **0.98 at Δ = 0.15 and 0.72 at Δ = 0.10** (corrected).
2. **Size: 38 × 6 with 16 discovery seeds**, using all 228 sealed categories and leaving none in
   reserve.
3. **Planning effect 0.15, smallest effect of interest 0.10, and the K = 20 guard rule**, as
   specified under "Primary endpoint".
4. **Universal-string claims are not registered in v2.** The evidence for this choice:
   - **Oracle detection,** at C = 40 with the unigram reference, is 0.83–0.93
     (`results/universal_v3_reference/`).
   - **With strings that discovery actually found**, detection is only **0.05–0.25**, with Wilson
     upper bounds of 0.24–0.47 (`results/universal_v2_power/found_summary.csv`).
   - **Null calibration** degrades as C grows: 8/60 false claims at C = 80. So C = 40 passes partly
     for lack of power.
   - **Scope:** the oracle evidence is synthetic f4 only. In the found-string study, f1_fuzzy made
     0/20 claims everywhere. The 8/60 figure is from `results/universal_v2_power/oracle_summary.csv`,
     redesigned f4 p0 at m = 5; the v3 study peaks at 6/60.
5. **Deployment rule: the session-1 rule** (radius 1, validation-mean order, `deployment_rule:
   order`), which leaves the estimand unchanged. Answer-aware static selection is **not** part of
   this registration, as primary or secondary. On the f3 dev rehearsal at D = 8000 it added +0.048
   for E_fs (p = 0.085) and +0.010 for random_freq
   (`results/answer_aware/f3_rehearsal_16seeds_summary.csv`). Any analysis of it on confirmatory
   outputs would be exploratory.
6. **The registration and run protocol above is followed**, before any confirmatory run. The user
   approved pushing the registration commit to the public `origin` for its timestamp.

Items already done:
- `split_mode: pooled` (`87e1344`) and verified pools loading (`6254e4e`)
- the v2 pools (`4c6ccbb`)
- `seed_scope: partition` (`6b78bba`)
- the seed procedure (`173159d`; beacon and launch-time check `0c506e6`)
- the pre-registered analysis code with completeness checks, registration pins and integrity anchors (`f3e4bc0`, `0c506e6`)
- the dev-only pilots (`d00a00b` → `0a6977c`)
- the beacon round helper (`scripts/beacon_round.py`, `registration.target_beacon_round`; registration commit)

## Post-run disclosure, 2026-11-30 (after the confirmatory run and analysis; found by the independent audit)

- **What happened.** On 2026-11-29 at 20:45Z, after registration and before the run, the benchmark v3 builder (`427e038`, `scripts/build_lexicon.py` `_burn_sets`) read the v2 confirmatory categories' normalized member surfaces, question texts and ids.
- **Why it read them.** Only as a set-membership exclusion list, so that v3 shares nothing with v1 or v2. It printed and wrote nothing derived per category.
- **Why it was not disclosed earlier.** It is missing from the "Sealed-pool disclosure" above, which predates it.
- **Effect on v2: none.** It changed no v2 code, config or data, and no v2 confirmatory run or analysis read its output. See `docs/review_v2_confirmatory.md`, note n8.
