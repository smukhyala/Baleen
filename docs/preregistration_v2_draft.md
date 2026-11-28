# DRAFT pre-registration v2: does search add value beyond a letter-frequency prior?

> **Status: DRAFT for review. NOT registered, and no confirmatory run is permitted under it.**
> Registration requires the user's sign-off on the decisions listed at the end. After that we
> commit the final version with fresh seeds, and only then run on the sealed pool. Every input
> below comes from session 1, which is exploratory and on a burned split, or from **dev-pool-only**
> pilots. The sealed confirmatory pool has never been queried.

## Question

Session 1 found that:

- Evolution beats *uniform* random search (pre-registered H2).
- Evolution loses to *frequency-weighted* random search.
- With a larger budget, there are mixed post-hoc signs that surrogate-assisted evolution seeded with
  the frequency prior beats that prior (Exp-1b).

The confirmatory question: **with an equal discovery budget, does input-space search improve
held-out reward over a simple English letter-frequency prior?**

## Design: 2×2 plus baseline

| Arm | Initial population / immigrants | Surrogate pre-screening |
|---|---|---|
| E-uu | uniform | off |
| E-us | uniform | on (logreg) |
| E-fu | frequency-weighted | off |
| E-fs | frequency-weighted | on |
| **baseline** | `random_search` with the `freq_weighted` generator | — |

- Evolution params are `pop 16, offspring 32, immigrants 0.25`, frozen in session 1.
- Deployment order uses `pool_diversity_radius = 1`.
- The static regime is used throughout.

## Primary endpoint (one contrast)

- **Contrast:** Δ = episode_score(E-fs) − episode_score(baseline), at K = 5, D = 8000, on **f3_mixed**.
  - The matcher is hidden and drawn per environment, which makes this the closest synthetic analogue
    of an unknown real system.
- **Unit of analysis:** the partition.
  - Each partition's paired difference is averaged over its 16 discovery seeds × 10 test
    environments × 6 test categories.
- **Test:** a two-sided one-sample t-test on the 38 per-partition means (df = 37), at **α = 0.05**.
  - Also reported: the hierarchical cluster bootstrap CI and a Monte-Carlo sign-flip p.
- **Decision:**
  - **supported** if p < 0.05 and Δ > 0
  - **contradicted** if p < 0.05 and Δ < 0
  - otherwise **inconclusive**
- **Guard:** the same contrast at K = 20. If that is significantly negative (p < 0.05), the conclusion
  must say the effect depends on K.

## Secondary analyses (Holm-corrected as one family; exploratory status otherwise)

1. 2×2 effects on f3_mixed at K = 5, D = 8000: the initialization main effect, the surrogate main
   effect, and their interaction.
2. The primary contrast at D = 2000 (budget dependence). The pilots show ≈ 0 or negative at D = 2000.
3. The primary contrast on **f1_fuzzy v2**, run separately on the same confirmatory pool with its own
   seeds. It is not independent of the primary, because it uses the same test categories.

The redesigned f4 is **exploratory only**, for the reasons in the pilot section.

## Data and splits

- **Lexicon:** v2 (`data/lexicons/oewn_categories_v2.jsonl`, 439 categories, sha256 `d73122c3…`).
- **Family:** `f3_mixed` with params `{lexicon: v2, category_pool: all, salt_question_ids: true}`.
- **Split:** `split_mode: pooled`, using the sealed `data/lexicons/v2_pools.json` (its hashes are
  verified on load).
  - Train/val categories come from the **dev** pool (211).
  - The test categories for partition p are a **disjoint** 6-category slice of the **confirmatory**
    pool (228, with no member shared with v1).
  - **38 partitions × 6 = all 228 confirmatory categories, each used exactly once**
    (pinned by `tests/data/test_splits.py::test_pooled_split_exact_fit_uses_every_confirmatory_category_once`).
  - Partitions share no test category. They do draw train/val from the same dev pool, so they are
    not fully independent (see Limitations).
- **Replication:** 16 discovery seeds per (partition, arm, D), and 10 test environments per
  partition. `n_envs: {train: 10, val: 5, test: 10}`.
- **Budgets and K:** D ∈ {2000, 8000}, K ∈ {5, 20}.
- **Seeds:** a new `root_seed` and `test_seed`, chosen at registration. Seeds that must never be used:
  - 20261127 and 31415926 (session 1)
  - 777001/777002 (first pilot)
  - 7771xx/7772xx (f3 pilot replicates)
  - 7773xx/7774xx (secondary pilots)
- **Leakage defenses:**
  - `salt_question_ids: true`
  - `near_duplicate_against: [train, val]`
  - firewall and taint tests unchanged
- **Compute:** 38 partitions × 5 arms × 16 seeds × 2 budgets = 6,080 discovery units. The pilots ran
  320 units in about 80 s on 6 workers, so this is roughly 25–30 minutes.

## Evidence behind the numbers (dev pool only; the sealed pool was never touched)

All pilot results are committed under `results/pilot_v2/` and `results/pilot_v2_secondary/`,
produced by `scripts/pilot_v2.py`. Every pilot manifest is clean (`dirty: false`) and reports 0
validation errors. Pseudo-pools are carved from the **dev** pool only. The `size_matched` mode reads
only the confirmatory pool's member **counts**, so that its pseudo-test categories match the real
test difficulty (mean 22.1 vs 22.2 members; dev mean 51.5).

**1. The first pilot was an optimistic draw.**
- The first pilot (`configs/pilot_v2_f3.yaml`; random pseudo-pools; 14 partitions; seeds 0–1)
  estimated +0.564 (p = 0.006). The previous draft planned on 0.75× that.
- Six fresh replicates (16 partitions × 6 categories, 2 seeds; `results/pilot_v2/replicates.csv`)
  gave, for E_fs − random_freq at K = 5, D = 8000:

  | Pseudo-pools | Replicate effects | Mean | Pooled between-cluster SD | Replicates with p < 0.05 |
  |---|---|---|---|---|
  | random | +0.080, +0.204, +0.408 | +0.231 | 0.65 | 1 of 3 |
  | size-matched | +0.304, +0.193, +0.174 | +0.224 | 0.45 | 1 of 3 |

**2. Almost all of the variance is discovery randomness** (`size_matched_r0_wide`: the r0 superset
with 30 test environments and 4 discovery seeds).
- The (10 envs, 2 seeds) subset reproduces `size_matched_r0` exactly: 7,680 rows, 0 mismatches.
- **Per-seed effects** (`variance_per_seed.csv`): +0.42, +0.11, −0.04, +0.03.
- **Between-cluster SD** (`variance_levers.csv`):
  - It falls from 0.42 to 0.22 when going from 2 to 4 seeds.
  - It barely moves when going from 10 to 30 test environments (0.42 → 0.39).
- The within-partition seed variance is 0.424. The implied between-partition component is about 0
  (`design_power_inputs.json`).
- So more discovery seeds, which cost no confirmatory categories, is the lever that matters.
  The seed-0 runs in every early pilot explain much of the optimism.

**3. Planning effect: 0.15.** The seed-weighted mean of all size-matched estimates is +0.158.

**4. Power** (`results/pilot_v2/design_power.csv`, α = 0.05, two-sided):

| Design | SD assumption | Power at Δ = 0.15 | Power at Δ = 0.10 |
|---|---|---|---|
| 25 × 9, 2 seeds (previous draft) | seed-scaled, floor 0.10 | 0.33 | 0.17 |
| 38 × 6, 8 seeds | seed-scaled, floor 0.10 | 0.95 | 0.67 |
| **38 × 6, 16 seeds (proposed)** | seed-scaled, floor 0.10 | **0.997** | **0.88** |
| 38 × 6, 16 seeds | most conservative: observed 4-seed SD 0.257, no further scaling | 0.94 | 0.65 |

**5. Guard and budget.**
- **K = 20:** size-matched effects were +0.135, +0.056, +0.105 with 2 seeds, and +0.108 with 4 seeds.
  None is negative.
- **D = 2000:** +0.174, +0.005, +0.047, i.e. search needs budget.

**6. Secondary families** (`results/pilot_v2/secondary_families.csv`).
- **f1_fuzzy v2** (size-matched, 3 replicates): +0.307 (p = 0.008), +0.366 (p = 0.013),
  +0.145 (p = 0.31).
- **Redesigned f4** (`dose_mode: replace`, `match_lengths`, paired doses via `seed_scope: partition`):
  - The planted dose **lowers** both methods' scores (random_freq −0.69 at K = 5, p = 0.046).
  - The search-vs-prior gap does not move with the dose (+0.13, p = 0.78).
  - The between-cluster SD is 1.2–3.0.
  - It is unsuitable for confirmatory use.
  - **Mechanism** (`results/pilot_v2/f4_dose_mechanism.csv`): it is **not** crowding.
    - The oracle upper bound is unchanged (47.87 vs 47.76 at K = 5), and so is the duplicate ratio.
    - **Acceptance** drops instead: E_fs 0.321 → 0.292, random_freq 0.257 → 0.232. Planted answers
      are harder for English-prior strings to hit at all.
    - The cause is supported (`scripts/f4_dose_diagnostic.py`, `results/pilot_v2/f4_english_likeness.csv`).
      The morphemes are sampled letter by letter from unigram frequencies, so planted members are
      much less English-like.
      - Under an English letter-bigram model, planted members score −3.05 nats per transition,
        against −2.64 for unplanted members and −2.64 at p = 0, at matched lengths. The model is
        fitted on the dev pool only.
      - So the dose confounds shared structure with un-English answers. This is an environment
        design flaw, not an agent property.

**7. Dress rehearsal of the proposed design** (`configs/pilot_v2/rehearsal_16seeds.yaml`).
- **Setup:** 16 partitions × 6 size-matched dev categories, 16 discovery seeds, all 5 arms, new pilot
  seeds. Clean at `1ea7097`; 0 validation errors; 15 minutes on 6 workers. It ran through the
  pre-registered analysis code, `scripts/analyze_confirm_v2.py`. Output is in
  `results/pilot_v2/rehearsal_16seeds/analysis/` and `results/pilot_v2/rehearsal_check.csv`.
- **The power model holds out of sample.** The observed between-cluster SD at 16 seeds is **0.177**,
  inside the predicted 0.163 (floor 0) to 0.191 (floor 0.10).
- **Results** (dev only, not a confirmatory result):
  - **Primary:** +0.273 [95% CI +0.172, +0.380], t p = 1.9e-5, 16/16 partitions positive.
  - **K = 20 guard:** +0.011, p = 0.87.
  - **Secondaries:**
    - init main effect +0.231 (Holm p = 0.001)
    - surrogate main effect +0.122 (Holm p = 0.005)
    - interaction +0.045 (Holm p = 0.78)
    - D = 2000: +0.039 (Holm p = 0.78)
- **The planning effect stays at 0.15.** This pseudo-pool overlaps the earlier size-matched
  replicates. Raising the plan after a favourable draw is the error that the first pilot exposed.

**8. Deployment diversity radius** (`scripts/diversity_radius.py`, `results/pilot_v2_radius/`).
- **Design:** paired variants of `size_matched_r0`. Discovery is verified identical across radii, so only the deployment order differs.
- **Keeping `pool_diversity_radius = 1` is supported:**
  - Radius 0 (no reordering) lowers the primary contrast at K = 20 (−0.34, p = 0.017) and on the synthetic f4 v3 runs.
  - Radius 2 or 3 does not raise it (K = 5: +0.01, p = 0.63; −0.01, p = 0.87).
  - Shared-substring deferral (`pool_diversity_ngram` 3 or 4) does not raise it at K = 5 either (−0.06, p = 0.38; 0.00).

## Limitations

- **Partitions are not fully independent.**
  - Partitions share no test category, but their train/val categories come from the same dev pool,
    so discovery runs see overlapping training categories.
  - The t-test treats partitions as independent. The bootstrap and sign-flip analyses share this
    assumption.
- **The pilot replicates are not independent of one another.**
  - The size-matched replicates reuse many of the same small dev categories, so the spread across
    replicates understates the real uncertainty.
  - The planning effect therefore sits slightly below the pooled estimate, and power is also
    reported at 0.10.
- **The seed-scaling SD model assumes seed noise is independent.**
  - We assume an extra floor of 0.10 for the between-partition component.
  - The most conservative row does not scale with seeds at all.
- **Synthetic results do not establish anything about the real game** (spec §2.11).

## Decisions needed from the user before registration

1. **Primary family.** We recommend **f3_mixed alone**, as specified above. The alternatives:
   - f1_fuzzy alone: its pilot effect is slightly larger, but it has a single fixed matcher.
   - f1 and f3 as co-primaries with Holm at α = 0.025 each. At 16 seeds, f3's power is then
     0.99 at Δ = 0.15 and 0.81 at Δ = 0.10.
2. **Size:** 38 × 6 with 16 discovery seeds, using all 228 confirmatory categories (recommended),
   or something smaller.
3. **Planning effect** of 0.15, and the K = 20 guard rule.
4. **Optional: universal-string claims.** This is not in the design above.
   - If wanted, pre-specify criterion v2 with the **unigram** reference, scored on 40 pre-specified
     confirmatory categories with a tested set of m = 20 (or 5). These categories are untouched by
     any selection step.
   - That is the only configuration that met both targets in Agent B4's synthetic power study:
     oracle detection 0.83–0.93, every null ≤ 0.05 (`results/universal_v2_power/`,
     `results/universal_v3_reference/`).
   - It is synthetic evidence only (f4). Larger C inflates false claims, and the bigram reference
     tried so far loses detection.
5. **Deployment rule.** The design fixes the session-1 rule (`pool_diversity_radius = 1`, validation-mean order).
   - Answer-aware static selection, which uses validation answer ids to avoid answer collisions, adds about +0.05 per question to E_fs on f3 dev and about 0 to random_freq (`results/answer_aware/`). It would therefore *widen* the primary contrast.
   - Keep the fixed rule (recommended: it leaves the estimand unchanged), or pre-specify the answer-aware rule as a secondary analysis.
6. Then commit the final version with the new seeds, **before** any confirmatory run.

Items already done:
- `split_mode: pooled` (`87e1344`)
- the v2 pools (`4c6ccbb`)
- `seed_scope: partition` (`6b78bba`)
- the dev-only pilots (`d00a00b`, `c08b5c5`, `b4dc203`, and this revision)
