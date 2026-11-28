# DRAFT pre-registration v2: does search add value beyond a letter-frequency prior?

> **Status: DRAFT for review. NOT registered, and no test-split run is permitted under it.**
> Registration requires the user's sign-off, a commit of the final version, and only then the
> confirmatory run. Every input below comes from session 1, which is exploratory and on a
> burned split. Sources: `docs/results/session1.md`, `results/power/power_v2.md`,
> `docs/review_session1.md`.

## Question

Session 1 found three things:
- Evolution beats *uniform* random search (pre-registered H2).
- Evolution loses to *frequency-weighted* random search.
- With a larger budget there are mixed, post-hoc signs that surrogate-assisted evolution beats that prior (Exp-1b).

The confirmatory question: **with an equal discovery budget, does input-space search improve held-out reward over a simple English letter-frequency prior?**

## Design: 2×2 plus baseline

| Arm | Initial population / immigrants | Surrogate pre-screening |
|---|---|---|
| E-uu | uniform | off |
| E-us | uniform | on (logreg) |
| E-fu | frequency-weighted | off |
| E-fs | frequency-weighted | on |
| **baseline** | `random_search` with `freq_weighted` generator | — |

- **Fixed settings:** evolution params `pop 16, offspring 32, immigrants 0.25` (frozen in session 1); deployment order `pool_diversity_radius = 1`.
- **Budgets:** D = 8000 for every arm.
- **Static regime:** K = 5 is primary; K = 20 is a guard.

## Primary endpoint (single contrast, no multiplicity)

- **Contrast:** Δ = episode_score(E-fs) − episode_score(baseline), K = 5, D = 8000, on **f3_mixed**.
  - **Why f3_mixed alone:** it is the only family with adequate power under conservative assumptions (`results/power/power_v2.md`).
- **Test:** two-sided one-sample t-test on per-partition mean paired differences (df = partitions − 1).
  - The partitions will now be **independent**, because each has disjoint test categories (below).
  - Also report the hierarchical cluster bootstrap CI and an exact or Monte-Carlo sign-flip p.
- **Decision:**
  - **supported** if p < 0.05 and Δ > 0
  - **contradicted** if p < 0.05 and Δ < 0
  - otherwise **inconclusive**
- **Guard:** report the same contrast at K = 20. If it is significantly negative (p < 0.05), the conclusion must say the effect depends on K.

## Secondary analyses (Holm-corrected as one family)

- The other 2×2 contrasts on f3_mixed: the main effects of initialization and surrogate, and their interaction.
- The primary contrast on f1_fuzzy and on the redesigned f4. These are **underpowered by design**; see the power table.
- D ∈ {2000, 8000} budget dependence.

## Data and splits (all new)

- **Lexicon:** v2 (`data/lexicons/oewn_categories_v2.jsonl`), using its **sealed confirmatory pool** (`data/lexicons/v2_pools.json`).
  - The pool contains no category that overlaps any session-1 category.
  - Its hash is recorded in `v2_pools.manifest.json`.
- **Train/val categories** come from the v2 **dev** pool, shared across partitions.
- **Test categories** for partition p are a **disjoint** slice of the confirmatory pool. Partitions share no test categories, which makes them independent clusters. This needs the runner feature "test categories from a separate pool, sliced per partition"; see Open items.
- **Number of partitions: ≥ 27.**
  - Power ≥ 80% at α = 0.025 requires 27 partitions under the most conservative scenario (half effect, SD × 1.5).
  - With 6 test categories per partition, that needs ≥ 162 confirmatory categories.
- **Seeds:** a new `root_seed` and a new `test_seed`, never used before.
- **Leakage defenses:**
  - `salt_question_ids: true`
  - `near_duplicate_against: [train, val]`
  - the session-1 firewall and taint tests unchanged

## Allowed before registration (dev pool only)

- The calibration gate on train environments.
- Design pilots on fresh **dev-pool** validation instances, for example to confirm acceptance rates in the 1–15% band.
- Bandit-prior tuning (Agent C2) and universal-criterion v2 calibration (Agent B3) do not affect this endpoint.

## Open items before this can be registered

1. A runner feature: separate category pools per split, with disjoint test slices per partition.
2. Final v2 category counts. The confirmatory pool must support ≥ 27 × 6 test categories.
3. Re-estimate between-cluster SD on independent partitions from a dev-pool pilot, then recompute power.
4. A redesigned f4 (morpheme replacement, matched lengths, equalized exclusion, a non-English null), if it is included as a secondary family.
5. User review and sign-off.
