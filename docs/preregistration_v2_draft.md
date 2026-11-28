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

- **Lexicon:** v2 (`data/lexicons/oewn_categories_v2.jsonl`, 439 categories, sha256 `d73122c3…`).
- **Family:** `f3_mixed` with params `{lexicon: v2, category_pool: all, salt_question_ids: true}`.
- **Split:** `split_mode: pooled`, using the sealed pools file `data/lexicons/v2_pools.json`. Its hashes are verified on load.
  - **Train/val categories** come from the **dev** pool (211). The dev pool contains the 60 burned v1 categories; that is allowed, because they are training data.
  - **Test categories** for partition p are a **disjoint** slice of the **confirmatory** pool (228; no member shared with v1). The slices come from one fixed shuffle on the test-seed branch, so partitions are **independent clusters**.
- **Size: 25 partitions × 9 test categories = 225 of 228.**
  - **Planning effect:** 0.75 × the dev-only pilot effect.
    - The 0.75 factor allows for regression to the mean, and for confirmatory categories being smaller and harder. Random-string acceptance on f3 is 0.97% on the confirmatory pool vs. 2.0% on the dev pool, per Agent A3's calibration.
    - That effect is 0.42 points/question; the pilot SD is 0.64.
  - **Power** at α = 0.025, a conservative choice since a single primary contrast needs only α = 0.05:

    | Assumed effect | Power |
    |---|---|
    | Full pilot effect | 0.97 |
    | Planning effect (0.75×) | **0.81** |
    | Half the pilot effect | 0.43 |

    If the true effect is half the pilot's, this design is **underpowered**; that is a stated risk.
- **Budgets and K:**
  - D = 8000.
  - K = 5 is primary. K = 20 is the guard; the pilot found ≈ 0 there (+0.007).
- **Seeds:** a new `root_seed` and `test_seed`, chosen at registration and never used before. The pilot seeds 777001/777002 are excluded.
- **Leakage defenses:**
  - `salt_question_ids: true`
  - `near_duplicate_against: [train, val]`
  - the firewall and taint tests unchanged

## Evidence behind the numbers (dev pool only; the sealed pool was never touched)

**Dev-only pilot.** `configs/pilot_v2_f3.yaml` → `results/pilot_v2/run/`, manifest clean at `c173927`.
- Both pseudo-pools come from the v2 **dev** pool (`results/pilot_v2/pools_dev_only.json`).
- Pilot seeds were used, with 14 independent partitions × 6 test categories, D = 8000, 2 discovery seeds.

| Contrast | K | Δ per question | t p | clusters |
|---|---|---|---|---|
| E_fs − random_freq | 5 | +0.564 | 0.006 | 14 |
| E_fs − random_freq | 20 | +0.007 | 0.98 | 14 |
| E_uu − random_freq | 5 | −0.073 | 0.72 | 14 |
| E_fs − E_uu | 5 | +0.637 | 0.003 | 14 |

- Between-cluster SD of the primary contrast on independent partitions: **0.64**, about 1.6× the estimate from session-1's overlapping partitions.
- Full table: `results/power/power_v2_pilot.csv`.

## Open items before this can be registered

1. ~~Runner support for separate category pools with disjoint per-partition test slices.~~ **Done**: `split_mode: pooled` (`87e1344`).
2. ~~Final v2 counts.~~ **Done**: 228 confirmatory categories (`4c6ccbb`).
3. ~~Re-estimate between-cluster SD on independent partitions from a dev-pool pilot.~~ **Done** (above).
4. ~~Redesigned f4.~~ Available: `dose_mode: replace`, `match_lengths`, `base_language: random`, and runner `seed_scope: partition` for paired doses (`4c6ccbb`, `6b78bba`). **Not** used in the primary endpoint.
5. **User review and sign-off** on the contrast, the family, the 25 × 9 size, the planning effect, and the K = 20 guard. Then commit the final version with the new seeds *before* any confirmatory run.
