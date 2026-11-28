Design: equal K per question for every arm; evolution pool (D = 2000); f3_mixed (matcher drawn per env from H54) is the target family; f1_fuzzy (fixed matcher) and f4_latent (p_shared = 0.4) are included as additional settings. `sysid_dedup` skips pool strings that the matcher posterior predicts would autocorrect to an already-credited answer; probes are ordinary submissions spent once per run on diagnostic perturbations of the first accepted input. Holm across all Exp-5 contrasts (cluster-level t-test p; clusters = category partitions or worlds).

**Contrasts (Δ episode score per question, [95% CI]).**

| family | K | contrast | Δ [95% CI] | p (Holm) |
|---|---|---|---|---|
| f1_fuzzy | 5 | sysid dedup (no probes) vs fixed ranking | 0.0 [-0.02, 0.02] | 1 |
| f1_fuzzy | 5 | sysid dedup + 3 EIG probes vs greedy base | -0.06 [-0.13, 0.0] | 1 |
| f1_fuzzy | 5 | sysid dedup vs greedy base | 0.04 [0.01, 0.07] | 0.0799 |
| f1_fuzzy | 5 | distance-aware vs constant pi_new | 0.0 [0.0, 0.0] | 1 |
| f1_fuzzy | 5 | EIG vs random probes (both with dedup) | -0.0 [-0.03, 0.03] | 1 |
| f1_fuzzy | 5 | sysid dedup + 3 random probes vs fixed ranking | -0.11 [-0.16, -0.07] | 0.0879 |
| f1_fuzzy | 5 | sysid dedup + 3 EIG probes vs fixed ranking | -0.12 [-0.18, -0.05] | 0.612 |
| f1_fuzzy | 10 | sysid dedup + 3 EIG probes vs greedy base | 0.0 [-0.07, 0.06] | 1 |
| f1_fuzzy | 10 | sysid dedup vs greedy base | -0.01 [-0.05, 0.03] | 1 |
| f1_fuzzy | 10 | distance-aware vs constant pi_new | 0.01 [0.0, 0.02] | 1 |
| f1_fuzzy | 10 | EIG vs random probes (both with dedup) | 0.01 [-0.03, 0.05] | 1 |
| f1_fuzzy | 10 | sysid dedup + 3 random probes vs fixed ranking | 0.06 [0.02, 0.1] | 0.269 |
| f1_fuzzy | 10 | sysid dedup + 3 EIG probes vs fixed ranking | 0.07 [0.03, 0.12] | 0.0976 |
| f1_fuzzy | 10 | sysid dedup (no probes) vs fixed ranking | 0.06 [0.03, 0.09] | 0.546 |
| f1_fuzzy | 20 | sysid dedup vs greedy base | 0.05 [-0.01, 0.12] | 1 |
| f1_fuzzy | 20 | sysid dedup (no probes) vs fixed ranking | -0.05 [-0.1, -0.01] | 1 |
| f1_fuzzy | 20 | distance-aware vs constant pi_new | 0.0 [0.0, 0.02] | 1 |
| f1_fuzzy | 20 | EIG vs random probes (both with dedup) | 0.01 [-0.03, 0.05] | 1 |
| f1_fuzzy | 20 | sysid dedup + 3 random probes vs fixed ranking | -0.07 [-0.14, 0.01] | 1 |
| f1_fuzzy | 20 | sysid dedup + 3 EIG probes vs fixed ranking | -0.06 [-0.15, 0.02] | 1 |
| f1_fuzzy | 20 | sysid dedup + 3 EIG probes vs greedy base | 0.08 [0.01, 0.15] | 1 |
| f3_mixed | 5 | sysid dedup (no probes) vs fixed ranking | 0.11 [0.04, 0.19] | 1 |
| f3_mixed | 5 | sysid dedup + 3 EIG probes vs fixed ranking | -0.02 [-0.11, 0.06] | 1 |
| f3_mixed | 5 | sysid dedup + 3 EIG probes vs greedy base | -0.02 [-0.19, 0.12] | 1 |
| f3_mixed | 5 | sysid dedup vs greedy base | 0.11 [-0.02, 0.27] | 1 |
| f3_mixed | 5 | distance-aware vs constant pi_new | 0.0 [0.0, 0.0] | 1 |
| f3_mixed | 5 | EIG vs random probes (both with dedup) | -0.04 [-0.07, -0.01] | 0.464 |
| f3_mixed | 5 | sysid dedup + 3 random probes vs fixed ranking | 0.01 [-0.06, 0.1] | 1 |
| f3_mixed | 10 | sysid dedup + 3 EIG probes vs greedy base | 0.07 [-0.06, 0.22] | 1 |
| f3_mixed | 10 | sysid dedup vs greedy base | 0.21 [0.06, 0.4] | 1 |
| f3_mixed | 10 | distance-aware vs constant pi_new | 0.0 [0.0, 0.0] | 1 |
| f3_mixed | 10 | EIG vs random probes (both with dedup) | -0.04 [-0.08, -0.01] | 1 |
| f3_mixed | 10 | sysid dedup + 3 random probes vs fixed ranking | 0.09 [-0.03, 0.22] | 1 |
| f3_mixed | 10 | sysid dedup + 3 EIG probes vs fixed ranking | 0.05 [-0.06, 0.17] | 1 |
| f3_mixed | 10 | sysid dedup (no probes) vs fixed ranking | 0.17 [0.05, 0.3] | 1 |
| f3_mixed | 20 | sysid dedup + 3 EIG probes vs fixed ranking | 0.17 [-0.03, 0.41] | 1 |
| f3_mixed | 20 | sysid dedup (no probes) vs fixed ranking | 0.2 [0.02, 0.41] | 1 |
| f3_mixed | 20 | sysid dedup + 3 EIG probes vs greedy base | 0.27 [0.08, 0.51] | 0.986 |
| f3_mixed | 20 | sysid dedup vs greedy base | 0.37 [0.16, 0.63] | 0.568 |
| f3_mixed | 20 | distance-aware vs constant pi_new | 0.0 [0.0, 0.0] | 1 |
| f3_mixed | 20 | EIG vs random probes (both with dedup) | -0.04 [-0.08, -0.0] | 1 |
| f3_mixed | 20 | sysid dedup + 3 random probes vs fixed ranking | 0.21 [0.02, 0.45] | 1 |
| f4_latent | 5 | sysid dedup (no probes) vs fixed ranking | 0.12 [0.03, 0.23] | 1 |
| f4_latent | 5 | sysid dedup + 3 EIG probes vs fixed ranking | -0.09 [-0.24, 0.08] | 1 |
| f4_latent | 5 | sysid dedup + 3 random probes vs fixed ranking | -0.07 [-0.22, 0.07] | 1 |
| f4_latent | 5 | EIG vs random probes (both with dedup) | -0.01 [-0.08, 0.06] | 1 |
| f4_latent | 5 | distance-aware vs constant pi_new | 0.0 [0.0, 0.0] | 1 |
| f4_latent | 5 | sysid dedup vs greedy base | 0.21 [0.05, 0.41] | 0.792 |
| f4_latent | 5 | sysid dedup + 3 EIG probes vs greedy base | -0.11 [-0.35, 0.11] | 1 |
| f4_latent | 10 | sysid dedup (no probes) vs fixed ranking | 0.28 [0.1, 0.51] | 0.546 |
| f4_latent | 10 | sysid dedup + 3 EIG probes vs fixed ranking | 0.08 [-0.07, 0.26] | 1 |
| f4_latent | 10 | sysid dedup + 3 random probes vs fixed ranking | 0.07 [-0.07, 0.23] | 1 |
| f4_latent | 10 | EIG vs random probes (both with dedup) | 0.01 [-0.06, 0.08] | 1 |
| f4_latent | 10 | distance-aware vs constant pi_new | -0.0 [-0.02, 0.0] | 1 |
| f4_latent | 10 | sysid dedup vs greedy base | 0.42 [0.14, 0.78] | 0.729 |
| f4_latent | 10 | sysid dedup + 3 EIG probes vs greedy base | 0.24 [-0.01, 0.54] | 1 |
| f4_latent | 20 | sysid dedup (no probes) vs fixed ranking | 0.32 [0.04, 0.63] | 1 |
| f4_latent | 20 | sysid dedup + 3 EIG probes vs fixed ranking | 0.22 [-0.01, 0.49] | 1 |
| f4_latent | 20 | sysid dedup + 3 random probes vs fixed ranking | 0.21 [0.0, 0.48] | 1 |
| f4_latent | 20 | EIG vs random probes (both with dedup) | 0.0 [-0.06, 0.06] | 1 |
| f4_latent | 20 | distance-aware vs constant pi_new | -0.0 [-0.02, 0.0] | 1 |
| f4_latent | 20 | sysid dedup vs greedy base | 0.5 [0.21, 0.87] | 0.258 |
| f4_latent | 20 | sysid dedup + 3 EIG probes vs greedy base | 0.4 [0.14, 0.75] | 0.452 |

**Headroom: share of submissions that repeated an already-credited answer** (the most deduplication can recover).

| family | K | policy | repeats (% of submissions) |
|---|---|---|---|
| f3_mixed | 5 | dedup | 0.04 |
| f3_mixed | 5 | fixed_ranking | 1.58 |
| f3_mixed | 5 | greedy | 2.78 |
| f3_mixed | 5 | greedy_dedup | 0.06 |
| f3_mixed | 10 | dedup | 0.04 |
| f3_mixed | 10 | fixed_ranking | 2.48 |
| f3_mixed | 10 | greedy | 4.00 |
| f3_mixed | 10 | greedy_dedup | 0.05 |
| f3_mixed | 20 | dedup | 0.03 |
| f3_mixed | 20 | fixed_ranking | 3.15 |
| f3_mixed | 20 | greedy | 4.80 |
| f3_mixed | 20 | greedy_dedup | 0.02 |
| f1_fuzzy | 5 | dedup | 0.00 |
| f1_fuzzy | 5 | fixed_ranking | 0.53 |
| f1_fuzzy | 5 | greedy | 1.15 |
| f1_fuzzy | 5 | greedy_dedup | 0.00 |
| f1_fuzzy | 10 | dedup | 0.00 |
| f1_fuzzy | 10 | fixed_ranking | 1.09 |
| f1_fuzzy | 10 | greedy | 1.79 |
| f1_fuzzy | 10 | greedy_dedup | 0.00 |
| f1_fuzzy | 20 | dedup | 0.00 |
| f1_fuzzy | 20 | fixed_ranking | 1.20 |
| f1_fuzzy | 20 | greedy | 1.86 |
| f1_fuzzy | 20 | greedy_dedup | 0.00 |
| f4_latent | 5 | dedup | 0.04 |
| f4_latent | 5 | fixed_ranking | 2.07 |
| f4_latent | 5 | greedy | 3.39 |
| f4_latent | 5 | greedy_dedup | 0.09 |
| f4_latent | 10 | dedup | 0.04 |
| f4_latent | 10 | fixed_ranking | 3.03 |
| f4_latent | 10 | greedy | 4.78 |
| f4_latent | 10 | greedy_dedup | 0.08 |
| f4_latent | 20 | dedup | 0.08 |
| f4_latent | 20 | fixed_ranking | 3.80 |
| f4_latent | 20 | greedy | 5.36 |
| f4_latent | 20 | greedy_dedup | 0.08 |

Scope: Exp-5 covers well-specified (f3_mixed, f4) and fixed-matcher (f1) families only. It has **no misspecified family** (f3_misspec), where Exp-3 found the posterior overconfident; wrong skips there are H5's main untested risk.

