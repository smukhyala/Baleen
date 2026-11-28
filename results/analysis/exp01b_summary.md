Question: does evolutionary search add value once it starts from the same frequency prior as the strongest baseline? `evolution_freqinit` seeds the initial population and immigrants from the English letter-frequency generator (mutations unchanged). Same seeds as Exp-1, so shared methods reproduce Exp-1 exactly (checked below). Holm across all Exp-1b contrasts (cluster-level t-test p).

**Contrasts at K = 5 (Δ episode score per question, [95% CI]).**

| family | variant | D | a | b | Δ [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|
| f1_fuzzy | base | 2000 | evolution_freqinit | evolution | 0.97 [0.37, 1.59] | 1 |
| f1_fuzzy | base | 2000 | evolution_freqinit | random_freq | 0.3 [-0.35, 0.92] | 1 |
| f1_fuzzy | base | 2000 | evolution_freqinit_surrogate | random_freq | 0.25 [-0.46, 0.8] | 1 |
| f1_fuzzy | base | 2000 | evolution_surrogate | random_freq | -0.57 [-1.01, -0.21] | 1 |
| f1_fuzzy | base | 8000 | evolution_freqinit | evolution | 0.55 [0.25, 0.82] | 0.951 |
| f1_fuzzy | base | 8000 | evolution_freqinit | random_freq | -0.13 [-0.6, 0.41] | 1 |
| f1_fuzzy | base | 8000 | evolution_freqinit_surrogate | random_freq | 0.69 [-0.28, 2.11] | 1 |
| f1_fuzzy | base | 8000 | evolution_surrogate | random_freq | -0.0 [-0.48, 0.51] | 1 |
| f3_mixed | base | 2000 | evolution_freqinit | evolution | 1.03 [0.78, 1.3] | 0.0334 |
| f3_mixed | base | 2000 | evolution_freqinit | random_freq | -0.03 [-0.31, 0.26] | 1 |
| f3_mixed | base | 2000 | evolution_freqinit_surrogate | random_freq | 0.08 [-0.38, 0.49] | 1 |
| f3_mixed | base | 2000 | evolution_surrogate | random_freq | -0.61 [-1.0, -0.14] | 1 |
| f3_mixed | base | 8000 | evolution_freqinit | evolution | 0.42 [-0.02, 0.8] | 1 |
| f3_mixed | base | 8000 | evolution_freqinit | random_freq | 0.37 [-0.04, 0.77] | 1 |
| f3_mixed | base | 8000 | evolution_freqinit_surrogate | random_freq | 0.75 [0.41, 1.06] | 0.396 |
| f3_mixed | base | 8000 | evolution_surrogate | random_freq | 0.76 [0.12, 1.21] | 1 |
| f4_latent | p_shared=0.0 | 2000 | evolution_freqinit | evolution | 1.29 [0.83, 1.77] | 0.000362 |
| f4_latent | p_shared=0.0 | 2000 | evolution_freqinit | random_freq | -0.13 [-0.62, 0.38] | 1 |
| f4_latent | p_shared=0.0 | 2000 | evolution_freqinit_surrogate | random_freq | 0.35 [-0.23, 0.92] | 1 |
| f4_latent | p_shared=0.0 | 2000 | evolution_surrogate | random_freq | -0.31 [-0.85, 0.26] | 1 |
| f4_latent | p_shared=0.0 | 8000 | evolution_freqinit | evolution | 0.57 [0.18, 1.0] | 0.477 |
| f4_latent | p_shared=0.0 | 8000 | evolution_freqinit | random_freq | 0.55 [0.1, 0.97] | 0.618 |
| f4_latent | p_shared=0.0 | 8000 | evolution_freqinit_surrogate | random_freq | 1.25 [0.72, 1.85] | 0.0068 |
| f4_latent | p_shared=0.0 | 8000 | evolution_surrogate | random_freq | 1.04 [0.62, 1.47] | 0.000521 |
| f4_latent | p_shared=0.4 | 2000 | evolution_freqinit | evolution | 1.54 [1.17, 1.95] | <1e-4 |
| f4_latent | p_shared=0.4 | 2000 | evolution_freqinit | random_freq | 0.33 [-0.09, 0.76] | 1 |
| f4_latent | p_shared=0.4 | 2000 | evolution_freqinit_surrogate | random_freq | 0.66 [0.22, 1.15] | 0.434 |
| f4_latent | p_shared=0.4 | 2000 | evolution_surrogate | random_freq | -0.31 [-0.88, 0.27] | 1 |
| f4_latent | p_shared=0.4 | 8000 | evolution_freqinit | evolution | 0.47 [0.02, 0.93] | 1 |
| f4_latent | p_shared=0.4 | 8000 | evolution_freqinit | random_freq | 0.1 [-0.37, 0.58] | 1 |
| f4_latent | p_shared=0.4 | 8000 | evolution_freqinit_surrogate | random_freq | 0.51 [0.05, 1.0] | 1 |
| f4_latent | p_shared=0.4 | 8000 | evolution_surrogate | random_freq | 0.5 [0.1, 0.9] | 0.88 |

**Cross-config reproduction check** (episode scores of methods shared with Exp-1; 0 mismatches expected).

| family | variant | method | matched rows | mismatches |
|---|---|---|---|---|
| f1_fuzzy | base | random_uniform | 48600 | 0 |
| f1_fuzzy | base | random_freq | 48600 | 0 |
| f1_fuzzy | base | evolution | 48600 | 0 |
| f1_fuzzy | base | evolution_surrogate | 48600 | 0 |
| f3_mixed | base | random_uniform | 48600 | 0 |
| f3_mixed | base | random_freq | 48600 | 0 |
| f3_mixed | base | evolution | 48600 | 0 |
| f3_mixed | base | evolution_surrogate | 48600 | 0 |
| f4_latent | p_shared=0.0 | random_uniform | 32400 | 0 |
| f4_latent | p_shared=0.0 | random_freq | 32400 | 0 |
| f4_latent | p_shared=0.0 | evolution | 32400 | 0 |
| f4_latent | p_shared=0.0 | evolution_surrogate | 32400 | 0 |
| f4_latent | p_shared=0.4 | random_uniform | 32400 | 0 |
| f4_latent | p_shared=0.4 | random_freq | 32400 | 0 |
| f4_latent | p_shared=0.4 | evolution | 32400 | 0 |
| f4_latent | p_shared=0.4 | evolution_surrogate | 32400 | 0 |
