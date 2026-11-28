Fairness fix for Exp-2: the reward model is fit on discovery (train) AND rerank (validation) evaluations (`reward_model_phases: [discovery, rerank]`), so model-based policies see the same validation information that `fixed_ranking` uses. Holm across all Exp-2b contrasts (cluster-level t-test p).

| family | K | contrast | Δ [95% CI] | p (Holm) |
|---|---|---|---|---|
| f1_fuzzy | 1 | H3 (fair info): model ranking vs empirical ranking | -0.0 [-0.12, 0.15] | 1 |
| f1_fuzzy | 1 | H4: greedy vs fixed ranking | 0.12 [-0.02, 0.28] | 1 |
| f1_fuzzy | 1 | H4: UCB vs fixed ranking | 0.08 [-0.05, 0.23] | 1 |
| f1_fuzzy | 1 | H4: Thompson vs fixed ranking | -0.13 [-0.23, 0.01] | 1 |
| f1_fuzzy | 1 | model fit on train+val vs train only | 0.07 [-0.12, 0.23] | 1 |
| f1_fuzzy | 5 | H3 (fair info): model ranking vs empirical ranking | -0.14 [-0.47, 0.15] | 1 |
| f1_fuzzy | 5 | H4: greedy vs fixed ranking | -0.11 [-0.38, 0.1] | 1 |
| f1_fuzzy | 5 | H4: UCB vs fixed ranking | -0.58 [-0.92, -0.24] | 0.908 |
| f1_fuzzy | 5 | H4: Thompson vs fixed ranking | -1.03 [-1.42, -0.6] | 0.254 |
| f1_fuzzy | 5 | model fit on train+val vs train only | 0.54 [0.06, 0.97] | 1 |
| f1_fuzzy | 20 | H3 (fair info): model ranking vs empirical ranking | -0.14 [-0.69, 0.36] | 1 |
| f1_fuzzy | 20 | H4: greedy vs fixed ranking | -0.2 [-0.66, 0.2] | 1 |
| f1_fuzzy | 20 | H4: UCB vs fixed ranking | -0.89 [-1.45, -0.33] | 1 |
| f1_fuzzy | 20 | H4: Thompson vs fixed ranking | -1.44 [-2.11, -0.8] | 0.36 |
| f1_fuzzy | 20 | model fit on train+val vs train only | 0.22 [-0.16, 0.73] | 1 |
| f3_mixed | 1 | H3 (fair info): model ranking vs empirical ranking | 0.05 [-0.1, 0.24] | 1 |
| f3_mixed | 1 | H4: greedy vs fixed ranking | 0.04 [-0.15, 0.23] | 1 |
| f3_mixed | 1 | H4: UCB vs fixed ranking | -0.0 [-0.18, 0.19] | 1 |
| f3_mixed | 1 | H4: Thompson vs fixed ranking | -0.28 [-0.42, -0.17] | 0.247 |
| f3_mixed | 1 | model fit on train+val vs train only | -0.01 [-0.19, 0.17] | 1 |
| f3_mixed | 5 | H3 (fair info): model ranking vs empirical ranking | -0.01 [-0.47, 0.37] | 1 |
| f3_mixed | 5 | H4: greedy vs fixed ranking | 0.24 [-0.16, 0.63] | 1 |
| f3_mixed | 5 | H4: UCB vs fixed ranking | 0.02 [-0.33, 0.38] | 1 |
| f3_mixed | 5 | H4: Thompson vs fixed ranking | -0.8 [-1.1, -0.56] | 0.00805 |
| f3_mixed | 5 | model fit on train+val vs train only | 0.21 [0.04, 0.4] | 1 |
| f3_mixed | 20 | H3 (fair info): model ranking vs empirical ranking | 0.03 [-0.29, 0.38] | 1 |
| f3_mixed | 20 | H4: greedy vs fixed ranking | 0.1 [-0.33, 0.51] | 1 |
| f3_mixed | 20 | H4: UCB vs fixed ranking | -0.51 [-1.12, 0.14] | 1 |
| f3_mixed | 20 | H4: Thompson vs fixed ranking | -1.61 [-2.29, -1.02] | 0.145 |
| f3_mixed | 20 | model fit on train+val vs train only | 0.22 [-0.07, 0.54] | 1 |
| f4_latent | 1 | H3 (fair info): model ranking vs empirical ranking | -0.12 [-0.29, 0.05] | 1 |
| f4_latent | 1 | H4: greedy vs fixed ranking | -0.08 [-0.27, 0.15] | 1 |
| f4_latent | 1 | H4: UCB vs fixed ranking | -0.17 [-0.33, 0.01] | 1 |
| f4_latent | 1 | H4: Thompson vs fixed ranking | -0.43 [-0.66, -0.2] | 0.092 |
| f4_latent | 1 | model fit on train+val vs train only | 0.12 [-0.07, 0.3] | 1 |
| f4_latent | 5 | H3 (fair info): model ranking vs empirical ranking | -0.11 [-0.52, 0.29] | 1 |
| f4_latent | 5 | H4: greedy vs fixed ranking | 0.05 [-0.33, 0.41] | 1 |
| f4_latent | 5 | H4: UCB vs fixed ranking | -0.07 [-0.52, 0.36] | 1 |
| f4_latent | 5 | H4: Thompson vs fixed ranking | -0.94 [-1.34, -0.56] | 0.0142 |
| f4_latent | 5 | model fit on train+val vs train only | 0.15 [-0.13, 0.41] | 1 |
| f4_latent | 20 | H3 (fair info): model ranking vs empirical ranking | -0.3 [-1.08, 0.49] | 1 |
| f4_latent | 20 | H4: greedy vs fixed ranking | -0.2 [-0.83, 0.43] | 1 |
| f4_latent | 20 | H4: UCB vs fixed ranking | -0.54 [-1.17, 0.05] | 1 |
| f4_latent | 20 | H4: Thompson vs fixed ranking | -1.93 [-2.5, -1.39] | 0.000837 |
| f4_latent | 20 | model fit on train+val vs train only | 0.62 [-0.03, 1.22] | 1 |
