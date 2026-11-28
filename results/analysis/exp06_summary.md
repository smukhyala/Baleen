Purpose: exercise the masked-reward code paths in a real experiment (review m9). Same seeds and test instances as Exp-1 f1_fuzzy; each submission's reward is revealed with probability 0.5 during discovery AND test. Discovery fitness and the surrogate exclude masked rewards (never impute 0); evaluation uses the truth table. Observation-log validation errors (incl. masked-but-imputed checks): 0. Holm across Exp-6 contrasts (cluster-level t-test p).

| K | contrast | Δ [95% CI] | p (Holm) |
|---|---|---|---|
| 1 | evolution: masked vs revealed rewards | -0.11 [-0.3, 0.06] | 1 |
| 1 | evolution_surrogate: masked vs revealed rewards | -0.17 [-0.42, 0.06] | 1 |
| 1 | masked: evolution vs random_uniform | -0.01 [-0.18, 0.17] | 1 |
| 1 | masked: evolution_surrogate vs random_uniform | -0.02 [-0.22, 0.15] | 1 |
| 1 | masked: random_freq vs random_uniform | 0.25 [-0.04, 0.52] | 1 |
| 1 | random_freq: masked vs revealed rewards | -0.01 [-0.1, 0.07] | 1 |
| 1 | random_uniform: masked vs revealed rewards | -0.04 [-0.19, 0.12] | 1 |
| 5 | evolution: masked vs revealed rewards | -0.42 [-0.75, -0.08] | 1 |
| 5 | evolution_surrogate: masked vs revealed rewards | -0.43 [-0.95, -0.01] | 1 |
| 5 | masked: evolution vs random_uniform | 0.46 [0.08, 0.86] | 1 |
| 5 | masked: evolution_surrogate vs random_uniform | 0.55 [-0.06, 1.15] | 1 |
| 5 | masked: random_freq vs random_uniform | 1.55 [1.1, 1.99] | 0.0301 |
| 5 | random_freq: masked vs revealed rewards | -0.01 [-0.7, 0.63] | 1 |
| 5 | random_uniform: masked vs revealed rewards | -0.37 [-0.63, -0.13] | 0.869 |
| 20 | evolution: masked vs revealed rewards | -0.79 [-1.57, 0.03] | 1 |
| 20 | evolution_surrogate: masked vs revealed rewards | -1.03 [-1.93, -0.22] | 1 |
| 20 | masked: evolution vs random_uniform | 0.74 [0.19, 1.22] | 0.869 |
| 20 | masked: evolution_surrogate vs random_uniform | 1.12 [0.28, 2.0] | 1 |
| 20 | masked: random_freq vs random_uniform | 4.92 [4.05, 5.9] | 0.00504 |
| 20 | random_freq: masked vs revealed rewards | 0.03 [-0.41, 0.54] | 1 |
| 20 | random_uniform: masked vs revealed rewards | -0.69 [-1.13, -0.27] | 0.601 |
