# v2 exploratory analyses (EXPLORATORY)

**EXPLORATORY.** These outputs follow docs/v2_exploratory_plan.md. None of them can change the registered
primary or secondary decisions of docs/preregistration_v2.md, and nothing here feeds back into any discovery,
selection or registered analysis. X2 and X4 read evaluation-side truth, for description only.

- Command: `python scripts/v2_exploratory.py --f3 /Users/sanjay/projects/ProjOTW/Baleen/results/confirm_v2_f3 --f1 /Users/sanjay/projects/ProjOTW/Baleen/results/confirm_v2_f1 --out <this directory> --only X1,X2,X3,X4,X5,X6 --n-boot 2000`
- Code: git `b1f24015e1a032f498d9c4ffa9d9635b0ef0000d`, src/configs/scripts dirty = False
- Seeds: X4 cluster bootstrap 2026112941, X6 category bootstrap 2026112946; n_boot = 2000

## Files (every row carries label = EXPLORATORY)

- `x1_partition_means.csv`: X1: per-partition means of the registered primary contrast leaves (E_fs - random_freq, K = 5, D = 8000).
- `x1_calibration.csv`: X1: between-partition SD vs the predicted 0.185-0.210 (and vs the seed-scaled power model), the overall effect vs 0.15 and +0.273, and the match with analysis/primary.csv.
- `x2_answer_aware.csv`: X2: answer-aware minus baseline for E_fs and random_freq at K = 5, D = 8000, vs dev +0.048 / +0.010, with the baseline-reproduction check (must be 0 mismatches).
- `x2_answer_aware_summary.csv`: X2: the full summary written by scripts/answer_aware_selection.py (unmodified run), with the label column added.
- `x2_answer_aware_units.csv`: X2: the per-unit table written by scripts/answer_aware_selection.py, with the label column added.
- `x3_kd_profile.csv`: X3: summary.csv episode_score mean and cluster-bootstrap CI, every arm x D x K, as the runner wrote them.
- `x4_env_specs.csv`: X4: each test environment's hidden matcher, re-drawn from its instance_seed (evaluation-side truth).
- `x4_heterogeneity.csv`: X4: the primary contrast by metric, threshold and normalizer set; n environments, mean, cluster-bootstrap CI. Descriptive; no multiplicity correction.
- `x5_summary.csv`: X5: counts and mean lengths of the deployed top-20 strings at D = 8000, plus the deployed-order check against the test submissions.
- `x5_lengths.csv`: X5: length distribution of the deployed top-20 (raw and lineage representatives).
- `x5_cv_patterns.csv`: X5: consonant/vowel patterns, each arm's representatives vs the other arm's (Fisher one-sided, Holm over all patterns).
- `x5_affix_enrichment.csv`: X5: prefix/suffix n-gram enrichment, each arm's representatives vs the other arm's.
- `x6_join_check.csv`: X6: how the f3 and f1 test categories and question ids line up.
- `x6_categories.csv`: X6: per-category primary contrast in each run and the paired f1 - f3 difference.
- `x6_paired.csv`: X6: mean paired difference over common categories with a category bootstrap CI.

## Inputs read (sha256; 'anchored' = matched the run manifest)

- `/Users/sanjay/projects/ProjOTW/Baleen/results/confirm_v2_f3/analysis/primary.csv`: `917ad838150e74fb8bd6721c2800ec98c11ad6f5a18f541aaee8e380ee19b6d3` (no manifest anchor)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/confirm_v2_f3/config.yaml`: `b6ea0c999aea23647507c237be9fb74c5e53eaad0157800b2af3ee68d6c931b6` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/confirm_v2_f3/discovery.csv`: `cb6037a2d7304434a517d9f6c8ee4b49d5e23b44ca1c4c11eb71e114027b8955` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/confirm_v2_f3/environments.csv`: `3537b9225da0f170c6c3e85dbc75f9e6b635c637d6e6ab1ab7bc93dc071cef96` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/confirm_v2_f3/episodes.csv`: `cd5930eb929122df6772b12b6f7a789b48313f53cea1e760bbcaafc9f965949e` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/confirm_v2_f3/raw/observations.parquet`: `2ef6f719b9b4e80b43d0cf8182cb97a7f953a91fb1f98ea61ad97b61c101b882` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/confirm_v2_f3/raw/truth.parquet`: `09ace8dd0e76863b6f43b4682b5918155f05b5265e68b54afa6124b9bc202de9` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/confirm_v2_f3/summary.csv`: `cfcf55ee347a0b8ffc3bb3d9e714b761e89050564ba042d8cce88bf350b601a5` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/confirm_v2_f1/config.yaml`: `77a13edac560555a95e30f8bd815f29094e103955193fc31738503b497f0181a` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/confirm_v2_f1/environments.csv`: `f003e849cc343c6ed016d70fab2da6763d43b156ed13017f0d7836fd0612df14` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/confirm_v2_f1/episodes.csv`: `01abe3a524c9a92c60f4fb5c473f4def4c4bbf44bf721d1e658198685f0e1be9` (anchored)
