# v2 exploratory analyses (EXPLORATORY)

**EXPLORATORY.** These outputs follow docs/v2_exploratory_plan.md. None of them can change the registered
primary or secondary decisions of docs/preregistration_v2.md, and nothing here feeds back into any discovery,
selection or registered analysis. X2 and X4 read evaluation-side truth, for description only.

- Command: `python scripts/v2_exploratory.py --f3 /Users/sanjay/projects/ProjOTW/Baleen/results/dryrun_v2/confirm_dryrun2_f3 --f1 /Users/sanjay/projects/ProjOTW/Baleen/results/dryrun_v2/confirm_dryrun2_f1 --out <this directory> --only X1,X2,X3,X4,X5,X6 --n-boot 2000`
- Code: git `640f08b9d4480335752a177703c43acbef890f71`, src/configs/scripts dirty = False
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

- `/Users/sanjay/projects/ProjOTW/Baleen/results/dryrun_v2/confirm_dryrun2_f3/analysis/primary.csv`: `5ca532c115e02d778b5244e3aa04589e7306f546816bc0d3feb12d7d485679cd` (no manifest anchor)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/dryrun_v2/confirm_dryrun2_f3/config.yaml`: `26b87cc08eac5baa064d1dc047a7842bd010fddb7228d79f9e050025bd6e467d` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/dryrun_v2/confirm_dryrun2_f3/discovery.csv`: `5e7b81b25a81556dd00a51caf36c931ce4dfd863a2d3b97ff9c7ab9ffed3d246` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/dryrun_v2/confirm_dryrun2_f3/environments.csv`: `aaaa6d31bc15685b8eb2f661af4eb7876e5760d3473388eaf3cd831f2ec0d24f` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/dryrun_v2/confirm_dryrun2_f3/episodes.csv`: `5128e5b3ebbf258ad89f433ee9e13af8befc3fee492871c5ad5a3042966cbbbb` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/dryrun_v2/confirm_dryrun2_f3/raw/observations.parquet`: `e83ddb6a613d069a583c4cf90c6f439c5eff7a1b0b0b11160a7378b9439c07c2` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/dryrun_v2/confirm_dryrun2_f3/raw/truth.parquet`: `68b34d59caea0dacc360e9d4ac8634007d11861a2edd1935324cd943499ee726` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/dryrun_v2/confirm_dryrun2_f3/summary.csv`: `a48a97159a3f78bdf06fb002fd5b64e95763c0fa666dc1f5012b47f74049688b` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/dryrun_v2/confirm_dryrun2_f1/config.yaml`: `8fee7d0bfdb616f04651d2b75fc379f7d59d07106b1b294c101a41c0c8bbcac6` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/dryrun_v2/confirm_dryrun2_f1/environments.csv`: `4ec24889b4372a8f286ac50030cddaebd3610f700a1a02f23181b5d7450d7b60` (anchored)
- `/Users/sanjay/projects/ProjOTW/Baleen/results/dryrun_v2/confirm_dryrun2_f1/episodes.csv`: `8eecd7ccb2b22c61a58393ab4ceb2e214db0f82ccd1ac6975dbc3119fa02545c` (anchored)
