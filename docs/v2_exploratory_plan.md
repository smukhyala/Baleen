# Exploratory analyses of the v2 confirmatory outputs (fixed 2026-11-29, before any data exists)

These analyses are **exploratory**. None of them can change the registered primary or secondary
decisions in `docs/preregistration_v2.md`.

They are written down after the registration commit (`057b084`) and before the beacon round
exists, so none of them can be chosen after seeing confirmatory results. Every one runs after
`analysis/decision.md` has been written and committed.

New code runs on a branch, never on `main`'s frozen `src/`, `configs/` or `scripts/` before the run.

| # | Question | Input | Tool |
|---|---|---|---|
| X1 | **Pilot calibration.** Observed between-partition SD of the primary contrast vs the predicted 0.185–0.210. Observed effect vs the planning effect (0.15) and the dev rehearsal (+0.273). | `episodes.csv` (f3) | `baleen.evaluation.confirmatory` per-partition means; new 20-line script |
| X2 | **Answer-aware deployment** (decision 5: NOT registered). Offline counterfactual gain for E_fs and random_freq at K = 5, D = 8000, vs dev +0.048 / +0.010. | `raw/observations.parquet` + truth | `scripts/answer_aware_selection.py results/confirm_v2_f3 confirm_v2_f3` |
| X3 | **K and D profile.** All five arms at K ∈ {5, 20} × D ∈ {2000, 8000}, with cluster-bootstrap CIs. | `summary.csv` | runner summary (as written) |
| X4 | **Heterogeneity by hidden matcher.** The primary contrast split by each test environment's metric, threshold and normalizer set. This is evaluation-side truth, used only to describe. | environment specs rebuilt from `environments.csv` seeds | new script (evaluation-side) |
| X5 | **Structure of discovered strings** (H1): length, CV patterns, suffix/prefix enrichment of the E_fs top 20 vs random_freq's top 20. | `discovery.csv` | `baleen.analysis.structure` (as in `scripts/run_structure_analysis.py`) |
| X6 | **f1 vs f3.** The primary contrast on f1_fuzzy vs f3_mixed, on the same test categories. | both runs' `episodes.csv` | new script |

**Reporting.**
- Every number comes from a committed CSV.
- Every row is labelled exploratory.
- X2 and X4 read test truth for evaluation only, as the existing analysis scripts do.
- Nothing here feeds back into any discovery, selection or registered analysis.

**Explicitly not planned.**
- No new contrasts on the confirmatory data are presented as confirmatory.
- No re-analysis with different K, D, seeds or deployment rules is presented as a test.
- There is no reuse of the sealed categories for further method development. All 228 are used once.

**Implementation (2026-11-29, before the beacon round exists).** The code is `scripts/v2_exploratory.py`
on branch `explore/v2-exploratory`, at commit `640f08b`, and was tested only on synthetic fixtures and the
DEV dry run. Its docstring and `docs/experiment_log.md` record how it reads each row above.
