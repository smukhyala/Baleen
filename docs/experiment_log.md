# Experiment log

Chronological, append-only. Each entry names the config, the git SHA and dirty flag from the
run's `manifest.json`, and where the outputs live. Numbers quoted here are copied from the
run's CSVs, never typed from memory.

## 2026-11-27: Session 1

- Scaffolded the package (native arm64 Python 3.12.13 venv) and froze the core contracts at commit `8d9df72`.
- Integrated Agents B, C and D (commits `f9d56f9`, `1344a18`, `d9697dd`). The dynamic taint check passed for all 8 discovery specs and 6 policies; it was run through a scratch harness because `identification.probes` was still pending.
- **Development smoke run (pipeline debugging only).**
  - Setup: `f1_fuzzy`, 6/3/6 envs, D = 2000, `root_seed = 1`, `test_seed = 1001`. Output went to the scratchpad and was not committed.
  - Purpose: checking that the runner, validation and outputs work end to end. It ran in about 2 s with 0 validation errors.
  - Because it touched test-split categories, **`test_seed = 1001` and `root_seed = 1` are retired**. Pre-registered runs use fresh seeds, and all tuning from here on uses train/val environments only.
  - Qualitative observation that motivated a design check: at K = 20 the evolution pool contained near-duplicate strings that map to the same answers, which score 0 as repeats.
- **Calibration gate (TRAIN envs only).**
  - Script: `scripts/pilot.py calibration`, with `root_seed = 20261127`, 2 partitions × 10 train envs, 2000 random queries per env.
  - Output: `results/pilot/calibration_summary.csv`.
  - Acceptance rate of uniform random a–z strings of length 3–8:

    | Family | Acceptance |
    |---|---|
    | f1_fuzzy | 2.1% |
    | f2_aliases | 9.7% |
    | f3_mixed | 4.6% |
    | f3_misspec | 4.3% |
    | f4, p_shared = 0 / 0.15 / 0.4 | 9.7% / 9.0% / 7.9% |
    | f1_strict (null) | 0.15% |

  - Every family is inside its target band (1–15%, f1_strict < 1%), so **no difficulty parameters were changed.**
- **Design pilot (fresh validation-category instances never used for reranking).**
  - Script: `scripts/pilot.py design`, with D = 2000, 8 discovery seeds, 16 pilot-eval envs, on f1_fuzzy, f2_aliases, f3_mixed and f4 (p = 0.4).
  - Output: `results/pilot/design_D2000_summary.csv`.
  - Decisions, made on validation only:
    1. **Evolution configuration.** The planned default (pop = 64, offspring = 64) was the weakest evolution variant in every setting. With m = 4 it re-queries all elites every generation, so D = 2000 allows only about 3 offspring generations. The pre-registered evolution is `pop = 16, offspring = 32, immigrants = 0.25`: the best or near-best evolution variant on average across the four settings at K = 5.
    2. **Pool deployment order.** Every method uses `pool_diversity_radius = 1`: keep the pool order, but defer strings within 1 edit of an earlier pick. It helped evolution at K = 5 and was neutral for random search and n-gram CEM. Radius 2 hurt at K = 20.
  - At K = 5 the pilot shows no clear winner between evolution and random search, and n-gram CEM was often best. The primary H2 test is therefore genuinely open.
