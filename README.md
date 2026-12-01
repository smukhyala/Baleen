# Baleen

Black-box adversarial language optimization. Can an agent discover short, transferable, high-reward character strings for an **unknown** fuzzy-matching (autocorrect) system, using only black-box feedback?

The motivating example is the daily word game Krillion. There, nonsense strings like `bonos` sometimes autocorrect to obscure, high-scoring answers across many categories. This repository studies that phenomenon **in simulation only**. It automates requests to the live game only with the game operator's written permission (spec §2.10), and synthetic results are not claims about the real game.

- **Results (session 1):** [`docs/results/session1.md`](docs/results/session1.md)
- **Independent audit:** [`docs/review_session1.md`](docs/review_session1.md)
- **Research brief:** [`docs/spec.md`](docs/spec.md)
- **Pre-registration:** [`docs/hypotheses.md`](docs/hypotheses.md)
- **Roadmap:** [`docs/roadmap.md`](docs/roadmap.md)

## What's here

```text
src/baleen/
  core/            frozen contracts: types, eval-only truth, ABCs, metered access layer, registries, seeding
  matching/        normalizers, 6 metrics, length-proportional thresholds, collision rules, 54-hypothesis grid
  environments/    WordNet (OEWN 2024) lexicon, synthetic worlds, families f1_fuzzy, f1_strict, f2_aliases,
                   f3_mixed, f3_misspec, f4_latent
  identification/  diagnostic probes, Bayesian matcher posterior, EIG probe selection, sysid trials
  generators/      uniform/frequency/n-gram generators, mutations, random search, n-gram CEM, evolution
                   (+surrogate), fixed_known baseline (isolated)
  models/          hashed features, two-head reward models (logreg/HGB), cluster-bootstrap ensembles
  policies/        arm posterior with an exact per-arm term; fixed ranking, greedy, eps-greedy, UCB,
                   Thompson, sysid_dedup
  data/            observation and truth schemas, validation, connected-component category splits,
                   manual ingestion, frozen manifests
  evaluation/      truth-based metrics, hierarchical bootstrap and cluster-level tests, plots, runner, CLI
scripts/           pilot, analyses, sysid and structure experiments, report generator
configs/           pre-registered Exp-1 configs and exploratory configs
tests/             ~950 tests, including the static firewall, dynamic taint and determinism tests
```

**Firewall (spec constraint 1).**
- Agent code never holds an environment.
- Answer text reaches only `identification/`, `data/` and `evaluation/`.
- `tests/test_firewall.py` enforces this statically. `tests/test_taint.py` checks it dynamically: replacing every answer text with random letters must leave all non-sysid submissions byte-identical.

## Reproduce

```bash
make setup         # native arm64 Python 3.12 venv + editable install
make test          # full suite
make pilot         # validation-only calibration gate and design pilot
make exp01         # pre-registered static-transfer experiment
make exp02 exp03 exp04 exp05 exp01b exp02b
make analysis report
```

Every result directory carries a `manifest.json` with the git SHA, a dirty flag, the config hash, seeds and package versions.

## Benchmark v2 and the draft confirmatory study

Post-session work gets a v2 benchmark ready for a confirmatory test. It never touches the sealed pool.

- **Lexicon v2:** 439 categories, split into sealed **dev** (211) and **confirmatory** (228) pools in `data/lexicons/v2_pools.json`. The pools are hash-verified on load.
- **Pilots:** all of them use the dev pool only.
  ```bash
  python scripts/pilot_v2.py make
  # then: baleen run configs/pilot_v2/<replicate>.yaml --out results/pilot_v2/<replicate>
  python scripts/pilot_v2.py analyze
  python scripts/pilot_v2.py secondary
  python scripts/pilot_v2.py variance
  python scripts/pilot_v2.py design
  ```
- **Pre-registration (REGISTERED 2026-11-29):** `docs/preregistration_v2.md`. The confirmatory run waits for the completion commit (seeds from a drand beacon at least 24 h after the push).
- **Config templates:** `docs/preregistration_v2_configs/`. They are unrunnable until fresh seeds are filled in at registration.
- **Pre-registered analysis,** written and tested before any confirmatory data exists:
  ```bash
  python scripts/analyze_confirm_v2.py results/<run> [--extra f1_fuzzy=results/<f1 run>]
  ```
  It refuses dirty or invalid runs, and labels `pilot_` runs as rehearsals.
