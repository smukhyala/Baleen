# Baleen — project instructions

Black-box adversarial language optimization. We study whether an agent can discover short,
transferable, high-reward strings for an **unknown** fuzzy-matching system (motivated by the
daily word game Krillion, where nonsense strings like `bonos` autocorrect to obscure,
high-scoring answers) using only black-box feedback.

- Authoritative spec: `docs/spec.md` (verbatim user brief). Session plan: `docs/superpowers/plans/2026-11-27-session1.md`.
- Architecture and frozen contracts: `docs/architecture.md`, `src/baleen/core/`.

## Non-negotiable research constraints (spec §2)

1. Never generate candidates from known/revealed answers (no spelling edits of answers).
2. No reverse engineering of answers from historical answer databases.
3. No access to the true matcher; every matching rule is a hypothesis.
4. Generation operates in input-string space. `bonos`/`sonos`/`ronos` exist only as the labeled
   `fixed_known` baseline and must never seed discovery.
5. Strict train/val/test separation; deterministic seeds everywhere.
6. **Automate the live Krillion game only with the operator's written permission**, saved in
   `docs/authorizations/` first, and only within its scope (spec §2.10). Without it: local simulation
   plus manually collected observations. Never claim synthetic results transfer to the real game.
7. Never use character count as a proxy for tokenizer length.

## Architectural firewall (enforced by `tests/test_firewall.py` and `tests/test_taint.py`)

- Agent code (`generators/`, `models/`, `policies/`, `identification/`, `analysis/`, `matching/`)
  never holds an `Environment`. It gets `EpisodeHandle` / `DiscoveryAccess` from `baleen.core.access`.
- `Feedback.answer_text` may be read only in `core/`, `identification/`, `data/`, `evaluation/`.
- `baleen.core.truth` and `baleen.environments` may be imported only by `core/`, `environments/`,
  `evaluation/`, `data/`, `plugins.py`.
- `baleen.generators.fixed_baseline` may be imported only by `evaluation/` and `plugins.py`.
- Hidden accessors (`_resolve`, `_answer_pool`, `_hidden_spec`) only in `core/`, `environments/`, `evaluation/`.
- Agent components may not import `baleen.evaluation` or `baleen.data`.
- **One sanctioned answer-informed policy:** `policies/sysid.py` (`sysid_dedup`) passes whole `Feedback` objects to `identification.HypothesisPosterior`, whose duplicate prediction uses revealed answer text to choose *which pool string* to submit (never to generate one). It is excluded from `tests/test_taint.py` by design. Any new answer-informed path must be documented here.
- **Offline answer-aware selection analysis** (`scripts/answer_aware_selection.py`) is analysis code, not agent code.
  - It simulates choosing K deployed strings using opaque *validation* answer ids, which the real game also reveals. It uses them to pick among pool strings, never to generate one.
  - It reads test truth only to evaluate.
  - It is now implemented as the opt-in deployment rule `deployment_rule: answer_aware` (`evaluation/selection.py::answer_aware_order`, runner capture of rerank feedback). This is the **second sanctioned answer-informed path**.
    - It uses only agent-observed *validation* feedback: whether each string was accepted, its opaque answer id, and the revealed reward. It reorders the deployed top-K_max and never generates a string.
    - Default `order` is unchanged and hash-neutral.

## Conventions

- Python 3.12, **native arm64** venv at `.venv` (check `platform.machine() == "arm64"`).
- All randomness via `baleen.core.seeding` (`derive_seed`, `make_rng`). Never use built-in `hash()`
  for anything persisted or hashed into features; use `stable_hash`/`stable_hex` (blake2b).
- Pluggable components register by name in `baleen.core.registry` and are built from YAML `ComponentSpec`s.
- Typed code; pydantic models at boundaries; frozen dataclasses for hot-path values.
- Prefer explicit loops over nested comprehensions/chained one-liners. No `isinstance()` dispatch
  (use polymorphism or discriminated unions). Numpy vectorization is fine where speed matters.
- Masked rewards are `None`, never imputed as 0. Evaluation metrics use the truth table.
- Tables are CSV; large raw logs Parquet (gitignored). Plots use `src/baleen/evaluation/baleen.mplstyle`.
- Tests: pytest, TDD. Tests import shared fakes via `from fakes import ...` (`tests/fakes.py`).
- Run configs with HGB-ensemble reward models with `--workers 4`. Each HGB fit uses 4 OpenMP threads, so 12 workers oversubscribe a 14-core machine (load ~80; session 1).
- The runner records git state when a run STARTS. Never edit `src/`, `configs/` or `scripts/` in a checkout that is launching runs. Use a separate worktree, and commit before the next run starts.
- The session-1 test split (`test_seed 31415926` plus the categories from `root_seed 20261127`) is burned for confirmatory use. See `docs/hypotheses.md`.

## Multi-agent ownership (session 1)

| Agent | Owns |
|---|---|
| Supervisor | `pyproject.toml`, `Makefile`, `CLAUDE.md`, `docs/`, `configs/`, `scripts/make_report.py`, `src/baleen/core/`, `src/baleen/plugins.py`, `tests/fakes.py`, `tests/core/`, `tests/test_*.py` (root) |
| A (system identification) | `src/baleen/{matching,environments,identification}/`, `scripts/build_lexicon.py`, `data/lexicons/`, `tests/{matching,environments,identification}/` |
| B (string discovery) | `src/baleen/{generators,analysis}/`, `tests/{generators,analysis}/` |
| C (adaptive learning) | `src/baleen/{models,policies}/`, `tests/{models,policies}/` |
| D (infrastructure) | `src/baleen/{data,evaluation}/`, `src/baleen/cli.py`, `scripts/{ingest_manual,freeze_predictions}.py`, `data/real/`, `tests/{data,evaluation}/` |

Agents write only inside owned paths, run only their own tests, never run git write commands,
and route contract changes to the supervisor.

## Commands

```bash
make setup     # uv venv (arm64 3.12) + editable install
make test      # full pytest suite (includes firewall/taint/determinism)
make lint      # ruff
make lexicon   # build data/lexicons/oewn_categories.jsonl (one-time network download)
make smoke     # tiny end-to-end run
make exp01 exp02 exp03 exp04   # session-1 experiments
make report    # regenerate docs/results/session1.md from results/*.csv
```
