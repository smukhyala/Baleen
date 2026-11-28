# Architecture

## Package map

```text
src/baleen/
├── core/            FROZEN contracts (supervisor): types, truth, interfaces, access, registry, seeding
├── matching/        (A) pure matching library: normalizers, distances, composable Matcher(MatcherSpec)
├── environments/    (A) hidden-state environments: lexicons, synthetic worlds, rewards, families F1–F4
├── identification/  (A) hypothesis grid, diagnostic probes, Bayesian posterior, EIG, sysid trials
├── generators/      (B) candidates, random/n-gram generators, mutations, evolution, discovery methods
├── analysis/        (B) structure analysis: enrichment, CV patterns, landscapes, universal-claim test
├── models/          (C) featurizers, two-head reward models, cluster-bootstrap ensembles, calibration
├── policies/        (C) arm posterior, random/fixed-ranking/greedy/eps-greedy/UCB/Thompson
├── data/            (D) observation schema, store, validation, category splits, ingestion, manifests
├── evaluation/      (D) oracles (runner-only), metrics, stats, plots, config, runner
├── plugins.py       imports every component module so registrations run
└── cli.py           `baleen run <config>`, `baleen report <dir>`
```

## The black box

The unknown system is F(q, x) → (y, r, f). An `Environment` (`core/interfaces.py`) holds the
hidden answer pools, aliases, matcher and reward rule. Its underscore methods (`_resolve`,
`_answer_pool`, `_hidden_spec`) are hidden-state accessors used only by the access layer and
the evaluator.

Agent code never holds an `Environment`. It receives:

- `EpisodeHandle` (`core/access.py`): one question with a submission budget K. `submit(x)`
  returns `Feedback`. Optional `probe(x)` exists only when the environment declares a probe
  channel in its public `FeedbackPolicy`.
- `DiscoveryAccess`: metered one-shot queries for discovery. Discovery-phase queries may target
  only training contexts and rerank-phase queries only validation contexts. Each query is a
  fresh one-submission episode, so raw reward is never confounded by dedup.

Default game model (user-confirmed): every query is a submission. The feedback shows acceptance,
the autocorrected answer (opaque salted `answer_id` + `answer_text`) and credited points. A
question's score is the **sum over distinct canonical answers**; repeats and alias re-hits
score 0. Masked rewards are `None`.

## Firewall (spec constraint 1)

`Feedback.answer_text` reaches only `identification/` (hypothesis inference), `data/` (logging)
and `evaluation/`. Candidate generators see `Evaluation`, which carries no answer text by
construction. Two tests enforce this:

- `tests/test_firewall.py`: static AST rules over every module.
- `tests/test_taint.py`: the dynamic check. With `taint=True`, every answer text is swapped for
  random letters, with the length also randomized. Every non-sysid method must then submit
  byte-identical sequences.
- **Exception:** `sysid_dedup` is the one policy that may *select among pool strings* using the
  matcher posterior, which reads revealed answer text. It never generates strings from answers.

## Two budgets, two regimes

```text
             discovery budget D (train + rerank-on-val queries)
train envs ──► DiscoveryMethod.run(access, D) ──► DiscoveryResult(pool sorted best-first, evaluations)
                                                        │
                                       RewardModel.fit(train evaluations)
                                                        │
test envs  ──► static regime:   top-K pool strings submitted to every test question
           └─► adaptive regime: Policy drives one deployment run per test environment
                                (questions in seeded order, state carried across questions)
```

- **Discovery budget D** and **test budget K per question** are separate and reported separately.
- The **static regime** tests transfer of a fixed string set (H2).
- The **adaptive regime** tests learned selection and exploration (H3, H4) and system ID (H5).

## Recording

Every query flows to a `Recorder` with `QueryTruth` (hidden) and `QueryMeta`
(env, split, episode, query index, phase, provenance). The data layer writes two tables:

- an agent-safe observation table
- an eval-only truth table keyed by `observation_id`

Training loaders read only the observation table.

## Seeds and splits

- `derive_seed(root, *keys)` (blake2b) derives every RNG.
- Test environments come from a separate `test_seed` master branch.
- Categories are split by connected components of shared normalized members, so no member
  crosses splits.
- Environment instances per split are generated independently.

## Registries

`core/registry.py` holds `FAMILIES`, `GENERATORS`, `DISCOVERY`, `REWARD_MODELS`, `POLICIES` and
`PROBE_STRATEGIES`. A YAML `ComponentSpec {name, params}` builds any component.
`baleen.plugins.load_all()` imports every module so that its registrations run.

## Seams between agents

| Seam | Contract | Producer → consumer |
|---|---|---|
| Environment families | `EnvironmentFamily.universe(world_seed)` and `.make_environment(env_id, split, category_ids, instance_seed, world_seed)`, registered in `FAMILIES` | A → D (runner) |
| Discovery | `DiscoveryMethod.run(access, budget, rng) -> DiscoveryResult` (pool sorted best-first), registered in `DISCOVERY` | B → D |
| Surrogate models | Evolution receives `surrogate: {name, params}` and builds it through `REWARD_MODELS` at run time, without importing `models/` | C → B |
| Reward models | `RewardModel.fit(evaluations)` / `.predict(strings, context or None)`, registered in `REWARD_MODELS` | C → D |
| Policies | `Policy` lifecycle `begin_run → (begin_question → select/observe …)* → end_run`, registered in `POLICIES` | C → D |
| System ID | `identification/` returns posterior snapshots. Scoring against the true spec is a pure function that takes the truth as an argument; `identification/` never calls `_hidden_spec()` | A → supervisor |
| Evaluations | Always built with `core.types.make_evaluation(candidate, context, feedback, phase)` | everyone |
