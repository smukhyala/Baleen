"""Tune the deployment policies' prior hyperparameters on VALIDATION data only (Agent C2).

Session 1 ran greedy / UCB / Thompson with untuned priors (``noise_std = 3``, ``per_arm_tau = 2``,
``prior_std_floor = 0.5``, UCB ``beta = 1``; review M7, R2-N10, R2-N11). This script tunes them
so the next session can test H4 ("adaptive beats a fixed validation ranking") fairly.

NEVER EVALUATES A TEST SPLIT. The session-1 test split (``test_seed 31415926`` plus the
categories from ``root_seed 20261127``) is burned. Environments are built with a separate
``EVAL_SEED`` branch and one dummy test instance that is never queried. Every scored episode
runs on a FRESH validation-category instance whose instance seed comes from a tuning-only
namespace and was never used for discovery, reranking or model fitting.

Pre-specified design (fixed before any tuning result was seen)
----------------------------------------------------------------
- Families: the Exp-2b configs ``configs/exp02b_{f1_fuzzy,f3_mixed,f4_latent}.yaml``
  (f4 at ``p_shared = 0.4``): root seed, partitions (6 / 6 / 10), train/val splits, discovery
  seeds (3), and pools = evolution (pop 16, offspring 32, immigrants 0.25) at D = 2000,
  diversified with radius 1, exactly as deployed in session 1.
- Model: the 10-member logreg bootstrap ensemble fit on discovery (train) + rerank
  (validation) evaluations (Exp-2b's ``reward_model_phases``), with the session-1 per-unit seed.
- Scoring: one deployment run per fresh validation-category instance (every validation
  category of the partition, i.e. 9 questions for f1/f3 and 6 for f4, like Exp-2's run length).
  Set A (``bandit_tune_A``) tunes; set B (``bandit_tune_B``, disjoint instance seeds) is the
  held-out re-evaluation. B mirrors Exp-2b's test size per partition (20 / 20 / 10 instances).
- Grid (coarse): ``noise_std`` {0.5, 1, 2, 3}, ``per_arm_tau`` {0, 0.5, 1, 2},
  ``prior_std_floor`` {0, 0.1, 0.25, 0.5}, UCB ``beta`` {0.1, 0.3, 1, 2}; ``ridge = 4`` fixed.
  greedy tunes (noise_std, per_arm_tau) — the floor never enters its argmax; Thompson adds the
  floor; UCB adds beta. Every session-1 default is a grid point.
- Fine stage (one round, set A only): around each policy's coarse winner, one parameter at a
  time, the midpoints to its grid neighbours (geometric, arithmetic next to 0), plus a x2 / /2
  extension where the winner sits on the upper / positive lower edge.
- Selection rule: per policy, the config maximizing the mean K = 5 episode score averaged with
  equal weight over the three families (family score = mean over (partition, instance) leaves),
  over coarse + fine; ties go to the earlier config. K = 20 is reported, never used to select.
- Overfitting guard: the selected configs, the session-1 defaults, ``fixed_ranking`` and
  ``model_ranking`` (greedy, ``online = false``) are re-run on set B; the tuned gain on A vs B
  is reported, with paired cluster-level tests (``cluster_level_test``) on B.

Outputs (``results/tuning/``): ``bandit_priors_grid.csv``, ``bandit_priors_selected.csv``,
``bandit_priors_holdout_tests.csv``, ``manifest.json`` and raw parquet under ``raw/``.

Usage::

    .venv/bin/python scripts/tune_bandit_priors.py --workers 10
    .venv/bin/python scripts/tune_bandit_priors.py --smoke --out /tmp/tune_smoke
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import math
import multiprocessing
import os
import platform
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

import baleen
from baleen.core.interfaces import Environment, RewardModel
from baleen.core.registry import FAMILIES
from baleen.core.seeding import derive_seed, stable_hex
from baleen.core.types import Context, Evaluation, PoolEntry, RewardPrediction
from baleen.evaluation.config import ExperimentConfig, LabeledSpec
from baleen.evaluation.runner import (
    SplitEnvironments,
    UnitKey,
    build_split_environments,
    environment_fingerprint,
    fit_reward_model,
    git_state,
    package_versions,
    prepare_plugins,
    run_adaptive_test,
    run_discovery_unit,
)
from baleen.evaluation.selection import diversify_pool
from baleen.evaluation.stats import cluster_bootstrap_test, cluster_level_test, holm

REPO_ROOT = Path(__file__).resolve().parents[1]
FAMILIES_TUNED: tuple[str, ...] = ("f1_fuzzy", "f3_mixed", "f4_latent")
BURNED_TEST_SEED = 31415926
EVAL_SEED = 27182818  # test-phase rng branch (episodes, question order, policy) of the tuning runs
EVAL_NAMESPACES: dict[str, str] = {"A": "bandit_tune_A", "B": "bandit_tune_B"}
K_VALUES: tuple[int, ...] = (5, 20)
SELECT_K = 5

PARAM_ORDER: tuple[str, ...] = ("noise_std", "per_arm_tau", "prior_std_floor", "beta")
GRID: dict[str, tuple[float, ...]] = {
    "noise_std": (0.5, 1.0, 2.0, 3.0),
    "per_arm_tau": (0.0, 0.5, 1.0, 2.0),
    "prior_std_floor": (0.0, 0.1, 0.25, 0.5),
    "beta": (0.1, 0.3, 1.0, 2.0),
}
SMOKE_GRID: dict[str, tuple[float, ...]] = {
    "noise_std": (1.0, 3.0),
    "per_arm_tau": (0.0, 2.0),
    "prior_std_floor": (0.5,),
    "beta": (1.0,),
}
TUNED_PARAMS: dict[str, tuple[str, ...]] = {
    "greedy": ("noise_std", "per_arm_tau"),
    "ucb": ("noise_std", "per_arm_tau", "prior_std_floor", "beta"),
    "thompson": ("noise_std", "per_arm_tau", "prior_std_floor"),
}
ADAPTIVE_POLICIES: tuple[str, ...] = ("greedy", "ucb", "thompson")
SESSION1_DEFAULTS: dict[str, float] = {
    "noise_std": 3.0,
    "per_arm_tau": 2.0,
    "prior_std_floor": 0.5,
    "beta": 1.0,
}
FIXED = "fixed_ranking"
MODEL_RANKING = "model_ranking"
BOOT_N = 2000

SELECTION_RULE = (
    "per policy, argmax over coarse+fine configs of the mean K=5 episode score on eval set A, "
    "averaged with equal weight over f1_fuzzy, f3_mixed, f4_latent (family score = mean over "
    "(partition, instance) leaves); ties -> earlier config"
)
FINE_RULE = (
    "one round on set A around each policy's coarse winner, one parameter at a time: midpoints to "
    "the grid neighbours (geometric; arithmetic next to 0) plus x2 (upper edge) or /2 (positive "
    "lower edge) extensions; values rounded to 3 significant digits"
)


# ---------------------------------------------------------------------------- configs


@dataclass(frozen=True)
class PolicyConfig:
    """One policy configuration of the grid (or a reference arm)."""

    policy: str  # registry name
    stage: str  # "coarse" | "fine" | "reference"
    params: tuple[tuple[str, Any], ...]
    label: str | None = None

    @property
    def config_id(self) -> str:
        if self.label is not None:
            return self.label
        parts = [self.policy]
        for name, value in self.params:
            parts.append(f"{name}={value:g}")
        return "|".join(parts)

    def spec(self) -> LabeledSpec:
        return LabeledSpec(name=self.policy, params=dict(self.params), label=self.config_id)

    def value(self, name: str) -> float | None:
        for key, value in self.params:
            if key == name:
                return float(value)
        return None

    def with_value(self, name: str, value: float) -> PolicyConfig:
        params = []
        for key, old in self.params:
            if key == name:
                params.append((key, value))
            else:
                params.append((key, old))
        return PolicyConfig(policy=self.policy, stage="fine", params=tuple(params))


def reference_configs() -> list[PolicyConfig]:
    return [
        PolicyConfig(policy="fixed_ranking", stage="reference", params=(), label=FIXED),
        PolicyConfig(
            policy="greedy", stage="reference", params=(("online", False),), label=MODEL_RANKING
        ),
    ]


def coarse_configs(grid: dict[str, tuple[float, ...]]) -> list[PolicyConfig]:
    out = []
    for policy in ADAPTIVE_POLICIES:
        names = TUNED_PARAMS[policy]
        value_lists = []
        for name in names:
            value_lists.append(grid[name])
        for combo in itertools.product(*value_lists):
            params = []
            for name, value in zip(names, combo, strict=True):
                params.append((name, float(value)))
            out.append(PolicyConfig(policy=policy, stage="coarse", params=tuple(params)))
    return out


def default_config(policy: str) -> PolicyConfig:
    params = []
    for name in TUNED_PARAMS[policy]:
        params.append((name, SESSION1_DEFAULTS[name]))
    return PolicyConfig(policy=policy, stage="coarse", params=tuple(params))


def _round3(x: float) -> float:
    return float(f"{x:.3g}")


def _midpoint(a: float, b: float) -> float:
    if a <= 0.0:
        return _round3(b / 2.0)
    return _round3(math.sqrt(a * b))


def refinement_values(grid: tuple[float, ...], value: float) -> list[float]:
    """The fine-stage values for one parameter of a coarse winner (pre-specified rule)."""
    index = grid.index(value)
    out = []
    if index > 0:
        out.append(_midpoint(grid[index - 1], value))
    elif value > 0.0:
        out.append(_round3(value / 2.0))
    if index < len(grid) - 1:
        out.append(_midpoint(value, grid[index + 1]))
    else:
        out.append(_round3(value * 2.0))
    return out


def fine_configs(
    winner: PolicyConfig, grid: dict[str, tuple[float, ...]], existing: set[str]
) -> list[PolicyConfig]:
    out = []
    seen = set(existing)
    for name in TUNED_PARAMS[winner.policy]:
        current = winner.value(name)
        if current is None:
            raise ValueError(f"{winner.config_id} has no {name}")
        for value in refinement_values(grid[name], current):
            candidate = winner.with_value(name, value)
            if candidate.config_id in seen:
                continue
            seen.add(candidate.config_id)
            out.append(candidate)
    return out


# ---------------------------------------------------------------------------- memoized model


class MemoModel(RewardModel):
    """Read-only memoizing view of a FITTED reward model.

    ``predict`` of a fitted model is a pure function of ``(strings, context)``, and every grid
    config of a unit asks the same questions of the same pool, so predictions are computed once.
    Cached arrays are copies flagged read-only, so a policy that wrote into them would raise.
    Exposes ``members`` (memoized too) exactly when the wrapped model does. ``run_unit`` checks
    that a Thompson run (which uses both paths) is identical with and without the cache.
    """

    def __init__(self, inner: RewardModel) -> None:
        self._inner = inner
        self._cache: dict[tuple[tuple[str, ...], str, str, str], RewardPrediction] = {}
        self._members: list[RewardModel] | None = None
        members = getattr(inner, "members", None)
        if members:
            wrapped: list[RewardModel] = []
            for member in members:
                wrapped.append(MemoModel(member))
            self._members = wrapped

    @property
    def members(self) -> list[RewardModel] | None:
        return self._members

    def fit(self, evaluations: Sequence[Evaluation]) -> None:
        raise RuntimeError("MemoModel wraps an already fitted model")

    def predict(self, strings: Sequence[str], context: Context | None) -> RewardPrediction:
        if context is None:
            return self._inner.predict(strings, context)
        key = (tuple(strings), context.env_id, context.question_id, context.question_text)
        hit = self._cache.get(key)
        if hit is None:
            prediction = self._inner.predict(strings, context)
            fields: dict[str, np.ndarray] = {}
            for field in dataclasses.fields(prediction):
                array = np.array(getattr(prediction, field.name), dtype=np.float64, copy=True)
                array.setflags(write=False)
                fields[field.name] = array
            hit = RewardPrediction(**fields)
            self._cache[key] = hit
        return hit

    def checkpoint_id(self) -> str:
        return self._inner.checkpoint_id()


# ---------------------------------------------------------------------------- environments


def family_config(family: str) -> Path:
    return REPO_ROOT / "configs" / f"exp02b_{family}.yaml"


def tuning_config(family: str) -> tuple[ExperimentConfig, ExperimentConfig]:
    """(session-1 Exp-2b config, tuning config). The tuning config only moves the test-phase rng
    branch to ``EVAL_SEED`` and builds one never-used dummy test instance."""
    original = ExperimentConfig.from_yaml(family_config(family))
    if original.reward_model_phases != ["discovery", "rerank"]:
        raise ValueError(f"{family}: expected the Exp-2b model phases")
    if original.discovery.budgets != [2000] or len(original.discovery.methods) != 1:
        raise ValueError(f"{family}: expected one discovery method at D = 2000")
    if original.discovery.methods[0].name != "evolution":
        raise ValueError(f"{family}: expected the evolution pool")
    data = original.model_dump(mode="json")
    data["name"] = f"tune_bandit_priors_{family}"
    data["test_seed"] = EVAL_SEED
    data["n_envs"]["test"] = 1
    data["oracles"] = False
    data["K"] = list(K_VALUES)
    data["policies"] = [{"name": "fixed_ranking", "label": FIXED}]
    tuned = ExperimentConfig.model_validate(data)
    if tuned.test_seed == BURNED_TEST_SEED:
        raise RuntimeError("the tuning config must never use the burned session-1 test seed")
    return original, tuned


_ENVS: dict[tuple[str, int], SplitEnvironments] = {}


def split_environments(cfg: ExperimentConfig, family: str, partition: int) -> SplitEnvironments:
    key = (family, partition)
    if key not in _ENVS:
        _ENVS[key] = build_split_environments(cfg, 0, partition)
    return _ENVS[key]


def eval_instance_seed(
    cfg: ExperimentConfig, envs: SplitEnvironments, eval_set: str, i: int
) -> int:
    return derive_seed(
        cfg.root_seed, EVAL_NAMESPACES[eval_set], envs.variant_label, envs.partition, i
    )


def eval_environments(
    cfg: ExperimentConfig, envs: SplitEnvironments, eval_set: str, n: int
) -> list[Environment]:
    """Fresh validation-category instances (all validation categories, like session-1 val envs)."""
    family = FAMILIES.build(cfg.variant_family(0))
    val_categories = list(envs.split.categories("val"))
    test_categories = set(envs.split.categories("test"))
    if test_categories.intersection(val_categories):
        raise RuntimeError("validation and test categories overlap")
    used_seeds = set(envs.instance_seeds.values())
    out = []
    for i in range(n):
        seed = eval_instance_seed(cfg, envs, eval_set, i)
        if seed in used_seeds:
            raise RuntimeError(
                "an evaluation instance seed collides with a discovery/rerank/test instance"
            )
        env = family.make_environment(
            env_id=f"tune{eval_set}-p{envs.partition}-{i:03d}",
            split="val",
            category_ids=val_categories,
            instance_seed=seed,
            world_seed=envs.world_seed,
        )
        out.append(env)
    return out


# ---------------------------------------------------------------------------- worker


@dataclass(frozen=True)
class UnitTask:
    stage: str
    family: str
    cfg_json: str
    partition: int
    seed: int
    eval_set: str
    n_eval: int
    configs: tuple[PolicyConfig, ...]
    episode_level: bool
    check_memo: bool
    fingerprints: bool


ROW_SCHEMA: dict[str, pl.DataType] = {
    "config_id": pl.String(),
    "family": pl.String(),
    "partition": pl.Int64(),
    "discovery_seed": pl.Int64(),
    "K": pl.Int64(),
    "env_id": pl.String(),
    "question_id": pl.String(),
    "question_order": pl.Int64(),
    "n_questions": pl.Int64(),
    "episode_score": pl.Float64(),
    "n_distinct_answers": pl.Float64(),
    "acceptance_rate": pl.Float64(),
    "high_hit": pl.Float64(),
}


def _pool_sha(pool: Sequence[PoolEntry]) -> str:
    strings = []
    for entry in pool:
        strings.append(entry.candidate.string)
    return stable_hex("deployed_pool", *strings, n_bytes=16)


def _memo_matches(
    cfg: ExperimentConfig,
    split: SplitEnvironments,
    pool: Sequence[PoolEntry],
    model: RewardModel,
    unit: UnitKey,
) -> bool:
    probe = dataclasses.replace(split, test=split.test[:2])
    spec = PolicyConfig(
        policy="thompson", stage="check", params=(("noise_std", 1.0), ("per_arm_tau", 0.5))
    ).spec()
    raw = run_adaptive_test(cfg, probe, pool, model, spec, SELECT_K, unit=unit)
    cached = run_adaptive_test(cfg, probe, pool, MemoModel(model), spec, SELECT_K, unit=unit)
    if len(raw) != len(cached):
        return False
    for a, b in zip(raw, cached, strict=True):
        if a.model_dump() != b.model_dump():
            return False
    return True


def run_unit(task: UnitTask) -> dict[str, Any]:
    """Discovery -> model -> every config on fresh validation instances. Returns plain data
    (no script-defined classes, which a spawn parent could not unpickle)."""
    start = time.perf_counter()
    cfg = ExperimentConfig.model_validate_json(task.cfg_json)
    prepare_plugins(cfg)
    envs = split_environments(cfg, task.family, task.partition)
    method = cfg.discovery.methods[0]
    budget = cfg.discovery.budgets[0]
    unit = UnitKey.for_unit(
        cfg,
        variant_index=0,
        partition=task.partition,
        method_index=0,
        budget=budget,
        discovery_seed=task.seed,
    )
    outcome = run_discovery_unit(cfg, envs, method, budget, task.seed)
    model = fit_reward_model(
        cfg, envs, outcome, seed=derive_seed(cfg.root_seed, "reward_model", unit.unit_id)
    )
    if model is None:
        raise RuntimeError("the tuning configs must fit a reward model")
    pool = diversify_pool(outcome.result.pool, cfg.pool_diversity_radius)
    eval_envs = eval_environments(cfg, envs, task.eval_set, task.n_eval)
    eval_seeds = []
    for i in range(task.n_eval):
        eval_seeds.append(eval_instance_seed(cfg, envs, task.eval_set, i))
    # The ONLY environments any policy is ever run on: fresh validation-category instances.
    split = dataclasses.replace(envs, test=eval_envs)
    for env in split.test:
        if env.split != "val" or not env.env_id.startswith(f"tune{task.eval_set}-"):
            raise RuntimeError(f"refusing to evaluate on {env.env_id} ({env.split})")
    memo_ok = None
    if task.check_memo:
        memo_ok = _memo_matches(cfg, split, pool, model, unit)
    memo = MemoModel(model)
    fingerprints: dict[str, str] = {}
    if task.fingerprints:
        for env in [*envs.train, *envs.val]:
            fingerprints[env.env_id] = environment_fingerprint(env)
    columns: dict[str, list[Any]] = {}
    for name in ROW_SCHEMA:
        columns[name] = []
    for config in task.configs:
        spec = config.spec()
        for K in K_VALUES:
            rows = run_adaptive_test(cfg, split, pool, memo, spec, K, unit=unit)
            if task.episode_level:
                for row in rows:
                    columns["config_id"].append(config.config_id)
                    columns["family"].append(task.family)
                    columns["partition"].append(task.partition)
                    columns["discovery_seed"].append(task.seed)
                    columns["K"].append(K)
                    columns["env_id"].append(row.env_id)
                    columns["question_id"].append(row.question_id)
                    columns["question_order"].append(row.question_order)
                    columns["n_questions"].append(1)
                    columns["episode_score"].append(row.episode_score)
                    columns["n_distinct_answers"].append(float(row.n_distinct_answers))
                    columns["acceptance_rate"].append(row.acceptance_rate)
                    columns["high_hit"].append(row.high_hit)
                continue
            # set A: one row per (config, K, instance) = the run's mean over its questions
            sums: dict[str, list[float]] = {}
            order: list[str] = []
            for row in rows:
                if row.env_id not in sums:
                    sums[row.env_id] = [0.0, 0.0, 0.0, 0.0, 0.0]
                    order.append(row.env_id)
                acc = sums[row.env_id]
                acc[0] += 1.0
                acc[1] += row.episode_score
                acc[2] += float(row.n_distinct_answers)
                acc[3] += row.acceptance_rate
                acc[4] += row.high_hit
            for env_id in order:
                acc = sums[env_id]
                columns["config_id"].append(config.config_id)
                columns["family"].append(task.family)
                columns["partition"].append(task.partition)
                columns["discovery_seed"].append(task.seed)
                columns["K"].append(K)
                columns["env_id"].append(env_id)
                columns["question_id"].append(None)
                columns["question_order"].append(None)
                columns["n_questions"].append(int(acc[0]))
                columns["episode_score"].append(acc[1] / acc[0])
                columns["n_distinct_answers"].append(acc[2] / acc[0])
                columns["acceptance_rate"].append(acc[3] / acc[0])
                columns["high_hit"].append(acc[4] / acc[0])
    top = []
    for entry in pool[:20]:
        top.append(entry.candidate.string)
    return {
        "stage": task.stage,
        "family": task.family,
        "partition": task.partition,
        "seed": task.seed,
        "unit_id": unit.unit_id,
        "rows": pl.DataFrame(columns, schema=ROW_SCHEMA),
        "pool_top": top,
        "pool_sha": _pool_sha(pool),
        "model_checkpoint": model.checkpoint_id(),
        "queries_metered": outcome.queries_metered,
        "fingerprints": fingerprints,
        "memo_ok": memo_ok,
        "eval_seeds": eval_seeds,
        "seconds": time.perf_counter() - start,
    }


# ---------------------------------------------------------------------------- stage driver


@dataclass(frozen=True)
class Plan:
    families: tuple[str, ...]
    partitions: dict[str, int]
    seeds: dict[str, int]
    cfg_json: dict[str, str]
    n_eval_a: dict[str, int]
    n_eval_b: dict[str, int]


def build_plan(smoke: bool, n_eval_a: int) -> tuple[Plan, dict[str, Any]]:
    partitions: dict[str, int] = {}
    seeds: dict[str, int] = {}
    cfg_json: dict[str, str] = {}
    eval_a: dict[str, int] = {}
    eval_b: dict[str, int] = {}
    config_info: dict[str, Any] = {}
    for family in FAMILIES_TUNED:
        original, tuned = tuning_config(family)
        partitions[family] = 1 if smoke else original.partitions
        seeds[family] = 1 if smoke else original.discovery.seeds
        cfg_json[family] = tuned.model_dump_json()
        eval_a[family] = 2 if smoke else n_eval_a
        eval_b[family] = 2 if smoke else original.n_envs.test
        config_info[family] = {
            "source_config": str(family_config(family).relative_to(REPO_ROOT)),
            "source_config_hash": original.config_hash(),
            "tuning_config_hash": tuned.config_hash(),
            "variant_label": original.variant_labels()[0],
            "partitions": partitions[family],
            "discovery_seeds": seeds[family],
            "n_eval_A_per_partition": eval_a[family],
            "n_eval_B_per_partition": eval_b[family],
        }
    plan = Plan(FAMILIES_TUNED, partitions, seeds, cfg_json, eval_a, eval_b)
    return plan, config_info


def make_tasks(
    plan: Plan, stage: str, eval_set: str, configs: Sequence[PolicyConfig], *, episode_level: bool
) -> list[UnitTask]:
    tasks = []
    n_eval = plan.n_eval_a if eval_set == "A" else plan.n_eval_b
    for family in plan.families:
        for partition in range(plan.partitions[family]):
            for seed in range(plan.seeds[family]):
                tasks.append(
                    UnitTask(
                        stage=stage,
                        family=family,
                        cfg_json=plan.cfg_json[family],
                        partition=partition,
                        seed=seed,
                        eval_set=eval_set,
                        n_eval=n_eval[family],
                        configs=tuple(configs),
                        episode_level=episode_level,
                        check_memo=True,
                        fingerprints=seed == 0,
                    )
                )
    return tasks


def execute(tasks: list[UnitTask], workers: int) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    if workers <= 1:
        for index, task in enumerate(tasks):
            outputs.append(run_unit(task))
            _progress(index + 1, len(tasks), outputs[-1])
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)), mp_context=context
        ) as executor:
            futures = []
            for task in tasks:
                futures.append(executor.submit(run_unit, task))
            done = 0
            for future in as_completed(futures):
                outputs.append(future.result())
                done += 1
                _progress(done, len(tasks), outputs[-1])
    outputs.sort(
        key=lambda out: (FAMILIES_TUNED.index(out["family"]), out["partition"], out["seed"])
    )
    return outputs


def _progress(done: int, total: int, out: dict[str, Any]) -> None:
    print(
        f"[{out['stage']}] {done}/{total} {out['family']} p{out['partition']} s{out['seed']} {out['seconds']:.1f}s",
        file=sys.stderr,
        flush=True,
    )


def run_stage(
    name: str,
    plan: Plan,
    eval_set: str,
    configs: Sequence[PolicyConfig],
    *,
    episode_level: bool,
    workers: int,
    raw_dir: Path,
    resume: bool,
) -> tuple[pl.DataFrame, list[dict[str, Any]], float]:
    """Run (or, with ``resume``, reload) one stage. Returns rows, per-unit checks and seconds."""
    raw_path = raw_dir / f"{name}.parquet"
    side_path = raw_dir / f"{name}.units.json"
    ids = []
    for config in configs:
        ids.append(config.config_id)
    signature = stable_hex(
        "stage",
        name,
        eval_set,
        json.dumps(ids),
        json.dumps(dataclasses.asdict(plan), sort_keys=True),
    )
    if resume and raw_path.exists() and side_path.exists():
        side = json.loads(side_path.read_text())
        if side.get("signature") == signature:
            print(f"[{name}] reusing {raw_path}", file=sys.stderr)
            return pl.read_parquet(raw_path), side["units"], float(side["seconds"])
    start = time.perf_counter()
    outputs = execute(
        make_tasks(plan, name, eval_set, configs, episode_level=episode_level), workers
    )
    seconds = time.perf_counter() - start
    frames = []
    units = []
    for out in outputs:
        frames.append(out["rows"])
        unit = {}
        for key, value in out.items():
            if key != "rows":
                unit[key] = value
        units.append(unit)
    rows = pl.concat(frames, how="vertical")
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(raw_path, compression="zstd")
    side_path.write_text(
        json.dumps({"signature": signature, "seconds": seconds, "units": units}, indent=1)
    )
    return rows, units, seconds


# ---------------------------------------------------------------------------- scoring


def family_scores(rows: pl.DataFrame) -> pl.DataFrame:
    """(config_id, K, family) -> mean over (partition, instance) leaves; leaves average seeds and questions.

    Set-A rows are per-run means over that run's questions; set-B rows are episodes. Weighting by
    ``n_questions`` makes both the per-leaf mean over every (seed, question) episode.
    """
    keys = ["config_id", "K", "family", "partition", "env_id"]
    ordered = rows.sort([*keys, "discovery_seed", "episode_score"], maintain_order=True)
    leaves = ordered.group_by(keys, maintain_order=True).agg(
        (
            (pl.col("episode_score") * pl.col("n_questions")).sum() / pl.col("n_questions").sum()
        ).alias("leaf"),
    )
    out = (
        leaves.sort(keys)
        .group_by(["config_id", "K", "family"], maintain_order=True)
        .agg(
            pl.col("leaf").mean().alias("score"),
            pl.len().alias("n_leaves"),
        )
    )
    return out.sort(["config_id", "K", "family"])


def wide_scores(
    rows: pl.DataFrame, families: Sequence[str]
) -> dict[tuple[str, int], dict[str, float]]:
    """{(config_id, K): {family: score, ..., "mean3": equal-weight family mean}}."""
    out: dict[tuple[str, int], dict[str, float]] = {}
    for record in family_scores(rows).iter_rows(named=True):
        key = (record["config_id"], int(record["K"]))
        if key not in out:
            out[key] = {}
        out[key][record["family"]] = float(record["score"])
    for scores in out.values():
        total = 0.0
        for family in families:
            total += scores[family]
        scores["mean3"] = total / len(families)
    return out


def select_best(
    configs: Sequence[PolicyConfig], scores: dict[tuple[str, int], dict[str, float]], policy: str
) -> PolicyConfig:
    best: PolicyConfig | None = None
    best_score = -math.inf
    for config in configs:
        if config.policy != policy or config.stage == "reference":
            continue
        score = scores[(config.config_id, SELECT_K)]["mean3"]
        if score > best_score:  # strict: ties keep the earlier config
            best = config
            best_score = score
    if best is None:
        raise RuntimeError(f"no config for {policy}")
    return best


# ---------------------------------------------------------------------------- checks


def load_session1_pools(family: str) -> dict[str, list[str]] | None:
    path = REPO_ROOT / "results" / f"exp02b_{family}" / "discovery.csv"
    if not path.exists():
        return None
    df = pl.read_csv(path, infer_schema_length=0).select(["unit_id", "rank", "string"])
    df = df.with_columns(pl.col("rank").cast(pl.Int64)).sort(["unit_id", "rank"])
    out: dict[str, list[str]] = {}
    for record in df.iter_rows(named=True):
        out.setdefault(record["unit_id"], []).append(record["string"])
    return out


def load_session1_fingerprints(family: str) -> dict[tuple[int, str], str] | None:
    path = REPO_ROOT / "results" / f"exp02b_{family}" / "environments.csv"
    if not path.exists():
        return None
    df = pl.read_csv(path, infer_schema_length=0).filter(pl.col("split").is_in(["train", "val"]))
    out: dict[tuple[int, str], str] = {}
    for record in df.iter_rows(named=True):
        out[(int(record["partition"]), record["env_id"])] = record["fingerprint"]
    return out


def verify(units_by_stage: dict[str, list[dict[str, Any]]], smoke: bool) -> dict[str, Any]:
    """Pools and train/val environments must reproduce session 1; memo and re-runs must be exact."""
    report: dict[str, Any] = {
        "pool_units_checked": 0,
        "pool_units_matched": 0,
        "pool_reference_missing": [],
        "fingerprints_checked": 0,
        "fingerprints_matched": 0,
        "fingerprint_reference_missing": [],
        "memo_checks": 0,
        "memo_passed": 0,
        "cross_stage_units": 0,
        "cross_stage_identical": 0,
        "queries_metered_max": 0,
        "eval_seed_overlap_A_B": 0,
        "failures": [],
    }
    pools: dict[str, dict[str, list[str]] | None] = {}
    prints: dict[str, dict[tuple[int, str], str] | None] = {}
    for family in FAMILIES_TUNED:
        pools[family] = load_session1_pools(family)
        prints[family] = load_session1_fingerprints(family)
        if pools[family] is None:
            report["pool_reference_missing"].append(family)
        if prints[family] is None:
            report["fingerprint_reference_missing"].append(family)
    first: dict[tuple[str, int, int], dict[str, Any]] = {}
    seeds_by_set: dict[str, set[int]] = {"A": set(), "B": set()}
    for stage, units in units_by_stage.items():
        eval_set = "B" if stage.startswith("holdout") else "A"
        for unit in units:
            key = (unit["family"], unit["partition"], unit["seed"])
            report["queries_metered_max"] = max(
                report["queries_metered_max"], int(unit["queries_metered"])
            )
            for seed in unit["eval_seeds"]:
                seeds_by_set[eval_set].add(int(seed))
            if unit["memo_ok"] is not None:
                report["memo_checks"] += 1
                if unit["memo_ok"]:
                    report["memo_passed"] += 1
                else:
                    report["failures"].append(f"memo mismatch {stage} {key}")
            if key in first:
                report["cross_stage_units"] += 1
                same = (
                    first[key]["pool_sha"] == unit["pool_sha"]
                    and first[key]["model_checkpoint"] == unit["model_checkpoint"]
                )
                if same:
                    report["cross_stage_identical"] += 1
                else:
                    report["failures"].append(f"pool/model differs across stages {stage} {key}")
                continue
            first[key] = unit
            reference = pools[unit["family"]]
            if reference is not None:
                report["pool_units_checked"] += 1
                expected = reference.get(unit["unit_id"])
                if expected is not None and expected == unit["pool_top"][: len(expected)]:
                    report["pool_units_matched"] += 1
                else:
                    report["failures"].append(
                        f"deployed pool differs from session 1: {unit['unit_id']}"
                    )
            fingerprints = prints[unit["family"]]
            if fingerprints is not None:
                for env_id, value in unit["fingerprints"].items():
                    report["fingerprints_checked"] += 1
                    if fingerprints.get((unit["partition"], env_id)) == value:
                        report["fingerprints_matched"] += 1
                    else:
                        report["failures"].append(
                            f"train/val env differs from session 1: {unit['family']} {env_id}"
                        )
    report["eval_seed_overlap_A_B"] = len(seeds_by_set["A"].intersection(seeds_by_set["B"]))
    if report["eval_seed_overlap_A_B"] > 0:
        report["failures"].append("eval sets A and B share instance seeds")
    if report["queries_metered_max"] > 2000:
        report["failures"].append("a discovery unit exceeded D = 2000")
    if report["failures"] and not smoke:
        raise RuntimeError("verification failed: " + "; ".join(report["failures"][:10]))
    return report


# ---------------------------------------------------------------------------- holdout tests


def holdout_tests(rows: pl.DataFrame, comparisons: list[tuple[str, str, str, str]]) -> pl.DataFrame:
    """Paired cluster-level tests on set B, per family (partition clusters) and pooled.

    ``comparisons``: (comparison, policy, a_config_id, b_config_id). Pooled clusters are
    (family, partition) pairs, each weighted equally by ``cluster_level_test``.
    """
    pooled = rows.with_columns(
        (pl.col("family") + ":p" + pl.col("partition").cast(pl.String)).alias("cluster")
    )
    records = []
    for comparison, policy, a, b in comparisons:
        for K in K_VALUES:
            scopes: list[tuple[str, pl.DataFrame, tuple[str, str]]] = []
            for family in FAMILIES_TUNED:
                scopes.append(
                    (
                        family,
                        rows.filter((pl.col("family") == family) & (pl.col("K") == K)),
                        ("partition", "env_id"),
                    )
                )
            scopes.append(("pooled", pooled.filter(pl.col("K") == K), ("cluster", "env_id")))
            for scope, frame, clusters in scopes:
                record: dict[str, Any] = {
                    "comparison": comparison,
                    "policy": policy,
                    "a": a,
                    "b": b,
                    "K": K,
                    "scope": scope,
                }
                if a == b:
                    record.update(
                        {
                            "mean": 0.0,
                            "lo": 0.0,
                            "hi": 0.0,
                            "t_p": 1.0,
                            "signflip_p": 1.0,
                            "n_clusters": 0,
                            "n_positive": 0,
                            "note": "identical configs",
                        }
                    )
                    records.append(record)
                    continue
                test = cluster_level_test(
                    frame, "episode_score", a, b, group_col="config_id", clusters=clusters
                )
                boot = cluster_bootstrap_test(
                    frame,
                    "episode_score",
                    a,
                    b,
                    group_col="config_id",
                    clusters=clusters,
                    n=BOOT_N,
                    seed=derive_seed(EVAL_SEED, "boot", comparison, policy, K, scope),
                )
                record.update(
                    {
                        "mean": test.mean,
                        "lo": boot.lo,
                        "hi": boot.hi,
                        "t_p": test.t_p,
                        "signflip_p": test.signflip_p,
                        "n_clusters": test.n_clusters,
                        "n_positive": test.n_positive,
                        "note": "",
                    }
                )
                records.append(record)
    df = pl.DataFrame(records, infer_schema_length=None)
    adjusted = []
    for comparison in df["comparison"].unique(maintain_order=True).to_list():
        subset = df.filter(pl.col("comparison") == comparison)
        values = holm(subset["t_p"].to_list())
        for record, value in zip(subset.iter_rows(named=True), values, strict=True):
            adjusted.append({**record, "holm_t_p_within_comparison": value})
    out = pl.DataFrame(adjusted, infer_schema_length=None)
    primary = out.filter(
        (pl.col("comparison") == "tuned_vs_fixed_ranking")
        & (pl.col("scope") == "pooled")
        & (pl.col("K") == SELECT_K)
    )
    primary_holm = holm(primary["t_p"].to_list())
    marks = {}
    for record, value in zip(primary.iter_rows(named=True), primary_holm, strict=True):
        marks[(record["policy"])] = value
    holm_primary = []
    for record in out.iter_rows(named=True):
        is_primary = (
            record["comparison"] == "tuned_vs_fixed_ranking"
            and record["scope"] == "pooled"
            and record["K"] == SELECT_K
        )
        holm_primary.append(marks[record["policy"]] if is_primary else None)
    return out.with_columns(pl.Series("holm_t_p_primary", holm_primary, dtype=pl.Float64))


# ---------------------------------------------------------------------------- outputs


def param_columns(config: PolicyConfig) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in PARAM_ORDER:
        out[name] = config.value(name)
    online = True
    for key, value in config.params:
        if key == "online":
            online = bool(value)
    out["online"] = online if config.policy != "fixed_ranking" else None
    return out


def grid_table(
    configs: Sequence[PolicyConfig],
    scores: dict[tuple[str, int], dict[str, float]],
    selected: dict[str, PolicyConfig],
) -> pl.DataFrame:
    records = []
    defaults = set()
    for policy in ADAPTIVE_POLICIES:
        defaults.add(default_config(policy).config_id)
    selected_ids = set()
    for config in selected.values():
        selected_ids.add(config.config_id)
    ranks: dict[tuple[str, int], int] = {}
    for K in K_VALUES:
        for policy in [*ADAPTIVE_POLICIES]:
            members = []
            for config in configs:
                if config.policy == policy and config.stage != "reference":
                    members.append(config)
            ordered = sorted(
                enumerate(members),
                key=lambda item, k=K: (-scores[(item[1].config_id, k)]["mean3"], item[0]),
            )
            for rank, (_, config) in enumerate(ordered):
                ranks[(config.config_id, K)] = rank + 1
    for index, config in enumerate(configs):
        for K in K_VALUES:
            score = scores[(config.config_id, K)]
            fixed = scores[(FIXED, K)]
            record: dict[str, Any] = {
                "order": index,
                "stage": config.stage,
                "policy": config.config_id if config.stage == "reference" else config.policy,
                "config_id": config.config_id,
                **param_columns(config),
                "is_session1_default": config.config_id in defaults,
                "K": K,
            }
            for family in FAMILIES_TUNED:
                record[f"score_{family}"] = score[family]
            record["score_mean3"] = score["mean3"]
            record["delta_vs_fixed_mean3"] = score["mean3"] - fixed["mean3"]
            for family in FAMILIES_TUNED:
                record[f"delta_vs_fixed_{family}"] = score[family] - fixed[family]
            record["rank_within_policy"] = ranks.get((config.config_id, K))
            record["selected_K5_rule"] = config.config_id in selected_ids
            records.append(record)
    return pl.DataFrame(records, infer_schema_length=None).sort(["order", "K"])


def selected_table(
    roles: list[tuple[str, str, PolicyConfig]],
    scores_a: dict[tuple[str, int], dict[str, float]],
    scores_b: dict[tuple[str, int], dict[str, float]],
    tests: pl.DataFrame,
) -> pl.DataFrame:
    records = []
    for role, policy, config in roles:
        for K in K_VALUES:
            a = scores_a[(config.config_id, K)]
            b = scores_b[(config.config_id, K)]
            record: dict[str, Any] = {
                "role": role,
                "policy": policy,
                "config_id": config.config_id,
                **param_columns(config),
                "K": K,
            }
            for family in FAMILIES_TUNED:
                record[f"A_{family}"] = a[family]
            record["A_mean3"] = a["mean3"]
            for family in FAMILIES_TUNED:
                record[f"B_{family}"] = b[family]
            record["B_mean3"] = b["mean3"]
            fixed_a = scores_a[(FIXED, K)]["mean3"]
            fixed_b = scores_b[(FIXED, K)]["mean3"]
            record["A_gain_vs_fixed_mean3"] = a["mean3"] - fixed_a
            record["B_gain_vs_fixed_mean3"] = b["mean3"] - fixed_b
            record["shrinkage_vs_fixed"] = (
                record["A_gain_vs_fixed_mean3"] - record["B_gain_vs_fixed_mean3"]
            )
            if role == "tuned":
                default_id = default_config(policy).config_id
                record["A_gain_vs_default_mean3"] = a["mean3"] - scores_a[(default_id, K)]["mean3"]
                record["B_gain_vs_default_mean3"] = b["mean3"] - scores_b[(default_id, K)]["mean3"]
                record["shrinkage_vs_default"] = (
                    record["A_gain_vs_default_mean3"] - record["B_gain_vs_default_mean3"]
                )
            else:
                record["A_gain_vs_default_mean3"] = None
                record["B_gain_vs_default_mean3"] = None
                record["shrinkage_vs_default"] = None
            comparison = {
                "tuned": "tuned_vs_fixed_ranking",
                "session1_default": "default_vs_fixed_ranking",
            }.get(role)
            match = None
            if comparison is not None:
                found = tests.filter(
                    (pl.col("comparison") == comparison)
                    & (pl.col("policy") == policy)
                    & (pl.col("K") == K)
                    & (pl.col("scope") == "pooled")
                )
                if found.height == 1:
                    match = found.row(0, named=True)
            for column in (
                "mean",
                "lo",
                "hi",
                "t_p",
                "signflip_p",
                "n_clusters",
                "n_positive",
                "holm_t_p_within_comparison",
                "holm_t_p_primary",
            ):
                record[f"B_pooled_vs_fixed_{column}"] = None if match is None else match[column]
            records.append(record)
    return pl.DataFrame(records, infer_schema_length=None)


def source_digest(package_dir: Path) -> str:
    digest = hashlib.sha256()
    paths = []
    for path in package_dir.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            paths.append(path)
    paths.sort()
    for path in paths:
        digest.update(str(path.relative_to(package_dir)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--n-eval-a", type=int, default=10, help="set-A instances per partition (tuning)"
    )
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "tuning")
    parser.add_argument(
        "--smoke", action="store_true", help="1 partition, 1 seed, 2 instances, tiny grid"
    )
    parser.add_argument(
        "--resume", action="store_true", help="reuse raw stage parquet with a matching signature"
    )
    args = parser.parse_args()
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(var, "1")  # inherited by spawned workers: no BLAS oversubscription
    started_at = datetime.now(UTC).isoformat()
    git_start = git_state(REPO_ROOT).model_dump()
    t0 = time.perf_counter()
    grid = SMOKE_GRID if args.smoke else GRID
    plan, config_info = build_plan(args.smoke, args.n_eval_a)
    out_dir: Path = args.out
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: coarse grid + references on set A
    coarse = [*reference_configs(), *coarse_configs(grid)]
    for policy in ADAPTIVE_POLICIES:
        found = False
        for config in coarse:
            if config.config_id == default_config(policy).config_id:
                found = True
        if not found and not args.smoke:
            raise RuntimeError(f"the session-1 default of {policy} must be a grid point")
    rows_coarse, units_coarse, sec_coarse = run_stage(
        "grid_A_coarse",
        plan,
        "A",
        coarse,
        episode_level=False,
        workers=args.workers,
        raw_dir=raw_dir,
        resume=args.resume,
    )
    scores = wide_scores(rows_coarse, FAMILIES_TUNED)
    coarse_winners: dict[str, PolicyConfig] = {}
    for policy in ADAPTIVE_POLICIES:
        coarse_winners[policy] = select_best(coarse, scores, policy)

    # Stage 2: one pre-specified refinement round on set A
    existing = set()
    for config in coarse:
        existing.add(config.config_id)
    fine: list[PolicyConfig] = []
    for policy in ADAPTIVE_POLICIES:
        new = fine_configs(coarse_winners[policy], grid, existing)
        for config in new:
            existing.add(config.config_id)
            fine.append(config)
    rows_fine, units_fine, sec_fine = run_stage(
        "grid_A_fine",
        plan,
        "A",
        fine,
        episode_level=False,
        workers=args.workers,
        raw_dir=raw_dir,
        resume=args.resume,
    )
    rows_a = pl.concat([rows_coarse, rows_fine], how="vertical")
    scores_a = wide_scores(rows_a, FAMILIES_TUNED)
    all_configs = [*coarse, *fine]
    selected: dict[str, PolicyConfig] = {}
    for policy in ADAPTIVE_POLICIES:
        selected[policy] = select_best(all_configs, scores_a, policy)
    grid_df = grid_table(all_configs, scores_a, selected)
    grid_df.write_csv(out_dir / "bandit_priors_grid.csv", float_precision=6)

    # Stage 3: held-out re-evaluation on set B (selection is frozen at this point)
    roles: list[tuple[str, str, PolicyConfig]] = []
    for reference in reference_configs():
        roles.append(("reference", reference.config_id, reference))
    for policy in ADAPTIVE_POLICIES:
        roles.append(("session1_default", policy, default_config(policy)))
    for policy in ADAPTIVE_POLICIES:
        roles.append(("tuned", policy, selected[policy]))
    holdout_configs: list[PolicyConfig] = []
    seen: set[str] = set()
    for _, _, config in roles:
        if config.config_id not in seen:
            seen.add(config.config_id)
            holdout_configs.append(config)
    rows_b, units_b, sec_b = run_stage(
        "holdout_B",
        plan,
        "B",
        holdout_configs,
        episode_level=True,
        workers=args.workers,
        raw_dir=raw_dir,
        resume=args.resume,
    )
    scores_b = wide_scores(rows_b, FAMILIES_TUNED)
    comparisons: list[tuple[str, str, str, str]] = []
    for policy in ADAPTIVE_POLICIES:
        comparisons.append(("tuned_vs_fixed_ranking", policy, selected[policy].config_id, FIXED))
    for policy in ADAPTIVE_POLICIES:
        comparisons.append(
            (
                "tuned_vs_session1_default",
                policy,
                selected[policy].config_id,
                default_config(policy).config_id,
            )
        )
    for policy in ADAPTIVE_POLICIES:
        comparisons.append(
            ("tuned_vs_model_ranking", policy, selected[policy].config_id, MODEL_RANKING)
        )
    for policy in ADAPTIVE_POLICIES:
        comparisons.append(
            ("default_vs_fixed_ranking", policy, default_config(policy).config_id, FIXED)
        )
    comparisons.append(("model_ranking_vs_fixed_ranking", MODEL_RANKING, MODEL_RANKING, FIXED))
    tests = holdout_tests(rows_b, comparisons)
    tests.write_csv(out_dir / "bandit_priors_holdout_tests.csv", float_precision=6)
    selected_table(roles, scores_a, scores_b, tests).write_csv(
        out_dir / "bandit_priors_selected.csv", float_precision=6
    )

    checks = verify(
        {"grid_A_coarse": units_coarse, "grid_A_fine": units_fine, "holdout_B": units_b}, args.smoke
    )
    n_per_policy_coarse: dict[str, int] = {}
    n_per_policy_fine: dict[str, int] = {}
    for policy in ADAPTIVE_POLICIES:
        n_per_policy_coarse[policy] = 0
        n_per_policy_fine[policy] = 0
    for config in coarse:
        if config.stage == "coarse":
            n_per_policy_coarse[config.policy] += 1
    for config in fine:
        n_per_policy_fine[config.policy] += 1
    episodes_a = int(rows_a["n_questions"].sum())
    manifest = {
        "script": "scripts/tune_bandit_priors.py",
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "smoke": args.smoke,
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "runtime_seconds": {
            "total": time.perf_counter() - t0,
            "grid_A_coarse": sec_coarse,
            "grid_A_fine": sec_fine,
            "holdout_B": sec_b,
        },
        "workers": args.workers,
        "git_at_start": git_start,
        "baleen_import_path": str(Path(baleen.__file__).resolve().parent),
        "baleen_source_sha256": source_digest(Path(baleen.__file__).resolve().parent),
        "packages": package_versions(),
        "python": sys.version.split()[0],
        "platform": f"{platform.system()}-{platform.machine()}",
        "seeds": {
            "root_seed": 20261127,
            "eval_rng_seed": EVAL_SEED,
            "burned_test_seed_never_used": BURNED_TEST_SEED,
            "eval_instance_namespaces": EVAL_NAMESPACES,
        },
        "families": config_info,
        "K": list(K_VALUES),
        "selection_K": SELECT_K,
        "selection_rule": SELECTION_RULE,
        "fine_stage_rule": FINE_RULE,
        "grid": {name: list(values) for name, values in grid.items()},
        "fixed_params": {"ridge": 4.0, "empirical_scale": 3.0, "greedy_prior_std_floor": 0.5},
        "tuned_params_by_policy": {policy: list(names) for policy, names in TUNED_PARAMS.items()},
        "grid_size": {
            "coarse_per_policy": n_per_policy_coarse,
            "fine_per_policy": n_per_policy_fine,
            "coarse_total": sum(n_per_policy_coarse.values()),
            "fine_total": len(fine),
            "references": len(reference_configs()),
            "adaptive_runs_set_A": int(rows_a.height),
            "episodes_set_A": episodes_a,
            "episodes_set_B": int(rows_b.height),
        },
        "coarse_winners": {policy: config.config_id for policy, config in coarse_winners.items()},
        "selected": {
            policy: {
                "config_id": config.config_id,
                "params": dict(config.params),
                "stage": config.stage,
            }
            for policy, config in selected.items()
        },
        "holdout_configs": [config.config_id for config in holdout_configs],
        "verification": checks,
        "test_split_guard": (
            "environments built with test_seed=EVAL_SEED and one dummy test instance that no policy "
            "touches; every scored run is on a 'tune{A,B}-*' split='val' instance whose seed was "
            "checked against all discovery/rerank/test instance seeds"
        ),
        "outputs": [
            "bandit_priors_grid.csv",
            "bandit_priors_selected.csv",
            "bandit_priors_holdout_tests.csv",
            "manifest.json",
            "raw/grid_A_coarse.parquet",
            "raw/grid_A_fine.parquet",
            "raw/holdout_B.parquet",
        ],
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=False, default=str)
    )
    print(
        json.dumps(
            {
                "selected": manifest["selected"],
                "runtime_seconds": manifest["runtime_seconds"],
                "verification_failures": checks["failures"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
