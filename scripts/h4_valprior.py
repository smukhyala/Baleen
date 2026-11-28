"""H4 with a VALIDATION prior instead of a reward model (Agent C3). Exploratory, dev data only.

Question: does an adaptive deployment policy (greedy / UCB / Thompson) beat the static
``fixed_ranking`` when its arm prior is the validation statistics of the pool
(``reward_model: null``) rather than a reward model? Agent C2 (commit 477fb44) found every
model-prior policy worse than ``fixed_ranking``; the model ranks worse than validation means.

What ``reward_model: null`` does (``src/baleen/policies/posterior.py::empirical_prior``): the
prior mean of an arm is its RAW ``val_mean`` (``train_mean`` if no validation statistic), not
a shrunken mean. Only the prior std shrinks with the sample size:
``sqrt(prior_std_floor^2 + empirical_scale^2 / (n + 1))``. In this setup every deployed arm is
reranked on the same 8 validation contexts, so the prior std is one constant for all arms and
the raw ``val_mean`` order equals the ``selection_score`` (shrunken val mean) order BEFORE
diversification. But the deployed pool is diversified (``pool_diversity_radius: 1`` defers
near-duplicates to the end), and ``fixed_ranking`` follows that deployed order while the raw
prior does not. So two prior variants are tuned (policy param ``empirical_mean``):

- ``raw``: the existing validation prior (the default);
- ``pool_rank``: the same validation means reassigned in deployed pool order, so the prior is
  non-increasing in the ``fixed_ranking`` order. Frozen greedy then equals ``fixed_ranking``
  (reference ``val_frozen_rank``), so any difference is due to adaptation alone.

Adaptation in the runner (``run_adaptive_test``): one deployment run per TEST environment; a
fresh policy per environment carries its state over that environment's 6 questions (seeded
order). ``f3_mixed`` draws each environment's hidden matcher, so a run can learn online which
pool strings this matcher accepts.

Data (dev only; never the sealed confirmatory pool)
---------------------------------------------------
The pilot replicates ``configs/pilot_v2/{size_matched,random}_r{0,1,2}.yaml``: their
pseudo-pools ``results/pilot_v2/pools/*.json`` are drawn only from the v2 DEV pool. Each derived
config keeps the template's seeds, partitions, splits and pools and changes only: discovery =
``E_fs`` at D = 8000 (2 seeds), ``regime: adaptive``, ``reward_model: null``, K in
{1, 3, 5, 10, 20}, ``oracles: false``. Seeds are the pilot seeds 7771xx / 7772xx (never the
session-1 seeds 20261127 / 31415926).

Pre-specified design (fixed before any tuning or held-out result was looked at)
------------------------------------------------------------------------------
- Tuning set: replicate ``size_matched_r0`` (16 partitions x 2 discovery seeds x 10 test envs
  x 6 questions). Held-out: ``size_matched_r1`` and ``size_matched_r2`` (primary) and
  ``random_r1`` / ``random_r2`` (secondary): different seeds, pseudo-pools and test categories.
- Grid (one stage, full products, each for empirical_mean in {raw, pool_rank}; ``ridge`` = 4
  unless listed):
  greedy   ridge {1, 4, 16} x noise_std {0.25, 0.5, 1, 3} x per_arm_tau {0, 0.25, 0.5, 1, 2}
           (greedy's argmax never uses the prior std; with tau = 0 it is also free of noise_std)
  ucb      noise_std {0.25, 0.5, 1, 3} x per_arm_tau {0, 0.5, 1, 2}
           x empirical_scale {0.25, 1, 3} x beta {0.1, 0.3, 1}, prior_std_floor 0
  thompson noise_std {0.25, 0.5, 1, 3} x per_arm_tau {0, 0.5, 1, 2}
           x empirical_scale {0.1, 0.25, 0.5, 1, 3}, prior_std_floor 0
  With no model and equal n, floor and scale only enter through one constant prior std, so the
  scale is tuned and the floor is fixed at 0.
- References: ``random_pool``, ``fixed_ranking``, ``val_frozen`` / ``val_frozen_rank`` (greedy,
  ``online: false``, raw / pool_rank prior; the latter must equal ``fixed_ranking``), the
  session-1 defaults ``*_default`` (raw) and ``*_default_rank``, and C2's model-prior tuned
  values ``*_c2`` (raw prior).
- Selection rule (SELECTION_RULE): per (policy, empirical_mean), the grid config with the highest mean K = 5
  episode score on the tuning replicate (mean over all test episodes; balanced, so equal to the
  mean of (partition, env) leaves); ties go to the earlier config in grid order. Other K are
  reported, never used to select.
- Held-out analysis: paired difference policy - ``fixed_ranking`` per K with
  ``baleen.evaluation.stats.cluster_level_test`` (leaf = (cluster, env_id) mean over discovery
  seeds and questions; cluster = partition, pooled scopes use (replicate, partition)), reporting
  the mean, the t-test and sign-flip p-values and the number of clusters better. PRIMARY family:
  the six tuned policies (3 policies x 2 prior variants) at K = 5 on the pooled size-matched
  held-out set (32 clusters), Holm over those six t-test p-values. Everything else is
  exploratory.

Usage (from the repo root)::

    .venv/bin/python scripts/h4_valprior.py configs --workers 4   # writes configs/h4v2/*.yaml (tune + held-out templates)
    .venv/bin/python scripts/h4_valprior.py tune --workers 4      # results/h4_valprior/tuning_*.csv; fills held-out policies
    .venv/bin/python -m baleen.cli run configs/h4v2/heldout_size_matched_r1.yaml --out results/h4_valprior/heldout_size_matched_r1 --workers 4
    ... (same for size_matched_r2, random_r1, random_r2)
    .venv/bin/python scripts/h4_valprior.py analyze               # results/h4_valprior/heldout_*.csv
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import polars as pl  # noqa: E402
import yaml  # noqa: E402

from baleen.evaluation.config import ExperimentConfig, LabeledSpec  # noqa: E402
from baleen.evaluation.runner import (  # noqa: E402
    build_split_environments,
    default_repo_root,
    git_state,
    package_versions,
    plan_units,
    prepare_plugins,
    run_adaptive_test,
    run_discovery_unit,
)
from baleen.evaluation.selection import diversify_pool  # noqa: E402
from baleen.evaluation.stats import cluster_level_test, holm  # noqa: E402

TEMPLATES = Path("configs/pilot_v2")
CONFIG_DIR = Path("configs/h4v2")
OUT = Path("results/h4_valprior")
TUNE_REPLICATE = "size_matched_r0"
HELDOUT_PRIMARY: tuple[str, ...] = ("size_matched_r1", "size_matched_r2")
HELDOUT_SECONDARY: tuple[str, ...] = ("random_r1", "random_r2")
FORBIDDEN_SEEDS: tuple[int, ...] = (20261127, 31415926)  # session-1 root / burned test seed
K_VALUES: tuple[int, ...] = (1, 3, 5, 10, 20)
SELECT_K = 5
FIXED = "fixed_ranking"
TUNED_POLICIES: tuple[str, ...] = ("greedy", "ucb", "thompson")
PRIOR_VARIANTS: dict[str, str] = {"raw": "raw", "pool_rank": "rank"}  # empirical_mean -> label tag
METHOD = {
    "name": "evolution",
    "params": {
        "pop": 16,
        "offspring": 32,
        "immigrants": 0.25,
        "init_generator": {"name": "freq_weighted", "params": {}},
        "surrogate": {"name": "logreg", "params": {}},
    },
    "label": "E_fs",
}
BUDGET = 8000

SELECTION_RULE = (
    "per (policy, empirical_mean), argmax over the one-stage grid of the mean K=5 episode score on the tuning "
    "replicate size_matched_r0 (mean over all test episodes); ties -> earlier config in grid order"
)
PRIMARY_RULE = (
    "tuned greedy/ucb/thompson x {raw, rank} minus fixed_ranking at K=5 on pooled held-out "
    "size_matched_r1+r2 (32 (replicate, partition) clusters), cluster_level_test t-test p, "
    "Holm over the 6 tests"
)

GRIDS: dict[str, dict[str, tuple[float, ...]]] = {
    "greedy": {
        "ridge": (1.0, 4.0, 16.0),
        "noise_std": (0.25, 0.5, 1.0, 3.0),
        "per_arm_tau": (0.0, 0.25, 0.5, 1.0, 2.0),
    },
    "ucb": {
        "noise_std": (0.25, 0.5, 1.0, 3.0),
        "per_arm_tau": (0.0, 0.5, 1.0, 2.0),
        "empirical_scale": (0.25, 1.0, 3.0),
        "beta": (0.1, 0.3, 1.0),
    },
    "thompson": {
        "noise_std": (0.25, 0.5, 1.0, 3.0),
        "per_arm_tau": (0.0, 0.5, 1.0, 2.0),
        "empirical_scale": (0.1, 0.25, 0.5, 1.0, 3.0),
    },
}
GRID_FIXED: dict[str, dict[str, float]] = {
    "greedy": {},
    "ucb": {"prior_std_floor": 0.0},
    "thompson": {"prior_std_floor": 0.0},
}
SMOKE_GRIDS: dict[str, dict[str, tuple[float, ...]]] = {
    "greedy": {"ridge": (4.0,), "noise_std": (0.5, 3.0), "per_arm_tau": (0.0, 1.0)},
    "ucb": {"noise_std": (0.5,), "per_arm_tau": (0.0, 1.0), "empirical_scale": (1.0,), "beta": (0.3,)},
    "thompson": {"noise_std": (0.5,), "per_arm_tau": (0.0, 1.0), "empirical_scale": (0.25,)},
}
# C2's model-prior tuned values (results/tuning/bandit_priors_selected.csv, commit 477fb44)
C2_TUNED: dict[str, dict[str, float]] = {
    "greedy": {"noise_std": 0.5, "per_arm_tau": 0.0},
    "ucb": {"noise_std": 0.25, "per_arm_tau": 0.0, "prior_std_floor": 0.1, "beta": 0.3},
    "thompson": {"noise_std": 0.25, "per_arm_tau": 0.0, "prior_std_floor": 0.0},
}
PARAM_COLUMNS: tuple[str, ...] = (
    "empirical_mean",
    "ridge",
    "noise_std",
    "per_arm_tau",
    "prior_std_floor",
    "empirical_scale",
    "beta",
    "online",
)


# ---------------------------------------------------------------------------- policy configs


@dataclass(frozen=True)
class PolicyConfig:
    policy: str  # registry name
    stage: str  # "reference" | "grid"
    params: tuple[tuple[str, Any], ...]
    label: str | None = None

    @property
    def config_id(self) -> str:
        if self.label is not None:
            return self.label
        parts = [self.policy]
        for name, value in self.params:
            if type(value) is str:
                parts.append(f"{name}={value}")
            else:
                parts.append(f"{name}={value:g}")
        return "|".join(parts)

    @property
    def empirical_mean(self) -> str:
        for name, value in self.params:
            if name == "empirical_mean":
                return str(value)
        return "raw"

    def spec(self, label: str | None = None) -> LabeledSpec:
        display = self.config_id if label is None else label
        return LabeledSpec(name=self.policy, params=dict(self.params), label=display)


def reference_configs() -> list[PolicyConfig]:
    out = [
        PolicyConfig(policy="random_pool", stage="reference", params=(), label="random_pool"),
        PolicyConfig(policy="fixed_ranking", stage="reference", params=(), label=FIXED),
        PolicyConfig(policy="greedy", stage="reference", params=(("online", False),), label="val_frozen"),
        PolicyConfig(
            policy="greedy",
            stage="reference",
            params=(("online", False), ("empirical_mean", "pool_rank")),
            label="val_frozen_rank",
        ),
    ]
    for policy in TUNED_POLICIES:
        out.append(PolicyConfig(policy=policy, stage="reference", params=(), label=f"{policy}_default"))
    for policy in TUNED_POLICIES:
        out.append(
            PolicyConfig(
                policy=policy, stage="reference", params=(("empirical_mean", "pool_rank"),), label=f"{policy}_default_rank"
            )
        )
    for policy in TUNED_POLICIES:
        params = []
        for name in sorted(C2_TUNED[policy]):
            params.append((name, float(C2_TUNED[policy][name])))
        out.append(PolicyConfig(policy=policy, stage="reference", params=tuple(params), label=f"{policy}_c2"))
    return out


def grid_configs(grids: dict[str, dict[str, tuple[float, ...]]]) -> list[PolicyConfig]:
    out = []
    for variant in PRIOR_VARIANTS:
        for policy in TUNED_POLICIES:
            names = list(grids[policy])
            value_lists = []
            for name in names:
                value_lists.append(grids[policy][name])
            for combo in itertools.product(*value_lists):
                params: list[tuple[str, Any]] = [("empirical_mean", variant)]
                for name, value in zip(names, combo, strict=True):
                    params.append((name, float(value)))
                for name in sorted(GRID_FIXED[policy]):
                    params.append((name, float(GRID_FIXED[policy][name])))
                out.append(PolicyConfig(policy=policy, stage="grid", params=tuple(params)))
    return out


def param_columns(config: PolicyConfig) -> dict[str, Any]:
    """Effective parameter values (registry defaults filled in) for the CSV."""
    defaults: dict[str, Any] = {
        "empirical_mean": "raw",
        "ridge": 4.0,
        "noise_std": 3.0,
        "per_arm_tau": 2.0,
        "prior_std_floor": 0.5,
        "empirical_scale": 3.0,
        "beta": 1.0,
        "online": True,
    }
    out: dict[str, Any] = {}
    given = dict(config.params)
    for name in PARAM_COLUMNS:
        if config.policy in ("random_pool", "fixed_ranking"):
            out[name] = None
            continue
        if name == "beta" and config.policy != "ucb":
            out[name] = None
            continue
        value = given.get(name, defaults[name])
        if name == "online":
            out[name] = bool(value)
        elif name == "empirical_mean":
            out[name] = str(value)
        else:
            out[name] = float(value)
    return out


# ---------------------------------------------------------------------------- configs


def derive_config(replicate: str, policies: list[LabeledSpec]) -> dict[str, Any]:
    """The pilot template with E_fs at D=8000, adaptive regime, no model, K grid, no oracles."""
    template = yaml.safe_load((TEMPLATES / f"{replicate}.yaml").read_text())
    for key in ("root_seed", "test_seed"):
        if int(template[key]) in FORBIDDEN_SEEDS:
            raise ValueError(f"{replicate}: {key} {template[key]} is a session-1 seed")
    if "pilot_v2/pools/" not in str(template["category_pools"]):
        raise ValueError(f"{replicate}: category_pools must be a dev-only pilot pseudo-pool")
    data: dict[str, Any] = {
        "name": f"h4v2_{replicate}",
        "root_seed": int(template["root_seed"]),
        "test_seed": int(template["test_seed"]),
        "family": template["family"],
        "partitions": int(template["partitions"]),
        "n_envs": template["n_envs"],
        "split_mode": template["split_mode"],
        "category_pools": template["category_pools"],
        "test_categories_per_partition": int(template["test_categories_per_partition"]),
        "near_duplicate_against": template["near_duplicate_against"],
        "discovery": {"methods": [METHOD], "budgets": [BUDGET], "seeds": int(template["discovery"]["seeds"])},
        "reward_model": None,
        "regime": "adaptive",
        "policies": [],
        "K": list(K_VALUES),
        "pool_diversity_radius": int(template["pool_diversity_radius"]),
        "oracles": False,
        "n_workers": 4,
    }
    for spec in policies:
        entry: dict[str, Any] = {"name": spec.name, "params": dict(spec.params), "label": spec.display}
        data["policies"].append(entry)
    ExperimentConfig.model_validate(data)  # fail early
    return data


def write_config(path: Path, data: dict[str, Any], header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=200)
    path.write_text(header + body)


def reference_specs() -> list[LabeledSpec]:
    out = []
    for config in reference_configs():
        out.append(config.spec())
    return out


def cmd_configs(args: argparse.Namespace) -> None:
    config_dir = Path(args.config_dir)
    header = (
        "# H4 validation-prior tuning replicate (Agent C3). Generated by scripts/h4_valprior.py configs.\n"
        "# Dev-pool-only pilot seeds; the policy grid lives in the script (this list is the references).\n"
    )
    write_config(config_dir / f"tune_{TUNE_REPLICATE}.yaml", derive_config(TUNE_REPLICATE, reference_specs()), header)
    print(f"wrote {config_dir / f'tune_{TUNE_REPLICATE}.yaml'}")


# ---------------------------------------------------------------------------- tuning


@dataclass(frozen=True)
class TuneTask:
    config_path: str
    unit_index: int
    configs: tuple[PolicyConfig, ...]


def run_tune_unit(task: TuneTask) -> list[dict[str, Any]]:
    """Discovery for one unit, then every policy config x K; one row per (config, K, env)."""
    cfg = ExperimentConfig.from_yaml(Path(task.config_path))
    prepare_plugins(cfg)
    unit = plan_units(cfg)[task.unit_index]
    envs = build_split_environments(cfg, unit.variant_index, unit.partition)
    method = cfg.discovery.methods[unit.method_index]
    outcome = run_discovery_unit(cfg, envs, method, unit.budget, unit.discovery_seed)
    pool = diversify_pool(outcome.result.pool, cfg.pool_diversity_radius)
    rows: list[dict[str, Any]] = []
    for config_index, config in enumerate(task.configs):
        spec = config.spec()
        for K in sorted(set(cfg.K)):
            episodes = run_adaptive_test(
                cfg, envs, pool, None, spec, K, unit=unit, discovery_answers=outcome.discovery_answers
            )
            sums: dict[str, float] = {}
            counts: dict[str, int] = {}
            for episode in episodes:
                sums[episode.env_id] = sums.get(episode.env_id, 0.0) + float(episode.episode_score)
                counts[episode.env_id] = counts.get(episode.env_id, 0) + 1
            for env_id in sorted(sums):
                rows.append(
                    {
                        "config_index": config_index,
                        "config_id": config.config_id,
                        "policy": config.policy,
                        "K": K,
                        "partition": unit.partition,
                        "discovery_seed": unit.discovery_seed,
                        "env_id": env_id,
                        "n_questions": counts[env_id],
                        "episode_score": sums[env_id] / counts[env_id],
                    }
                )
    return rows


def execute(tasks: list[TuneTask], workers: int) -> list[list[dict[str, Any]]]:
    if workers <= 1:
        out = []
        for task in tasks:
            out.append(run_tune_unit(task))
        return out
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=context) as executor:
        futures = []
        for task in tasks:
            futures.append(executor.submit(run_tune_unit, task))
        out = []
        done = 0
        for future in futures:
            out.append(future.result())
            done += 1
            print(f"  unit {done}/{len(tasks)} done", flush=True)
    return out


def tuned_label(policy: str, variant: str) -> str:
    return f"{policy}_{PRIOR_VARIANTS[variant]}_tuned"


def select_best(scores: pl.DataFrame) -> dict[str, dict[str, Any]]:
    """SELECTION_RULE on the per-(config, K) table; keyed by the tuned label."""
    best: dict[str, dict[str, Any]] = {}
    at_k = scores.filter((pl.col("K") == SELECT_K) & (pl.col("stage") == "grid")).sort("config_index")
    for row in at_k.iter_rows(named=True):
        key = tuned_label(row["policy"], row["empirical_mean"])
        if key not in best or row["episode_score_mean"] > best[key]["episode_score_mean"]:
            best[key] = row
    return best


def git_payload() -> dict[str, Any]:
    state = git_state(default_repo_root())
    return {"sha": state.sha, "dirty": state.dirty, "dirty_paths": state.dirty_paths}


def cmd_tune(args: argparse.Namespace) -> None:
    started = time.time()
    config_dir = Path(args.config_dir)
    out = Path(args.out)
    config_path = config_dir / f"tune_{TUNE_REPLICATE}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"{config_path}: run the 'configs' step first")
    cfg = ExperimentConfig.from_yaml(config_path)
    grids = SMOKE_GRIDS if args.smoke else GRIDS
    configs = reference_configs() + grid_configs(grids)
    ids = set()
    for config in configs:
        if config.config_id in ids:
            raise ValueError(f"duplicate config id {config.config_id}")
        ids.add(config.config_id)
    units = plan_units(cfg)
    if args.smoke:
        units = units[:2]
    tasks = []
    for index in range(len(units)):
        tasks.append(TuneTask(config_path=str(config_path), unit_index=index, configs=tuple(configs)))
    git = git_payload()
    print(f"tuning: {len(configs)} configs x {len(K_VALUES)} K x {len(units)} units, {args.workers} workers", flush=True)
    results = execute(tasks, args.workers)
    rows: list[dict[str, Any]] = []
    for unit_rows in results:
        rows.extend(unit_rows)
    leaves = pl.DataFrame(rows, infer_schema_length=None).sort(["config_index", "K", "partition", "discovery_seed", "env_id"])
    (out / "raw").mkdir(parents=True, exist_ok=True)
    leaves.write_parquet(out / "raw" / "tuning_leaves.parquet")

    stage_of: dict[str, str] = {}
    by_id: dict[str, PolicyConfig] = {}
    for config in configs:
        stage_of[config.config_id] = config.stage
        by_id[config.config_id] = config
    # leaf = (partition, env_id) mean over discovery seeds; score = mean of leaves (balanced design)
    leaf_means = leaves.group_by(["config_index", "config_id", "policy", "K", "partition", "env_id"], maintain_order=True).agg(
        pl.col("episode_score").mean()
    )
    partition_means = leaf_means.group_by(["config_index", "config_id", "K", "partition"], maintain_order=True).agg(
        pl.col("episode_score").mean()
    )
    fixed = partition_means.filter(pl.col("config_id") == FIXED).select(
        "K", "partition", pl.col("episode_score").alias("_fixed")
    )
    versus = partition_means.join(fixed, on=["K", "partition"], how="left").with_columns(
        (pl.col("episode_score") - pl.col("_fixed")).alias("_diff")
    )
    better = versus.group_by(["config_index", "K"], maintain_order=True).agg(
        (pl.col("_diff") > 0).sum().alias("partitions_better_than_fixed"),
        pl.len().alias("n_partitions"),
    )
    scores = (
        leaf_means.group_by(["config_index", "config_id", "policy", "K"], maintain_order=True)
        .agg(pl.col("episode_score").mean().alias("episode_score_mean"), pl.len().alias("n_leaves"))
        .join(better, on=["config_index", "K"], how="left")
        .sort(["config_index", "K"])
    )
    fixed_scores = scores.filter(pl.col("config_id") == FIXED).select("K", pl.col("episode_score_mean").alias("fixed_ranking_mean"))
    scores = scores.join(fixed_scores, on="K", how="left").with_columns(
        (pl.col("episode_score_mean") - pl.col("fixed_ranking_mean")).alias("diff_vs_fixed"),
        pl.col("config_id").replace_strict(stage_of).alias("stage"),
    )
    param_rows = []
    for config in configs:
        param_rows.append({"config_id": config.config_id, **param_columns(config)})
    params_frame = pl.DataFrame(param_rows, infer_schema_length=None)
    grid_table = scores.join(params_frame, on="config_id", how="left").select(
        "config_index", "config_id", "stage", "policy", *PARAM_COLUMNS, "K", "episode_score_mean",
        "fixed_ranking_mean", "diff_vs_fixed", "partitions_better_than_fixed", "n_partitions", "n_leaves",
    ).sort(["config_index", "K"])
    out.mkdir(parents=True, exist_ok=True)
    grid_table.write_csv(out / "tuning_grid.csv", float_precision=6)

    best = select_best(grid_table)
    selected_rows = []
    held_policies = reference_specs()
    for variant in PRIOR_VARIANTS:
        for policy in TUNED_POLICIES:
            label = tuned_label(policy, variant)
            row = best[label]
            config = by_id[row["config_id"]]
            held_policies.append(config.spec(label=label))
            k_scores = grid_table.filter(pl.col("config_id") == config.config_id).sort("K")
            record: dict[str, Any] = {"policy": policy, "label": label, "config_id": config.config_id}
            record.update(param_columns(config))
            for k_row in k_scores.iter_rows(named=True):
                record[f"tune_K{k_row['K']}"] = k_row["episode_score_mean"]
                record[f"tune_K{k_row['K']}_diff_vs_fixed"] = k_row["diff_vs_fixed"]
                record[f"tune_K{k_row['K']}_partitions_better"] = k_row["partitions_better_than_fixed"]
            n_grid = grid_table.filter(
                (pl.col("policy") == policy)
                & (pl.col("empirical_mean") == variant)
                & (pl.col("stage") == "grid")
                & (pl.col("K") == SELECT_K)
            ).height
            record["n_grid_configs"] = n_grid
            selected_rows.append(record)
    pl.DataFrame(selected_rows, infer_schema_length=None).write_csv(out / "tuning_selected.csv", float_precision=6)

    header = (
        "# H4 validation-prior HELD-OUT replicate (Agent C3). Generated by scripts/h4_valprior.py tune:\n"
        "# the *_tuned policies are the tuning-set winners (results/h4_valprior/tuning_selected.csv).\n"
        "# Dev-pool-only pilot seeds and pseudo-pools.\n"
    )
    written = []
    if not args.smoke:
        for replicate in HELDOUT_PRIMARY + HELDOUT_SECONDARY:
            path = config_dir / f"heldout_{replicate}.yaml"
            write_config(path, derive_config(replicate, held_policies), header)
            written.append(str(path))
    manifest = {
        "script": "scripts/h4_valprior.py tune",
        "smoke": bool(args.smoke),
        "tuning_config": str(config_path),
        "tuning_config_hash": cfg.config_hash(),
        "n_units": len(units),
        "n_configs": len(configs),
        "K": list(K_VALUES),
        "selection_rule": SELECTION_RULE,
        "primary_rule": PRIMARY_RULE,
        "grids": {policy: {name: list(values) for name, values in grids[policy].items()} for policy in TUNED_POLICIES},
        "grid_fixed": GRID_FIXED,
        "selected": {label: best[label]["config_id"] for label in sorted(best)},
        "heldout_configs": written,
        "git_at_start": git,
        "packages": package_versions(),
        "python": sys.version.split()[0],
        "workers": args.workers,
        "runtime_s": round(time.time() - started, 1),
    }
    (out / "tuning_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    for label in sorted(best):
        print(f"selected {label}: {best[label]['config_id']} K5 {best[label]['episode_score_mean']:.4f} (diff vs fixed {best[label]['diff_vs_fixed']:+.4f})")
    print(f"tuning done in {time.time() - started:.0f}s -> {out}")


# ---------------------------------------------------------------------------- held-out analysis


def load_heldout(out: Path, replicate: str) -> pl.DataFrame:
    path = out / f"heldout_{replicate}" / "episodes.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run baleen.cli run configs/h4v2/heldout_{replicate}.yaml first")
    frame = pl.read_csv(path, infer_schema_length=None)
    manifest = json.loads((out / f"heldout_{replicate}" / "manifest.json").read_text())
    if manifest["validation"]["errors"] != 0:
        raise RuntimeError(f"{replicate}: validation errors in the run")
    return frame.select(
        pl.lit(replicate).alias("replicate"),
        "partition",
        "discovery_seed",
        "env_id",
        "question_id",
        "policy",
        "K",
        "episode_score",
    ).with_columns((pl.lit(replicate) + ":p" + pl.col("partition").cast(pl.String)).alias("cluster"))


def primary_labels() -> list[str]:
    out = []
    for variant in PRIOR_VARIANTS:
        for policy in TUNED_POLICIES:
            out.append(tuned_label(policy, variant))
    return out


def cmd_analyze(args: argparse.Namespace) -> None:
    out = Path(args.out)
    frames = {}
    for replicate in HELDOUT_PRIMARY + HELDOUT_SECONDARY:
        frames[replicate] = load_heldout(out, replicate)
    scopes: list[tuple[str, pl.DataFrame]] = [
        ("pooled_size_matched", pl.concat([frames[r] for r in HELDOUT_PRIMARY])),
    ]
    for replicate in HELDOUT_PRIMARY:
        scopes.append((replicate, frames[replicate]))
    scopes.append(("pooled_random", pl.concat([frames[r] for r in HELDOUT_SECONDARY])))
    for replicate in HELDOUT_SECONDARY:
        scopes.append((replicate, frames[replicate]))

    policies = frames[HELDOUT_PRIMARY[0]]["policy"].unique(maintain_order=True).to_list()
    mean_rows = []
    test_rows = []
    for scope, frame in scopes:
        for K in K_VALUES:
            at_k = frame.filter(pl.col("K") == K)
            # Fix the summation order (keys AND value) so means are byte-stable across runs.
            ordered = at_k.select(["cluster", "env_id", "policy", "episode_score"]).sort(["cluster", "env_id", "policy", "episode_score"])
            leaves = ordered.group_by(["cluster", "env_id", "policy"], maintain_order=True).agg(pl.col("episode_score").mean())
            for policy in policies:
                values = leaves.filter(pl.col("policy") == policy)["episode_score"]
                mean_rows.append(
                    {"scope": scope, "policy": policy, "K": K, "episode_score_mean": float(values.mean()), "n_leaves": values.len()}
                )
                if policy == FIXED:
                    continue
                test = cluster_level_test(at_k, "episode_score", policy, FIXED, group_col="policy", clusters=("cluster", "env_id"))
                test_rows.append(
                    {
                        "scope": scope,
                        "policy": policy,
                        "K": K,
                        "diff_vs_fixed": test.mean,
                        "t_p": test.t_p,
                        "signflip_p": test.signflip_p,
                        "n_clusters": test.n_clusters,
                        "n_clusters_better": test.n_positive,
                    }
                )
    tests = pl.DataFrame(test_rows, infer_schema_length=None)
    primary_mask = (
        (pl.col("scope") == "pooled_size_matched")
        & (pl.col("K") == SELECT_K)
        & pl.col("policy").is_in(primary_labels())
    )
    primary = tests.filter(primary_mask)
    adjusted = holm(primary["t_p"].to_list())
    marks = {}
    for row, value in zip(primary.iter_rows(named=True), adjusted, strict=True):
        marks[row["policy"]] = value
    holm_column = []
    for row in tests.iter_rows(named=True):
        is_primary = row["scope"] == "pooled_size_matched" and row["K"] == SELECT_K and row["policy"] in marks
        holm_column.append(marks[row["policy"]] if is_primary else None)
    tests = tests.with_columns(
        pl.Series("holm_t_p_primary", holm_column, dtype=pl.Float64),
    )
    # exploratory Holm within each (scope, K) over all non-fixed policies
    within = []
    for row_group in tests.partition_by(["scope", "K"], maintain_order=True):
        values = holm(row_group["t_p"].to_list())
        within.append(row_group.with_columns(pl.Series("holm_t_p_within_scope_K", values, dtype=pl.Float64)))
    tests = pl.concat(within)
    pl.DataFrame(mean_rows, infer_schema_length=None).write_csv(out / "heldout_means.csv", float_precision=6)
    tests.write_csv(out / "heldout_tests.csv", float_precision=6)

    # consistency: adaptive fixed_ranking must reproduce the pilot's static E_fs D=8000 scores
    checks = []
    for replicate in HELDOUT_PRIMARY + HELDOUT_SECONDARY + (TUNE_REPLICATE,):
        pilot = Path("results/pilot_v2") / replicate / "episodes.csv"
        if not pilot.exists():
            checks.append({"replicate": replicate, "K": None, "status": "skipped (no pilot episodes)", "max_abs_diff": None, "n": None})
            continue
        static = pl.read_csv(pilot, infer_schema_length=None).filter(
            (pl.col("method") == "E_fs") & (pl.col("D") == BUDGET)
        )
        if replicate == TUNE_REPLICATE:
            # tuning leaves are per-(partition, seed, env) means over questions
            leaves_path = out / "raw" / "tuning_leaves.parquet"
            if not leaves_path.exists():
                checks.append({"replicate": replicate, "K": None, "status": "skipped (no tuning leaves)", "max_abs_diff": None, "n": None})
                continue
            tuned = pl.read_parquet(leaves_path).filter(pl.col("config_id") == FIXED)
            for K in sorted(set(static["K"].to_list())):
                mine = tuned.filter(pl.col("K") == K).select(
                    "partition", "discovery_seed", "env_id", pl.col("episode_score").alias("_mine")
                )
                theirs = (
                    static.filter(pl.col("K") == K)
                    .group_by(["partition", "discovery_seed", "env_id"])
                    .agg(pl.col("episode_score").mean().alias("_static"))
                )
                joined = mine.join(theirs, on=["partition", "discovery_seed", "env_id"], how="inner")
                diff = None
                if joined.height > 0:
                    diff = float((joined["_mine"] - joined["_static"]).abs().max())
                status = "MISMATCH"
                if joined.height == mine.height and diff is not None and diff < 1e-9:
                    status = "identical (env means)"
                checks.append({"replicate": replicate, "K": K, "status": status, "max_abs_diff": diff, "n": joined.height})
            continue
        for K in sorted(set(static["K"].to_list())):
            mine = frames[replicate].filter((pl.col("policy") == FIXED) & (pl.col("K") == K)).select(
                "partition", "discovery_seed", "env_id", "question_id", pl.col("episode_score").alias("_mine")
            )
            theirs = static.filter(pl.col("K") == K).select(
                "partition", "discovery_seed", "env_id", "question_id", pl.col("episode_score").alias("_static")
            )
            joined = mine.join(theirs, on=["partition", "discovery_seed", "env_id", "question_id"], how="inner")
            diff = float((joined["_mine"] - joined["_static"]).abs().max()) if joined.height else None
            status = "identical" if joined.height == mine.height and diff == 0.0 else "MISMATCH"
            checks.append({"replicate": replicate, "K": K, "status": status, "max_abs_diff": diff, "n": joined.height})
    pl.DataFrame(checks, infer_schema_length=None).write_csv(out / "heldout_consistency.csv", float_precision=6)

    shown = tests.filter(pl.col("scope") == "pooled_size_matched").sort(["K", "policy"])
    with pl.Config(tbl_rows=200, tbl_cols=20, tbl_width_chars=200):
        print(shown)
        print(pl.DataFrame(checks, infer_schema_length=None))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["configs", "tune", "analyze"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="tiny grid, 2 units (tune only)")
    parser.add_argument("--config-dir", default=str(CONFIG_DIR))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    if args.workers > 4:
        raise SystemExit("at most 4 workers (shared machine)")
    if args.command == "configs":
        cmd_configs(args)
    elif args.command == "tune":
        cmd_tune(args)
    else:
        cmd_analyze(args)


if __name__ == "__main__":
    main()
