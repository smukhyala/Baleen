"""H4, powered with many discovery seeds (Agent C4). Exploratory, dev data only.

Question: is H4 (an adaptive deployment policy beats the static ``fixed_ranking``) worth a future
confirmatory study? Agent C3 (``scripts/h4_valprior.py``, commit d741986) found the rank-aligned
validation-prior policies +0.06 to +0.09 per question at K = 5 on held-out replicates, with only
2 discovery seeds (best Holm p = 0.12). In the v2 study almost all variance of a paired contrast
was within-partition discovery-seed noise, so this study re-estimates the effect and its variance
components with 16 discovery seeds per partition, then sizes a future design.

FROZEN DESIGN (written before any run of this script; nothing below is tuned on the data here)
=============================================================================================

Policies (frozen exactly as C3 selected them on its tuning replicate ``size_matched_r0``;
``results/h4_valprior/tuning_selected.csv``, copied verbatim from
``configs/h4v2/heldout_size_matched_r1.yaml``; ``configs`` re-verifies both)
- PRIMARY family F1 (prior aligned to the deployed pool order, ``empirical_mean: pool_rank``):
  ``greedy_rank_tuned``, ``ucb_rank_tuned``, ``thompson_rank_tuned``.
  Why the rank variants are primary: C3 showed (on its held-out data, not on this study's seeds)
  that the raw prior's losses at large K are an ordering artifact. Only with ``pool_rank`` does
  frozen greedy reproduce ``fixed_ranking`` exactly, so only then is "adaptive - fixed_ranking"
  the effect of adaptation alone. This family choice uses C3's held-out results, which share
  pseudo-pools (and most test categories) with this study, which is one reason this study is
  exploratory.
- SECONDARY: ``greedy_raw_tuned``, ``ucb_raw_tuned``, ``thompson_raw_tuned`` (C3's other three).
- REFERENCES: ``fixed_ranking`` (the comparator), ``random_pool``, and ``val_frozen_rank``
  (greedy, ``online: false``, ``pool_rank`` prior). ``val_frozen_rank`` must reproduce
  ``fixed_ranking`` episode for episode; ``analyze`` aborts otherwise.

Data (dev only; the sealed confirmatory categories are never read)
- f3_mixed, lexicon v2, ``category_pool: dev``, ``split_mode: pooled`` with the DEV-ONLY
  pseudo-pools ``results/pilot_v2/pools/<replicate>.json`` (never ``data/lexicons/v2_pools.json``).
  Everything else (16 partitions x 6 test categories, n_envs 10/5/10, near-duplicates against
  train+val, ``pool_diversity_radius: 1``) is copied from ``configs/pilot_v2/<replicate>.yaml``.
- Discovery: E_fs (evolution, freq_weighted init, logreg surrogate) at D = 8000.
  ``regime: adaptive``, ``reward_model: null``, ``oracles: false``, 4 workers.
- Replicates (none is C3's tuning replicate ``size_matched_r0``) and NEW seeds (range
  778000-778999, none in ``data/burned_seeds.txt`` before this study):
    PRIMARY    size_matched_r1  root 778011  test 778111
               size_matched_r2  root 778012  test 778112
    SECONDARY  random_r0        root 778020  test 778120   (never used by C3)
               random_r1        root 778021  test 778121
               random_r2        root 778022  test 778122
- Discovery seeds: 16 per partition (0-15) in every replicate.
  Compute rule, fixed in advance: ``timing`` measures the per-unit cost on C3's TUNING replicate
  (already-used seeds; scores are discarded). The primary replicates always run at 16 seeds. The
  secondary replicates run in the order r0, r1, r2 at 16 seeds each while the projected total
  wall-clock stays within 100 minutes; any that do not fit are dropped (r2 first). The report says
  which ran.
  RUN RECORD (2026-11-29; a compute outcome, decided before any score was looked at). ``timing``
  projected 37 min for all five replicates. But it omits the runner's observation recording and
  validation, and the machine was shared, with load 13-24 on 14 cores. The primaries actually
  took 1335 s + 3674 s = 83 min. Re-projected with those measured times, any secondary replicate
  exceeds the 100-minute limit, so random_r0/r1/r2 were all dropped: the run was stopped during
  random_r0 and its partial output deleted (``results/h4_powered/logs/h4_powered_run.log``). Their
  configs remain, and their seeds are burned. ``analyze`` therefore reports only the size-matched
  scopes.
- K in {5, 10, 20}. K = 5 is primary, K = 20 is the guard, and K = 10 is descriptive.

Contrast and unit of analysis
- Contrast: (adaptive policy) - ``fixed_ranking``, paired on IDENTICAL discovery. Both run on the
  same unit's pool, with the same episode RNG streams and question order; the runner keys none of
  these by policy.
- Leaf = (cluster, env_id) mean over discovery seeds and questions. Cluster = partition. In a
  pooled scope, cluster = (replicate, partition). Test = ``baleen.evaluation.stats.cluster_level_test``:
  a one-sample t-test and a sign-flip test on cluster means. The design is balanced, so a
  cluster mean equals the mean of its per-(partition, seed) contrasts; ``analyze`` asserts this.
- PRIMARY test: F1 at K = 5 on scope ``pooled_size_matched`` (32 clusters), with the t-test p
  Holm-adjusted over the 3 policies. Also reported: Holm over C3's family of 6 tuned policies,
  Holm within each (scope, K), every replicate on its own, and ``pooled_random``.
  Size-matched r1 and r2 share most test categories (63-68 of 96 pairwise, v2 prereg Evidence 1).
  Their pooled clusters are different groupings of overlapping categories, so pooled p-values
  are optimistic if category effects matter.

Variance decomposition (per scope, policy and K)
- d_ps = contrast of partition p and discovery seed s (mean over its 10 envs x 6 questions).
- One-way random effects d_ps = mu + b_p + e_ps, estimated by the method of moments:
  sigma_w^2 = the mean over partitions of the across-seed sample variance of d_ps;
  sigma_b^2 = max(0, Var_p(mean_s d_ps) - sigma_w^2 / S). Also reported: the ANOVA F test of
  sigma_b^2 = 0, and nested-seed levers (the first s in {2, 4, 8, 16} seeds), comparing the
  observed SD of cluster means with the model's sqrt(sigma_b^2 + sigma_w^2 / s).

Power for a future confirmatory design (same method as ``scripts/pilot_v2.py design``)
- A cluster mean over s seeds has SD sqrt(sigma_b^2 + sigma_w^2 / s). Its components come from
  ``pooled_size_matched`` for each F1 policy at K = 5 (and K = 20 for the guard).
- Two-sided one-sample t-test, df = n - 1, noncentral t. Alpha 0.05 and 0.05/3 (the worst-case
  Holm step for a 3-policy family).
- Delta in {observed (this study's pooled estimate), 0.05, 0.10}. Partitions in
  {16, 24, 32, 38, 48, 64, 96}, seeds in {2, 4, 8, 16, 32, 64}. SD scenarios: "estimated" and
  "sd_x1.5" (the sensitivity case of ``scripts/power_v2.py``).

Success criteria (evaluated mechanically by ``analyze`` -> ``decision.csv``)
- C1 effect: at least one F1 policy has a positive mean and a Holm-adjusted p < 0.05 (primary
  test).
- C2 guard: no F1 policy is worse than ``fixed_ranking`` at K = 20 on ``pooled_size_matched``
  (negative mean with unadjusted t p < 0.05).
- C3 replication: the policy meeting C1 has a positive K = 5 mean in BOTH size-matched replicates.
- C4 relevance: its pooled K = 5 mean is at least 0.05 per question.
- Verdict:
  - PURSUE (a confirmatory H4 is worth designing; size it with ``power.csv``) if C1-C4 hold for
    some F1 policy.
  - DROP if every F1 policy's upper 95% t-interval bound at K = 5 on ``pooled_size_matched`` is
    below 0.05, so an effect of 0.05 or more is ruled out.
  - INCONCLUSIVE otherwise.
- Integrity (any failure aborts ``analyze``): 0 validation errors and every unit within budget
  in every manifest; a balanced design; ``val_frozen_rank`` identical to ``fixed_ranking``.

Outputs (``results/h4_powered/``). All CSVs are byte-stable except the three ``compute_*.csv``
files, which hold wall-clock seconds and are machine-dependent.
- ``<replicate>/``: runner outputs (episodes.csv and discovery.csv are gitignored and regenerated)
- ``tests.csv``: paired tests; ``means.csv``: mean episode score by policy
- ``per_partition.csv``: per-cluster paired differences; ``per_partition_seed.csv``: d_ps
- ``variance.csv``: variance components; ``variance_levers.csv``: nested-seed check
- ``power.csv``: the power grid; ``power_required.csv``: partitions needed for 80% power
- ``cost.csv``: deterministic per-unit query counts
- ``compute_timing.csv``: seconds per stage and per (policy, K), from ``timing``
- ``compute_projection.csv``: the compute rule's projection
- ``compute_timing_runs.csv``: wall-clock of each run
- ``decision.csv``: C1-C4 and the verdict; ``integrity.csv``: integrity checks

Usage (from the worktree root; PY = PYTHONPATH=$(pwd)/src POLARS_MAX_THREADS=1 .venv python)::

    $PY scripts/h4_powered.py configs                 # configs/h4_powered/*.yaml (then scripts/burned_seeds.py)
    $PY scripts/h4_powered.py timing --workers 4      # per-unit cost on C3's tuning replicate -> projection
    $PY scripts/h4_powered.py run --replicates size_matched_r1 size_matched_r2 random_r0 ... --workers 4
    $PY scripts/h4_powered.py analyze
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import polars as pl  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

from baleen.evaluation.config import ExperimentConfig  # noqa: E402
from baleen.evaluation.stats import cluster_level_test, holm  # noqa: E402

TEMPLATES = Path("configs/pilot_v2")
C3_HELDOUT = Path("configs/h4v2/heldout_size_matched_r1.yaml")
C3_SELECTED = Path("results/h4_valprior/tuning_selected.csv")
C3_TUNE_CONFIG = Path("configs/h4v2/tune_size_matched_r0.yaml")
CONFIG_DIR = Path("configs/h4_powered")
OUT = Path("results/h4_powered")
BURNED = Path("data/burned_seeds.txt")
SEALED_POOLS = "data/lexicons/v2_pools.json"
PSEUDO_POOL_PREFIX = "results/pilot_v2/pools/"
SEED_RANGE = (778000, 778999)

PRIMARY_REPLICATES: tuple[str, ...] = ("size_matched_r1", "size_matched_r2")
SECONDARY_REPLICATES: tuple[str, ...] = ("random_r0", "random_r1", "random_r2")
SEEDS: dict[str, tuple[int, int]] = {
    "size_matched_r1": (778011, 778111),
    "size_matched_r2": (778012, 778112),
    "random_r0": (778020, 778120),
    "random_r1": (778021, 778121),
    "random_r2": (778022, 778122),
}
DISCOVERY_SEEDS = 16
K_VALUES: tuple[int, ...] = (5, 10, 20)
PRIMARY_K = 5
GUARD_K = 20
WORKERS = 4
PROJECTION_LIMIT_S = 100 * 60
METHOD: dict[str, Any] = {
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

FIXED = "fixed_ranking"
IDENTITY_CHECK = "val_frozen_rank"
PRIMARY_FAMILY: tuple[str, ...] = ("greedy_rank_tuned", "ucb_rank_tuned", "thompson_rank_tuned")
SECONDARY_FAMILY: tuple[str, ...] = ("greedy_raw_tuned", "ucb_raw_tuned", "thompson_raw_tuned")
C3_FAMILY: tuple[str, ...] = SECONDARY_FAMILY + PRIMARY_FAMILY

# Frozen policy list: (registry name, params, label). The tuned params are C3's selections,
# verbatim (``configs`` checks them against C3's held-out config and tuning_selected.csv).
POLICIES: tuple[tuple[str, dict[str, Any], str], ...] = (
    ("fixed_ranking", {}, FIXED),
    ("random_pool", {}, "random_pool"),
    ("greedy", {"online": False, "empirical_mean": "pool_rank"}, IDENTITY_CHECK),
    ("greedy", {"empirical_mean": "raw", "ridge": 4.0, "noise_std": 3.0, "per_arm_tau": 0.5}, "greedy_raw_tuned"),
    (
        "ucb",
        {"empirical_mean": "raw", "noise_std": 1.0, "per_arm_tau": 0.0, "empirical_scale": 3.0, "beta": 0.3, "prior_std_floor": 0.0},
        "ucb_raw_tuned",
    ),
    (
        "thompson",
        {"empirical_mean": "raw", "noise_std": 1.0, "per_arm_tau": 0.0, "empirical_scale": 1.0, "prior_std_floor": 0.0},
        "thompson_raw_tuned",
    ),
    ("greedy", {"empirical_mean": "pool_rank", "ridge": 16.0, "noise_std": 3.0, "per_arm_tau": 0.25}, "greedy_rank_tuned"),
    (
        "ucb",
        {"empirical_mean": "pool_rank", "noise_std": 3.0, "per_arm_tau": 0.0, "empirical_scale": 3.0, "beta": 1.0, "prior_std_floor": 0.0},
        "ucb_rank_tuned",
    ),
    (
        "thompson",
        {"empirical_mean": "pool_rank", "noise_std": 0.5, "per_arm_tau": 0.0, "empirical_scale": 1.0, "prior_std_floor": 0.0},
        "thompson_rank_tuned",
    ),
)
# tuning_selected.csv column -> policy param (C3 wrote the effective values, defaults filled in)
SELECTED_PARAM_COLUMNS: tuple[str, ...] = ("empirical_mean", "ridge", "noise_std", "per_arm_tau", "prior_std_floor", "empirical_scale", "beta")

POWER_ALPHAS: tuple[float, ...] = (0.05, 0.05 / 3)
POWER_PARTITIONS: tuple[int, ...] = (16, 24, 32, 38, 48, 64, 96)
POWER_SEEDS: tuple[int, ...] = (2, 4, 8, 16, 32, 64)
POWER_DELTAS: tuple[float, ...] = (0.05, 0.10)
SD_SCENARIOS: dict[str, float] = {"estimated": 1.0, "sd_x1.5": 1.5}
TARGET_POWER = 0.80
MAX_REQUIRED_PARTITIONS = 2000
LEVER_SEEDS: tuple[int, ...] = (2, 4, 8, 16)
RELEVANCE = 0.05
ALPHA = 0.05
ROUND = 12


# ---------------------------------------------------------------------------- configs


def policy_entries() -> list[dict[str, Any]]:
    out = []
    for name, params, label in POLICIES:
        out.append({"name": name, "params": dict(params), "label": label})
    return out


def verify_frozen_policies(c3_config: dict[str, Any], selected: pl.DataFrame) -> None:
    """The frozen tuned params equal C3's held-out config entries AND its tuning selection."""
    c3_by_label: dict[str, dict[str, Any]] = {}
    for entry in c3_config["policies"]:
        c3_by_label[entry["label"]] = entry
    selected_by_label: dict[str, dict[str, Any]] = {}
    for row in selected.iter_rows(named=True):
        selected_by_label[row["label"]] = row
    for name, params, label in POLICIES:
        if label not in c3_by_label:
            raise ValueError(f"{label}: not in C3's held-out config")
        theirs = c3_by_label[label]
        if theirs["name"] != name or dict(theirs["params"]) != params:
            raise ValueError(f"{label}: frozen spec {name} {params} differs from C3's {theirs}")
        if label not in C3_FAMILY:
            continue
        row = selected_by_label[label]
        if row["policy"] != name:
            raise ValueError(f"{label}: policy {name} != tuning_selected {row['policy']}")
        for column in SELECTED_PARAM_COLUMNS:
            if column not in params:
                continue
            value = params[column]
            recorded = row[column]
            if column == "empirical_mean":
                if str(recorded) != value:
                    raise ValueError(f"{label}: {column} {value} != tuning_selected {recorded}")
            elif recorded is None or abs(float(recorded) - float(value)) > 1e-9:
                raise ValueError(f"{label}: {column} {value} != tuning_selected {recorded}")


def read_burned(path: Path) -> dict[int, str]:
    """``{seed: first source}`` from data/burned_seeds.txt (``<seed>  # <source> (+n more)``)."""
    out: dict[int, str] = {}
    for line in path.read_text().splitlines():
        parts = line.split("#", 1)
        text = parts[0].strip()
        if not text:
            continue
        source = ""
        if len(parts) == 2:
            source = parts[1].strip()
        out[int(text)] = source
    return out


OWN_SOURCES: tuple[str, ...] = (CONFIG_DIR.as_posix() + "/", OUT.as_posix() + "/")


def check_seeds(replicate: str, root: int, test: int, burned: dict[int, str]) -> None:
    """New seeds only: in SEED_RANGE, and not burned unless this study's own configs burned them."""
    if root == test:
        raise ValueError(f"{replicate}: root and test seed are equal")
    for seed in (root, test):
        if seed < SEED_RANGE[0] or seed > SEED_RANGE[1]:
            raise ValueError(f"{replicate}: seed {seed} outside {SEED_RANGE}")
        if seed in burned and not burned[seed].startswith(OWN_SOURCES):
            raise ValueError(f"{replicate}: seed {seed} is already burned by {burned[seed]} (data/burned_seeds.txt)")


def check_dev_only(data: dict[str, Any]) -> None:
    pools = str(data["category_pools"])
    if pools == SEALED_POOLS or not pools.startswith(PSEUDO_POOL_PREFIX):
        raise ValueError(f"category_pools must be a dev-only pilot pseudo-pool, got {pools}")
    if data["family"]["params"].get("category_pool") != "dev":
        raise ValueError("family category_pool must be 'dev'")
    if str(data["name"]).startswith("confirm_"):
        raise ValueError("never create a confirm_* config")


def derive_config(replicate: str, seeds: tuple[int, int] | None = None) -> dict[str, Any]:
    """The pilot template's split/pool settings with E_fs D=8000, adaptive, new seeds, frozen policies."""
    template = yaml.safe_load((TEMPLATES / f"{replicate}.yaml").read_text())
    root, test = SEEDS[replicate] if seeds is None else seeds
    data: dict[str, Any] = {
        "name": f"h4p_{replicate}",
        "root_seed": root,
        "test_seed": test,
        "family": template["family"],
        "partitions": int(template["partitions"]),
        "n_envs": template["n_envs"],
        "split_mode": template["split_mode"],
        "category_pools": template["category_pools"],
        "test_categories_per_partition": int(template["test_categories_per_partition"]),
        "near_duplicate_against": template["near_duplicate_against"],
        "discovery": {"methods": [METHOD], "budgets": [BUDGET], "seeds": DISCOVERY_SEEDS},
        "reward_model": None,
        "regime": "adaptive",
        "policies": policy_entries(),
        "K": list(K_VALUES),
        "pool_diversity_radius": int(template["pool_diversity_radius"]),
        "oracles": False,
        "n_workers": WORKERS,
    }
    check_dev_only(data)
    ExperimentConfig.model_validate(data)
    return data


def write_config(path: Path, data: dict[str, Any], header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=200)
    path.write_text(header + body)


def cmd_configs(args: argparse.Namespace) -> None:
    config_dir = Path(args.config_dir)
    verify_frozen_policies(yaml.safe_load(C3_HELDOUT.read_text()), pl.read_csv(C3_SELECTED, infer_schema_length=None))
    burned = read_burned(BURNED)
    header = (
        "# H4 powered (Agent C4). Generated by scripts/h4_powered.py configs; design in its docstring.\n"
        "# DEV-POOL-ONLY pseudo-pool, new seeds (778000-778999), C3's frozen tuned policies, 16 discovery seeds.\n"
    )
    for replicate in PRIMARY_REPLICATES + SECONDARY_REPLICATES:
        root, test = SEEDS[replicate]
        path = config_dir / f"{replicate}.yaml"
        check_seeds(replicate, root, test, burned)
        write_config(path, derive_config(replicate), header)
        print(f"wrote {path}")


# ---------------------------------------------------------------------------- timing


@dataclass(frozen=True)
class TimingTask:
    config_path: str
    unit_index: int


def time_unit(task: TimingTask) -> list[dict[str, Any]]:
    """Wall-clock of discovery and of each (policy, K) deployment run for one unit. Scores discarded."""
    from baleen.evaluation.runner import (
        build_split_environments,
        plan_units,
        prepare_plugins,
        run_adaptive_test,
        run_discovery_unit,
    )
    from baleen.evaluation.selection import diversify_pool

    cfg = ExperimentConfig.from_yaml(Path(task.config_path))
    prepare_plugins(cfg)
    unit = plan_units(cfg)[task.unit_index]
    rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    envs = build_split_environments(cfg, unit.variant_index, unit.partition)
    rows.append({"unit_index": task.unit_index, "stage": "environments", "policy": None, "K": None, "seconds": time.perf_counter() - start})
    start = time.perf_counter()
    outcome = run_discovery_unit(cfg, envs, cfg.discovery.methods[unit.method_index], unit.budget, unit.discovery_seed)
    pool = diversify_pool(outcome.result.pool, cfg.pool_diversity_radius)
    rows.append({"unit_index": task.unit_index, "stage": "discovery", "policy": None, "K": None, "seconds": time.perf_counter() - start})
    for policy in cfg.policies:
        for K in sorted(set(cfg.K)):
            start = time.perf_counter()
            run_adaptive_test(cfg, envs, pool, None, policy, K, unit=unit, discovery_answers=outcome.discovery_answers)
            rows.append(
                {"unit_index": task.unit_index, "stage": "deployment", "policy": policy.display, "K": K, "seconds": time.perf_counter() - start}
            )
    return rows


def timing_config(path: Path) -> None:
    """C3's tuning replicate (already-used seeds, never evaluated here) with this study's policies/K."""
    tune = yaml.safe_load(C3_TUNE_CONFIG.read_text())
    data = derive_config("size_matched_r0", seeds=(int(tune["root_seed"]), int(tune["test_seed"])))
    data["name"] = "h4p_timing_on_c3_tuning_replicate"
    data["discovery"]["seeds"] = int(tune["discovery"]["seeds"])
    ExperimentConfig.model_validate(data)
    write_config(path, data, "# Timing only (scripts/h4_powered.py timing): C3's tuning replicate seeds; scores discarded.\n")


def cmd_timing(args: argparse.Namespace) -> None:
    out = Path(args.out)
    scratch = out / "raw"
    scratch.mkdir(parents=True, exist_ok=True)
    config_path = scratch / "timing_config.yaml"
    timing_config(config_path)
    tasks = []
    for index in range(args.units):
        tasks.append(TimingTask(config_path=str(config_path), unit_index=index))
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    if args.workers <= 1:
        for task in tasks:
            rows.extend(time_unit(task))
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)), mp_context=context) as executor:
            futures = []
            for task in tasks:
                futures.append(executor.submit(time_unit, task))
            for future in futures:
                rows.extend(future.result())
    elapsed = time.perf_counter() - started
    frame = pl.DataFrame(rows, schema={"unit_index": pl.Int64, "stage": pl.String, "policy": pl.String, "K": pl.Int64, "seconds": pl.Float64})
    per_unit = frame.group_by("unit_index").agg(pl.col("seconds").sum())
    unit_seconds = float(per_unit["seconds"].mean())
    projection = []
    total = 0.0
    for replicate in PRIMARY_REPLICATES + SECONDARY_REPLICATES:
        cfg = yaml.safe_load((Path(args.config_dir) / f"{replicate}.yaml").read_text())
        units = int(cfg["partitions"]) * int(cfg["discovery"]["seeds"])
        seconds = units * unit_seconds / args.workers
        total += seconds
        projection.append({"replicate": replicate, "units": units, "projected_wall_s": round(seconds, 1), "cumulative_wall_s": round(total, 1)})
    breakdown = (
        frame.with_columns(pl.col("policy").fill_null(""), pl.col("K").fill_null(0))
        .group_by(["stage", "policy", "K"])
        .agg(pl.col("seconds").mean().alias("mean_seconds_per_unit"), pl.len().alias("n_units"))
        .sort(["stage", "policy", "K"])
    )
    breakdown = breakdown.with_columns(
        pl.lit("timing on C3 tuning replicate (scores discarded)").alias("source"),
        pl.lit(args.workers).alias("workers_concurrent"),
        pl.lit(round(elapsed, 1)).alias("timing_wall_s"),
    )
    breakdown.write_csv(out / "compute_timing.csv", float_precision=4)
    pl.DataFrame(projection).write_csv(out / "compute_projection.csv")
    with pl.Config(tbl_rows=60, tbl_width_chars=200):
        print(breakdown)
        print(pl.DataFrame(projection))
    print(f"mean seconds per unit (sum of stages, {args.workers} concurrent): {unit_seconds:.2f}; limit {PROJECTION_LIMIT_S} s")
    fits = []
    running = 0.0
    open_slot = True
    for row in projection:
        primary = row["replicate"] in PRIMARY_REPLICATES
        if not primary and running + row["projected_wall_s"] > PROJECTION_LIMIT_S:
            open_slot = False
        if primary or open_slot:
            running += row["projected_wall_s"]
            fits.append(row["replicate"])
    print(f"compute rule -> run: {' '.join(fits)} (projected {running / 60:.1f} min)")


# ---------------------------------------------------------------------------- run


def cmd_run(args: argparse.Namespace) -> None:
    from baleen.evaluation.runner import run_experiment

    for replicate in args.replicates:
        if replicate not in SEEDS:
            raise SystemExit(f"unknown replicate {replicate}")
        path = Path(args.config_dir) / f"{replicate}.yaml"
        cfg = ExperimentConfig.from_yaml(path)
        check_dev_only(yaml.safe_load(path.read_text()))
        out = Path(args.out) / replicate
        started = time.time()
        manifest = run_experiment(cfg, out, n_workers=args.workers, overwrite=args.overwrite)
        print(
            f"{replicate}: {manifest.n_units} units, {manifest.n_observations} observations, "
            f"validation errors {manifest.validation.errors}, {time.time() - started:.0f} s -> {out}",
            flush=True,
        )


# ---------------------------------------------------------------------------- analysis helpers


def t_interval(values: list[float], level: float = 0.95) -> tuple[float, float, float, float]:
    """(mean, sd, lo, hi) of a one-sample t interval."""
    n = len(values)
    total = 0.0
    for value in values:
        total += value
    mean = total / n
    if n < 2:
        return (mean, math.nan, math.nan, math.nan)
    squares = 0.0
    for value in values:
        squares += (value - mean) ** 2
    sd = math.sqrt(squares / (n - 1))
    half = float(stats.t.ppf(0.5 + level / 2, n - 1)) * sd / math.sqrt(n)
    return (mean, sd, mean - half, mean + half)


@dataclass(frozen=True)
class VarianceComponents:
    n_partitions: int
    n_seeds: int
    mean: float
    within_var: float  # sigma_w^2: per-(partition, seed) variance across seeds, pooled over partitions
    partition_mean_var: float  # Var_p of the partition means over all seeds
    between_var: float  # sigma_b^2 = max(0, partition_mean_var - within_var / n_seeds)
    between_var_raw: float  # the untruncated moment estimate
    f_stat: float
    f_p: float


def variance_components(table: dict[Any, list[float]]) -> VarianceComponents:
    """One-way random-effects moments for a balanced {partition: [d per seed]} table."""
    keys = sorted(table)
    n_seeds = len(table[keys[0]])
    for key in keys:
        if len(table[key]) != n_seeds:
            raise ValueError("unbalanced seeds")
    if n_seeds < 2 or len(keys) < 2:
        raise ValueError("need >= 2 partitions and >= 2 seeds")
    within_total = 0.0
    means = []
    for key in keys:
        values = table[key]
        total = 0.0
        for value in values:
            total += value
        m = total / n_seeds
        means.append(m)
        squares = 0.0
        for value in values:
            squares += (value - m) ** 2
        within_total += squares / (n_seeds - 1)
    within = within_total / len(keys)
    grand = 0.0
    for m in means:
        grand += m
    grand /= len(means)
    spread = 0.0
    for m in means:
        spread += (m - grand) ** 2
    partition_mean_var = spread / (len(means) - 1)
    raw_between = partition_mean_var - within / n_seeds
    if within > 0:
        f_stat = n_seeds * partition_mean_var / within
        f_p = float(stats.f.sf(f_stat, len(keys) - 1, len(keys) * (n_seeds - 1)))
    else:
        f_stat = math.inf if partition_mean_var > 0 else math.nan
        f_p = 0.0 if partition_mean_var > 0 else math.nan
    return VarianceComponents(
        n_partitions=len(keys),
        n_seeds=n_seeds,
        mean=grand,
        within_var=within,
        partition_mean_var=partition_mean_var,
        between_var=max(0.0, raw_between),
        between_var_raw=raw_between,
        f_stat=f_stat,
        f_p=f_p,
    )


def cluster_sd(between_var: float, within_var: float, seeds: int) -> float:
    return math.sqrt(between_var + within_var / seeds)


def power(n: int, effect: float, sd: float, alpha: float) -> float:
    """Two-sided one-sample t-test power on n cluster means (noncentral t; as pilot_v2.power)."""
    if n < 2 or sd <= 0:
        return math.nan
    df = n - 1
    nc = abs(effect) / (sd / math.sqrt(n))
    t_crit = float(stats.t.ppf(1 - alpha / 2, df))
    upper = float(stats.nct.sf(t_crit, df, nc))
    lower = float(stats.nct.cdf(-t_crit, df, nc))
    if not math.isfinite(upper):
        raise FloatingPointError(f"noncentral t upper tail not finite (n={n}, nc={nc})")
    # scipy returns NaN for some far lower tails (e.g. n = 500, nc = 9.3); that tail is < 1e-20 there.
    if not math.isfinite(lower):
        lower = 0.0
    return upper + lower


def required_partitions(effect: float, sd: float, alpha: float, target: float = TARGET_POWER) -> int | None:
    """Smallest n in [3, MAX_REQUIRED_PARTITIONS] with power >= target (power is increasing in n)."""
    if effect <= 0 or sd <= 0:
        return None
    low = 3
    high = MAX_REQUIRED_PARTITIONS
    if power(high, effect, sd, alpha) < target:
        return None
    while low < high:
        middle = (low + high) // 2
        if power(middle, effect, sd, alpha) >= target:
            high = middle
        else:
            low = middle + 1
    return low


def holm_or_none(values: list[float]) -> list[float]:
    return holm(values) if values else []


# ---------------------------------------------------------------------------- analysis


def load_replicate(out: Path, replicate: str) -> tuple[pl.DataFrame, dict[str, Any]]:
    run = out / replicate
    manifest = json.loads((run / "manifest.json").read_text())
    episodes = pl.read_csv(run / "episodes.csv", infer_schema_length=None)
    frame = episodes.select(
        pl.lit(replicate).alias("replicate"),
        "partition",
        "discovery_seed",
        "env_id",
        "question_id",
        "policy",
        "K",
        "episode_score",
        "n_submissions",
    ).with_columns((pl.lit(replicate) + ":p" + pl.col("partition").cast(pl.String)).alias("cluster"))
    return frame, manifest


def integrity_rows(replicate: str, frame: pl.DataFrame, manifest: dict[str, Any], config: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    rows.append({"replicate": replicate, "check": "validation_errors == 0", "value": str(manifest["validation"]["errors"]), "ok": manifest["validation"]["errors"] == 0})
    rows.append(
        {"replicate": replicate, "check": "duplicate observation ids == 0", "value": str(manifest["validation"]["duplicate_observation_ids"]), "ok": manifest["validation"]["duplicate_observation_ids"] == 0}
    )
    rows.append({"replicate": replicate, "check": "all units within budget", "value": str(manifest["budget"]["all_within_budget"]), "ok": bool(manifest["budget"]["all_within_budget"])})
    expected = int(config["partitions"]) * int(config["discovery"]["seeds"])
    rows.append({"replicate": replicate, "check": "n_units == partitions x seeds", "value": f"{manifest['n_units']}/{expected}", "ok": manifest["n_units"] == expected})
    seeds_ok = manifest["seeds"]["root_seed"] == SEEDS[replicate][0] and manifest["seeds"]["test_seed"] == SEEDS[replicate][1]
    rows.append({"replicate": replicate, "check": "manifest seeds == design seeds", "value": f"{manifest['seeds']['root_seed']}/{manifest['seeds']['test_seed']}", "ok": seeds_ok})
    pools_ok = str(config["category_pools"]).startswith(PSEUDO_POOL_PREFIX) and config["family"]["params"].get("category_pool") == "dev"
    rows.append({"replicate": replicate, "check": "dev-only pseudo-pool", "value": str(config["category_pools"]), "ok": pools_ok})
    n_policies = len(POLICIES)
    cells = frame.group_by(["partition", "discovery_seed", "env_id", "question_id"]).agg(pl.len().alias("n"))
    balanced = cells.height == expected * int(config["n_envs"]["test"]) * int(config["test_categories_per_partition"])
    balanced = balanced and int(cells["n"].min()) == n_policies * len(K_VALUES) and int(cells["n"].max()) == n_policies * len(K_VALUES)
    rows.append({"replicate": replicate, "check": "balanced (unit, env, question) x policy x K", "value": str(cells.height), "ok": bool(balanced)})
    keys = ["partition", "discovery_seed", "env_id", "question_id", "K"]
    fixed = frame.filter(pl.col("policy") == FIXED).select([*keys, pl.col("episode_score").alias("_fixed"), pl.col("n_submissions").alias("_fixed_n")])
    frozen = frame.filter(pl.col("policy") == IDENTITY_CHECK).select([*keys, pl.col("episode_score").alias("_frozen"), pl.col("n_submissions").alias("_frozen_n")])
    joined = fixed.join(frozen, on=keys, how="inner")
    mismatches = joined.filter((pl.col("_fixed") != pl.col("_frozen")) | (pl.col("_fixed_n") != pl.col("_frozen_n"))).height
    identical = joined.height == fixed.height and joined.height == frozen.height and mismatches == 0
    rows.append({"replicate": replicate, "check": f"{IDENTITY_CHECK} == {FIXED} (every episode)", "value": f"{joined.height} rows, {mismatches} mismatches", "ok": identical})
    return rows


def partition_seed_diffs(frame: pl.DataFrame, policy: str, K: int) -> pl.DataFrame:
    """d_ps = mean over a (cluster, seed)'s episodes of (policy - fixed_ranking), paired per episode."""
    keys = ["cluster", "partition", "discovery_seed", "env_id", "question_id"]
    at_k = frame.filter(pl.col("K") == K)
    left = at_k.filter(pl.col("policy") == policy).select([*keys, pl.col("episode_score").alias("_a")])
    right = at_k.filter(pl.col("policy") == FIXED).select([*keys, pl.col("episode_score").alias("_b")])
    paired = left.join(right, on=keys, how="inner").with_columns((pl.col("_a") - pl.col("_b")).alias("d"))
    ordered = paired.sort([*keys, "d"])
    return (
        ordered.group_by(["cluster", "discovery_seed"], maintain_order=True)
        .agg(pl.col("d").mean(), pl.len().alias("n_episodes"))
        .sort(["cluster", "discovery_seed"])
    )


def seed_table(diffs: pl.DataFrame, max_seed: int | None = None) -> dict[str, list[float]]:
    table: dict[str, list[float]] = {}
    for row in diffs.iter_rows(named=True):
        if max_seed is not None and int(row["discovery_seed"]) >= max_seed:
            continue
        table.setdefault(row["cluster"], []).append(float(row["d"]))
    return table


def scopes_for(replicates: list[str]) -> list[tuple[str, list[str]]]:
    primary = []
    for replicate in PRIMARY_REPLICATES:
        if replicate in replicates:
            primary.append(replicate)
    secondary = []
    for replicate in SECONDARY_REPLICATES:
        if replicate in replicates:
            secondary.append(replicate)
    out: list[tuple[str, list[str]]] = [("pooled_size_matched", primary)]
    for replicate in primary:
        out.append((replicate, [replicate]))
    if secondary:
        out.append(("pooled_random", secondary))
        for replicate in secondary:
            out.append((replicate, [replicate]))
    return out


def present_replicates(out: Path) -> list[str]:
    found = []
    for replicate in PRIMARY_REPLICATES + SECONDARY_REPLICATES:
        if (out / replicate / "manifest.json").exists():
            found.append(replicate)
    return found


def manifest_seconds(manifest: dict[str, Any]) -> float:
    started = datetime.fromisoformat(manifest["started_at"])
    finished = datetime.fromisoformat(manifest["finished_at"])
    return (finished - started).total_seconds()


def cmd_analyze(args: argparse.Namespace) -> None:
    out = Path(args.out)
    replicates = present_replicates(out)
    for replicate in PRIMARY_REPLICATES:
        if replicate not in replicates:
            raise SystemExit(f"primary replicate {replicate} has not run")
    frames: dict[str, pl.DataFrame] = {}
    manifests: dict[str, dict[str, Any]] = {}
    integrity: list[dict[str, Any]] = []
    for replicate in replicates:
        frame, manifest = load_replicate(out, replicate)
        config = yaml.safe_load((Path(args.config_dir) / f"{replicate}.yaml").read_text())
        frames[replicate] = frame
        manifests[replicate] = manifest
        integrity.extend(integrity_rows(replicate, frame, manifest, config))
    integrity_frame = pl.DataFrame(integrity)
    integrity_frame.write_csv(out / "integrity.csv")
    failed = integrity_frame.filter(~pl.col("ok"))
    if failed.height:
        with pl.Config(tbl_rows=50, tbl_width_chars=200, fmt_str_lengths=80):
            print(failed)
        raise SystemExit("integrity checks failed; see integrity.csv")

    compared: list[str] = []
    for _name, _params, label in POLICIES:
        if label != FIXED:
            compared.append(label)
    scopes = scopes_for(replicates)
    test_rows: list[dict[str, Any]] = []
    mean_rows: list[dict[str, Any]] = []
    cluster_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    variance_rows: list[dict[str, Any]] = []
    lever_rows: list[dict[str, Any]] = []
    components: dict[tuple[str, str, int], VarianceComponents] = {}
    for scope, members in scopes:
        parts = []
        for replicate in members:
            parts.append(frames[replicate])
        frame = pl.concat(parts)
        for K in K_VALUES:
            at_k = frame.filter(pl.col("K") == K)
            ordered = at_k.select(["cluster", "env_id", "policy", "episode_score"]).sort(["cluster", "env_id", "policy", "episode_score"])
            leaves = ordered.group_by(["cluster", "env_id", "policy"], maintain_order=True).agg(pl.col("episode_score").mean())
            for _name, _params, label in POLICIES:
                values = leaves.filter(pl.col("policy") == label)["episode_score"]
                mean_rows.append({"scope": scope, "policy": label, "K": K, "episode_score_mean": round(float(values.mean()), ROUND), "n_leaves": values.len()})
            for policy in compared:
                test = cluster_level_test(at_k, "episode_score", policy, FIXED, group_col="policy", clusters=("cluster", "env_id"))
                diffs = partition_seed_diffs(frame, policy, K)
                table = seed_table(diffs)
                cluster_means = []
                for cluster in sorted(table):
                    seeds = table[cluster]
                    total = 0.0
                    for value in seeds:
                        total += value
                    cluster_means.append(total / len(seeds))
                    if len(members) == 1:
                        cluster_rows.append(
                            {"replicate": scope, "policy": policy, "K": K, "cluster": cluster, "n_seeds": len(seeds), "diff_vs_fixed": round(total / len(seeds), ROUND)}
                        )
                mean, sd, lo, hi = t_interval(cluster_means)
                if abs(mean - test.mean) > 1e-9:
                    raise RuntimeError(f"{scope} {policy} K={K}: cluster means {mean} != cluster_level_test {test.mean}")
                test_rows.append(
                    {
                        "scope": scope,
                        "policy": policy,
                        "K": K,
                        "diff_vs_fixed": round(test.mean, ROUND),
                        "ci95_lo": round(lo, ROUND),
                        "ci95_hi": round(hi, ROUND),
                        "cluster_sd": round(sd, ROUND),
                        "t_p": round(test.t_p, ROUND),
                        "signflip_p": round(test.signflip_p, ROUND),
                        "n_clusters": test.n_clusters,
                        "n_clusters_better": test.n_positive,
                    }
                )
                if len(members) == 1:
                    for row in diffs.iter_rows(named=True):
                        seed_rows.append(
                            {"replicate": scope, "policy": policy, "K": K, "cluster": row["cluster"], "discovery_seed": row["discovery_seed"], "n_episodes": row["n_episodes"], "d": round(float(row["d"]), ROUND)}
                        )
                comp = variance_components(table)
                components[(scope, policy, K)] = comp
                variance_rows.append(
                    {
                        "scope": scope,
                        "policy": policy,
                        "K": K,
                        "n_partitions": comp.n_partitions,
                        "n_seeds": comp.n_seeds,
                        "mean": round(comp.mean, ROUND),
                        "within_partition_seed_var": round(comp.within_var, ROUND),
                        "within_partition_seed_sd": round(math.sqrt(comp.within_var), ROUND),
                        "partition_mean_var": round(comp.partition_mean_var, ROUND),
                        "between_partition_var": round(comp.between_var, ROUND),
                        "between_partition_var_untruncated": round(comp.between_var_raw, ROUND),
                        "between_partition_sd": round(math.sqrt(comp.between_var), ROUND),
                        "seed_share_of_cluster_mean_var": round((comp.within_var / comp.n_seeds) / comp.partition_mean_var, ROUND) if comp.partition_mean_var > 0 else None,
                        "seed_share_at_1_seed": round(comp.within_var / (comp.within_var + comp.between_var), ROUND) if comp.within_var + comp.between_var > 0 else None,
                        "anova_f": round(comp.f_stat, ROUND),
                        "anova_p_between_eq_0": round(comp.f_p, ROUND),
                    }
                )
                for s in LEVER_SEEDS:
                    if s > comp.n_seeds:
                        continue
                    sub = seed_table(diffs, max_seed=s)
                    sub_means = []
                    for cluster in sorted(sub):
                        total = 0.0
                        for value in sub[cluster]:
                            total += value
                        sub_means.append(total / len(sub[cluster]))
                    sub_mean, sub_sd, _lo, _hi = t_interval(sub_means)
                    lever_rows.append(
                        {
                            "scope": scope,
                            "policy": policy,
                            "K": K,
                            "first_n_seeds": s,
                            "mean": round(sub_mean, ROUND),
                            "observed_cluster_sd": round(sub_sd, ROUND),
                            "predicted_cluster_sd": round(cluster_sd(comp.between_var, comp.within_var, s), ROUND),
                            "t_p": round(float(stats.ttest_1samp(sub_means, 0.0).pvalue), ROUND) if sub_sd > 0 else None,
                        }
                    )

    tests = pl.DataFrame(test_rows)
    primary_mask = (pl.col("scope") == "pooled_size_matched") & (pl.col("K") == PRIMARY_K)
    primary = tests.filter(primary_mask & pl.col("policy").is_in(list(PRIMARY_FAMILY)))
    c3_family = tests.filter(primary_mask & pl.col("policy").is_in(list(C3_FAMILY)))
    primary_holm: dict[str, float] = {}
    for row, value in zip(primary.iter_rows(named=True), holm_or_none(primary["t_p"].to_list()), strict=True):
        primary_holm[row["policy"]] = value
    c3_holm: dict[str, float] = {}
    for row, value in zip(c3_family.iter_rows(named=True), holm_or_none(c3_family["t_p"].to_list()), strict=True):
        c3_holm[row["policy"]] = value
    primary_column = []
    c3_column = []
    for row in tests.iter_rows(named=True):
        is_primary_cell = row["scope"] == "pooled_size_matched" and row["K"] == PRIMARY_K
        primary_column.append(round(primary_holm[row["policy"]], ROUND) if is_primary_cell and row["policy"] in primary_holm else None)
        c3_column.append(round(c3_holm[row["policy"]], ROUND) if is_primary_cell and row["policy"] in c3_holm else None)
    tests = tests.with_columns(
        pl.Series("holm_t_p_primary_F1", primary_column, dtype=pl.Float64),
        pl.Series("holm_t_p_c3_family6", c3_column, dtype=pl.Float64),
    )
    within = []
    for group in tests.partition_by(["scope", "K"], maintain_order=True):
        adjusted = []
        for value in holm(group["t_p"].to_list()):
            adjusted.append(round(value, ROUND))
        within.append(group.with_columns(pl.Series("holm_t_p_within_scope_K", adjusted, dtype=pl.Float64)))
    tests = pl.concat(within)
    tests.write_csv(out / "tests.csv", float_precision=ROUND)
    pl.DataFrame(mean_rows).write_csv(out / "means.csv", float_precision=ROUND)
    pl.DataFrame(cluster_rows).write_csv(out / "per_partition.csv", float_precision=ROUND)
    pl.DataFrame(seed_rows).write_csv(out / "per_partition_seed.csv", float_precision=ROUND)
    pl.DataFrame(variance_rows).write_csv(out / "variance.csv", float_precision=ROUND)
    pl.DataFrame(lever_rows).write_csv(out / "variance_levers.csv", float_precision=ROUND)

    # ---- power for a future confirmatory design (components from pooled_size_matched)
    power_rows: list[dict[str, Any]] = []
    required_rows: list[dict[str, Any]] = []
    for policy in PRIMARY_FAMILY:
        for K in (PRIMARY_K, GUARD_K):
            comp = components[("pooled_size_matched", policy, K)]
            deltas: list[tuple[str, float]] = [("observed", comp.mean)]
            for value in POWER_DELTAS:
                deltas.append((f"{value:.2f}", value))
            for delta_name, delta in deltas:
                for sd_name, factor in SD_SCENARIOS.items():
                    for alpha in POWER_ALPHAS:
                        for seeds in POWER_SEEDS:
                            sd = cluster_sd(comp.between_var, comp.within_var, seeds) * factor
                            needed = required_partitions(abs(delta), sd, alpha)
                            required_rows.append(
                                {
                                    "policy": policy,
                                    "K": K,
                                    "delta_name": delta_name,
                                    "delta": round(delta, ROUND),
                                    "sd_scenario": sd_name,
                                    "alpha": round(alpha, ROUND),
                                    "seeds": seeds,
                                    "cluster_sd": round(sd, ROUND),
                                    "partitions_for_80pct": needed,
                                    "discovery_units_for_80pct": None if needed is None else needed * seeds,
                                }
                            )
                            for partitions in POWER_PARTITIONS:
                                power_rows.append(
                                    {
                                        "policy": policy,
                                        "K": K,
                                        "delta_name": delta_name,
                                        "delta": round(delta, ROUND),
                                        "sd_scenario": sd_name,
                                        "alpha": round(alpha, ROUND),
                                        "partitions": partitions,
                                        "seeds": seeds,
                                        "discovery_units": partitions * seeds,
                                        "cluster_sd": round(sd, ROUND),
                                        "power": round(power(partitions, abs(delta), sd, alpha), ROUND),
                                    }
                                )
    pl.DataFrame(power_rows).write_csv(out / "power.csv", float_precision=ROUND)
    pl.DataFrame(required_rows).write_csv(out / "power_required.csv", float_precision=ROUND)

    # ---- compute cost (deterministic counts per discovery unit; wall-clock goes to compute_timing.csv)
    cost_rows = []
    timing_rows = []
    for replicate in replicates:
        run = out / replicate
        discovery = pl.read_csv(run / "discovery.csv", infer_schema_length=None).unique(subset=["unit_id"], keep="first").sort("unit_id")
        frame = frames[replicate]
        n_units = int(manifests[replicate]["n_units"])
        submissions = frame.group_by(["policy", "K"]).agg(pl.col("n_submissions").sum()).sort(["policy", "K"])
        total_submissions = int(submissions["n_submissions"].sum())
        cost_rows.append(
            {
                "replicate": replicate,
                "n_units": n_units,
                "discovery_queries_per_unit_mean": round(float(discovery["queries_metered"].mean()), ROUND),
                "discovery_queries_per_unit_max": int(discovery["queries_metered"].max()),
                "rerank_evaluations_per_unit_mean": round(float(discovery["n_rerank_evaluations"].mean()), ROUND),
                "deployment_submissions_per_unit_all_policies": round(total_submissions / n_units, ROUND),
                "deployment_submissions_per_unit_per_policy_K5": round(
                    float(frame.filter(pl.col("K") == PRIMARY_K).group_by("policy").agg(pl.col("n_submissions").sum())["n_submissions"].mean()) / n_units, ROUND
                ),
                "observations_total": int(manifests[replicate]["n_observations"]),
                "observations_per_unit": round(int(manifests[replicate]["n_observations"]) / n_units, ROUND),
            }
        )
        seconds = manifest_seconds(manifests[replicate])
        workers = int(manifests[replicate]["n_workers"])
        timing_rows.append(
            {
                "replicate": replicate,
                "n_units": n_units,
                "workers": workers,
                "wall_s": round(seconds, 1),
                "wall_s_per_unit": round(seconds / n_units, 3),
                "worker_s_per_unit": round(seconds * workers / n_units, 3),
                "git_dirty_at_start": manifests[replicate]["git"]["dirty"],
            }
        )
    pl.DataFrame(cost_rows).write_csv(out / "cost.csv", float_precision=ROUND)
    run_timing = out / "compute_timing_runs.csv"
    pl.DataFrame(timing_rows).write_csv(run_timing)

    # ---- decision (pre-specified criteria C1-C4)
    decision_rows = []
    by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in tests.iter_rows(named=True):
        by_key[(row["scope"], row["policy"], row["K"])] = row
    any_pursue = False
    all_ruled_out = True
    for policy in PRIMARY_FAMILY:
        main = by_key[("pooled_size_matched", policy, PRIMARY_K)]
        guard = by_key[("pooled_size_matched", policy, GUARD_K)]
        c1 = main["diff_vs_fixed"] > 0 and primary_holm[policy] < ALPHA
        c2_ok = not (guard["diff_vs_fixed"] < 0 and guard["t_p"] < ALPHA)
        replication = []
        for replicate in PRIMARY_REPLICATES:
            replication.append(by_key[(replicate, policy, PRIMARY_K)]["diff_vs_fixed"] > 0)
        c3 = all(replication)
        c4 = main["diff_vs_fixed"] >= RELEVANCE
        ruled_out = main["ci95_hi"] < RELEVANCE
        if not ruled_out:
            all_ruled_out = False
        meets = c1 and c3 and c4
        decision_rows.append(
            {
                "policy": policy,
                "K5_diff": main["diff_vs_fixed"],
                "C2_K20_not_worse": c2_ok,
                "K5_ci95_lo": main["ci95_lo"],
                "K5_ci95_hi": main["ci95_hi"],
                "K5_holm_p": round(primary_holm[policy], ROUND),
                "K20_diff": guard["diff_vs_fixed"],
                "K20_t_p": guard["t_p"],
                "C1_effect": c1,
                "C3_replicates_positive": c3,
                "C4_relevance_ge_0.05": c4,
                "effect_ge_0.05_ruled_out": ruled_out,
                "meets_C1_C3_C4": meets,
            }
        )
        if meets:
            any_pursue = True
    guard_ok = True
    for row in decision_rows:
        if row["K20_diff"] < 0 and row["K20_t_p"] < ALPHA:
            guard_ok = False
    verdict = "INCONCLUSIVE"
    if any_pursue and guard_ok:
        verdict = "PURSUE"
    elif all_ruled_out:
        verdict = "DROP"
    decision = pl.DataFrame(decision_rows).with_columns(pl.lit(guard_ok).alias("C2_guard_family"), pl.lit(verdict).alias("verdict"))
    decision.write_csv(out / "decision.csv", float_precision=ROUND)

    with pl.Config(tbl_rows=80, tbl_width_chars=240, tbl_cols=20, fmt_str_lengths=40):
        print(tests.filter(pl.col("scope") == "pooled_size_matched").sort(["K", "policy"]))
        print(pl.DataFrame(variance_rows).filter((pl.col("scope") == "pooled_size_matched") & pl.col("policy").is_in(list(PRIMARY_FAMILY))))
        print(decision)
        print(pl.DataFrame(timing_rows))
    print(f"verdict: {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["configs", "timing", "run", "analyze"])
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--units", type=int, default=8, help="timing: units to time")
    parser.add_argument("--replicates", nargs="*", default=list(PRIMARY_REPLICATES))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--config-dir", default=str(CONFIG_DIR))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    if args.workers > WORKERS:
        raise SystemExit(f"at most {WORKERS} workers (shared machine)")
    if args.command == "configs":
        cmd_configs(args)
    elif args.command == "timing":
        cmd_timing(args)
    elif args.command == "run":
        cmd_run(args)
    else:
        cmd_analyze(args)


if __name__ == "__main__":
    main()
