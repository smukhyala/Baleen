"""Calibration gate and design pilot. TRAIN/VAL ONLY. Never evaluates a test split.

Two parts:

1. ``calibration``: the acceptance rate of uniform random a–z strings (length 3–8), and the
   high-reward share among accepted answers, measured with the hidden matcher on TRAIN
   environments of each family setting. Gate: main families should sit at roughly 1–15%
   acceptance and ``f1_strict`` below 1%.
2. ``design``: discovery hyperparameters and the static selection rule, evaluated on FRESH
   validation-category environment instances ("pilot-eval") that were never used for
   reranking. This picks evolution's population size, immigrants and the static
   diverse-top-K radius before pre-registration.

Results go to ``results/pilot/`` as CSV.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import sys
from pathlib import Path

import polars as pl
from rapidfuzz.distance import Levenshtein

from baleen.core.registry import FAMILIES
from baleen.core.seeding import derive_seed, make_rng
from baleen.core.types import PoolEntry
from baleen.environments.calibration import random_acceptance
from baleen.evaluation.config import ExperimentConfig
from baleen.evaluation.runner import (
    UnitKey,
    build_split_environments,
    run_discovery_unit,
    run_static_test,
)
from baleen.plugins import COMPONENT_MODULES

ROOT_SEED = 20261127  # the pre-registered root seed: pilots see exactly the final train/val envs
PILOT_TEST_SEED = 555  # only seeds pilot-eval episode rngs; test envs are built but never evaluated
OUT = Path("results/pilot")

FAMILY_SETTINGS: list[tuple[str, str, dict]] = [
    ("f1_fuzzy", "f1_fuzzy", {}),
    ("f1_strict", "f1_strict", {}),
    ("f2_aliases", "f2_aliases", {}),
    ("f3_mixed", "f3_mixed", {}),
    ("f3_misspec", "f3_misspec", {}),
    ("f4_p0", "f4_latent", {"p_shared": 0.0}),
    ("f4_p015", "f4_latent", {"p_shared": 0.15}),
    ("f4_p04", "f4_latent", {"p_shared": 0.4}),
]


def make_cfg(name: str, family: str, params: dict, methods: list[dict], budget: int, seeds: int, K: list[int]) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": name,
            "root_seed": ROOT_SEED,
            "test_seed": PILOT_TEST_SEED,
            "family": {"name": family, "params": params},
            "n_envs": {"train": 10, "val": 5, "test": 1},
            "discovery": {"methods": methods, "budgets": [budget], "seeds": seeds},
            "regime": "static",
            "K": K,
            "oracles": False,
        }
    )


def pilot_eval_envs(cfg: ExperimentConfig, envs, n: int) -> list:
    family = FAMILIES.build(cfg.variant_family(0))
    out = []
    val_categories = envs.split.categories("val")
    for i in range(n):
        out.append(
            family.make_environment(
                env_id=f"pilot-eval-{i:03d}",
                split="val",
                category_ids=val_categories,
                instance_seed=derive_seed(ROOT_SEED, "pilot_eval", envs.variant_label, envs.partition, i),
                world_seed=envs.world_seed,
            )
        )
    return out


def diverse_order(pool: list[PoolEntry], radius: int) -> list[PoolEntry]:
    """Greedy: keep pool order, but defer strings within ``radius`` edits of an earlier pick."""
    if radius <= 0:
        return list(pool)
    chosen: list[PoolEntry] = []
    deferred: list[PoolEntry] = []
    for entry in pool:
        close = False
        for picked in chosen:
            if Levenshtein.distance(entry.candidate.string, picked.candidate.string, score_cutoff=radius) <= radius:
                close = True
                break
        if close:
            deferred.append(entry)
        else:
            chosen.append(entry)
    return chosen + deferred


def run_calibration(partitions: int) -> pl.DataFrame:
    rows = []
    for label, family, params in FAMILY_SETTINGS:
        cfg = make_cfg(f"pilot-cal-{label}", family, params, [{"name": "random_unranked"}], 0, 1, [1])
        for partition in range(partitions):
            envs = build_split_environments(cfg, 0, partition)
            for env in envs.train:
                stats = random_acceptance(env, 2000, make_rng(ROOT_SEED, "calibration", label, partition, env.env_id))
                rows.append(
                    {
                        "setting": label,
                        "partition": partition,
                        "env_id": env.env_id,
                        "n_questions": len(env.contexts()),
                        "rate": stats.rate,
                        "high_share": stats.high_share,
                        "mean_reward": stats.mean_reward,
                        "matcher": str(env._hidden_spec().get("matcher", "")),
                    }
                )
        print(f"calibrated {label}", file=sys.stderr)
    return pl.DataFrame(rows)


DESIGN_METHODS = [
    {"name": "random_search", "label": "random"},
    {"name": "evolution", "label": "evo_p64", "params": {}},
    {"name": "evolution", "label": "evo_p16", "params": {"pop": 16, "offspring": 32}},
    {"name": "evolution", "label": "evo_p16_imm", "params": {"pop": 16, "offspring": 32, "immigrants": 0.25}},
    {"name": "evolution", "label": "evo_p32_imm", "params": {"pop": 32, "offspring": 32, "immigrants": 0.25}},
    {"name": "ngram_cem", "label": "ngram_cem"},
]


def run_design(settings: list[str], budget: int, seeds: int, n_eval: int, radii: list[int]) -> pl.DataFrame:
    rows = []
    for label, family, params in FAMILY_SETTINGS:
        if label not in settings:
            continue
        cfg = make_cfg(f"pilot-design-{label}", family, params, DESIGN_METHODS, budget, seeds, [1, 5, 20])
        envs = build_split_environments(cfg, 0, 0)
        eval_envs = pilot_eval_envs(cfg, envs, n_eval)
        eval_split = dataclasses.replace(envs, test=eval_envs)
        for method_index in range(len(cfg.discovery.methods)):
            method = cfg.discovery.methods[method_index]
            for seed in range(seeds):
                outcome = run_discovery_unit(cfg, envs, method, budget, seed)
                for radius in radii:
                    pool = diverse_order(list(outcome.result.pool), radius)
                    unit = UnitKey.for_unit(
                        cfg, variant_index=0, partition=0, method_index=method_index, budget=budget, discovery_seed=seed
                    )
                    result = run_static_test(cfg, eval_split, pool, unit=unit)
                    for row in result.rows:
                        rows.append(
                            {
                                "setting": label,
                                "method": method.display,
                                "seed": seed,
                                "radius": radius,
                                "K": row.K,
                                "env_id": row.env_id,
                                "question_id": row.question_id,
                                "episode_score": row.episode_score,
                                "acceptance_rate": row.acceptance_rate,
                                "n_distinct_answers": row.n_distinct_answers,
                            }
                        )
            print(f"design {label} {method.display}", file=sys.stderr)
    return pl.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["calibration", "design"])
    parser.add_argument("--partitions", type=int, default=2)
    parser.add_argument("--settings", nargs="*", default=["f1_fuzzy", "f3_mixed", "f4_p04"])
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--n-eval", type=int, default=8)
    parser.add_argument("--radii", type=int, nargs="*", default=[0, 1, 2])
    args = parser.parse_args()
    for module in COMPONENT_MODULES:
        if not module.startswith("baleen.identification"):  # the pilot needs no system ID
            importlib.import_module(module)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.part == "calibration":
        df = run_calibration(args.partitions)
        df.write_csv(OUT / "calibration_by_env.csv")
        summary = df.group_by("setting").agg(
            pl.col("rate").mean().alias("rate_mean"),
            pl.col("rate").min().alias("rate_min"),
            pl.col("rate").max().alias("rate_max"),
            pl.col("high_share").mean().alias("high_share_mean"),
            pl.col("mean_reward").mean().alias("mean_reward"),
            pl.len().alias("n_envs"),
        ).sort("setting")
        summary.write_csv(OUT / "calibration_summary.csv")
        print(summary)
    else:
        df = run_design(args.settings, args.budget, args.seeds, args.n_eval, args.radii)
        df.write_csv(OUT / f"design_D{args.budget}_episodes.csv")
        summary = (
            df.group_by(["setting", "method", "radius", "K"])
            .agg(pl.col("episode_score").mean().alias("score"), pl.col("n_distinct_answers").mean().alias("distinct"))
            .sort(["setting", "K", "radius", "method"])
        )
        summary.write_csv(OUT / f"design_D{args.budget}_summary.csv")
        with pl.Config(tbl_rows=200):
            print(summary)


if __name__ == "__main__":
    main()
