"""Attribute the train/val -> test drop in top-string reward to its causes (exploratory).

For the Exp-1 seed-0 pools (D = 2000), score each method's top-5 deployed strings by mean raw
truth reward per (string, question) on four environment sets. Each step peels off one effect:

1. ``rerank_val``: the validation envs used for reranking. These are SELECTION-BIASED, because
   the top strings were chosen on these very queries.
2. ``fresh_val``: fresh instances of the validation categories, never used for selection.
   rerank_val → fresh_val measures the winner's curse.
3. ``test_no_exclusion``: the test envs rebuilt with identical seeds but no near-duplicate
   exclusion. fresh_val → test_no_exclusion measures the category shift.
4. ``test``: the actual test envs, with near-duplicates of train members excluded.
   test_no_exclusion → test measures the effect of the exclusion.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from baleen.core.registry import FAMILIES
from baleen.core.seeding import derive_seed
from baleen.evaluation.config import ExperimentConfig
from baleen.evaluation.runner import build_split_environments, run_discovery_unit
from baleen.evaluation.selection import diversify_pool
from baleen.plugins import load_all

SETTINGS = [
    ("f1_fuzzy", "configs/exp01_f1_fuzzy.yaml", 0, 6),
    ("f3_mixed", "configs/exp01_f3_mixed.yaml", 0, 6),
    ("f4_p04", "configs/exp01_f4_latent.yaml", 2, 10),
]
METHODS = ("random_uniform", "random_freq", "evolution")
TOP = 5


def mean_reward(strings: list[str], envs: list) -> tuple[float, float]:
    total = 0.0
    accepted = 0
    count = 0
    for s in strings:
        for env in envs:
            for context in env.contexts():
                truth = env._resolve(context.question_id, s)
                count += 1
                if truth is not None:
                    accepted += 1
                    total += float(truth.raw_reward)
    return total / max(count, 1), accepted / max(count, 1)


def main() -> None:
    load_all()
    rows = []
    for setting, path, variant_index, partitions in SETTINGS:
        cfg = ExperimentConfig.from_yaml(Path(path))
        family = FAMILIES.build(cfg.variant_family(variant_index))
        labels = {}
        for index, method in enumerate(cfg.discovery.methods):
            labels[method.display] = index
        for partition in range(partitions):
            envs = build_split_environments(cfg, variant_index, partition)
            fresh = []
            for i in range(5):
                fresh.append(
                    family.make_environment(
                        env_id=f"diag-fresh-val-{i}",
                        split="val",
                        category_ids=envs.split.categories("val"),
                        instance_seed=derive_seed(cfg.root_seed, "diagnose_fresh_val", envs.variant_label, partition, i),
                        world_seed=envs.world_seed,
                    )
                )
            no_exclusion = []
            for env in envs.test:
                no_exclusion.append(
                    family.make_environment(
                        env_id=env.env_id,
                        split="test",
                        category_ids=envs.categories[env.env_id],
                        instance_seed=envs.instance_seeds[env.env_id],
                        world_seed=envs.world_seed,
                    )
                )
            sets = {"rerank_val": envs.val, "fresh_val": fresh, "test_no_exclusion": no_exclusion, "test": envs.test}
            for method_label in METHODS:
                outcome = run_discovery_unit(cfg, envs, cfg.discovery.methods[labels[method_label]], 2000, 0)
                pool = diversify_pool(outcome.result.pool, cfg.pool_diversity_radius)
                top = []
                for entry in pool[:TOP]:
                    top.append(entry.candidate.string)
                for name, target in sets.items():
                    reward, accept = mean_reward(top, target)
                    rows.append({"setting": setting, "partition": partition, "method": method_label, "env_set": name, "mean_raw_reward": reward, "accept_rate": accept})
        print(f"{setting} done", flush=True)
    df = pl.DataFrame(rows)
    Path("results/analysis").mkdir(parents=True, exist_ok=True)
    df.write_csv("results/analysis/exp01_shrinkage_attribution_by_partition.csv")
    order = {"rerank_val": 0, "fresh_val": 1, "test_no_exclusion": 2, "test": 3}
    summary = (
        df.group_by(["setting", "method", "env_set"])
        .agg(pl.col("mean_raw_reward").mean(), pl.col("accept_rate").mean(), pl.len().alias("n_partitions"))
        .with_columns(pl.col("env_set").replace_strict(order, return_dtype=pl.Int64).alias("_o"))
        .sort(["setting", "method", "_o"])
        .drop("_o")
    )
    summary.write_csv("results/analysis/exp01_shrinkage_attribution.csv")
    with pl.Config(tbl_rows=60, tbl_width_chars=160):
        print(summary)


if __name__ == "__main__":
    main()
