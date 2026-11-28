"""Where does held-out reward go? Exploratory decomposition of the val -> test drop (review M6).

For the Exp-1 pools at D = 2000 (ALL discovery seeds), score each method's top-5 deployed
strings by mean raw truth reward per (string, question) on four environment sets:

1. ``rerank_contexts``: only the validation contexts that reranking actually used to select
   these strings (8 per unit). Fully selection-biased.
2. ``fresh_val``: fresh instances of the same validation categories, never used for selection.
   Step 1 → 2 measures instance-level selection on the reranking queries (the winner's curse).
3. ``test_no_exclusion``: the test envs rebuilt with identical seeds but no near-duplicate
   exclusion. Step 2 → 3 is CATEGORY-LEVEL selection bias (strings were reranked on the
   validation categories) plus category heterogeneity. It is not pure "category shift": the
   unselected control row separates baseline difficulty differences between the category sets.
4. ``test``: the actual test envs, with near-duplicates of train members excluded.
   Step 3 → 4 is the effect of the exclusion.

Control: 60 length-stratified uniform random strings (unselected), scored on the same sets.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation (review R2-N5)

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

from baleen.core.registry import FAMILIES  # noqa: E402
from baleen.core.seeding import derive_seed, make_rng  # noqa: E402
from baleen.evaluation.config import ExperimentConfig  # noqa: E402
from baleen.evaluation.runner import (  # noqa: E402
    build_split_environments,
    default_repo_root,
    git_state,
    run_discovery_unit,
)
from baleen.evaluation.selection import diversify_pool  # noqa: E402
from baleen.plugins import load_all  # noqa: E402

SETTINGS = [
    ("f1_fuzzy", "configs/exp01_f1_fuzzy.yaml", 0, 6),
    ("f3_mixed", "configs/exp01_f3_mixed.yaml", 0, 6),
    ("f4_p04", "configs/exp01_f4_latent.yaml", 2, 10),
]
METHODS = ("random_uniform", "random_freq", "evolution")
TOP = 5
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
SET_ORDER = {"rerank_contexts": 0, "fresh_val": 1, "test_no_exclusion": 2, "test": 3}


def score(strings: list[str], targets: list[tuple]) -> tuple[float, float]:
    """Mean raw reward and acceptance over (string, (env, context)) pairs."""
    total = 0.0
    accepted = 0
    count = 0
    for s in strings:
        for env, context in targets:
            truth = env._resolve(context.question_id, s)
            count += 1
            if truth is not None:
                accepted += 1
                total += float(truth.raw_reward)
    return total / max(count, 1), accepted / max(count, 1)


def all_contexts(envs: list) -> list[tuple]:
    out = []
    for env in envs:
        for context in env.contexts():
            out.append((env, context))
    return out


def unselected_strings(seed_key: tuple) -> list[str]:
    rng = make_rng(20261127, "shrinkage_control", *seed_key)
    out = []
    for length in range(3, 9):
        for _ in range(10):
            chars = []
            for _ in range(length):
                chars.append(ALPHABET[int(rng.integers(0, 26))])
            out.append("".join(chars))
    return out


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
            val_by_id = {}
            for env in envs.val:
                val_by_id[env.env_id] = env
            fixed_sets = {"fresh_val": all_contexts(fresh), "test_no_exclusion": all_contexts(no_exclusion), "test": all_contexts(envs.test)}
            control = unselected_strings((setting, partition))
            control_rerank: list[tuple] = []
            for seed in range(cfg.discovery.seeds):
                for method_label in METHODS:
                    outcome = run_discovery_unit(cfg, envs, cfg.discovery.methods[labels[method_label]], 2000, seed)
                    pool = diversify_pool(outcome.result.pool, cfg.pool_diversity_radius)
                    top = []
                    for entry in pool[:TOP]:
                        top.append(entry.candidate.string)
                    rerank_targets = []
                    seen = set()
                    for evaluation in outcome.result.evaluations:
                        key = (evaluation.env_id, evaluation.question_id)
                        if evaluation.phase == "rerank" and key not in seen:
                            seen.add(key)
                            env = val_by_id[evaluation.env_id]
                            for context in env.contexts():
                                if context.question_id == evaluation.question_id:
                                    rerank_targets.append((env, context))
                    if not control_rerank:
                        control_rerank = rerank_targets
                    sets = {"rerank_contexts": rerank_targets, **fixed_sets}
                    for name, targets in sets.items():
                        reward, accept = score(top, targets)
                        rows.append({"setting": setting, "partition": partition, "seed": seed, "method": method_label, "env_set": name, "mean_raw_reward": reward, "accept_rate": accept, "n_targets": len(targets)})
            control_sets = {"rerank_contexts": control_rerank, **fixed_sets}
            for name, targets in control_sets.items():
                reward, accept = score(control, targets)
                rows.append({"setting": setting, "partition": partition, "seed": -1, "method": "unselected_uniform", "env_set": name, "mean_raw_reward": reward, "accept_rate": accept, "n_targets": len(targets)})
        print(f"{setting} done", flush=True)
    df = pl.DataFrame(rows)
    out = Path("results/analysis")
    out.mkdir(parents=True, exist_ok=True)
    df.write_csv(out / "exp01_shrinkage_attribution_by_partition.csv")
    summary = (
        df.group_by(["setting", "method", "env_set"])
        .agg(pl.col("mean_raw_reward").mean(), pl.col("accept_rate").mean(), pl.len().alias("n_units"))
        .with_columns(pl.col("env_set").replace_strict(SET_ORDER, return_dtype=pl.Int64).alias("_o"))
        .sort(["setting", "method", "_o"])
        .drop("_o")
    )
    summary.write_csv(out / "exp01_shrinkage_attribution.csv")
    state = git_state(default_repo_root())
    manifest = {"script": "diagnose_shrinkage.py", "git_sha": state.sha, "dirty": state.dirty, "settings": [s[0] for s in SETTINGS], "methods": list(METHODS), "top": TOP}
    (out / "exp01_shrinkage_attribution.manifest.json").write_text(json.dumps(manifest, indent=2))
    with pl.Config(tbl_rows=80, tbl_width_chars=160):
        print(summary)


if __name__ == "__main__":
    main()
