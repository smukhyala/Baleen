"""Exp-4: structure of discovered strings (H1), universal-string claims, landscapes, transfer.

All pools are re-derived deterministically with the Exp-1 configs (D = 2000, discovery seed 0),
so they are exactly the Exp-1 seed-0 pools. Evaluation-side truth (``env._resolve``) is used
only here, to score strings. It never feeds back into any pool.

- **Universal-string criterion** (pre-registered; ``analysis.structure.universal_claim_test``,
  Clopper-Pearson with Bonferroni, which is more conservative than the Wilson bound named in
  hypotheses.md):
  - Evaluated on FRESH validation-category environment instances never used for reranking,
    so the selection data is not reused.
  - Each top-20 deployed pool string is scored on every (instance, category) pair, against
    length-matched uniform random reference strings.
  - Reported: claim rate per partition/world, the false-claim rate on null settings (f4
    p_shared = 0, f1_strict), and the detection rate vs p_shared.
- **H1 enrichment and density** of successful strings vs length-matched uniform random
  strings. The primary reference is random_search pools: they are selections from uniform
  strings, so any enrichment reflects what succeeds, not a generator bias. Evolution pools
  are secondary.
- **Mutation landscapes** for the top strings, valued by mean truth reward on test environments.
- **Transfer breadth** across held-out test categories.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation (review R2-N5)

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from baleen.analysis.structure import (  # noqa: E402
    cv_pattern_distribution,
    mutation_landscape,
    neighborhood_density_test,
    suffix_prefix_enrichment,
    transfer_breadth,
    transfer_matrix,
    universal_claim_table,
)
from baleen.core.registry import FAMILIES  # noqa: E402
from baleen.core.seeding import derive_seed, make_rng  # noqa: E402
from baleen.evaluation.config import ExperimentConfig  # noqa: E402
from baleen.evaluation.plots import dose_response, mutation_heatmap  # noqa: E402
from baleen.evaluation.runner import (  # noqa: E402
    build_split_environments,
    default_repo_root,
    git_state,
    run_discovery_unit,
)
from baleen.evaluation.selection import diversify_pool  # noqa: E402
from baleen.evaluation.stats import holm  # noqa: E402
from baleen.generators.distance import edit_families  # noqa: E402
from baleen.plugins import load_all  # noqa: E402

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
OUT = Path("results/exp04_structure")
FIGURES = Path("docs/results/figures")
D = 2000
TOP_N = 20
N_FRESH_VAL = 5
N_RANDOM_REF = 1200  # 200 per length 3..8

SETTINGS = [
    ("f1_fuzzy", "configs/exp01_f1_fuzzy.yaml", 0, 6),
    ("f1_strict", "configs/exp01_f1_strict.yaml", 0, 6),
    ("f2_aliases", "configs/exp01_f2_aliases.yaml", 0, 6),
    ("f3_mixed", "configs/exp01_f3_mixed.yaml", 0, 6),
    ("f4_p0", "configs/exp01_f4_latent.yaml", 0, 10),
    ("f4_p015", "configs/exp01_f4_latent.yaml", 1, 10),
    ("f4_p04", "configs/exp01_f4_latent.yaml", 2, 10),
]
METHODS = ("random_uniform", "evolution")


def random_reference(rng: np.random.Generator) -> list[str]:
    out = []
    per_length = N_RANDOM_REF // 6
    for length in range(3, 9):
        for _ in range(per_length):
            chars = []
            for _ in range(length):
                chars.append(ALPHABET[int(rng.integers(0, 26))])
            out.append("".join(chars))
    return out


def fresh_val_envs(cfg: ExperimentConfig, variant_index: int, envs) -> list:
    family = FAMILIES.build(cfg.variant_family(variant_index))
    out = []
    for i in range(N_FRESH_VAL):
        out.append(
            family.make_environment(
                env_id=f"fresh-val-{i:02d}",
                split="val",
                category_ids=envs.split.categories("val"),
                instance_seed=derive_seed(cfg.root_seed, "exp04_fresh_val", envs.variant_label, envs.partition, i),
                world_seed=envs.world_seed,
            )
        )
    return out


def outcomes(strings: list[str], target_envs: list) -> dict[str, list[bool]]:
    """Acceptance of each string on every (env, question) pair (truth side)."""
    table: dict[str, list[bool]] = {}
    for s in strings:
        row = []
        for env in target_envs:
            for context in env.contexts():
                row.append(env._resolve(context.question_id, s) is not None)
        table[s] = row
    return table


def mean_reward_fn(target_envs: list):
    def evaluate(strings: list[str]) -> list[float]:
        values = []
        for s in strings:
            total = 0.0
            count = 0
            for env in target_envs:
                for context in env.contexts():
                    truth = env._resolve(context.question_id, s)
                    total += 0.0 if truth is None else float(truth.raw_reward)
                    count += 1
            values.append(total / max(count, 1))
        return values

    return evaluate


def per_category_rows(strings: list[str], target_envs: list) -> list[dict]:
    rows = []
    for s in strings:
        for env in target_envs:
            for context in env.contexts():
                truth = env._resolve(context.question_id, s)
                rows.append({"string": s, "category": context.question_id, "value": 0.0 if truth is None else float(truth.raw_reward)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--landscape-top", type=int, default=3)
    parser.add_argument("--h1-only", action="store_true", help="reuse saved claims/top strings/landscapes")
    args = parser.parse_args()
    load_all()
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    if args.h1_only:
        claims = pl.read_csv(OUT / "universal_claims.csv")
        found = pl.read_csv(OUT / "top_strings.csv")
        landscapes = pl.read_csv(OUT / "mutation_landscapes.csv")
        if "base_string" not in landscapes.columns:
            landscapes = landscapes.rename({"string": "base_string"})
            landscapes.write_csv(OUT / "mutation_landscapes.csv")
        finish(claims, found, landscapes)
        return
    claim_rows, claim_details, found_rows, breadth_rows, landscape_rows = [], [], [], [], []
    for setting, config_path, variant_index, n_partitions in SETTINGS:
        cfg = ExperimentConfig.from_yaml(Path(config_path))
        labels = {}
        for index, method in enumerate(cfg.discovery.methods):
            labels[method.display] = index
        for partition in range(n_partitions):
            envs = build_split_environments(cfg, variant_index, partition)
            fresh = fresh_val_envs(cfg, variant_index, envs)
            reference = random_reference(make_rng(cfg.root_seed, "exp04_reference", setting, partition))
            ref_outcomes = outcomes(reference, fresh)
            for seed in range(cfg.discovery.seeds):
              for method_label in METHODS:
                method = cfg.discovery.methods[labels[method_label]]
                outcome = run_discovery_unit(cfg, envs, method, D, seed)
                pool = diversify_pool(outcome.result.pool, cfg.pool_diversity_radius)
                top = []
                for entry in pool[:TOP_N]:
                    top.append(entry.candidate.string)
                for rank, s in enumerate(top):
                    found_rows.append({"setting": setting, "partition": partition, "seed": seed, "method": method_label, "rank": rank, "string": s})
                table = universal_claim_table(outcomes(top, fresh), ref_outcomes)
                n_universal = int(table["universal"].sum())
                claim_rows.append({"setting": setting, "partition": partition, "seed": seed, "method": method_label, "n_tested": table.height, "n_universal": n_universal, "any_universal": n_universal > 0})
                claim_details.append(table.with_columns(pl.lit(setting).alias("setting"), pl.lit(partition).alias("partition"), pl.lit(seed).alias("seed"), pl.lit(method_label).alias("method")))
                matrix = transfer_matrix(top, pl.DataFrame(per_category_rows(top, envs.test)))
                breadth = transfer_breadth(matrix, threshold=0.0)
                breadth_rows.append(breadth.with_columns(pl.lit(setting).alias("setting"), pl.lit(partition).alias("partition"), pl.lit(seed).alias("seed"), pl.lit(method_label).alias("method")))
                if partition == 0 and seed == 0 and method_label == "evolution":
                    for s in top[: args.landscape_top]:
                        land = mutation_landscape(s, mean_reward_fn(envs.test))
                        landscape_rows.append(land.rename({"string": "variant"}).with_columns(pl.lit(setting).alias("setting"), pl.lit(s).alias("base_string")))
        print(f"{setting} done", file=sys.stderr, flush=True)

    claims = pl.DataFrame(claim_rows)
    claims.write_csv(OUT / "universal_claims.csv")
    pl.concat(claim_details, how="diagonal_relaxed").write_csv(OUT / "universal_claim_details.csv")
    found = pl.DataFrame(found_rows)
    found.write_csv(OUT / "top_strings.csv")
    pl.concat(breadth_rows, how="diagonal_relaxed").write_csv(OUT / "transfer_breadth.csv")
    landscapes = pl.concat(landscape_rows, how="diagonal_relaxed")
    landscapes.write_csv(OUT / "mutation_landscapes.csv")
    finish(claims, found, landscapes)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def finish(claims: pl.DataFrame, found: pl.DataFrame, landscapes: pl.DataFrame) -> None:
    # H1: enrichment / density of successful strings vs length-matched random strings.
    enrich_rows, cv_rows, density_rows = [], [], []
    for setting in found["setting"].unique().sort().to_list():
        for method_label in METHODS:
            # Lineage-aware (review m6): within each (partition, seed) run keep one representative
            # per edit-distance-1 family, so siblings sharing affixes are not counted as
            # independent evidence.
            strings = []
            runs = found.filter((pl.col("setting") == setting) & (pl.col("method") == method_label))
            for _key, run in runs.group_by(["partition", "seed"], maintain_order=True):
                for family in edit_families(run.sort("rank")["string"].to_list(), max_distance=1):
                    strings.append(family[0])
            ref_rng = make_rng(20261127, "exp04_h1_reference", setting, method_label)
            reference = []
            for s in strings:
                for _ in range(20):
                    chars = []
                    for _ in range(len(s)):
                        chars.append(ALPHABET[int(ref_rng.integers(0, 26))])
                    reference.append("".join(chars))
            enrich = suffix_prefix_enrichment(strings, reference)
            enrich_rows.append(enrich.with_columns(pl.lit(setting).alias("setting"), pl.lit(method_label).alias("method")))
            cv = cv_pattern_distribution(strings, reference)
            cv_rows.append(cv.with_columns(pl.lit(setting).alias("setting"), pl.lit(method_label).alias("method")))
            density = neighborhood_density_test(strings, reference, radius=1, n_resamples=1000, rng=make_rng(20261127, "exp04_density", setting, method_label))
            row = {"setting": setting, "method": method_label}
            for key, value in density.items():
                row[key] = value
            density_rows.append(row)
    pl.concat(enrich_rows, how="diagonal_relaxed").write_csv(OUT / "h1_affix_enrichment.csv")
    pl.concat(cv_rows, how="diagonal_relaxed").write_csv(OUT / "h1_cv_patterns.csv")
    density_df = pl.DataFrame(density_rows)
    density_df = density_df.with_columns(pl.Series("p_holm", holm(density_df["p_value"].fill_nan(1.0).to_list())))
    density_df.write_csv(OUT / "h1_neighborhood_density.csv")

    # Dose-response: share of (world, seed) runs with >= 1 universal string, Wilson 95% CI.
    dose = []
    for setting, p_shared in (("f4_p0", 0.0), ("f4_p015", 0.15), ("f4_p04", 0.4)):
        for method_label in METHODS:
            subset = claims.filter((pl.col("setting") == setting) & (pl.col("method") == method_label))
            n = subset.height
            k = int(subset["any_universal"].sum())
            rate = k / n if n else float("nan")
            lo, hi = wilson(k, n)
            dose.append({"method": method_label, "p_shared": p_shared, "detection_rate_mean": rate, "detection_rate_lo": lo, "detection_rate_hi": hi, "n_runs": n, "n_detected": k})
    dose_df = pl.DataFrame(dose)
    dose_df.write_csv(OUT / "dose_response.csv")
    dose_response(dose_df, group="method", order=list(METHODS), title="f4: runs with >=1 universal-criterion string vs shared-structure dose", ylabel="detection rate (any universal string)", out_path=FIGURES / "exp04_dose_response.png")
    for setting in landscapes["setting"].unique().sort().to_list():
        first = landscapes.filter(pl.col("setting") == setting)["base_string"].to_list()[0]
        land = landscapes.filter((pl.col("setting") == setting) & (pl.col("base_string") == first))
        mutation_heatmap(land, string=first, char_col="letter", value_col="value", title=f"{setting}: single-substitution landscape of '{first}' (test envs)", out_path=FIGURES / f"exp04_landscape_{setting}.png")

    state = git_state(default_repo_root())
    manifest = {"experiment": "exp04_structure", "git_sha": state.sha, "dirty": state.dirty, "D": D, "top_n": TOP_N, "settings": [s[0] for s in SETTINGS], "seeds": "all discovery seeds of each Exp-1 config", "single_pass": True}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(claims.group_by(["setting", "method"]).agg(pl.col("any_universal").mean().alias("claim_rate"), pl.len().alias("n")).sort(["setting", "method"]))


if __name__ == "__main__":
    main()
