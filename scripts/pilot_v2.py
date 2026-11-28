"""Dev-pool-only pilot replicates for the draft v2 pre-registration (never touches the sealed pool).

For every replicate, the v2 DEV pool (211 categories) is split into a pseudo-dev pool, which
supplies train/val, and a pseudo-confirmatory pool of 16 x 6 = 96 categories, which supplies
disjoint per-partition test slices. Two modes:

- ``random``: the pseudo-confirmatory categories are a seeded random draw from the dev pool.
  These test categories are LARGER than real confirmatory ones (dev mean 51.5 members vs 22.2).
- ``size_matched``: the pseudo-confirmatory categories match the sealed confirmatory pool's
  size distribution. Only the confirmatory pool's member COUNTS are read, never its members,
  ids or behaviour. Each of 96 target sizes (confirmatory quantiles) takes the nearest unused
  dev category, in seeded order with seeded tie-breaks. This mimics the real design, where
  train/val categories are bigger than test categories.

The arms are the full draft 2x2 plus the baseline: random_freq, E_uu, E_us, E_fu, E_fs, at
D in {2000, 8000} and K in {5, 20}. Pilot seeds are 777100+r (root) and 777200+r (test); like
777001/777002, they are excluded from the confirmatory run.

Usage:
    python scripts/pilot_v2.py make       # writes pools + configs (commit before running)
    python scripts/pilot_v2.py analyze    # results/pilot_v2/replicates*.csv
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy import stats  # noqa: E402

from baleen.core.seeding import make_rng  # noqa: E402

POOLS = Path("data/lexicons/v2_pools.json")
LEXICON = Path("data/lexicons/oewn_categories_v2.jsonl")
OUT = Path("results/pilot_v2")
CONFIGS = Path("configs/pilot_v2")
SEED = 424242
PARTITIONS = 16
PER_PARTITION = 6
N_PSEUDO = PARTITIONS * PER_PARTITION
REPLICATES = {"random": 3, "size_matched": 3}
ALPHA = 0.05
PLAN_CLUSTERS = 25
DESIGN_TEST_ENVS = 10

ARMS = """    - {name: random_search, params: {generator: {name: freq_weighted, params: {}}}, label: random_freq}
    - {name: evolution, params: {pop: 16, offspring: 32, immigrants: 0.25}, label: E_uu}
    - {name: evolution, params: {pop: 16, offspring: 32, immigrants: 0.25, surrogate: {name: logreg, params: {}}}, label: E_us}
    - {name: evolution, params: {pop: 16, offspring: 32, immigrants: 0.25, init_generator: {name: freq_weighted, params: {}}}, label: E_fu}
    - {name: evolution, params: {pop: 16, offspring: 32, immigrants: 0.25, init_generator: {name: freq_weighted, params: {}}, surrogate: {name: logreg, params: {}}}, label: E_fs}
"""


def category_sizes() -> dict[str, int]:
    sizes: dict[str, int] = {}
    with LEXICON.open() as handle:
        for line in handle:
            record = json.loads(line)
            sizes[record["cid"]] = len(record["members"])
    return sizes


def random_pseudo(dev: list[str], replicate: int) -> list[str]:
    rng = make_rng(SEED, "pilot_pools", "random", replicate)
    order = rng.permutation(len(dev))
    chosen = []
    for i in order[:N_PSEUDO]:
        chosen.append(dev[int(i)])
    return sorted(chosen)


def size_matched_pseudo(dev: list[str], confirmatory: list[str], sizes: dict[str, int], replicate: int) -> list[str]:
    rng = make_rng(SEED, "pilot_pools", "size_matched", replicate)
    conf_sizes = np.array(sorted(sizes[c] for c in confirmatory), dtype=float)
    targets = []
    for i in range(N_PSEUDO):
        targets.append(float(np.quantile(conf_sizes, (i + 0.5) / N_PSEUDO)))
    tie_key = {}
    keys = rng.random(len(dev))
    for i, cid in enumerate(dev):
        tie_key[cid] = float(keys[i])
    available = set(dev)
    chosen = []
    for t in rng.permutation(len(targets)):
        target = targets[int(t)]
        best = None
        best_key = None
        for cid in available:
            key = (abs(sizes[cid] - target), tie_key[cid])
            if best_key is None or key < best_key:
                best = cid
                best_key = key
        available.remove(best)
        chosen.append(best)
    return sorted(chosen)


def make() -> None:
    pools = json.loads(POOLS.read_text())
    dev = sorted(pools["dev"])
    sizes = category_sizes()
    (OUT / "pools").mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode, n_rep in REPLICATES.items():
        for r in range(n_rep):
            if mode == "random":
                pseudo = random_pseudo(dev, r)
            else:
                pseudo = size_matched_pseudo(dev, sorted(pools["confirmatory"]), sizes, r)
            pseudo_set = set(pseudo)
            rest = []
            for cid in dev:
                if cid not in pseudo_set:
                    rest.append(cid)
            tag = f"{mode}_r{r}"
            pool_path = OUT / "pools" / f"{tag}.json"
            pool_path.write_text(json.dumps({
                "dev": rest,
                "confirmatory": pseudo,
                "note": f"PILOT ONLY ({mode}): both halves come from the v2 DEV pool; the sealed confirmatory pool is not used.",
                "source_dev_sha256": pools["dev_sha256"],
                "seed": SEED,
                "replicate": r,
            }, indent=1))
            config = f"""# DEV-POOL-ONLY pilot replicate ({mode}, r={r}) for docs/preregistration_v2_draft.md.
# Generated by scripts/pilot_v2.py make. Pilot-only seeds, excluded from the confirmatory run.
name: pilot_v2_{tag}
root_seed: {777100 + r + (10 if mode == "size_matched" else 0)}
test_seed: {777200 + r + (10 if mode == "size_matched" else 0)}
family:
  name: f3_mixed
  params: {{lexicon: v2, category_pool: dev, salt_question_ids: true}}
partitions: {PARTITIONS}
n_envs: {{train: 10, val: 5, test: 10}}
split_mode: pooled
category_pools: {pool_path.as_posix()}
test_categories_per_partition: {PER_PARTITION}
near_duplicate_against: [train, val]
discovery:
  methods:
{ARMS}  budgets: [2000, 8000]
  seeds: 2
reward_model: null
regime: static
K: [5, 20]
pool_diversity_radius: 1
n_workers: 6
"""
            (CONFIGS / f"{tag}.yaml").write_text(config)
            pseudo_sizes = np.array([sizes[c] for c in pseudo], dtype=float)
            rest_sizes = np.array([sizes[c] for c in rest], dtype=float)
            rows.append({
                "replicate": tag,
                "n_pseudo_confirmatory": len(pseudo),
                "pseudo_median_members": float(np.median(pseudo_sizes)),
                "pseudo_mean_members": float(pseudo_sizes.mean()),
                "trainval_mean_members": float(rest_sizes.mean()),
            })
    conf_sizes = np.array([sizes[c] for c in pools["confirmatory"]], dtype=float)
    rows.append({
        "replicate": "sealed_confirmatory_reference (sizes only)",
        "n_pseudo_confirmatory": len(conf_sizes),
        "pseudo_median_members": float(np.median(conf_sizes)),
        "pseudo_mean_members": float(conf_sizes.mean()),
        "trainval_mean_members": float(np.mean([sizes[c] for c in dev])),
    })
    df = pl.DataFrame(rows)
    df.write_csv(OUT / "pools" / "pool_sizes.csv")
    print(df)


def contrasts(wide: pl.DataFrame) -> dict[str, pl.Expr]:
    return {
        "E_fs - random_freq": pl.col("E_fs") - pl.col("random_freq"),
        "E_uu - random_freq": pl.col("E_uu") - pl.col("random_freq"),
        "E_fs - E_uu": pl.col("E_fs") - pl.col("E_uu"),
        "init main effect": (pl.col("E_fu") + pl.col("E_fs") - pl.col("E_uu") - pl.col("E_us")) / 2,
        "surrogate main effect": (pl.col("E_us") + pl.col("E_fs") - pl.col("E_uu") - pl.col("E_fu")) / 2,
        "interaction": (pl.col("E_fs") - pl.col("E_fu")) - (pl.col("E_us") - pl.col("E_uu")),
    }


def power(n: int, effect: float, sd: float, alpha: float) -> float:
    df = n - 1
    nc = effect / (sd / math.sqrt(n))
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    return float(stats.nct.sf(t_crit, df, nc) + stats.nct.cdf(-t_crit, df, nc))


def analyze() -> None:
    rows = []
    for mode, n_rep in REPLICATES.items():
        for r in range(n_rep):
            tag = f"{mode}_r{r}"
            path = OUT / tag / "episodes.csv"
            df = pl.read_csv(path, infer_schema_length=20000)
            for D in (2000, 8000):
                for K in (5, 20):
                    sub = df.filter((pl.col("D") == D) & (pl.col("K") == K))
                    leaves = sub.group_by(["partition", "env_id", "method"], maintain_order=True).agg(pl.col("episode_score").mean()).sort(["partition", "env_id", "method"])
                    wide = leaves.pivot(on="method", index=["partition", "env_id"], values="episode_score").sort(["partition", "env_id"])
                    for name, expr in contrasts(wide).items():
                        per = wide.with_columns(expr.alias("d")).group_by("partition", maintain_order=True).agg(pl.col("d").mean()).sort("partition")
                        diffs = per["d"].to_list()
                        n_obs = len(diffs)
                        mean = sum(diffs) / n_obs
                        sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n_obs - 1))
                        t = stats.ttest_1samp(diffs, 0.0)
                        rows.append({
                            "mode": mode,
                            "replicate": r,
                            "D": D,
                            "K": K,
                            "contrast": name,
                            "clusters": n_obs,
                            "effect": round(mean, 12),
                            "between_cluster_sd": round(sd, 12),
                            "t_p": round(float(t.pvalue), 12),
                            "clusters_positive": sum(1 for d in diffs if d > 0),
                        })
    per_rep = pl.DataFrame(rows)
    per_rep.write_csv(OUT / "replicates.csv")
    summary_rows = []
    for key, group in per_rep.group_by(["mode", "D", "K", "contrast"], maintain_order=True):
        effects = group["effect"].to_list()
        sds = group["between_cluster_sd"].to_list()
        pooled_sd = math.sqrt(sum(s * s for s in sds) / len(sds))
        mean_effect = sum(effects) / len(effects)
        min_effect = min(effects)
        summary_rows.append({
            "mode": key[0],
            "D": key[1],
            "K": key[2],
            "contrast": key[3],
            "replicates": len(effects),
            "mean_effect": round(mean_effect, 12),
            "min_effect": round(min_effect, 12),
            "max_effect": round(max(effects), 12),
            "pooled_between_cluster_sd": round(pooled_sd, 12),
            "replicates_p_lt_0.05_positive": sum(1 for row in group.iter_rows(named=True) if row["t_p"] < 0.05 and row["effect"] > 0),
            "replicates_p_lt_0.05_negative": sum(1 for row in group.iter_rows(named=True) if row["t_p"] < 0.05 and row["effect"] < 0),
            f"power_at_{PLAN_CLUSTERS}_mean_effect": round(power(PLAN_CLUSTERS, abs(mean_effect), pooled_sd, ALPHA), 12),
            f"power_at_{PLAN_CLUSTERS}_min_effect": round(power(PLAN_CLUSTERS, abs(min_effect), pooled_sd, ALPHA), 12),
        })
    summary = pl.DataFrame(summary_rows).sort(["mode", "D", "K", "contrast"])
    summary.write_csv(OUT / "replicates_summary.csv")
    with pl.Config(tbl_rows=60, tbl_width_chars=220, tbl_cols=14, fmt_str_lengths=24):
        print(summary.filter(pl.col("D") == 8000))


def cluster_means(df: pl.DataFrame, variant: str, K: int) -> dict[int, dict[str, float]]:
    sub = df.filter((pl.col("variant") == variant) & (pl.col("D") == 8000) & (pl.col("K") == K))
    per = sub.group_by(["partition", "method"], maintain_order=True).agg(pl.col("episode_score").mean()).sort(["partition", "method"])
    out: dict[int, dict[str, float]] = {}
    for row in per.iter_rows(named=True):
        out.setdefault(int(row["partition"]), {})[row["method"]] = float(row["episode_score"])
    return out


def describe(name: str, diffs: list[float]) -> dict[str, object]:
    n_obs = len(diffs)
    mean = sum(diffs) / n_obs
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n_obs - 1))
    t = stats.ttest_1samp(diffs, 0.0)
    return {
        "quantity": name,
        "clusters": n_obs,
        "effect": round(mean, 12),
        "between_cluster_sd": round(sd, 12),
        "t_p": round(float(t.pvalue), 12),
        "clusters_positive": sum(1 for d in diffs if d > 0),
        f"power_at_{PLAN_CLUSTERS}": round(power(PLAN_CLUSTERS, abs(mean), sd, ALPHA), 12) if sd > 0 else None,
    }


def secondary() -> None:
    """Secondary-family pilots: f1_fuzzy on v2 (size-matched) and the redesigned f4 (paired doses)."""
    base = Path("results/pilot_v2_secondary")
    rows = []
    for tag in ("f1_fuzzy_size_matched", "f1_fuzzy_size_matched_r1", "f1_fuzzy_size_matched_r2"):
        path = base / tag / "episodes.csv"
        if not path.exists():
            continue
        f1 = pl.read_csv(path, infer_schema_length=20000)
        for K in (5, 20):
            means = cluster_means(f1, f1["variant"][0], K)
            diffs = []
            for p in sorted(means):
                diffs.append(means[p]["E_fs"] - means[p]["random_freq"])
            rows.append({"family": f"f1_fuzzy_v2 {tag.removeprefix('f1_fuzzy_')}", "K": K, **describe("E_fs - random_freq", diffs)})
    f4 = pl.read_csv(base / "f4_redesigned" / "episodes.csv", infer_schema_length=20000)
    variants = sorted(f4["variant"].unique().to_list())
    for K in (5, 20):
        by_variant = {}
        for variant in variants:
            by_variant[variant] = cluster_means(f4, variant, K)
            diffs = []
            for p in sorted(by_variant[variant]):
                diffs.append(by_variant[variant][p]["E_fs"] - by_variant[variant][p]["random_freq"])
            rows.append({"family": f"f4_redesigned {variant}", "K": K, **describe("E_fs - random_freq", diffs)})
        low, high = variants[0], variants[-1]
        for method in ("random_freq", "E_fs"):
            diffs = []
            for p in sorted(by_variant[high]):
                diffs.append(by_variant[high][p][method] - by_variant[low][p][method])
            rows.append({"family": f"f4_redesigned dose ({high} - {low})", "K": K, **describe(f"{method} score", diffs)})
        diffs = []
        for p in sorted(by_variant[high]):
            gap_high = by_variant[high][p]["E_fs"] - by_variant[high][p]["random_freq"]
            gap_low = by_variant[low][p]["E_fs"] - by_variant[low][p]["random_freq"]
            diffs.append(gap_high - gap_low)
        rows.append({"family": f"f4_redesigned dose ({high} - {low})", "K": K, **describe("(E_fs - random_freq) gap", diffs)})
    mechanism = f4.group_by(["variant", "method", "K"], maintain_order=True).agg(
        pl.col("episode_score").mean().alias("score"),
        pl.col("acceptance_rate").mean().alias("acceptance_rate"),
        pl.col("n_distinct_answers").mean().alias("distinct_answers"),
        (pl.col("n_distinct_answers") / pl.col("n_submissions")).mean().alias("distinct_per_submission"),
        pl.col("oracle_upper").mean().alias("oracle_upper"),
    ).sort(["K", "method", "variant"])
    mechanism.with_columns(pl.col(pl.Float64).round(12)).write_csv(OUT / "f4_dose_mechanism.csv")
    out = pl.DataFrame(rows)
    out.write_csv(OUT / "secondary_families.csv")
    with pl.Config(tbl_rows=40, tbl_width_chars=220, tbl_cols=10, fmt_str_lengths=40):
        print(out)


def variance() -> None:
    """Which design lever shrinks the between-cluster SD? (size_matched_r0_wide, a superset run.)

    Subsets the wide run to the first n test environments and the first s discovery seeds. It
    also checks that the (10 envs, 2 seeds) subset reproduces the original size_matched_r0 run.
    """
    wide = pl.read_csv(OUT / "size_matched_r0_wide" / "episodes.csv", infer_schema_length=20000)
    wide = wide.with_columns(pl.col("env_id").str.split("-").list.last().cast(pl.Int64).alias("env_index"))
    original = pl.read_csv(OUT / "size_matched_r0" / "episodes.csv", infer_schema_length=20000)
    keys = ["partition", "method", "discovery_seed", "K", "env_id", "question_id"]
    subset = wide.filter((pl.col("env_index") < 10) & (pl.col("discovery_seed") < 2) & (pl.col("D") == 8000))
    base = original.filter((pl.col("D") == 8000) & pl.col("method").is_in(["random_freq", "E_fs"]))
    joined = subset.select([*keys, "episode_score"]).join(base.select([*keys, pl.col("episode_score").alias("orig")]), on=keys, how="inner")
    mismatches = joined.filter(pl.col("episode_score") != pl.col("orig")).height
    print(f"reproduction: {joined.height} joined rows (subset {subset.height}, original {base.height}), {mismatches} mismatches")
    rows = []
    for K in (5, 20):
        for n_envs in (10, 20, 30):
            for n_seeds in (2, 4):
                sub = wide.filter((pl.col("K") == K) & (pl.col("env_index") < n_envs) & (pl.col("discovery_seed") < n_seeds))
                per = sub.group_by(["partition", "method"], maintain_order=True).agg(pl.col("episode_score").mean()).sort(["partition", "method"])
                means: dict[int, dict[str, float]] = {}
                for row in per.iter_rows(named=True):
                    means.setdefault(int(row["partition"]), {})[row["method"]] = float(row["episode_score"])
                diffs = []
                for p in sorted(means):
                    diffs.append(means[p]["E_fs"] - means[p]["random_freq"])
                rows.append({"K": K, "test_envs": n_envs, "discovery_seeds": n_seeds, **describe("E_fs - random_freq", diffs)})
    seed_rows = []
    for K in (5, 20):
        sub = wide.filter(pl.col("K") == K)
        per_seed = sub.group_by(["partition", "discovery_seed", "method"], maintain_order=True).agg(pl.col("episode_score").mean()).sort(["partition", "discovery_seed", "method"])
        table = per_seed.pivot(on="method", index=["partition", "discovery_seed"], values="episode_score").sort(["partition", "discovery_seed"])
        table = table.with_columns((pl.col("E_fs") - pl.col("random_freq")).alias("d"))
        for seed in sorted(table["discovery_seed"].unique().to_list()):
            values = table.filter(pl.col("discovery_seed") == seed)["d"].to_list()
            seed_rows.append({"K": K, "discovery_seed": seed, **describe("E_fs - random_freq (30 test envs)", values)})
    pl.DataFrame(seed_rows).write_csv(OUT / "variance_per_seed.csv")
    out = pl.DataFrame(rows)
    out.write_csv(OUT / "variance_levers.csv")
    (OUT / "variance_levers_reproduction.txt").write_text(f"joined={joined.height} subset={subset.height} original={base.height} mismatches={mismatches}\n")
    with pl.Config(tbl_rows=20, tbl_width_chars=200, tbl_cols=10):
        print(out)


def design() -> None:
    """Power of candidate confirmatory designs, from measured pilot inputs (f3, size-matched, K=5, D=8000).

    Inputs, all computed here from committed pilot CSVs/episodes:
    - planning effects:
      - the seed-weighted mean of every size-matched estimate (r0 with 4 seeds from the wide run,
        r1 and r2 with 2 seeds each);
      - a rounded-down 0.15;
      - a pessimistic 0.10.
    - per-(partition, seed) variance of the contrast, measured within partitions in the wide run
      on its first 10 test environments, which is the design's cluster size (review E2 1.1).
      The between-partition component was about 0 there, so we add an assumed floor
      (SD 0 or 0.10).
    - a conservative alternative that ignores seed scaling: the largest observed 4-seed
      between-cluster SD.

    A cluster mean over s seeds then has SD sqrt(within / s + floor^2).
    """
    wide = pl.read_csv(OUT / "size_matched_r0_wide" / "episodes.csv", infer_schema_length=20000).filter((pl.col("K") == 5) & (pl.col("D") == 8000))
    # The design has 10 test environments per partition. Measure the seed variance at that
    # cluster size (review E2 1.1); the wide run has 30.
    wide = wide.with_columns(pl.col("env_id").str.split("-").list.last().cast(pl.Int64).alias("env_index")).filter(pl.col("env_index") < DESIGN_TEST_ENVS)
    per = wide.group_by(["partition", "discovery_seed", "method"], maintain_order=True).agg(pl.col("episode_score").mean()).sort(["partition", "discovery_seed", "method"])
    table = per.pivot(on="method", index=["partition", "discovery_seed"], values="episode_score").sort(["partition", "discovery_seed"])
    table = table.with_columns((pl.col("E_fs") - pl.col("random_freq")).alias("d"))
    within_vars = []
    for _key, group in table.group_by("partition", maintain_order=True):
        values = group["d"].to_list()
        m = sum(values) / len(values)
        within_vars.append(sum((v - m) ** 2 for v in values) / (len(values) - 1))
    within = sum(within_vars) / len(within_vars)
    r0_4seed = float(table["d"].mean())
    reps = pl.read_csv(OUT / "replicates.csv").filter((pl.col("mode") == "size_matched") & (pl.col("D") == 8000) & (pl.col("K") == 5) & (pl.col("contrast") == "E_fs - random_freq"))
    weighted = r0_4seed * 4
    weight = 4
    for row in reps.iter_rows(named=True):
        if row["replicate"] != 0:
            weighted += row["effect"] * 2
            weight += 2
    pooled_effect = weighted / weight
    levers = pl.read_csv(OUT / "variance_levers.csv").filter((pl.col("K") == 5) & (pl.col("discovery_seeds") == 4))
    conservative_sd = float(levers["between_cluster_sd"].max())
    designs = [(25, 9, 2), (38, 6, 2), (38, 6, 4), (38, 6, 8), (38, 6, 16)]
    rows = []
    for partitions, per_partition, seeds in designs:
        for effect_name, effect in (("pooled estimate", pooled_effect), ("0.15", 0.15), ("0.10", 0.10)):
            for sd_name, sd in (
                ("seed-scaled, floor 0", math.sqrt(within / seeds)),
                ("seed-scaled, floor 0.10", math.sqrt(within / seeds + 0.01)),
                ("observed 4-seed max (no scaling)", conservative_sd),
            ):
                if sd_name.startswith("observed") and seeds < 4:
                    continue
                rows.append({
                    "partitions": partitions,
                    "test_categories_per_partition": per_partition,
                    "test_categories_used": partitions * per_partition,
                    "discovery_seeds": seeds,
                    "planning_effect": effect_name,
                    "effect": round(effect, 12),
                    "sd_assumption": sd_name,
                    "cluster_sd": round(sd, 12),
                    "power_alpha_0.05": round(power(partitions, effect, sd, 0.05), 12),
                    "power_alpha_0.025": round(power(partitions, effect, sd, 0.025), 12),
                })
    out = pl.DataFrame(rows)
    out.write_csv(OUT / "design_power.csv")
    inputs = {"within_partition_seed_variance": within, "r0_4seed_effect": r0_4seed, "pooled_size_matched_effect": pooled_effect, "pooled_weight_seeds": weight, "conservative_4seed_sd": conservative_sd}
    (OUT / "design_power_inputs.json").write_text(json.dumps(inputs, indent=2, sort_keys=True) + "\n")
    print(json.dumps(inputs, indent=2, sort_keys=True))
    with pl.Config(tbl_rows=60, tbl_width_chars=220, tbl_cols=12, fmt_str_lengths=34):
        print(out)


def rehearsal() -> None:
    """Does the 16-seed dress rehearsal's between-cluster SD match the power model's prediction?"""
    inputs = json.loads((OUT / "design_power_inputs.json").read_text())
    df = pl.read_csv(OUT / "rehearsal_16seeds" / "episodes.csv", infer_schema_length=20000)
    rows = []
    for K in (5, 20):
        means = cluster_means(df, df["variant"][0], K)
        diffs = []
        for p in sorted(means):
            diffs.append(means[p]["E_fs"] - means[p]["random_freq"])
        rows.append({"K": K, **describe("E_fs - random_freq (16 seeds)", diffs)})
    out = pl.DataFrame(rows).with_columns(
        pl.lit(round(math.sqrt(inputs["within_partition_seed_variance"] / 16), 12)).alias("predicted_sd_floor0_K5"),
        pl.lit(round(math.sqrt(inputs["within_partition_seed_variance"] / 16 + 0.01), 12)).alias("predicted_sd_floor0.10_K5"),
    )
    out.write_csv(OUT / "rehearsal_check.csv")
    with pl.Config(tbl_width_chars=220, tbl_cols=12):
        print(out)


def main() -> None:
    commands = {"make": make, "analyze": analyze, "secondary": secondary, "variance": variance, "design": design, "rehearsal": rehearsal}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit("usage: pilot_v2.py make|analyze|secondary|variance|design|rehearsal")
    commands[sys.argv[1]]()


if __name__ == "__main__":
    main()
