"""Exp-3 analysis: system-identification recovery curves, factor accuracy, held-out prediction."""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation (review R2-N5)

import math  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

from baleen.evaluation.plots import sysid_curve  # noqa: E402
from baleen.evaluation.stats import cluster_bootstrap_mean, cluster_bootstrap_test, holm  # noqa: E402

RESULTS = Path("results/exp03_sysid")
OUT = Path("results/analysis")
FIGURES = Path("docs/results/figures")
N_BOOT = 2000
SEED = 20261127
STRATEGIES = ["eig", "random", "battery"]
CHECKPOINTS = [0, 1, 3, 5, 10, 20, 30]


def curve(steps: pl.DataFrame, metric: str) -> pl.DataFrame:
    rows = []
    for family in sorted(steps["family"].unique().to_list()):
        for strategy in STRATEGIES:
            for n in sorted(steps["n_probes"].unique().to_list()):
                subset = steps.filter((pl.col("family") == family) & (pl.col("strategy") == strategy) & (pl.col("n_probes") == n))
                if subset.height == 0:
                    continue
                stat = cluster_bootstrap_mean(subset.with_columns(pl.col(metric).cast(pl.Float64)), metric, n=N_BOOT, seed=SEED)
                rows.append({"family": family, "strategy": strategy, "n_probes": n, f"{metric}_mean": stat.mean, f"{metric}_lo": stat.lo, f"{metric}_hi": stat.hi, "n_envs": stat.n_leaves})
    return pl.DataFrame(rows)


def carry_forward(steps: pl.DataFrame) -> pl.DataFrame:
    """Trials that ran out of candidate probes keep their last snapshot for later probe counts."""
    frames = []
    keys = ["family", "partition", "env_id", "strategy"]
    max_n = int(steps["n_probes"].max())
    for _, group in steps.group_by(keys, maintain_order=True):
        group = group.sort("n_probes")
        last = group.tail(1)
        have = set(group["n_probes"].to_list())
        extra = []
        for n in range(max_n + 1):
            if n not in have:
                extra.append(last.with_columns(pl.lit(n).alias("n_probes")))
        frames.append(pl.concat([group, *extra], how="diagonal_relaxed") if extra else group)
    return pl.concat(frames, how="diagonal_relaxed")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    trials = pl.read_csv(RESULTS / "trials.csv", infer_schema_length=10000)
    steps = carry_forward(pl.read_csv(RESULTS / "steps.csv", infer_schema_length=10000))
    heldout = carry_forward(pl.read_csv(RESULTS / "heldout.csv", infer_schema_length=10000))

    mass = curve(steps, "mass_true_class")
    mass.write_csv(OUT / "exp03_mass_curve.csv")
    for family in sorted(mass["family"].unique().to_list()):
        sysid_curve(mass.filter(pl.col("family") == family), y="mass_true_class", order=STRATEGIES, title=f"{family}: posterior mass on the true matcher class", out_path=FIGURES / f"exp03_{family}_mass.png")
    loss = curve(heldout, "log_loss")
    loss.write_csv(OUT / "exp03_heldout_logloss_curve.csv")
    for family in sorted(loss["family"].unique().to_list()):
        sysid_curve(loss.filter(pl.col("family") == family), y="log_loss", order=STRATEGIES, title=f"{family}: held-out outcome log-loss", ylabel="log-loss on held-out probes (lower is better)", out_path=FIGURES / f"exp03_{family}_heldout_logloss.png")

    factor_cols = ["map_class_correct", "map_metric_correct", "map_normalizers_correct", "map_threshold_correct", "map_collision_correct"]
    present = [c for c in factor_cols if c in steps.columns]
    table = steps.filter(pl.col("n_probes").is_in(CHECKPOINTS)).group_by(["family", "strategy", "n_probes"]).agg(
        [pl.col(c).cast(pl.Float64).mean().alias(c) for c in present] + [pl.col("entropy").mean().alias("entropy"), pl.len().alias("n_envs")]
    ).sort(["family", "strategy", "n_probes"])
    table.write_csv(OUT / "exp03_factor_accuracy.csv")
    held = heldout.filter(pl.col("n_probes").is_in(CHECKPOINTS)).group_by(["family", "strategy", "n_probes"]).agg(
        pl.col("log_loss").mean(), pl.col("brier").mean(), pl.col("ece").mean(), pl.col("accuracy").mean(), pl.len().alias("n_envs")
    ).sort(["family", "strategy", "n_probes"])
    # Baselines (review M9): a uniform 3-class predictor has log-loss ln 3; the prior-only
    # predictor is the posterior before any probe (n_probes == 0).
    held = held.with_columns(pl.lit(math.log(3.0)).alias("uniform_log_loss"))
    prior_only = heldout.filter(pl.col("n_probes") == 0).group_by(["family", "strategy"]).agg(pl.col("log_loss").mean().alias("prior_only_log_loss"))
    held = held.join(prior_only, on=["family", "strategy"], how="left")
    held.write_csv(OUT / "exp03_heldout_metrics.csv")

    ok = trials.filter(pl.col("status") == "ok")
    per_env = trials.group_by(["family", "partition", "env_id"]).agg(
        (pl.col("status") == "ok").any().alias("has_anchors"), pl.col("anchor_cost").first().alias("anchor_cost")
    )
    coverage = per_env.group_by("family").agg(
        pl.col("has_anchors").mean().alias("share_envs_with_4_anchors"),
        pl.col("has_anchors").sum().alias("n_envs_with_anchors"),
        pl.col("anchor_cost").mean().alias("mean_anchor_search_queries"),
        pl.len().alias("n_envs"),
    ).sort("family")
    coverage.write_csv(OUT / "exp03_anchor_coverage.csv")
    # Review M9: which environments survive the 4-anchor requirement, by true threshold/metric.
    selection = trials.group_by(["family", "partition", "env_id"]).agg(
        (pl.col("status") == "ok").any().alias("analyzed"),
        pl.col("true_threshold").first(),
        pl.col("true_metric").first(),
    )
    by_threshold = selection.group_by(["family", "true_threshold"]).agg(
        pl.col("analyzed").sum().alias("n_analyzed"), pl.len().alias("n_envs")
    ).sort(["family", "true_threshold"])
    by_threshold.write_csv(OUT / "exp03_selection_by_threshold.csv")
    by_metric = selection.group_by(["family", "true_metric"]).agg(
        pl.col("analyzed").sum().alias("n_analyzed"), pl.len().alias("n_envs")
    ).sort(["family", "true_metric"])
    by_metric.write_csv(OUT / "exp03_selection_by_metric.csv")
    reach = ok.group_by(["family", "strategy"]).agg(
        pl.col("probes_to_090").is_not_null().mean().alias("share_reaching_090"),
        pl.col("probes_to_090").median().alias("median_probes_to_090"),
        pl.len().alias("n_trials"),
    ).sort(["family", "strategy"])
    reach.write_csv(OUT / "exp03_probes_to_090.csv")

    rows = []
    for family in sorted(steps["family"].unique().to_list()):
        area = steps.filter(pl.col("family") == family).group_by(["partition", "env_id", "strategy"]).agg(pl.col("mass_true_class").mean().alias("auc"))
        area = area.rename({"strategy": "method"})
        for other in ("random", "battery"):
            result = cluster_bootstrap_test(area, "auc", "eig", other, n=N_BOOT, seed=SEED)
            rows.append({"family": family, "a": "eig", "b": other, "metric": "mean mass on true class over probes 0-30", "diff": result.mean, "lo": result.lo, "hi": result.hi, "p": result.p_value, "n_leaves": result.n_leaves})
    contrasts = pl.DataFrame(rows)
    contrasts = contrasts.with_columns(pl.Series("p_holm", holm(contrasts["p"].fill_nan(1.0).to_list())))
    contrasts.write_csv(OUT / "exp03_contrasts.csv")
    with pl.Config(tbl_rows=60, tbl_cols=12, tbl_width_chars=200):
        print(coverage)
        print(by_threshold)
        print(reach)
        print(contrasts)
        print(table.filter(pl.col("n_probes").is_in([0, 10, 30])))


if __name__ == "__main__":
    main()
