"""Exp-2 analysis (exploratory): adaptive deployment, H3/H4 and ablations.

All contrasts are paired over (partition, test env) leaves. Each leaf is averaged over that
environment's questions and the discovery seeds. Pools and test environments are matched
across configs (same seeds), so cross-config contrasts (model variants) are paired too.
Holm correction runs across every Exp-2 contrast together, on cluster-level t-test p-values
(clusters = category partitions or worlds); the bootstrap-p Holm is kept as p_holm_boot.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation (review R2-N5)

from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

from baleen.core.seeding import derive_seed  # noqa: E402
from baleen.evaluation.plots import reward_vs_budget  # noqa: E402
from baleen.evaluation.stats import (  # noqa: E402
    cluster_bootstrap_mean,
    cluster_bootstrap_test,
    cluster_level_test,
    holm,
)

RESULTS = Path("results")
OUT = RESULTS / "analysis"
FIGURES = Path("docs/results/figures")
FAMILIES = ["f1_fuzzy", "f3_mixed", "f4_latent"]
VARIANTS = ["main", "nocontext", "hgb", "nomodel"]
N_BOOT = 2000
SEED = 20261127
POLICY_ORDER = ["random_pool", "fixed_ranking", "model_ranking", "greedy", "greedy_no_arm", "eps_greedy", "ucb", "thompson"]

# (question, a, b): a and b are "policy@variant" arms.
CONTRASTS = [
    ("H3 model ranking vs empirical ranking", "model_ranking@main", "fixed_ranking@main"),
    ("H4 greedy vs fixed ranking", "greedy@main", "fixed_ranking@main"),
    ("H4 eps-greedy vs fixed ranking", "eps_greedy@main", "fixed_ranking@main"),
    ("H4 UCB vs fixed ranking", "ucb@main", "fixed_ranking@main"),
    ("H4 Thompson vs fixed ranking", "thompson@main", "fixed_ranking@main"),
    ("H4 greedy (online) vs model ranking (offline)", "greedy@main", "model_ranking@main"),
    ("uncertainty: UCB vs greedy", "ucb@main", "greedy@main"),
    ("uncertainty: Thompson vs greedy", "thompson@main", "greedy@main"),
    ("per-arm term: greedy vs greedy without arm term", "greedy@main", "greedy_no_arm@main"),
    ("H7 context: model ranking with vs without context", "model_ranking@main", "model_ranking@nocontext"),
    ("H7 context: greedy with vs without context", "greedy@main", "greedy@nocontext"),
    ("model class: logreg vs HGB ensemble (model ranking)", "model_ranking@main", "model_ranking@hgb"),
    ("reward model: greedy with vs without model", "greedy@main", "greedy@nomodel"),
]


def load_family(family: str) -> pl.DataFrame | None:
    frames = []
    for variant in VARIANTS:
        path = RESULTS / f"exp02_{family}_{variant}" / "episodes.csv"
        if not path.exists():
            continue
        df = pl.read_csv(path, infer_schema_length=10000)
        frames.append(df.with_columns((pl.col("policy") + "@" + variant).alias("arm"), pl.lit(variant).alias("model_variant")))
    if not frames:
        return None
    return pl.concat(frames, how="diagonal_relaxed")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows = []
    summaries = []
    for family in FAMILIES:
        df = load_family(family)
        if df is None:
            continue
        for pool in sorted(df["method"].unique().to_list()):
            for K in sorted(df["K"].unique().to_list()):
                subset = df.filter((pl.col("method") == pool) & (pl.col("K") == K))
                for question, a, b in CONTRASTS:
                    seed = derive_seed(SEED, "exp02", family, pool, K, a, b) % (2**32)
                    result = cluster_bootstrap_test(subset, "episode_score", a, b, group_col="arm", n=N_BOOT, seed=seed)
                    cluster = cluster_level_test(subset, "episode_score", a, b, group_col="arm", seed=seed)
                    rows.append({"family": family, "pool": pool, "K": K, "question": question, "a": a, "b": b, "diff": result.mean, "lo": result.lo, "hi": result.hi, "p": result.p_value, "p_cluster_t": cluster.t_p, "p_signflip": cluster.signflip_p, "n_clusters": cluster.n_clusters, "n_clusters_pos": cluster.n_positive, "n_leaves": result.n_leaves})
                for arm in sorted(subset["arm"].unique().to_list()):
                    arm_rows = subset.filter(pl.col("arm") == arm)
                    stat = cluster_bootstrap_mean(arm_rows, "episode_score", n=N_BOOT, seed=SEED)
                    regret = cluster_bootstrap_mean(arm_rows.filter(pl.col("regret_best_in_pool").is_not_null()), "regret_best_in_pool", n=N_BOOT, seed=SEED)
                    summaries.append({"family": family, "pool": pool, "K": K, "arm": arm, "policy": arm.split("@")[0], "model_variant": arm.split("@")[1], "episode_score_mean": stat.mean, "episode_score_lo": stat.lo, "episode_score_hi": stat.hi, "regret_best_in_pool_mean": regret.mean, "n_leaves": stat.n_leaves})
    contrasts = pl.DataFrame(rows)
    contrasts = contrasts.with_columns(
        pl.Series("p_holm_boot", holm(contrasts["p"].fill_nan(1.0).to_list())),
        pl.Series("p_holm", holm(contrasts["p_cluster_t"].fill_nan(1.0).to_list())),
    )
    contrasts.write_csv(OUT / "exp02_contrasts.csv")
    summary = pl.DataFrame(summaries)
    summary.write_csv(OUT / "exp02_summary.csv")
    for family in FAMILIES:
        for pool in ("evolution", "random_uniform"):
            main_arms = summary.filter((pl.col("family") == family) & (pl.col("pool") == pool) & (pl.col("model_variant") == "main"))
            if main_arms.height == 0:
                continue
            reward_vs_budget(main_arms, x="K", group="policy", order=POLICY_ORDER, title=f"{family}: adaptive deployment ({pool} pool, D=2000)", ylabel="episode score", out_path=FIGURES / f"exp02_{family}_{pool}_policies.png")
    with pl.Config(tbl_rows=80, tbl_cols=12, tbl_width_chars=220, fmt_str_lengths=60):
        print(contrasts.filter((pl.col("pool") == "evolution") & (pl.col("K") == 5)).select(["family", "question", "diff", "lo", "hi", "p_holm"]))


if __name__ == "__main__":
    main()
