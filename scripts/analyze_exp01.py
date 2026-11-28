"""Exp-1 analysis: pre-registered primary endpoint, secondary contrasts, shrinkage, plots.

Reads ``results/exp01_*/{episodes,summary,discovery}.csv`` and writes
``results/analysis/exp01_*.csv`` plus figures under ``docs/results/figures/``. Every number it
prints comes from those CSVs.

Primary endpoint (docs/hypotheses.md):
    Δ = episode_score(evolution) − episode_score(random_uniform), static regime, K = 5,
    D = 2000, on f1_fuzzy and on f4_latent with p_shared = 0.4. Paired hierarchical cluster
    bootstrap over (partition, env_id), with leaves averaged over questions and discovery
    seeds; 2000 resamples; Holm across the two families.
"""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl
from scipy import stats as scipy_stats

from baleen.evaluation.plots import reward_vs_budget
from baleen.evaluation.stats import cluster_bootstrap_test, holm

RESULTS = Path("results")
OUT = RESULTS / "analysis"
FIGURES = Path("docs/results/figures")
N_BOOT = 2000
SEED = 20261127

FAMILY_DIRS: list[tuple[str, str]] = [
    ("f1_fuzzy", "exp01_f1_fuzzy"),
    ("f1_strict", "exp01_f1_strict"),
    ("f2_aliases", "exp01_f2_aliases"),
    ("f3_mixed", "exp01_f3_mixed"),
    ("f3_misspec", "exp01_f3_misspec"),
    ("f4_latent", "exp01_f4_latent"),
]
PRIMARY = [("f1_fuzzy", "base"), ("f4_latent", "p_shared=0.4")]
BASELINE = "random_uniform"
# Secondary baselines: the pre-registered uniform one, plus the strongest observed baseline
# (frequency-weighted random search), added after seeing Exp-1 results and labeled as such.
BASELINES = ["random_uniform", "random_freq"]
MAIN_METHODS = ["random_uniform", "random_freq", "ngram_cem", "evolution", "evolution_surrogate", "no_discovery", "fixed_known"]
ABLATION_METHODS = ["random_uniform", "random_stratified", "evolution", "evolution_nodiv", "evolution_surrogate"]


def load(name: str, file: str) -> pl.DataFrame | None:
    path = RESULTS / name / file
    if not path.exists():
        return None
    return pl.read_csv(path, infer_schema_length=10000)


def contrast(episodes: pl.DataFrame, variant: str, D: int, K: int, a: str, b: str, metric: str = "episode_score") -> dict:
    subset = episodes.filter(
        (pl.col("variant") == variant) & (pl.col("D") == D) & (pl.col("K") == K) & (pl.col("regime") == "static")
    )
    result = cluster_bootstrap_test(subset, metric, a, b, n=N_BOOT, seed=SEED)
    # The bootstrap p-value cannot go below ~1/N_BOOT, which makes Holm over hundreds of
    # exploratory contrasts vacuous. p_normal uses the bootstrap standard error instead,
    # estimated from the 95% percentile interval, under a normal approximation.
    se = (result.hi - result.lo) / (2 * 1.959964) if result.n_leaves > 0 else math.nan
    p_normal = math.nan
    if se == se and se > 0:
        p_normal = float(2 * scipy_stats.norm.sf(abs(result.mean) / se))
    elif se == 0 and result.n_leaves > 0:
        p_normal = 1.0 if result.mean == 0 else 0.0
    return {
        "variant": variant,
        "D": D,
        "K": K,
        "a": a,
        "b": b,
        "metric": metric,
        "diff": result.mean,
        "lo": result.lo,
        "hi": result.hi,
        "p": result.p_value,
        "se": se,
        "p_normal": p_normal,
        "n_leaves": result.n_leaves,
        "n_clusters": result.n_clusters,
    }


def primary_endpoint() -> pl.DataFrame:
    rows = []
    for family, variant in PRIMARY:
        episodes = load(f"exp01_{family}", "episodes.csv")
        if episodes is None:
            raise SystemExit(f"missing results for exp01_{family}")
        row = contrast(episodes, variant, 2000, 5, "evolution", BASELINE)
        row["family"] = family
        rows.append(row)
    adjusted = holm([rows[0]["p"], rows[1]["p"]])
    for i in range(len(rows)):
        rows[i]["p_holm"] = adjusted[i]
        # Holm-adjusted CI: the family-wise level for a test ranked r of m is 1 - alpha/(m - r).
        decision = "inconclusive"
        if adjusted[i] < 0.05 and rows[i]["diff"] > 0:
            decision = "supported"
        elif adjusted[i] < 0.05 and rows[i]["diff"] < 0:
            decision = "contradicted"
        rows[i]["decision"] = decision
    return pl.DataFrame(rows).select(["family", "variant", "D", "K", "a", "b", "diff", "lo", "hi", "p", "p_holm", "p_normal", "decision", "n_leaves", "n_clusters"])


def secondary_contrasts() -> pl.DataFrame:
    rows = []
    for family, name in FAMILY_DIRS:
        episodes = load(name, "episodes.csv")
        if episodes is None:
            continue
        methods = episodes["method"].unique().sort().to_list()
        for variant in episodes["variant"].unique().sort().to_list():
            for D in sorted(episodes["D"].unique().to_list()):
                for K in sorted(episodes["K"].unique().to_list()):
                    for baseline in BASELINES:
                        for method in methods:
                            if method == baseline or (baseline != BASELINE and method == BASELINE):
                                continue
                            if baseline == BASELINE and (family, variant) in PRIMARY and D == 2000 and K == 5 and method == "evolution":
                                continue  # the primary endpoint is reported separately
                            row = contrast(episodes, variant, D, K, method, baseline)
                            row["family"] = family
                            rows.append(row)
    df = pl.DataFrame(rows)
    adjusted = holm(df["p"].fill_nan(1.0).to_list())
    adjusted_normal = holm(df["p_normal"].fill_nan(1.0).to_list())
    return df.with_columns(pl.Series("p_holm", adjusted), pl.Series("p_holm_normal", adjusted_normal)).select(
        ["family", "variant", "D", "K", "a", "b", "diff", "lo", "hi", "se", "p", "p_holm", "p_normal", "p_holm_normal", "n_leaves", "n_clusters"]
    )


def shrinkage() -> pl.DataFrame:
    """Winner's curse: train vs val vs held-out test reward of the deployed top strings."""
    frames = []
    for family, name in FAMILY_DIRS:
        discovery = load(name, "discovery.csv")
        if discovery is None:
            continue
        top = discovery.filter((pl.col("rank") < 5) & (pl.col("n_train") > 0))
        frames.append(
            top.group_by(["variant", "method", "D"])
            .agg(
                pl.col("train_mean").mean().alias("train_mean"),
                pl.col("val_mean").mean().alias("val_mean"),
                pl.col("test_mean_raw").mean().alias("test_mean_raw"),
                pl.col("train_accept_rate").mean().alias("train_accept"),
                pl.col("val_accept_rate").mean().alias("val_accept"),
                pl.col("test_accept_rate").mean().alias("test_accept"),
                pl.len().alias("n_strings"),
            )
            .with_columns(pl.lit(family).alias("family"))
        )
    return pl.concat(frames, how="diagonal_relaxed").sort(["family", "variant", "method", "D"])


def plots() -> list[str]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    written = []
    for family, name in FAMILY_DIRS:
        summary = load(name, "summary.csv")
        if summary is None:
            continue
        for variant in summary["variant"].unique().sort().to_list():
            tag = family if variant == "base" else f"{family}_{variant.replace('=', '').replace('.', '')}"
            for methods, suffix in ((MAIN_METHODS, ""), (ABLATION_METHODS, "_ablations")):
                at_d = summary.filter((pl.col("variant") == variant) & (pl.col("D") == 2000) & pl.col("method").is_in(methods))
                if at_d.height == 0:
                    continue
                path = FIGURES / f"exp01_{tag}_reward_vs_K{suffix}.png"
                reward_vs_budget(at_d, x="K", group="method", order=methods, title=f"{family} [{variant}]: held-out score vs K (D=2000)", ylabel="episode score (sum over distinct answers)", out_path=path)
                written.append(str(path))
            at_k = summary.filter((pl.col("variant") == variant) & (pl.col("K") == 5) & pl.col("method").is_in(MAIN_METHODS))
            if at_k.height > 0:
                path = FIGURES / f"exp01_{tag}_reward_vs_D.png"
                reward_vs_budget(at_k, x="D", group="method", order=MAIN_METHODS, title=f"{family} [{variant}]: held-out score vs discovery budget (K=5)", ylabel="episode score", out_path=path)
                written.append(str(path))
    return written


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    primary = primary_endpoint()
    primary.write_csv(OUT / "exp01_primary_endpoint.csv")
    with pl.Config(tbl_cols=20, tbl_width_chars=200):
        print(primary)
    secondary = secondary_contrasts()
    secondary.write_csv(OUT / "exp01_secondary_contrasts.csv")
    shrink = shrinkage()
    shrink.write_csv(OUT / "exp01_shrinkage.csv")
    written = plots()
    print(f"wrote {len(secondary)} secondary contrasts, {shrink.height} shrinkage rows, {len(written)} figures")


if __name__ == "__main__":
    main()
