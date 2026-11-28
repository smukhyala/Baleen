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

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation (review R2-N5)

from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

from baleen.core.seeding import derive_seed  # noqa: E402
from baleen.evaluation.plots import reward_vs_budget  # noqa: E402
from baleen.evaluation.stats import cluster_bootstrap_test, cluster_level_test, holm  # noqa: E402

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


def contrast(
    episodes: pl.DataFrame,
    variant: str,
    D: int,
    K: int,
    a: str,
    b: str,
    metric: str = "episode_score",
    *,
    registered_seed: bool = False,
) -> dict:
    """Registered hierarchical bootstrap plus calibrated cluster-level tests (review M1/M2).

    The bootstrap p-value cannot resolve below ~0.001 and is anti-conservative with few
    top-level clusters (6 overlapping category partitions for natural families). We therefore
    also report a one-sample t-test and a sign-flip permutation test on the per-cluster mean
    paired differences; multiplicity control for exploratory contrasts uses the cluster t-test.
    """
    subset = episodes.filter(
        (pl.col("variant") == variant) & (pl.col("D") == D) & (pl.col("K") == K) & (pl.col("regime") == "static")
    )
    # Secondary contrasts use per-contrast seeds (review m10); the PRIMARY endpoint keeps the
    # exact registered bootstrap seed (20261127) from docs/hypotheses.md.
    seed = SEED if registered_seed else derive_seed(SEED, "exp01", variant, D, K, a, b) % (2**32)
    result = cluster_bootstrap_test(subset, metric, a, b, n=N_BOOT, seed=seed)
    cluster = cluster_level_test(subset, metric, a, b, seed=seed)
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
        "cluster_mean": cluster.mean,
        "p_cluster_t": cluster.t_p,
        "p_signflip": cluster.signflip_p,
        "n_clusters_pos": cluster.n_positive,
        "n_leaves": result.n_leaves,
        "n_clusters": result.n_clusters,
    }


def primary_endpoint() -> pl.DataFrame:
    rows = []
    for family, variant in PRIMARY:
        episodes = load(f"exp01_{family}", "episodes.csv")
        if episodes is None:
            raise SystemExit(f"missing results for exp01_{family}")
        row = contrast(episodes, variant, 2000, 5, "evolution", BASELINE, registered_seed=True)
        row["family"] = family
        rows.append(row)
    adjusted = holm([rows[0]["p"], rows[1]["p"]])
    adjusted_t = holm([rows[0]["p_cluster_t"], rows[1]["p_cluster_t"]])
    for i in range(len(rows)):
        rows[i]["p_holm"] = adjusted[i]
        rows[i]["p_holm_cluster_t"] = adjusted_t[i]
        decision = "inconclusive"  # the PRE-REGISTERED rule: bootstrap p, Holm over 2 families
        if adjusted[i] < 0.05 and rows[i]["diff"] > 0:
            decision = "supported"
        elif adjusted[i] < 0.05 and rows[i]["diff"] < 0:
            decision = "contradicted"
        rows[i]["decision"] = decision
    return pl.DataFrame(rows).select(
        ["family", "variant", "D", "K", "a", "b", "diff", "lo", "hi", "p", "p_holm", "decision",
         "p_cluster_t", "p_holm_cluster_t", "p_signflip", "n_clusters_pos", "n_leaves", "n_clusters"]
    )


def secondary_contrasts() -> pl.DataFrame:
    """Two Holm families (review M2): the REGISTERED one (every method vs random_uniform) and a
    POST-HOC one (vs random_freq, added after seeing Exp-1). fixed_known has only 3 strings, so
    its contrasts at K > 3 are not equal-budget and are excluded from both families (m4)."""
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
                            if method == "fixed_known" and K > 3:
                                continue
                            if baseline == BASELINE and (family, variant) in PRIMARY and D == 2000 and K == 5 and method == "evolution":
                                continue  # the primary endpoint is reported separately
                            row = contrast(episodes, variant, D, K, method, baseline)
                            row["family"] = family
                            row["holm_family"] = "registered" if baseline == BASELINE else "post_hoc"
                            rows.append(row)
    df = pl.DataFrame(rows)
    frames = []
    for holm_family in ("registered", "post_hoc"):
        part = df.filter(pl.col("holm_family") == holm_family)
        part = part.with_columns(
            pl.Series("p_holm", holm(part["p"].fill_nan(1.0).to_list())),
            pl.Series("p_holm_cluster_t", holm(part["p_cluster_t"].fill_nan(1.0).to_list())),
        )
        frames.append(part)
    return pl.concat(frames).select(
        ["holm_family", "family", "variant", "D", "K", "a", "b", "diff", "lo", "hi", "p", "p_holm",
         "cluster_mean", "p_cluster_t", "p_holm_cluster_t", "p_signflip", "n_clusters_pos", "n_leaves", "n_clusters"]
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
