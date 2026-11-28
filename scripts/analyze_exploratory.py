"""Exploratory post-hoc analyses: Exp-5 (H5 sysid dedup), Exp-1b (frequency-prior evolution), Exp-2b.

Each analysis writes a CSV of paired contrasts (hierarchical cluster bootstrap over
(partition, test env), Holm within each experiment, cluster-level t-test p (df = clusters - 1)
as in analyze_exp01.py) and a markdown summary that make_report.py includes
verbatim. These experiments were designed AFTER seeing Exp-1/Exp-2 results and are labeled
exploratory throughout.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation (review R2-N5)

import math  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

from baleen.core.seeding import derive_seed  # noqa: E402
from baleen.evaluation.stats import (  # noqa: E402
    cluster_bootstrap_mean,
    cluster_bootstrap_test,
    cluster_level_test,
    holm,
)

RESULTS = Path("results")
ANALYSIS = RESULTS / "analysis"
N_BOOT = 2000
SEED = 20261127


def load(name: str) -> pl.DataFrame | None:
    path = RESULTS / name / "episodes.csv"
    if not path.exists():
        return None
    return pl.read_csv(path, infer_schema_length=20000)


def contrast(df: pl.DataFrame, a: str, b: str, group_col: str) -> dict:
    """Hierarchical bootstrap CI plus calibrated cluster-level tests (t and sign-flip)."""
    seed = derive_seed(SEED, "exploratory", a, b, df.height) % (2**32)
    result = cluster_bootstrap_test(df, "episode_score", a, b, group_col=group_col, n=N_BOOT, seed=seed)
    cluster = cluster_level_test(df, "episode_score", a, b, group_col=group_col, seed=seed)
    return {"diff": result.mean, "lo": result.lo, "hi": result.hi, "p_boot": result.p_value,
            "p_cluster_t": cluster.t_p, "p_signflip": cluster.signflip_p,
            "n_clusters": cluster.n_clusters, "n_clusters_pos": cluster.n_positive, "n_leaves": result.n_leaves}


def fmt(x: float, d: int = 2) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def pfmt(p: float) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "–"
    return "<1e-4" if p < 1e-4 else f"{p:.3g}"


def md_table(df: pl.DataFrame, cols: list[str], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in df.iter_rows(named=True):
        cells = []
        for c in cols:
            v = row[c]
            if c in ("p_holm", "p_cluster_t", "p_signflip", "p_boot"):
                cells.append(pfmt(v))
            elif isinstance(v, float):
                cells.append(fmt(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def with_ci(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.format("{} [{}, {}]", pl.col("diff").round(2), pl.col("lo").round(2), pl.col("hi").round(2)).alias("delta_ci")
    )


# ------------------------------------------------------------------------- Exp-5 (H5)
EXP5_CONTRASTS = [
    ("dedup", "fixed_ranking", "sysid dedup (no probes) vs fixed ranking"),
    ("dedup_eig3", "fixed_ranking", "sysid dedup + 3 EIG probes vs fixed ranking"),
    ("dedup_random3", "fixed_ranking", "sysid dedup + 3 random probes vs fixed ranking"),
    ("dedup_eig3", "dedup_random3", "EIG vs random probes (both with dedup)"),
    ("dedup_distance", "dedup", "distance-aware vs constant pi_new"),
    ("greedy_dedup", "greedy", "sysid dedup vs greedy base"),
    ("greedy_dedup_eig3", "greedy", "sysid dedup + 3 EIG probes vs greedy base"),
]


def exp5() -> None:
    rows = []
    means = []
    for family in ("f3_mixed", "f1_fuzzy", "f4_latent"):
        df = load(f"exp05_{family}")
        if df is None:
            continue
        for K in sorted(df["K"].unique().to_list()):
            sub = df.filter(pl.col("K") == K)
            for a, b, label in EXP5_CONTRASTS:
                rows.append({"family": family, "K": K, "a": a, "b": b, "question": label, **contrast(sub, a, b, "policy")})
            for policy in sub["policy"].unique().sort().to_list():
                m = cluster_bootstrap_mean(sub.filter(pl.col("policy") == policy), "episode_score", n=N_BOOT, seed=SEED)
                means.append({"family": family, "K": K, "policy": policy, "mean": m.mean, "lo": m.lo, "hi": m.hi, "n_envs": m.n_leaves})
    if not rows:
        return
    out = pl.DataFrame(rows)
    out = out.with_columns(pl.Series("p_holm", holm(out["p_cluster_t"].fill_nan(1.0).to_list())))
    out.write_csv(ANALYSIS / "exp05_contrasts.csv")
    mean_df = pl.DataFrame(means)
    mean_df.write_csv(ANALYSIS / "exp05_means.csv")
    # Headroom (review R2-N9): share of submissions that were repeats of an already-credited
    # answer (accepted submissions minus distinct answers), per family / K / policy.
    head_rows = []
    for family in ("f3_mixed", "f1_fuzzy", "f4_latent"):
        df = load(f"exp05_{family}")
        if df is None:
            continue
        df = df.with_columns((pl.col("acceptance_rate") * pl.col("n_submissions")).round(0).alias("_accepted"))
        agg = df.group_by(["K", "policy"]).agg(
            (pl.col("_accepted") - pl.col("n_distinct_answers")).sum().alias("repeats"),
            pl.col("n_submissions").sum().alias("submissions"),
        )
        for r in agg.sort(["K", "policy"]).iter_rows(named=True):
            head_rows.append({"family": family, "K": r["K"], "policy": r["policy"], "repeat_share": r["repeats"] / max(r["submissions"], 1), "submissions": r["submissions"]})
    headroom = pl.DataFrame(head_rows)
    headroom.write_csv(ANALYSIS / "exp05_headroom.csv")
    text = [
        "Design: equal K per question for every arm; evolution pool (D = 2000); f3_mixed (matcher drawn per env from H54) is the target family; "
        "f1_fuzzy (fixed matcher) and f4_latent (p_shared = 0.4) are included as additional settings. "
        "`sysid_dedup` skips pool strings that the matcher posterior predicts would autocorrect to an already-credited answer; "
        "probes are ordinary submissions spent once per run on diagnostic perturbations of the first accepted input. "
        "Holm across all Exp-5 contrasts (cluster-level t-test p; clusters = category partitions or worlds).\n",
        "**Contrasts (Δ episode score per question, [95% CI]).**\n",
        md_table(with_ci(out.sort(["family", "K"])), ["family", "K", "question", "delta_ci", "p_holm"], ["family", "K", "contrast", "Δ [95% CI]", "p (Holm)"]),
        "\n**Headroom: share of submissions that repeated an already-credited answer** (the most deduplication can recover).\n",
        md_table(
            headroom.filter(pl.col("policy").is_in(["fixed_ranking", "dedup", "greedy", "greedy_dedup"])).with_columns((pl.col("repeat_share") * 100).round(2).alias("repeat_pct")),
            ["family", "K", "policy", "repeat_pct"],
            ["family", "K", "policy", "repeats (% of submissions)"],
        ),
        "\nScope: Exp-5 covers well-specified (f3_mixed, f4) and fixed-matcher (f1) families only. It has **no misspecified family** "
        "(f3_misspec), where Exp-3 found the posterior overconfident; wrong skips there are H5's main untested risk.\n",
    ]
    (ANALYSIS / "exp05_h5_summary.md").write_text("\n".join(text) + "\n")


# ------------------------------------------------------------------------- Exp-1b
def exp1b() -> None:
    rows = []
    repro = []
    for family, exp1_name in (("f1_fuzzy", "exp01_f1_fuzzy"), ("f3_mixed", "exp01_f3_mixed"), ("f4_latent", "exp01_f4_latent")):
        df = load(f"exp01b_{family}")
        if df is None:
            continue
        old = load(exp1_name)
        for variant in df["variant"].unique().sort().to_list():
            for D in sorted(df["D"].unique().to_list()):
                for K in (1, 5, 20):
                    sub = df.filter((pl.col("variant") == variant) & (pl.col("D") == D) & (pl.col("K") == K))
                    for a, b in (("evolution_freqinit", "random_freq"), ("evolution_freqinit_surrogate", "random_freq"), ("evolution_freqinit", "evolution"), ("evolution_surrogate", "random_freq")):
                        rows.append({"family": family, "variant": variant, "D": D, "K": K, "a": a, "b": b, **contrast(sub, a, b, "method")})
            if old is not None:
                for method in ("random_uniform", "random_freq", "evolution", "evolution_surrogate"):
                    # env ids embed the variant INDEX (v1 vs v2 across configs); environments are
                    # keyed by the variant LABEL, so compare on the index-free id.
                    keys = ["partition", "env_key", "question_id", "D", "discovery_seed", "K"]
                    strip = pl.col("env_id").str.replace(r"^v\d+-", "").alias("env_key")
                    new_m = df.filter((pl.col("variant") == variant) & (pl.col("method") == method)).with_columns(strip).select([*keys, "episode_score"])
                    old_m = old.filter((pl.col("variant") == variant) & (pl.col("method") == method)).with_columns(strip).select([*keys, pl.col("episode_score").alias("old")])
                    joined = new_m.join(old_m, on=keys, how="inner")
                    mismatches = joined.filter(pl.col("episode_score") != pl.col("old")).height
                    repro.append({"family": family, "variant": variant, "method": method, "n_matched_rows": joined.height, "n_mismatches": mismatches})
    if not rows:
        return
    out = pl.DataFrame(rows)
    out = out.with_columns(pl.Series("p_holm", holm(out["p_cluster_t"].fill_nan(1.0).to_list())))
    out.write_csv(ANALYSIS / "exp01b_contrasts.csv")
    repro_df = pl.DataFrame(repro)
    repro_df.write_csv(ANALYSIS / "exp01b_reproduction_check.csv")
    focus = out.filter(pl.col("K") == 5)
    text = [
        "Question: does evolutionary search add value once it starts from the same frequency prior as the strongest baseline? "
        "`evolution_freqinit` seeds the initial population and immigrants from the English letter-frequency generator "
        "(mutations unchanged). Same seeds as Exp-1, so shared methods reproduce Exp-1 exactly (checked below). "
        "Holm across all Exp-1b contrasts (cluster-level t-test p).\n",
        "**Contrasts at K = 5 (Δ episode score per question, [95% CI]).**\n",
        md_table(with_ci(focus.sort(["family", "variant", "D", "a", "b"])), ["family", "variant", "D", "a", "b", "delta_ci", "p_holm"], ["family", "variant", "D", "a", "b", "Δ [95% CI]", "p (Holm)"]),
        "\n**Cross-config reproduction check** (episode scores of methods shared with Exp-1; 0 mismatches expected).\n",
        md_table(repro_df, ["family", "variant", "method", "n_matched_rows", "n_mismatches"], ["family", "variant", "method", "matched rows", "mismatches"]),
    ]
    (ANALYSIS / "exp01b_summary.md").write_text("\n".join(text) + "\n")


# ------------------------------------------------------------------------- Exp-2b
def exp2b() -> None:
    rows = []
    for family in ("f1_fuzzy", "f3_mixed", "f4_latent"):
        df = load(f"exp02b_{family}")
        old = load(f"exp02_{family}_main")
        if df is None:
            continue
        df = df.with_columns((pl.col("policy") + "@train+val").alias("arm"))
        frames = [df]
        if old is not None:
            frames.append(old.filter(pl.col("method") == "evolution").with_columns((pl.col("policy") + "@train").alias("arm")))
        both = pl.concat(frames, how="diagonal_relaxed")
        for K in sorted(df["K"].unique().to_list()):
            sub = both.filter(pl.col("K") == K)
            for a, b, label in (
                ("model_ranking@train+val", "fixed_ranking@train+val", "H3 (fair info): model ranking vs empirical ranking"),
                ("greedy@train+val", "fixed_ranking@train+val", "H4: greedy vs fixed ranking"),
                ("ucb@train+val", "fixed_ranking@train+val", "H4: UCB vs fixed ranking"),
                ("thompson@train+val", "fixed_ranking@train+val", "H4: Thompson vs fixed ranking"),
                ("model_ranking@train+val", "model_ranking@train", "model fit on train+val vs train only"),
            ):
                rows.append({"family": family, "K": K, "question": label, "a": a, "b": b, **contrast(sub, a, b, "arm")})
    if not rows:
        return
    out = pl.DataFrame(rows)
    out = out.with_columns(pl.Series("p_holm", holm(out["p_cluster_t"].fill_nan(1.0).to_list())))
    out.write_csv(ANALYSIS / "exp02b_contrasts.csv")
    text = [
        "Fairness fix for Exp-2: the reward model is fit on discovery (train) AND rerank (validation) evaluations "
        "(`reward_model_phases: [discovery, rerank]`), so model-based policies see the same validation information that "
        "`fixed_ranking` uses. Holm across all Exp-2b contrasts (cluster-level t-test p).\n",
        md_table(with_ci(out.sort(["family", "K"])), ["family", "K", "question", "delta_ci", "p_holm"], ["family", "K", "contrast", "Δ [95% CI]", "p (Holm)"]),
    ]
    (ANALYSIS / "exp02b_summary.md").write_text("\n".join(text) + "\n")


# ------------------------------------------------------------------------- Exp-6 (masked rewards)
def exp6() -> None:
    masked = load("exp06_masked_f1")
    full = load("exp01_f1_fuzzy")
    if masked is None or full is None:
        return
    keep = ["random_uniform", "random_freq", "evolution", "evolution_surrogate"]
    masked = masked.filter(pl.col("method").is_in(keep) & (pl.col("D") == 2000)).with_columns((pl.col("method") + "@masked").alias("arm"))
    full = full.filter(pl.col("method").is_in(keep) & (pl.col("D") == 2000)).with_columns((pl.col("method") + "@revealed").alias("arm"))
    both = pl.concat([masked, full], how="diagonal_relaxed")
    rows = []
    for K in (1, 5, 20):
        sub = both.filter(pl.col("K") == K)
        for method in keep:
            rows.append({"K": K, "question": f"{method}: masked vs revealed rewards", "a": f"{method}@masked", "b": f"{method}@revealed", **contrast(sub, f"{method}@masked", f"{method}@revealed", "arm")})
        for a in ("evolution", "evolution_surrogate", "random_freq"):
            rows.append({"K": K, "question": f"masked: {a} vs random_uniform", "a": f"{a}@masked", "b": "random_uniform@masked", **contrast(sub, f"{a}@masked", "random_uniform@masked", "arm")})
    out = pl.DataFrame(rows)
    out = out.with_columns(pl.Series("p_holm", holm(out["p_cluster_t"].fill_nan(1.0).to_list())))
    out.write_csv(ANALYSIS / "exp06_contrasts.csv")
    manifest = RESULTS / "exp06_masked_f1" / "manifest.json"
    errors = "–"
    if manifest.exists():
        import json

        errors = str(json.loads(manifest.read_text()).get("validation", {}).get("errors"))
    text = [
        "Purpose: exercise the masked-reward code paths in a real experiment (review m9). Same seeds and test instances as Exp-1 f1_fuzzy; "
        "each submission's reward is revealed with probability 0.5 during discovery AND test. Discovery fitness and the surrogate exclude "
        f"masked rewards (never impute 0); evaluation uses the truth table. Observation-log validation errors (incl. masked-but-imputed checks): {errors}. "
        "Holm across Exp-6 contrasts (cluster-level t-test p).\n",
        md_table(with_ci(out.sort(["K", "question"])), ["K", "question", "delta_ci", "p_holm"], ["K", "contrast", "Δ [95% CI]", "p (Holm)"]),
    ]
    (ANALYSIS / "exp06_summary.md").write_text("\n".join(text) + "\n")


def main() -> None:
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    exp5()
    exp1b()
    exp2b()
    exp6()
    for name in ("exp05_h5_summary.md", "exp01b_summary.md", "exp02b_summary.md", "exp06_summary.md"):
        path = ANALYSIS / name
        print(f"{name}: {'written' if path.exists() else 'skipped (no results yet)'}")


if __name__ == "__main__":
    main()
