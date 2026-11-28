"""Power analysis for the proposed confirmatory 2×2 test (exploratory inputs, burned split).

Candidate primary contrast: evolution(init = freq_weighted, surrogate = logreg) − random_freq,
static regime, D = 8000, K = 5. Effect size and between-cluster SD come from Exp-1b (post hoc,
burned split). We plan for HALF the observed effect, because selection inflates post-hoc
estimates, and for a 1.5× larger SD as a sensitivity case: session-1 partitions overlap in
categories, which can understate between-cluster variance.

The test is a two-sided one-sample t-test on cluster means (df = n − 1). Holm across two
primary families means α = 0.025 for the smaller p in the worst case; we use α = 0.025
throughout to be conservative.

Output: results/power/power_v2.csv and power_v2.md.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402
from scipy import stats  # noqa: E402

from baleen.evaluation.runner import default_repo_root, git_state  # noqa: E402

OUT = Path("results/power")
ALPHA = 0.025
TARGET = 0.80
A, B = "evolution_freqinit_surrogate", "random_freq"


def cluster_diffs(df: pl.DataFrame, variant: str) -> list[float]:
    sub = df.filter((pl.col("variant") == variant) & (pl.col("D") == 8000) & (pl.col("K") == 5) & pl.col("method").is_in([A, B]))
    leaves = sub.group_by(["partition", "env_id", "method"], maintain_order=True).agg(pl.col("episode_score").mean()).sort(["partition", "env_id", "method"])
    wide = leaves.pivot(on="method", index=["partition", "env_id"], values="episode_score").sort(["partition", "env_id"])
    per_cluster = wide.with_columns((pl.col(A) - pl.col(B)).alias("d")).group_by("partition", maintain_order=True).agg(pl.col("d").mean()).sort("partition")
    return per_cluster["d"].to_list()


def power(n: int, effect: float, sd: float) -> float:
    if n < 2 or sd <= 0:
        return float("nan")
    df = n - 1
    nc = effect / (sd / math.sqrt(n))
    t_crit = stats.t.ppf(1 - ALPHA / 2, df)
    return float(stats.nct.sf(t_crit, df, nc) + stats.nct.cdf(-t_crit, df, nc))


def required_n(effect: float, sd: float) -> int | None:
    for n in range(3, 501):
        if power(n, effect, sd) >= TARGET:
            return n
    return None


def pilot(path: str) -> None:
    """Re-estimate effect and between-cluster SD on the dev-only pilot's INDEPENDENT partitions."""
    df = pl.read_csv(path, infer_schema_length=20000)
    rows = []
    for K in (5, 20):
        sub = df.filter((pl.col("D") == 8000) & (pl.col("K") == K) & pl.col("method").is_in(["E_fs", "random_freq", "E_uu"]))
        leaves = sub.group_by(["partition", "env_id", "method"], maintain_order=True).agg(pl.col("episode_score").mean()).sort(["partition", "env_id", "method"])
        wide = leaves.pivot(on="method", index=["partition", "env_id"], values="episode_score").sort(["partition", "env_id"])
        for a, b in (("E_fs", "random_freq"), ("E_uu", "random_freq"), ("E_fs", "E_uu")):
            per = wide.with_columns((pl.col(a) - pl.col(b)).alias("d")).group_by("partition", maintain_order=True).agg(pl.col("d").mean()).sort("partition")
            diffs = per["d"].to_list()
            n_obs = len(diffs)
            mean = sum(diffs) / n_obs
            sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n_obs - 1))
            t = stats.ttest_1samp(diffs, 0.0)
            planning = abs(mean) / 2
            rows.append({
                "K": K,
                "contrast": f"{a} - {b}",
                "clusters": n_obs,
                "pilot_effect": mean,
                "pilot_t_p": float(t.pvalue),
                "between_cluster_sd": sd,
                "clusters_for_80pct_at_half_effect": required_n(planning, sd) if planning > 0 else None,
                "clusters_for_80pct_at_half_effect_sd_x1.5": required_n(planning, sd * 1.5) if planning > 0 else None,
            })
    out = pl.DataFrame(rows)
    out.write_csv(OUT / "power_v2_pilot.csv")
    with pl.Config(tbl_width_chars=200, tbl_cols=10):
        print(out)


def main() -> None:
    import sys

    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 2 and sys.argv[1] == "--pilot":
        pilot(sys.argv[2])
        return
    rows = []
    for family, path, variants in (
        ("f3_mixed", "results/exp01b_f3_mixed/episodes.csv", ["base"]),
        ("f1_fuzzy", "results/exp01b_f1_fuzzy/episodes.csv", ["base"]),
        ("f4_latent", "results/exp01b_f4_latent/episodes.csv", ["p_shared=0.0", "p_shared=0.4"]),
    ):
        df = pl.read_csv(path, infer_schema_length=20000)
        for variant in variants:
            diffs = cluster_diffs(df, variant)
            n_obs = len(diffs)
            mean = sum(diffs) / n_obs
            sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n_obs - 1))
            for label, eff, sd_used in (("observed", mean, sd), ("half_effect", mean / 2, sd), ("half_effect_sd_x1.5", mean / 2, sd * 1.5)):
                rows.append({
                    "family": family,
                    "variant": variant,
                    "scenario": label,
                    "clusters_observed": n_obs,
                    "effect": eff,
                    "between_cluster_sd": sd_used,
                    "power_at_20_clusters": power(20, eff, sd_used),
                    "power_at_30_clusters": power(30, eff, sd_used),
                    "clusters_for_80pct": required_n(eff, sd_used) if eff > 0 else None,
                })
    out = pl.DataFrame(rows)
    out.write_csv(OUT / "power_v2.csv")
    state = git_state(default_repo_root())
    (OUT / "power_v2.manifest.json").write_text(json.dumps({"script": "power_v2.py", "git_sha": state.sha, "dirty": state.dirty, "alpha": ALPHA, "target_power": TARGET, "contrast": f"{A} - {B}, D=8000, K=5"}, indent=2))
    lines = ["| family | variant | scenario | effect | between-cluster SD | power @20 | power @30 | clusters for 80% |", "|---|---|---|---|---|---|---|---|"]
    for r in out.iter_rows(named=True):
        lines.append(
            f"| {r['family']} | {r['variant']} | {r['scenario']} | {r['effect']:.3f} | {r['between_cluster_sd']:.3f} | {r['power_at_20_clusters']:.2f} | {r['power_at_30_clusters']:.2f} | {r['clusters_for_80pct'] if r['clusters_for_80pct'] is not None else '–'} |"
        )
    (OUT / "power_v2.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
