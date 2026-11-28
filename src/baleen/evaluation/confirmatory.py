"""The pre-registered v2 confirmatory analysis (docs/preregistration_v2_draft.md).

It is written and tested BEFORE any confirmatory data exists, so that the registered analysis is
code. It reads only an episodes frame: truth-table metrics computed by the runner.

**Contrasts.** A contrast is a weighted sum of arms. Each leaf (partition, env_id) averages
every arm's episode_score over its discovery seeds and questions. The positive- and
negative-weight parts are then built per leaf, and `cluster_level_test` /
`cluster_bootstrap_test` test (positive part) − (negative part):
- they pair at the leaf;
- they average per partition;
- the t-test and sign-flip run on the partition means, and the hierarchical bootstrap resamples
  partitions, then environments.

**Primary.**
- E_fs − random_freq at K = 5, D = 8000, two-sided, α = 0.05.
- supported: p < α and mean > 0
- contradicted: p < α and mean < 0
- otherwise inconclusive

**Guard.** The same contrast at K = 20. A significantly negative result must be reported as
K-dependence.

**Secondaries.** These are Holm-adjusted as one family, and never adjust the primary:
- the 2×2 initialization and surrogate main effects and their interaction (K = 5, D = 8000);
- the primary contrast at D = 2000;
- optionally, the primary contrast on extra families (e.g. f1_fuzzy).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import polars as pl

from baleen.evaluation.stats import cluster_bootstrap_test, cluster_level_test, holm

ALPHA = 0.05
PRIMARY_K = 5
GUARD_K = 20
PRIMARY_D = 8000
SECONDARY_D = 2000
LEAF = ("partition", "env_id")


@dataclass(frozen=True)
class Contrast:
    name: str
    weights: tuple[tuple[str, float], ...]

    def arms(self) -> list[str]:
        out = []
        for arm, _weight in self.weights:
            out.append(arm)
        return out


PRIMARY = Contrast("E_fs - random_freq", (("E_fs", 1.0), ("random_freq", -1.0)))
INIT_MAIN = Contrast("init main effect", (("E_fu", 0.5), ("E_fs", 0.5), ("E_uu", -0.5), ("E_us", -0.5)))
SURROGATE_MAIN = Contrast("surrogate main effect", (("E_us", 0.5), ("E_fs", 0.5), ("E_uu", -0.5), ("E_fu", -0.5)))
INTERACTION = Contrast("interaction", (("E_fs", 1.0), ("E_uu", 1.0), ("E_fu", -1.0), ("E_us", -1.0)))


@dataclass(frozen=True)
class ContrastResult:
    name: str
    K: int
    D: int
    mean: float
    t_p: float
    signflip_p: float
    boot_mean: float
    boot_lo: float
    boot_hi: float
    n_clusters: int
    n_positive: int


@dataclass(frozen=True)
class ConfirmatoryReport:
    primary: ContrastResult
    primary_decision: str
    guard: ContrastResult
    guard_triggered: bool
    secondary: list[tuple[ContrastResult, float]]  # (result, Holm-adjusted t p)


def decide(result: ContrastResult, alpha: float = ALPHA) -> str:
    """The pre-registered decision rule on the two-sided t-test p-value."""
    if math.isnan(result.t_p) or result.t_p >= alpha:
        return "inconclusive"
    if result.mean > 0:
        return "supported"
    if result.mean < 0:
        return "contradicted"
    return "inconclusive"


def contrast_leaves(df: pl.DataFrame, contrast: Contrast, *, K: int, D: int) -> pl.DataFrame:
    """One row per (leaf, part), where part "pos" or "neg" is the weighted arm mean of that sign.

    Raises ValueError if any leaf lacks an arm, so an incomplete run is never silently analysed.
    """
    arms = contrast.arms()
    subset = df.filter((pl.col("K") == K) & (pl.col("D") == D) & pl.col("method").is_in(arms))
    if subset.height == 0:
        raise ValueError(f"no episodes for {contrast.name} at K={K}, D={D}")
    # Fix the summation order (sort by keys AND value) so the result is invariant to row order.
    ordered = subset.select([*LEAF, "method", "episode_score"]).sort([*LEAF, "method", "episode_score"])
    means = ordered.group_by([*LEAF, "method"], maintain_order=True).agg(pl.col("episode_score").mean()).sort([*LEAF, "method"])
    wide = means.pivot(on="method", index=list(LEAF), values="episode_score").sort(list(LEAF))
    for arm in arms:
        if arm not in wide.columns:
            raise ValueError(f"incomplete run: arm {arm} is missing at K={K}, D={D}")
        if wide[arm].null_count() > 0:
            raise ValueError(f"incomplete run: arm {arm} is missing in {wide[arm].null_count()} leaves at K={K}, D={D}")
    pos = pl.lit(0.0)
    neg = pl.lit(0.0)
    for arm, weight in contrast.weights:
        if weight > 0:
            pos = pos + pl.col(arm) * weight
        else:
            neg = neg + pl.col(arm) * (-weight)
    parts = wide.select([*LEAF, pos.alias("pos"), neg.alias("neg")])
    long = parts.unpivot(index=list(LEAF), on=["pos", "neg"], variable_name="method", value_name="episode_score")
    return long.sort([*LEAF, "method"])


def evaluate_contrast(df: pl.DataFrame, contrast: Contrast, *, K: int, D: int, seed: int, n_boot: int) -> ContrastResult:
    leaves = contrast_leaves(df, contrast, K=K, D=D)
    test = cluster_level_test(leaves, "episode_score", "pos", "neg", clusters=LEAF, seed=seed)
    boot = cluster_bootstrap_test(leaves, "episode_score", "pos", "neg", clusters=LEAF, n=n_boot, seed=seed)
    return ContrastResult(
        name=contrast.name,
        K=K,
        D=D,
        mean=test.mean,
        t_p=test.t_p,
        signflip_p=test.signflip_p,
        boot_mean=boot.mean,
        boot_lo=boot.lo,
        boot_hi=boot.hi,
        n_clusters=test.n_clusters,
        n_positive=test.n_positive,
    )


def analyze(df: pl.DataFrame, *, seed: int, n_boot: int = 10_000, extra_families: dict[str, pl.DataFrame] | None = None) -> ConfirmatoryReport:
    """The full pre-registered analysis of one primary-family run (plus optional extra families)."""
    primary = evaluate_contrast(df, PRIMARY, K=PRIMARY_K, D=PRIMARY_D, seed=seed, n_boot=n_boot)
    guard = evaluate_contrast(df, PRIMARY, K=GUARD_K, D=PRIMARY_D, seed=seed, n_boot=n_boot)
    secondary_results = []
    for contrast in (INIT_MAIN, SURROGATE_MAIN, INTERACTION):
        secondary_results.append(evaluate_contrast(df, contrast, K=PRIMARY_K, D=PRIMARY_D, seed=seed, n_boot=n_boot))
    secondary_results.append(evaluate_contrast(df, PRIMARY, K=PRIMARY_K, D=SECONDARY_D, seed=seed, n_boot=n_boot))
    if extra_families is not None:
        for family in sorted(extra_families):
            result = evaluate_contrast(extra_families[family], PRIMARY, K=PRIMARY_K, D=PRIMARY_D, seed=seed, n_boot=n_boot)
            secondary_results.append(replace(result, name=f"{family}: {result.name}"))
    pvals = []
    for result in secondary_results:
        pvals.append(1.0 if math.isnan(result.t_p) else result.t_p)
    adjusted = holm(pvals)
    secondary = []
    for i, result in enumerate(secondary_results):
        secondary.append((result, adjusted[i]))
    guard_triggered = (not math.isnan(guard.t_p)) and guard.t_p < ALPHA and guard.mean < 0
    return ConfirmatoryReport(
        primary=primary,
        primary_decision=decide(primary),
        guard=guard,
        guard_triggered=guard_triggered,
        secondary=secondary,
    )
