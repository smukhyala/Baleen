"""Hierarchical cluster bootstrap (partition -> environment) and Holm correction.

Rows (questions, discovery seeds) within an environment are pseudo-replicates: they are
averaged into one leaf value per (partition, env_id) leaf before resampling. The bootstrap
then resamples partitions with replacement and, within each drawn partition, its leaves with
replacement. With a single cluster level the leaves are resampled directly.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import polars as pl
from scipy import stats

from baleen.core.seeding import make_rng


class BootstrapResult(NamedTuple):
    mean: float
    lo: float
    hi: float
    p_value: float
    n_leaves: int
    n_clusters: int


_EMPTY = BootstrapResult(math.nan, math.nan, math.nan, math.nan, 0, 0)


def _validate_clusters(clusters: Sequence[str]) -> None:
    if len(clusters) != 1 and len(clusters) != 2:
        raise ValueError("clusters must name one or two levels (top, leaf)")


def _leaf_frame(df: pl.DataFrame, metric: str, keys: list[str]) -> pl.DataFrame:
    clean = df.with_columns(pl.col(metric).cast(pl.Float64).fill_nan(None).alias(metric))
    # Sort first so each group's floating-point summation order is fixed (byte-stable outputs).
    ordered = clean.sort([*keys, metric], nulls_last=True, maintain_order=True)
    return ordered.group_by(keys, maintain_order=True).agg(pl.col(metric).mean().alias(metric)).filter(pl.col(metric).is_not_null())


def _groups(leaves: pl.DataFrame, value: str, clusters: Sequence[str]) -> list[np.ndarray]:
    if len(clusters) == 1:
        ordered = leaves.sort(list(clusters))
        return [ordered[value].to_numpy().astype(np.float64)]
    top = clusters[0]
    ordered = leaves.sort(list(clusters))
    groups: list[np.ndarray] = []
    for key in ordered[top].unique(maintain_order=True).to_list():
        members = ordered.filter(pl.col(top) == key)
        groups.append(members[value].to_numpy().astype(np.float64))
    return groups


def hierarchical_bootstrap(groups: Sequence[np.ndarray], n: int, rng: np.random.Generator, *, resample_top: bool) -> np.ndarray:
    """Bootstrap distribution of the pooled leaf mean. Vectorized over resamples."""
    n_groups = len(groups)
    if resample_top:
        picks = rng.integers(0, n_groups, size=(n, n_groups))
    else:
        picks = np.tile(np.arange(n_groups), (n, 1))
    sums = np.zeros((n, n_groups))
    counts = np.zeros((n, n_groups))
    for q in range(n_groups):
        mask = picks == q
        hits = int(mask.sum())
        if hits == 0:
            continue
        values = groups[q]
        size = len(values)
        index = rng.integers(0, size, size=(hits, size))
        sums[mask] = values[index].sum(axis=1)
        counts[mask] = size
    return sums.sum(axis=1) / counts.sum(axis=1)


def _summarize(groups: list[np.ndarray], n: int, seed: int, level: float, resample_top: bool) -> BootstrapResult:
    n_leaves = 0
    total = 0.0
    for group in groups:
        n_leaves += len(group)
        total += float(group.sum())
    if n_leaves == 0:
        return _EMPTY
    point = total / n_leaves
    rng = make_rng(seed, "cluster_bootstrap")
    boot = hierarchical_bootstrap(groups, n, rng, resample_top=resample_top)
    alpha = 1.0 - level
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    count_le = int((boot <= 0.0).sum())
    count_ge = int((boot >= 0.0).sum())
    p_value = min(1.0, 2.0 * (min(count_le, count_ge) + 1) / (n + 1))
    return BootstrapResult(point, lo, hi, p_value, n_leaves, len(groups))


def cluster_bootstrap_mean(
    df: pl.DataFrame,
    metric: str,
    *,
    clusters: Sequence[str] = ("partition", "env_id"),
    n: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> BootstrapResult:
    """CI for the mean of ``metric`` with leaves = unique ``clusters`` tuples."""
    _validate_clusters(clusters)
    leaves = _leaf_frame(df, metric, list(clusters))
    if leaves.height == 0:
        return _EMPTY
    return _summarize(_groups(leaves, metric, clusters), n, seed, level, len(clusters) == 2)


def cluster_bootstrap_test(
    df: pl.DataFrame,
    metric: str,
    a: str,
    b: str,
    *,
    group_col: str = "method",
    clusters: Sequence[str] = ("partition", "env_id"),
    n: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> BootstrapResult:
    """Paired difference mean(a) - mean(b) per leaf, then the hierarchical bootstrap.

    Leaves where either arm is missing are dropped. ``p_value`` is the two-sided bootstrap
    p-value for a zero difference.
    """
    _validate_clusters(clusters)
    keys = list(clusters)
    subset = df.filter(pl.col(group_col).is_in([a, b]))
    leaves = _leaf_frame(subset, metric, [*keys, group_col])
    left = leaves.filter(pl.col(group_col) == a).select([*keys, pl.col(metric).alias("_a")])
    right = leaves.filter(pl.col(group_col) == b).select([*keys, pl.col(metric).alias("_b")])
    paired = left.join(right, on=keys, how="inner").with_columns((pl.col("_a") - pl.col("_b")).alias("_diff"))
    if paired.height == 0:
        return _EMPTY
    return _summarize(_groups(paired, "_diff", clusters), n, seed, level, len(clusters) == 2)


def cluster_bootstrap_diff(
    df: pl.DataFrame,
    metric: str,
    a: str,
    b: str,
    *,
    group_col: str = "method",
    clusters: Sequence[str] = ("partition", "env_id"),
    n: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """``(mean, lo, hi)`` of the paired hierarchical bootstrap of mean(a) - mean(b)."""
    result = cluster_bootstrap_test(
        df, metric, a, b, group_col=group_col, clusters=clusters, n=n, seed=seed, level=level
    )
    return (result.mean, result.lo, result.hi)


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (pvals[i], i))
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * float(pvals[index]))
        if value < running:
            value = running
        running = value
        adjusted[index] = value
    return adjusted


class ClusterTestResult(NamedTuple):
    mean: float  # mean over top-level clusters of the per-cluster mean paired difference
    t_p: float  # two-sided one-sample t-test on cluster means (df = n_clusters - 1)
    signflip_p: float  # two-sided sign-flip permutation p on cluster means (exact when feasible)
    n_clusters: int
    n_positive: int


def cluster_level_test(
    df: pl.DataFrame,
    metric: str,
    a: str,
    b: str,
    *,
    group_col: str = "method",
    clusters: Sequence[str] = ("partition", "env_id"),
    max_exact: int = 16,
    n_random: int = 100_000,
    seed: int = 0,
) -> ClusterTestResult:
    """Cluster-level test for few top-level clusters (e.g. 6 category partitions).

    Both tests treat clusters as independent. Overlapping partitions (shared categories) violate
    this, which makes them optimistic too. Report them as robustness checks, not exact p-values.

    Leaves (all ``clusters`` columns) are averaged first, paired (a - b), then averaged within
    the TOP-level cluster (``clusters[0]``). The cluster means are tested with a one-sample
    t-test and with a sign-flip permutation test, exact for up to ``max_exact`` clusters.
    """
    _validate_clusters(clusters)
    keys = list(clusters)
    subset = df.filter(pl.col(group_col).is_in([a, b]))
    leaves = _leaf_frame(subset, metric, [*keys, group_col])
    left = leaves.filter(pl.col(group_col) == a).select([*keys, pl.col(metric).alias("_a")])
    right = leaves.filter(pl.col(group_col) == b).select([*keys, pl.col(metric).alias("_b")])
    paired = left.join(right, on=keys, how="inner").with_columns((pl.col("_a") - pl.col("_b")).alias("_diff"))
    if paired.height == 0:
        return ClusterTestResult(math.nan, math.nan, math.nan, 0, 0)
    paired = paired.sort(keys)  # join output order is not guaranteed; fix summation order
    top = paired.group_by(keys[0], maintain_order=True).agg(pl.col("_diff").mean()).sort(keys[0])
    values = top["_diff"].to_numpy().astype(np.float64)
    k = len(values)
    mean = float(values.mean())
    n_positive = int((values > 0).sum())
    if k < 2:
        return ClusterTestResult(mean, math.nan, math.nan, k, n_positive)
    sd = float(values.std(ddof=1))
    if sd == 0.0:
        t_p = 1.0 if mean == 0.0 else 0.0
    else:
        t_stat = mean / (sd / math.sqrt(k))
        t_p = float(2 * stats.t.sf(abs(t_stat), df=k - 1))
    observed = abs(mean)
    if k <= max_exact:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=k)))
        null = np.abs((signs * values).mean(axis=1))
        signflip_p = float((null >= observed - 1e-12).mean())
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice((-1.0, 1.0), size=(n_random, k))
        null = np.abs((signs * values).mean(axis=1))
        signflip_p = float((1 + (null >= observed - 1e-12).sum()) / (n_random + 1))
    return ClusterTestResult(mean, t_p, signflip_p, k, n_positive)
