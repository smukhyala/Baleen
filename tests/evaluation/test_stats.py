"""Hierarchical cluster bootstrap and Holm correction."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from baleen.evaluation.stats import (
    cluster_bootstrap_diff,
    cluster_bootstrap_mean,
    cluster_bootstrap_test,
    holm,
)


def _paired_frame(rng: np.random.Generator, n_partitions: int, n_envs: int, true_diff: float) -> pl.DataFrame:
    rows = []
    for p in range(n_partitions):
        partition_effect = rng.normal(0.0, 0.4)
        for e in range(n_envs):
            env_effect = rng.normal(0.0, 0.6)
            base = rng.normal(5.0, 1.0)
            for _q in range(3):
                rows.append({"partition": p, "env_id": f"p{p}-e{e}", "method": "b", "score": base + rng.normal(0, 1)})
                rows.append(
                    {
                        "partition": p,
                        "env_id": f"p{p}-e{e}",
                        "method": "a",
                        "score": base + true_diff + partition_effect + env_effect + rng.normal(0, 1),
                    }
                )
    return pl.DataFrame(rows)


def test_bootstrap_ci_covers_known_mean():
    covered = 0
    widths = []
    n_sims = 40
    for sim in range(n_sims):
        frame = _paired_frame(np.random.default_rng(sim), n_partitions=10, n_envs=8, true_diff=1.0)
        mean, lo, hi = cluster_bootstrap_diff(frame, "score", "a", "b", n=400, seed=sim)
        assert lo <= mean <= hi
        widths.append(hi - lo)
        if lo <= 1.0 <= hi:
            covered += 1
    assert covered / n_sims >= 0.8
    # Not trivially wide: the estimator's sd here is ~0.14 (ideal 95% width ~0.56).
    assert float(np.mean(widths)) < 1.0


def test_bootstrap_resamples_clusters_not_rows():
    rows = []
    for p in range(3):
        for e in range(4):
            # Every environment has mean diff exactly 1, but rows vary wildly.
            for value in (-20.0, 22.0, 1.0):
                rows.append({"partition": p, "env_id": f"p{p}-e{e}", "method": "a", "score": value})
                rows.append({"partition": p, "env_id": f"p{p}-e{e}", "method": "b", "score": 0.0})
    frame = pl.DataFrame(rows)
    mean, lo, hi = cluster_bootstrap_diff(frame, "score", "a", "b", n=500, seed=0)
    assert mean == pytest.approx(1.0)
    assert lo == pytest.approx(1.0)
    assert hi == pytest.approx(1.0)


def test_row_duplication_within_cluster_does_not_change_result():
    frame = _paired_frame(np.random.default_rng(3), n_partitions=4, n_envs=5, true_diff=0.5)
    duplicated = pl.concat([frame, frame, frame, frame])
    first = cluster_bootstrap_diff(frame, "score", "a", "b", n=300, seed=1)
    second = cluster_bootstrap_diff(duplicated, "score", "a", "b", n=300, seed=1)
    assert first == pytest.approx(second)


def test_partition_level_resampling_widens_ci():
    rng = np.random.default_rng(0)
    rows = []
    for p in range(6):
        shift = 3.0 * rng.normal()
        for e in range(10):
            value = shift + 0.1 * rng.normal()
            rows.append({"partition": p, "env_id": f"p{p}-e{e}", "method": "a", "score": value})
            rows.append({"partition": p, "env_id": f"p{p}-e{e}", "method": "b", "score": 0.0})
    frame = pl.DataFrame(rows)
    _, lo_h, hi_h = cluster_bootstrap_diff(frame, "score", "a", "b", n=1000, seed=0)
    _, lo_f, hi_f = cluster_bootstrap_diff(frame, "score", "a", "b", n=1000, seed=0, clusters=("env_id",))
    assert (hi_h - lo_h) > 3.0 * (hi_f - lo_f)


def test_unpaired_environments_are_dropped():
    rows = [
        {"partition": 0, "env_id": "x", "method": "a", "score": 3.0},
        {"partition": 0, "env_id": "x", "method": "b", "score": 1.0},
        {"partition": 0, "env_id": "y", "method": "a", "score": 100.0},
    ]
    result = cluster_bootstrap_test(pl.DataFrame(rows), "score", "a", "b", n=100, seed=0)
    assert result.mean == 2.0
    assert result.n_leaves == 1


def test_bootstrap_deterministic_given_seed():
    frame = _paired_frame(np.random.default_rng(9), n_partitions=3, n_envs=4, true_diff=0.2)
    assert cluster_bootstrap_diff(frame, "score", "a", "b", n=200, seed=5) == cluster_bootstrap_diff(
        frame, "score", "a", "b", n=200, seed=5
    )


def test_bootstrap_p_value_small_for_large_effect():
    frame = _paired_frame(np.random.default_rng(1), n_partitions=8, n_envs=6, true_diff=5.0)
    result = cluster_bootstrap_test(frame, "score", "a", "b", n=999, seed=0)
    assert result.p_value <= 2.0 / 1000.0 + 1e-12


def test_cluster_bootstrap_mean_ignores_nan_rows():
    rows = [
        {"partition": 0, "env_id": "x", "score": 2.0},
        {"partition": 0, "env_id": "x", "score": float("nan")},
        {"partition": 1, "env_id": "y", "score": 4.0},
    ]
    result = cluster_bootstrap_mean(pl.DataFrame(rows), "score", n=200, seed=0)
    assert result.mean == 3.0
    assert 2.0 <= result.lo <= result.hi <= 4.0
    empty = cluster_bootstrap_mean(pl.DataFrame({"partition": [0], "env_id": ["x"], "score": [float("nan")]}), "score")
    assert math.isnan(empty.mean)
    assert empty.n_leaves == 0


def test_holm_known_values():
    adjusted = holm([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([]) == []


def test_cluster_level_test_matches_hand_computation():
    import math

    import polars as pl
    from scipy import stats as st

    from baleen.evaluation.stats import cluster_level_test

    rows = []
    diffs = {0: 1.0, 1: 2.0, 2: -0.5, 3: 1.5}
    for partition, d in diffs.items():
        for env in range(3):
            rows.append({"partition": partition, "env_id": f"e{env}", "method": "a", "score": 1.0 + d})
            rows.append({"partition": partition, "env_id": f"e{env}", "method": "b", "score": 1.0})
    result = cluster_level_test(pl.DataFrame(rows), "score", "a", "b")
    values = list(diffs.values())
    assert result.n_clusters == 4
    assert result.n_positive == 3
    assert math.isclose(result.mean, sum(values) / 4)
    assert math.isclose(result.t_p, st.ttest_1samp(values, 0.0).pvalue)
    # exact sign-flip: 16 sign patterns; |mean| >= 1.0 for those patterns
    assert 0.0 < result.signflip_p <= 1.0


def test_cluster_level_signflip_floor_with_six_clusters():
    import polars as pl

    from baleen.evaluation.stats import cluster_level_test

    rows = []
    for partition in range(6):
        rows.append({"partition": partition, "env_id": "e", "method": "a", "score": 2.0 + partition})
        rows.append({"partition": partition, "env_id": "e", "method": "b", "score": 1.0})
    result = cluster_level_test(pl.DataFrame(rows), "score", "a", "b")
    assert result.signflip_p == 2 / 64  # all positive: the most extreme of 64 patterns, two-sided


def test_cluster_tests_invariant_to_row_order():
    import numpy as np
    import polars as pl

    from baleen.evaluation.stats import cluster_bootstrap_test, cluster_level_test

    rng = np.random.default_rng(0)
    rows = []
    for partition in range(6):
        for env in range(7):
            for q in range(5):
                for method in ("a", "b"):
                    rows.append({"partition": partition, "env_id": f"e{env}", "q": q, "method": method, "score": float(rng.random() * 0.3 + (0.1 if method == "a" else 0.0))})
    df = pl.DataFrame(rows)
    shuffled = df.sample(fraction=1.0, shuffle=True, seed=7)
    a = cluster_level_test(df, "score", "a", "b")
    b = cluster_level_test(shuffled, "score", "a", "b")
    assert a == b
    assert cluster_bootstrap_test(df, "score", "a", "b", n=200, seed=1) == cluster_bootstrap_test(shuffled, "score", "a", "b", n=200, seed=1)
