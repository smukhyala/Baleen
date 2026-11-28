"""The pre-registered v2 analysis (docs/preregistration_v2_draft.md), tested on synthetic episodes."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from baleen.evaluation.confirmatory import (
    INTERACTION,
    PRIMARY,
    ContrastResult,
    analyze,
    decide,
    evaluate_contrast,
)

ARMS = ("random_freq", "E_uu", "E_us", "E_fu", "E_fs")


def _episodes(arm_offsets: dict[str, list[float]] | dict[str, float], *, partitions: int = 20, envs: int = 3, seeds: int = 2, questions: int = 4, noise: float = 0.3, seed: int = 0, budgets=(2000, 8000), ks=(5, 20)) -> pl.DataFrame:
    """Rows with a per-partition base score; each arm adds an offset (scalar, or one per partition)."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(partitions):
        base = 2.0 + float(rng.normal(0, 0.5))
        for D in budgets:
            for K in ks:
                for e in range(envs):
                    for s in range(seeds):
                        for q in range(questions):
                            shared = float(rng.normal(0, noise))
                            for arm in ARMS:
                                offset = arm_offsets.get(arm, 0.0)
                                if not isinstance(offset, float):
                                    offset = offset[p]
                                rows.append({
                                    "partition": p,
                                    "env_id": f"v0-p{p}-test-{e:03d}",
                                    "method": arm,
                                    "D": D,
                                    "K": K,
                                    "discovery_seed": s,
                                    "question_id": f"q{q}",
                                    "episode_score": base + shared + offset + float(rng.normal(0, noise)),
                                })
    return pl.DataFrame(rows)


def test_primary_supported_on_planted_positive_effect():
    df = _episodes({"E_fs": 0.5})
    report = analyze(df, seed=1, n_boot=500)
    assert abs(report.primary.mean - 0.5) < 0.1
    assert report.primary_decision == "supported"
    assert report.primary.n_clusters == 20
    assert report.primary.boot_lo < report.primary.mean < report.primary.boot_hi


def test_primary_contradicted_on_planted_negative_effect():
    df = _episodes({"E_fs": -0.5})
    assert analyze(df, seed=1, n_boot=500).primary_decision == "contradicted"


def test_exactly_symmetric_effects_are_inconclusive():
    offsets = []
    for p in range(20):
        offsets.append(0.4 if p % 2 == 0 else -0.4)
    df = _episodes({"E_fs": offsets}, noise=0.0)
    report = analyze(df, seed=1, n_boot=500)
    assert abs(report.primary.mean) < 1e-9
    assert report.primary_decision == "inconclusive"


def test_contrast_weights():
    df = _episodes({"E_uu": 1.0, "E_us": 2.0, "E_fu": 3.0, "E_fs": 5.0}, noise=0.0)
    report = analyze(df, seed=1, n_boot=200)
    by_name = {}
    for result, _p_holm in report.secondary:
        by_name[(result.name, result.D)] = result.mean
    assert math.isclose(by_name[("init main effect", 8000)], (3 + 5 - 1 - 2) / 2, abs_tol=1e-9)
    assert math.isclose(by_name[("surrogate main effect", 8000)], (2 + 5 - 1 - 3) / 2, abs_tol=1e-9)
    assert math.isclose(evaluate_contrast(df, INTERACTION, K=5, D=8000, seed=1, n_boot=200).mean, (5 - 3) - (2 - 1), abs_tol=1e-9)
    assert math.isclose(report.primary.mean, 5.0, abs_tol=1e-9)


def test_holm_is_applied_to_secondaries_only():
    df = _episodes({"E_fs": 0.3, "E_fu": 0.2})
    report = analyze(df, seed=1, n_boot=300)
    direct = evaluate_contrast(df, PRIMARY, K=5, D=8000, seed=1, n_boot=300)
    assert report.primary.t_p == direct.t_p
    assert len(report.secondary) == 4
    for result, p_holm in report.secondary:
        assert p_holm >= result.t_p


def test_guard_flags_a_significant_negative_k20_effect():
    df = _episodes({"E_fs": 0.5}, ks=(5,))
    flipped = _episodes({"E_fs": -0.5}, ks=(20,), seed=3)
    report = analyze(pl.concat([df, flipped]), seed=1, n_boot=300)
    assert report.primary_decision == "supported"
    assert report.guard_triggered


def test_missing_arm_in_a_leaf_raises():
    df = _episodes({"E_fs": 0.5})
    broken = df.filter(~((pl.col("partition") == 3) & (pl.col("env_id") == "v0-p3-test-001") & (pl.col("method") == "E_fs") & (pl.col("K") == 5) & (pl.col("D") == 8000)))
    with pytest.raises(ValueError, match="incomplete"):
        analyze(broken, seed=1, n_boot=100)


def test_decide_rules():
    def result(mean: float, p: float) -> ContrastResult:
        return ContrastResult("x", 5, 8000, mean, p, p, mean, mean - 1, mean + 1, 38, 20)

    assert decide(result(0.2, 0.01)) == "supported"
    assert decide(result(-0.2, 0.01)) == "contradicted"
    assert decide(result(0.2, 0.05)) == "inconclusive"
    assert decide(result(0.2, float("nan"))) == "inconclusive"


def test_analysis_is_deterministic():
    df = _episodes({"E_fs": 0.2})
    a = analyze(df, seed=7, n_boot=300)
    b = analyze(df.sample(fraction=1.0, shuffle=True, seed=11), seed=7, n_boot=300)
    assert a.primary == b.primary
    assert a.secondary == b.secondary


def test_extra_family_joins_the_secondary_holm_family():
    primary_df = _episodes({"E_fs": 0.3})
    f1 = _episodes({"E_fs": 0.4}, seed=5, budgets=(8000,)).filter(pl.col("method").is_in(["random_freq", "E_fs"]))
    report = analyze(primary_df, seed=1, n_boot=200, extra_families={"f1_fuzzy": f1})
    names = []
    for result, _p in report.secondary:
        names.append(result.name)
    assert len(report.secondary) == 5
    assert names[-1] == "f1_fuzzy: E_fs - random_freq"
    alone = analyze(primary_df, seed=1, n_boot=200)
    assert alone.primary == report.primary
    extra_result, extra_holm = report.secondary[-1]
    assert abs(extra_result.mean - 0.4) < 0.1 and extra_holm >= extra_result.t_p
