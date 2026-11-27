from __future__ import annotations

import numpy as np
import pytest

from baleen.core.types import PoolEntry
from baleen.policies.posterior import PHI_DIM, ArmPosterior, arm_features, empirical_prior
from fakes import make_pool, make_test_candidate


def test_arm_features_shape_norm_and_sharing():
    phi = arm_features(["bonos", "tonos", "bonok", "ab", "abcdefghijklmnopqrstu"])
    assert phi.shape == (5, PHI_DIM) == (5, 64)
    assert np.allclose(np.linalg.norm(phi, axis=1), 1.0)
    # same length and same last two characters -> identical features
    assert np.array_equal(phi[0], phi[1])
    assert not np.array_equal(phi[0], phi[2])
    assert np.array_equal(arm_features(["bonos"])[0], phi[0])


def test_empty_arm_features():
    assert arm_features([]).shape == (0, PHI_DIM)


def _posterior(strings: list[str], noise_std: float = 1.0, ridge: float = 1.0) -> ArmPosterior:
    post = ArmPosterior(arm_features(strings), noise_std=noise_std, ridge=ridge)
    post.set_prior(np.zeros(len(strings)), np.full(len(strings), 0.5))
    return post


def test_posterior_update_moves_toward_observed():
    strings = ["bonos", "tonos", "zzzzzzzzzzk"]
    post = _posterior(strings)
    mean_before = post.mean()
    std_before = post.std()
    post.update(0, 8.0)
    mean_after = post.mean()
    std_after = post.std()
    assert 0.0 < mean_after[0] < 8.0
    assert mean_after[1] == pytest.approx(mean_after[0])  # shares every feature
    assert mean_after[0] > mean_after[2] > mean_before[2] - 1e-12  # only the bias is shared
    assert std_after[0] < std_before[0]
    for _ in range(200):
        post.update(0, 8.0)
    assert post.mean()[0] == pytest.approx(8.0, abs=0.1)


def test_rejection_moves_mean_down():
    post = _posterior(["bonos", "tonos"])
    post.set_prior(np.array([4.0, 4.0]), np.array([0.5, 0.5]))
    post.update(0, 0.0)
    assert post.mean()[1] < 4.0


def test_rank_one_updates_match_closed_form_ridge():
    rng = np.random.default_rng(0)
    strings = []
    for i in range(30):
        strings.append("x" * (1 + i % 7) + chr(97 + i % 5) + chr(97 + i % 3))
    phi = arm_features(strings)
    prior = rng.normal(size=len(strings))
    post = ArmPosterior(phi, noise_std=2.0, ridge=3.0)
    post.set_prior(prior, np.zeros(len(strings)))
    arms = rng.integers(0, len(strings), size=40)
    rewards = rng.normal(loc=2.0, size=40)
    for arm, reward in zip(arms, rewards, strict=True):
        post.update(int(arm), float(reward))
    X = phi[arms]
    y = rewards - prior[arms]
    w = np.linalg.solve(X.T @ X + 3.0 * np.eye(PHI_DIM), X.T @ y)
    assert np.allclose(post.mean(), prior + phi @ w)
    cov = 4.0 * np.linalg.inv(X.T @ X + 3.0 * np.eye(PHI_DIM))
    assert np.allclose(post.std() ** 2, np.sum((phi @ cov) * phi, axis=1))


def test_prior_changes_per_question_but_residuals_persist():
    post = _posterior(["bonos", "tonos"])
    post.update(0, 6.0)
    learned = post.mean()[1]
    post.set_prior(np.array([1.0, 1.0]), np.array([0.5, 0.5]))
    assert post.mean()[1] == pytest.approx(1.0 + learned)


def test_reset_restores_prior_state():
    post = _posterior(["bonos", "tonos"])
    initial_std = post.std().copy()
    post.update(0, 6.0)
    post.reset()
    post.set_prior(np.zeros(2), np.full(2, 0.5))
    assert np.allclose(post.mean(), 0.0)
    assert np.allclose(post.std(), initial_std)
    assert post.n_updates == 0


def test_sample_is_deterministic_and_centered():
    post = _posterior(["bonos", "tonos", "ab"])
    post.update(0, 5.0)
    a = post.sample(np.random.default_rng(3))
    b = post.sample(np.random.default_rng(3))
    assert np.array_equal(a, b)
    rng = np.random.default_rng(4)
    draws = []
    for _ in range(4000):
        draws.append(post.sample(rng))
    stack = np.vstack(draws)
    assert np.allclose(stack.mean(axis=0), post.mean(), atol=0.08)
    assert np.allclose(stack.std(axis=0), post.std(), rtol=0.06)


def test_sample_with_explicit_base():
    post = _posterior(["bonos", "ab"])
    base = np.array([10.0, -10.0])
    draw = post.sample(np.random.default_rng(0), base_mean=base, base_std=np.zeros(2))
    assert draw[0] > draw[1]


def test_set_prior_validates_shape():
    post = _posterior(["bonos", "ab"])
    with pytest.raises(ValueError):
        post.set_prior(np.zeros(3), np.zeros(3))


def test_empirical_prior_prefers_val_and_shrinks_std_in_n():
    pool = [
        PoolEntry(make_test_candidate("a"), 10, 2.0, 0.5, 4, 3.0, 0.5, 3.0),
        PoolEntry(make_test_candidate("b"), 10, 2.0, 0.5, 0, None, None, 2.0),
        PoolEntry(make_test_candidate("c"), 100, 2.0, 0.5, 0, None, None, 2.0),
    ]
    mean, std = empirical_prior(pool, floor=0.5, scale=3.0)
    assert mean[0] == 3.0 and mean[1] == 2.0
    assert std[0] == pytest.approx(np.sqrt(0.25 + 9.0 / 5))
    assert std[1] == pytest.approx(np.sqrt(0.25 + 9.0 / 11))
    assert std[2] < std[1]
    fake_mean, fake_std = empirical_prior(make_pool(["x", "y"]), floor=0.5, scale=3.0)
    assert np.all(fake_mean == 0.0) and np.all(fake_std > 0.5)


def _nan_entry(s: str) -> PoolEntry:
    nan = float("nan")
    return PoolEntry(make_test_candidate(s), 0, nan, nan, 0, None, None, nan)


def test_empirical_prior_all_nan_pool_is_finite_and_wide():
    pool = [_nan_entry("bonos"), _nan_entry("sonos"), _nan_entry("ronos")]
    mean, std = empirical_prior(pool, floor=0.5, scale=3.0)
    assert np.all(mean == 0.0)
    assert np.allclose(std, np.sqrt(0.25 + 9.0))


def test_empirical_prior_nan_falls_back_to_defined_average():
    nan = float("nan")
    pool = [
        PoolEntry(make_test_candidate("a"), 4, 2.0, 0.5, 0, None, None, 2.0),
        PoolEntry(make_test_candidate("b"), 4, 6.0, 0.5, 2, nan, nan, 6.0),  # NaN val -> train
        _nan_entry("c"),
    ]
    mean, std = empirical_prior(pool, floor=0.5, scale=3.0)
    assert mean[0] == 2.0 and mean[1] == 6.0
    assert mean[2] == pytest.approx(4.0)
    assert std[2] == pytest.approx(np.sqrt(0.25 + 9.0))
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(std))


# ---------------------------------------------------------------- per-arm residual term


def _strings(n: int) -> list[str]:
    out = []
    for i in range(n):
        out.append("x" * (1 + i % 4) + chr(97 + i % 3) + chr(97 + i % 2))
    return out


def test_per_arm_term_matches_augmented_joint_regression():
    rng = np.random.default_rng(1)
    strings = _strings(12)  # many arms share features, so the arm term matters
    phi = arm_features(strings)
    n_arms = len(strings)
    noise_std, ridge, tau = 2.0, 3.0, 1.5
    prior_mean = rng.normal(size=n_arms)
    prior_std = np.abs(rng.normal(size=n_arms))
    post = ArmPosterior(phi, noise_std=noise_std, ridge=ridge, per_arm_tau=tau)
    post.set_prior(prior_mean, prior_std)
    arms = rng.integers(0, 5, size=25)  # repeated pulls of a few arms, never-tried arms remain
    rewards = rng.normal(loc=3.0, scale=2.0, size=25)
    for arm, reward in zip(arms, rewards, strict=True):
        post.update(int(arm), float(reward))

    # brute force: theta = [w, u] with features [phi(a), onehot(a)]
    augmented = np.hstack([phi, np.eye(n_arms)])
    prior_precision = np.diag(np.concatenate([np.full(PHI_DIM, ridge / noise_std**2), np.full(n_arms, 1 / tau**2)]))
    X = augmented[arms]
    y = rewards - prior_mean[arms]
    precision = prior_precision + X.T @ X / noise_std**2
    cov = np.linalg.inv(precision)
    theta = cov @ X.T @ y / noise_std**2
    expected_mean = prior_mean + augmented @ theta
    expected_var = prior_std**2 + np.sum((augmented @ cov) * augmented, axis=1)
    assert np.allclose(post.mean(), expected_mean)
    assert np.allclose(post.std() ** 2, expected_var)


def test_per_arm_term_separates_identical_arms():
    post = ArmPosterior(arm_features(["abcos", "xyzos"]), noise_std=3.0, ridge=4.0, per_arm_tau=2.0)
    post.set_prior(np.zeros(2), np.full(2, 0.5))
    initial_std = post.std().copy()
    assert np.allclose(initial_std, np.sqrt(0.25 + 9.0 / 4.0 + 4.0))  # never tried: v_a = tau^2
    post.update(0, 8.0)
    mean = post.mean()
    assert mean[0] > mean[1] > 0.0  # the tried arm gains more; the twin gains via shared w
    assert post.std()[0] < post.std()[1] < initial_std[1] + 1e-12
    shared_only = ArmPosterior(arm_features(["abcos", "xyzos"]), noise_std=3.0, ridge=4.0)
    shared_only.set_prior(np.zeros(2), np.full(2, 0.5))
    shared_only.update(0, 8.0)
    assert shared_only.mean()[0] == shared_only.mean()[1]


def test_per_arm_sample_moments_and_reset():
    post = ArmPosterior(arm_features(["bonos", "tonos", "ab"]), noise_std=1.0, ridge=1.0, per_arm_tau=1.5)
    post.set_prior(np.zeros(3), np.full(3, 0.3))
    post.update(0, 5.0)
    post.update(0, 4.0)
    rng = np.random.default_rng(9)
    draws = []
    for _ in range(6000):
        draws.append(post.sample(rng))
    stack = np.vstack(draws)
    assert np.allclose(stack.mean(axis=0), post.mean(), atol=0.08)
    assert np.allclose(stack.std(axis=0), post.std(), rtol=0.05)
    post.reset()
    post.set_prior(np.zeros(3), np.full(3, 0.3))
    assert np.all(post.arm_count == 0.0) and np.all(post.arm_residual_sum == 0.0)
    assert np.allclose(post.mean(), 0.0)


def test_per_arm_tau_validated():
    with pytest.raises(ValueError):
        ArmPosterior(arm_features(["a"]), per_arm_tau=-1.0)
