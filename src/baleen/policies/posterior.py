"""Per-question arm posteriors with an online residual model shared across one deployment run.

Model of the credited reward of arm ``a`` in question ``q`` of one run::

    r(a, q) = mu0(a, q) + phi(a) . w + eps,   w ~ N(0, (noise_std^2 / ridge) I),   eps ~ N(0, noise_std^2)

- ``mu0`` / ``sigma0`` is the per-(arm, question) **prior**. With a reward model it is
  ``mean = model.predict(pool_strings, context).expected`` and
  ``std = sqrt(expected_std^2 + floor^2)``, computed once per question. Without a model it is
  the empirical pool prior: ``val_mean`` when defined, else ``train_mean``, with
  ``std = sqrt(floor^2 + scale^2 / (n + 1))`` shrinking in the matching sample size ``n``.
- **Undefined statistics.** ``None`` and NaN both mean "undefined" (discovery methods report
  ``train_mean = NaN`` for never-queried or fully masked strings). An arm with no defined mean
  gets the average of the defined arms' prior means (0.0 if none is defined) and the widest
  prior std ``sqrt(floor^2 + scale^2)`` (n = 0). Non-finite model predictions are filled the
  same way, so NaN never reaches the residual model or an argmax.
- ``w`` is a Bayesian linear regression on residuals ``(observed reward - mu0)`` over
  low-dimensional arm features ``phi`` (bias, length one-hot, hashed suffixes of length 1-2;
  64 dims, unit-normalized). It is shared by all questions of one run, updated by rank-1
  precision updates, and reset at ``begin_run``. It learns how this environment deviates from
  the prior (e.g. "length-5 strings ending in -os do better here than predicted").
- Posterior for an unsubmitted arm: ``mean = mu0 + phi . m`` and
  ``std = sqrt(sigma0^2 + phi' S phi)``. ``std`` is epistemic only (no observation noise).

Feedback handling (``PosteriorPolicy.observe``):

- masked rewards (``reward is None``) are skipped, never imputed;
- ``duplicate=True`` zeros are skipped: the string WAS accepted, but its answer was already
  credited in this question, so the 0 says nothing about string quality and must not
  penalize the arm;
- rejections (``accepted=False``, reward 0) DO update, toward 0;
- probe feedback and strings outside the pool are ignored.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular

from baleen.core.interfaces import RewardModel
from baleen.core.types import Context, Feedback, PoolEntry
from baleen.models.features import hashed_bucket
from baleen.policies.base import PoolPolicy, best_available

PHI_LENGTH_BUCKETS = 16
PHI_SUFFIX_BUCKETS = 47
PHI_DIM = 1 + PHI_LENGTH_BUCKETS + PHI_SUFFIX_BUCKETS


def arm_features(strings: Sequence[str]) -> np.ndarray:
    """Unit-norm phi(x): bias, length one-hot (16 buckets), hashed suffix-1/2 (47 buckets)."""
    phi = np.zeros((len(strings), PHI_DIM), dtype=np.float64)
    suffix_offset = 1 + PHI_LENGTH_BUCKETS
    for i, s in enumerate(strings):
        phi[i, 0] = 1.0
        phi[i, 1 + min(len(s), PHI_LENGTH_BUCKETS - 1)] = 1.0
        for k in (1, 2):
            if len(s) >= k:
                column = suffix_offset + hashed_bucket(f"phi_suffix{k}", s[-k:], PHI_SUFFIX_BUCKETS)
                phi[i, column] += 1.0
        phi[i] /= np.linalg.norm(phi[i])
    return phi


def is_defined(value: float | None) -> bool:
    """``None`` and non-finite values (NaN, inf) are undefined statistics."""
    return value is not None and bool(np.isfinite(value))


def fill_undefined(mean: np.ndarray, std: np.ndarray, wide_std: float) -> tuple[np.ndarray, np.ndarray]:
    """Replace non-finite prior means by the mean of the finite ones (0.0 if none) with ``wide_std``,
    and any non-finite std by ``wide_std``."""
    mean_out = np.asarray(mean, dtype=np.float64).copy()
    std_out = np.asarray(std, dtype=np.float64).copy()
    finite = np.isfinite(mean_out)
    fallback = 0.0
    if finite.any():
        fallback = float(mean_out[finite].mean())
    mean_out[~finite] = fallback
    std_out[~finite] = wide_std
    std_out[~np.isfinite(std_out)] = wide_std
    return mean_out, std_out


def empirical_prior(pool: Sequence[PoolEntry], floor: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Prior from pool statistics: ``val_mean`` if defined, else ``train_mean``; std shrinks in n.

    Arms with neither statistic defined get the defined arms' average mean and the n = 0 std.
    """
    mean = np.full(len(pool), np.nan, dtype=np.float64)
    std = np.zeros(len(pool), dtype=np.float64)
    for i, entry in enumerate(pool):
        n = 0
        if is_defined(entry.val_mean):
            mean[i] = float(entry.val_mean)
            n = entry.n_val
        elif is_defined(entry.train_mean):
            mean[i] = float(entry.train_mean)
            n = entry.n_train
        std[i] = np.sqrt(floor**2 + scale**2 / (max(n, 0) + 1))
    return fill_undefined(mean, std, float(np.sqrt(floor**2 + scale**2)))


class ArmPosterior:
    """Prior per (arm, question) plus a run-level Bayesian linear residual model."""

    def __init__(self, arm_features: np.ndarray, noise_std: float = 3.0, ridge: float = 4.0) -> None:
        if noise_std <= 0.0 or ridge <= 0.0:
            raise ValueError("noise_std and ridge must be positive")
        self.phi = np.asarray(arm_features, dtype=np.float64)
        if self.phi.ndim != 2:
            raise ValueError("arm_features must be a 2-d array")
        self.n_arms = self.phi.shape[0]
        self.dim = self.phi.shape[1]
        self.noise_var = float(noise_std) ** 2
        self.ridge = float(ridge)
        self.reset()

    def reset(self) -> None:
        """Forget all residual observations (start of a deployment run)."""
        self.precision = (self.ridge / self.noise_var) * np.eye(self.dim)
        self.b = np.zeros(self.dim, dtype=np.float64)
        self.prior_mean = np.zeros(self.n_arms, dtype=np.float64)
        self.prior_std = np.zeros(self.n_arms, dtype=np.float64)
        self.n_updates = 0
        self._refresh()

    def _refresh(self) -> None:
        self._chol = cholesky(self.precision, lower=True)
        self.w_mean = cho_solve((self._chol, True), self.b)
        self.w_cov = cho_solve((self._chol, True), np.eye(self.dim))
        self._residual_var = np.sum((self.phi @ self.w_cov) * self.phi, axis=1)

    def set_prior(self, mean: np.ndarray, std: np.ndarray) -> None:
        """Set the per-arm prior for the current question (residual state is kept)."""
        mean_array = np.asarray(mean, dtype=np.float64)
        std_array = np.asarray(std, dtype=np.float64)
        if mean_array.shape != (self.n_arms,) or std_array.shape != (self.n_arms,):
            raise ValueError(f"prior must have shape ({self.n_arms},)")
        self.prior_mean = mean_array.copy()
        self.prior_std = std_array.copy()

    def update(self, arm: int, reward: float) -> None:
        """Rank-1 precision update with the residual of one observed reward."""
        x = self.phi[arm]
        residual = float(reward) - float(self.prior_mean[arm])
        self.precision += np.outer(x, x) / self.noise_var
        self.b += x * (residual / self.noise_var)
        self.n_updates += 1
        self._refresh()

    def mean(self) -> np.ndarray:
        return self.prior_mean + self.phi @ self.w_mean

    def std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.prior_std**2 + self._residual_var, 0.0))

    def sample(
        self,
        rng: np.random.Generator,
        base_mean: np.ndarray | None = None,
        base_std: np.ndarray | None = None,
    ) -> np.ndarray:
        """One joint posterior draw: base + phi . w~ + base_std * z, with w~ ~ N(m, S)."""
        mean = self.prior_mean if base_mean is None else np.asarray(base_mean, dtype=np.float64)
        spread = self.prior_std if base_std is None else np.asarray(base_std, dtype=np.float64)
        z_weights = rng.standard_normal(self.dim)
        # precision = L L^T, so w = m + L^{-T} z has covariance precision^{-1}
        w = self.w_mean + solve_triangular(self._chol.T, z_weights, lower=False)
        z_arms = rng.standard_normal(self.n_arms)
        return mean + self.phi @ w + spread * z_arms


class PosteriorPolicy(PoolPolicy):
    """Base for greedy / eps-greedy / UCB / Thompson: an ``ArmPosterior`` per run.

    Params (all YAML-able):

    - ``noise_std`` (3.0): observation noise of one credited reward, in reward points
    - ``ridge`` (4.0): residual prior precision; per-direction prior std is ``noise_std / sqrt(ridge)``
    - ``prior_std_floor`` (0.5): added in quadrature to the model's ``expected_std``
    - ``empirical_scale`` (3.0): spread of the no-model empirical prior at n = 0
    - ``online`` (True): ``False`` freezes the residual model (prior-only ranking ablation)
    """

    def __init__(
        self,
        noise_std: float = 3.0,
        ridge: float = 4.0,
        prior_std_floor: float = 0.5,
        empirical_scale: float = 3.0,
        online: bool = True,
    ) -> None:
        super().__init__()
        if prior_std_floor < 0.0 or empirical_scale < 0.0:
            raise ValueError("prior_std_floor and empirical_scale must be non-negative")
        self.noise_std = float(noise_std)
        self.ridge = float(ridge)
        self.prior_std_floor = float(prior_std_floor)
        self.empirical_scale = float(empirical_scale)
        self.online = bool(online)
        self.posterior: ArmPosterior | None = None
        self._empirical: tuple[np.ndarray, np.ndarray] | None = None

    def begin_run(
        self,
        pool: Sequence[PoolEntry],
        model: RewardModel | None,
        rng: np.random.Generator,
    ) -> None:
        super().begin_run(pool, model, rng)
        arms = self._require_arms()
        self.posterior = ArmPosterior(arm_features(arms.strings), noise_std=self.noise_std, ridge=self.ridge)
        self._empirical = None
        if model is None:
            self._empirical = empirical_prior(arms.entries, self.prior_std_floor, self.empirical_scale)

    def begin_question(self, context: Context, budget: int) -> None:
        super().begin_question(context, budget)
        posterior = self._require_posterior()
        if self._empirical is not None:
            posterior.set_prior(self._empirical[0], self._empirical[1])
            return
        arms = self._require_arms()
        if self.model is None or len(arms) == 0:
            posterior.set_prior(np.zeros(len(arms)), np.zeros(len(arms)))
            return
        prediction = self.model.predict(arms.strings, context)
        mean = np.asarray(prediction.expected, dtype=np.float64)
        std = np.sqrt(np.asarray(prediction.expected_std, dtype=np.float64) ** 2 + self.prior_std_floor**2)
        wide = float(np.sqrt(self.prior_std_floor**2 + self.empirical_scale**2))
        filled_mean, filled_std = fill_undefined(mean, std, wide)
        posterior.set_prior(filled_mean, filled_std)

    def observe(self, feedback: Feedback) -> None:
        if not self.online:
            return
        arms = self._require_arms()
        arm = arms.index.get(feedback.input_string)
        if arm is None or feedback.kind != "submit":
            return
        if feedback.reward is None:
            return  # masked: never imputed
        if feedback.duplicate is True:
            return  # accepted, but the answer was already credited: no information on quality
        self._require_posterior().update(arm, float(feedback.reward))

    def _require_posterior(self) -> ArmPosterior:
        if self.posterior is None:
            raise RuntimeError(f"{self.name}: begin_run() must be called first")
        return self.posterior

    def _greedy_choice(self) -> int:
        arms = self._require_arms()
        return best_available(self._require_posterior().mean(), arms.available)
