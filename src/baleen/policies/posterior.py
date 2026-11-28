"""Per-question arm posteriors with an online residual model shared across one deployment run.

Model of the credited reward of arm ``a`` in question ``q`` of one run::

    r(a, q) = mu0(a, q) + phi(a) . w + u_a + eps
    w ~ N(0, (noise_std^2 / ridge) I),   u_a ~ N(0, tau^2) iid per arm,   eps ~ N(0, noise_std^2)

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
- ``empirical_mean`` (no-model prior only): ``"raw"`` (default) uses each arm's own statistic as
  above. ``"pool_rank"`` keeps the multiset of those means but reassigns them in POOL order (arm
  ``i`` gets the ``i``-th largest), so the prior is non-increasing in the deployed static ranking
  (which can differ from the raw ``val_mean`` order, e.g. after near-duplicate diversification)
  while keeping the validation reward scale. Each arm keeps its own prior std. Frozen greedy
  (``online = False``) then submits exactly the ``fixed_ranking`` order.
- ``w`` is a Bayesian linear regression on residuals ``(observed reward - mu0)`` over
  low-dimensional arm features ``phi`` (bias, length one-hot, hashed suffixes of length 1-2;
  64 dims, unit-normalized). It is shared by all questions of one run, updated by rank-1
  precision updates, and reset at ``begin_run``. It learns how this environment deviates from
  the prior (e.g. "length-5 strings ending in -os do better here than predicted").
- ``u_a`` (``per_arm_tau = tau``; 0 disables it) is a per-arm residual shared by every
  question of the run: the hidden matcher is shared, so a string that scored on earlier
  questions is direct evidence for that same arm later. It resets at ``begin_run``.

The joint posterior over ``(w, u)`` is computed EXACTLY (it equals the augmented regression
on ``[phi(a), onehot(a)]``) without a 576-dim matrix, by integrating out the independent
``u_a``. With ``n_a`` observations of arm ``a`` and residual sum ``Y_a``:

- ``w`` has a 64-dim Gaussian posterior: each arm contributes one aggregated observation
  ``Y_a / n_a`` with weight ``g_a = n_a / (sigma^2 + n_a tau^2)``. Precision
  ``ridge/sigma^2 I + sum_a g_a phi_a phi_a'``; one new observation changes ``g_a`` by
  ``sigma^2 / (d_old d_new)`` with ``d = sigma^2 + n tau^2``, a rank-1 update.
- given ``w``, ``u_a ~ N(s_a (Y_a/n_a - phi_a . w), v_a)`` independently, with shrinkage
  ``s_a = n_a tau^2 / d_a`` and ``v_a = tau^2 sigma^2 / d_a``.

So for arm ``a``: ``mean = mu0 + (1 - s_a) phi_a . m + tau^2 Y_a / d_a`` and
``std = sqrt(sigma0^2 + (1 - s_a)^2 phi_a' S phi_a + v_a)``; an arm never tried in this run has
``s_a = 0``, ``v_a = tau^2``. ``std`` is epistemic only (no observation noise). Thompson draws
``w ~ N(m, S)`` and then each ``u_a`` from its conditional, which is an exact joint draw. With
``tau = 0`` every formula reduces to the shared-only model and the code takes the original
arithmetic path, so the ablation is bitwise identical to the pre-``per_arm_tau`` policies.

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


EMPIRICAL_MEANS: tuple[str, ...] = ("raw", "pool_rank")


def pool_rank_prior(mean: np.ndarray, std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reassign ``mean`` in pool order: arm ``i`` gets the ``i``-th largest value (ties stable).

    The result is non-increasing in pool order; ``std`` is returned unchanged (per arm).
    """
    mean_array = np.asarray(mean, dtype=np.float64)
    order = np.argsort(-mean_array, kind="stable")
    return mean_array[order].copy(), np.asarray(std, dtype=np.float64).copy()


class ArmPosterior:
    """Prior per (arm, question) plus a run-level Bayesian linear residual model."""

    def __init__(
        self,
        arm_features: np.ndarray,
        noise_std: float = 3.0,
        ridge: float = 4.0,
        per_arm_tau: float = 0.0,
    ) -> None:
        if noise_std <= 0.0 or ridge <= 0.0:
            raise ValueError("noise_std and ridge must be positive")
        if per_arm_tau < 0.0:
            raise ValueError("per_arm_tau must be non-negative")
        self.phi = np.asarray(arm_features, dtype=np.float64)
        if self.phi.ndim != 2:
            raise ValueError("arm_features must be a 2-d array")
        self.n_arms = self.phi.shape[0]
        self.dim = self.phi.shape[1]
        self.noise_var = float(noise_std) ** 2
        self.ridge = float(ridge)
        self.tau2 = float(per_arm_tau) ** 2
        self.reset()

    def reset(self) -> None:
        """Forget all residual observations (start of a deployment run)."""
        self.precision = (self.ridge / self.noise_var) * np.eye(self.dim)
        self.b = np.zeros(self.dim, dtype=np.float64)
        self.prior_mean = np.zeros(self.n_arms, dtype=np.float64)
        self.prior_std = np.zeros(self.n_arms, dtype=np.float64)
        self.arm_count = np.zeros(self.n_arms, dtype=np.float64)
        self.arm_residual_sum = np.zeros(self.n_arms, dtype=np.float64)
        self.n_updates = 0
        self._refresh()

    def _refresh(self) -> None:
        self._chol = cholesky(self.precision, lower=True)
        self.w_mean = cho_solve((self._chol, True), self.b)
        self.w_cov = cho_solve((self._chol, True), np.eye(self.dim))
        self._residual_var = np.sum((self.phi @ self.w_cov) * self.phi, axis=1)
        # per-arm term: shrinkage s_a, offset s_a * mean residual, conditional variance v_a
        denom = self.noise_var + self.arm_count * self.tau2
        self._shrink = self.arm_count * self.tau2 / denom
        self._arm_offset = self.tau2 * self.arm_residual_sum / denom
        self._arm_var = self.tau2 * self.noise_var / denom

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
        if self.tau2 == 0.0:
            self.precision += np.outer(x, x) / self.noise_var
            self.b += x * (residual / self.noise_var)
        else:
            n_old = self.arm_count[arm]
            y_old = self.arm_residual_sum[arm]
            d_old = self.noise_var + n_old * self.tau2
            d_new = self.noise_var + (n_old + 1.0) * self.tau2
            self.precision += np.outer(x, x) * (self.noise_var / (d_old * d_new))
            self.b += x * ((y_old + residual) / d_new - y_old / d_old)
        self.arm_count[arm] += 1.0
        self.arm_residual_sum[arm] += residual
        self.n_updates += 1
        self._refresh()

    def mean(self) -> np.ndarray:
        shared = self.phi @ self.w_mean
        if self.tau2 == 0.0:
            return self.prior_mean + shared
        return self.prior_mean + (1.0 - self._shrink) * shared + self._arm_offset

    def std(self) -> np.ndarray:
        if self.tau2 == 0.0:
            variance = self.prior_std**2 + self._residual_var
        else:
            keep = 1.0 - self._shrink
            variance = self.prior_std**2 + keep * keep * self._residual_var + self._arm_var
        return np.sqrt(np.maximum(variance, 0.0))

    def sample(
        self,
        rng: np.random.Generator,
        base_mean: np.ndarray | None = None,
        base_std: np.ndarray | None = None,
    ) -> np.ndarray:
        """One exact joint posterior draw of every arm's reward.

        ``w~ ~ N(m, S)``; then per arm ``base + (1 - s) phi . w~ + s * mean_residual`` plus
        independent noise with variance ``base_std^2 + v`` (the per-(arm, question) prior spread
        and the conditional per-arm residual).
        """
        mean = self.prior_mean if base_mean is None else np.asarray(base_mean, dtype=np.float64)
        spread = self.prior_std if base_std is None else np.asarray(base_std, dtype=np.float64)
        z_weights = rng.standard_normal(self.dim)
        # precision = L L^T, so w = m + L^{-T} z has covariance precision^{-1}
        w = self.w_mean + solve_triangular(self._chol.T, z_weights, lower=False)
        z_arms = rng.standard_normal(self.n_arms)
        if self.tau2 == 0.0:
            return mean + self.phi @ w + spread * z_arms
        noise = np.sqrt(spread**2 + self._arm_var)
        return mean + (1.0 - self._shrink) * (self.phi @ w) + self._arm_offset + noise * z_arms


class PosteriorPolicy(PoolPolicy):
    """Base for greedy / eps-greedy / UCB / Thompson: an ``ArmPosterior`` per run.

    Params (all YAML-able):

    - ``noise_std`` (3.0): observation noise of one credited reward, in reward points
    - ``ridge`` (4.0): residual prior precision; per-direction prior std is ``noise_std / sqrt(ridge)``
    - ``prior_std_floor`` (0.5): added in quadrature to the model's ``expected_std``
    - ``empirical_scale`` (3.0): spread of the no-model empirical prior at n = 0
    - ``online`` (True): ``False`` freezes the residual model (prior-only ranking ablation)
    - ``per_arm_tau`` (2.0): prior std of the per-arm residual ``u_a``; 0 disables it (ablation)
    - ``empirical_mean`` (``"raw"``): no-model prior means, ``"raw"`` or ``"pool_rank"`` (see module doc)
    """

    def __init__(
        self,
        noise_std: float = 3.0,
        ridge: float = 4.0,
        prior_std_floor: float = 0.5,
        empirical_scale: float = 3.0,
        online: bool = True,
        per_arm_tau: float = 2.0,
        empirical_mean: str = "raw",
    ) -> None:
        super().__init__()
        if prior_std_floor < 0.0 or empirical_scale < 0.0:
            raise ValueError("prior_std_floor and empirical_scale must be non-negative")
        if per_arm_tau < 0.0:
            raise ValueError("per_arm_tau must be non-negative")
        if empirical_mean not in EMPIRICAL_MEANS:
            raise ValueError(f"empirical_mean must be one of {EMPIRICAL_MEANS}, got {empirical_mean!r}")
        self.empirical_mean = str(empirical_mean)
        self.per_arm_tau = float(per_arm_tau)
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
        self.posterior = ArmPosterior(
            arm_features(arms.strings),
            noise_std=self.noise_std,
            ridge=self.ridge,
            per_arm_tau=self.per_arm_tau,
        )
        self._empirical = None
        if model is None:
            self._empirical = empirical_prior(arms.entries, self.prior_std_floor, self.empirical_scale)
            if self.empirical_mean == "pool_rank":
                self._empirical = pool_rank_prior(self._empirical[0], self._empirical[1])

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
