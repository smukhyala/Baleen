"""``ucb`` (optimism) and ``thompson`` (posterior sampling) over the arm posterior."""

from __future__ import annotations

import numpy as np

from baleen.core.registry import POLICIES
from baleen.core.types import Context
from baleen.policies.base import best_available
from baleen.policies.posterior import PosteriorPolicy


@POLICIES.register("ucb")
class UCBPolicy(PosteriorPolicy):
    """Submit the available arm maximizing ``mean + beta * std`` (epistemic std)."""

    name = "ucb"

    def __init__(
        self,
        beta: float = 1.0,
        noise_std: float = 3.0,
        ridge: float = 4.0,
        prior_std_floor: float = 0.5,
        empirical_scale: float = 3.0,
        online: bool = True,
        per_arm_tau: float = 2.0,
        empirical_mean: str = "raw",
    ) -> None:
        super().__init__(
            noise_std, ridge, prior_std_floor, empirical_scale, online, per_arm_tau, empirical_mean=empirical_mean
        )
        if beta < 0.0:
            raise ValueError("beta must be non-negative")
        self.beta = float(beta)

    def _choose(self) -> int:
        posterior = self._require_posterior()
        scores = posterior.mean() + self.beta * posterior.std()
        return best_available(scores, self._require_arms().available)


@POLICIES.register("thompson")
class ThompsonPolicy(PosteriorPolicy):
    """Submit the argmax of one posterior draw per selection.

    Each draw samples residual weights ``w ~ N(m, S)``. If the model exposes ``members``
    (an ensemble), it also samples one member uniformly and uses that member's ``expected``
    as the base, with only ``prior_std_floor`` of extra per-arm noise (the member spread
    already represents ``expected_std``). Otherwise the base is the prior mean with the full
    prior std as per-arm noise.
    """

    name = "thompson"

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
        super().__init__(
            noise_std, ridge, prior_std_floor, empirical_scale, online, per_arm_tau, empirical_mean=empirical_mean
        )
        self.member_expected: np.ndarray | None = None

    def begin_question(self, context: Context, budget: int) -> None:
        super().begin_question(context, budget)
        self.member_expected = None
        arms = self._require_arms()
        if self.model is None or len(arms) == 0:
            return
        members = getattr(self.model, "members", None)
        if not members:
            return
        prior_mean = self._require_posterior().prior_mean
        rows = []
        for member in members:
            row = np.asarray(member.predict(arms.strings, context).expected, dtype=np.float64)
            rows.append(np.where(np.isfinite(row), row, prior_mean))  # never sample NaN
        self.member_expected = np.vstack(rows)

    def _choose(self) -> int:
        rng = self._require_rng()
        posterior = self._require_posterior()
        arms = self._require_arms()
        if self.member_expected is not None:
            member = int(rng.integers(0, self.member_expected.shape[0]))
            floor = np.full(len(arms), self.prior_std_floor)
            draw = posterior.sample(rng, base_mean=self.member_expected[member], base_std=floor)
        else:
            draw = posterior.sample(rng)
        return best_available(draw, arms.available)
