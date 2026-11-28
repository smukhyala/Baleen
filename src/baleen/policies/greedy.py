"""``greedy`` (posterior mean) and ``eps_greedy`` (uniform exploration with probability eps)."""

from __future__ import annotations

from baleen.core.registry import POLICIES
from baleen.policies.posterior import PosteriorPolicy


@POLICIES.register("greedy")
class GreedyPolicy(PosteriorPolicy):
    """Submit the available arm with the highest posterior mean (ties: pool order)."""

    name = "greedy"

    def _choose(self) -> int:
        return self._greedy_choice()


@POLICIES.register("eps_greedy")
class EpsGreedyPolicy(PosteriorPolicy):
    """With probability ``eps`` a uniformly random available arm, otherwise greedy.

    One uniform draw is consumed per selection whatever the outcome, so the rng stream does
    not depend on the posterior.
    """

    name = "eps_greedy"

    def __init__(
        self,
        eps: float = 0.1,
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
        if eps < 0.0 or eps > 1.0:
            raise ValueError("eps must be in [0, 1]")
        self.eps = float(eps)

    def _choose(self) -> int:
        rng = self._require_rng()
        explore = rng.random() < self.eps
        if explore:
            candidates = self._require_arms().available_indices()
            return int(candidates[int(rng.integers(0, len(candidates)))])
        return self._greedy_choice()
