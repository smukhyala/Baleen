"""``random_pool``: a uniformly random not-yet-submitted pool string. Ignores model and feedback."""

from __future__ import annotations

from baleen.core.registry import POLICIES
from baleen.policies.base import PoolPolicy


@POLICIES.register("random_pool")
class RandomPoolPolicy(PoolPolicy):
    name = "random_pool"

    def _choose(self) -> int:
        candidates = self._require_arms().available_indices()
        pick = int(self._require_rng().integers(0, len(candidates)))
        return int(candidates[pick])
