"""``fixed_ranking``: the static pool order, with no adaptation.

``DiscoveryResult.pool`` is sorted best-first by ``selection_score`` (the discovery method's
static ranking, typically by validation mean), so this submits the top-K pool strings in that
order to every question. It is the static-regime baseline for the adaptive policies.
"""

from __future__ import annotations

from baleen.core.registry import POLICIES
from baleen.policies.base import PoolPolicy


@POLICIES.register("fixed_ranking")
class FixedRankingPolicy(PoolPolicy):
    name = "fixed_ranking"

    def _choose(self) -> int:
        return int(self._require_arms().available_indices()[0])
