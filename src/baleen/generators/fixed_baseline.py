"""The labeled fixed known-string baseline (spec section 7.1, baseline 4).

``bonos``/``sonos``/``ronos`` are the motivating strings from the real game. They exist ONLY
here, as an explicitly labeled baseline with origin ``fixed_baseline``. This module may be
imported only by ``plugins.py`` and ``evaluation/`` (enforced by ``tests/test_firewall.py``),
so no discovery method can be seeded from these strings.
"""

from __future__ import annotations

import numpy as np

from baleen.core.access import DiscoveryAccess
from baleen.core.interfaces import DiscoveryMethod, Generator
from baleen.core.registry import DISCOVERY, GENERATORS
from baleen.core.types import Candidate, DiscoveryResult
from baleen.generators.candidate import make_candidate
from baleen.generators.loop import unqueried_pool

FIXED_KNOWN_STRINGS: tuple[str, ...] = ("bonos", "sonos", "ronos")
FIXED_ORIGIN = "fixed_baseline"


def fixed_candidates() -> list[Candidate]:
    out = []
    for s in FIXED_KNOWN_STRINGS:
        out.append(make_candidate(s, FIXED_ORIGIN))
    return out


@GENERATORS.register("fixed_known")
class FixedKnownGenerator(Generator):
    """Proposes the three known strings, in fixed order; never more than three."""

    name = "fixed_known"

    def propose(self, n: int, rng: np.random.Generator) -> list[Candidate]:
        cands = fixed_candidates()
        return cands[: max(0, min(n, len(cands)))]


@DISCOVERY.register("fixed_known")
class FixedKnownDiscovery(DiscoveryMethod):
    """A pool of exactly the three known strings. Makes zero queries."""

    name = "fixed_known"

    def run(self, access: DiscoveryAccess, budget: int, rng: np.random.Generator) -> DiscoveryResult:
        return DiscoveryResult(pool=unqueried_pool(fixed_candidates()), evaluations=[], queries_used=0)
