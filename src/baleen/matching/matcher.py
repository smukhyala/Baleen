"""A composable matcher: normalizers + metric + length-dependent threshold + collision rule.

This is a pure library. It knows nothing about environments, answers, or rewards; it matches
an input string against a ``SurfaceIndex`` of labeled surfaces and returns its own
``MatchResult``. Environments convert that into ground truth; system identification uses the
same code to simulate hypotheses.

**Degenerate input.** An input that is empty or whitespace-only after normalization is
rejected by every matcher, as is one whose prepared key is blank (e.g. an empty metaphone
code). Surfaces that normalize to blank are dropped from the index.

**Collisions.** Several surfaces may normalize to the same string (``Chile``/``chile`` under
case folding, ``dogs``/``dog`` under plural rules, an alias equal to another canonical). The
index keeps exactly one entry per normalized surface: the highest prior, then the smallest key.
Among accepted surfaces the winner minimizes a collision key:

- ``nearest_then_frequent``: ``(raw cost, -prior, key)``
- ``frequency_weighted``: ``(raw cost - FREQUENCY_LAMBDA * prior, -prior, key)``

Both are total orders, so the outcome never depends on input order. Deduplication by canonical
id (an alias hit on an already-credited answer scores 0) is done by the access layer using the
key the environment assigns, which is the canonical id.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator

from baleen.matching.distances import Metric, MetricName, ThresholdLevel, get_metric
from baleen.matching.normalize import NormalizerName, canonical_order, make_normalizer

CollisionName = Literal["nearest_then_frequent", "frequency_weighted"]

# frequency_weighted: one Zipf unit of prior is worth 0.375 edits (a 1-edit gap is overcome by
# a ~2.7 Zipf-unit frequency advantage).
FREQUENCY_LAMBDA = 0.375
_ROUND = 9


class MatcherSpec(BaseModel):
    """A matching hypothesis or a hidden matcher. Normalizers are stored in canonical order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    normalizers: tuple[NormalizerName, ...] = ()
    metric: MetricName = "levenshtein"
    threshold: ThresholdLevel = "medium"
    collision: CollisionName = "nearest_then_frequent"

    @field_validator("normalizers")
    @classmethod
    def _canonical_normalizers(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError(f"duplicate normalizers in {value}")
        return canonical_order(value)

    def label(self) -> str:
        norm = "+".join(self.normalizers) if self.normalizers else "none"
        return f"{self.metric}/{norm}/{self.threshold}/{self.collision}"

    def build(self) -> Matcher:
        """The matcher this spec describes (``TieredSpec.build`` is the other implementation)."""
        return Matcher(self)


@dataclass(frozen=True, slots=True)
class MatchResult:
    """The matcher's decision for one input.

    ``surface_index`` is the position of the winning surface in the sequence passed to
    ``build_index``; ``surface`` is its normalized form; ``raw`` is the raw cost (edit units);
    ``distance`` the normalized cost in ``[0, 1]``; ``score`` the collision score (lower wins).
    """

    surface_index: int
    surface: str
    key: str
    raw: float
    distance: float
    score: float


class SurfaceIndex:
    """Labeled surfaces normalized and prepared for one matcher. Build via ``Matcher.build_index``."""

    __slots__ = ("positions", "surfaces", "prepared", "lengths", "keys", "priors")

    def __init__(
        self,
        positions: list[int],
        surfaces: list[str],
        prepared: list[str],
        keys: list[str],
        priors: list[float],
    ) -> None:
        self.positions = positions
        self.surfaces = surfaces
        self.prepared = prepared
        lengths = np.zeros(len(prepared), dtype=np.int64)
        for i, text in enumerate(prepared):
            lengths[i] = len(text)
        self.lengths = lengths
        self.keys = keys
        self.priors = priors

    @property
    def size(self) -> int:
        return len(self.surfaces)


class Matcher:
    """Applies one ``MatcherSpec``."""

    __slots__ = ("spec", "_normalize", "_metric", "_weighted")

    def __init__(self, spec: MatcherSpec) -> None:
        self.spec = spec
        self._normalize = make_normalizer(spec.normalizers)
        self._metric: Metric = get_metric(spec.metric)
        self._weighted = spec.collision == "frequency_weighted"

    def normalize(self, text: str) -> str:
        return self._normalize(text)

    def build_index(
        self,
        surfaces: Sequence[str],
        keys: Sequence[str],
        priors: Sequence[float],
    ) -> SurfaceIndex:
        """Normalize, drop blanks, and resolve normalized-surface collisions deterministically."""
        if len(surfaces) != len(keys) or len(surfaces) != len(priors):
            raise ValueError("surfaces, keys and priors must have equal length")
        chosen: dict[str, int] = {}
        normalized_of: dict[int, str] = {}
        for i, surface in enumerate(surfaces):
            normalized = self._normalize(surface)
            if normalized.strip() == "":
                continue
            prepared = self._metric.prepare(normalized)
            if prepared.strip() == "":
                continue
            normalized_of[i] = normalized
            incumbent = chosen.get(normalized)
            if incumbent is None:
                chosen[normalized] = i
                continue
            challenger_key = (-float(priors[i]), keys[i], i)
            incumbent_key = (-float(priors[incumbent]), keys[incumbent], incumbent)
            if challenger_key < incumbent_key:
                chosen[normalized] = i
        winners = sorted(chosen.values())
        positions: list[int] = []
        normalized_surfaces: list[str] = []
        prepared_surfaces: list[str] = []
        index_keys: list[str] = []
        index_priors: list[float] = []
        for i in winners:
            positions.append(i)
            normalized_surfaces.append(normalized_of[i])
            prepared_surfaces.append(self._metric.prepare(normalized_of[i]))
            index_keys.append(keys[i])
            index_priors.append(float(priors[i]))
        return SurfaceIndex(positions, normalized_surfaces, prepared_surfaces, index_keys, index_priors)

    def bound_ratio(self, text: str, result: MatchResult) -> float:
        """How much of the acceptance bound the match ``result`` of ``text`` used, in ``[0, 1]``.

        ``d / tau`` on the prepared strings that ``match`` compared (see ``Metric.bound_ratio``):
        0 for an exact match after normalization, 1 for a match exactly on the threshold.
        """
        query = self._metric.prepare(self._normalize(text))
        surface = self._metric.prepare(result.surface)
        return self._metric.bound_ratio(result.raw, query, surface, self.spec.threshold)

    def match(self, text: str, index: SurfaceIndex) -> MatchResult | None:
        """The winning surface for ``text``, or ``None`` when it is rejected."""
        normalized = self._normalize(text)
        if normalized.strip() == "":
            return None
        query = self._metric.prepare(normalized)
        if query.strip() == "" or index.size == 0:
            return None
        hits = self._metric.search(query, index.prepared, index.lengths, self.spec.threshold)
        best_j = -1
        best_raw = 0.0
        best_key: tuple[float, float, str] | None = None
        for j, raw in hits:
            prior = index.priors[j]
            if self._weighted:
                score = round(raw - FREQUENCY_LAMBDA * prior, _ROUND)
            else:
                score = round(raw, _ROUND)
            key = (score, -prior, index.keys[j])
            if best_key is None or key < best_key:
                best_key = key
                best_j = j
                best_raw = raw
        if best_key is None:
            return None
        return MatchResult(
            surface_index=index.positions[best_j],
            surface=index.surfaces[best_j],
            key=index.keys[best_j],
            raw=best_raw,
            distance=self._metric.normalized(best_raw, query, index.prepared[best_j]),
            score=best_key[0],
        )
