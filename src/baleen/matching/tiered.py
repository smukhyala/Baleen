"""Length-tiered absolute edit allowance: a matcher hypothesis from third-party hand probes.

**Source.** parv bhadra, "Reverse-engineering Krillion's Autocorrect" (2026-11-27,
https://parv.bearblog.dev/krillion/). The author typed about 60 guesses by hand into the real
game. The rule below reproduces every observation the post reports
(``tests/matching/test_tiered.py``).

**Status.** This is a hypothesis (spec §2.5), not the game's implementation, and it sits outside
the H54 grid. H54's thresholds are fractions of length (strict allows ``floor(n / 3)`` edits), so
every H54 spec accepts "marl" for "Mark", which the game rejected.

**The rule.**

- **Normalize both sides:**
  1. lowercase;
  2. drop one leading "the";
  3. remove all whitespace;
  4. drop one trailing "s". ``drop_s`` chooses where: "both" sides, the "input" only, or "none".
- **Allowance:** 0 edits up to 4 characters, 1 for 5-7, 2 for 8 or more. The length is the typed
  string's after steps 1-3 but before the "s" is dropped. So a trailing "s" buys allowance and is
  then thrown away.
- **Metric:** Levenshtein, where a swap costs 2 (the post's "abjua" probe). OSA is a variant.
- **Whole answers and aliases only.** No partial or first-word matching.
- **Collisions:** the smallest edit cost wins. Ties go to the higher prior
  (``nearest_then_frequent``) or the lower prior (``nearest_then_infrequent``), then to the
  smaller key.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict
from rapidfuzz import process
from rapidfuzz.distance import OSA, Levenshtein

TieredMetric = Literal["levenshtein", "osa"]
DropS = Literal["both", "input", "none"]
TieredCollision = Literal["nearest_then_frequent", "nearest_then_infrequent"]

# (maximum typed length, allowed edits); longer strings get TOP_ALLOWANCE.
BANDS: tuple[tuple[int, int], ...] = ((4, 0), (7, 1))
TOP_ALLOWANCE = 2

_LEADING_THE = re.compile(r"^the(?:\s+|$)")
_WHITESPACE = re.compile(r"\s+")


def base_form(text: str) -> str:
    """Lowercase, drop one leading "the", and remove all whitespace."""
    lowered = text.lower().strip()
    stripped = _LEADING_THE.sub("", lowered, count=1)
    return _WHITESPACE.sub("", stripped)


def drop_trailing_s(text: str) -> str:
    if text.endswith("s"):
        return text[:-1]
    return text


def allowance(text: str) -> int:
    """Edits allowed for a typed string, from its length before the trailing "s" is dropped."""
    n = len(base_form(text))
    for max_n, edits in BANDS:
        if n <= max_n:
            return edits
    return TOP_ALLOWANCE


class TieredSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: TieredMetric = "levenshtein"
    drop_s: DropS = "both"
    collision: TieredCollision = "nearest_then_frequent"

    def label(self) -> str:
        return f"tiered/{self.metric}/drop_s={self.drop_s}/{self.collision}"

    def build(self) -> TieredMatcher:
        return TieredMatcher(self)


@dataclass(frozen=True, slots=True)
class TieredMatch:
    surface_index: int
    surface: str
    key: str
    raw: int


class TieredIndex:
    """Normalized surfaces for one ``TieredMatcher``. Build it with ``TieredMatcher.build_index``."""

    __slots__ = ("positions", "surfaces", "keys", "priors")

    def __init__(self, positions: list[int], surfaces: list[str], keys: list[str], priors: list[float]) -> None:
        self.positions = positions
        self.surfaces = surfaces
        self.keys = keys
        self.priors = priors

    @property
    def size(self) -> int:
        return len(self.surfaces)


class TieredMatcher:
    __slots__ = ("spec", "_scorer")

    def __init__(self, spec: TieredSpec) -> None:
        self.spec = spec
        if spec.metric == "osa":
            self._scorer = OSA.distance
        else:
            self._scorer = Levenshtein.distance

    def surface_key(self, text: str) -> str:
        base = base_form(text)
        if self.spec.drop_s == "both":
            return drop_trailing_s(base)
        return base

    def query_key(self, text: str) -> str:
        base = base_form(text)
        if self.spec.drop_s == "none":
            return base
        return drop_trailing_s(base)

    def build_index(self, surfaces: Sequence[str], keys: Sequence[str], priors: Sequence[float]) -> TieredIndex:
        """Normalize and drop blanks. Surfaces that normalize alike keep the highest prior, then
        the smallest key."""
        if len(surfaces) != len(keys) or len(surfaces) != len(priors):
            raise ValueError("surfaces, keys and priors must have equal length")
        chosen: dict[str, int] = {}
        for i, surface in enumerate(surfaces):
            normalized = self.surface_key(surface)
            if normalized == "":
                continue
            incumbent = chosen.get(normalized)
            if incumbent is None:
                chosen[normalized] = i
                continue
            challenger = (-float(priors[i]), keys[i], i)
            current = (-float(priors[incumbent]), keys[incumbent], incumbent)
            if challenger < current:
                chosen[normalized] = i
        positions: list[int] = []
        normalized_surfaces: list[str] = []
        index_keys: list[str] = []
        index_priors: list[float] = []
        for normalized, i in sorted(chosen.items(), key=lambda item: item[1]):
            positions.append(i)
            normalized_surfaces.append(normalized)
            index_keys.append(keys[i])
            index_priors.append(float(priors[i]))
        return TieredIndex(positions, normalized_surfaces, index_keys, index_priors)

    def match(self, text: str, index: TieredIndex) -> TieredMatch | None:
        """The winning surface for ``text``, or ``None`` when it is rejected."""
        query = self.query_key(text)
        if query == "" or index.size == 0:
            return None
        limit = allowance(text)
        costs = process.cdist([query], index.surfaces, scorer=self._scorer, processor=None,
                              score_cutoff=limit, dtype=np.int32, workers=1)[0]
        hits = np.nonzero(costs <= limit)[0]
        best_j = -1
        best_key: tuple[int, float, str] | None = None
        for j in hits:
            position = int(j)
            prior = index.priors[position]
            if self.spec.collision == "nearest_then_frequent":
                order = -prior
            else:
                order = prior
            key = (int(costs[position]), order, index.keys[position])
            if best_key is None or key < best_key:
                best_key = key
                best_j = position
        if best_key is None:
            return None
        return TieredMatch(surface_index=index.positions[best_j], surface=index.surfaces[best_j],
                           key=index.keys[best_j], raw=best_key[0])
