"""Distance metrics, length-dependent acceptance thresholds, and the two-stage search.

Every metric exposes:

- ``prepare(text)``: the comparison key of a (normalized) string. Identity, except phonetic
  (metaphone code).
- ``cost(a, b)``: the exact raw cost between two prepared strings, in edit units.
- ``normalized(raw, a, b)``: the cost scaled to ``[0, 1]``.
- ``accepts(raw, a, b, level)``: the length-dependent threshold test. Empty or whitespace-only
  prepared strings are NEVER accepted, by any metric.
- ``search(q, choices, lengths, level)``: every accepted ``(choice_index, raw)``. Stage 1 is a
  vectorized rapidfuzz ``process.cdist`` against all choices with a per-choice bound; stage 2
  computes the exact cost only for the survivors (weighted metrics and partial). Each stage-1
  quantity is provably no larger than the exact cost (see each class), so no accepted choice
  is ever discarded. ``tests/matching/test_matcher.py`` checks equality with brute force.

Thresholds (calibrated on train-split environments so that uniform random a-z strings of
length 3-8 are accepted ~0.1% / ~2% / ~8% of the time by f1-style matchers):

- Edit metrics (levenshtein, osa, keyboard, prefix_weighted): with ``n = max(len(a), len(b))``,
  ``max cost = floor(n * num / den)`` with ``strict = 1/3``, ``medium = 1/2``, ``loose = 3/5``.
- partial: with ``n = len(shorter)``, the normalized distance ``1 - partial_ratio / 100`` must
  be 0 when ``n <= 3``, else ``<= 0.2 / 0.25 / 0.35``.
- phonetic: with ``n = max(len(code_a), len(code_b))``, bands of maximum code edits.

rapidfuzz behavior is pinned: ``processor=None`` everywhere (no implicit lowercasing or
punctuation stripping), default Levenshtein weights unless stated, explicit cutoffs, one worker.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Literal

import jellyfish
import numpy as np
from rapidfuzz import fuzz, process
from rapidfuzz.distance import OSA, Levenshtein

MetricName = Literal["levenshtein", "osa", "partial", "keyboard", "prefix_weighted", "phonetic"]
ThresholdLevel = Literal["strict", "medium", "loose"]

METRIC_NAMES: tuple[MetricName, ...] = (
    "levenshtein",
    "osa",
    "partial",
    "keyboard",
    "prefix_weighted",
    "phonetic",
)
THRESHOLD_LEVELS: tuple[ThresholdLevel, ...] = ("strict", "medium", "loose")

_INF = 10**9
_EPS = 1e-9

Bands = tuple[tuple[int, float], ...]

EDIT_FRACTIONS: dict[str, tuple[int, int]] = {
    "strict": (1, 3),
    "medium": (1, 2),
    "loose": (3, 5),
}
PARTIAL_TABLES: dict[str, Bands] = {
    "strict": ((3, 0.0), (_INF, 0.2)),
    "medium": ((3, 0.0), (_INF, 0.25)),
    "loose": ((3, 0.0), (_INF, 0.35)),
}
PHONETIC_TABLES: dict[str, Bands] = {
    "strict": ((_INF, 0.0),),
    "medium": ((3, 0.0), (_INF, 1.0)),
    "loose": ((2, 0.0), (4, 1.0), (_INF, 2.0)),
}

# partial: below this length the shorter string must equal the longer one exactly, and the
# shorter string must cover at least this fraction of the longer one. Without these guards
# partial_ratio("a", "banana") == 100 (and partial_ratio("", "") == 100), so one letter would
# match nearly everything.
PARTIAL_MIN_LEN = 3
PARTIAL_MIN_COVERAGE = 0.5

# prefix_weighted: an edit at position p = max(i, j) costs PREFIX_WEIGHTS[p] (1.0 from p = 3 on).
# Exact binary fractions keep sums exact.
PREFIX_WEIGHTS: tuple[float, ...] = (2.0, 1.5, 1.25)

# keyboard: substituting a QWERTY neighbor costs this much; other edits cost 1.
KEYBOARD_ADJACENT_COST = 0.5
_QWERTY_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
_QWERTY_OFFSETS = (0.0, 0.5, 1.0)


def _blank(text: str) -> bool:
    return text.strip() == ""


def _band_lookup(bands: Bands, n: int) -> float:
    for max_n, bound in bands:
        if n <= max_n:
            return bound
    return bands[-1][1]


def _band_array(bands: Bands, n: np.ndarray) -> np.ndarray:
    edges = np.array([max_n for max_n, _ in bands], dtype=np.int64)
    values = np.array([bound for _, bound in bands], dtype=np.float64)
    positions = np.searchsorted(edges, n, side="left")
    positions = np.minimum(positions, len(values) - 1)
    return values[positions]


def _build_adjacency() -> frozenset[tuple[str, str]]:
    positions: dict[str, tuple[int, float]] = {}
    for row, letters in enumerate(_QWERTY_ROWS):
        for col, letter in enumerate(letters):
            positions[letter] = (row, col + _QWERTY_OFFSETS[row])
    pairs: set[tuple[str, str]] = set()
    for a, (row_a, x_a) in positions.items():
        for b, (row_b, x_b) in positions.items():
            if a == b:
                continue
            same_row = row_a == row_b and abs(x_a - x_b) == 1.0
            next_row = abs(row_a - row_b) == 1 and abs(x_a - x_b) == 0.5
            if same_row or next_row:
                pairs.add((a, b))
    return frozenset(pairs)


_ADJACENT = _build_adjacency()


def keyboard_adjacent(a: str, b: str) -> bool:
    """True when ``a`` and ``b`` are distinct neighboring keys on a QWERTY layout."""
    return (a, b) in _ADJACENT


def keyboard_cost(a: str, b: str) -> float:
    """Edit distance where substituting a QWERTY neighbor costs 0.5 (others cost 1)."""
    m = len(b)
    previous: list[float] = []
    for j in range(m + 1):
        previous.append(float(j))
    for i in range(1, len(a) + 1):
        current = [float(i)]
        char_a = a[i - 1]
        for j in range(1, m + 1):
            char_b = b[j - 1]
            if char_a == char_b:
                substitution = 0.0
            elif (char_a, char_b) in _ADJACENT:
                substitution = KEYBOARD_ADJACENT_COST
            else:
                substitution = 1.0
            best = previous[j - 1] + substitution
            deletion = previous[j] + 1.0
            if deletion < best:
                best = deletion
            insertion = current[j - 1] + 1.0
            if insertion < best:
                best = insertion
            current.append(best)
        previous = current
    return previous[m]


def _prefix_weight(position: int) -> float:
    if position < len(PREFIX_WEIGHTS):
        return PREFIX_WEIGHTS[position]
    return 1.0


def prefix_weighted_cost(a: str, b: str) -> float:
    """Edit distance where an edit at position p = max(i, j) costs ``PREFIX_WEIGHTS[p]``.

    i and j are the 0-based positions in ``a`` and ``b`` where the edit happens, so an edit is
    expensive only when it is near the start of both strings. The cost is symmetric.
    """
    m = len(b)
    previous: list[float] = [0.0]
    for j in range(1, m + 1):
        previous.append(previous[j - 1] + _prefix_weight(j - 1))
    for i in range(1, len(a) + 1):
        current = [previous[0] + _prefix_weight(i - 1)]
        char_a = a[i - 1]
        for j in range(1, m + 1):
            if char_a == b[j - 1]:
                best = previous[j - 1]
            else:
                best = previous[j - 1] + _prefix_weight(max(i - 1, j - 1))
            deletion = previous[j] + _prefix_weight(max(i - 1, j))
            if deletion < best:
                best = deletion
            insertion = current[j - 1] + _prefix_weight(max(i, j - 1))
            if insertion < best:
                best = insertion
            current.append(best)
        previous = current
    return previous[m]


class Metric(ABC):
    """A distance with its own threshold rule and an exact two-stage search."""

    name: MetricName

    def prepare(self, text: str) -> str:
        return text

    @abstractmethod
    def cost(self, a: str, b: str) -> float:
        """Exact raw cost between two prepared strings."""

    @abstractmethod
    def bound(self, level: str, n: int) -> float:
        """The acceptance bound for length basis ``n``."""

    @abstractmethod
    def bounds(self, level: str, n: np.ndarray) -> np.ndarray:
        """Vectorized ``bound``."""

    @abstractmethod
    def search(self, query: str, choices: Sequence[str], lengths: np.ndarray, level: str) -> list[tuple[int, float]]:
        """Every ``(index, raw)`` in ``choices`` that ``accepts`` the prepared ``query``."""

    def length_basis(self, a: str, b: str) -> int:
        return max(len(a), len(b))

    def normalized(self, raw: float, a: str, b: str) -> float:
        n = max(len(a), len(b))
        if n == 0:
            return 0.0
        return min(1.0, raw / n)

    def accepts(self, raw: float, a: str, b: str, level: str) -> bool:
        if _blank(a) or _blank(b):
            return False
        return raw <= self.bound(level, self.length_basis(a, b)) + _EPS

    def bound_ratio(self, raw: float, a: str, b: str, level: str) -> float:
        """The fraction of the acceptance bound an accepted pair uses, clipped to ``[0, 1]``.

        ``d / tau`` with ``d`` the quantity ``accepts`` tests (raw cost here) and ``tau`` the
        bound for this pair. 0 for an exact match, 1 on the bound; 0 when the bound is 0
        (then only exact matches are accepted). Diagnostic only: matching never uses it.
        """
        return _clipped_ratio(raw, self.bound(level, self.length_basis(a, b)))


def _clipped_ratio(value: float, bound: float) -> float:
    if bound <= 0.0:
        return 0.0
    ratio = value / bound
    if ratio < 0.0:
        return 0.0
    if ratio > 1.0:
        return 1.0
    return ratio


class _FractionBoundMixin:
    """Edit-unit bound ``floor(n * num / den)`` in exact integer arithmetic."""

    def bound(self, level: str, n: int) -> float:
        num, den = EDIT_FRACTIONS[level]
        return float((n * num) // den)

    def bounds(self, level: str, n: np.ndarray) -> np.ndarray:
        num, den = EDIT_FRACTIONS[level]
        return ((n.astype(np.int64) * num) // den).astype(np.float64)


def _collect(mask_indices: np.ndarray, raws: np.ndarray) -> list[tuple[int, float]]:
    out: list[tuple[int, float]] = []
    for j in mask_indices:
        out.append((int(j), float(raws[int(j)])))
    return out


class EditMetric(_FractionBoundMixin, Metric):
    """Unit-cost edit distances computed exactly by rapidfuzz (Levenshtein, OSA).

    Stage 1 is already exact: cdist returns the true distance whenever it is <= the cutoff.
    """

    def __init__(self, name: MetricName, distance: Callable[..., int]) -> None:
        self.name = name
        self._distance = distance

    def cost(self, a: str, b: str) -> float:
        return float(self._distance(a, b))

    def search(self, query: str, choices: Sequence[str], lengths: np.ndarray, level: str) -> list[tuple[int, float]]:
        if _blank(query) or len(choices) == 0:
            return []
        limits = self.bounds(level, np.maximum(len(query), lengths))
        distances = process.cdist(
            [query],
            choices,
            scorer=self._distance,
            processor=None,
            score_cutoff=int(limits.max()),
            dtype=np.int32,
            workers=1,
        )[0]
        hits = np.nonzero(distances <= limits)[0]
        return _collect(hits, distances.astype(np.float64))


class WeightedEditMetric(_FractionBoundMixin, Metric):
    """Weighted edit distances with a Python DP, behind a rapidfuzz lower-bound prefilter.

    Stage 1 computes a rapidfuzz Levenshtein distance with ``prefilter_weights``
    (insertion, deletion, substitution) such that ``prefilter <= prefilter_scale * cost`` for
    every pair, so ``prefilter > prefilter_scale * bound`` proves rejection.

    - keyboard: weights (2, 2, 1), scale 2. Doubling any alignment's weighted cost gives 2 per
      indel plus 1 or 2 per substitution, which is >= that alignment's (2, 2, 1) cost.
    - prefix_weighted: unit weights, scale 1, since every positional weight is >= 1.
    """

    def __init__(
        self,
        name: MetricName,
        exact: Callable[[str, str], float],
        prefilter_weights: tuple[int, int, int],
        prefilter_scale: float,
    ) -> None:
        self.name = name
        self._exact = exact
        self._weights = prefilter_weights
        self._scale = prefilter_scale

    def cost(self, a: str, b: str) -> float:
        return self._exact(a, b)

    def search(self, query: str, choices: Sequence[str], lengths: np.ndarray, level: str) -> list[tuple[int, float]]:
        if _blank(query) or len(choices) == 0:
            return []
        limits = self.bounds(level, np.maximum(len(query), lengths))
        scaled = self._scale * limits
        lower = process.cdist(
            [query],
            choices,
            scorer=Levenshtein.distance,
            processor=None,
            score_cutoff=int(scaled.max()),
            dtype=np.int32,
            workers=1,
            scorer_kwargs={"weights": self._weights},
        )[0]
        survivors = np.nonzero(lower <= scaled + _EPS)[0]
        out: list[tuple[int, float]] = []
        for j in survivors:
            index = int(j)
            raw = self._exact(query, choices[index])
            if raw <= limits[index] + _EPS:
                out.append((index, raw))
        return out


def _partial_distance(a: str, b: str) -> float:
    """Guarded normalized partial distance ``1 - partial_ratio / 100`` in ``[0, 1]``."""
    if len(a) <= len(b):
        short = a
        long = b
    else:
        short = b
        long = a
    if _blank(short):
        return 1.0
    if len(short) < PARTIAL_MIN_LEN:
        return 0.0 if a == b else 1.0
    if len(short) < PARTIAL_MIN_COVERAGE * len(long):
        return 1.0
    return 1.0 - fuzz.partial_ratio(a, b, processor=None) / 100.0


class PartialMetric(Metric):
    """Best-window alignment (rapidfuzz ``partial_ratio``) with empty/short/coverage guards.

    ``raw = normalized * len(shorter)`` (approximate edits), so collision scores are on an edit
    scale comparable to the other metrics. Stage 1 uses the unguarded ratio, which is never
    lower than the guarded one, so it is a valid upper bound on similarity.
    """

    name: MetricName = "partial"

    def cost(self, a: str, b: str) -> float:
        short_len = min(len(a), len(b))
        return _partial_distance(a, b) * max(short_len, 1)

    def bound(self, level: str, n: int) -> float:
        return _band_lookup(PARTIAL_TABLES[level], n)

    def bounds(self, level: str, n: np.ndarray) -> np.ndarray:
        return _band_array(PARTIAL_TABLES[level], n)

    def length_basis(self, a: str, b: str) -> int:
        return min(len(a), len(b))

    def normalized(self, raw: float, a: str, b: str) -> float:
        short_len = min(len(a), len(b))
        if short_len == 0:
            return 1.0
        return min(1.0, raw / short_len)

    def accepts(self, raw: float, a: str, b: str, level: str) -> bool:
        if _blank(a) or _blank(b):
            return False
        return self.normalized(raw, a, b) <= self.bound(level, self.length_basis(a, b)) + _EPS

    def bound_ratio(self, raw: float, a: str, b: str, level: str) -> float:
        """Partial tests the NORMALIZED cost against its bound, so the ratio uses it too."""
        return _clipped_ratio(self.normalized(raw, a, b), self.bound(level, self.length_basis(a, b)))

    def search(self, query: str, choices: Sequence[str], lengths: np.ndarray, level: str) -> list[tuple[int, float]]:
        if _blank(query) or len(choices) == 0:
            return []
        limits = self.bounds(level, np.minimum(len(query), lengths))
        scores = process.cdist(
            [query],
            choices,
            scorer=fuzz.partial_ratio,
            processor=None,
            score_cutoff=100.0 * (1.0 - float(limits.max())) - 1e-6,
            dtype=np.float64,
            workers=1,
        )[0]
        survivors = np.nonzero(scores >= 100.0 * (1.0 - limits) - 1e-6)[0]
        out: list[tuple[int, float]] = []
        for j in survivors:
            index = int(j)
            raw = self.cost(query, choices[index])
            if self.accepts(raw, query, choices[index], level):
                out.append((index, raw))
        return out


class PhoneticMetric(Metric):
    """Levenshtein distance between jellyfish metaphone codes. Empty codes never match."""

    name: MetricName = "phonetic"

    def prepare(self, text: str) -> str:
        return jellyfish.metaphone(text)

    def cost(self, a: str, b: str) -> float:
        return float(Levenshtein.distance(a, b))

    def bound(self, level: str, n: int) -> float:
        return _band_lookup(PHONETIC_TABLES[level], n)

    def bounds(self, level: str, n: np.ndarray) -> np.ndarray:
        return _band_array(PHONETIC_TABLES[level], n)

    def normalized(self, raw: float, a: str, b: str) -> float:
        n = max(len(a), len(b))
        if n == 0 or _blank(a) or _blank(b):
            return 1.0
        return min(1.0, raw / n)

    def search(self, query: str, choices: Sequence[str], lengths: np.ndarray, level: str) -> list[tuple[int, float]]:
        if _blank(query) or len(choices) == 0:
            return []
        limits = self.bounds(level, np.maximum(len(query), lengths))
        distances = process.cdist(
            [query],
            choices,
            scorer=Levenshtein.distance,
            processor=None,
            score_cutoff=int(limits.max()),
            dtype=np.int32,
            workers=1,
        )[0]
        hits = np.nonzero(distances <= limits)[0]
        return _collect(hits, distances.astype(np.float64))


_METRICS: dict[str, Metric] = {
    "levenshtein": EditMetric("levenshtein", Levenshtein.distance),
    "osa": EditMetric("osa", OSA.distance),
    "partial": PartialMetric(),
    "keyboard": WeightedEditMetric("keyboard", keyboard_cost, (2, 2, 1), 2.0),
    "prefix_weighted": WeightedEditMetric("prefix_weighted", prefix_weighted_cost, (1, 1, 1), 1.0),
    "phonetic": PhoneticMetric(),
}


def get_metric(name: str) -> Metric:
    if name not in _METRICS:
        raise KeyError(f"unknown metric '{name}'. Known: {list(METRIC_NAMES)}")
    return _METRICS[name]


def max_cost(metric: str, level: str, n: int) -> float:
    """The acceptance bound of ``metric`` at ``level`` for length basis ``n``."""
    return get_metric(metric).bound(level, n)
