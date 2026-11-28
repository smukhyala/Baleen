"""The hypothesis space H54 and agent-side simulation of each hypothesis.

A hypothesis is a ``MatcherSpec``. The agent never knows the hidden answer pool; it can only
simulate a hypothesis against the answers it has SEEN revealed for a question (its known-answer
set). ``HypothesisSet.predict(x, known)`` returns, per hypothesis, the index of the known answer
that ``x`` would match, or -1 when no known answer is within threshold.

Collision priors use public word frequencies (``public_prior``: wordfreq via the same documented
``phrase_zipf`` rule, rounded to 4 decimals like the lexicon). Known answers are keyed by their
text, which reproduces the canonical-id tie-break within one question.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from baleen.identification.probes import diagnostic_probes
from baleen.matching.frequency import phrase_zipf
from baleen.matching.grid import hypothesis_grid
from baleen.matching.matcher import Matcher, MatcherSpec, SurfaceIndex

__all__ = ["HypothesisSet", "ReferenceAnchor", "equivalence_classes", "hypothesis_grid", "public_prior"]


def public_prior(text: str) -> float:
    """Public frequency prior of an answer text (agent-computable, no hidden state)."""
    return round(phrase_zipf(text), 4)


@dataclass(frozen=True)
class ReferenceAnchor:
    """An anchor input with the known answers of its question, for equivalence classes."""

    anchor: str
    known_answers: tuple[str, ...]


class HypothesisSet:
    """Simulates every hypothesis against a known-answer set, with caching."""

    def __init__(self, specs: Sequence[MatcherSpec], prior_fn: Callable[[str], float] = public_prior) -> None:
        self.specs: list[MatcherSpec] = list(specs)
        self._matchers: list[Matcher] = []
        for spec in self.specs:
            self._matchers.append(Matcher(spec))
        self._prior_fn = prior_fn
        self._indices: dict[tuple[str, ...], list[SurfaceIndex]] = {}
        self._predictions: dict[tuple[str, tuple[str, ...]], np.ndarray] = {}
        self._details: dict[tuple[str, tuple[str, ...]], tuple[np.ndarray, np.ndarray]] = {}

    @property
    def size(self) -> int:
        return len(self.specs)

    def _index(self, known: tuple[str, ...]) -> list[SurfaceIndex]:
        cached = self._indices.get(known)
        if cached is not None:
            return cached
        priors: list[float] = []
        keys: list[str] = []
        for text in known:
            priors.append(self._prior_fn(text))
            keys.append(text)
        built: list[SurfaceIndex] = []
        for matcher in self._matchers:
            built.append(matcher.build_index(list(known), keys, priors))
        self._indices[known] = built
        return built

    def predict(self, x: str, known: tuple[str, ...]) -> np.ndarray:
        """Per hypothesis: index into ``known`` of the answer ``x`` would match, else -1."""
        key = (x, known)
        cached = self._predictions.get(key)
        if cached is not None:
            return cached
        out = np.full(self.size, -1, dtype=np.int64)
        if known:
            indices = self._index(known)
            for h, matcher in enumerate(self._matchers):
                result = matcher.match(x, indices[h])
                if result is not None:
                    out[h] = result.surface_index
        self._predictions[key] = out
        return out

    def predict_detail(self, x: str, known: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        """Per hypothesis: ``predict``'s known-answer index, plus the match's bound ratio.

        The ratio is ``d / tau`` of the winning match (``Matcher.bound_ratio``, in ``[0, 1]``)
        and 0 where the hypothesis rejects ``x``. Separately cached; ``predict`` is unchanged.
        """
        key = (x, known)
        cached = self._details.get(key)
        if cached is not None:
            return cached
        out = np.full(self.size, -1, dtype=np.int64)
        ratio = np.zeros(self.size, dtype=np.float64)
        if known:
            indices = self._index(known)
            for h, matcher in enumerate(self._matchers):
                result = matcher.match(x, indices[h])
                if result is not None:
                    out[h] = result.surface_index
                    ratio[h] = matcher.bound_ratio(x, result)
        self._details[key] = (out, ratio)
        return out, ratio


def equivalence_classes(
    hypotheses: Sequence[MatcherSpec],
    reference_anchors: Sequence[ReferenceAnchor],
    prior_fn: Callable[[str], float] = public_prior,
) -> list[list[int]]:
    """Merge hypotheses that predict identically on every anchor and its diagnostic probes.

    Two hypotheses are indistinguishable when, for every reference anchor, they map the anchor
    and each of its diagnostic probes to the same known answer (or both reject). Classes are
    returned in order of their smallest member; members are sorted.
    """
    hset = HypothesisSet(hypotheses, prior_fn)
    signatures: list[list[int]] = []
    for _ in range(hset.size):
        signatures.append([])
    for reference in reference_anchors:
        strings = [reference.anchor]
        for probe in diagnostic_probes(reference.anchor):
            strings.append(probe.string)
        for x in strings:
            pred = hset.predict(x, reference.known_answers)
            for h in range(hset.size):
                signatures[h].append(int(pred[h]))
    groups: dict[tuple[int, ...], list[int]] = {}
    order: list[tuple[int, ...]] = []
    for h in range(hset.size):
        signature = tuple(signatures[h])
        if signature not in groups:
            groups[signature] = []
            order.append(signature)
        groups[signature].append(h)
    classes: list[list[int]] = []
    for signature in order:
        classes.append(groups[signature])
    return classes
