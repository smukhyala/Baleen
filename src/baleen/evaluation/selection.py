"""Deployment-order rules applied identically to every method's discovered pool.

The pool from discovery is sorted best-first by each string's own selection score, which
ignores redundancy. Under the default game model a question's score is the sum over
*distinct* answers, so near-duplicate strings that autocorrect to the same answer waste
budget. ``diversify_pool`` keeps the pool order but defers any string within ``radius``
edits of an earlier pick. It uses input strings only (no answer information) and was chosen
on validation pilots before pre-registration (``results/pilot/``).
"""

from __future__ import annotations

from collections.abc import Sequence

from rapidfuzz.distance import Levenshtein

from baleen.core.types import PoolEntry


def diversify_pool(pool: Sequence[PoolEntry], radius: int) -> list[PoolEntry]:
    """Stable greedy reorder: picks first, then deferred near-duplicates in original order."""
    if radius <= 0:
        return list(pool)
    chosen: list[PoolEntry] = []
    deferred: list[PoolEntry] = []
    for entry in pool:
        close = False
        for picked in chosen:
            distance = Levenshtein.distance(entry.candidate.string, picked.candidate.string, score_cutoff=radius)
            if distance <= radius:
                close = True
                break
        if close:
            deferred.append(entry)
        else:
            chosen.append(entry)
    return chosen + deferred
