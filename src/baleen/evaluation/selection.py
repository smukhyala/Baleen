"""Deployment-order rules applied identically to every method's discovered pool.

The pool from discovery is sorted best-first by each string's own selection score, which
ignores redundancy. Under the default game model a question's score is the sum over
*distinct* answers, so near-duplicate strings that autocorrect to the same answer waste
budget. ``diversify_pool`` keeps the pool order but defers any string within ``radius``
edits of an earlier pick. It uses input strings only (no answer information) and was chosen
on validation pilots before pre-registration (``results/pilot/``).

``ngram`` (opt-in; default None = the rule above, unchanged) also defers a string that shares any
substring of length ``ngram`` with an earlier pick. Strings sharing a short morpheme can be many
edits apart yet hit the same answer (post-session f4 v3 finding); this is still input-only.
"""

from __future__ import annotations

from collections.abc import Sequence

from rapidfuzz.distance import Levenshtein

from baleen.core.types import PoolEntry


def _ngrams(text: str, n: int) -> set[str]:
    out: set[str] = set()
    for i in range(len(text) - n + 1):
        out.add(text[i : i + n])
    return out


def diversify_pool(pool: Sequence[PoolEntry], radius: int, ngram: int | None = None) -> list[PoolEntry]:
    """Stable greedy reorder: picks first, then deferred near-duplicates in original order.

    An entry is a near-duplicate of an earlier pick if it is within ``radius`` edits of it or,
    when ``ngram`` is set, shares a substring of length ``ngram`` with it.
    """
    if ngram is not None and ngram < 2:
        raise ValueError(f"ngram must be >= 2 or None, got {ngram}")
    if radius <= 0 and ngram is None:
        return list(pool)
    chosen: list[PoolEntry] = []
    chosen_grams: set[str] = set()
    deferred: list[PoolEntry] = []
    for entry in pool:
        close = False
        grams: set[str] = set()
        if ngram is not None:
            grams = _ngrams(entry.candidate.string, ngram)
            if grams & chosen_grams:
                close = True
        if not close and radius > 0:
            for picked in chosen:
                distance = Levenshtein.distance(entry.candidate.string, picked.candidate.string, score_cutoff=radius)
                if distance <= radius:
                    close = True
                    break
        if close:
            deferred.append(entry)
        else:
            chosen.append(entry)
            chosen_grams |= grams
    return chosen + deferred
