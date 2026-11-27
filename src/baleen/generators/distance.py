"""Vectorized edit distances (rapidfuzz) and edit-distance families."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

_CHUNK = 1024


def edit_distance_matrix(a: Sequence[str], b: Sequence[str]) -> np.ndarray:
    """Levenshtein distances, shape (len(a), len(b)), int32. No preprocessing is applied."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.int32)
    return process.cdist(
        list(a), list(b), scorer=Levenshtein.distance, processor=None, dtype=np.int32, workers=1
    )


def _find(parent: list[int], i: int) -> int:
    root = i
    while parent[root] != root:
        root = parent[root]
    while parent[i] != root:
        nxt = parent[i]
        parent[i] = root
        i = nxt
    return root


def edit_families(strings: Sequence[str], max_distance: int = 1) -> list[list[str]]:
    """Connected components of the graph linking strings at edit distance <= ``max_distance``.

    Duplicates are collapsed. Components are ordered by their first member's position in
    ``strings`` and members keep input order, so the output is deterministic.
    """
    unique: list[str] = []
    seen: dict[str, int] = {}
    for s in strings:
        if s not in seen:
            seen[s] = len(unique)
            unique.append(s)
    n = len(unique)
    parent = list(range(n))
    for start in range(0, n, _CHUNK):
        block = edit_distance_matrix(unique[start : start + _CHUNK], unique)
        rows, cols = np.nonzero(block <= max_distance)
        for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
            i = start + r
            if i < c:
                ri = _find(parent, i)
                rc = _find(parent, c)
                if ri != rc:
                    if ri < rc:
                        parent[rc] = ri
                    else:
                        parent[ri] = rc
    groups: dict[int, list[str]] = {}
    for i in range(n):
        groups.setdefault(_find(parent, i), []).append(unique[i])
    out = []
    for root in sorted(groups):
        out.append(groups[root])
    return out
