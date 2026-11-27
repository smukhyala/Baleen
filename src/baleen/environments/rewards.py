"""Reward rules. Hidden state: rewards are never observations, only credited points are.

``obscurity_reward``: for answer a in a hidden pool of n answers,
``u(a) = (#others more frequent + 0.5 * #others tied) / (n - 1)`` and
``r(a) = 1 + floor(9 * u(a) + 0.5)`` (half-up rounding, computed in exact integer arithmetic,
never Python's banker's ``round``). So r is an integer in 1..10, the most frequent answer gets
1, the most obscure 10, ties get equal rewards, and a lone answer gets 1. "High" means r >= 8.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

REWARD_RULE = "obscurity_rank: r = 1 + floor(9u + 1/2), u = (#more frequent + #ties/2) / (n - 1)"
HIGH_REWARD = 8


def obscurity_reward(pool_zipfs: Mapping[str, float]) -> dict[str, int]:
    """Integer reward in 1..10 for each canonical id, from the pool's Zipf frequencies."""
    ids = list(pool_zipfs)
    n = len(ids)
    if n == 0:
        return {}
    if n == 1:
        return {ids[0]: 1}
    values = np.empty(n, dtype=np.float64)
    for i, cid in enumerate(ids):
        values[i] = float(pool_zipfs[cid])
    ordered = np.sort(values)
    left = np.searchsorted(ordered, values, side="left")
    right = np.searchsorted(ordered, values, side="right")
    denominator = 2 * (n - 1)
    out: dict[str, int] = {}
    for i, cid in enumerate(ids):
        more = n - int(right[i])
        ties = int(right[i]) - int(left[i]) - 1
        numerator = 9 * (2 * more + ties)
        out[cid] = 1 + (2 * numerator + denominator) // (2 * denominator)
    return out
