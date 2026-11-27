"""Difficulty calibration: how often do uniform random strings get accepted?

Used by the calibration gate on train/val environments only. Each query draws a question
uniformly from ``env.contexts()`` and a string of uniform length in ``[min_len, max_len]``
with letters uniform over ``alphabet``, then asks the hidden matcher directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from baleen.core.interfaces import Environment
from baleen.environments.rewards import HIGH_REWARD

ALPHABET = "abcdefghijklmnopqrstuvwxyz"


@dataclass(frozen=True)
class AcceptanceStats:
    n_queries: int
    n_accepted: int
    rate: float
    high_share: float  # share of accepted queries with raw reward >= HIGH_REWARD (nan if none)
    mean_reward: float  # mean raw reward among accepted (nan if none)


def random_acceptance(
    env: Environment,
    n_queries: int,
    rng: np.random.Generator,
    *,
    min_len: int = 3,
    max_len: int = 8,
    alphabet: str = ALPHABET,
) -> AcceptanceStats:
    contexts = env.contexts()
    accepted = 0
    high = 0
    reward_sum = 0.0
    for _ in range(n_queries):
        context = contexts[int(rng.integers(0, len(contexts)))]
        length = int(rng.integers(min_len, max_len + 1))
        letters: list[str] = []
        for _ in range(length):
            letters.append(alphabet[int(rng.integers(0, len(alphabet)))])
        truth = env._resolve(context.question_id, "".join(letters))
        if truth is None:
            continue
        accepted += 1
        reward_sum += truth.raw_reward
        if truth.raw_reward >= HIGH_REWARD:
            high += 1
    if accepted == 0:
        return AcceptanceStats(n_queries, 0, 0.0, float("nan"), float("nan"))
    return AcceptanceStats(n_queries, accepted, accepted / n_queries, high / accepted, reward_sum / accepted)
