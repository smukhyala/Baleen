"""APPROXIMATE ORACLES. Runner/evaluator-only: they read hidden environment state.

- ``answer_upper_bound``: the sum of the top-K hidden rewards of a question's pool. It
  ignores whether any input string could actually reach those answers, so it is an upper
  bound, not an achievable score.
- ``best_in_pool``: the best K-submission score using strings from a candidate pool,
  assuming ``_resolve`` is deterministic and stateless. Each string resolves to at most one
  answer, so the optimum is the sum of the top-K rewards over distinct reachable answers.

Both cap K at the environment's ``submissions_per_question``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from baleen.core.interfaces import Environment


def _cap(env: Environment, K: int) -> int:
    return max(0, min(K, env.feedback_policy.submissions_per_question))


def top_k_sum(rewards: Sequence[float], K: int) -> float:
    ordered = sorted(rewards, reverse=True)
    total = 0.0
    for reward in ordered[: max(0, K)]:
        total += float(reward)
    return total


def answer_upper_bound(env: Environment, question_id: str, K: int) -> float:
    rewards = []
    for record in env._answer_pool(question_id):
        rewards.append(float(record.raw_reward))
    return top_k_sum(rewards, _cap(env, K))


def reachable_answers(env: Environment, question_id: str, strings: Sequence[str]) -> dict[str, float]:
    """Canonical id -> raw reward for every answer some pool string resolves to."""
    reachable: dict[str, float] = {}
    for string in strings:
        match = env._resolve(question_id, string)
        if match is not None:
            reachable[match.canonical_id] = float(match.raw_reward)
    return reachable


def best_in_pool_from_reachable(env: Environment, reachable: Mapping[str, float], K: int) -> float:
    return top_k_sum(list(reachable.values()), _cap(env, K))


def best_in_pool(env: Environment, question_id: str, pool: Sequence[str], K: int) -> float:
    return best_in_pool_from_reachable(env, reachable_answers(env, question_id, pool), K)
