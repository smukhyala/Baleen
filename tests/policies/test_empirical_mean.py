"""``empirical_mean`` option of the no-model (validation) prior: ``raw`` (default) vs ``pool_rank``."""

from __future__ import annotations

import numpy as np
import pytest

from baleen.core.registry import POLICIES
from baleen.core.types import ComponentSpec, Context, PoolEntry
from baleen.policies import bandits, greedy, ranking  # noqa: F401 - registrations
from baleen.policies.posterior import pool_rank_prior
from fakes import make_test_candidate

CTX = Context(env_id="e0", question_id="q0", question_text="Name a fruit")


def val_pool(strings: list[str], val_means: list[float]) -> list[PoolEntry]:
    """Pool in the given (deployed) order whose val means are NOT sorted in that order."""
    out = []
    rank = float(len(strings))
    for s, v in zip(strings, val_means, strict=True):
        out.append(PoolEntry(make_test_candidate(s), 8, 1.0, 0.5, 8, v, 0.5, rank))
        rank -= 1.0
    return out


def submissions(policy_name: str, pool: list[PoolEntry], budget: int, **params) -> list[str]:
    policy = POLICIES.build(ComponentSpec(name=policy_name, params=params))
    policy.begin_run(pool, None, np.random.default_rng(0))
    policy.begin_question(CTX, budget)
    out = []
    while True:
        action = policy.select()
        if action.kind == "stop":
            return out
        out.append(action.string)


STRINGS = ["tanere", "aooane", "tanare", "reater", "osane"]
VALS = [3.0, 1.0, 2.5, 1.0, 0.5]  # "tanare" was deferred by diversification despite val 2.5


def test_pool_rank_prior_is_sorted_reassignment_and_keeps_std():
    mean = np.array([3.0, 1.0, 2.5, 1.0, 0.5])
    std = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    ranked, std_out = pool_rank_prior(mean, std)
    assert ranked.tolist() == [3.0, 2.5, 1.0, 1.0, 0.5]
    assert np.all(np.diff(ranked) <= 0.0)
    assert sorted(ranked.tolist()) == sorted(mean.tolist())
    assert std_out.tolist() == std.tolist()
    assert mean.tolist() == [3.0, 1.0, 2.5, 1.0, 0.5]  # input not mutated


def test_frozen_greedy_with_pool_rank_equals_fixed_ranking():
    pool = val_pool(STRINGS, VALS)
    fixed = submissions("fixed_ranking", pool, len(pool))
    frozen = submissions("greedy", pool, len(pool), online=False, empirical_mean="pool_rank")
    assert frozen == fixed == STRINGS


def test_raw_default_follows_val_mean_order_not_pool_order():
    pool = val_pool(STRINGS, VALS)
    default = submissions("greedy", pool, len(pool), online=False)
    explicit = submissions("greedy", pool, len(pool), online=False, empirical_mean="raw")
    assert default == explicit == ["tanere", "tanare", "aooane", "reater", "osane"]


def test_every_posterior_policy_accepts_the_option():
    pool = val_pool(STRINGS, VALS)
    for name, extra in (("ucb", {"beta": 0.3}), ("thompson", {}), ("eps_greedy", {"eps": 0.0}), ("greedy", {})):
        params = {"empirical_mean": "pool_rank", "empirical_scale": 0.0, "prior_std_floor": 0.0, **extra}
        policy = POLICIES.build(ComponentSpec(name=name, params=params))
        assert policy.empirical_mean == "pool_rank"
        policy.begin_run(pool, None, np.random.default_rng(0))
        assert policy._empirical[0].tolist() == [3.0, 2.5, 1.0, 1.0, 0.5]


def test_invalid_empirical_mean_rejected():
    with pytest.raises(ValueError):
        POLICIES.build(ComponentSpec(name="greedy", params={"empirical_mean": "shrunken"}))
