"""Random-string acceptance measurement used by the calibration gate."""

from __future__ import annotations

import numpy as np

import baleen.environments.families  # noqa: F401  (registers the families)
from baleen.core.registry import FAMILIES
from baleen.core.types import ComponentSpec
from baleen.environments.calibration import random_acceptance


def _env(name: str, seed: int):
    family = FAMILIES.build(ComponentSpec(name=name))
    cids = sorted(family.universe(0))[:20]
    return family.make_environment(env_id=f"{name}-{seed}", split="train", category_ids=cids, instance_seed=seed, world_seed=0)


def test_random_acceptance_is_deterministic_and_bounded():
    env = _env("f1_fuzzy", 0)
    a = random_acceptance(env, 3000, np.random.default_rng(1))
    b = random_acceptance(env, 3000, np.random.default_rng(1))
    assert a == b
    assert a.n_queries == 3000
    assert 0.0 <= a.rate <= 1.0
    assert a.n_accepted == round(a.rate * a.n_queries)
    if a.n_accepted:
        assert 0.0 <= a.high_share <= 1.0


def test_strict_null_accepts_less_than_fuzzy():
    fuzzy = random_acceptance(_env("f1_fuzzy", 0), 20000, np.random.default_rng(2))
    strict = random_acceptance(_env("f1_strict", 0), 20000, np.random.default_rng(2))
    assert strict.rate < fuzzy.rate
