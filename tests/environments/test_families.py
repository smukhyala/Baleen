"""Environment families: registration, determinism, hidden-rule variety, dedup, throughput."""

from __future__ import annotations

import time

import numpy as np
import pytest

from baleen.core.access import open_episode
from baleen.core.registry import FAMILIES
from baleen.core.types import ComponentSpec, FeedbackPolicy
from baleen.environments.families import FAMILY_NAMES
from baleen.environments.rewards import obscurity_reward
from baleen.matching.grid import GRID_METRICS, MISSPEC_METRICS, hypothesis_grid
from baleen.matching.matcher import MatcherSpec
from fakes import ListRecorder

LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _random_strings(n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        length = int(rng.integers(3, 9))
        chars = []
        for _ in range(length):
            chars.append(LETTERS[int(rng.integers(0, 26))])
        out.append("".join(chars))
    return out


def _family(name: str, **params):
    return FAMILIES.build(ComponentSpec(name=name, params=params))


def _env(name: str, seed: int = 0, n_categories: int = 8, world_seed: int = 0, split: str = "train", **params):
    family = _family(name, **params)
    cids = sorted(family.universe(world_seed))[:n_categories]
    return family.make_environment(
        env_id=f"{name}-{seed}", split=split, category_ids=cids, instance_seed=seed, world_seed=world_seed
    )


def test_reward_range_1_to_10_and_obscure_scores_higher():
    rewards = obscurity_reward({"a": 5.0, "b": 4.0, "c": 3.0, "d": 2.0, "e": 1.0})
    # u = 0, .25, .5, .75, 1 -> 1 + floor(9u + 0.5): half-up rounding, never banker's.
    assert rewards == {"a": 1, "b": 3, "c": 6, "d": 8, "e": 10}
    ties = obscurity_reward({"x": 3.0, "y": 3.0, "z": 1.0})
    assert ties == {"x": 3, "y": 3, "z": 10}
    assert obscurity_reward({"solo": 4.2}) == {"solo": 1}
    rng = np.random.default_rng(0)
    pool = {}
    for i in range(300):
        pool[f"m{i}"] = float(np.round(rng.uniform(0, 6), 2))
    big = obscurity_reward(pool)
    ordered = sorted(pool, key=lambda k: pool[k])
    for value in big.values():
        assert 1 <= value <= 10
        assert type(value) is int
    for i in range(1, len(ordered)):
        assert big[ordered[i]] <= big[ordered[i - 1]]
    assert big[ordered[0]] == 10 and big[ordered[-1]] == 1


def test_all_families_registered():
    expected = {"f1_fuzzy", "f1_strict", "f2_aliases", "f3_mixed", "f3_misspec", "f4_latent"}
    assert expected == set(FAMILY_NAMES)
    for name in expected:
        assert name in FAMILIES


@pytest.mark.parametrize("name", ["f1_fuzzy", "f1_strict", "f2_aliases", "f3_mixed", "f3_misspec", "f4_latent"])
def test_family_seed_determinism(name):
    a = _env(name, seed=3)
    b = _env(name, seed=3)
    c = _env(name, seed=4)
    assert a._hidden_spec() == b._hidden_spec()
    assert a.contexts() == b.contexts()
    assert a.salt == b.salt and a.salt != c.salt
    strings = _random_strings(300, 1)
    differs = a._hidden_spec() != c._hidden_spec()
    for ctx in a.contexts():
        assert a._answer_pool(ctx.question_id) == b._answer_pool(ctx.question_id)
        if a._answer_pool(ctx.question_id) != c._answer_pool(ctx.question_id):
            differs = True
        for x in strings[:40]:
            assert a._resolve(ctx.question_id, x) == b._resolve(ctx.question_id, x)
    assert differs


@pytest.mark.parametrize("name", ["f1_fuzzy", "f1_strict", "f2_aliases", "f3_mixed", "f3_misspec", "f4_latent"])
def test_contexts_and_resolve_contract(name):
    env = _env(name, seed=1, n_categories=5)
    family = _family(name)
    universe = family.universe(0)
    contexts = env.contexts()
    assert len(contexts) == 5
    for ctx in contexts:
        assert ctx.env_id == env.env_id
        assert ctx.question_id in universe
        assert ctx.question_text.startswith("Name a kind of ")
        pool = env._answer_pool(ctx.question_id)
        rewards = {}
        for record in pool:
            rewards[record.canonical_id] = record.raw_reward
        for x in ["", "   ", "\t", "\u00a0"]:
            assert env._resolve(ctx.question_id, x) is None
        if "article" in env._hidden_spec()["matcher"]["normalizers"]:
            assert env._resolve(ctx.question_id, "the ") is None
        for record in pool[:10]:
            truth = env._resolve(ctx.question_id, record.canonical_text)
            assert truth is not None
            assert truth.canonical_id in rewards
            assert truth.raw_reward == rewards[truth.canonical_id]
            assert 1 <= truth.raw_reward <= 10
    spec = env._hidden_spec()
    MatcherSpec(**spec["matcher"])
    assert spec["family"] == name
    assert "reward_rule" in spec and "pool_fraction" in spec


def test_universe_surfaces_are_normalized_frozensets():
    natural = _family("f1_fuzzy").universe(0)
    assert natural == _family("f1_fuzzy").universe(99)
    for surfaces in list(natural.values())[:5]:
        assert type(surfaces) is frozenset
        for surface in surfaces:
            assert surface == " ".join(surface.lower().split())
    a = _family("f4_latent").universe(1)
    b = _family("f4_latent").universe(2)
    assert set(a) != set(b)


def test_hidden_pool_is_40_to_80_percent_per_instance():
    family = _family("f1_fuzzy")
    universe = family.universe(0)
    cids = sorted(universe)[:6]
    fractions = set()
    for seed in range(3):
        env = family.make_environment(env_id=f"e{seed}", split="train", category_ids=cids, instance_seed=seed, world_seed=0)
        for cid in cids:
            fraction = env._hidden_spec()["pool_fraction"][cid]
            assert 0.4 <= fraction <= 0.8
            fractions.add(round(fraction, 6))
            n_pool = len(env._answer_pool(cid))
            assert n_pool >= 1
    assert len(fractions) > 10


def test_families_differ_in_hidden_rule():
    specs = set()
    for seed in range(20):
        specs.add(MatcherSpec(**_env("f3_mixed", seed=seed, n_categories=2)._hidden_spec()["matcher"]))
    assert len(specs) >= 10
    grid = set(hypothesis_grid())
    for spec in specs:
        assert spec in grid
    metrics = set()
    for seed in range(12):
        spec = MatcherSpec(**_env("f3_misspec", seed=seed, n_categories=2)._hidden_spec()["matcher"])
        assert spec.metric in MISSPEC_METRICS and spec.metric not in GRID_METRICS
        metrics.add(spec.metric)
    assert len(metrics) >= 2
    f1 = MatcherSpec(**_env("f1_fuzzy", seed=0)._hidden_spec()["matcher"])
    strict = MatcherSpec(**_env("f1_strict", seed=0)._hidden_spec()["matcher"])
    assert f1 != strict
    assert strict.metric != "partial"


def test_alias_hit_on_credited_answer_scores_zero():
    env = _env("f2_aliases", seed=2, n_categories=20)
    found = None
    for ctx in env.contexts():
        for record in env._answer_pool(ctx.question_id):
            for alias in env._aliases_of(ctx.question_id, record.canonical_id):
                truth = env._resolve(ctx.question_id, alias)
                if truth is not None and truth.canonical_id == record.canonical_id and alias != record.canonical_text:
                    found = (ctx, record, alias)
                    break
            if found:
                break
        if found:
            break
    assert found is not None, "no alias resolving to its canonical"
    ctx, record, alias = found
    handle = open_episode(env, ctx.question_id, 5, ListRecorder(), np.random.default_rng(0), episode_id="dedup")
    first = handle.submit(record.canonical_text)
    second = handle.submit(alias)
    assert first.accepted and first.reward == record.raw_reward and first.duplicate is False
    assert second.accepted and second.answer_id == first.answer_id
    assert second.duplicate is True and second.reward == 0.0


def test_f2_has_labeled_synthetic_aliases():
    spec = _env("f2_aliases", seed=0, n_categories=20)._hidden_spec()
    counts = spec["alias_counts"]
    assert counts["natural"] > 0
    for kind in ("truncation", "initialism", "vowel_drop"):
        assert counts[kind] > 0, kind


def test_feedback_param_builds_policy():
    env = _env("f1_fuzzy", seed=0, feedback={"submissions_per_question": 3, "reward_reveal": "never"})
    assert env.feedback_policy == FeedbackPolicy(submissions_per_question=3, reward_reveal="never")
    assert _env("f1_fuzzy", seed=0).feedback_policy == FeedbackPolicy()


def test_f4_world_seed_changes_world_and_categories():
    family = _family("f4_latent", p_shared=0.4)
    cids_a = sorted(family.universe(1))[:3]
    env = family.make_environment(env_id="w1", split="train", category_ids=cids_a, instance_seed=0, world_seed=1)
    assert env._hidden_spec()["world"]["p_shared"] == 0.4
    with pytest.raises(KeyError):
        family.make_environment(env_id="w2", split="train", category_ids=cids_a, instance_seed=0, world_seed=2)


def test_throughput():
    env = _env("f1_fuzzy", seed=0, n_categories=60)
    contexts = env.contexts()
    strings = _random_strings(5000, 2)
    best = 0.0
    for _ in range(3):
        start = time.perf_counter()
        for i, x in enumerate(strings):
            env._resolve(contexts[i % len(contexts)].question_id, x)
        elapsed = time.perf_counter() - start
        best = max(best, len(strings) / elapsed)
    print(f"f1 _resolve throughput: {best:.0f} queries/s")
    assert best >= 5000
