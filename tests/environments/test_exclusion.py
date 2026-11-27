"""Near-duplicate exclusion (leakage defense): ``make_environment(..., exclude_members=...)``."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

import baleen.environments.families  # noqa: F401  (registers the families)
from baleen.core.registry import FAMILIES
from baleen.core.types import ComponentSpec
from baleen.environments.families import (
    FAMILY_NAMES,
    initialism_alias,
    truncation_alias,
    vowel_drop_alias,
)
from baleen.environments.rewards import obscurity_reward

LETTERS = "abcdefghijklmnopqrstuvwxyz"
WORLD_SEED = 1
INSTANCE_SEED = 7
N_CATEGORIES = 6

# sha256 fingerprints computed with the pre-exclusion code (commit 2c37f03). The default
# (empty) exclusion set must reproduce them exactly.
PRE_EXCLUSION_FINGERPRINTS: dict[str, str] = {
    "f1_fuzzy": "d9af99428004f456a035bb50e328df587068cc7947885f2f2b4d417cb4682097",
    "f1_strict": "2787b4b22864328442d8d1fc1358a5a4f6b6c41343ad0f53e45bb0c1312fc35f",
    "f2_aliases": "25e15043cfdbd6054f8c808b44c9e1be4d37544b3a9531765193ef569085afc7",
    "f3_mixed": "9d160a1479cb3d3f3ba67136cfc55ed16faab5e6fc4615d235495fe969462c9d",
    "f3_misspec": "b78c5c9a67e5c1c78ed448eb9a4c3ebc3b740d1dff5d102e35c53e8c6df08cd1",
    "f4_latent": "ce3785e8d79c37780ccbf90dcaea2f75ad45e4da36fdcbb4cedc0309e33488ea",
}


def _strings(n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        length = int(rng.integers(3, 9))
        chars = []
        for _ in range(length):
            chars.append(LETTERS[int(rng.integers(0, 26))])
        out.append("".join(chars))
    return out


def _env_surfaces(name: str, member) -> list[str]:
    """Surfaces a member can have in an environment: canonical; f2 adds every alias kind."""
    if name != "f2_aliases":
        return [member.canonical]
    out = [member.canonical, *member.aliases]
    for maker in (truncation_alias, initialism_alias, vowel_drop_alias):
        alias = maker(member.canonical)
        if alias is not None:
            out.append(alias)
    return out


def _family(name: str):
    return FAMILIES.build(ComponentSpec(name=name))


def _cids(family) -> list[str]:
    return sorted(family.universe(WORLD_SEED))[:N_CATEGORIES]


def _make(name: str, instance_seed: int = INSTANCE_SEED, **kwargs):
    family = _family(name)
    return family.make_environment(
        env_id=f"{name}-x",
        split="test",
        category_ids=_cids(family),
        instance_seed=instance_seed,
        world_seed=WORLD_SEED,
        **kwargs,
    )


def fingerprint(env) -> str:
    """Hash of everything observable or hidden about an environment, except exclusion counts."""
    h = hashlib.sha256()
    spec = env._hidden_spec()
    spec.pop("n_excluded", None)
    spec.pop("n_excluded_by_category", None)
    h.update(json.dumps(spec, sort_keys=True, default=str).encode())
    h.update(env.salt.encode())
    probes = _strings(150, 3)
    for ctx in env.contexts():
        h.update(repr(ctx).encode())
        pool = env._answer_pool(ctx.question_id)
        for record in pool:
            h.update(repr(record).encode())
            for alias in env._aliases_of(ctx.question_id, record.canonical_id):
                h.update(alias.encode())
        queries = list(probes)
        for record in pool[:8]:
            queries.append(record.canonical_text)
        for x in queries:
            h.update(repr(env._resolve(ctx.question_id, x)).encode())
    return h.hexdigest()


@pytest.mark.parametrize("name", FAMILY_NAMES)
def test_default_leaves_fingerprint_unchanged(name):
    default = _make(name)
    explicit_empty = _make(name, exclude_members=frozenset())
    assert fingerprint(default) == PRE_EXCLUSION_FINGERPRINTS[name]
    assert fingerprint(explicit_empty) == PRE_EXCLUSION_FINGERPRINTS[name]
    assert default._hidden_spec()["n_excluded"] == 0


def _excluded_set(name: str, per_category: int = 5) -> tuple[frozenset[str], dict[str, list[str]]]:
    """Pick canonicals (and, for f2, a natural alias) from each category's universe."""
    family = _family(name)
    lexicon = family._lexicon(WORLD_SEED)
    chosen: dict[str, list[str]] = {}
    surfaces: set[str] = set()
    for cid in _cids(family):
        picks: list[str] = []
        for member in lexicon.categories[cid].members[:per_category]:
            picks.append(member.canonical)
            surfaces.add(member.canonical)
        for member in lexicon.categories[cid].members[per_category:]:
            if member.aliases:
                surfaces.add(member.aliases[0])
                picks.append(member.aliases[0])
                break
        chosen[cid] = picks
    return frozenset(surfaces), chosen


@pytest.mark.parametrize("name", FAMILY_NAMES)
def test_excluded_members_never_in_pool_and_never_matched(name):
    excluded, chosen = _excluded_set(name)
    env = _make(name, exclude_members=excluded)
    family = _family(name)
    lexicon = family._lexicon(WORLD_SEED)
    n_excluded = 0
    for ctx in env.contexts():
        dropped_ids = set()
        for member in lexicon.categories[ctx.question_id].members:
            hit = False
            for surface in _env_surfaces(name, member):
                if surface in excluded:
                    hit = True
            if hit:
                dropped_ids.add(f"{ctx.question_id}/{member.canonical}")
        n_excluded += len(dropped_ids)
        pool_ids = set()
        for record in env._answer_pool(ctx.question_id):
            pool_ids.add(record.canonical_id)
            assert 1 <= record.raw_reward <= 10
        assert not (pool_ids & dropped_ids)
        for surface in chosen[ctx.question_id]:
            truth = env._resolve(ctx.question_id, surface)
            if truth is not None:
                assert truth.canonical_id not in dropped_ids, (surface, truth)
    assert n_excluded > 0
    assert env._hidden_spec()["n_excluded"] == n_excluded


def test_excluded_canonical_submitted_exactly_returns_no_match_for_it():
    family = _family("f1_fuzzy")
    cid = _cids(family)[0]
    # Find a member that is in the default pool, then exclude it.
    base = _make("f1_fuzzy")
    record = base._answer_pool(cid)[0]
    assert base._resolve(cid, record.canonical_text).canonical_id == record.canonical_id
    env = _make("f1_fuzzy", exclude_members=frozenset({record.canonical_text}))
    truth = env._resolve(cid, record.canonical_text)
    assert truth is None or truth.canonical_id != record.canonical_id
    assert env._hidden_spec()["n_excluded"] == 1


def test_exclusion_applies_before_subsampling_and_rewards():
    excluded, _ = _excluded_set("f1_fuzzy", per_category=20)
    env = _make("f1_fuzzy", exclude_members=excluded)
    family = _family("f1_fuzzy")
    lexicon = family._lexicon(WORLD_SEED)
    spec = env._hidden_spec()
    for ctx in env.contexts():
        pool = env._answer_pool(ctx.question_id)
        eligible = 0
        for member in lexicon.categories[ctx.question_id].members:
            keep = True
            for surface in _env_surfaces("f1_fuzzy", member):
                if surface in excluded:
                    keep = False
            if keep:
                eligible += 1
        fraction = spec["pool_fraction"][ctx.question_id]
        # The pool fraction is applied to the post-exclusion eligible set.
        assert len(pool) == max(1, int(np.floor(fraction * eligible + 0.5)))
        # Rewards are computed on the post-exclusion pool, not on the full category.
        zipf_of = {}
        for member in lexicon.categories[ctx.question_id].members:
            zipf_of[f"{ctx.question_id}/{member.canonical}"] = member.zipf
        pool_zipfs = {}
        for record in pool:
            pool_zipfs[record.canonical_id] = zipf_of[record.canonical_id]
        expected = obscurity_reward(pool_zipfs)
        for record in pool:
            assert record.raw_reward == expected[record.canonical_id]
            assert 1 <= record.raw_reward <= 10
        assert spec["n_excluded_by_category"][ctx.question_id] == len(lexicon.categories[ctx.question_id].members) - eligible


def test_f2_alias_surface_excludes_its_member():
    family = _family("f2_aliases")
    lexicon = family._lexicon(WORLD_SEED)
    target = None
    for cid in _cids(family):
        for member in lexicon.categories[cid].members:
            if member.aliases:
                target = (cid, member)
                break
        if target:
            break
    assert target is not None
    cid, member = target
    env = _make("f2_aliases", exclude_members=frozenset({member.aliases[0]}))
    ids = set()
    for record in env._answer_pool(cid):
        ids.add(record.canonical_id)
    assert f"{cid}/{member.canonical}" not in ids
    assert env._hidden_spec()["n_excluded"] >= 1


def test_exclusion_surfaces_are_normalized_like_the_universe():
    family = _family("f1_fuzzy")
    cid = _cids(family)[0]
    record = _make("f1_fuzzy")._answer_pool(cid)[0]
    messy = frozenset({"  " + record.canonical_text.upper() + " "})
    env = _make("f1_fuzzy", exclude_members=messy)
    ids = set()
    for rec in env._answer_pool(cid):
        ids.add(rec.canonical_id)
    assert record.canonical_id not in ids


@pytest.mark.parametrize("name", FAMILY_NAMES)
def test_exclusion_is_deterministic(name):
    excluded, _ = _excluded_set(name)
    a = _make(name, exclude_members=excluded)
    b = _make(name, exclude_members=excluded)
    c = _make(name, instance_seed=INSTANCE_SEED + 1, exclude_members=excluded)
    assert fingerprint(a) == fingerprint(b)
    assert a._hidden_spec() == b._hidden_spec()
    assert fingerprint(a) != fingerprint(c)
    assert fingerprint(a) != fingerprint(_make(name))


def test_fully_excluded_category_has_empty_pool_and_rejects_everything():
    family = _family("f1_fuzzy")
    cid = _cids(family)[0]
    everything = set()
    for member in family._lexicon(WORLD_SEED).categories[cid].members:
        everything.add(member.canonical)
    env = _make("f1_fuzzy", exclude_members=frozenset(everything))
    assert env._answer_pool(cid) == []
    for x in ["bonos", "dog", next(iter(everything))]:
        assert env._resolve(cid, x) is None
    assert env._hidden_spec()["n_excluded_by_category"][cid] == len(everything)


def test_f1_member_flagged_only_by_an_unused_alias_is_kept():
    # f1 never matches natural aliases, so an alias-only flag is not a leakage path there.
    family = _family("f1_fuzzy")
    lexicon = family._lexicon(WORLD_SEED)
    for cid in _cids(family):
        for member in lexicon.categories[cid].members:
            if member.aliases:
                env = _make("f1_fuzzy", exclude_members=frozenset({member.aliases[0]}))
                assert env._hidden_spec()["n_excluded"] == 0
                return
    raise AssertionError("no member with an alias")
