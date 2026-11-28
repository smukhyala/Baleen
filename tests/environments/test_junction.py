"""f4 v4: ``junction`` ("none", the default, or "conditioned") of the synthetic world.

``"conditioned"`` Gibbs-resamples the letter on each side of the planted morpheme window from the
category chain given its neighbours. English-likeness is scored as in
``tests/environments/test_morpheme_source.py``: an add-one letter bigram fitted to the DEV pool
of the natural v2 lexicon only (no sealed confirmatory category).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

import baleen.environments.families  # noqa: F401  (registers the families)
from baleen.core.registry import FAMILIES
from baleen.core.types import ComponentSpec
from baleen.environments.lexicon import Lexicon, load_pooled_lexicon
from baleen.environments.synthetic import ALPHABET, sample_synthetic_world

V3: dict[str, object] = {"dose_mode": "replace", "match_lengths": True, "morpheme_source": "bigram"}
_START = 26
_END = 26


def _family(**params: object):
    return FAMILIES.build(ComponentSpec(name="f4_latent", params=dict(params)))


@lru_cache(maxsize=1)
def _english_logp() -> np.ndarray:
    counts = np.ones((27, 27), dtype=np.float64)
    lexicon = load_pooled_lexicon("dev")
    for category in lexicon.categories.values():
        for member in category.members:
            previous = _START
            for char in member.canonical.lower():
                if char in ALPHABET:
                    index = ALPHABET.index(char)
                    counts[previous, index] += 1.0
                    previous = index
            counts[previous, _END] += 1.0
    return np.log(counts / counts.sum(axis=1, keepdims=True))


@lru_cache(maxsize=16)
def _world(seed: int, p_shared: float, junction: str, n_categories: int = 12) -> Lexicon:
    return sample_synthetic_world(seed, n_categories=n_categories, p_shared=p_shared, junction=junction, **V3)


def _windows(word: str, morpheme: str) -> list[int]:
    starts: list[int] = []
    for start in range(len(word) - len(morpheme) + 1):
        if word[start : start + len(morpheme)] == morpheme:
            starts.append(start)
    return starts


def test_default_is_none_and_leaves_worlds_unchanged():
    for seed in (3, 8):
        default = sample_synthetic_world(seed, n_categories=6, p_shared=0.4, **V3)
        explicit = sample_synthetic_world(seed, n_categories=6, p_shared=0.4, junction="none", **V3)
        assert default == explicit
        assert "junction" not in default.hidden
        assert default.source == f"synthetic:{seed}:replace:matched:english:bigram"
        session1 = sample_synthetic_world(seed, n_categories=6, p_shared=0.4)
        assert session1 == sample_synthetic_world(seed, n_categories=6, p_shared=0.4, junction="none")
        assert set(session1.hidden) == {"morphemes", "p_shared", "rho", "has_morpheme"}


def test_family_records_junction_only_when_non_default():
    cids = sorted(_family(n_categories=8).universe(3))[:4]
    default = _family(n_categories=8, **V3)
    env = default.make_environment(env_id="x", split="train", category_ids=cids, instance_seed=1, world_seed=3)
    assert "junction" not in env._hidden_spec()["world"]
    conditioned = _family(n_categories=8, junction="conditioned", **V3)
    env = conditioned.make_environment(env_id="x", split="train", category_ids=cids, instance_seed=1, world_seed=3)
    assert env._hidden_spec()["world"]["junction"] == "conditioned"
    assert env._hidden_spec()["lexicon"] == "synthetic:3:replace:matched:english:bigram:junction-conditioned"


def test_invalid_junction_options_are_rejected():
    with pytest.raises(ValueError):
        sample_synthetic_world(3, n_categories=2, junction="both", **V3)
    with pytest.raises(ValueError):
        _family(junction="both", **V3)
    # Defined only for replace + bigram morphemes.
    with pytest.raises(ValueError):
        sample_synthetic_world(3, n_categories=2, junction="conditioned", dose_mode="replace", match_lengths=True)
    with pytest.raises(ValueError):
        sample_synthetic_world(3, n_categories=2, junction="conditioned", morpheme_source="bigram")
    with pytest.raises(ValueError):
        _family(junction="conditioned", dose_mode="insert", morpheme_source="bigram")


def test_conditioned_worlds_are_deterministic():
    a = sample_synthetic_world(11, n_categories=6, p_shared=0.4, junction="conditioned", **V3)
    b = sample_synthetic_world(11, n_categories=6, p_shared=0.4, junction="conditioned", **V3)
    assert a == b
    assert a.hidden["junction"] == "conditioned"
    assert a != sample_synthetic_world(11, n_categories=6, p_shared=0.4, **V3)
    unmatched = {"dose_mode": "replace", "morpheme_source": "bigram"}
    c = sample_synthetic_world(11, n_categories=6, p_shared=0.4, junction="conditioned", **unmatched)
    assert c == sample_synthetic_world(11, n_categories=6, p_shared=0.4, junction="conditioned", **unmatched)
    family_a = _family(n_categories=6, junction="conditioned", **V3)
    family_b = _family(n_categories=6, junction="conditioned", **V3)
    cids = sorted(family_a.universe(11))
    env_a = family_a.make_environment(env_id="x", split="train", category_ids=cids, instance_seed=5, world_seed=11)
    env_b = family_b.make_environment(env_id="x", split="train", category_ids=cids, instance_seed=5, world_seed=11)
    assert env_a._hidden_spec() == env_b._hidden_spec()
    for context in env_a.contexts():
        assert env_a._answer_pool(context.question_id) == env_b._answer_pool(context.question_id)


def test_nothing_planted_means_identical_to_none():
    for seed in (2, 9):
        assert _world(seed, 0.0, "conditioned").categories == _world(seed, 0.0, "none").categories


def _held(world: Lexicon) -> set[str]:
    """Every word in the world's uniqueness set: members and category heads."""
    held: set[str] = set()
    for cid in world.categories:
        held.add(world.categories[cid].question_text.removeprefix("Name a kind of "))
        for member in world.categories[cid].members:
            held.add(member.canonical)
    return held


def test_unplanted_members_are_identical_across_doses():
    """The junction stream never touches an unplanted member or shifts a base-word stream.

    Exactly as for ``junction="none"``, only a uniqueness collision can change an unplanted
    member: in one of the two worlds its first base word was taken, so its word there is held by
    another member or head of the other world (at length 3 the member may instead be a planted
    fallback). Collisions need short words, so overall the share kept matches the ``"none"``
    world's.
    """
    for seed in (2, 9):
        p0 = _world(seed, 0.0, "conditioned")
        held_p0 = _held(p0)
        for p in (0.15, 0.4):
            shares: dict[str, float] = {}
            for junction in ("none", "conditioned"):
                world = _world(seed, p, junction)
                held = _held(world)
                same = 0
                total = 0
                for cid in sorted(world.categories):
                    flags = world.hidden["has_morpheme"][cid]
                    members = world.categories[cid].members
                    before = p0.categories[cid].members
                    for j in range(len(members)):
                        if flags[j]:
                            continue
                        total += 1
                        word = members[j].canonical
                        old = before[j].canonical
                        if word == old:
                            same += 1
                        elif len(old) >= 4:
                            # Length 3 can also be a planted member that fell back after 200
                            # planted attempts (its base stream has moved on; see synthetic.py).
                            assert old in held or word in held_p0  # a uniqueness collision
                shares[junction] = same / total
            assert abs(shares["conditioned"] - shares["none"]) < 0.01
            assert shares["conditioned"] > 0.95


def test_planted_members_change_only_window_and_flanks():
    """A planted member differs from its ``"none"`` twin at most in the two flank letters."""
    local = 0
    total = 0
    for seed in (2, 9):
        p0 = _world(seed, 0.0, "conditioned")
        none = _world(seed, 0.4, "none")
        world = _world(seed, 0.4, "conditioned")
        for cid in sorted(world.categories):
            planted = world.hidden["planted"][cid]
            for j, member in enumerate(world.categories[cid].members):
                morpheme = planted[j]
                if not morpheme or len(member.canonical) < 6:
                    continue
                word = member.canonical
                old = p0.categories[cid].members[j].canonical
                twin = none.categories[cid].members[j].canonical
                assert len(word) == len(old)
                assert _windows(word, morpheme)
                total += 1
                for start in _windows(word, morpheme):
                    ok = True
                    for k in range(len(word)):
                        outside = k < start - 1 or k > start + len(morpheme)
                        if outside and (word[k] != old[k] or word[k] != twin[k]):
                            ok = False
                    if ok:
                        local += 1
                        break
    assert total > 200
    assert local / total > 0.97


def test_planted_coupled_across_doses():
    """A member planted at both doses with the same morpheme has the same word (no collisions)."""
    same = 0
    total = 0
    for seed in (2, 9):
        low = _world(seed, 0.15, "conditioned")
        high = _world(seed, 0.4, "conditioned")
        for cid in sorted(low.categories):
            for j, member in enumerate(low.categories[cid].members):
                morpheme = low.hidden["planted"][cid][j]
                if morpheme and morpheme == high.hidden["planted"][cid][j] and len(member.canonical) >= 6:
                    total += 1
                    same += member.canonical == high.categories[cid].members[j].canonical
    assert total > 50
    assert same / total > 0.97


def _junction_letter_logps(world: Lexicon) -> list[float]:
    """Letter-to-letter junction transitions (flank <-> morpheme edge) of planted members."""
    logp = _english_logp()
    out: list[float] = []
    for cid in sorted(world.categories):
        planted = world.hidden["planted"][cid]
        for j, member in enumerate(world.categories[cid].members):
            morpheme = planted[j]
            if not morpheme:
                continue
            word = member.canonical
            start = word.find(morpheme)
            stop = start + len(morpheme)
            if start > 0:
                out.append(float(logp[ALPHABET.index(word[start - 1]), ALPHABET.index(word[start])]))
            if stop < len(word):
                out.append(float(logp[ALPHABET.index(word[stop - 1]), ALPHABET.index(word[stop])]))
    return out


def _unplanted_logps(world: Lexicon) -> list[float]:
    logp = _english_logp()
    out: list[float] = []
    for cid in sorted(world.categories):
        flags = world.hidden["has_morpheme"][cid]
        for j, member in enumerate(world.categories[cid].members):
            if flags[j]:
                continue
            word = member.canonical
            for k in range(len(word) - 1):
                out.append(float(logp[ALPHABET.index(word[k]), ALPHABET.index(word[k + 1])]))
    return out


def test_conditioned_junctions_are_more_english_than_none():
    means: dict[str, float] = {}
    for junction in ("none", "conditioned"):
        values: list[float] = []
        for seed in (2, 9, 21):
            world = sample_synthetic_world(seed, n_categories=20, p_shared=0.4, junction=junction, **V3)
            values.extend(_junction_letter_logps(world))
        means[junction] = float(np.mean(values))
    unplanted: list[float] = []
    for seed in (2, 9, 21):
        unplanted.extend(_unplanted_logps(sample_synthetic_world(seed, n_categories=20, p_shared=0.4, **V3)))
    reference = float(np.mean(unplanted))
    assert means["conditioned"] > means["none"] + 0.3
    # Within 0.15 nats of an ordinary letter pair of an unplanted member.
    assert abs(means["conditioned"] - reference) < 0.15
