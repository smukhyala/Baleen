"""f4 v3: ``morpheme_source`` ("unigram", the default, or "bigram") of the synthetic world.

English-likeness is scored with an add-one letter bigram (start, 26 letters, end) fitted to the
canonicals of the natural v2 lexicon's DEV pool only (``load_pooled_lexicon("dev")``): no
sealed confirmatory category is used. It is independent of the wordfreq base model that the
bigram morphemes are drawn from.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

import baleen.environments.families  # noqa: F401  (registers the families)
from baleen.core.registry import FAMILIES
from baleen.core.types import ComponentSpec
from baleen.environments.lexicon import load_pooled_lexicon
from baleen.environments.synthetic import (
    ALPHABET,
    base_bigram_model,
    letter_chain,
    random_base_model,
    sample_synthetic_world,
)

REDESIGNED: dict[str, object] = {"dose_mode": "replace", "match_lengths": True}
_START = 26
_END = 26


def _family(name: str, **params: object):
    return FAMILIES.build(ComponentSpec(name=name, params=dict(params)))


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


def _pair_score(morpheme: str) -> float:
    """Mean log-probability of a morpheme's internal letter pairs (an infix: no start or end)."""
    logp = _english_logp()
    total = 0.0
    for k in range(len(morpheme) - 1):
        total += logp[ALPHABET.index(morpheme[k]), ALPHABET.index(morpheme[k + 1])]
    return total / (len(morpheme) - 1)


def _word_score(word: str) -> float:
    """Mean log-probability per transition with start and end (``scripts/f4_dose_diagnostic.py``)."""
    logp = _english_logp()
    previous = _START
    total = 0.0
    for char in word:
        index = ALPHABET.index(char)
        total += logp[previous, index]
        previous = index
    total += logp[previous, _END]
    return total / (len(word) + 1)


def test_default_is_unigram_and_leaves_worlds_unchanged():
    for seed in (3, 8):
        redesigned = sample_synthetic_world(seed, n_categories=6, p_shared=0.4, **REDESIGNED)
        explicit = sample_synthetic_world(seed, n_categories=6, p_shared=0.4, morpheme_source="unigram", **REDESIGNED)
        assert redesigned == explicit
        assert "morpheme_source" not in redesigned.hidden
        assert redesigned.source == f"synthetic:{seed}:replace:matched:english"
        session1 = sample_synthetic_world(seed, n_categories=6, p_shared=0.4)
        assert session1 == sample_synthetic_world(seed, n_categories=6, p_shared=0.4, morpheme_source="unigram")
        assert set(session1.hidden) == {"morphemes", "p_shared", "rho", "has_morpheme"}
        assert session1.source == f"synthetic:{seed}"


def test_family_records_morpheme_source_only_when_non_default():
    cids = sorted(_family("f4_latent", n_categories=8).universe(3))[:4]
    for params in ({}, dict(REDESIGNED)):
        default = _family("f4_latent", n_categories=8, **params)
        env = default.make_environment(env_id="x", split="train", category_ids=cids, instance_seed=1, world_seed=3)
        assert "morpheme_source" not in env._hidden_spec()["world"]
    bigram = _family("f4_latent", n_categories=8, morpheme_source="bigram", **REDESIGNED)
    env = bigram.make_environment(env_id="x", split="train", category_ids=cids, instance_seed=1, world_seed=3)
    assert env._hidden_spec()["world"]["morpheme_source"] == "bigram"
    assert env._hidden_spec()["lexicon"] == "synthetic:3:replace:matched:english:bigram"
    with pytest.raises(ValueError):
        _family("f4_latent", morpheme_source="trigram")
    with pytest.raises(ValueError):
        sample_synthetic_world(3, n_categories=2, morpheme_source="trigram")


def test_bigram_worlds_are_deterministic():
    a = sample_synthetic_world(11, n_categories=6, p_shared=0.4, morpheme_source="bigram", **REDESIGNED)
    b = sample_synthetic_world(11, n_categories=6, p_shared=0.4, morpheme_source="bigram", **REDESIGNED)
    assert a == b
    assert a.hidden["morpheme_source"] == "bigram"
    unigram = sample_synthetic_world(11, n_categories=6, p_shared=0.4, **REDESIGNED)
    assert a.hidden["morphemes"] != unigram.hidden["morphemes"]
    other = sample_synthetic_world(12, n_categories=6, p_shared=0.4, morpheme_source="bigram", **REDESIGNED)
    assert a.hidden["morphemes"] != other.hidden["morphemes"]
    family_a = _family("f4_latent", n_categories=6, morpheme_source="bigram", **REDESIGNED)
    family_b = _family("f4_latent", n_categories=6, morpheme_source="bigram", **REDESIGNED)
    cids = sorted(family_a.universe(11))
    env_a = family_a.make_environment(env_id="x", split="train", category_ids=cids, instance_seed=5, world_seed=11)
    env_b = family_b.make_environment(env_id="x", split="train", category_ids=cids, instance_seed=5, world_seed=11)
    assert env_a._hidden_spec() == env_b._hidden_spec()
    for context in env_a.contexts():
        assert env_a._answer_pool(context.question_id) == env_b._answer_pool(context.question_id)


@pytest.mark.parametrize("base_language", ["english", "random"])
def test_bigram_bank_keeps_length_range_and_uniqueness(base_language):
    for seed in range(6):
        world = sample_synthetic_world(
            seed, n_categories=1, morpheme_source="bigram", base_language=base_language, **REDESIGNED
        )
        bank = world.hidden["morphemes"]
        assert len(bank) == 12
        assert len(set(bank)) == 12
        for morpheme in bank:
            assert 2 <= len(morpheme) <= 4
            for char in morpheme:
                assert char in ALPHABET


def test_letter_chain_is_a_stochastic_matrix_with_its_stationary_distribution():
    bases = [base_bigram_model()[0], random_base_model(4)[0]]
    for base in bases:
        chain, stationary = letter_chain(base)
        assert chain.shape == (26, 26)
        assert np.allclose(chain.sum(axis=1), 1.0)
        assert abs(float(stationary.sum()) - 1.0) < 1e-12
        assert np.allclose(stationary @ chain, stationary, atol=1e-12)
        assert float(stationary.min()) > 0.0


def test_session1_options_with_bigram_route_to_v2_in_session1_draw_order():
    routed = sample_synthetic_world(7, n_categories=6, p_shared=0.0, morpheme_source="bigram")
    assert routed.source == "synthetic:7:insert:unmatched:english:bigram"
    assert routed.hidden["dose_mode"] == "insert"
    # With nothing planted, the v2 insert path draws exactly as the session-1 generator.
    assert routed.categories == sample_synthetic_world(7, n_categories=6, p_shared=0.0).categories


def test_bigram_morphemes_are_more_english_than_unigram_morphemes():
    means: dict[str, float] = {}
    for source in ("unigram", "bigram"):
        scores: list[float] = []
        for seed in range(20):
            world = sample_synthetic_world(5000 + seed, n_categories=1, morpheme_source=source, **REDESIGNED)
            for morpheme in world.hidden["morphemes"]:
                scores.append(_pair_score(morpheme))
        means[source] = float(np.mean(scores))
    # Measured: unigram -3.54, bigram -2.70 nats per pair (30 seeds).
    assert means["bigram"] > means["unigram"] + 0.4


def test_bigram_planted_members_are_more_english_than_unigram_planted_members():
    planted: dict[str, list[float]] = {"unigram": [], "bigram": []}
    unplanted: dict[str, list[float]] = {"unigram": [], "bigram": []}
    for source in ("unigram", "bigram"):
        for seed in range(3):
            world = sample_synthetic_world(6000 + seed, n_categories=8, p_shared=0.4, morpheme_source=source, **REDESIGNED)
            for cid, category in world.categories.items():
                flags = world.hidden["has_morpheme"][cid]
                for j, member in enumerate(category.members):
                    if flags[j]:
                        planted[source].append(_word_score(member.canonical))
                    else:
                        unplanted[source].append(_word_score(member.canonical))
    gap_unigram = float(np.mean(unplanted["unigram"]) - np.mean(planted["unigram"]))
    gap_bigram = float(np.mean(unplanted["bigram"]) - np.mean(planted["bigram"]))
    assert float(np.mean(planted["bigram"])) > float(np.mean(planted["unigram"])) + 0.1
    # Measured: gap 0.41 (unigram) vs 0.15 (bigram); the rest is the two splice junctions.
    assert gap_bigram < 0.6 * gap_unigram
