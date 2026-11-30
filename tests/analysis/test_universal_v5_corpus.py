"""Tests for the opt-in independent-corpus reference of criterion v2 (Agent B6).

``reference_model`` in ``CORPUS_REFERENCE_MODELS`` draws the reference from an n-gram model fitted
on a caller-supplied INDEPENDENT corpus (e.g. strings discovered in other worlds), never on the
tested strings. Every pre-existing model must stay byte-identical; the pins below were computed
with the code committed before this option existed (c1f9f04).
"""

import hashlib
from collections import Counter

import numpy as np
import pytest

from baleen.analysis.structure import (
    CORPUS_ORDERS,
    CORPUS_REFERENCE_MODELS,
    REFERENCE_MODELS,
    corpus_ngram_reference,
    trigram_transitions,
    universal_claim_table_v2,
    universal_claim_test_v2,
)
from baleen.generators.candidate import ALPHABET

# --- the existing options are unchanged ----------------------------------------------


def _pinned_world():
    # The same world as B4's and B5's pins.
    rng = np.random.default_rng(424243)
    categories = []
    for i in range(15):
        categories.append(f"c{i:02d}")

    def outcome_fn(strings):
        out = {}
        for s in strings:
            out[s] = {}
            for c in categories:
                p = 0.1 + 0.6 * (s.count("e") + s.count("t")) / len(s)
                out[s][c] = list(rng.random(3) < p)
        return out

    strings = []
    for i in range(20):
        length = 3 + i % 6
        chars = []
        for j in rng.integers(0, 26, size=length):
            chars.append(ALPHABET[int(j)])
        strings.append("".join(chars))
    return outcome_fn, strings


PINS = {
    "default": "0fdf76c8e26cedcbcfce055a4e68f4009d9bd3ecbbf21d9cbd67c855c19e21e5",
    "unigram": "0fdf76c8e26cedcbcfce055a4e68f4009d9bd3ecbbf21d9cbd67c855c19e21e5",
    "bigram": "1fb5f52de51e90f9291d498ef92a4c73de63a3782db3ec8ed5ec173a15fd4cb8",
    "bigram_loo": "e7e39db8960269cc40d0b2bcc510def7c5d53c057df36f822d6d9f61593792dd",
    "bigram_lofo": "e7e39db8960269cc40d0b2bcc510def7c5d53c057df36f822d6d9f61593792dd",
    "bigram_lolo": "89f24e6dc784160ec2aeab6822a51aec99368a7c1e6c065d1f915af83256a25c",
}


@pytest.mark.parametrize("name", sorted(PINS))
def test_every_existing_reference_is_byte_identical_to_the_pre_option_code(name):
    kwargs = {} if name == "default" else {"reference_model": name}
    outcome_fn, strings = _pinned_world()
    found = outcome_fn(strings)
    table = universal_claim_table_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(7), **kwargs)
    assert hashlib.sha256(table.write_csv().encode()).hexdigest() == PINS[name]


def test_corpus_models_are_a_separate_additive_tuple():
    assert REFERENCE_MODELS == ("unigram", "bigram", "bigram_loo", "bigram_lofo", "bigram_lolo")
    assert CORPUS_REFERENCE_MODELS == ("corpus_unigram", "corpus_bigram", "corpus_trigram")
    assert CORPUS_ORDERS == {"corpus_unigram": 1, "corpus_bigram": 2, "corpus_trigram": 3}


def test_the_corpus_is_required_by_corpus_models_and_rejected_by_the_others():
    outcome_fn, strings = _pinned_world()
    found = outcome_fn(strings)
    for model in CORPUS_REFERENCE_MODELS:
        with pytest.raises(ValueError):
            universal_claim_table_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(1), reference_model=model)
    for model in REFERENCE_MODELS:
        with pytest.raises(ValueError):
            universal_claim_table_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(1), reference_model=model, reference_corpus=["abc"])
    with pytest.raises(ValueError):
        universal_claim_table_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(1), reference_model="corpus_bigram", reference_corpus=[])
    with pytest.raises(ValueError):
        universal_claim_table_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(1), reference_model="trigram", reference_corpus=["abc"])


# --- the sampler ----------------------------------------------------------------------------


def test_trigram_support_is_exact_where_the_bigram_mixes_pairs():
    corpus = ["abc", "dbe"]
    tri = corpus_ngram_reference(["xyz"], np.random.default_rng(0), corpus, per_string=400, order=3, pseudocount=0.0, prior_strength=0.0)
    bi = corpus_ngram_reference(["xyz"], np.random.default_rng(0), corpus, per_string=400, order=2, pseudocount=0.0, prior_strength=0.0)
    assert set(tri) == {"abc", "dbe"}
    assert set(bi) == {"abc", "abe", "dbc", "dbe"}  # the pair "b -> ?" no longer remembers "a" or "d"


@pytest.mark.parametrize("order", [2, 3])
def test_draws_follow_the_corpus_frequencies_given_the_length(order):
    corpus = ["ab", "ab", "ab", "cd", "xyz"]  # "xyz" has another length and must not appear
    draws = corpus_ngram_reference(["qq"], np.random.default_rng(4), corpus, per_string=4000, order=order, pseudocount=0.0, prior_strength=0.0)
    counts = Counter(draws)
    assert set(counts) == {"ab", "cd"}
    assert abs(counts["ab"] / 4000 - 0.75) < 0.03


def test_unigram_order_uses_the_corpus_letters_only():
    draws = corpus_ngram_reference(["zzzz", "qqq"], np.random.default_rng(2), ["abab", "ba"], per_string=50, order=1, pseudocount=0.0)
    letters = set()
    for s in draws:
        for ch in s:
            letters.add(ch)
    assert letters == {"a", "b"}


@pytest.mark.parametrize("order", [1, 2, 3])
def test_the_draws_depend_on_the_tested_strings_only_through_their_lengths(order):
    corpus = ["tion", "there", "an", "ingot", "stone", "ere", "the"]
    a = corpus_ngram_reference(["abc", "defg", "hi"], np.random.default_rng(9), corpus, per_string=7, order=order)
    b = corpus_ngram_reference(["pqrs", "kl", "xyz"], np.random.default_rng(9), corpus, per_string=7, order=order)
    # sorted: (abc, defg, hi) and (kl, pqrs, xyz) -> lengths (3, 4, 2) vs (2, 4, 3): different order
    c = corpus_ngram_reference(["pqr", "stuv", "wx"], np.random.default_rng(9), corpus, per_string=7, order=order)
    assert a == c  # same sorted length sequence (3, 4, 2): identical draws
    assert sorted(len(s) for s in a) == sorted(len(s) for s in b)
    lengths = []
    for s in sorted(["abc", "defg", "hi"]):
        for _ in range(7):
            lengths.append(len(s))
    observed = []
    for s in a:
        observed.append(len(s))
    assert observed == lengths
    reordered = corpus_ngram_reference(["hi", "defg", "abc"], np.random.default_rng(9), list(reversed(corpus)), per_string=7, order=order)
    assert reordered == a  # neither the tested order nor the corpus order matters


def test_trigram_transitions_rows_and_smoothing():
    t = trigram_transitions(["the", "there", "tion"])
    start = 26
    assert t.shape == (27, 27, 27)
    assert t[start, start, 26] == 0.0  # the empty string is impossible
    sums = t.sum(axis=2)
    assert np.allclose(sums, 1.0)  # with smoothing every context has a distribution
    assert np.all(t[start, start, :26] > 0.0)  # unseen first letters keep backoff mass
    ml = trigram_transitions(["the", "there", "tion"], pseudocount=0.0, prior_strength=0.0)
    t_index = ALPHABET.index("t")
    h_index = ALPHABET.index("h")
    assert ml[start, t_index, h_index] == pytest.approx(2 / 3)
    assert ml[ALPHABET.index("q"), ALPHABET.index("q")].sum() == 0.0  # never visited: unreachable


def test_corpus_reference_errors():
    with pytest.raises(ValueError):
        corpus_ngram_reference(["abc"], None, ["abc"])
    with pytest.raises(ValueError):
        corpus_ngram_reference(["abc"], np.random.default_rng(0), ["abc"], per_string=0)
    with pytest.raises(ValueError):
        corpus_ngram_reference(["abc"], np.random.default_rng(0), ["abc"], order=4)
    with pytest.raises(ValueError):
        corpus_ngram_reference(["abc"], np.random.default_rng(0), [])
    with pytest.raises(ValueError):
        corpus_ngram_reference(["abc"], np.random.default_rng(0), None)
    with pytest.raises(ValueError):  # an unsmoothed corpus without length-4 strings
        corpus_ngram_reference(["abcd"], np.random.default_rng(0), ["abc", "dbe"], order=3, pseudocount=0.0, prior_strength=0.0)
    with pytest.raises(ValueError):
        corpus_ngram_reference(["abc"], np.random.default_rng(0), ["ab1"])


@pytest.mark.parametrize("model", CORPUS_REFERENCE_MODELS)
def test_the_table_uses_exactly_the_corpus_draws(model):
    outcome_fn, strings = _pinned_world()
    found = outcome_fn(strings)
    corpus = ["tion", "there", "an", "ingot", "stone", "ere", "the", "rine"]
    seen: list[list[str]] = []

    def recording(batch):
        seen.append(list(batch))
        return outcome_fn(batch)

    universal_claim_table_v2(found, outcome_fn=recording, rng=np.random.default_rng(3), reference_model=model, reference_corpus=corpus)
    draws = corpus_ngram_reference(sorted(found), np.random.default_rng(3), corpus, per_string=20, order=CORPUS_ORDERS[model])
    expected = []
    for s in draws:
        if s not in expected:
            expected.append(s)
    assert seen == [expected]


# --- behaviour in toy worlds -------------------------------------------------------------------


def _random_strings(rng: np.random.Generator, n: int, low: int, high: int) -> list[str]:
    out = []
    for _ in range(n):
        chars = []
        for j in rng.integers(0, len(ALPHABET), size=int(rng.integers(low, high + 1))):
            chars.append(ALPHABET[int(j)])
        out.append("".join(chars))
    return out


def _successor(rng: np.random.Generator) -> dict[str, str]:
    order = rng.permutation(len(ALPHABET))
    succ: dict[str, str] = {}
    for i in range(len(ALPHABET)):
        succ[ALPHABET[int(order[i])]] = ALPHABET[int(order[(i + 1) % len(ALPHABET)])]
    return succ


def _chain_strings(rng: np.random.Generator, n: int, succ: dict[str, str], p_follow: float) -> list[str]:
    out = []
    for _ in range(n):
        length = int(rng.integers(4, 8))
        chars = [ALPHABET[int(rng.integers(0, len(ALPHABET)))]]
        while len(chars) < length:
            if rng.random() < p_follow:
                chars.append(succ[chars[-1]])
            else:
                chars.append(ALPHABET[int(rng.integers(0, len(ALPHABET)))])
        out.append("".join(chars))
    return out


def _bigram_world(rng: np.random.Generator, categories: list[str], succ: dict[str, str]):
    """Acceptance depends only on the share of letter pairs that follow ``succ`` (B4's world)."""

    def outcome_fn(strings: list[str]) -> dict[str, dict[str, list[bool]]]:
        out: dict[str, dict[str, list[bool]]] = {}
        for s in strings:
            good = 0
            for i in range(len(s) - 1):
                if succ[s[i]] == s[i + 1]:
                    good += 1
            p = 0.6 * good / (len(s) - 1)
            per_category: dict[str, list[bool]] = {}
            for c in categories:
                per_category[c] = list(rng.random(3) < p)
            out[s] = per_category
        return out

    return outcome_fn


def _substring_world(rng: np.random.Generator, categories: list[str], planted: str, p_hit: float, p_base: float):
    """Each (string, category, instance) accepts w.p. ``p_hit`` if ``planted`` is a substring, else ``p_base``."""

    def outcome_fn(strings: list[str]) -> dict[str, dict[str, list[bool]]]:
        out: dict[str, dict[str, list[bool]]] = {}
        for s in strings:
            p = p_hit if planted in s else p_base
            per_category: dict[str, list[bool]] = {}
            for c in categories:
                per_category[c] = list(rng.random(3) < p)
            out[s] = per_category
        return out

    return outcome_fn


def test_an_independent_corpus_with_the_shared_pair_structure_neutralizes_a_pair_advantage():
    # The letter-pair advantage is shared by every string of the world (the "English" analogue).
    # An independent corpus drawn from the same chain carries it, so its bigram absorbs it.
    categories = []
    for i in range(30):
        categories.append(f"c{i:02d}")
    runs = 0
    n_seeds = 40
    for seed in range(n_seeds):
        rng = np.random.default_rng(50_000 + seed)  # B4's world seeds (unigram is fooled in >= 90%)
        succ = _successor(rng)
        outcome_fn = _bigram_world(rng, categories, succ)
        found = outcome_fn(_chain_strings(rng, 20, succ, 0.8))
        corpus = _chain_strings(rng, 400, succ, 0.8)
        claimed = universal_claim_test_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(seed), reference_model="corpus_bigram", reference_corpus=corpus)
        if claimed != []:
            runs += 1
    assert runs / n_seeds <= 0.05


def test_a_planted_family_is_detected_when_the_corpus_does_not_contain_it():
    # B5's known limitation: every tested-set bigram (even leave-family-out) loses a planted family,
    # because the pooled same-length threshold copies it from other tested strings' models. A corpus
    # from elsewhere (here: random strings, no "qor") cannot copy it.
    categories = []
    for i in range(20):
        categories.append(f"c{i:02d}")
    family = ["qorv", "qora", "xqor"]
    detected = 0
    false_claims = 0
    n_seeds = 30
    for seed in range(n_seeds):
        rng = np.random.default_rng(90_000 + seed)
        outcome_fn = _substring_world(rng, categories, "qor", 0.9, 0.05)
        tested = list(family)
        for s in _random_strings(rng, 17, 3, 5):
            if "qor" not in s and s not in tested:
                tested.append(s)
        corpus = []
        for s in _random_strings(rng, 400, 3, 5):
            if "qor" not in s:
                corpus.append(s)
        claimed = universal_claim_test_v2(outcome_fn(tested), outcome_fn=outcome_fn, rng=np.random.default_rng(seed), reference_model="corpus_bigram", reference_corpus=corpus)
        hit = False
        for s in claimed:
            if s in family:
                hit = True
            else:
                false_claims += 1
        if hit:
            detected += 1
    assert detected / n_seeds >= 0.9
    assert false_claims <= 1


def test_a_corpus_that_contains_the_planted_family_absorbs_it():
    # The flip side: the reference is only as independent as its corpus. If the corpus itself
    # carries the planted substring at the tested strings' rate, the family is not claimed.
    categories = []
    for i in range(20):
        categories.append(f"c{i:02d}")
    family = ["qorv", "qora", "xqor"]
    detected = 0
    n_seeds = 30
    for seed in range(n_seeds):
        rng = np.random.default_rng(90_000 + seed)
        outcome_fn = _substring_world(rng, categories, "qor", 0.9, 0.05)
        tested = list(family)
        for s in _random_strings(rng, 17, 3, 5):
            if "qor" not in s and s not in tested:
                tested.append(s)
        corpus = []
        for _ in range(60):
            corpus.extend(family)
        claimed = universal_claim_test_v2(outcome_fn(tested), outcome_fn=outcome_fn, rng=np.random.default_rng(seed), reference_model="corpus_trigram", reference_corpus=corpus)
        for s in claimed:
            if s in family:
                detected += 1
                break
    assert detected / n_seeds <= 0.1
