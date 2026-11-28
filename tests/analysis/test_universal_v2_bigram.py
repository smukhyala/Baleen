"""Tests for the opt-in bigram-matched reference of criterion v2 (``reference_model="bigram"``).

The default (``"unigram"``) must stay byte-identical; the pin below was computed with the code
committed before the option existed (c79fa48).
"""

import hashlib

import numpy as np
import pytest

from baleen.analysis.structure import (
    REFERENCE_MODELS,
    bigram_matched_reference,
    bigram_transitions,
    universal_claim_table_v2,
    universal_claim_test_v2,
)
from baleen.generators.candidate import ALPHABET

START = len(ALPHABET)
END = len(ALPHABET)


def _index(ch: str) -> int:
    return ALPHABET.index(ch)


# --- the default is unchanged --------------------------------------------------------


def _pinned_world():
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


def test_default_reference_output_is_byte_identical_to_the_pre_option_code():
    expected = "0fdf76c8e26cedcbcfce055a4e68f4009d9bd3ecbbf21d9cbd67c855c19e21e5"
    for kwargs in ({}, {"reference_model": "unigram"}):
        outcome_fn, strings = _pinned_world()
        found = outcome_fn(strings)
        table = universal_claim_table_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(7), **kwargs)
        assert hashlib.sha256(table.write_csv().encode()).hexdigest() == expected


def test_reference_models_and_bad_names():
    assert REFERENCE_MODELS[:2] == ("unigram", "bigram")  # B5 appended bigram_loo, bigram_lofo
    outcome_fn, strings = _pinned_world()
    found = outcome_fn(strings)
    with pytest.raises(ValueError):
        universal_claim_table_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(1), reference_model="trigram")


# --- the bigram model and sampler ----------------------------------------------------


def test_bigram_transitions_counts_start_pairs_and_end():
    t = bigram_transitions(["ab", "abc"], pseudocount=0.0, prior_strength=0.0)
    assert t.shape == (27, 27)
    assert t[START, _index("a")] == pytest.approx(1.0)
    assert t[_index("a"), _index("b")] == pytest.approx(1.0)
    assert t[_index("b"), _index("c")] == pytest.approx(0.5)
    assert t[_index("b"), END] == pytest.approx(0.5)
    assert t[_index("c"), END] == pytest.approx(1.0)
    assert float(t[_index("z")].sum()) == 0.0  # never visited, unreachable
    smoothed = bigram_transitions(["ab", "abc"])
    # Unigram backoff: an unseen pair gets prior_strength * b(y) / (n(x) + prior_strength).
    # b counts letters a2 b2 c1 plus END 2, each + 0.5 over 27 symbols: total 7 + 13.5 = 20.5.
    assert smoothed[_index("a"), _index("c")] == pytest.approx((1.5 / 20.5) / (2 + 1))
    assert smoothed[START, END] == 0.0  # the empty string is impossible
    for row in range(27):
        assert float(smoothed[row].sum()) == pytest.approx(1.0)


def test_bigram_transitions_rejects_bad_input():
    with pytest.raises(ValueError):
        bigram_transitions([""])
    with pytest.raises(ValueError):
        bigram_transitions(["aB"])
    with pytest.raises(ValueError):
        bigram_transitions([], pseudocount=0.0)
    with pytest.raises(ValueError):
        bigram_transitions(["ab"], pseudocount=-1.0)
    with pytest.raises(ValueError):
        bigram_transitions(["ab"], prior_strength=-1.0)


def test_bigram_reference_is_exactly_length_conditioned():
    # Without smoothing, "ab"/"abc" allow exactly one string of each length.
    out = bigram_matched_reference(["abc", "ab"], np.random.default_rng(0), per_string=5, pseudocount=0.0, prior_strength=0.0)
    assert out == ["ab"] * 5 + ["abc"] * 5  # sorted input order, per_string draws each
    alternating = bigram_matched_reference(["abab", "baba"], np.random.default_rng(1), per_string=50, pseudocount=0.0, prior_strength=0.0)
    for s in alternating:
        assert s == "abab" or s == "baba"
    assert "abab" in alternating and "baba" in alternating


def test_bigram_reference_lengths_counts_and_determinism():
    strings = ["tion", "there", "an", "ingot", "stone"]
    a = bigram_matched_reference(strings, np.random.default_rng(5), per_string=7)
    b = bigram_matched_reference(list(reversed(strings)), np.random.default_rng(5), per_string=7)
    assert a == b  # input order does not matter
    lengths = []
    for s in sorted(strings):
        for _ in range(7):
            lengths.append(len(s))
    observed = []
    for s in a:
        observed.append(len(s))
    assert observed == lengths
    with pytest.raises(ValueError):
        bigram_matched_reference(strings, None)
    with pytest.raises(ValueError):
        bigram_matched_reference(strings, np.random.default_rng(0), per_string=0)


# --- a world where acceptance depends only on letter bigrams -------------------------


def _successor(rng: np.random.Generator) -> dict[str, str]:
    order = rng.permutation(len(ALPHABET))
    succ: dict[str, str] = {}
    for i in range(len(ALPHABET)):
        succ[ALPHABET[int(order[i])]] = ALPHABET[int(order[(i + 1) % len(ALPHABET)])]
    return succ


def _chain_strings(rng: np.random.Generator, n: int, succ: dict[str, str], p_follow: float) -> list[str]:
    """Strings of length 4-7 that follow the successor map with probability ``p_follow``."""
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
    """Each (string, category, instance) accepts w.p. 0.6 x the share of its pairs that follow ``succ``."""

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


def test_bigram_reference_neutralizes_a_pure_letter_pair_advantage():
    # Found strings follow a hidden successor map, so they carry many "good" letter pairs, while
    # their single-letter distribution is close to uniform. Acceptance depends only on pairs.
    # The unigram reference is fooled; the bigram reference must absorb the advantage.
    categories = []
    for i in range(30):
        categories.append(f"c{i:02d}")
    unigram_runs = 0
    bigram_runs = 0
    bigram_strings = 0
    n_seeds = 40
    for seed in range(n_seeds):
        rng = np.random.default_rng(50_000 + seed)
        succ = _successor(rng)
        outcome_fn = _bigram_world(rng, categories, succ)
        found = outcome_fn(_chain_strings(rng, 20, succ, 0.8))
        if universal_claim_test_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(seed)) != []:
            unigram_runs += 1
        claimed = universal_claim_test_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(seed), reference_model="bigram")
        if claimed != []:
            bigram_runs += 1
        bigram_strings += len(claimed)
    assert unigram_runs / n_seeds >= 0.9  # the unigram reference is fooled
    assert bigram_runs / n_seeds <= 0.05  # the bigram reference is not
    assert bigram_strings <= 2


def test_bigram_reference_still_detects_a_planted_universal_string():
    rng = np.random.default_rng(11)
    categories = []
    for i in range(12):
        categories.append(f"c{i:02d}")
    planted = "bonos"
    outcome_fn = _bigram_world(rng, categories, _successor(np.random.default_rng(3)))

    def with_plant(strings: list[str]) -> dict[str, dict[str, list[bool]]]:
        out = outcome_fn(strings)
        for s in strings:
            if s == planted:
                per_category = {}
                for c in categories:
                    per_category[c] = list(rng.random(3) < 0.97)
                out[s] = per_category
        return out

    others = _chain_strings(rng, 19, _successor(np.random.default_rng(3)), 0.3)
    found = with_plant([*others, planted])
    claimed = universal_claim_test_v2(found, outcome_fn=with_plant, rng=np.random.default_rng(12), reference_model="bigram")
    assert claimed == [planted]


# --- family-wise error under simulated independent nulls (bigram reference) -----------


def test_bigram_fwer_on_exchangeable_nulls_with_category_heterogeneity():
    # As the v2 unigram test: acceptance depends on the category and instance noise only.
    false_claims = 0
    n_seeds = 200
    for seed in range(n_seeds):
        rng = np.random.default_rng(60_000 + seed)
        n_categories = int(rng.integers(6, 41))
        categories = []
        easiness: dict[str, float] = {}
        for i in range(n_categories):
            c = f"c{i:02d}"
            categories.append(c)
            easiness[c] = float(rng.beta(1.0, 3.0))

        def outcome_fn(strings, rng=rng, categories=categories, easiness=easiness):
            out = {}
            for s in strings:
                per_category = {}
                for c in categories:
                    per_category[c] = list(rng.random(3) < easiness[c])
                out[s] = per_category
            return out

        found = outcome_fn(_chain_strings(rng, 20, _successor(rng), 0.5))
        if universal_claim_test_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(seed), reference_model="bigram") != []:
            false_claims += 1
    assert false_claims / n_seeds <= 0.05


def test_bigram_fwer_at_the_null_boundary_with_a_fixed_threshold():
    # Boundary of H0 (as the v2 test): p_s equals the floor and the bigram reference never
    # accepts, so threshold = floor = tau. Bonferroni must hold.
    tau = 0.3
    categories = []
    for i in range(12):
        categories.append(f"c{i:02d}")
    false_claims = 0
    n_seeds = 300
    for seed in range(n_seeds):
        rng = np.random.default_rng(70_000 + seed)
        strings = _chain_strings(rng, 20, _successor(rng), 0.5)
        found = {}
        for s in strings:
            per_category = {}
            for c in categories:
                per_category[c] = [bool(rng.random() < tau)]
            found[s] = per_category

        def never(batch, categories=categories):
            out = {}
            for s in batch:
                per_category = {}
                for c in categories:
                    per_category[c] = [False]
                out[s] = per_category
            return out

        if universal_claim_test_v2(found, outcome_fn=never, rng=np.random.default_rng(seed), min_threshold=tau, reference_model="bigram") != []:
            false_claims += 1
    assert false_claims / n_seeds <= 0.05
