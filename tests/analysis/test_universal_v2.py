"""Tests for the v2 universal-string criterion (review M5).

v1 (``universal_claim_table``) is kept unchanged; its tests live in ``test_structure.py``.
"""

import numpy as np
import polars as pl
import pytest

from baleen.analysis.structure import (
    category_acceptance,
    frequency_matched_reference,
    letter_distribution,
    universal_claim_table_v2,
    universal_claim_test,
    universal_claim_test_v2,
)
from baleen.generators.candidate import ALPHABET


def _strings(rng: np.random.Generator, n: int, probs: np.ndarray, min_len: int = 4, max_len: int = 7) -> list[str]:
    out = []
    for _ in range(n):
        length = int(rng.integers(min_len, max_len + 1))
        chars = []
        for i in rng.choice(len(ALPHABET), size=length, p=probs):
            chars.append(ALPHABET[int(i)])
        out.append("".join(chars))
    return out


def _uniform() -> np.ndarray:
    return np.full(len(ALPHABET), 1.0 / len(ALPHABET))


def _world(
    rng: np.random.Generator,
    categories: list[str],
    n_instances: int,
    p_of,
):
    """An ``outcome_fn``: each (string, category, instance) accepts independently w.p. p_of(s, c)."""

    def outcome_fn(strings: list[str]) -> dict[str, dict[str, list[bool]]]:
        out: dict[str, dict[str, list[bool]]] = {}
        for s in strings:
            per_category: dict[str, list[bool]] = {}
            for c in categories:
                p = p_of(s, c)
                per_category[c] = list(rng.random(n_instances) < p)
            out[s] = per_category
        return out

    return outcome_fn


# --- per-category counting --------------------------------------------------------


def test_category_acceptance_is_a_strict_majority_of_observed_instances():
    assert category_acceptance([True, True, False]) == (pytest.approx(2 / 3), True)
    assert category_acceptance([True, False, False]) == (pytest.approx(1 / 3), False)
    assert category_acceptance([True, False]) == (pytest.approx(0.5), False)  # tie is not a majority
    assert category_acceptance([True, None, None]) == (pytest.approx(1.0), True)
    assert category_acceptance([None, None]) == (None, None)
    assert category_acceptance([]) == (None, None)
    assert category_acceptance([True, False, False], share_cut=0.0) == (pytest.approx(1 / 3), True)


def test_v2_counts_categories_not_instances():
    # 3 categories x 5 instances. v1 would see n = 15 trials; v2 sees n = 3 categories.
    found = {
        "abcd": {
            "c1": [True, True, True, True, True],
            "c2": [True, True, True, False, False],  # 3/5 -> accepted
            "c3": [True, True, False, False, False],  # 2/5 -> not accepted
        },
        "wxyz": {
            "c1": [True, False, None, None, None],  # tie on observed -> not accepted
            "c2": [None, None, None, None, None],  # unobserved -> excluded
            "c3": [False, False, False, False, False],
        },
    }
    reference = {}
    for i in range(30):
        reference[f"r{i:03d}"[:4]] = {"c1": [False] * 5, "c2": [False] * 5, "c3": [False] * 5}
    table = universal_claim_table_v2(found, reference, min_ref=1)
    row = table.filter(pl.col("string") == "abcd")
    assert row["k"][0] == 2
    assert row["n"][0] == 3
    assert row["rate"][0] == pytest.approx(2 / 3)
    assert row["mean_share"][0] == pytest.approx((1.0 + 0.6 + 0.4) / 3)
    other = table.filter(pl.col("string") == "wxyz")
    assert other["k"][0] == 0
    assert other["n"][0] == 2
    assert other["mean_share"][0] == pytest.approx(0.25)


def test_v2_many_instances_of_few_categories_cannot_manufacture_a_claim():
    # A string accepted on every instance of 2 of 9 categories: 10/45 "trials" for v1, but only
    # 2/9 categories for v2. Against a never-accepting reference v1 claims it; v2 must not.
    categories = []
    for i in range(9):
        categories.append(f"c{i}")
    found_v2: dict[str, dict[str, list[bool]]] = {"bonos": {}}
    for i, c in enumerate(categories):
        found_v2["bonos"][c] = [i < 2] * 5
    reference_v2: dict[str, dict[str, list[bool]]] = {}
    rng = np.random.default_rng(3)
    for s in _strings(rng, 60, _uniform(), 5, 5):
        reference_v2[s] = {}
        for c in categories:
            reference_v2[s][c] = [False] * 5
    found_v1 = {"bonos": []}
    for c in categories:
        found_v1["bonos"].extend(found_v2["bonos"][c])
    reference_v1 = {}
    for s in reference_v2:
        reference_v1[s] = [False] * 45
    assert universal_claim_test(found_v1, reference_v1) == ["bonos"]  # the v1 failure mode
    assert universal_claim_test_v2(found_v2, reference_v2) == []


# --- the minimum-threshold floor ----------------------------------------------------


def test_v2_floor_is_enforced_when_the_reference_never_accepts():
    categories = []
    for i in range(8):
        categories.append(f"c{i}")
    rng = np.random.default_rng(4)
    reference: dict[str, dict[str, list[bool]]] = {}
    for s in _strings(rng, 40, _uniform(), 5, 5):
        reference[s] = {}
        for c in categories:
            reference[s][c] = [False]
    found: dict[str, dict[str, list[bool]]] = {"aaaaa": {}, "bbbbb": {}}
    for i, c in enumerate(categories):
        found["aaaaa"][c] = [i < 1]  # 1/8 categories: rate equals the floor
        found["bbbbb"][c] = [True]  # 8/8 categories
    table = universal_claim_table_v2(found, reference)
    assert table["ref_threshold"].to_list() == [0.0, 0.0]
    assert table["floor"].to_list() == pytest.approx([1 / 8, 1 / 8])
    assert table["threshold"].to_list() == pytest.approx([1 / 8, 1 / 8])
    assert universal_claim_test_v2(found, reference) == ["bbbbb"]

    custom = universal_claim_table_v2(found, reference, min_threshold=0.9)
    assert custom["threshold"].to_list() == pytest.approx([0.9, 0.9])
    assert not any(custom["universal"].to_list())
    with pytest.raises(ValueError):
        universal_claim_table_v2(found, reference, min_threshold=0.0)
    with pytest.raises(ValueError):
        universal_claim_table_v2(found, reference, min_threshold=-0.1)


def test_v2_threshold_never_below_floor_and_floor_tracks_observed_categories():
    rng = np.random.default_rng(5)
    categories = ["c0", "c1", "c2", "c3", "c4"]
    outcome_fn = _world(rng, categories, 3, lambda s, c: 0.3)
    found = outcome_fn(_strings(rng, 20, _uniform()))
    found["zzzz"] = {"c0": [True], "c1": [None]}  # c1 unobserved for this string only
    table = universal_claim_table_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(6))
    assert table["floor"].unique().to_list() == pytest.approx([1 / 5])
    for threshold, floor in zip(table["threshold"].to_list(), table["floor"].to_list(), strict=True):
        if threshold is not None:
            assert threshold >= floor


# --- frequency-matched reference ----------------------------------------------------


def test_frequency_matched_reference_matches_lengths_and_letters():
    found = ["abab", "aab", "bbbbbb"]
    ref = frequency_matched_reference(found, np.random.default_rng(0), per_string=7, pseudocount=0.0)
    assert len(ref) == 21
    lengths = []
    for s in ref:
        lengths.append(len(s))
        assert set(s) <= {"a", "b"}
    assert sorted(lengths) == sorted([3] * 7 + [4] * 7 + [6] * 7)
    again = frequency_matched_reference(list(reversed(found)), np.random.default_rng(0), per_string=7, pseudocount=0.0)
    assert again == ref  # input order does not matter
    probs = letter_distribution(found, pseudocount=0.5)
    assert probs.sum() == pytest.approx(1.0)
    assert probs[ALPHABET.index("c")] > 0.0
    with pytest.raises(ValueError):
        letter_distribution(["ab1"])
    with pytest.raises(ValueError):
        frequency_matched_reference(found, None)  # type: ignore[arg-type]


def test_frequency_matched_reference_neutralizes_a_pure_letter_frequency_advantage():
    # Synthetic world: acceptance depends ONLY on letter composition (the share of 'a'/'e').
    # Found strings over-use 'a' and 'e', so they beat UNIFORM strings in every category.
    # That is not universality; the frequency-matched reference must absorb it.
    categories = []
    for i in range(12):
        categories.append(f"c{i:02d}")

    def p_of(s: str, c: str) -> float:
        hits = 0
        for ch in s:
            if ch == "a" or ch == "e":
                hits += 1
        return hits / len(s)

    skewed = np.full(len(ALPHABET), 0.4 / 24)
    skewed[ALPHABET.index("a")] = 0.3
    skewed[ALPHABET.index("e")] = 0.3
    uniform_claims = 0
    matched_claims = 0
    n_seeds = 60
    for seed in range(n_seeds):
        rng = np.random.default_rng(10_000 + seed)
        outcome_fn = _world(rng, categories, 3, p_of)
        found = outcome_fn(_strings(rng, 20, skewed))
        uniform_ref = outcome_fn(_strings(rng, 600, _uniform()))
        if universal_claim_test_v2(found, uniform_ref) != []:
            uniform_claims += 1
        if universal_claim_test_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(seed)) != []:
            matched_claims += 1
    assert uniform_claims / n_seeds >= 0.9  # the uniform reference is fooled
    assert matched_claims / n_seeds <= 0.05  # the frequency-matched reference is not


def test_v2_still_detects_a_planted_universal_string():
    rng = np.random.default_rng(11)
    categories = []
    for i in range(12):
        categories.append(f"c{i:02d}")
    planted = "bonos"

    def p_of(s: str, c: str) -> float:
        return 0.97 if s == planted else 0.05

    outcome_fn = _world(rng, categories, 3, p_of)
    found = outcome_fn([*_strings(rng, 19, _uniform()), planted])
    table = universal_claim_table_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(12))
    assert universal_claim_test_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(12)) == [planted]
    row = table.filter(pl.col("string") == planted)
    assert row["lower"][0] > row["threshold"][0]
    assert row["p_value"][0] < row["level"][0]


# --- family-wise error under simulated independent nulls ----------------------------


def test_v2_fwer_at_the_null_boundary():
    # Boundary of H0: every found string has p_s exactly equal to its threshold (set by the
    # floor, since the reference never accepts). Outcomes are independent given the string.
    tau = 0.3
    categories = []
    for i in range(12):
        categories.append(f"c{i:02d}")
    reference: dict[str, dict[str, list[bool]]] = {}
    ref_rng = np.random.default_rng(0)
    for s in _strings(ref_rng, 400, _uniform(), 3, 8):
        reference[s] = {}
        for c in categories:
            reference[s][c] = [False]
    false_claims = 0
    n_seeds = 300
    for seed in range(n_seeds):
        rng = np.random.default_rng(20_000 + seed)
        outcome_fn = _world(rng, categories, 1, lambda s, c: tau)
        found = outcome_fn(_strings(rng, 20, _uniform(), 3, 8))
        if universal_claim_test_v2(found, reference, min_threshold=tau) != []:
            false_claims += 1
    assert false_claims / n_seeds <= 0.05


def test_v2_fwer_on_exchangeable_nulls_with_category_heterogeneity():
    # Found and reference strings are exchangeable: acceptance depends on the category (easy vs
    # hard categories, drawn per seed) and instance noise, never on the string. Uses the default
    # frequency-matched reference and the majority rule over 3 instances.
    false_claims = 0
    n_seeds = 200
    for seed in range(n_seeds):
        rng = np.random.default_rng(30_000 + seed)
        n_categories = int(rng.integers(6, 13))
        categories = []
        easiness: dict[str, float] = {}
        for i in range(n_categories):
            c = f"c{i:02d}"
            categories.append(c)
            easiness[c] = float(rng.beta(1.0, 3.0))
        outcome_fn = _world(rng, categories, 3, lambda s, c, e=easiness: e[c])
        found = outcome_fn(_strings(rng, 20, _uniform(), 3, 8))
        if universal_claim_test_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(seed)) != []:
            false_claims += 1
    assert false_claims / n_seeds <= 0.05


# --- empty results and argument checks ----------------------------------------------


def test_v2_empty_results_are_valid():
    assert universal_claim_test_v2({}) == []
    assert universal_claim_test_v2({}, {}) == []
    assert universal_claim_table_v2({}).height == 0

    def never_called(strings: list[str]) -> dict:
        raise AssertionError("no reference is needed for an empty found set")

    assert universal_claim_test_v2({}, outcome_fn=never_called, rng=np.random.default_rng(0)) == []
    # A non-empty set where nothing qualifies is also a valid, empty result.
    rng = np.random.default_rng(1)
    outcome_fn = _world(rng, ["c0", "c1", "c2", "c3", "c4", "c5"], 3, lambda s, c: 0.1)
    found = outcome_fn(_strings(rng, 20, _uniform()))
    table = universal_claim_table_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(2))
    assert table.height == 20
    assert universal_claim_test_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(2)) == []


def test_v2_requires_a_reference_source_and_uses_a_supplied_reference_as_is():
    found = {"abcd": {"c0": [True]}}
    with pytest.raises(ValueError):
        universal_claim_table_v2(found)
    with pytest.raises(ValueError):
        universal_claim_table_v2(found, outcome_fn=lambda strings: {})
    with pytest.raises(ValueError):
        universal_claim_table_v2(found, outcome_fn=lambda strings: {}, rng=np.random.default_rng(0))  # missing keys

    def never_called(strings: list[str]) -> dict:
        raise AssertionError("a supplied reference must not be regenerated")

    reference = {"wxyz": {"c0": [False]}}
    table = universal_claim_table_v2(found, reference, outcome_fn=never_called, rng=np.random.default_rng(0), min_ref=1)
    assert table["n_ref"].to_list() == [1]


def test_v2_is_deterministic_and_input_order_invariant():
    rng = np.random.default_rng(7)
    categories = ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"]
    fixed = _world(rng, categories, 5, lambda s, c: 0.2)(_strings(rng, 600, _uniform(), 3, 8))

    def lookup(strings: list[str]) -> dict:
        out = {}
        for s in strings:
            if s in fixed:
                out[s] = fixed[s]
            else:
                out[s] = {}
                for c in categories:
                    out[s][c] = [False] * 5
        return out

    names = sorted(fixed)[:20]
    found = {}
    for s in names:
        found[s] = fixed[s]
    reversed_found = {}
    for s in reversed(names):
        reversed_found[s] = fixed[s]
    a = universal_claim_table_v2(found, outcome_fn=lookup, rng=np.random.default_rng(1))
    b = universal_claim_table_v2(reversed_found, outcome_fn=lookup, rng=np.random.default_rng(1))
    assert a.equals(b)
