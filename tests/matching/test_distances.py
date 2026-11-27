"""Hand-computed distances for every metric, including empty and one-character strings."""

from __future__ import annotations

import pytest

from baleen.matching.distances import (
    METRIC_NAMES,
    get_metric,
    keyboard_adjacent,
    keyboard_cost,
    max_cost,
    prefix_weighted_cost,
)


@pytest.mark.parametrize(
    ("a", "b", "raw"),
    [("", "", 0), ("", "abc", 3), ("a", "b", 1), ("a", "a", 0), ("kitten", "sitting", 3), ("ab", "ba", 2)],
)
def test_levenshtein_hand_values(a, b, raw):
    assert get_metric("levenshtein").cost(a, b) == raw


def test_levenshtein_normalized_divides_by_longer_length():
    metric = get_metric("levenshtein")
    assert metric.normalized(3.0, "kitten", "sitting") == pytest.approx(3 / 7)
    assert metric.normalized(0.0, "", "") == 0.0


@pytest.mark.parametrize(
    ("a", "b", "raw"),
    [("ab", "ba", 1), ("abcd", "acbd", 1), ("ca", "abc", 3), ("", "a", 1), ("a", "a", 0), ("bnoos", "bonos", 1)],
)
def test_osa_hand_values(a, b, raw):
    assert get_metric("osa").cost(a, b) == raw


def test_osa_transposition_cost_one():
    assert get_metric("osa").cost("bnoos", "bonos") == 1
    assert get_metric("levenshtein").cost("bnoos", "bonos") == 2


def test_partial_hand_values():
    metric = get_metric("partial")
    # An exact substring has distance 0.
    assert metric.cost("cheddar", "cheddar cheese") == 0.0
    # One substitution in a 5-letter needle: partial_ratio = 80 -> normalized distance 0.2,
    # raw = normalized * len(shorter) = 1.0.
    assert metric.normalized(metric.cost("bonos", "bonas"), "bonos", "bonas") == pytest.approx(0.2)
    assert metric.cost("bonos", "bonas") == pytest.approx(1.0)


def test_partial_guards_empty_and_short_strings():
    metric = get_metric("partial")
    # rapidfuzz returns 100 for partial_ratio("", "") and for ("a", "banana"); we never do.
    assert metric.normalized(metric.cost("", ""), "", "") == 1.0
    assert metric.normalized(metric.cost("", "abc"), "", "abc") == 1.0
    assert metric.normalized(metric.cost("a", "banana"), "a", "banana") == 1.0
    # A short string still matches itself exactly.
    assert metric.cost("ox", "ox") == 0.0


def test_partial_requires_coverage():
    metric = get_metric("partial")
    # "ste" is a substring of "lobster" but covers < half of it.
    assert metric.normalized(metric.cost("ste", "lobster"), "ste", "lobster") == 1.0
    assert metric.cost("stem", "stems") == 0.0


def test_keyboard_adjacency():
    assert keyboard_adjacent("a", "s")
    assert keyboard_adjacent("q", "w")
    assert keyboard_adjacent("q", "a")
    assert keyboard_adjacent("s", "z")
    assert not keyboard_adjacent("q", "s")
    assert not keyboard_adjacent("a", "p")
    assert not keyboard_adjacent("a", "a")
    assert not keyboard_adjacent(" ", "c")


@pytest.mark.parametrize(
    ("a", "b", "raw"),
    [
        ("cat", "cst", 0.5),
        ("cat", "cpt", 1.0),
        ("", "ab", 2.0),
        ("a", "s", 0.5),
        ("a", "p", 1.0),
        ("a", "a", 0.0),
        ("", "", 0.0),
        ("bonos", "bonis", 0.5),
    ],
)
def test_keyboard_hand_values(a, b, raw):
    assert keyboard_cost(a, b) == raw
    assert get_metric("keyboard").cost(a, b) == raw


@pytest.mark.parametrize(
    ("a", "b", "raw"),
    [
        ("bonos", "conos", 2.0),
        ("bonos", "bonoz", 1.0),
        ("bonos", "bnos", 1.5),
        ("bonos", "boons", 2.25),
        ("abc", "", 4.75),
        ("", "", 0.0),
        ("a", "b", 2.0),
    ],
)
def test_prefix_weighted_hand_values(a, b, raw):
    assert prefix_weighted_cost(a, b) == raw
    assert prefix_weighted_cost(b, a) == raw


def test_phonetic_hand_values():
    metric = get_metric("phonetic")
    assert metric.prepare("bonos") == "BNS"
    assert metric.cost(metric.prepare("bonos"), metric.prepare("bones")) == 0
    assert metric.cost(metric.prepare("bonos"), metric.prepare("conos")) == 1
    # "aaa" has an empty metaphone code and must never match.
    assert metric.prepare("aaa") == ""
    assert metric.normalized(metric.cost("", ""), "", "") == 1.0


def test_threshold_tables_are_length_dependent_and_ordered():
    # Edit metrics: floor(n/3), floor(n/2), floor(3n/5) with n = max(len(a), len(b)).
    assert max_cost("levenshtein", "strict", 2) == 0
    assert max_cost("levenshtein", "strict", 5) == 1
    assert max_cost("levenshtein", "strict", 6) == 2
    assert max_cost("levenshtein", "medium", 3) == 1
    assert max_cost("levenshtein", "medium", 5) == 2
    assert max_cost("levenshtein", "medium", 8) == 4
    assert max_cost("levenshtein", "loose", 5) == 3
    assert max_cost("keyboard", "medium", 7) == 3
    # partial: exact below 4 characters, then a normalized-distance cap.
    assert max_cost("partial", "loose", 3) == 0.0
    assert max_cost("partial", "medium", 4) == 0.25
    assert max_cost("phonetic", "strict", 9) == 0.0
    assert max_cost("phonetic", "loose", 5) == 2.0
    for metric in METRIC_NAMES:
        for n in range(0, 25):
            strict = max_cost(metric, "strict", n)
            medium = max_cost(metric, "medium", n)
            loose = max_cost(metric, "loose", n)
            assert strict <= medium <= loose
            if n > 0:
                assert max_cost(metric, "loose", n - 1) <= loose


def test_unknown_metric_rejected():
    with pytest.raises(KeyError):
        get_metric("cosine")
