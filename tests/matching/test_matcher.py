"""Composable matcher: degenerate input, collisions, the two-stage search, and the spec."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from baleen.matching.distances import METRIC_NAMES, get_metric
from baleen.matching.grid import (
    GRID_COLLISIONS,
    GRID_METRICS,
    GRID_NORMALIZER_SETS,
    GRID_THRESHOLDS,
    MISSPEC_METRICS,
    hypothesis_grid,
)
from baleen.matching.matcher import FREQUENCY_LAMBDA, Matcher, MatcherSpec

ALL_NORMALIZER_SETS = [(), ("case",), ("whitespace",), ("article",), ("plural",), ("case", "whitespace", "article", "plural")]
DEGENERATE = ["", " ", "   ", "\t", "\n \t ", " ", "　 "]
SURFACES = ["the", "a", "an", "dog", "banana", "apple", "cheddar cheese", "bonobo", "ant", "s", "aa"]


def _index(matcher: Matcher, surfaces=SURFACES):
    keys = []
    priors = []
    for i, _ in enumerate(surfaces):
        keys.append(f"k{i}")
        priors.append(float(i % 4))
    return matcher.build_index(surfaces, keys, priors)


@pytest.mark.parametrize("metric", METRIC_NAMES)
@pytest.mark.parametrize("threshold", ["strict", "medium", "loose"])
@pytest.mark.parametrize("normalizers", ALL_NORMALIZER_SETS)
def test_empty_after_normalization_rejected(metric, threshold, normalizers):
    matcher = Matcher(MatcherSpec(metric=metric, threshold=threshold, normalizers=normalizers))
    index = _index(matcher)
    for text in DEGENERATE:
        assert matcher.match(text, index) is None, (metric, threshold, normalizers, repr(text))


@pytest.mark.parametrize("metric", METRIC_NAMES)
def test_input_normalizing_to_empty_rejected(metric):
    matcher = Matcher(MatcherSpec(metric=metric, threshold="loose", normalizers=("article",)))
    index = _index(matcher)
    assert matcher.normalize("the ") == ""
    assert matcher.match("the ", index) is None
    assert matcher.match("an\t", index) is None


@pytest.mark.parametrize("metric", METRIC_NAMES)
def test_single_characters_never_match_everything(metric):
    matcher = Matcher(MatcherSpec(metric=metric, threshold="loose", normalizers=("case", "whitespace")))
    index = matcher.build_index(["banana", "apple", "cheddar cheese", "bonobo"], ["a", "b", "c", "d"], [1.0, 2.0, 3.0, 4.0])
    for text in ["a", "e", "n", "o", "A", "é"]:
        assert matcher.match(text, index) is None, (metric, text)


def test_empty_surfaces_are_dropped_from_index():
    # Article-only: "the " -> "" and "   " stays blank; both are dropped.
    matcher = Matcher(MatcherSpec(metric="partial", threshold="loose", normalizers=("article",)))
    index = matcher.build_index(["the ", "   ", "dog"], ["a", "b", "c"], [1.0, 1.0, 1.0])
    assert index.size == 1
    assert matcher.match("dog", index).key == "c"
    # Canonical order runs whitespace first ("the " -> "the"); a bare article is then removed.
    both = Matcher(MatcherSpec(metric="partial", threshold="loose", normalizers=("article", "whitespace")))
    assert both.build_index(["the ", "   ", "dog"], ["a", "b", "c"], [1.0, 1.0, 1.0]).size == 1
    assert both.match("  The  ", both.build_index(["the", "dog"], ["a", "b"], [1.0, 1.0])) is None


def test_uppercase_matches_only_with_case_normalizer():
    with_case = Matcher(MatcherSpec(metric="levenshtein", threshold="strict", normalizers=("case",)))
    without = Matcher(MatcherSpec(metric="levenshtein", threshold="strict", normalizers=()))
    surfaces = ["bonobo", "lemur"]
    assert with_case.match("BONOBO", _index(with_case, surfaces)).surface == "bonobo"
    assert without.match("BONOBO", _index(without, surfaces)) is None


def test_non_ascii_input_is_matched_by_distance_only():
    matcher = Matcher(MatcherSpec(metric="levenshtein", threshold="medium", normalizers=("case",)))
    index = _index(matcher, ["bonobo", "lemur"])
    result = matcher.match("bönobo", index)
    assert result is not None and result.surface == "bonobo" and result.raw == 1.0
    assert matcher.match("ßßßßßß", index) is None


def test_collision_deterministic_and_canonical_dedup():
    # Chile/chile collide under case folding; dogs/dog under plural; an alias equals another
    # canonical. The winner must not depend on input order: highest prior, then smallest key.
    matcher = Matcher(MatcherSpec(metric="levenshtein", threshold="medium", normalizers=("case", "plural")))
    entries = [
        ("Chile", "country:chile", 2.0),
        ("chile", "pepper:chile", 3.5),
        ("dogs", "animal:dogs", 1.0),
        ("dog", "animal:dog", 1.0),
        ("bass", "fish:bass", 2.5),
        ("bass", "fish:sea bass", 2.5),
    ]
    winners = set()
    for perm in itertools.permutations(range(len(entries))):
        surfaces = []
        keys = []
        priors = []
        for i in perm:
            surfaces.append(entries[i][0])
            keys.append(entries[i][1])
            priors.append(entries[i][2])
        index = matcher.build_index(surfaces, keys, priors)
        winners.add((matcher.match("chile", index).key, matcher.match("dog", index).key, matcher.match("bass", index).key))
    assert winners == {("pepper:chile", "animal:dog", "fish:bass")}


def test_nearest_then_frequent_tiebreak():
    matcher = Matcher(MatcherSpec(metric="levenshtein", threshold="medium", collision="nearest_then_frequent"))
    index = matcher.build_index(["bonas", "bones", "bonos"], ["x", "y", "z"], [1.0, 5.0, 0.0])
    assert matcher.match("bonos", index).key == "z"  # exact beats frequent
    assert matcher.match("bonus", index).key == "y"  # all at distance 1: most frequent wins


def test_frequency_weighted_prefers_frequent_over_slightly_nearer():
    near = Matcher(MatcherSpec(metric="levenshtein", threshold="loose", collision="nearest_then_frequent"))
    weighted = Matcher(MatcherSpec(metric="levenshtein", threshold="loose", collision="frequency_weighted"))
    surfaces = ["bonobox", "bonobxy"]
    keys = ["rare", "common"]
    priors = [0.0, 1.0 / FREQUENCY_LAMBDA + 0.5]
    assert near.match("bonobo", near.build_index(surfaces, keys, priors)).key == "rare"
    assert weighted.match("bonobo", weighted.build_index(surfaces, keys, priors)).key == "common"


def test_partial_matches_short_in_long():
    partial = Matcher(MatcherSpec(metric="partial", threshold="strict", normalizers=("case", "whitespace")))
    lev = Matcher(MatcherSpec(metric="levenshtein", threshold="strict", normalizers=("case", "whitespace")))
    surfaces = ["cheddar cheese", "brie"]
    assert partial.match("Cheddar", _index(partial, surfaces)).surface == "cheddar cheese"
    assert lev.match("Cheddar", _index(lev, surfaces)) is None


def test_osa_accepts_transposition_where_levenshtein_rejects():
    # strict at n = 5 allows 1 edit: OSA counts the transposition as 1, Levenshtein as 2.
    osa = Matcher(MatcherSpec(metric="osa", threshold="strict"))
    lev = Matcher(MatcherSpec(metric="levenshtein", threshold="strict"))
    assert osa.match("bnoos", _index(osa, ["bonos"])) is not None
    assert lev.match("bnoos", _index(lev, ["bonos"])) is None


def _brute_force(matcher: Matcher, x: str, surfaces, keys, priors):
    """Reference implementation: exact cost to every surface, no prefilter."""
    spec = matcher.spec
    metric = get_metric(spec.metric)
    q = matcher.normalize(x)
    if q.strip() == "":
        return None
    best = None
    seen = {}
    for i, surface in enumerate(surfaces):
        s = matcher.normalize(surface)
        if s.strip() == "":
            continue
        incumbent = seen.get(s)
        if incumbent is not None:
            if (-priors[incumbent], keys[incumbent]) <= (-priors[i], keys[i]):
                continue
        seen[s] = i
    for s, i in seen.items():
        a = metric.prepare(q)
        b = metric.prepare(s)
        raw = metric.cost(a, b)
        if not metric.accepts(raw, a, b, spec.threshold):
            continue
        if spec.collision == "nearest_then_frequent":
            key = (round(raw, 9), -priors[i], keys[i])
        else:
            key = (round(raw - FREQUENCY_LAMBDA * priors[i], 9), -priors[i], keys[i])
        if best is None or key < best[0]:
            best = (key, keys[i])
    return None if best is None else best[1]


@pytest.mark.parametrize("metric", METRIC_NAMES)
@pytest.mark.parametrize("threshold", ["strict", "medium", "loose"])
@pytest.mark.parametrize("collision", ["nearest_then_frequent", "frequency_weighted"])
def test_two_stage_search_equals_brute_force(metric, threshold, collision):
    rng = np.random.default_rng(7)
    letters = "abcdeilmnorstu "
    surfaces = []
    for _ in range(120):
        length = int(rng.integers(3, 11))
        chars = []
        for _ in range(length):
            chars.append(letters[int(rng.integers(0, len(letters) - 1))])
        surfaces.append("".join(chars))
    keys = []
    priors = []
    for i in range(len(surfaces)):
        keys.append(f"k{i:03d}")
        priors.append(float(rng.integers(0, 6)))
    matcher = Matcher(MatcherSpec(metric=metric, threshold=threshold, collision=collision, normalizers=("case", "whitespace")))
    index = matcher.build_index(surfaces, keys, priors)
    n_accepted = 0
    for trial in range(300):
        if trial % 3 == 0:
            base = surfaces[int(rng.integers(0, len(surfaces)))]
            pos = int(rng.integers(0, len(base)))
            x = base[:pos] + letters[int(rng.integers(0, len(letters) - 1))] + base[pos + 1 :]
        else:
            length = int(rng.integers(1, 9))
            chars = []
            for _ in range(length):
                chars.append(letters[int(rng.integers(0, len(letters)))])
            x = "".join(chars)
        got = matcher.match(x, index)
        expected = _brute_force(matcher, x, surfaces, keys, priors)
        assert (None if got is None else got.key) == expected, (x, got)
        if got is not None:
            n_accepted += 1
    assert n_accepted > 0


def test_match_result_fields_are_consistent():
    matcher = Matcher(MatcherSpec(metric="levenshtein", threshold="medium", normalizers=("case",)))
    index = matcher.build_index(["Lemur", "bonobo"], ["l", "b"], [1.0, 2.0])
    result = matcher.match("bonbo", index)
    assert result.surface_index == 1
    assert result.surface == "bonobo"
    assert result.key == "b"
    assert result.raw == 1.0
    assert result.distance == pytest.approx(1 / 6)


def test_spec_canonicalizes_normalizer_order_and_dumps():
    a = MatcherSpec(normalizers=("whitespace", "case"))
    b = MatcherSpec(normalizers=("case", "whitespace"))
    assert a == b
    dumped = a.model_dump()
    assert dumped["normalizers"] == ("case", "whitespace")
    assert MatcherSpec(**dumped) == a
    with pytest.raises(ValueError):
        MatcherSpec(metric="cosine")
    with pytest.raises(ValueError):
        MatcherSpec(normalizers=("case", "case"))


def test_hypothesis_grid_has_54_distinct_specs():
    grid = hypothesis_grid()
    assert len(grid) == 54
    assert len(set(grid)) == 54
    assert len(GRID_METRICS) * len(GRID_NORMALIZER_SETS) * len(GRID_THRESHOLDS) * len(GRID_COLLISIONS) == 54
    for spec in grid:
        assert spec.metric not in MISSPEC_METRICS
    assert hypothesis_grid() == grid
