"""Length-tiered matcher: the rule inferred from third-party hand probes of the real game.

The observation table is from parv bhadra, "Reverse-engineering Krillion's Autocorrect"
(2026-11-27). Surfaces stand in for the hidden list. Where the blog only implies an alias
("backs" -> Jackfruit through "jack"), the alias is written into the toy list.
"""

from __future__ import annotations

import pytest
from rapidfuzz.distance import Levenshtein

from baleen.matching.tiered import TieredMatcher, TieredSpec, allowance


def _match(typed: str, surfaces: list[str], spec: TieredSpec | None = None, priors: list[float] | None = None) -> str | None:
    matcher = TieredMatcher(spec or TieredSpec())
    if priors is None:
        priors = [0.0] * len(surfaces)
    index = matcher.build_index(surfaces, surfaces, priors)
    result = matcher.match(typed, index)
    if result is None:
        return None
    return result.key


BLOG = [
    ("back", ["jack", "jackfruit"], None),
    ("backs", ["jack", "jackfruit"], "jack"),
    ("marl", ["mark"], None),
    ("marls", ["mark"], "mark"),
    ("oxtxwa", ["ottawa"], None),
    ("axacxma", ["atacama"], None),
    ("kxlahxri", ["kalahari"], "kalahari"),
    ("medagescar", ["madagascar"], "madagascar"),
    ("wxllxngtxn", ["wellington"], None),
    ("abjua", ["abuja"], None),
    ("newzealand", ["new zealand"], "new zealand"),
    ("north", ["north korea"], None),
    ("tapanuli", ["tapanuli orangutan"], None),
    ("tapanuli orangutan", ["tapanuli orangutan"], "tapanuli orangutan"),
    ("alams", ["the alamo"], "the alamo"),
    ("baris", ["boris", "boris becker"], "boris"),
    ("zealand", ["new zealand"], None),
    ("black", ["black"], "black"),
    ("malas", ["maya", "maya the mystic"], "maya"),
]


@pytest.mark.parametrize(("typed", "surfaces", "expected"), BLOG)
def test_reproduces_every_blog_observation(typed, surfaces, expected):
    assert _match(typed, surfaces) == expected


def test_allowance_bands_use_typed_length():
    assert allowance("abcd") == 0
    assert allowance("abcde") == 1
    assert allowance("abcdefg") == 1
    assert allowance("abcdefgh") == 2
    assert allowance("abcdefghijkl") == 2
    # the trailing s still counts toward the allowance; spaces and a leading "the" do not
    assert allowance("marls") == 1
    assert allowance("new zealand") == 2
    assert allowance("The Alamo") == 1


def test_osa_variant_counts_a_swap_as_one_edit():
    assert _match("abjua", ["abuja"], TieredSpec(metric="osa")) == "abuja"


def test_dropping_s_from_the_input_only_misses_baris():
    assert _match("baris", ["boris"], TieredSpec(drop_s="input")) is None


def test_not_dropping_s_misses_marls():
    assert _match("marls", ["mark"], TieredSpec(drop_s="none")) is None


@pytest.mark.parametrize("typed", ["", " ", "s", "the ", "The", "  s  "])
def test_degenerate_input_is_rejected(typed):
    assert _match(typed, ["s", "the", "a", "bonobo"]) is None


def test_nearest_surface_wins():
    assert _match("cares", ["care", "core"]) == "care"


def test_ties_break_by_prior_then_key():
    surfaces = ["cart", "care"]
    priors = [3.0, 5.0]
    assert _match("caret", surfaces, TieredSpec(collision="nearest_then_frequent"), priors) == "care"
    assert _match("caret", surfaces, TieredSpec(collision="nearest_then_infrequent"), priors) == "cart"
    assert _match("caret", ["cart", "care"], TieredSpec(), [1.0, 1.0]) == "care"


def test_surfaces_that_normalize_alike_keep_the_higher_prior():
    matcher = TieredMatcher(TieredSpec())
    index = matcher.build_index(["New Zealand", "newzealand"], ["a", "b"], [1.0, 2.0])
    assert index.size == 1
    assert matcher.match("new zealand", index).key == "b"


def test_matches_brute_force():
    import random

    rng = random.Random(7)
    letters = "abcde"
    surfaces = []
    for _ in range(300):
        length = rng.randint(1, 9)
        word = ""
        for _ in range(length):
            word += rng.choice(letters)
        surfaces.append(word)
    matcher = TieredMatcher(TieredSpec(drop_s="none"))
    index = matcher.build_index(surfaces, surfaces, [0.0] * len(surfaces))
    for _ in range(200):
        length = rng.randint(1, 10)
        query = ""
        for _ in range(length):
            query += rng.choice(letters)
        best = None
        for surface in sorted(set(surfaces)):
            cost = Levenshtein.distance(query, surface)
            if cost <= allowance(query) and (best is None or cost < best[0]):
                best = (cost, surface)
        result = matcher.match(query, index)
        if best is None:
            assert result is None
        else:
            assert result is not None
            assert result.raw == best[0]
            assert result.key == best[1]


def test_spec_label_names_every_choice():
    assert TieredSpec().label() == "tiered/levenshtein/drop_s=both/nearest_then_frequent"
