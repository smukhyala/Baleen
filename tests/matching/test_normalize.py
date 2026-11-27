"""Normalizers: each one does exactly one documented thing, in a fixed canonical order."""

from __future__ import annotations

import pytest

from baleen.matching.normalize import (
    CANONICAL_ORDER,
    make_normalizer,
    normalize_case,
    normalize_whitespace,
    singularize,
    strip_article,
)


def test_case_lowercases_only():
    assert normalize_case("BoNoS") == "bonos"
    assert normalize_case("  A b ") == "  a b "


def test_whitespace_strips_and_collapses_but_keeps_internal_spaces():
    assert normalize_whitespace("  blue \t  cheese \n") == "blue cheese"
    assert normalize_whitespace("bonos") == "bonos"
    assert normalize_whitespace("   ") == ""
    assert normalize_whitespace("") == ""


def test_article_removes_one_leading_article_followed_by_whitespace():
    assert strip_article("the dog") == "dog"
    assert strip_article("The dog") == "dog"
    assert strip_article("a cat") == "cat"
    assert strip_article("an owl") == "owl"
    assert strip_article("the ") == ""
    assert strip_article("the") == ""
    assert strip_article("An") == ""
    assert strip_article("theory") == "theory"
    assert strip_article("anteater") == "anteater"
    assert strip_article("the the dog") == "the dog"


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("dogs", "dog"),
        ("berries", "berry"),
        ("boxes", "box"),
        ("dishes", "dish"),
        ("churches", "church"),
        ("glasses", "glass"),
        ("glass", "glass"),
        ("cactus", "cactus"),
        ("iris", "iris"),
        ("gas", "gas"),
        ("pies", "pie"),
        ("dog", "dog"),
        ("bonos", "bono"),
        ("blue cheeses", "blue cheese"),
        ("", ""),
    ],
)
def test_singularize_simple_rules(word, expected):
    assert singularize(word) == expected


def test_make_normalizer_applies_canonical_order_regardless_of_input_order():
    forward = make_normalizer(("case", "whitespace", "article", "plural"))
    backward = make_normalizer(("plural", "article", "whitespace", "case"))
    for text in ["  The Dogs ", "THE BERRIES", "an owls", "the "]:
        assert forward(text) == backward(text)
    assert forward("  The   Dogs ") == "dog"
    assert CANONICAL_ORDER == ("case", "whitespace", "article", "plural")


def test_empty_normalizer_is_identity():
    identity = make_normalizer(())
    assert identity("  The Dogs ") == "  The Dogs "


def test_unknown_normalizer_rejected():
    with pytest.raises(ValueError):
        make_normalizer(("stem",))
