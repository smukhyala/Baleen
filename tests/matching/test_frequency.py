"""The documented multiword frequency rule (wordfreq returns ~the rarest token for phrases)."""

from __future__ import annotations

import pytest
from wordfreq import zipf_frequency

from baleen.matching.frequency import MULTIWORD_PENALTY, phrase_zipf, token_zipf


def test_single_token_equals_wordfreq():
    assert phrase_zipf("cheddar") == zipf_frequency("cheddar", "en")
    assert token_zipf("dog") == zipf_frequency("dog", "en")


def test_multiword_rule_is_min_token_minus_penalty_per_extra_token():
    blue = zipf_frequency("blue", "en")
    cheese = zipf_frequency("cheese", "en")
    expected = min(blue, cheese) - MULTIWORD_PENALTY
    assert phrase_zipf("blue cheese") == pytest.approx(expected)
    # The motivating failure of raw wordfreq: "blue cheese" (4.46) looked commoner than "cheddar".
    assert zipf_frequency("blue cheese", "en") > zipf_frequency("cheddar", "en")
    assert phrase_zipf("blue cheese") < phrase_zipf("cheddar")


def test_adding_tokens_never_increases_frequency():
    phrases = ["dog", "hot dog", "big hot dog", "very big hot dog"]
    values = []
    for phrase in phrases:
        values.append(phrase_zipf(phrase))
    for i in range(1, len(values)):
        assert values[i] < values[i - 1]
    for token in ["blue", "cheese"]:
        assert phrase_zipf("blue cheese") < phrase_zipf(token)


def test_unknown_words_are_most_obscure_and_nonnegative():
    assert phrase_zipf("qzxvbnq") == 0.0
    assert phrase_zipf("qzxvbnq dog") == 0.0
    assert phrase_zipf("the of and to in a") >= 0.0
    assert phrase_zipf("") == 0.0
    assert phrase_zipf("  dog  ") == phrase_zipf("dog")
