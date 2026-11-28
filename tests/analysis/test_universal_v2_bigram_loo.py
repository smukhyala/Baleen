"""Tests for the opt-in leave-one-out bigram reference of criterion v2 (Agent B5).

``reference_model="bigram_loo"`` fits each tested string's reference on the OTHER tested strings;
``"bigram_lofo"`` also leaves out tested strings within ``LOFO_RADIUS`` edits (its family). The
default and B4's ``"bigram"`` must stay byte-identical; the pins below were computed with the code
committed before these options existed (91b39b7).
"""

import hashlib

import numpy as np
import pytest

from baleen.analysis.structure import (
    LOFO_RADIUS,
    REFERENCE_MODELS,
    bigram_lofo_reference,
    bigram_lolo_reference,
    bigram_loo_reference,
    universal_claim_table_v2,
    universal_claim_test_v2,
)
from baleen.generators.candidate import ALPHABET

LOO_MODELS = ("bigram_loo", "bigram_lofo", "bigram_lolo")


# --- the existing options are unchanged ----------------------------------------------


def _pinned_world():
    # The same world as B4's pin in test_universal_v2_bigram.py.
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
}


@pytest.mark.parametrize("name", ["default", "unigram", "bigram"])
def test_existing_reference_outputs_are_byte_identical_to_the_pre_option_code(name):
    kwargs = {} if name == "default" else {"reference_model": name}
    outcome_fn, strings = _pinned_world()
    found = outcome_fn(strings)
    table = universal_claim_table_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(7), **kwargs)
    assert hashlib.sha256(table.write_csv().encode()).hexdigest() == PINS[name]


def test_reference_models_are_extended_additively():
    assert REFERENCE_MODELS[:2] == ("unigram", "bigram")
    assert REFERENCE_MODELS[2:] == ("bigram_loo", "bigram_lofo", "bigram_lolo")
    assert LOFO_RADIUS == 2


# --- the samplers ----------------------------------------------------------------------


def _chunks(draws: list[str], strings: list[str], per_string: int) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for i, s in enumerate(sorted(strings)):
        out[s] = draws[i * per_string : (i + 1) * per_string]
    return out


def test_loo_reference_is_fitted_on_the_other_strings_only():
    # Without smoothing, each string's reference can only reproduce the other string.
    draws = bigram_loo_reference(["xyz", "abc"], np.random.default_rng(0), per_string=10, pseudocount=0.0, prior_strength=0.0)
    chunks = _chunks(draws, ["xyz", "abc"], 10)
    assert chunks["abc"] == ["xyz"] * 10
    assert chunks["xyz"] == ["abc"] * 10


def test_lofo_reference_also_leaves_out_the_edit_family():
    strings = ["abc", "abd", "xyz"]
    loo = _chunks(bigram_loo_reference(strings, np.random.default_rng(1), per_string=60, pseudocount=0.0, prior_strength=0.0), strings, 60)
    assert set(loo["abc"]) == {"abd", "xyz"}  # the sibling "abd" (1 edit away) leaks under LOO
    exact = _chunks(
        bigram_loo_reference(strings, np.random.default_rng(1), per_string=60, pseudocount=0.0, prior_strength=0.0, family_radius=2),
        strings,
        60,
    )
    assert exact["abc"] == ["xyz"] * 60
    assert exact["abd"] == ["xyz"] * 60


def test_lolo_reference_never_fits_a_draw_on_a_same_length_string():
    # "abd" and "xyz" have the length of "abc"; only "pqrs" (other length, > 2 edits) remains,
    # and without smoothing it cannot produce length 3.
    strings = ["abc", "abd", "xyz", "pqrs"]
    with pytest.raises(ValueError):
        bigram_loo_reference(strings, np.random.default_rng(0), pseudocount=0.0, prior_strength=0.0, family_radius=2, leave_length_out=True)
    # Near-exact chains (tiny smoothing keeps every length reachable): under LOO the draws of
    # "ab" come from "xy" (same length) and "pqq"; with leave_length_out only "pqq" is used.
    strings = ["ab", "xy", "pqq"]
    loo = _chunks(bigram_loo_reference(strings, np.random.default_rng(3), per_string=50, prior_strength=1e-9), strings, 50)
    lolo = _chunks(bigram_loo_reference(strings, np.random.default_rng(3), per_string=50, prior_strength=1e-9, leave_length_out=True), strings, 50)
    assert set(loo["ab"]) == {"xy", "pq"}
    assert lolo["ab"] == ["pq"] * 50
    assert lolo["xy"] == ["pq"] * 50


def test_a_shared_morpheme_leaks_under_loo_but_not_lofo():
    strings = ["bonos", "bonosx", "xbonos", "rine", "ere", "sto"]
    per_string = 400
    loo = _chunks(bigram_loo_reference(strings, np.random.default_rng(2), per_string=per_string), strings, per_string)
    lofo = _chunks(bigram_lofo_reference(strings, np.random.default_rng(2), per_string=per_string), strings, per_string)
    assert loo["bonos"].count("bonos") > 0  # copied from its siblings' letter pairs
    assert lofo["bonos"].count("bonos") == 0
    for s in ("rine", "ere", "sto"):  # no siblings: nothing to copy from
        assert loo[s].count(s) <= 1


def test_loo_reference_lengths_order_determinism_and_errors():
    strings = ["tion", "there", "an", "ingot", "stone"]
    for model in (bigram_loo_reference, bigram_lofo_reference, bigram_lolo_reference):
        a = model(strings, np.random.default_rng(5), per_string=7)
        b = model(list(reversed(strings)), np.random.default_rng(5), per_string=7)
        assert a == b
        lengths = []
        for s in sorted(strings):
            for _ in range(7):
                lengths.append(len(s))
        observed = []
        for s in a:
            observed.append(len(s))
        assert observed == lengths
        with pytest.raises(ValueError):
            model(strings, None)
        with pytest.raises(ValueError):
            model(strings, np.random.default_rng(0), per_string=0)
    with pytest.raises(ValueError):
        bigram_loo_reference(strings, np.random.default_rng(0), family_radius=-1)
    # A lone string leaves nothing to fit: the smoothed backoff is used, or an error without it.
    assert len(bigram_loo_reference(["abc"], np.random.default_rng(0), per_string=3)) == 3
    with pytest.raises(ValueError):
        bigram_loo_reference(["abc"], np.random.default_rng(0), pseudocount=0.0)


# --- a world where acceptance depends only on letter bigrams (B4's world) ---------------


def _successor(rng: np.random.Generator) -> dict[str, str]:
    order = rng.permutation(len(ALPHABET))
    succ: dict[str, str] = {}
    for i in range(len(ALPHABET)):
        succ[ALPHABET[int(order[i])]] = ALPHABET[int(order[(i + 1) % len(ALPHABET)])]
    return succ


def _random_strings(rng: np.random.Generator, n: int, low: int, high: int) -> list[str]:
    out = []
    for _ in range(n):
        chars = []
        for j in rng.integers(0, len(ALPHABET), size=int(rng.integers(low, high + 1))):
            chars.append(ALPHABET[int(j)])
        out.append("".join(chars))
    return out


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


@pytest.mark.parametrize("model", LOO_MODELS)
def test_loo_reference_neutralizes_a_pure_letter_pair_advantage(model):
    categories = []
    for i in range(30):
        categories.append(f"c{i:02d}")
    runs = 0
    claimed_total = 0
    n_seeds = 40
    for seed in range(n_seeds):
        rng = np.random.default_rng(50_000 + seed)  # B4's world seeds (unigram is fooled in >= 90%)
        succ = _successor(rng)
        outcome_fn = _bigram_world(rng, categories, succ)
        found = outcome_fn(_chain_strings(rng, 20, succ, 0.8))
        claimed = universal_claim_test_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(seed), reference_model=model)
        if claimed != []:
            runs += 1
        claimed_total += len(claimed)
    assert runs / n_seeds <= 0.05
    assert claimed_total <= 2


# --- planted-substring positive controls --------------------------------------------------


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


@pytest.mark.parametrize("model", LOO_MODELS)
def test_loo_reference_detects_a_planted_substring(model):
    # One tested string carries a planted 3-letter substring; 19 random strings do not.
    categories = []
    for i in range(20):
        categories.append(f"c{i:02d}")
    detected = 0
    false_claims = 0
    n_seeds = 30
    for seed in range(n_seeds):
        rng = np.random.default_rng(80_000 + seed)
        outcome_fn = _substring_world(rng, categories, "qor", 0.9, 0.05)
        tested = ["qorv"]
        for s in _random_strings(rng, 19, 3, 5):
            if "qor" not in s and s not in tested:
                tested.append(s)
        claimed = universal_claim_test_v2(outcome_fn(tested), outcome_fn=outcome_fn, rng=np.random.default_rng(seed), reference_model=model)
        if "qorv" in claimed:
            detected += 1
        false_claims += len(claimed) - (1 if "qorv" in claimed else 0)
    assert detected / n_seeds >= 0.9
    assert false_claims <= 1


def test_a_planted_family_still_leaks_through_the_pooled_length_threshold():
    # KNOWN LIMITATION (characterization, B5). Three tested strings share the planted substring
    # and lie within 2 edits of each other. LOFO keeps the family out of each member's OWN model,
    # but the threshold is the quantile of ALL reference draws of that length, and the fillers'
    # models are fitted on the family's letter pairs, so they reproduce "qor..." strings. The
    # unigram reference cannot copy pairs and detects the family; every bigram variant loses it.
    categories = []
    for i in range(20):
        categories.append(f"c{i:02d}")
    family = ["qorv", "qora", "xqor"]
    detected = {"unigram": 0, "bigram": 0, "bigram_loo": 0, "bigram_lofo": 0, "bigram_lolo": 0}
    n_seeds = 30
    for seed in range(n_seeds):
        rng = np.random.default_rng(90_000 + seed)
        outcome_fn = _substring_world(rng, categories, "qor", 0.9, 0.05)
        tested = list(family)
        for s in _random_strings(rng, 17, 3, 5):
            if "qor" not in s and s not in tested:
                tested.append(s)
        found = outcome_fn(tested)
        for model in detected:
            claimed = universal_claim_test_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(seed), reference_model=model)
            for s in family:
                if s in claimed:
                    detected[model] += 1
                    break
    assert detected["unigram"] / n_seeds >= 0.9
    assert detected["bigram_lolo"] / n_seeds >= 0.9  # leave-length-out closes the pooled route
    for model in ("bigram", "bigram_loo", "bigram_lofo"):
        assert detected[model] / n_seeds <= 0.3


# --- family-wise error under simulated independent nulls ------------------------------------


@pytest.mark.parametrize("model", LOO_MODELS)
def test_loo_fwer_on_exchangeable_nulls_with_category_heterogeneity(model):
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
        if universal_claim_test_v2(found, outcome_fn=outcome_fn, rng=np.random.default_rng(seed), reference_model=model) != []:
            false_claims += 1
    assert false_claims / n_seeds <= 0.05


@pytest.mark.parametrize("model", LOO_MODELS)
def test_loo_fwer_at_the_null_boundary_with_a_fixed_threshold(model):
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

        if universal_claim_test_v2(found, outcome_fn=never, rng=np.random.default_rng(seed), min_threshold=tau, reference_model=model) != []:
            false_claims += 1
    assert false_claims / n_seeds <= 0.05
