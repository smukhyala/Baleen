"""``HypothesisPosterior.duplicate_probability``: P(x autocorrects to an already-known answer)."""

from __future__ import annotations

import numpy as np
import pytest

from baleen.core.access import open_episode
from baleen.core.types import Feedback
from baleen.identification.hypotheses import hypothesis_grid
from baleen.identification.inference import HypothesisPosterior, distance_pi_new
from baleen.matching.matcher import Matcher, MatcherSpec
from fakes import FakeEnvironment, ListRecorder

# FakeEnvironment (strip + lower, Levenshtein <= 1, nearest wins) equals this grid spec on inputs
# without internal whitespace whose comparisons have max length 3..5 (floor(n / 3) == 1), as long
# as no two answers tie on distance. The fixture strings below satisfy that (checked in a test).
FAKE_EQUIVALENT = MatcherSpec(
    metric="levenshtein",
    normalizers=("case", "whitespace"),
    threshold="strict",
    collision="nearest_then_frequent",
)
POOLS = {"q0": [("lemon", 9.0), ("mango", 5.0), ("apple", 1.0)]}
FIRST = "lemon"
# Submitted in this order after FIRST: (string, is it a duplicate AT THAT POINT under the true
# matcher). "mangu" credits mango, so "mango" afterwards is a duplicate; likewise apple/aple.
PROBES = [
    ("lemmn", True),
    ("LEMON", True),
    ("Lemon", True),
    ("lemo", True),
    ("zzzzz", False),
    ("mangu", False),
    ("mango", True),
    ("apple", False),
    ("aple", True),
]


def _texts() -> list[str]:
    out = []
    for text, _reward in POOLS["q0"]:
        out.append(text)
    return out


def _fb(
    x: str, accepted: bool | None, answer_id: str | None = None, text: str | None = None
) -> Feedback:
    return Feedback(
        kind="submit",
        input_string=x,
        accepted=accepted,
        answer_id=answer_id,
        answer_text=text,
        reward=1.0 if accepted else 0.0,
        duplicate=False,
        budget_remaining=5,
        terminal=False,
    )


def _concentrated(true_spec: MatcherSpec, mass: float = 1.0 - 1e-9) -> HypothesisPosterior:
    grid = hypothesis_grid()
    prior = np.full(len(grid), (1.0 - mass) / (len(grid) - 1))
    prior[grid.index(true_spec)] = mass
    return HypothesisPosterior(grid, prior=prior)


def test_zero_when_no_answer_is_known_in_the_context():
    post = HypothesisPosterior(hypothesis_grid())
    assert post.duplicate_probability("lemon", "q0") == 0.0
    post.update(_fb("zzzzz", False), "q0")  # a rejection reveals no answer
    post.update(_fb("qqqq", None), "q0")  # masked
    assert post.duplicate_probability("lemon", "q0") == 0.0
    post.update(_fb("lemon", True, "id-lemon", "lemon"), "q0")
    assert post.duplicate_probability("lemon", "q0") > 0.5
    assert post.duplicate_probability("lemon", "q1") == 0.0  # known answers are per context


def test_matches_the_documented_formula_and_outcome_matrix():
    post = HypothesisPosterior(hypothesis_grid(), epsilon=0.03, pi_new=0.15)
    post.update(_fb("cheddar", True, "c", "cheddar cheese"), "q")
    post.update(_fb("brie", True, "b", "brie"), "q")
    post.update(_fb("Brie", True, "b", "brie"), "q")
    known = post.known_answers("q")
    k = len(known)
    assert k == 2
    for x in ["cheddar", "CHEDDAR CHEESE", "bree", "brie", "qqqqqq", "cheddars"]:
        mapped = post.hset.predict(x, known) >= 0
        per_h = (1.0 - post.epsilon) * (1.0 - post.pi_new) * mapped + post.epsilon * k / (k + 2)
        expected = float(post.probs @ per_h)
        assert post.duplicate_probability(x, "q") == pytest.approx(expected, abs=1e-12)
        from_matrix = float(post.probs @ post.outcome_matrix(x, "q")[:, 1 : 1 + k].sum(axis=1))
        assert post.duplicate_probability(x, "q") == pytest.approx(from_matrix, abs=1e-12)


def test_lies_in_unit_interval():
    rng = np.random.default_rng(0)
    post = HypothesisPosterior(hypothesis_grid())
    post.update(_fb("cheddar", True, "c", "cheddar cheese"), "q")
    post.update(_fb("brie", True, "b", "brie"), "q")
    letters = "abcdehirs"
    for _ in range(60):
        n = int(rng.integers(1, 9))
        chars = []
        for _ in range(n):
            chars.append(letters[int(rng.integers(0, len(letters)))])
        value = post.duplicate_probability("".join(chars), "q")
        assert 0.0 <= value <= 1.0
    # the smoothing cap: even a certain duplicate is below 1
    assert post.duplicate_probability("brie", "q") < 1.0


def test_fixture_matcher_equals_the_fake_environment():
    env = FakeEnvironment(pools=POOLS, max_edits=1)
    matcher = Matcher(FAKE_EQUIVALENT)
    texts = _texts()
    index = matcher.build_index(texts, texts, [0.0] * len(texts))
    strings = [FIRST]
    for x, _is_dup in PROBES:
        strings.append(x)
    for x in strings:
        truth = env._resolve("q0", x)
        result = matcher.match(x, index)
        if truth is None:
            assert result is None, x
        else:
            assert result is not None and texts[result.surface_index] == truth.canonical_text, x


def test_predicts_duplicates_correctly_when_the_true_hypothesis_is_known():
    """Posterior concentrated on the (in-grid) true matcher of a FakeEnvironment; every
    prediction made BEFORE a submission must agree with the environment's duplicate flag."""
    env = FakeEnvironment(pools=POOLS, max_edits=1)
    handle = open_episode(
        env, "q0", 20, ListRecorder(), np.random.default_rng(0), episode_id="dup-test"
    )
    post = _concentrated(FAKE_EQUIVALENT)
    assert post.duplicate_probability(FIRST, "q0") == 0.0
    first = handle.submit(FIRST)
    post.update(first, "q0")
    for x, is_dup in PROBES:
        predicted = post.duplicate_probability(x, "q0")
        feedback = handle.submit(x)
        assert bool(feedback.duplicate) == is_dup, x  # the fixture's own claim
        if is_dup:
            assert predicted > 0.85, (x, predicted)
        else:
            assert predicted < 0.05, (x, predicted)
        post.update(feedback, "q0")
    # once "mango" was credited by that loop, its variant is a predicted duplicate too
    assert post.duplicate_probability("mangp", "q0") > 0.85


def test_a_wrong_concentrated_hypothesis_predicts_wrongly():
    """The prediction really comes from the hypotheses: a case-sensitive matcher says LEMON is new."""
    post = _concentrated(FAKE_EQUIVALENT.model_copy(update={"normalizers": ()}))
    post.update(_fb("lemon", True, "id-lemon", "lemon"), "q0")
    assert post.duplicate_probability("LEMON", "q0") < 0.05
    assert post.duplicate_probability("lemmn", "q0") > 0.85


# ------------------------------------------------------------------------- pi_new modes

# duplicate_probability values printed (repr) by the code at commit 29f1306, before
# pi_new_mode existed, for the posterior built by ``_golden_posterior``.
GOLDEN_CONSTANT = {
    "cheddar": 0.8849156626506025,
    "CHEDDAR CHEESE": 0.5980000000000001,
    "bree": 0.8920000000000001,
    "brie": 0.8920000000000001,
    "qqqqqq": 0.010000000000000002,
    "cheddars": 0.8849156626506025,
    "the brie": 0.8872771084337351,
    "cheddar chese": 0.8920000000000001,
    "bri": 0.8920000000000001,
    "Brie ": 0.8317831325301206,
}


def _golden_posterior() -> HypothesisPosterior:
    post = HypothesisPosterior(hypothesis_grid())
    post.update(_fb("cheddar", True, "c", "cheddar cheese"), "q")
    post.update(_fb("brie", True, "b", "brie"), "q")
    post.update(_fb("Brie", True, "b", "brie"), "q")
    post.update(_fb("qqqqq", False), "q")
    post.update(_fb("chedar", False), "q")
    return post


def test_constant_mode_reproduces_the_pre_option_values_bit_for_bit():
    post = _golden_posterior()
    for x, expected in GOLDEN_CONSTANT.items():
        assert post.duplicate_probability(x, "q") == expected, x
        assert post.duplicate_probability(x, "q", "constant") == expected, x
        # pi0 / gamma are ignored by the constant mode
        assert post.duplicate_probability(x, "q", "constant", 0.3, 7.0) == expected, x


def test_unknown_mode_and_bad_distance_params_are_rejected():
    post = _golden_posterior()
    with pytest.raises(ValueError):
        post.duplicate_probability("brie", "q", "nope")
    with pytest.raises(ValueError):
        post.duplicate_probability("brie", "q", "distance", 1.0, 1.0)
    with pytest.raises(ValueError):
        post.duplicate_probability("brie", "q", "distance", 0.1, -1.0)


@pytest.mark.parametrize("pi0", [0.0, 0.02, 0.05, 0.1, 0.2, 0.9])
@pytest.mark.parametrize("gamma", [0.0, 0.5, 2.0, 8.0, 30.0])
def test_distance_pi_new_is_monotone_and_bounded(pi0, gamma):
    r = np.linspace(0.0, 1.0, 1001)
    pi = distance_pi_new(r, pi0, gamma)
    steps = np.diff(pi)
    assert np.all(steps >= 0.0)  # monotone non-decreasing in d / tau
    if gamma > 0.0:
        assert np.all(pi[1:] > pi[0])  # and it does increase
    assert np.all(pi >= pi0 - 1e-15)
    assert np.all(pi < 1.0)  # bounded away from 1, even on the threshold
    assert pi[0] == pytest.approx(pi0, abs=1e-15)
    assert pi[-1] == pytest.approx(1.0 - (1.0 - pi0) * np.exp(-gamma), abs=1e-15)
    if gamma == 0.0:
        np.testing.assert_allclose(pi, pi0, atol=1e-15)
    # ratios outside [0, 1] are clipped
    assert float(distance_pi_new(-0.5, pi0, gamma)) == pytest.approx(pi[0])
    assert float(distance_pi_new(1.5, pi0, gamma)) == pytest.approx(pi[-1])


def test_bound_ratio_is_the_used_fraction_of_the_threshold():
    cases = [
        # (spec, input, answer, expected d / tau)
        (FAKE_EQUIVALENT, "lemmn", "lemon", 1.0),  # 1 edit, strict bound floor(5/3) = 1
        (
            FAKE_EQUIVALENT.model_copy(update={"threshold": "medium"}),
            "lemmn",
            "lemon",
            0.5,
        ),  # bound 2
        (
            FAKE_EQUIVALENT.model_copy(update={"threshold": "loose"}),
            "lemmn",
            "lemon",
            1.0 / 3.0,
        ),  # bound 3
        (FAKE_EQUIVALENT, "LEMON", "lemon", 0.0),  # exact after case folding
        (MatcherSpec(metric="partial", threshold="loose"), "cheddar", "cheddar cheese", 0.0),
        (MatcherSpec(metric="partial", threshold="loose"), "abc", "abc", 0.0),  # bound 0 for n <= 3
    ]
    for spec, x, y, expected in cases:
        matcher = Matcher(spec)
        result = matcher.match(x, matcher.build_index([y], [y], [0.0]))
        assert result is not None, (spec.label(), x)
        assert matcher.bound_ratio(x, result) == pytest.approx(expected), (spec.label(), x)
    # partial compares the NORMALIZED cost with its band: 1 - 80/100 = 0.2 against loose 0.35
    partial = Matcher(MatcherSpec(metric="partial", threshold="loose"))
    result = partial.match("lemmn", partial.build_index(["lemon"], ["lemon"], [0.0]))
    assert result is not None
    assert partial.bound_ratio("lemmn", result) == pytest.approx(0.2 / 0.35)


def test_predict_detail_agrees_with_predict_and_ratios_are_in_range():
    post = _golden_posterior()
    known = post.known_answers("q")
    for x in GOLDEN_CONSTANT:
        pred, ratio = post.hset.predict_detail(x, known)
        np.testing.assert_array_equal(pred, post.hset.predict(x, known))
        assert np.all((ratio >= 0.0) & (ratio <= 1.0))
        assert np.all(ratio[pred < 0] == 0.0)
    pred, ratio = post.hset.predict_detail("brie", known)
    assert np.all(pred >= 0) and np.all(ratio == 0.0)  # an exact repeat uses none of the bound


def test_distance_mode_matches_its_formula_and_orders_exact_above_near_threshold():
    post = _golden_posterior()
    known = post.known_answers("q")
    k = len(known)
    pi0, gamma = 0.05, 2.0
    for x in GOLDEN_CONSTANT:
        pred, ratio = post.hset.predict_detail(x, known)
        keep = (1.0 - distance_pi_new(ratio, pi0, gamma)) * (pred >= 0)
        expected = float(post.probs @ ((1.0 - post.epsilon) * keep + post.epsilon * k / (k + 2)))
        value = post.duplicate_probability(x, "q", "distance", pi0, gamma)
        assert value == pytest.approx(expected, abs=1e-12)
        assert 0.0 <= value <= 1.0
    distance_brie = post.duplicate_probability("brie", "q", "distance", pi0, gamma)
    distance_bree = post.duplicate_probability("bree", "q", "distance", pi0, gamma)
    # exact repeat: pi_h = pi0 < the constant 0.1, so it is MORE confident than the constant mode
    assert distance_brie > post.duplicate_probability("brie", "q")
    # a variant near the threshold of most hypotheses is LESS likely a repeat than in constant mode
    assert distance_bree < post.duplicate_probability("bree", "q")
    assert distance_bree < distance_brie
    fresh = HypothesisPosterior(hypothesis_grid())
    assert fresh.duplicate_probability("brie", "q", "distance", pi0, gamma) == 0.0
