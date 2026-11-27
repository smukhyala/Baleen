"""``HypothesisPosterior.duplicate_probability``: P(x autocorrects to an already-known answer)."""

from __future__ import annotations

import numpy as np
import pytest

from baleen.core.access import open_episode
from baleen.core.types import Feedback
from baleen.identification.hypotheses import hypothesis_grid
from baleen.identification.inference import HypothesisPosterior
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
