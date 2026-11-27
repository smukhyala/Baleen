"""Hypothesis posterior: consistency likelihood with an epsilon floor, predictive, EIG, scoring."""

from __future__ import annotations

import numpy as np
import pytest

from baleen.core.types import Feedback
from baleen.identification.hypotheses import hypothesis_grid
from baleen.identification.inference import (
    OUTCOMES,
    HypothesisPosterior,
    predict_outcomes,
    score_posterior,
    score_predictions,
)


def _fb(x: str, accepted: bool | None, answer_id: str | None = None, text: str | None = None) -> Feedback:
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


def test_update_penalizes_exactly_the_inconsistent_hypotheses():
    grid = hypothesis_grid()
    post = HypothesisPosterior(grid)
    mask = post.update(_fb("cheddar", True, "id1", "cheddar cheese"), "q")
    assert mask is not None
    for i, spec in enumerate(grid):
        if spec.metric == "partial":
            assert mask[i], spec
        if spec.metric == "levenshtein" and spec.threshold == "strict":
            assert not mask[i], spec
    probs = post.probs
    assert probs.sum() == pytest.approx(1.0)
    consistent = probs[mask]
    inconsistent = probs[~mask]
    assert consistent.min() / inconsistent.max() == pytest.approx(0.98 / 0.02)
    assert post.known_answers("q") == ("cheddar cheese",)
    # A second hit on the same answer id is checked against the known text.
    mask2 = post.update(_fb("CHEDDAR CHEESE", True, "id1", "cheddar cheese"), "q")
    for i, spec in enumerate(grid):
        assert bool(mask2[i]) == ("case" in spec.normalizers), spec


def test_rejection_is_consistent_only_when_no_known_answer_is_within_threshold():
    grid = hypothesis_grid()
    post = HypothesisPosterior(grid)
    post.update(_fb("bonobo", True, "b", "bonobo"), "q")
    mask = post.update(_fb("Bonobo", False), "q")
    for i, spec in enumerate(grid):
        if "case" in spec.normalizers:
            assert not mask[i], spec


def test_masked_feedback_is_uninformative():
    post = HypothesisPosterior(hypothesis_grid())
    before = post.probs.copy()
    assert post.update(_fb("bonobo", None), "q") is None
    np.testing.assert_allclose(post.probs, before)


def test_epsilon_floor_no_zero_likelihood():
    grid = hypothesis_grid()
    post = HypothesisPosterior(grid, epsilon=0.02)
    post.update(_fb("bonobo", True, "b", "bonobo"), "q")
    for _ in range(400):
        post.update(_fb("bonobo", False), "q")  # contradicts every hypothesis
        post.update(_fb("zzzzzzzz", True, "b", "bonobo"), "q")  # contradicts most
    probs = post.probs
    assert np.all(np.isfinite(probs))
    assert np.all(probs > 0.0)
    assert probs.sum() == pytest.approx(1.0)
    assert np.all(np.isfinite(post.log_posterior))


def test_predictive_and_eig():
    grid = hypothesis_grid()
    post = HypothesisPosterior(grid)
    post.update(_fb("cheddar", True, "c", "cheddar cheese"), "q")
    pred = post.predictive("Cheddar", "q", "cheddar cheese")
    assert set(pred) == set(OUTCOMES)
    assert sum(pred.values()) == pytest.approx(1.0)
    assert post.eig("Cheddar", "q") > 0.01
    # Every hypothesis rejects this string: nothing to learn.
    assert post.eig("qqqqqqqqqqqqqqq", "q") == pytest.approx(0.0, abs=1e-9)
    for x in ["Cheddar", "cheddar cheese", "chedar"]:
        assert post.eig(x, "q") >= -1e-12


def test_predict_outcomes_is_a_pure_function_of_the_snapshot():
    grid = hypothesis_grid()
    post = HypothesisPosterior(grid)
    post.update(_fb("cheddar", True, "c", "cheddar cheese"), "q")
    probes = ["Cheddar", "cheddar cheese", "qqqqqqqq", "chedda"]
    out = predict_outcomes(post.probs, grid, probes, ("cheddar cheese",), "cheddar cheese")
    assert out.shape == (4, 3)
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
    for i, x in enumerate(probes):
        pred = post.predictive(x, "q", "cheddar cheese")
        np.testing.assert_allclose(out[i], [pred["reject"], pred["same_as_anchor"], pred["other"]])
    assert out[2, 0] > 0.8  # gibberish is predicted rejected


def test_score_posterior_with_truth_as_argument():
    grid = hypothesis_grid()
    probs = np.full(54, 0.1 / 52)
    true_spec = grid[7]
    probs[7] = 0.5
    probs[6] = 0.4
    classes = [[6, 7]]
    for i in range(54):
        if i not in (6, 7):
            classes.append([i])
    scores = score_posterior(probs, grid, true_spec, classes)
    assert scores["in_hypothesis_space"] is True
    assert scores["mass_true_class"] == pytest.approx(0.9)
    assert scores["map_class_correct"] is True
    assert scores["mass_true_spec"] == pytest.approx(0.5)
    for factor in ("metric", "normalizers", "threshold", "collision"):
        assert 0.0 <= scores[f"marginal_true_{factor}"] <= 1.0
    assert scores["entropy"] > 0.0
    outside = score_posterior(probs, grid, grid[0].model_copy(update={"metric": "phonetic"}), classes)
    assert outside["in_hypothesis_space"] is False
    assert outside["mass_true_class"] == 0.0
    assert outside["map_class_correct"] is False


def test_score_predictions():
    pred = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.5, 0.25, 0.25]])
    outcomes = np.array([0, 1, 2])
    scores = score_predictions(pred, outcomes)
    expected_ll = -np.mean(np.log([0.8, 0.7, 0.25]))
    assert scores["log_loss"] == pytest.approx(expected_ll)
    expected_brier = np.mean([0.04 + 0.01 + 0.01, 0.04 + 0.09 + 0.01, 0.25 + 0.0625 + 0.5625])
    assert scores["brier"] == pytest.approx(expected_brier)
    assert scores["accuracy"] == pytest.approx(2 / 3)
    assert 0.0 <= scores["ece"] <= 1.0
