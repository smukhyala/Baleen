"""Bayesian inference over a discrete hypothesis space, from the agent's own feedback.

**Observation model.** For a query x on question q with known-answer set K (answers already
revealed for q; see ``hypotheses.HypothesisSet``), hypothesis h is *consistent* with:

- a rejection iff h matches x to no answer in K;
- an acceptance revealing a known answer y in K iff h maps x to y among K;
- an acceptance revealing a new answer y iff h maps x to y among K + {y}.

The likelihood is ``1 - epsilon`` when consistent and ``epsilon`` otherwise (the epsilon floor
means no hypothesis ever reaches zero mass). Feedback without acceptance or without answer text
for a new answer is uninformative. Revealed answers are then added to K.

**Predictive model** (for EIG and held-out prediction). Unknown pool members may catch any
query, so under h: if h maps x to a known answer, P(that answer) = 1 - pi_new and
P(new answer) = pi_new; if h rejects x on K, P(reject) = 1 - pi_new and P(new) = pi_new. Each
row is smoothed as ``(1 - epsilon) * p + epsilon / n_outcomes``. ``predictive`` collapses the
outcomes to {reject, same_as_anchor, other}; ``duplicate_probability`` is the posterior mass on
the known-answer outcomes (x would repeat an answer already revealed in that question).

Scoring against ground truth is done by pure functions that take the truth as an ARGUMENT
(``score_posterior``, ``score_predictions``); this module never touches hidden state.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from baleen.core.types import Feedback
from baleen.identification.hypotheses import HypothesisSet, public_prior
from baleen.matching.matcher import MatcherSpec

OUTCOMES: tuple[str, str, str] = ("reject", "same_as_anchor", "other")
FACTORS: tuple[str, ...] = ("metric", "normalizers", "threshold", "collision")

# pi_new modes of ``duplicate_probability`` (only; predictive / EIG always use the constant).
PI_NEW_MODES: tuple[str, ...] = ("constant", "distance")
# "distance" defaults, chosen on VALIDATION ONLY: 20 fresh val-category f3_mixed instances of the
# pre-registered split; minimum log-loss of P(dup) over every unsubmitted pool string after each
# newly credited answer along fixed_ranking / greedy trajectories (167,693 strings). The surface is
# flat for pi0 in [0, 0.03] at gamma ~ 0.25 (pi0 is weakly identified: exact repeats are rare).
DISTANCE_PI0 = 0.01
DISTANCE_GAMMA = 0.25


def distance_pi_new(ratio: np.ndarray | float, pi0: float, gamma: float) -> np.ndarray:
    """``pi_new(r) = 1 - (1 - pi0) * exp(-gamma * r)`` for bound ratios ``r = d / tau`` in [0, 1].

    The probability that an UNREVEALED pool answer catches ``x`` although hypothesis h maps it
    to a known answer at cost d with threshold tau. Reading: unrevealed answers fall within the
    used fraction r of the threshold at rate gamma (so none does with prob. ``exp(-gamma r)``),
    and pi0 covers distance-independent ways (ties, frequency-weighted collisions). Monotone
    non-decreasing in r (strictly when gamma > 0), equal to pi0 at r = 0, and bounded in
    ``[pi0, 1 - (1 - pi0) exp(-gamma)]``, a subset of ``[pi0, 1)``. gamma = 0 is the constant pi0.
    """
    if not 0.0 <= pi0 < 1.0:
        raise ValueError("pi0 must be in [0, 1)")
    if gamma < 0.0 or not np.isfinite(gamma):
        raise ValueError("gamma must be finite and non-negative")
    r = np.clip(np.asarray(ratio, dtype=np.float64), 0.0, 1.0)
    return 1.0 - (1.0 - pi0) * np.exp(-gamma * r)


def _logsumexp(values: np.ndarray) -> float:
    top = float(values.max())
    return top + float(np.log(np.exp(values - top).sum()))


def _entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    safe = np.where(p > 0.0, p, 1.0)
    return -(p * np.log(safe)).sum(axis=axis)


def _three_way(pred: np.ndarray, anchor_index: int, epsilon: float, pi_new: float) -> np.ndarray:
    """Per-hypothesis distribution over (reject, same_as_anchor, other), smoothed."""
    n = pred.shape[0]
    rows = np.zeros((n, 3), dtype=np.float64)
    for h in range(n):
        if pred[h] < 0:
            rows[h, 0] = 1.0 - pi_new
            rows[h, 2] = pi_new
        elif anchor_index >= 0 and pred[h] == anchor_index:
            rows[h, 1] = 1.0 - pi_new
            rows[h, 2] = pi_new
        else:
            rows[h, 2] = 1.0
    return (1.0 - epsilon) * rows + epsilon / 3.0


class HypothesisPosterior:
    """Posterior over hypotheses, updated from ``Feedback`` per question (``context_key``)."""

    def __init__(
        self,
        hypotheses: Sequence[MatcherSpec],
        epsilon: float = 0.02,
        pi_new: float = 0.1,
        prior: np.ndarray | None = None,
        prior_fn: Callable[[str], float] = public_prior,
    ) -> None:
        if not 0.0 < epsilon < 0.5:
            raise ValueError("epsilon must be in (0, 0.5)")
        if not 0.0 <= pi_new < 1.0:
            raise ValueError("pi_new must be in [0, 1)")
        self.hypotheses: list[MatcherSpec] = list(hypotheses)
        self.hset = HypothesisSet(self.hypotheses, prior_fn)
        self.epsilon = epsilon
        self.pi_new = pi_new
        n = len(self.hypotheses)
        if prior is None:
            weights = np.full(n, 1.0 / n)
        else:
            weights = np.asarray(prior, dtype=np.float64)
            if weights.shape != (n,) or np.any(weights <= 0.0):
                raise ValueError("prior must be a positive vector, one entry per hypothesis")
            weights = weights / weights.sum()
        self.log_posterior = np.log(weights)
        self.n_inconsistent = np.zeros(n, dtype=np.int64)
        self.n_informative = 0
        self._known: dict[str, list[tuple[str, str | None]]] = {}
        self._log_consistent = float(np.log(1.0 - epsilon))
        self._log_inconsistent = float(np.log(epsilon))

    # ------------------------------------------------------------------ state
    @property
    def probs(self) -> np.ndarray:
        return np.exp(self.log_posterior - _logsumexp(self.log_posterior))

    def known_answers(self, context_key: str) -> tuple[str, ...]:
        texts: list[str] = []
        for _answer_id, text in self._known.get(context_key, []):
            if text is not None:
                texts.append(text)
        return tuple(texts)

    def map_index(self) -> int:
        return int(np.argmax(self.log_posterior))

    def class_mass(self, classes: Sequence[Sequence[int]]) -> np.ndarray:
        probs = self.probs
        out = np.zeros(len(classes), dtype=np.float64)
        for c, members in enumerate(classes):
            for h in members:
                out[c] += probs[h]
        return out

    def map_class(self, classes: Sequence[Sequence[int]]) -> int:
        return int(np.argmax(self.class_mass(classes)))

    def prob_of(self, spec: MatcherSpec) -> float:
        probs = self.probs
        total = 0.0
        for h, candidate in enumerate(self.hypotheses):
            if candidate == spec:
                total += float(probs[h])
        return total

    def entropy(self) -> float:
        return float(_entropy(self.probs))

    # ----------------------------------------------------------------- update
    def consistency(self, feedback: Feedback, context_key: str = "default") -> np.ndarray | None:
        """Boolean consistency of every hypothesis with ``feedback``, or None if uninformative."""
        if feedback.accepted is None:
            return None
        x = feedback.input_string
        known = self.known_answers(context_key)
        if not feedback.accepted:
            return self.hset.predict(x, known) < 0
        if feedback.answer_id is None:
            return None
        for answer_id, text in self._known.get(context_key, []):
            if answer_id == feedback.answer_id:
                if text is None:
                    return None
                return self.hset.predict(x, known) == known.index(text)
        if feedback.answer_text is None:
            return None
        extended = (*known, feedback.answer_text)
        return self.hset.predict(x, extended) == len(known)

    def update(self, feedback: Feedback, context_key: str = "default") -> np.ndarray | None:
        """Bayes update from one feedback; returns the consistency mask (None if uninformative)."""
        mask = self.consistency(feedback, context_key)
        if mask is not None:
            loglik = np.where(mask, self._log_consistent, self._log_inconsistent)
            self.log_posterior = self.log_posterior + loglik
            self.log_posterior = self.log_posterior - _logsumexp(self.log_posterior)
            self.n_inconsistent = self.n_inconsistent + (~mask).astype(np.int64)
            self.n_informative += 1
        self._remember(feedback, context_key)
        return mask

    def _remember(self, feedback: Feedback, context_key: str) -> None:
        if not feedback.accepted or feedback.answer_id is None:
            return
        entries = self._known.setdefault(context_key, [])
        for answer_id, _text in entries:
            if answer_id == feedback.answer_id:
                return
        entries.append((feedback.answer_id, feedback.answer_text))

    # ------------------------------------------------------------- prediction
    def predictive(self, x: str, context_key: str, anchor_answer: str | None) -> dict[str, float]:
        """Posterior predictive over (reject, same_as_anchor, other) for query ``x``."""
        known = self.known_answers(context_key)
        anchor_index = known.index(anchor_answer) if anchor_answer in known else -1
        rows = _three_way(self.hset.predict(x, known), anchor_index, self.epsilon, self.pi_new)
        mixture = self.probs @ rows
        return {"reject": float(mixture[0]), "same_as_anchor": float(mixture[1]), "other": float(mixture[2])}

    def outcome_matrix(self, x: str, context_key: str) -> np.ndarray:
        """Per-hypothesis distribution over (reject, known_0..known_{k-1}, new)."""
        known = self.known_answers(context_key)
        pred = self.hset.predict(x, known)
        n_outcomes = len(known) + 2
        rows = np.zeros((len(self.hypotheses), n_outcomes), dtype=np.float64)
        for h in range(len(self.hypotheses)):
            if pred[h] < 0:
                rows[h, 0] = 1.0 - self.pi_new
            else:
                rows[h, 1 + int(pred[h])] = 1.0 - self.pi_new
            rows[h, n_outcomes - 1] += self.pi_new
        return (1.0 - self.epsilon) * rows + self.epsilon / n_outcomes

    def eig(self, x: str, context_key: str) -> float:
        """Expected information gain (nats) about the hypothesis from querying ``x``."""
        rows = self.outcome_matrix(x, context_key)
        probs = self.probs
        mixture = probs @ rows
        value = float(_entropy(mixture) - probs @ _entropy(rows, axis=1))
        return max(value, 0.0)

    def duplicate_probability(
        self,
        x: str,
        context_key: str,
        pi_new_mode: str = "constant",
        pi0: float = DISTANCE_PI0,
        gamma: float = DISTANCE_GAMMA,
    ) -> float:
        """Posterior predictive probability that ``x`` autocorrects to an ALREADY-KNOWN answer.

        With ``K`` the k known answers of ``context_key`` (revealed by the agent's own queries)
        and ``m_h = 1`` when hypothesis h maps ``x`` to some answer in ``K`` (else 0)::

            P(dup | x) = sum_h p(h) * [ (1 - epsilon) * (1 - pi_h) * m_h + epsilon * k / (k + 2) ]

        ``pi_h`` is the probability that an unrevealed pool answer catches ``x`` instead:

        - ``pi_new_mode="constant"`` (default): ``pi_h = self.pi_new`` for every h. This is
          exactly the mass ``outcome_matrix`` puts on its k known-answer outcomes (the same
          pi_new / epsilon conventions as the predictive and EIG, which never change); pi0 and
          gamma are ignored.
        - ``pi_new_mode="distance"``: ``pi_h = distance_pi_new(r_h, pi0, gamma)`` with ``r_h`` the
          fraction ``d / tau`` of h's acceptance bound that h's match of ``x`` to its known answer
          uses (``HypothesisSet.predict_detail``). An exact repeat after normalization (r = 0)
          keeps pi0; a match on the threshold (r = 1) is likely beaten by an unrevealed answer.

        It is 0 when no answer is known (k = 0) and at most ``(1 - epsilon)(1 - min pi_h) +
        epsilon``. A pure function of the posterior and the known answers. Known answers whose
        text was never revealed cannot be simulated and are ignored. In a submit-only game every
        known answer is a credited one, so this is the probability that submitting ``x`` scores
        0 as a repeat; answers revealed only by non-scoring probe-channel queries are known but
        not credited, so there it over-states the repeat probability.
        """
        if pi_new_mode not in PI_NEW_MODES:
            raise ValueError(f"unknown pi_new_mode '{pi_new_mode}'. Known: {list(PI_NEW_MODES)}")
        known = self.known_answers(context_key)
        k = len(known)
        if k == 0:
            return 0.0
        if pi_new_mode == "constant":
            mapped = (self.hset.predict(x, known) >= 0).astype(np.float64)
            per_hypothesis = (1.0 - self.epsilon) * (1.0 - self.pi_new) * mapped + self.epsilon * k / (k + 2)
        else:
            pred, ratio = self.hset.predict_detail(x, known)
            mapped = (pred >= 0).astype(np.float64)
            keep = 1.0 - distance_pi_new(ratio, pi0, gamma)
            per_hypothesis = (1.0 - self.epsilon) * keep * mapped + self.epsilon * k / (k + 2)
        value = float(self.probs @ per_hypothesis)
        return min(max(value, 0.0), 1.0)


def predict_outcomes(
    probs: np.ndarray,
    hypotheses: Sequence[MatcherSpec],
    probe_strings: Sequence[str],
    known_answers: Sequence[str],
    anchor_answer: str | None,
    *,
    epsilon: float = 0.02,
    pi_new: float = 0.1,
    prior_fn: Callable[[str], float] = public_prior,
) -> np.ndarray:
    """Predicted (reject, same_as_anchor, other) probabilities for each probe, shape (n, 3).

    A pure function of a posterior snapshot ``probs`` and the known answers of the probes'
    question, so the evaluator can score any snapshot against ground-truth outcomes.
    """
    hset = HypothesisSet(hypotheses, prior_fn)
    known = tuple(known_answers)
    anchor_index = known.index(anchor_answer) if anchor_answer in known else -1
    weights = np.asarray(probs, dtype=np.float64)
    out = np.zeros((len(probe_strings), 3), dtype=np.float64)
    for i, x in enumerate(probe_strings):
        rows = _three_way(hset.predict(x, known), anchor_index, epsilon, pi_new)
        out[i] = weights @ rows
    return out


def _factor_value(spec: MatcherSpec, factor: str) -> object:
    values: dict[str, object] = {
        "metric": spec.metric,
        "normalizers": spec.normalizers,
        "threshold": spec.threshold,
        "collision": spec.collision,
    }
    return values[factor]


def score_posterior(
    probs: np.ndarray,
    hypotheses: Sequence[MatcherSpec],
    true_spec: MatcherSpec,
    classes: Sequence[Sequence[int]],
) -> dict[str, object]:
    """Score a posterior snapshot against the TRUE spec, which the caller passes in.

    Returns: whether the truth is in the hypothesis space; mass on the true spec and on its
    equivalence class; whether the MAP class is the true class; the posterior marginal of the
    true value of each factor and whether the factor's marginal MAP equals it; entropies.
    """
    weights = np.asarray(probs, dtype=np.float64)
    true_index = -1
    for h, spec in enumerate(hypotheses):
        if spec == true_spec:
            true_index = h
    class_mass = np.zeros(len(classes), dtype=np.float64)
    true_class = -1
    for c, members in enumerate(classes):
        for h in members:
            class_mass[c] += weights[h]
            if h == true_index:
                true_class = c
    map_class = int(np.argmax(class_mass)) if len(classes) else -1
    out: dict[str, object] = {
        "in_hypothesis_space": true_index >= 0,
        "mass_true_spec": float(weights[true_index]) if true_index >= 0 else 0.0,
        "mass_true_class": float(class_mass[true_class]) if true_class >= 0 else 0.0,
        "map_class_correct": true_class >= 0 and map_class == true_class,
        "map_index": int(np.argmax(weights)),
        "entropy": float(_entropy(weights)),
        "class_entropy": float(_entropy(class_mass)),
        "n_classes": len(classes),
    }
    for factor in FACTORS:
        truth = _factor_value(true_spec, factor)
        marginals: dict[object, float] = {}
        for h, spec in enumerate(hypotheses):
            value = _factor_value(spec, factor)
            marginals[value] = marginals.get(value, 0.0) + float(weights[h])
        out[f"marginal_true_{factor}"] = marginals.get(truth, 0.0)
        best_value = None
        best_mass = -1.0
        for value, mass in marginals.items():
            if mass > best_mass:
                best_value = value
                best_mass = mass
        out[f"map_{factor}_correct"] = best_value == truth
    return out


def score_predictions(predicted: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Log-loss, Brier score, top-label ECE and accuracy of (n, 3) predictions vs outcome ids."""
    pred = np.asarray(predicted, dtype=np.float64)
    labels = np.asarray(outcomes, dtype=np.int64)
    n = pred.shape[0]
    if n == 0:
        return {"log_loss": float("nan"), "brier": float("nan"), "ece": float("nan"), "accuracy": float("nan")}
    picked = pred[np.arange(n), labels]
    log_loss = float(-np.mean(np.log(np.clip(picked, 1e-12, 1.0))))
    onehot = np.zeros_like(pred)
    onehot[np.arange(n), labels] = 1.0
    brier = float(np.mean(((pred - onehot) ** 2).sum(axis=1)))
    confidence = pred.max(axis=1)
    correct = (pred.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo = edges[b]
        hi = edges[b + 1]
        if b == n_bins - 1:
            in_bin = (confidence >= lo) & (confidence <= hi)
        else:
            in_bin = (confidence >= lo) & (confidence < hi)
        count = int(in_bin.sum())
        if count == 0:
            continue
        ece += abs(float(correct[in_bin].mean()) - float(confidence[in_bin].mean())) * count / n
    return {"log_loss": log_loss, "brier": brier, "ece": float(ece), "accuracy": float(correct.mean())}
