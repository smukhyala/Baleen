"""Two-head reward models: P(accept) and E[reward | accept], plus P(reward >= 8 | accept).

Heads and the rows each one is fit on:

- **accept head** P(accept | x, q): every evaluation whose ``accepted`` is known. Rows with
  ``accepted is None`` (acceptance not revealed) are skipped, never treated as rejections.
- **reward head** E[r | accept, x, q]: only rows with ``accepted is True`` and a revealed
  ``reward``. Masked rewards (``None``) are EXCLUDED, never imputed as 0 (Review Focus #3).
- **high head** P(r >= high_threshold | accept, x, q): the same rows as the reward head.

``predict`` combines them: ``expected = p_accept * r_given_accept`` and
``p_high = p_accept * P(high | accept)``, the unconditional probability that a submission
scores high. A single model has no epistemic spread, so ``expected_std`` is zero; use
``BootstrapEnsemble`` (``baleen.models.uncertainty``) for uncertainty.

Degenerate data is expected in real runs and never crashes. Any head that cannot be fit
falls back to a smoothed constant with ``strength`` pseudo-observations of a documented prior
(``RewardPriors``):

- accept head with no rows, or only one class: ``(n_accepted + k * accept_rate) / (n + k)``
- reward head with fewer than ``min_reward_rows`` rows: ``(sum_r + k * reward_mean) / (n + k)``
- high head with fewer than ``min_reward_rows`` rows, or one class: ``(n_high + k * high_rate) / (n + k)``

The default prior constants match the session's synthetic reward rule
``r = 1 + round(9u)`` with ``u`` roughly uniform: mean 5.5, and P(r >= 8) = 0.3 at the
granularity of the 1..10 scale. The acceptance prior of 0.05 is weakly informative (most
random strings are rejected) and is swamped by any real data.
"""

from __future__ import annotations

import contextlib
import hashlib
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

from baleen.core.interfaces import RewardModel
from baleen.core.registry import REWARD_MODELS
from baleen.core.seeding import stable_hex
from baleen.core.types import Context, Evaluation, RewardPrediction
from baleen.models.features import ContextFeaturizer, JointFeaturizer, StringFeaturizer

UNFITTED = "unfitted"


@dataclass(frozen=True)
class RewardPriors:
    """Fallback constants for heads that cannot be fit (see module docstring)."""

    accept_rate: float = 0.05
    reward_mean: float = 5.5
    high_rate: float = 0.3
    strength: float = 2.0
    high_threshold: float = 8.0
    min_reward_rows: int = 5


def digest_arrays(arrays: Sequence[np.ndarray]) -> str:
    """A stable blake2b digest of numeric arrays (dtype, shape and contiguous bytes)."""
    h = hashlib.blake2b(digest_size=16)
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        h.update(str(contiguous.dtype).encode())
        h.update(str(contiguous.shape).encode())
        h.update(contiguous.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------- model families


class HeadFamily(ABC):
    """Which estimators back the heads, and how to fingerprint them."""

    name: str = "family"

    @abstractmethod
    def prepare(self, X: sp.csr_matrix) -> Any:
        """Convert the sparse design matrix into the estimator's input format."""

    @abstractmethod
    def classifier(self) -> Any: ...

    @abstractmethod
    def regressor(self) -> Any: ...

    @abstractmethod
    def fingerprint(self, estimator: Any) -> str: ...

    @abstractmethod
    def config(self) -> dict[str, Any]: ...

    def compute_scope(self) -> contextlib.AbstractContextManager[Any]:
        """A context entered around every fit/predict (e.g. to cap native threads)."""
        return contextlib.nullcontext()


class LinearFamily(HeadFamily):
    """L2 logistic regression for probabilities, ridge regression for rewards (sparse input)."""

    name = "logreg"

    def __init__(self, C: float, reward_alpha: float, max_iter: int, tol: float) -> None:
        self.C = C
        self.reward_alpha = reward_alpha
        self.max_iter = max_iter
        self.tol = tol

    def prepare(self, X: sp.csr_matrix) -> sp.csr_matrix:
        return X

    def classifier(self) -> LogisticRegression:
        return LogisticRegression(C=self.C, solver="lbfgs", max_iter=self.max_iter, tol=self.tol)

    def regressor(self) -> Ridge:
        return Ridge(alpha=self.reward_alpha)

    def fingerprint(self, estimator: Any) -> str:
        coef = np.asarray(estimator.coef_, dtype=np.float64)
        intercept = np.atleast_1d(np.asarray(estimator.intercept_, dtype=np.float64))
        return digest_arrays([coef, intercept])

    def config(self) -> dict[str, Any]:
        return {"C": self.C, "reward_alpha": self.reward_alpha, "max_iter": self.max_iter, "tol": self.tol}


class BoostedFamily(HeadFamily):
    """Histogram gradient-boosted trees (dense input; early stopping off for determinism).

    ``n_threads`` caps OpenMP threads during fit/predict. HGB output is bitwise identical
    across thread counts (verified), and an uncapped pool oversubscribes small fits and
    parallel workers. ``None`` leaves the native default.
    """

    name = "hgb"

    def __init__(
        self,
        max_iter: int,
        learning_rate: float,
        max_leaf_nodes: int,
        min_samples_leaf: int,
        l2_regularization: float,
        seed: int,
        n_threads: int | None,
    ) -> None:
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.seed = seed
        self.n_threads = n_threads

    def compute_scope(self) -> contextlib.AbstractContextManager[Any]:
        if self.n_threads is None:
            return contextlib.nullcontext()
        return threadpool_limits(limits=self.n_threads, user_api="openmp")

    def prepare(self, X: sp.csr_matrix) -> np.ndarray:
        return X.toarray()

    def _kwargs(self) -> dict[str, Any]:
        return {
            "max_iter": self.max_iter,
            "learning_rate": self.learning_rate,
            "max_leaf_nodes": self.max_leaf_nodes,
            "min_samples_leaf": self.min_samples_leaf,
            "l2_regularization": self.l2_regularization,
            "early_stopping": False,
            "random_state": self.seed,
        }

    def classifier(self) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(**self._kwargs())

    def regressor(self) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(**self._kwargs())

    def fingerprint(self, estimator: Any) -> str:
        arrays: list[np.ndarray] = [np.atleast_1d(np.asarray(estimator._baseline_prediction, dtype=np.float64))]
        predictors = getattr(estimator, "_predictors", None)
        if predictors is None:
            arrays.append(np.array([estimator.n_iter_]))
            return digest_arrays(arrays)
        for iteration in predictors:
            for predictor in iteration:
                nodes = predictor.nodes
                # hash field by field: structured arrays may contain uninitialized padding bytes
                for field in nodes.dtype.names:
                    arrays.append(np.ascontiguousarray(nodes[field]))
        return digest_arrays(arrays)

    def config(self) -> dict[str, Any]:
        return self._kwargs()


# ---------------------------------------------------------------------------- heads


class Head(ABC):
    @abstractmethod
    def predict(self, X: Any) -> np.ndarray:
        """Predict on an already ``prepare``d design matrix."""

    @abstractmethod
    def fingerprint(self) -> str: ...


class ConstantHead(Head):
    def __init__(self, value: float) -> None:
        self.value = float(value)

    def predict(self, X: Any) -> np.ndarray:
        return np.full(X.shape[0], self.value, dtype=np.float64)

    def fingerprint(self) -> str:
        return f"const:{self.value!r}"


class ProbabilityHead(Head):
    def __init__(self, estimator: Any, family: HeadFamily) -> None:
        self.estimator = estimator
        self.family = family
        classes = list(estimator.classes_)
        self.positive_column = classes.index(1)

    def predict(self, X: Any) -> np.ndarray:
        proba = self.estimator.predict_proba(X)
        return np.asarray(proba[:, self.positive_column], dtype=np.float64)

    def fingerprint(self) -> str:
        return "proba:" + self.family.fingerprint(self.estimator)


class RegressionHead(Head):
    """A fitted regressor, clipped to the range of rewards it was trained on."""

    def __init__(self, estimator: Any, family: HeadFamily, low: float, high: float) -> None:
        self.estimator = estimator
        self.family = family
        self.low = float(low)
        self.high = float(high)

    def predict(self, X: Any) -> np.ndarray:
        raw = np.asarray(self.estimator.predict(X), dtype=np.float64)
        return np.clip(raw, self.low, self.high)

    def fingerprint(self) -> str:
        return f"reg:{self.family.fingerprint(self.estimator)}:{self.low!r}:{self.high!r}"


def fit_probability_head(
    family: HeadFamily,
    X: Any,
    labels: np.ndarray,
    prior_rate: float,
    strength: float,
) -> Head:
    """Fit a classifier, or fall back to a smoothed base rate if fewer than two classes exist."""
    n = int(labels.shape[0])
    n_positive = int(labels.sum())
    if n == 0 or n_positive == 0 or n_positive == n:
        return ConstantHead((n_positive + strength * prior_rate) / (n + strength))
    estimator = family.classifier()
    estimator.fit(X, labels.astype(np.int64))
    return ProbabilityHead(estimator, family)


def fit_regression_head(
    family: HeadFamily,
    X: Any,
    targets: np.ndarray,
    prior_mean: float,
    strength: float,
    min_rows: int,
) -> Head:
    """Fit a regressor, or fall back to a prior-shrunk mean when there are too few rows."""
    n = int(targets.shape[0])
    if n < max(min_rows, 1):
        return ConstantHead((float(targets.sum()) + strength * prior_mean) / (n + strength))
    estimator = family.regressor()
    estimator.fit(X, targets)
    return RegressionHead(estimator, family, float(targets.min()), float(targets.max()))


# ---------------------------------------------------------------------------- the model


class TwoHeadRewardModel(RewardModel):
    """Acceptance and conditional-reward heads over string (and optionally context) features.

    ``use_context=False`` drops the context block entirely: question text is never read, so
    the model is a pure function of the candidate string (the question-conditioning ablation).
    ``predict(strings, context=None)`` gives a context-marginal prediction: the context block
    is all zeros.
    """

    def __init__(
        self,
        family: HeadFamily,
        *,
        use_context: bool = True,
        string_featurizer: StringFeaturizer | None = None,
        n_context_buckets: int = 512,
        priors: RewardPriors | None = None,
    ) -> None:
        self.family = family
        self.use_context = bool(use_context)
        self.priors = priors if priors is not None else RewardPriors()
        string_part = string_featurizer if string_featurizer is not None else StringFeaturizer()
        context_part: ContextFeaturizer | None = None
        if self.use_context:
            context_part = ContextFeaturizer(n_buckets=n_context_buckets)
        self.featurizer = JointFeaturizer(string_part, context_part)
        self.n_context_buckets = n_context_buckets
        self.accept_head: Head | None = None
        self.reward_head: Head | None = None
        self.high_head: Head | None = None
        self.n_fit_rows = 0
        self._checkpoint = UNFITTED

    def fit(self, evaluations: Sequence[Evaluation]) -> None:
        strings: list[str] = []
        texts: list[str] = []
        accept_labels: list[bool] = []
        reward_rows: list[int] = []
        reward_values: list[float] = []
        for evaluation in evaluations:
            if evaluation.accepted is None:
                continue  # acceptance not revealed: no head may use this row
            local_index = len(strings)
            strings.append(evaluation.candidate.string)
            if self.use_context:
                texts.append(evaluation.question_text)
            accepted = evaluation.accepted is True
            accept_labels.append(accepted)
            if accepted and evaluation.reward is not None:
                reward_rows.append(local_index)
                reward_values.append(float(evaluation.reward))

        context_texts: list[str] | None = None
        if self.use_context:
            context_texts = texts
        X = self.featurizer.transform(strings, context_texts)
        labels = np.array(accept_labels, dtype=bool)
        rewards = np.array(reward_values, dtype=np.float64)
        priors = self.priors

        high_labels = rewards >= priors.high_threshold
        with self.family.compute_scope():
            X_accept = self.family.prepare(X)
            self.accept_head = fit_probability_head(
                self.family, X_accept, labels, priors.accept_rate, priors.strength
            )
            X_reward = self.family.prepare(X[np.array(reward_rows, dtype=np.int64)])
            self.reward_head = fit_regression_head(
                self.family, X_reward, rewards, priors.reward_mean, priors.strength, priors.min_reward_rows
            )
            if rewards.shape[0] < priors.min_reward_rows:
                n_high = int(high_labels.sum())
                n_rows = int(rewards.shape[0])
                self.high_head = ConstantHead(
                    (n_high + priors.strength * priors.high_rate) / (n_rows + priors.strength)
                )
            else:
                self.high_head = fit_probability_head(
                    self.family, X_reward, high_labels, priors.high_rate, priors.strength
                )
        self.n_fit_rows = len(strings)
        self._checkpoint = stable_hex(
            "two_head",
            self.family.name,
            sorted(self.family.config().items()),
            self.use_context,
            self.featurizer.string.config(),
            self.n_context_buckets,
            sorted(asdict(priors).items()),
            self.accept_head.fingerprint(),
            self.reward_head.fingerprint(),
            self.high_head.fingerprint(),
        )

    def predict(self, strings: Sequence[str], context: Context | None) -> RewardPrediction:
        if self.accept_head is None or self.reward_head is None or self.high_head is None:
            raise RuntimeError("fit() must be called before predict()")
        n = len(strings)
        if n == 0:
            empty = np.zeros(0, dtype=np.float64)
            return RewardPrediction(empty, empty.copy(), empty.copy(), empty.copy(), empty.copy())
        texts: list[str] | None = None
        if self.use_context and context is not None:
            text = context.question_text
            texts = []
            for _ in range(n):
                texts.append(text)
        X_sparse = self.featurizer.transform(list(strings), texts)
        with self.family.compute_scope():
            X = self.family.prepare(X_sparse)
            p_accept = np.clip(self.accept_head.predict(X), 0.0, 1.0)
            r_given_accept = self.reward_head.predict(X)
            p_high_given_accept = np.clip(self.high_head.predict(X), 0.0, 1.0)
        return RewardPrediction(
            p_accept=p_accept,
            r_given_accept=r_given_accept,
            expected=p_accept * r_given_accept,
            expected_std=np.zeros(n, dtype=np.float64),
            p_high=p_accept * p_high_given_accept,
        )

    def checkpoint_id(self) -> str:
        return self._checkpoint


# ---------------------------------------------------------------------------- registrations


def _priors(
    accept_prior_rate: float,
    reward_prior_mean: float,
    high_prior_rate: float,
    prior_strength: float,
    high_threshold: float,
    min_reward_rows: int,
) -> RewardPriors:
    return RewardPriors(
        accept_rate=accept_prior_rate,
        reward_mean=reward_prior_mean,
        high_rate=high_prior_rate,
        strength=prior_strength,
        high_threshold=high_threshold,
        min_reward_rows=min_reward_rows,
    )


@REWARD_MODELS.register("logreg")
def build_logreg(
    use_context: bool = True,
    C: float = 1.0,
    reward_alpha: float = 1.0,
    max_iter: int = 500,
    tol: float = 1e-4,
    max_length: int = 16,
    n_ngram_buckets: int = 4096,
    n_affix_buckets: int = 1024,
    n_cv_buckets: int = 256,
    n_context_buckets: int = 512,
    accept_prior_rate: float = 0.05,
    reward_prior_mean: float = 5.5,
    high_prior_rate: float = 0.3,
    prior_strength: float = 2.0,
    high_threshold: float = 8.0,
    min_reward_rows: int = 5,
) -> TwoHeadRewardModel:
    """Sparse L2 logistic accept/high heads plus a ridge reward head."""
    return TwoHeadRewardModel(
        LinearFamily(C=C, reward_alpha=reward_alpha, max_iter=max_iter, tol=tol),
        use_context=use_context,
        string_featurizer=StringFeaturizer(max_length, n_ngram_buckets, n_affix_buckets, n_cv_buckets),
        n_context_buckets=n_context_buckets,
        priors=_priors(
            accept_prior_rate, reward_prior_mean, high_prior_rate, prior_strength, high_threshold, min_reward_rows
        ),
    )


@REWARD_MODELS.register("hgb")
def build_hgb(
    use_context: bool = True,
    max_iter: int = 100,
    learning_rate: float = 0.1,
    max_leaf_nodes: int = 31,
    min_samples_leaf: int = 20,
    l2_regularization: float = 0.0,
    seed: int = 0,
    n_threads: int | None = 4,
    max_length: int = 16,
    n_ngram_buckets: int = 128,
    n_affix_buckets: int = 64,
    n_cv_buckets: int = 32,
    n_context_buckets: int = 32,
    accept_prior_rate: float = 0.05,
    reward_prior_mean: float = 5.5,
    high_prior_rate: float = 0.3,
    prior_strength: float = 2.0,
    high_threshold: float = 8.0,
    min_reward_rows: int = 5,
) -> TwoHeadRewardModel:
    """Gradient-boosted trees on a compact dense featurization (HGB needs dense input)."""
    return TwoHeadRewardModel(
        BoostedFamily(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            seed=seed,
            n_threads=n_threads,
        ),
        use_context=use_context,
        string_featurizer=StringFeaturizer(max_length, n_ngram_buckets, n_affix_buckets, n_cv_buckets),
        n_context_buckets=n_context_buckets,
        priors=_priors(
            accept_prior_rate, reward_prior_mean, high_prior_rate, prior_strength, high_threshold, min_reward_rows
        ),
    )
