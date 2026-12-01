"""Abstract interfaces every pluggable component implements.

Agent code never receives an ``Environment``; it receives an ``EpisodeHandle`` or a
``DiscoveryAccess`` from ``baleen.core.access``. The underscore methods on ``Environment``
are hidden-state accessors reserved for the access layer and the evaluator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from baleen.core.truth import AnswerRecord, MatchTruth, QueryTruth
from baleen.core.types import (
    Action,
    Candidate,
    Context,
    DiscoveryResult,
    Evaluation,
    Feedback,
    FeedbackPolicy,
    PoolEntry,
    QueryMeta,
    RewardPrediction,
    Split,
)

if TYPE_CHECKING:
    from baleen.core.access import DiscoveryAccess


class Environment(ABC):
    """A black-box matching system F(q, x) -> (y, r, f). Holds hidden state."""

    def __init__(
        self,
        *,
        env_id: str,
        family: str,
        split: Split,
        feedback_policy: FeedbackPolicy,
        salt: str,
        is_synthetic: bool = True,
    ) -> None:
        self.env_id = env_id
        self.family = family
        self.split = split
        self.feedback_policy = feedback_policy
        self.salt = salt
        self.is_synthetic = is_synthetic

    @abstractmethod
    def contexts(self) -> list[Context]:
        """The observable questions of this environment, in a stable order."""

    @abstractmethod
    def _resolve(self, question_id: str, x: str) -> MatchTruth | None:
        """HIDDEN. Apply the hidden matcher to ``x`` for ``question_id``."""

    @abstractmethod
    def _answer_pool(self, question_id: str) -> list[AnswerRecord]:
        """HIDDEN. The full hidden answer pool for ``question_id`` (oracles/analysis only)."""

    def _hidden_spec(self) -> dict[str, Any]:
        """HIDDEN. A description of the hidden matcher/reward rule (evaluation only)."""
        return {}


class EnvironmentFamily(ABC):
    """A distribution over environments, built from a registry ``ComponentSpec``.

    The runner first asks for the category universe of a "world" (natural families ignore
    ``world_seed``; synthetic families generate a fresh lexicon per world), splits the
    categories by connected components, then instantiates independent environments per split.
    """

    name: str = "family"

    @abstractmethod
    def universe(self, world_seed: int) -> dict[str, frozenset[str]]:
        """Category id -> normalized member surfaces (canonical + aliases), for splitting."""

    @abstractmethod
    def make_environment(
        self,
        *,
        env_id: str,
        split: Split,
        category_ids: Sequence[str],
        instance_seed: int,
        world_seed: int,
        exclude_members: frozenset[str] = frozenset(),
    ) -> Environment:
        """One environment over ``category_ids`` (one question per category).

        ``exclude_members`` lists normalized member surfaces to drop from the hidden pools
        before subsampling and reward assignment. The runner uses it to remove test-split
        members within edit distance 1 of any training member (a leakage defense).
        """

    def category_dates(self, world_seed: int) -> dict[str, str]:
        """Category id -> ISO date (``YYYY-MM-DD``), for ``split_mode: temporal``.

        Only dated families (the Krillion archive) implement this.
        """
        raise NotImplementedError(f"family {self.name!r} has no category dates; split_mode 'temporal' needs a dated family")


class Generator(ABC):
    """Proposes candidate strings in input space. Sees only answer-free ``Evaluation``s."""

    name: str = "generator"

    @abstractmethod
    def propose(self, n: int, rng: np.random.Generator) -> list[Candidate]:
        """Return ``n`` new candidates."""

    def update(self, evaluations: Sequence[Evaluation]) -> None:  # noqa: B027 - optional hook
        """Optionally adapt to outcomes of previously proposed candidates."""


class DiscoveryMethod(ABC):
    """Spends a discovery budget on training (and rerank) queries to build a candidate pool."""

    name: str = "discovery"

    @abstractmethod
    def run(self, access: DiscoveryAccess, budget: int, rng: np.random.Generator) -> DiscoveryResult:
        """Return a pool sorted best-first plus every answer-free evaluation made."""


class RewardModel(ABC):
    """Predicts acceptance and reward for strings in a context."""

    @abstractmethod
    def fit(self, evaluations: Sequence[Evaluation]) -> None:
        """Fit on answer-free evaluations; masked rewards (None) must be excluded, never zeroed."""

    @abstractmethod
    def predict(self, strings: Sequence[str], context: Context | None) -> RewardPrediction:
        """Predict for each string; ``context=None`` asks for a context-marginal prediction."""

    def checkpoint_id(self) -> str:
        """A stable identifier of the fitted state, recorded in observation logs."""
        return "unfitted"


class EnsembleRewardModel(RewardModel):
    """A reward model made of members whose spread gives epistemic uncertainty."""

    @property
    @abstractmethod
    def members(self) -> list[RewardModel]:
        """The fitted ensemble members (used e.g. by Thompson sampling)."""


class Policy(ABC):
    """Chooses submissions within deployment runs. Driven by the runner, never holds a handle."""

    name: str = "policy"

    @abstractmethod
    def begin_run(
        self,
        pool: Sequence[PoolEntry],
        model: RewardModel | None,
        rng: np.random.Generator,
    ) -> None:
        """Start a deployment run (one held-out environment) with a candidate pool."""

    @abstractmethod
    def begin_question(self, context: Context, budget: int) -> None:
        """Start one question with ``budget`` submissions."""

    @abstractmethod
    def select(self) -> Action:
        """Choose the next action for the current question."""

    @abstractmethod
    def observe(self, feedback: Feedback) -> None:
        """Receive feedback for the last action."""

    def end_question(self) -> None:  # noqa: B027 - optional hook
        """Optional hook after a question finishes."""

    def end_run(self) -> None:  # noqa: B027 - optional hook
        """Optional hook after a deployment run finishes."""


class Recorder(Protocol):
    """Receives every query with its ground truth. Implemented by the runner/data layer."""

    def record(
        self,
        context: Context,
        feedback: Feedback,
        truth: QueryTruth,
        meta: QueryMeta,
    ) -> None: ...


class NullRecorder:
    """A recorder that discards everything."""

    def record(
        self,
        context: Context,
        feedback: Feedback,
        truth: QueryTruth,
        meta: QueryMeta,
    ) -> None:
        return None
