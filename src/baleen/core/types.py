"""Agent-visible value types.

Everything in this module may be seen by agent code (generators, models, policies,
identification). Hidden ground truth lives in ``baleen.core.truth`` instead and is
firewalled away from agent code by ``tests/test_firewall.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

Split = Literal["train", "val", "test", "real"]
Phase = Literal["discovery", "rerank", "test", "probe"]
FeedbackKind = Literal["submit", "probe"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Context(_Frozen):
    """The observable context of one question in one environment."""

    env_id: str
    question_id: str
    question_text: str


class FeedbackPolicy(_Frozen):
    """What an environment discloses, declared up front (public game rules, not hidden state)."""

    submissions_per_question: int = Field(default=20, ge=0)
    reveals_accept: bool = True
    reveals_answer_text: bool = True
    reward_reveal: Literal["always", "never", "random"] = "always"
    reward_reveal_prob: float = Field(default=0.5, ge=0.0, le=1.0)
    probe_channel: bool = False
    probe_cost: int = Field(default=1, ge=0)
    probe_reveals_answer: bool = True
    probe_reveals_reward: bool = False


class Feedback(_Frozen):
    """The only thing an agent observes after a query.

    ``answer_text`` is FIREWALLED: only ``identification/``, ``data/``, ``evaluation/`` and
    ``core/`` may read it. Candidate generation must never use it (spec constraint 1).
    ``reward`` is the credited points for this submission (0 when rejected or duplicate);
    ``None`` means the reward was not revealed and must never be imputed as 0.
    """

    kind: FeedbackKind
    input_string: str
    accepted: bool | None
    answer_id: str | None
    answer_text: str | None
    reward: float | None
    duplicate: bool | None
    budget_remaining: int
    terminal: bool


class Action(_Frozen):
    """A policy decision: submit a string, probe with a string, or stop the question early."""

    kind: Literal["submit", "probe", "stop"]
    string: str | None = None

    @classmethod
    def submit(cls, string: str) -> Action:
        return cls(kind="submit", string=string)

    @classmethod
    def probe(cls, string: str) -> Action:
        return cls(kind="probe", string=string)

    @classmethod
    def stop(cls) -> Action:
        return cls(kind="stop", string=None)


class ComponentSpec(_Frozen):
    """A registry name plus constructor params, as written in YAML configs."""

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Candidate:
    """A candidate input string with provenance. ``cid`` is a stable content hash."""

    string: str
    origin: str
    parent_ids: tuple[str, ...]
    cid: str


@dataclass(frozen=True, slots=True)
class Evaluation:
    """One (candidate, question) outcome as an agent may use it. No answer text, by construction."""

    candidate: Candidate
    env_id: str
    question_id: str
    question_text: str
    phase: Phase
    accepted: bool | None
    reward: float | None


def make_evaluation(candidate: Candidate, context: Context, feedback: Feedback, phase: Phase) -> Evaluation:
    """The canonical way to turn a query outcome into an answer-free ``Evaluation``."""
    return Evaluation(
        candidate=candidate,
        env_id=context.env_id,
        question_id=context.question_id,
        question_text=context.question_text,
        phase=phase,
        accepted=feedback.accepted,
        reward=feedback.reward,
    )


@dataclass(frozen=True)
class PoolEntry:
    """A discovered candidate with its training/validation statistics.

    ``selection_score`` is the score used for static ranking. ``DiscoveryResult.pool`` is
    sorted by it, best first.
    """

    candidate: Candidate
    n_train: int
    train_mean: float
    train_accept_rate: float
    n_val: int
    val_mean: float | None
    val_accept_rate: float | None
    selection_score: float


@dataclass(frozen=True)
class DiscoveryResult:
    pool: list[PoolEntry]
    evaluations: list[Evaluation]
    queries_used: int


@dataclass(frozen=True)
class RewardPrediction:
    """Per-string predictions, aligned with the input string order.

    ``expected == p_accept * r_given_accept``; ``expected_std`` is epistemic spread
    (e.g. across ensemble members; zeros for a single model).
    """

    p_accept: np.ndarray
    r_given_accept: np.ndarray
    expected: np.ndarray
    expected_std: np.ndarray
    p_high: np.ndarray


@dataclass(frozen=True)
class QueryMeta:
    """Bookkeeping that the access layer passes to the recorder with every query."""

    env_id: str
    env_family: str
    split: Split
    is_synthetic: bool
    episode_id: str
    query_index: int
    phase: Phase
    kind: FeedbackKind
    origin: str
    parent_ids: tuple[str, ...]
