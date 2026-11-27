"""Immutable observation and truth record schemas (spec §10).

Two tables are kept apart:

- ``ObservationRecord``: what was observable when the query was made (agent-safe apart
  from ``answer_text``, which training loaders never surface).
- ``TruthRecord``: eval-only hidden ground truth, keyed by ``observation_id``.

Value constraints (reward range, budget sign, index contiguity) are deliberately NOT
enforced by the schema, so that records can faithfully represent bad data loaded from disk.
``baleen.data.validation.validate`` is the integrity check.
"""

from __future__ import annotations

import uuid

from pydantic import BaseModel, ConfigDict

from baleen.core.types import FeedbackKind, Phase, Split

# Fixed namespace for observation ids (uuid5). Never change it: ids are persisted.
OBSERVATION_NAMESPACE = uuid.UUID("6f1b3c3e-8a51-5d0e-9d1c-0b5a1e3e2c7f")


def observation_id_for(run_id: str, episode_id: str, query_index: int) -> str:
    """``uuid5(namespace, f"{run_id}|{episode_id}|{query_index}")`` as a string."""
    return str(uuid.uuid5(OBSERVATION_NAMESPACE, f"{run_id}|{episode_id}|{query_index}"))


class _FrozenRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ObservationRecord(_FrozenRecord):
    """One query as it was observed. ``timestamp`` is wall-clock and excluded from determinism."""

    observation_id: str
    run_id: str
    unit_id: str = ""
    env_id: str
    env_family: str
    split: Split
    is_synthetic: bool
    episode_id: str
    question_id: str
    question_text: str
    phase: Phase
    kind: FeedbackKind
    query_index: int
    logical_clock: int
    timestamp: str | None
    input_string: str
    origin: str
    parent_ids: tuple[str, ...] = ()
    accepted: bool | None
    answer_id: str | None
    answer_text: str | None
    reward: float | None
    duplicate: bool | None
    budget_remaining: int | None
    terminal: bool | None
    policy_name: str | None = None
    policy_version: str | None = None
    model_checkpoint: str | None = None


class TruthRecord(_FrozenRecord):
    """Hidden ground truth for one observation. EVALUATION-ONLY."""

    observation_id: str
    canonical_id: str | None
    canonical_text: str | None
    raw_reward: float | None
    credited_reward_true: float
    duplicate_true: bool
    reward_revealed: bool


# Fields that are excluded from any determinism comparison.
NONDETERMINISTIC_FIELDS: tuple[str, ...] = ("timestamp",)
