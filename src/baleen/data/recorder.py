"""A ``Recorder`` (``core.interfaces.Recorder`` protocol) that builds observation + truth records."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from baleen.core.truth import QueryTruth
from baleen.core.types import Context, Feedback, QueryMeta
from baleen.data.schemas import ObservationRecord, TruthRecord, observation_id_for


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class RunRecorder:
    """Collects ``ObservationRecord``/``TruthRecord`` pairs in query order.

    Run-level metadata (``policy_name``, ``policy_version``, ``model_checkpoint``) can be
    changed between phases with ``set_metadata``. ``logical_clock`` is a per-recorder
    counter and is the deterministic ordering key; ``timestamp`` is wall-clock only.
    """

    def __init__(
        self,
        *,
        run_id: str,
        unit_id: str = "",
        policy_name: str | None = None,
        policy_version: str | None = None,
        model_checkpoint: str | None = None,
        clock: Callable[[], str] | None = None,
    ) -> None:
        self.run_id = run_id
        self.unit_id = unit_id
        self.policy_name = policy_name
        self.policy_version = policy_version
        self.model_checkpoint = model_checkpoint
        self._clock = clock if clock is not None else utc_now_iso
        self._logical_clock = 0
        self.observations: list[ObservationRecord] = []
        self.truths: list[TruthRecord] = []

    def set_metadata(
        self,
        *,
        policy_name: str | None,
        policy_version: str | None,
        model_checkpoint: str | None,
    ) -> None:
        self.policy_name = policy_name
        self.policy_version = policy_version
        self.model_checkpoint = model_checkpoint

    def mark(self) -> int:
        """The number of records so far (use with ``since``)."""
        return len(self.observations)

    def since(self, mark: int) -> list[tuple[ObservationRecord, TruthRecord]]:
        pairs = []
        for index in range(mark, len(self.observations)):
            pairs.append((self.observations[index], self.truths[index]))
        return pairs

    def record(self, context: Context, feedback: Feedback, truth: QueryTruth, meta: QueryMeta) -> None:
        observation_id = observation_id_for(self.run_id, meta.episode_id, meta.query_index)
        observation = ObservationRecord(
            observation_id=observation_id,
            run_id=self.run_id,
            unit_id=self.unit_id,
            env_id=meta.env_id,
            env_family=meta.env_family,
            split=meta.split,
            is_synthetic=meta.is_synthetic,
            episode_id=meta.episode_id,
            question_id=context.question_id,
            question_text=context.question_text,
            phase=meta.phase,
            kind=meta.kind,
            query_index=meta.query_index,
            logical_clock=self._logical_clock,
            timestamp=self._clock(),
            input_string=feedback.input_string,
            origin=meta.origin,
            parent_ids=tuple(meta.parent_ids),
            accepted=feedback.accepted,
            answer_id=feedback.answer_id,
            answer_text=feedback.answer_text,
            reward=feedback.reward,
            duplicate=feedback.duplicate,
            budget_remaining=feedback.budget_remaining,
            terminal=feedback.terminal,
            policy_name=self.policy_name,
            policy_version=self.policy_version,
            model_checkpoint=self.model_checkpoint,
        )
        canonical_id: str | None = None
        canonical_text: str | None = None
        raw_reward: float | None = None
        if truth.match is not None:
            canonical_id = truth.match.canonical_id
            canonical_text = truth.match.canonical_text
            raw_reward = float(truth.match.raw_reward)
        truth_record = TruthRecord(
            observation_id=observation_id,
            canonical_id=canonical_id,
            canonical_text=canonical_text,
            raw_reward=raw_reward,
            credited_reward_true=float(truth.credited_reward),
            duplicate_true=truth.duplicate,
            reward_revealed=truth.reward_revealed,
        )
        self._logical_clock += 1
        self.observations.append(observation)
        self.truths.append(truth_record)
