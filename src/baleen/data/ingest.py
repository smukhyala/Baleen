"""Manual ingestion of real-game observations (spec §10-11).

Real observations are typed in by a person from permitted, manual play. Nothing here
contacts the game. Ingestion never fills blanks: a blank cell becomes ``None`` (an unknown),
never a default value or an inferred correction. Every file is validated on ingest.

Column template: ``data/real/TEMPLATE.csv``. Required (non-blank) columns are listed in
``REQUIRED_COLUMNS``; all other columns may be blank or absent. ``parent_ids`` is a
``;``-separated list. Booleans accept true/false/1/0/yes/no.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

from baleen.core.types import FeedbackPolicy
from baleen.data.schemas import ObservationRecord, observation_id_for
from baleen.data.validation import validate

INGEST_COLUMNS: tuple[str, ...] = (
    "run_id",
    "env_id",
    "episode_id",
    "question_id",
    "question_text",
    "timestamp",
    "query_index",
    "input_string",
    "kind",
    "accepted",
    "answer_id",
    "answer_text",
    "reward",
    "duplicate",
    "budget_remaining",
    "terminal",
    "origin",
    "parent_ids",
    "policy_name",
    "policy_version",
    "model_checkpoint",
)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "run_id",
    "env_id",
    "episode_id",
    "question_id",
    "question_text",
    "query_index",
    "input_string",
    "kind",
    "origin",
)

_TRUE = {"true", "1", "yes", "y", "t"}
_FALSE = {"false", "0", "no", "n", "f"}


class IngestError(ValueError):
    """A manual observation file failed parsing or validation."""


def _blank(value: str | None) -> bool:
    return value is None or value.strip() == ""


def _optional_text(value: str | None) -> str | None:
    if _blank(value):
        return None
    return value


def _optional_bool(value: str | None, column: str, row_number: int) -> bool | None:
    if _blank(value):
        return None
    lowered = value.strip().lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise IngestError(f"row {row_number}: column '{column}' has non-boolean value {value!r}")


def _optional_int(value: str | None, column: str, row_number: int) -> int | None:
    if _blank(value):
        return None
    try:
        return int(value.strip())
    except ValueError as error:
        raise IngestError(f"row {row_number}: column '{column}' has non-integer value {value!r}") from error


def _optional_float(value: str | None, column: str, row_number: int) -> float | None:
    if _blank(value):
        return None
    try:
        return float(value.strip())
    except ValueError as error:
        raise IngestError(f"row {row_number}: column '{column}' has non-numeric value {value!r}") from error


def _parse_row(row: Mapping[str, str], row_number: int, logical_clock: int, env_family: str) -> ObservationRecord:
    for column in REQUIRED_COLUMNS:
        if _blank(row.get(column)):
            raise IngestError(f"row {row_number}: required column '{column}' is blank")
    kind = row["kind"].strip()
    if kind != "submit" and kind != "probe":
        raise IngestError(f"row {row_number}: kind must be 'submit' or 'probe', got {kind!r}")
    timestamp = _optional_text(row.get("timestamp"))
    if timestamp is not None:
        try:
            datetime.fromisoformat(timestamp.strip())
        except ValueError as error:
            raise IngestError(f"row {row_number}: timestamp {timestamp!r} is not ISO-8601") from error
    query_index = _optional_int(row["query_index"], "query_index", row_number)
    parent_ids: list[str] = []
    raw_parents = row.get("parent_ids")
    if not _blank(raw_parents):
        for part in raw_parents.split(";"):
            if part.strip() != "":
                parent_ids.append(part.strip())
    run_id = row["run_id"].strip()
    episode_id = row["episode_id"].strip()
    return ObservationRecord(
        observation_id=observation_id_for(run_id, episode_id, query_index),
        run_id=run_id,
        unit_id="",
        env_id=row["env_id"].strip(),
        env_family=env_family,
        split="real",
        is_synthetic=False,
        episode_id=episode_id,
        question_id=row["question_id"].strip(),
        question_text=row["question_text"].strip(),
        phase="test",
        kind=kind,
        query_index=query_index,
        logical_clock=logical_clock,
        timestamp=timestamp,
        input_string=row["input_string"],
        origin=row["origin"].strip(),
        parent_ids=tuple(parent_ids),
        accepted=_optional_bool(row.get("accepted"), "accepted", row_number),
        answer_id=_optional_text(row.get("answer_id")),
        answer_text=_optional_text(row.get("answer_text")),
        reward=_optional_float(row.get("reward"), "reward", row_number),
        duplicate=_optional_bool(row.get("duplicate"), "duplicate", row_number),
        budget_remaining=_optional_int(row.get("budget_remaining"), "budget_remaining", row_number),
        terminal=_optional_bool(row.get("terminal"), "terminal", row_number),
        policy_name=_optional_text(row.get("policy_name")),
        policy_version=_optional_text(row.get("policy_version")),
        model_checkpoint=_optional_text(row.get("model_checkpoint")),
    )


def ingest_manual(
    path: Path,
    *,
    env_family: str = "real_manual",
    feedback_policy: FeedbackPolicy | None = None,
    reward_range: tuple[float, float] = (1.0, 10.0),
) -> list[ObservationRecord]:
    """Parse and validate a manual observation CSV. Raises ``IngestError`` on any problem.

    Records get ``is_synthetic=False``, ``split="real"``, ``phase="test"``. When
    ``feedback_policy`` is given, it is applied to every environment for the
    missing-label and impossible-budget checks.
    """
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        for column in REQUIRED_COLUMNS:
            if column not in header:
                raise IngestError(f"missing required column '{column}'")
        for column in header:
            if column not in INGEST_COLUMNS:
                raise IngestError(f"unknown column '{column}'")
        records: list[ObservationRecord] = []
        row_number = 1
        for row in reader:
            row_number += 1
            records.append(_parse_row(row, row_number, len(records), env_family))

    policies: dict[str, FeedbackPolicy] | None = None
    if feedback_policy is not None:
        policies = {}
        for record in records:
            policies[record.env_id] = feedback_policy
    report = validate(records, policies=policies, reward_range=reward_range)
    if not report.ok:
        lines = []
        for issue in report.issues:
            lines.append(f"{issue.check}: {issue.message} (episode={issue.episode_id})")
        raise IngestError("validation failed:\n" + "\n".join(lines))
    return records
