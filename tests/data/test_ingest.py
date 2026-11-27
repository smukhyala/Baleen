"""Manual real-game observation ingestion."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from baleen.core.types import FeedbackPolicy
from baleen.data.ingest import INGEST_COLUMNS, IngestError, ingest_manual
from baleen.data.schemas import observation_id_for

ROOT = Path(__file__).resolve().parents[2]


def _write(path: Path, rows: list[dict[str, str]], columns: list[str] | None = None) -> Path:
    header = columns if columns is not None else list(INGEST_COLUMNS)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for row in rows:
            full = {}
            for column in header:
                full[column] = row.get(column, "")
            writer.writerow(full)
    return path


def _row(index: int, **overrides: str) -> dict[str, str]:
    row = {
        "run_id": "day-2026-11-27",
        "env_id": "krillion-2026-11-27",
        "episode_id": "dive-1",
        "question_id": "q1",
        "question_text": "Name a kind of fish",
        "timestamp": "2026-11-27T09:00:00+00:00",
        "query_index": str(index),
        "input_string": "bonos",
        "kind": "submit",
        "accepted": "true",
        "answer_text": "bonito",
        "reward": "7",
        "duplicate": "false",
        "budget_remaining": str(4 - index),
        "terminal": "false",
        "origin": "manual",
    }
    for key, value in overrides.items():
        row[key] = value
    return row


def test_ingest_marks_real_and_derives_ids(tmp_path):
    path = _write(tmp_path / "obs.csv", [_row(0), _row(1, input_string="sonos")])
    records = ingest_manual(path)
    assert len(records) == 2
    first = records[0]
    assert first.is_synthetic is False
    assert first.split == "real"
    assert first.phase == "test"
    assert first.observation_id == observation_id_for("day-2026-11-27", "dive-1", 0)
    assert first.reward == 7.0
    assert first.accepted is True
    assert records[1].logical_clock == 1


def test_ingest_blank_reward_stays_none(tmp_path):
    path = _write(tmp_path / "obs.csv", [_row(0, reward="", accepted="", answer_text="", duplicate="", terminal="")])
    record = ingest_manual(path)[0]
    assert record.reward is None
    assert record.accepted is None
    assert record.answer_text is None
    assert record.duplicate is None
    assert record.terminal is None
    assert record.answer_id is None
    assert record.policy_name is None


def test_ingest_preserves_input_whitespace(tmp_path):
    path = _write(tmp_path / "obs.csv", [_row(0, input_string="the ")])
    assert ingest_manual(path)[0].input_string == "the "


def test_ingest_rejects_invalid_reward(tmp_path):
    path = _write(tmp_path / "obs.csv", [_row(0, reward="42")])
    with pytest.raises(IngestError) as excinfo:
        ingest_manual(path)
    assert "invalid_reward" in str(excinfo.value)


def test_ingest_reward_range_configurable(tmp_path):
    path = _write(tmp_path / "obs.csv", [_row(0, reward="42")])
    assert ingest_manual(path, reward_range=(1.0, 100.0))[0].reward == 42.0


def test_ingest_rejects_index_gap(tmp_path):
    path = _write(tmp_path / "obs.csv", [_row(0), _row(2, budget_remaining="3")])
    with pytest.raises(IngestError):
        ingest_manual(path)


def test_ingest_rejects_blank_required_field(tmp_path):
    path = _write(tmp_path / "obs.csv", [_row(0, question_id="")])
    with pytest.raises(IngestError) as excinfo:
        ingest_manual(path)
    assert "row 2" in str(excinfo.value)


def test_ingest_rejects_bad_boolean(tmp_path):
    path = _write(tmp_path / "obs.csv", [_row(0, accepted="maybe")])
    with pytest.raises(IngestError):
        ingest_manual(path)


def test_ingest_rejects_missing_column(tmp_path):
    columns = list(INGEST_COLUMNS)
    columns.remove("input_string")
    path = _write(tmp_path / "obs.csv", [_row(0)], columns=columns)
    with pytest.raises(IngestError):
        ingest_manual(path)


def test_ingest_checks_missing_labels_against_declared_policy(tmp_path):
    path = _write(tmp_path / "obs.csv", [_row(0, reward="")])
    with pytest.raises(IngestError) as excinfo:
        ingest_manual(path, feedback_policy=FeedbackPolicy(reward_reveal="always"))
    assert "missing_label" in str(excinfo.value)


def test_template_matches_ingest_columns_and_has_no_rows():
    template = ROOT / "data" / "real" / "TEMPLATE.csv"
    with template.open(newline="") as handle:
        reader = csv.reader(handle)
        rows = list(reader)
    assert rows[0] == list(INGEST_COLUMNS)
    assert len(rows) == 1
    assert ingest_manual(template) == []
