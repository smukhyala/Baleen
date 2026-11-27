"""scripts/ingest_manual.py and scripts/freeze_predictions.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)


def _manual_csv(path: Path, reward: str) -> Path:
    header = (ROOT / "data" / "real" / "TEMPLATE.csv").read_text().strip()
    columns = header.split(",")
    values = {
        "run_id": "day-1",
        "env_id": "krillion-day-1",
        "episode_id": "dive-1",
        "question_id": "q1",
        "question_text": "Name a kind of fish",
        "query_index": "0",
        "input_string": "bonos",
        "kind": "submit",
        "accepted": "true",
        "reward": reward,
        "budget_remaining": "4",
        "origin": "manual",
    }
    cells = []
    for column in columns:
        cells.append(values.get(column, ""))
    path.write_text(header + "\n" + ",".join(cells) + "\n")
    return path


def test_ingest_script_writes_parquet(tmp_path):
    source = _manual_csv(tmp_path / "obs.csv", reward="")
    out = tmp_path / "ingested"
    result = _run(["scripts/ingest_manual.py", str(source), "--out", str(out)])
    assert result.returncode == 0, result.stderr
    frame = pl.read_parquet(out / "observations.parquet")
    assert frame.height == 1
    assert frame["reward"].to_list() == [None]
    assert frame["split"].to_list() == ["real"]
    assert not (out / "truth.parquet").exists()
    again = _run(["scripts/ingest_manual.py", str(source), "--out", str(out)])
    assert again.returncode != 0


def test_ingest_script_fails_on_invalid_file(tmp_path):
    source = _manual_csv(tmp_path / "obs.csv", reward="99")
    result = _run(["scripts/ingest_manual.py", str(source), "--out", str(tmp_path / "x")])
    assert result.returncode != 0
    assert "invalid_reward" in result.stderr


def test_freeze_script_writes_manifest(tmp_path):
    candidates = tmp_path / "cands.csv"
    candidates.write_text("string,origin,score\nabcde,evolution,2.5\nxyzzy,evolution,\n")
    out = tmp_path / "manifests"
    result = _run(
        [
            "scripts/freeze_predictions.py",
            "--candidates",
            str(candidates),
            "--checkpoint",
            "ckpt-9",
            "--out-dir",
            str(out),
            "--meta",
            "day=2026-11-27",
        ]
    )
    assert result.returncode == 0, result.stderr
    files = sorted(out.glob("predictions_*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text())
    assert payload["checkpoint_hash"] == "ckpt-9"
    assert payload["metadata"] == {"day": "2026-11-27"}
    assert payload["candidates"][1]["score"] is None
