"""Frozen, timestamped prediction manifests (spec §11)."""

from __future__ import annotations

import json
import os
import stat

import pytest

from baleen.data.manifest import freeze_prediction_manifest, verify_prediction_manifest
from fakes import make_test_candidate

CREATED = "2026-11-27T08:00:00+00:00"


def _candidates():
    return [make_test_candidate("abcde", origin="evolution"), make_test_candidate("xyzzy", origin="evolution")]


def test_manifest_written_with_hash_name_and_content(tmp_path):
    path = freeze_prediction_manifest(
        _candidates(), "ckpt-123", tmp_path, created_at=CREATED, scores=[2.5, 1.0], metadata={"day": "2026-11-27"}
    )
    payload = json.loads(path.read_text())
    assert payload["checkpoint_hash"] == "ckpt-123"
    assert payload["created_at"] == CREATED
    assert payload["metadata"] == {"day": "2026-11-27"}
    assert payload["candidates"][0]["string"] == "abcde"
    assert payload["candidates"][0]["rank"] == 0
    assert payload["candidates"][1]["score"] == 1.0
    assert payload["sha256"][:16] in path.name
    assert "20261127T080000" in path.name
    assert verify_prediction_manifest(path)


def test_manifest_immutable(tmp_path):
    path = freeze_prediction_manifest(_candidates(), "ckpt-123", tmp_path, created_at=CREATED)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        freeze_prediction_manifest(_candidates(), "ckpt-123", tmp_path, created_at=CREATED)
    assert path.read_bytes() == before
    mode = os.stat(path).st_mode
    assert not mode & stat.S_IWUSR
    assert not mode & stat.S_IWGRP
    assert not mode & stat.S_IWOTH


def test_manifest_tampering_detected(tmp_path):
    path = freeze_prediction_manifest(_candidates(), "ckpt-123", tmp_path, created_at=CREATED)
    payload = json.loads(path.read_text())
    payload["candidates"][0]["string"] = "bonos"
    os.chmod(path, 0o644)
    path.write_text(json.dumps(payload))
    assert not verify_prediction_manifest(path)


def test_different_predictions_get_different_files(tmp_path):
    first = freeze_prediction_manifest(_candidates(), "ckpt-123", tmp_path, created_at=CREATED)
    second = freeze_prediction_manifest(_candidates()[:1], "ckpt-123", tmp_path, created_at=CREATED)
    assert first != second
    assert first.exists() and second.exists()


def test_scores_length_must_match(tmp_path):
    with pytest.raises(ValueError):
        freeze_prediction_manifest(_candidates(), "ckpt", tmp_path, created_at=CREATED, scores=[1.0])
