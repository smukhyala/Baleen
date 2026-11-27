"""Frozen prediction manifests for prospective evaluation (spec §11).

A manifest records, before any observation is collected, which candidates a frozen
checkpoint predicts. Files are timestamped, named by their sha256, written with exclusive
creation (never overwritten) and made read-only. Predictions are never altered afterwards.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from baleen.core.types import Candidate

MANIFEST_SCHEMA = "baleen.prediction_manifest/v1"


def _digest(body: Mapping[str, Any]) -> str:
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def freeze_prediction_manifest(
    candidates: Sequence[Candidate],
    checkpoint_hash: str,
    out_dir: Path,
    *,
    created_at: str | None = None,
    scores: Sequence[float | None] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Write an immutable manifest and return its path. Raises ``FileExistsError`` on reuse."""
    if scores is not None and len(scores) != len(candidates):
        raise ValueError("scores must align with candidates")
    created = created_at if created_at is not None else datetime.now(UTC).isoformat()
    stamp = datetime.fromisoformat(created).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    entries = []
    for rank, candidate in enumerate(candidates):
        score = None
        if scores is not None and scores[rank] is not None:
            score = float(scores[rank])
        entries.append(
            {
                "rank": rank,
                "string": candidate.string,
                "origin": candidate.origin,
                "parent_ids": list(candidate.parent_ids),
                "cid": candidate.cid,
                "score": score,
            }
        )
    body: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "created_at": created,
        "checkpoint_hash": checkpoint_hash,
        "metadata": dict(metadata) if metadata is not None else {},
        "candidates": entries,
    }
    sha = _digest(body)
    payload = dict(body)
    payload["sha256"] = sha
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"predictions_{stamp}_{sha[:16]}.json"
    with path.open("x") as handle:
        handle.write(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False))
        handle.write("\n")
    os.chmod(path, 0o444)
    return path


def verify_prediction_manifest(path: Path) -> bool:
    """True iff the stored sha256 matches the manifest body."""
    payload = json.loads(Path(path).read_text())
    stored = payload.pop("sha256", None)
    return stored is not None and stored == _digest(payload)
