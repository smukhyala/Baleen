"""Freeze a timestamped, immutable prediction manifest before collecting observations.

Usage:
    python scripts/freeze_predictions.py --candidates top.csv --checkpoint <hash> \
        --out-dir data/real/predictions [--meta day=2026-11-27 ...]

The candidates CSV needs a ``string`` column; ``origin``, ``parent_ids`` (``;``-separated)
and ``score`` are optional. The manifest file refuses to be overwritten.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from baleen.core.types import Candidate
from baleen.data.manifest import freeze_prediction_manifest
from baleen.data.store import reconstructed_cid


def _read_candidates(path: Path) -> tuple[list[Candidate], list[float | None]]:
    candidates: list[Candidate] = []
    scores: list[float | None] = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "string" not in reader.fieldnames:
            raise ValueError("candidates CSV needs a 'string' column")
        for row in reader:
            string = row["string"]
            origin = (row.get("origin") or "").strip() or "unknown"
            parents: list[str] = []
            for part in (row.get("parent_ids") or "").split(";"):
                if part.strip() != "":
                    parents.append(part.strip())
            candidates.append(
                Candidate(string=string, origin=origin, parent_ids=tuple(parents), cid=reconstructed_cid(string, origin, parents))
            )
            raw_score = (row.get("score") or "").strip()
            if raw_score == "":
                scores.append(None)
            else:
                scores.append(float(raw_score))
    return candidates, scores


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True, help="hash of the frozen model checkpoint")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--meta", action="append", default=[], help="key=value metadata (repeatable)")
    args = parser.parse_args(argv)

    metadata: dict[str, str] = {}
    for item in args.meta:
        if "=" not in item:
            print(f"--meta expects key=value, got {item!r}", file=sys.stderr)
            return 2
        key, value = item.split("=", 1)
        metadata[key] = value
    try:
        candidates, scores = _read_candidates(args.candidates)
        path = freeze_prediction_manifest(candidates, args.checkpoint, args.out_dir, scores=scores, metadata=metadata)
    except (ValueError, FileExistsError) as error:
        print(f"freeze failed: {error}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
