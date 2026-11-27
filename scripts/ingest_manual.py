"""Ingest manually collected real-game observations into a Parquet observation log.

Usage:
    python scripts/ingest_manual.py observations.csv --out data/real/<day>/

The CSV must follow data/real/TEMPLATE.csv. Blank cells stay unknown (None); nothing is
inferred. The file is validated and rejected on any problem. Observations are marked
is_synthetic=False and split="real". There is no truth table for real data.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from baleen.core.types import FeedbackPolicy
from baleen.data.ingest import IngestError, ingest_manual
from baleen.data.store import ObservationStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, help="manual observation CSV (see data/real/TEMPLATE.csv)")
    parser.add_argument("--out", type=Path, required=True, help="output directory for observations.parquet")
    parser.add_argument("--env-family", default="real_manual")
    parser.add_argument("--reward-min", type=float, default=1.0)
    parser.add_argument("--reward-max", type=float, default=10.0)
    parser.add_argument(
        "--reward-reveal",
        choices=["always", "never", "random"],
        default=None,
        help="declare the game's reward disclosure to enable missing-label checks",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing observations.parquet")
    args = parser.parse_args(argv)

    policy = None
    if args.reward_reveal is not None:
        policy = FeedbackPolicy(reward_reveal=args.reward_reveal)
    try:
        records = ingest_manual(
            args.csv,
            env_family=args.env_family,
            feedback_policy=policy,
            reward_range=(args.reward_min, args.reward_max),
        )
    except IngestError as error:
        print(f"ingest failed: {error}", file=sys.stderr)
        return 1
    store = ObservationStore(args.out)
    if store.observations_path.exists() and not args.overwrite:
        print(f"refusing to overwrite {store.observations_path} (pass --overwrite)", file=sys.stderr)
        return 1
    store.write(records)
    print(f"ingested {len(records)} real observations -> {store.observations_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
