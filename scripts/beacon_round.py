"""Which drand round is the registered beacon? (docs/preregistration_v2.md, "Seeds").

    python scripts/beacon_round.py --push-time 2026-11-29T18:40:12Z

``--push-time`` is the GitHub push time of the registration commit: the ``created_at`` of the
PushEvent that carried it (``gh api repos/<owner>/<repo>/events``). The script prints the first
quicknet round at least 24 h later, when it is published, and the URL to fetch it from. Its
``randomness`` field is the ``--beacon`` value for ``scripts/registration_seeds.py``. The script
makes no network request.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

from baleen.evaluation.registration import QUICKNET_CHAIN, beacon_round_time, target_beacon_round


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--push-time", required=True, help="ISO 8601, e.g. 2026-11-29T18:40:12Z")
    args = parser.parse_args()
    push = datetime.fromisoformat(args.push_time.replace("Z", "+00:00"))
    if push.tzinfo is None:
        raise SystemExit("--push-time needs a timezone (use the GitHub created_at, which ends in Z)")
    round_number = target_beacon_round(int(push.timestamp()))
    published = datetime.fromtimestamp(beacon_round_time(round_number), tz=UTC)
    print(f"round: {round_number}")
    print(f"published: {published.isoformat()}")
    print(f"url: https://api.drand.sh/{QUICKNET_CHAIN}/public/{round_number}")


if __name__ == "__main__":
    main()
