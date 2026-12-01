"""Build the Krillion archive lexicon from the fetched archive (see environments/krillion_archive.py).

Reads ``data/external/krillion_archive/`` (written by ``scripts/fetch_krillion_archive.py``) and
writes the gitignored ``data/external/krillion_archive/lexicon_v1.jsonl``. It also writes the
committed provenance manifest ``data/lexicons/krillion_archive_v1.manifest.json``. The manifest
records:

- the lexicon's sha256;
- the normalization and reward rules;
- the build statistics;
- the member count of each category;
- the sha256 of every source file.

It holds no answer text.

Usage: python scripts/build_krillion_lexicon.py
"""

from __future__ import annotations

import json
from collections import Counter

from baleen.environments import krillion_archive as ka


def main() -> None:
    dives = ka.assemble_dives(ka.ARCHIVE_DIR)
    records, stats = ka.build_records(dives)
    ka.write_records(records, ka.DEFAULT_LEXICON_PATH)
    log = json.loads((ka.ARCHIVE_DIR / "fetch_log.json").read_text())
    sources: dict[str, str] = {}
    for name in sorted(log["files"]):
        sources[name] = log["files"][name]["sha256"]
    sizes: dict[str, int] = {}
    tiers: Counter[int] = Counter()
    n_members = 0
    for record in records:
        sizes[record["cid"]] = len(record["members"])
        n_members += len(record["members"])
        for member in record["members"]:
            tiers[int(member[2])] += 1
    dates = sorted({record["date"] for record in records})
    tier_counts: dict[str, int] = {}
    for score in sorted(tiers):
        tier_counts[str(score)] = tiers[score]
    extra = {
        "source": "krilliongame.com archive of krillion.io public daily reveal data (third party; not redistributed)",
        "fetched_at": log["fetched_at"],
        "dates": [dates[0], dates[-1]],
        "n_dates": len(dates),
        "n_categories": len(records),
        "n_members": n_members,
        "build_stats": stats,
        "members_by_score": tier_counts,
        "category_sizes": sizes,
        "source_files_sha256": sources,
    }
    ka.write_manifest(ka.DEFAULT_LEXICON_PATH, ka.DEFAULT_MANIFEST_PATH, extra)
    ordered = sorted(sizes.values())
    print(f"{len(records)} categories over {len(dates)} dates ({dates[0]} .. {dates[-1]}); {n_members} members")
    print(f"members per category: min {ordered[0]}, median {ordered[len(ordered) // 2]}, max {ordered[-1]}")
    print(f"build stats: {stats}")
    print(f"members by score: {tier_counts}")
    print(f"-> {ka.DEFAULT_LEXICON_PATH}\n-> {ka.DEFAULT_MANIFEST_PATH}")


if __name__ == "__main__":
    main()
