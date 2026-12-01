"""Build the Krillion alias overlay (see environments/krillion_archive.py, "Aliases").

Source: the public repo xushuping42-pixel/getkrillion, which saves official daily reveal records
(answers WITH aliases) under ``design/phase-one/records/``. The files are fetched from raw
GitHub at the pinned commit ``SOURCE_COMMIT``, once and politely, into the gitignored
``data/external/getkrillion/records/``. The repo has no license, so nothing is redistributed.
Nothing here contacts krillion.io (spec §2.10). The repo's owner fetched these records from
krillion.io's reveal endpoint; we only read their published copy.

Writes the gitignored ``data/external/getkrillion/aliases_v1.jsonl`` and the committed manifest
``data/lexicons/krillion_aliases_v1.manifest.json``. The manifest holds the overlay's sha256,
the source commit, the sha256 of each source file, the build statistics and the alias counts per
category. It holds no alias text.

Usage: python scripts/build_krillion_aliases.py
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

from baleen.environments import krillion_archive as ka

SOURCE_REPO = "xushuping42-pixel/getkrillion"
SOURCE_COMMIT = "92b9beee"
SOURCE_DIR = "design/phase-one/records"
DATES = ("2026-11-18", "2026-11-19", "2026-11-20", "2026-11-21", "2026-11-22", "2026-11-23", "2026-11-27", "2026-11-29")
RECORDS = Path("data/external/getkrillion/records")
USER_AGENT = "baleen-research-fetch/1.0 (non-commercial research; low request rate)"


def fetch(date: str) -> Path:
    path = RECORDS / f"{date}.json"
    if path.exists():
        return path
    url = f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}/{SOURCE_DIR}/{date}.json"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    RECORDS.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    time.sleep(1.0)
    return path


def main() -> None:
    reveals = []
    sources: dict[str, str] = {}
    for date in DATES:
        path = fetch(date)
        data = path.read_bytes()
        sources[path.name] = hashlib.sha256(data).hexdigest()
        body = json.loads(data)
        if body["date"] != date:
            raise SystemExit(f"{path}: date {body['date']} != {date}")
        reveals.append(body)
    archive = ka.load_archive()
    records, stats = ka.build_alias_records(reveals, archive)
    ka.write_records(records, ka.DEFAULT_ALIAS_PATH)
    counts: dict[str, int] = {}
    for record in records:
        total = 0
        for _, aliases in record["aliases"]:
            total += len(aliases)
        counts[record["cid"]] = total
    extra = {
        "source": f"github.com/{SOURCE_REPO} @ {SOURCE_COMMIT} ({SOURCE_DIR}); official reveal records with aliases (no license; not redistributed)",
        "dates": list(DATES),
        "archive_lexicon_sha256": archive.sha256,
        "build_stats": stats,
        "aliases_by_category": counts,
        "source_files_sha256": sources,
    }
    ka.write_manifest(ka.DEFAULT_ALIAS_PATH, ka.DEFAULT_ALIAS_MANIFEST_PATH, extra)
    print(f"{len(records)} categories with aliases; stats {stats}")
    print(f"-> {ka.DEFAULT_ALIAS_PATH}\n-> {ka.DEFAULT_ALIAS_MANIFEST_PATH}")


if __name__ == "__main__":
    main()
