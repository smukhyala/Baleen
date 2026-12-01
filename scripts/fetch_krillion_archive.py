"""Download the third-party Krillion answer archive (krilliongame.com) for local simulation.

What this fetches, and from where:
- ``https://krilliongame.com/krillion-answers/``: the index page, used only to list dive dates.
- For each date, ``/data/v2/<date>/manifest.json`` and the per-prompt chunk files it lists.
  These are the fan site's own static files, and they hold every stored answer row.
- For older dates without a v2 manifest (HTTP 404), the dive page itself is fetched. Only its
  embedded ``krilling-practice-data`` JSON is kept, and it holds the complete lists for those dates.

It never contacts krillion.io, the live game (spec §2.10). The fan site's robots.txt allows
crawling (``Allow: /``) with the content signals ``search=yes, ai-train=no, use=reference``.
The data is used only as hidden simulator truth. No model is trained on the answer text: the
architectural firewall keeps answer text away from every agent component.

Politeness: one request at a time, at least ``DELAY_S`` seconds apart, a generic research
User-Agent, and resumable (files already on disk are not fetched again).

Output: ``data/external/krillion_archive/`` (gitignored; not redistributed). It also writes
``fetch_log.json``, which gives the url, sha256 and byte count of every stored file.

Usage: python scripts/fetch_krillion_archive.py [--limit N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

BASE = "https://krilliongame.com"
OUT = Path("data/external/krillion_archive")
DELAY_S = 1.5
USER_AGENT = "baleen-research-fetch/1.0 (non-commercial research; low request rate)"
_DATE_LINK = re.compile(r"/krillion-answers/(\d{4}-\d{2}-\d{2})/")
_PAGE_DATA = re.compile(r'<script type="application/json" id="krilling-practice-data">(.*?)</script>', re.S)
_SAFE_FILE = re.compile(r"[A-Za-z0-9_.-]+\.json")

_last_request = [0.0]


def _get(url: str) -> tuple[int, bytes]:
    """GET ``url`` politely. Returns (status, body); 404 is returned, other errors retried then raised."""
    for attempt in range(4):
        wait = _last_request[0] + DELAY_S - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        _last_request[0] = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return 404, b""
            if attempt == 3:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise
        time.sleep(5.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _store(path: Path, url: str, data: bytes, log: dict[str, dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    log[path.relative_to(OUT).as_posix()] = {"url": url, "sha256": _sha256(data), "bytes": len(data)}


def _fetch_json(path: Path, url: str, log: dict[str, dict[str, object]]) -> dict | list | None:
    """Fetch a JSON file once (cached on disk). None on 404."""
    if path.exists():
        data = path.read_bytes()
        log.setdefault(path.relative_to(OUT).as_posix(), {"url": url, "sha256": _sha256(data), "bytes": len(data)})
        return json.loads(data)
    status, data = _get(url)
    if status == 404:
        return None
    parsed = json.loads(data)
    _store(path, url, data, log)
    return parsed


def list_dates() -> list[str]:
    status, body = _get(f"{BASE}/krillion-answers/")
    if status != 200:
        raise SystemExit(f"index page returned {status}")
    dates = sorted(set(_DATE_LINK.findall(body.decode("utf-8", errors="replace"))))
    if not dates:
        raise SystemExit("no dive dates found on the index page")
    return dates


def fetch_date(date: str, log: dict[str, dict[str, object]]) -> str:
    """Fetch one dive. Returns ``"chunks"`` or ``"page"``, the source used."""
    folder = OUT / "v2" / date
    manifest = _fetch_json(folder / "manifest.json", f"{BASE}/data/v2/{date}/manifest.json", log)
    if manifest is not None:
        for prompt in manifest["prompts"]:
            for chunk in prompt["chunks"]:
                name = str(chunk["file"])
                if not _SAFE_FILE.fullmatch(name):
                    raise SystemExit(f"{date}: unexpected chunk file name {name!r}")
                _fetch_json(folder / name, f"{BASE}/data/v2/{date}/{name}", log)
        return "chunks"
    page_path = OUT / "pages" / f"{date}.json"
    url = f"{BASE}/krillion-answers/{date}/"
    if page_path.exists():
        data = page_path.read_bytes()
        log.setdefault(page_path.relative_to(OUT).as_posix(), {"url": url, "sha256": _sha256(data), "bytes": len(data)})
        return "page"
    status, body = _get(url)
    if status != 200:
        raise SystemExit(f"{date}: dive page returned {status}")
    match = _PAGE_DATA.search(body.decode("utf-8"))
    if match is None:
        raise SystemExit(f"{date}: no embedded practice data on the dive page")
    data = match.group(1).encode("utf-8")
    json.loads(data)  # must parse
    _store(page_path, url, data, log)
    return "page"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="fetch only the first N dates (testing)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "fetch_log.json"
    log: dict[str, dict[str, object]] = {}
    if log_path.exists():
        log = json.loads(log_path.read_text())["files"]
    dates = list_dates()
    if args.limit is not None:
        dates = dates[: args.limit]
    sources: dict[str, str] = {}
    for i, date in enumerate(dates):
        sources[date] = fetch_date(date, log)
        print(f"[{i + 1}/{len(dates)}] {date}: {sources[date]}", flush=True)
        body = {"fetched_at": datetime.now(UTC).isoformat(), "base": BASE, "dates": dates, "sources": sources, "files": log}
        log_path.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
    print(f"done: {len(dates)} dates, {len(log)} files -> {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
