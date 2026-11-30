"""Seed procedure for confirmatory runs (Agent E2 review 2.1).

1. **Burned seeds.** ``data/burned_seeds.txt`` lists every seed already used anywhere in the
   project: configs, run manifests, and seed constants in scripts. ``scripts/burned_seeds.py``
   regenerates it, and a test fails if any committed config's seeds are missing from it.
   ``check_launch_seeds`` refuses to LAUNCH a ``confirm_*`` or sealed-pool run on a burned seed.
2. **A non-choosable rule.** The confirmatory ``root_seed`` and ``test_seed`` are derived from the
   sha256 of the COMMITTED pre-registration blob (in which the seed fields read "DERIVED") plus a
   public beacon value that does not exist at commit time. Without the beacon, the text could be
   ground before the commit (round-2 review N3). If a derived value is burned, or the two
   coincide, the attempt counter increments deterministically.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from baleen.core.seeding import derive_seed

REPO_ROOT = Path(__file__).resolve().parents[3]
BURNED_SEEDS_PATH = REPO_ROOT / "data" / "burned_seeds.txt"


def load_burned_seeds(path: str | Path = BURNED_SEEDS_PATH) -> frozenset[int]:
    """Integers, one per line; ``#`` starts a comment."""
    out: set[int] = set()
    for raw in Path(path).read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            out.add(int(line))
    return frozenset(out)


SEALED_POOLS_PATH = "data/lexicons/v2_pools.json"
# Every sealed pools file: benchmark v2 (the v2 confirmatory study) and benchmark v3.
SEALED_POOLS_PATHS: tuple[str, ...] = (SEALED_POOLS_PATH, "data/lexicons/v3_pools.json")


def sealed_confirmatory_ids() -> frozenset[str]:
    """The union of the confirmatory category ids of every sealed pools file present."""
    out: set[str] = set()
    for relative in SEALED_POOLS_PATHS:
        path = REPO_ROOT / relative
        if path.exists():
            out.update(json.loads(path.read_text())["confirmatory"])
    return frozenset(out)


def uses_sealed_pools(category_pools: str | None) -> bool:
    """True if ``category_pools`` is a sealed pools file, or a copy of one.

    The path matches however it is spelled (``./``, ``..``, absolute). Any other pools file counts
    as sealed if it lists a sealed confirmatory id, so copying or renaming a sealed file does not
    escape the guard.
    """
    if not category_pools:
        return False
    given = Path(category_pools)
    spellings = {given.resolve(), (REPO_ROOT / given).resolve()}
    for relative in SEALED_POOLS_PATHS:
        if (REPO_ROOT / relative).resolve() in spellings:
            return True
    if not given.is_file():
        return False
    body = json.loads(given.read_text())
    listed = set(body.get("dev", [])) | set(body.get("confirmatory", []))
    return bool(listed & sealed_confirmatory_ids())


def check_launch_seeds(name: str, category_pools: str | None, root_seed: int, test_seed: int, burned: frozenset[int] | None = None) -> None:
    """Refuse to LAUNCH a confirmatory run on burned seeds (round-2 review N5/N6).

    This is checked when a run starts, not when a config is validated. A completed confirm_ run
    burns its own seeds through its manifest, so relaunching it is refused (single execution),
    while its config still loads for audit. It applies to any config named ``confirm_*`` or using
    a sealed pools file, v2 or v3, or a copy of one (``uses_sealed_pools``).
    """
    if not (name.startswith("confirm_") or uses_sealed_pools(category_pools)):
        return
    if burned is None:
        burned = load_burned_seeds()
    if root_seed in burned or test_seed in burned:
        raise ValueError(f"refusing to launch {name}: it uses a burned seed (data/burned_seeds.txt; review E2 2.1)")


# The registered beacon: drand League of Entropy mainnet "quicknet" (https://api.drand.sh/chains;
# chain info fetched 2026-11-29). Round r is published at QUICKNET_GENESIS + (r - 1) * QUICKNET_PERIOD.
QUICKNET_CHAIN = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
QUICKNET_GENESIS = 1692803367
QUICKNET_PERIOD = 3
BEACON_DELAY_SECONDS = 86_400


def beacon_round_time(round_number: int) -> int:
    """Unix time at which quicknet round ``round_number`` is published."""
    return QUICKNET_GENESIS + (round_number - 1) * QUICKNET_PERIOD


def target_beacon_round(push_unix_time: int, delay: int = BEACON_DELAY_SECONDS) -> int:
    """The first quicknet round whose time is at least ``delay`` seconds after the push."""
    target = push_unix_time + delay
    if target < QUICKNET_GENESIS:
        raise ValueError("push time precedes the quicknet genesis")
    elapsed = target - QUICKNET_GENESIS
    periods = -(-elapsed // QUICKNET_PERIOD)  # ceiling division
    return int(periods) + 1


def registration_seeds(text: bytes, burned: frozenset[int], beacon: str) -> tuple[int, int, int]:
    """``(root_seed, test_seed, attempt)`` from the committed text's sha256 AND a public beacon value.

    ``beacon`` is public randomness that does not exist when the text is committed (round-2 review
    N3): the ``randomness`` hex of the drand quicknet round ``target_beacon_round(push time)``. Grinding the text before the commit therefore cannot choose the
    seeds.
    """
    if not beacon:
        raise ValueError("a public beacon value is required (round-2 review N3)")
    base = int(hashlib.sha256(text + b"\n--beacon--\n" + beacon.encode()).hexdigest()[:16], 16)
    attempt = 0
    while True:
        root = derive_seed(base, "registration", "root_seed", attempt)
        test = derive_seed(base, "registration", "test_seed", attempt)
        if root not in burned and test not in burned and root != test:
            return root, test, attempt
        attempt += 1
