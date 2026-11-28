"""Seed procedure for confirmatory runs (Agent E2 review 2.1).

1. **Burned seeds.** ``data/burned_seeds.txt`` lists every seed already used anywhere in the
   project: configs, run manifests, and seed constants in scripts. ``scripts/burned_seeds.py``
   regenerates it, and a test fails if any committed config's seeds are missing from it. A config
   whose name starts with ``confirm_`` is rejected at validation if it uses a burned seed
   (``ExperimentConfig``).
2. **A non-choosable rule.** The confirmatory ``root_seed`` and ``test_seed`` are derived from the
   sha256 of the committed pre-registration text. In that text the seed fields read "DERIVED".
   If a derived value is burned, or the two coincide, the attempt counter increments
   deterministically. The text cannot be tuned toward a seed without leaving a trace: each
   re-commit is in git history.
"""

from __future__ import annotations

import hashlib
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


def registration_seeds(text: bytes, burned: frozenset[int]) -> tuple[int, int, int]:
    """``(root_seed, test_seed, attempt)`` derived from the pre-registration text's sha256."""
    base = int(hashlib.sha256(text).hexdigest()[:16], 16)
    attempt = 0
    while True:
        root = derive_seed(base, "registration", "root_seed", attempt)
        test = derive_seed(base, "registration", "test_seed", attempt)
        if root not in burned and test not in burned and root != test:
            return root, test, attempt
        attempt += 1
