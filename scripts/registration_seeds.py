"""Print the confirmatory seeds derived from a committed pre-registration file (review E2 2.1).

    python scripts/registration_seeds.py docs/preregistration_v2.md

Run this ONCE, after the final pre-registration (with seed fields reading "DERIVED") is
committed. Then fill in the seeds in the confirm_ configs, commit them, and run. The derivation
lives in baleen.evaluation.registration.registration_seeds.
"""

from __future__ import annotations

import sys
from pathlib import Path

from baleen.evaluation.registration import load_burned_seeds, registration_seeds


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: registration_seeds.py <preregistration.md>")
    text = Path(sys.argv[1]).read_bytes()
    root, test, attempt = registration_seeds(text, load_burned_seeds())
    print(f"root_seed: {root}\ntest_seed: {test}\n# attempt {attempt}; derived from sha256 of {sys.argv[1]}")


if __name__ == "__main__":
    main()
