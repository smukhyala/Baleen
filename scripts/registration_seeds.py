"""Print the confirmatory seeds from the COMMITTED pre-registration and a public beacon (review E2 2.1, round-2 N3).

    python scripts/registration_seeds.py --commit <registration sha> --path docs/preregistration_v2.md --beacon <value>
    python scripts/registration_seeds.py ... --suffix f1     # the f1 secondary run

The beacon is public randomness that does not exist at commit time: the ``randomness`` field of
the drand quicknet round given by ``scripts/beacon_round.py`` (the first round at least 24 h after
the registration commit is pushed). The user fetches it manually and records the round in the
completion commit. The text is read from the
committed blob (``git show <sha>:<path>``), never from the working tree. Run this once, then fill
in the seeds in the confirm_ configs. The derivation is
``baleen.evaluation.registration.registration_seeds``.
"""

from __future__ import annotations

import argparse
import subprocess

from baleen.evaluation.registration import load_burned_seeds, registration_seeds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", required=True)
    parser.add_argument("--path", required=True)
    parser.add_argument("--beacon", required=True)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    text = subprocess.run(["git", "show", f"{args.commit}:{args.path}"], check=True, capture_output=True).stdout
    root, test, attempt = registration_seeds(text + args.suffix.encode(), load_burned_seeds(), args.beacon)
    print(f"root_seed: {root}\ntest_seed: {test}\n# attempt {attempt}; {args.commit[:12]}:{args.path} + suffix {args.suffix!r} + beacon")


if __name__ == "__main__":
    main()
