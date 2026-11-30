"""Protocol step 2 helper: write the completion-commit files (docs/preregistration_v2.md).

    python docs/preregistration_v2_configs/complete_registration.py --beacon <randomness hex>

This lives outside src/, configs/ and scripts/ on purpose. It was added after the registration
commit, and it changes nothing the confirmatory run executes. It only writes the
``COMPLETION_PATHS`` files, which the completion commit then contains:

- configs/confirm_v2_f3.yaml and configs/confirm_v2_f1.yaml, from the templates, with the seeds
  derived by ``registration_seeds`` from the REGISTRATION commit's blob plus the beacon. The f1
  run uses suffix "f1".
- ``REGISTERED_ROLES`` and ``REGISTRATION_COMMIT`` in src/baleen/evaluation/confirmatory.py.

Then run ``scripts/burned_seeds.py``, the tests and ``git diff``, and commit with the push time,
round and beacon in the message. The helper makes no network request and does not commit.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

from baleen.evaluation.config import ExperimentConfig
from baleen.evaluation.registration import QUICKNET_CHAIN, load_burned_seeds, registration_seeds

REGISTRATION_COMMIT = "057b084f6fa4a2407711c19421577012b516dd4c"
PREREG_PATH = "docs/preregistration_v2.md"
BEACON_ROUND = 34419844
TEMPLATES = Path("docs/preregistration_v2_configs")
ROLES = (("primary", "f3", "confirm_v2_f3", ""), ("f1_fuzzy", "f1", "confirm_v2_f1", "f1"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--beacon", required=True, help="randomness hex of quicknet round 34419844")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{64}", args.beacon):
        raise SystemExit("--beacon must be the 64-hex-digit quicknet randomness field")
    text = subprocess.run(["git", "show", f"{REGISTRATION_COMMIT}:{PREREG_PATH}"], check=True, capture_output=True).stdout
    burned = load_burned_seeds()
    # Seeds used by committed scripts but missing from data/burned_seeds.txt (clarification of
    # 2026-11-29 in the pre-registration): every derived seed must avoid them too.
    unlisted = frozenset({3316624, 3316625, 3605551, 3605552, 4123105, 880441, 880442})
    hashes = {}
    for role, family, name, suffix in ROLES:
        root, test, attempt = registration_seeds(text + suffix.encode(), burned, args.beacon)
        if root in unlisted or test in unlisted:
            raise SystemExit(f"{name}: a derived seed is one of the 7 unlisted used seeds; stop and report (see the pre-registration)")
        print(f"{name}: derived seeds checked against the 7 unlisted used seeds: none match")
        template = (TEMPLATES / f"{name}.yaml.template").read_text()
        body_lines = []
        for line in template.splitlines():
            if line.startswith("#"):
                continue
            if line.startswith("root_seed:"):
                line = f"root_seed: {root}"
            elif line.startswith("test_seed:"):
                line = f"test_seed: {test}"
            body_lines.append(line)
        header = [
            f"# REGISTERED v2 confirmatory {family} run ({PREREG_PATH}). Seeds: registration_seeds(blob of",
            f"# {REGISTRATION_COMMIT[:12]}:{PREREG_PATH} + suffix {suffix!r}, drand quicknet {QUICKNET_CHAIN[:8]}",
            f"# round {BEACON_ROUND}), attempt {attempt}. Run ONCE from a clean checkout of the completion commit.",
        ]
        path = Path("configs") / f"{name}.yaml"
        path.write_text("\n".join(header + body_lines) + "\n")
        config = ExperimentConfig.from_yaml(path)
        if config.root_seed != root or config.test_seed != test:
            raise SystemExit(f"{path}: seeds did not round-trip")
        hashes[role] = config.config_hash()
        print(f"{path}: root_seed {root}, test_seed {test}, attempt {attempt}, config_hash {hashes[role]}")
    target = Path("src/baleen/evaluation/confirmatory.py")
    source = target.read_text()
    roles_old = "REGISTERED_ROLES: dict[str, str] = {}\n"
    commit_old = 'REGISTRATION_COMMIT = ""\n'
    if source.count(roles_old) != 1 or source.count(commit_old) != 1:
        raise SystemExit(f"{target}: pins are not in their registered (empty) state")
    roles_new = f'REGISTERED_ROLES: dict[str, str] = {{"primary": "{hashes["primary"]}", "f1_fuzzy": "{hashes["f1_fuzzy"]}"}}\n'
    commit_new = f'REGISTRATION_COMMIT = "{REGISTRATION_COMMIT}"\n'
    target.write_text(source.replace(roles_old, roles_new).replace(commit_old, commit_new))
    print(f"{target}: pins set")


if __name__ == "__main__":
    main()
