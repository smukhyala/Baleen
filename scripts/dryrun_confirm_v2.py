"""Dry run of the v2 registration and run protocol, on DEV categories only (review E2 note 5.3).

The rehearsal used ``category_pool: dev`` with a plain pseudo-pool file. The confirmatory run uses
``category_pool: all`` with a sealed-format pools file that is verified on load, ``confirm_*`` seed
validation, the f1 extra-family requirement, and the CONFIRMATORY labelling. This dry run
exercises that exact path end to end, without ever building an environment from a sealed
confirmatory category:

- ``make``:
  - writes a sealed-format pools file (id hashes plus lexicon hash) whose "dev" and
    "confirmatory" lists are both carved from the v2 DEV pool (``size_matched_r1``);
  - writes a dry-run pre-registration text with seed fields reading DERIVED, and derives the seeds
    with the real rule (``registration_seeds``, suffix "f1" for the secondary run);
  - instantiates both templates from ``docs/preregistration_v2_configs/`` as ``confirm_dryrun_*``,
    at reduced size: 16 partitions, 4 seeds.
- ``verify`` (after the runs): checks that every category id in every split of both runs is a v2
  DEV id, and that the analysis labelled the runs NOT CONFIRMATORY. The pools path is not the
  sealed file, so that label is correct.

Usage: python scripts/dryrun_confirm_v2.py make | verify
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from baleen.environments.lexicon import V2_LEXICON_PATH, V2_POOLS_PATH, file_sha256, ids_sha256
from baleen.evaluation.config import ExperimentConfig
from baleen.evaluation.registration import load_burned_seeds, registration_seeds

OUT = Path("results/dryrun_v2")
CONFIGS = Path("configs/dryrun_v2")
SOURCE_POOLS = Path("results/pilot_v2/pools/size_matched_r1.json")
TEMPLATES = Path("docs/preregistration_v2_configs")
TEXT = OUT / "dryrun_prereg.txt"
# A fixed stand-in for the public beacon (the real registration uses a drand round).
DRYRUN_BEACON = "dry-run beacon (not a real drand round)"
# Version 2 of the dry run exercises the round-2 fixes. The v1 dry-run outputs, confirm_dryrun_*,
# stay committed for the record, and their seeds are burned.
PREFIX = "confirm_dryrun2"


def make() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)
    source = json.loads(SOURCE_POOLS.read_text())
    dev = sorted(source["dev"])
    conf = sorted(source["confirmatory"])
    sealed_dev = set(json.loads(V2_POOLS_PATH.read_text())["dev"])
    for cid in dev + conf:
        if cid not in sealed_dev:
            raise SystemExit(f"{cid} is not a v2 DEV category; refusing")
    pools = {
        "note": "DRY RUN ONLY: sealed-format pools file whose 'dev' and 'confirmatory' lists are both v2 DEV categories (size_matched_r1).",
        "dev": dev,
        "confirmatory": conf,
        "dev_sha256": ids_sha256(dev),
        "confirmatory_sha256": ids_sha256(conf),
        "lexicon": V2_LEXICON_PATH.name,
        "lexicon_sha256": file_sha256(V2_LEXICON_PATH),
    }
    pools_path = OUT / "pools_sealed_format.json"
    pools_path.write_text(json.dumps(pools, indent=1))
    TEXT.write_text("DRY RUN of the v2 registration protocol (dev categories only; not a pre-registration).\nroot_seed: DERIVED\ntest_seed: DERIVED\n")
    burned = load_burned_seeds()
    text = TEXT.read_bytes()
    seeds = {"f3": registration_seeds(text, burned, DRYRUN_BEACON), "f1": registration_seeds(text + b"f1", burned, DRYRUN_BEACON)}
    for family, template in (("f3", "confirm_v2_f3.yaml.template"), ("f1", "confirm_v2_f1.yaml.template")):
        raw = yaml.safe_load((TEMPLATES / template).read_text())
        root, test, attempt = seeds[family]
        raw["name"] = f"{PREFIX}_{family}"
        raw["root_seed"] = root
        raw["test_seed"] = test
        raw["category_pools"] = pools_path.as_posix()
        raw["partitions"] = len(conf) // int(raw["test_categories_per_partition"])
        raw["discovery"]["seeds"] = 4
        ExperimentConfig.model_validate(raw)
        header = f"# DRY RUN (dev categories only) of the registered {family} config; seeds derived from {TEXT} (attempt {attempt}).\n"
        (CONFIGS / f"{PREFIX}_{family}.yaml").write_text(header + yaml.safe_dump(raw, sort_keys=False))
        print(family, "partitions", raw["partitions"], "seeds", root, test)


def verify() -> None:
    sealed = json.loads(V2_POOLS_PATH.read_text())
    sealed_dev = set(sealed["dev"])
    problems = 0
    for family in ("f3", "f1"):
        splits = json.loads((OUT / f"{PREFIX}_{family}" / "splits.json").read_text())
        ids: set[str] = set()
        for entry in splits:
            for cid in entry["split"]["assignment"]:
                ids.add(cid)
        outside = ids - sealed_dev
        print(f"{family}: {len(ids)} category ids across all splits; {len(outside)} outside the v2 DEV pool")
        problems += len(outside)
    decision = (OUT / f"{PREFIX}_f3" / "analysis" / "decision.md").read_text()
    labelled = "NOT CONFIRMATORY" in decision
    family_of_5 = "one family of 5" in decision
    anchored = "outputs match the manifest's sha256 anchors" in decision
    print(f"decision.md labelled NOT CONFIRMATORY: {labelled}; Holm family of 5 (f1 included): {family_of_5}; integrity anchored: {anchored}")
    if problems or not labelled or not family_of_5 or not anchored:
        raise SystemExit("dry-run verification FAILED")
    print("dry-run verification passed")


def main() -> None:
    commands = {"make": make, "verify": verify}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit("usage: dryrun_confirm_v2.py make|verify")
    commands[sys.argv[1]]()


if __name__ == "__main__":
    main()
