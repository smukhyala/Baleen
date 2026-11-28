"""Seed procedure for confirmatory runs (Agent E2 review 2.1)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from baleen.evaluation.config import ExperimentConfig
from baleen.evaluation.registration import REPO_ROOT, load_burned_seeds, registration_seeds


def test_every_committed_config_seed_is_burned():
    burned = load_burned_seeds()
    missing = []
    for path in sorted((REPO_ROOT / "configs").rglob("*.yaml")):
        config = yaml.safe_load(path.read_text())
        if str(config.get("name", "")).startswith("confirm_"):
            continue  # burned via their run manifests once run (see scripts/burned_seeds.py)
        for key in ("root_seed", "test_seed"):
            if key in config and int(config[key]) not in burned:
                missing.append(f"{path.name}:{key}={config[key]}")
    assert missing == [], f"run scripts/burned_seeds.py; missing {missing}"
    assert {20261127, 31415926, 777001, 777002} <= burned


def _confirm_config(root: int, test: int) -> dict:
    raw = yaml.safe_load((REPO_ROOT / "docs/preregistration_v2_configs/confirm_v2_f3.yaml.template").read_text())
    raw["root_seed"], raw["test_seed"] = root, test
    return raw


def test_confirm_config_with_a_burned_seed_is_rejected():
    with pytest.raises(ValueError, match="burned"):
        ExperimentConfig.model_validate(_confirm_config(20261127, 987654321))
    with pytest.raises(ValueError, match="burned"):
        ExperimentConfig.model_validate(_confirm_config(987654321, 777240))
    ExperimentConfig.model_validate(_confirm_config(987654321, 987654322))


def test_non_confirm_configs_may_reuse_seeds():
    raw = _confirm_config(20261127, 31415926)
    raw["name"] = "pilot_reuse"
    ExperimentConfig.model_validate(raw)


def test_registration_seeds_are_deterministic_fresh_and_distinct():
    burned = load_burned_seeds()
    text = b"# Pre-registration v2\nroot_seed: DERIVED\ntest_seed: DERIVED\n"
    a = registration_seeds(text, burned)
    assert a == registration_seeds(text, burned)
    root, test, _attempt = a
    assert root not in burned and test not in burned and root != test
    assert registration_seeds(text + b" ", burned)[:2] != (root, test)
    forced = registration_seeds(text, burned | {root})
    assert forced[2] >= 1 and forced[0] != root


def test_template_seeds_remain_placeholders():
    for path in sorted(Path(REPO_ROOT / "docs/preregistration_v2_configs").glob("*.template")):
        raw = yaml.safe_load(path.read_text())
        assert raw["root_seed"] == "SET_AT_REGISTRATION" and raw["test_seed"] == "SET_AT_REGISTRATION"


def test_regenerating_the_burned_list_never_invalidates_an_unrun_confirm_config():
    """Found by the protocol dry run: burning a confirm_ config's own seeds made it fail validation.

    A confirm_ config whose run has no manifest yet must still validate after the burned list
    is regenerated.
    """
    ran = set()
    for manifest in (REPO_ROOT / "results").rglob("manifest.json"):
        ran.add(manifest.parent.name)
    for path in sorted((REPO_ROOT / "configs").rglob("*.yaml")):
        config = yaml.safe_load(path.read_text())
        name = str(config.get("name", ""))
        if name.startswith("confirm_") and name not in ran:
            ExperimentConfig.from_yaml(path)
