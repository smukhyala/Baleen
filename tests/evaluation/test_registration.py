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


def test_launching_a_confirm_or_sealed_pool_run_on_a_burned_seed_is_refused():
    """Round-2 review N5/N6: the check runs at launch, keyed on the name OR the sealed pools path."""
    from baleen.evaluation.registration import SEALED_POOLS_PATH, check_launch_seeds

    burned = load_burned_seeds()
    with pytest.raises(ValueError, match="burned"):
        check_launch_seeds("confirm_v2_f3", SEALED_POOLS_PATH, 20261127, 987654321, burned)
    with pytest.raises(ValueError, match="burned"):
        check_launch_seeds("any_name", SEALED_POOLS_PATH, 987654321, 777240, burned)
    check_launch_seeds("confirm_v2_f3", SEALED_POOLS_PATH, 987654321, 987654322, burned)
    check_launch_seeds("pilot_reuse", "results/pilot_v2/pools/x.json", 20261127, 31415926, burned)
    # Configs themselves always validate (the check is at launch, not at load).
    ExperimentConfig.model_validate(_confirm_config(20261127, 31415926))


def test_every_committed_config_loads():
    """Round-2 review N6: a completed confirm_ run's config must still load for audit."""
    for path in sorted((REPO_ROOT / "configs").rglob("*.yaml")):
        ExperimentConfig.from_yaml(path)


def test_registration_seeds_need_a_beacon_and_are_deterministic_fresh_and_distinct():
    burned = load_burned_seeds()
    text = b"# Pre-registration v2\nroot_seed: DERIVED\ntest_seed: DERIVED\n"
    with pytest.raises(ValueError, match="beacon"):
        registration_seeds(text, burned, "")
    a = registration_seeds(text, burned, "beacon-1")
    assert a == registration_seeds(text, burned, "beacon-1")
    root, test, _attempt = a
    assert root not in burned and test not in burned and root != test
    assert registration_seeds(text, burned, "beacon-2")[:2] != (root, test)
    assert registration_seeds(text + b" ", burned, "beacon-1")[:2] != (root, test)
    forced = registration_seeds(text, burned | {root}, "beacon-1")
    assert forced[2] >= 1 and forced[0] != root


def test_template_seeds_remain_placeholders():
    for path in sorted(Path(REPO_ROOT / "docs/preregistration_v2_configs").glob("*.template")):
        raw = yaml.safe_load(path.read_text())
        assert raw["root_seed"] == "SET_AT_REGISTRATION" and raw["test_seed"] == "SET_AT_REGISTRATION"


def test_target_beacon_round_is_the_first_quicknet_round_at_least_24h_after_the_push():
    from baleen.evaluation.registration import (
        QUICKNET_GENESIS,
        QUICKNET_PERIOD,
        beacon_round_time,
        target_beacon_round,
    )

    assert (QUICKNET_GENESIS, QUICKNET_PERIOD) == (1692803367, 3)
    assert beacon_round_time(1) == QUICKNET_GENESIS
    push = QUICKNET_GENESIS + 1000
    r = target_beacon_round(push)
    assert beacon_round_time(r) >= push + 86400
    assert beacon_round_time(r - 1) < push + 86400
    # A push exactly on a round boundary maps to the round exactly 24 h later.
    on_boundary = beacon_round_time(5000) - 86400
    assert beacon_round_time(target_beacon_round(on_boundary)) == on_boundary + 86400
    with pytest.raises(ValueError):
        target_beacon_round(QUICKNET_GENESIS - 86400 - 10)


def test_v3_respelled_and_copied_sealed_pools_are_guarded(tmp_path):
    """The burned-seed launch guard covers every sealed pools file (v2 and v3), however the path
    is spelled, and any pools file that lists a sealed confirmatory id (a copy)."""
    import json

    import pytest

    from baleen.evaluation.registration import (
        SEALED_POOLS_PATHS,
        check_launch_seeds,
        uses_sealed_pools,
    )

    burned = load_burned_seeds()
    v3 = "data/lexicons/v3_pools.json"
    assert v3 in SEALED_POOLS_PATHS
    spellings = (v3, "./" + v3, str(REPO_ROOT / v3), "data/lexicons/../lexicons/v2_pools.json")
    for spelling in spellings:
        assert uses_sealed_pools(spelling), spelling
        with pytest.raises(ValueError, match="burned"):
            check_launch_seeds("any_name", spelling, 20261127, 987654321, burned)
    body = json.loads((REPO_ROOT / v3).read_text())
    copy = tmp_path / "copy.json"
    copy.write_text(json.dumps({"dev": body["dev"][:2], "confirmatory": body["confirmatory"][:3]}))
    assert uses_sealed_pools(str(copy))
    with pytest.raises(ValueError, match="burned"):
        check_launch_seeds("any_name", str(copy), 20261127, 987654321, burned)
    dev_only = tmp_path / "dev_only.json"
    dev_only.write_text(json.dumps({"dev": body["dev"][:2], "confirmatory": body["dev"][2:4]}))
    assert not uses_sealed_pools(str(dev_only))
    check_launch_seeds("pilot_reuse", str(dev_only), 20261127, 31415926, burned)
    assert not uses_sealed_pools(None)
    assert not uses_sealed_pools(str(tmp_path / "missing.json"))
