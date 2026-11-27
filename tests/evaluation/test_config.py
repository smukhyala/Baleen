"""ExperimentConfig: YAML schema, validation, variants, hashing."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from baleen.evaluation.config import ExperimentConfig

MINIMAL_YAML = """
name: smoke
root_seed: 1
test_seed: 1001
family: {name: f1_fuzzy}
n_envs: {train: 4, val: 2, test: 4}
discovery:
  methods:
    - {name: random_search, params: {generator: uniform}, label: random_uniform}
    - {name: evolution}
  budgets: [500]
  seeds: 2
regime: static
K: [1, 5, 20]
"""


def test_minimal_yaml_loads_with_defaults(tmp_path):
    path = tmp_path / "smoke.yaml"
    path.write_text(MINIMAL_YAML)
    cfg = ExperimentConfig.from_yaml(path)
    assert cfg.family_grid == [{}]
    assert cfg.partitions == 1
    assert cfg.questions_per_env is None
    assert cfg.n_workers == 1
    assert cfg.taint is False
    assert cfg.load_plugins is True
    assert cfg.reward_model is None
    assert cfg.policies == []
    assert cfg.discovery.methods[0].display == "random_uniform"
    assert cfg.discovery.methods[1].display == "evolution"
    assert cfg.discovery.methods[0].component().params == {"generator": "uniform"}
    assert cfg.variant_labels() == ["base"]


def test_yaml_roundtrip(tmp_path):
    path = tmp_path / "smoke.yaml"
    path.write_text(MINIMAL_YAML)
    cfg = ExperimentConfig.from_yaml(path)
    out = tmp_path / "out.yaml"
    cfg.to_yaml(out)
    assert ExperimentConfig.from_yaml(out) == cfg


def test_variant_labels_from_grid(tmp_path):
    path = tmp_path / "grid.yaml"
    path.write_text(MINIMAL_YAML + "family_grid: [{p_shared: 0.0}, {p_shared: 0.4, rho: 2}]\n")
    cfg = ExperimentConfig.from_yaml(path)
    assert cfg.variant_labels() == ["p_shared=0.0", "p_shared=0.4,rho=2"]
    assert cfg.variant_family(1).params == {"p_shared": 0.4, "rho": 2}


def test_config_hash_ignores_worker_count(tmp_path):
    path = tmp_path / "smoke.yaml"
    path.write_text(MINIMAL_YAML)
    cfg = ExperimentConfig.from_yaml(path)
    assert cfg.config_hash() == cfg.model_copy(update={"n_workers": 4}).config_hash()
    assert cfg.config_hash() != cfg.model_copy(update={"root_seed": 2}).config_hash()


def _base() -> dict:
    return {
        "name": "x",
        "root_seed": 1,
        "test_seed": 2,
        "family": {"name": "f"},
        "n_envs": {"train": 1, "val": 0, "test": 1},
        "discovery": {"methods": [{"name": "m"}], "budgets": [10], "seeds": 1},
        "regime": "static",
        "K": [1],
    }


def test_rejects_unknown_keys():
    data = _base()
    data["budgets"] = [1]
    with pytest.raises(ValidationError):
        ExperimentConfig(**data)


def test_rejects_shared_root_and_test_seed():
    data = _base()
    data["test_seed"] = 1
    with pytest.raises(ValidationError):
        ExperimentConfig(**data)


def test_rejects_duplicate_method_labels():
    data = _base()
    data["discovery"]["methods"] = [{"name": "m"}, {"name": "m"}]
    with pytest.raises(ValidationError):
        ExperimentConfig(**data)


def test_adaptive_requires_policies():
    data = _base()
    data["regime"] = "adaptive"
    with pytest.raises(ValidationError):
        ExperimentConfig(**data)


def test_rejects_negative_budgets_and_unsafe_name():
    data = _base()
    data["K"] = [-1]
    with pytest.raises(ValidationError):
        ExperimentConfig(**data)
    data = _base()
    data["name"] = "../escape"
    with pytest.raises(ValidationError):
        ExperimentConfig(**data)
