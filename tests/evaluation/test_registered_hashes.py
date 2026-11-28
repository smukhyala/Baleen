"""The pre-registered Exp-1 config hashes (docs/hypotheses.md) must keep reproducing."""

from pathlib import Path

import pytest

from baleen.evaluation.config import ExperimentConfig

ROOT = Path(__file__).resolve().parents[2]
REGISTERED = {
    "exp01_f1_fuzzy": "34a208d6ad2af4231659b619e08c33109c5a6674819ff8b5aa036f419db0b536",
    "exp01_f1_strict": "715b09fd9f74f86d2e547e273a66d8220f0b76951339e17ecc28afa2a950bdf0",
    "exp01_f2_aliases": "22fd0c8b6e06c97549f07ca1aa0a9f4f5526da26451148689299c67a1aa8ecec",
    "exp01_f3_mixed": "140a0cea423b35c10085008fdc0ca76f46600a06b85841ee2af4b161bed775cc",
    "exp01_f3_misspec": "66ca014cb02eec3e2aa99c8161d1f245c1d9dde05ccb31a705a427a9f5bcbcc7",
    "exp01_f4_latent": "84104c4c61c09b5e095c57e6c983404dccf7dcb54f44e3071bc39a2e6bd063ae",
}


@pytest.mark.parametrize("name", sorted(REGISTERED))
def test_registered_config_hash_reproduces(name):
    cfg = ExperimentConfig.from_yaml(ROOT / "configs" / f"{name}.yaml")
    assert cfg.config_hash() == REGISTERED[name]


def test_non_default_new_field_changes_hash():
    cfg = ExperimentConfig.from_yaml(ROOT / "configs" / "exp01_f1_fuzzy.yaml")
    changed = cfg.model_copy(update={"reward_model_phases": ["discovery", "rerank"]})
    assert changed.config_hash() != cfg.config_hash()
