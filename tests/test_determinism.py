"""End-to-end determinism: the smoke config reproduces byte-identical CSVs, in-process and pooled."""

from __future__ import annotations

from pathlib import Path

from baleen.evaluation.config import ExperimentConfig
from baleen.evaluation.runner import run_experiment

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SMOKE = CONFIGS / "smoke.yaml"
SMOKE_ADAPTIVE = CONFIGS / "smoke_adaptive.yaml"
CSVS = ("summary.csv", "episodes.csv", "discovery.csv", "environments.csv")


def _run(out: Path, workers: int, config: Path = SMOKE) -> dict[str, bytes]:
    cfg = ExperimentConfig.from_yaml(config)
    run_experiment(cfg, out, n_workers=workers)
    contents = {}
    for name in CSVS:
        contents[name] = (out / name).read_bytes()
    return contents


def test_smoke_reproducible_across_runs_and_workers(tmp_path):
    first = _run(tmp_path / "a", 1)
    second = _run(tmp_path / "b", 1)
    pooled = _run(tmp_path / "c", 3)
    for name in CSVS:
        assert first[name] == second[name], name
        assert first[name] == pooled[name], name


def test_adaptive_ensemble_f4_reproducible(tmp_path):
    """Review n4: the adaptive regime with an ensemble model on f4 is reproducible too."""
    first = _run(tmp_path / "a", 1, SMOKE_ADAPTIVE)
    second = _run(tmp_path / "b", 1, SMOKE_ADAPTIVE)
    pooled = _run(tmp_path / "c", 2, SMOKE_ADAPTIVE)
    for name in CSVS:
        assert first[name] == second[name], name
        assert first[name] == pooled[name], name
