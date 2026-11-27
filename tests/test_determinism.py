"""End-to-end determinism: the smoke config reproduces byte-identical CSVs, in-process and pooled."""

from __future__ import annotations

from pathlib import Path

from baleen.evaluation.config import ExperimentConfig
from baleen.evaluation.runner import run_experiment

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"
CSVS = ("summary.csv", "episodes.csv", "discovery.csv", "environments.csv")


def _run(out: Path, workers: int) -> dict[str, bytes]:
    cfg = ExperimentConfig.from_yaml(SMOKE)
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
