"""scripts/analyze_confirm_v2.py: integrity anchors, contexts and grid (round-2 review N2, N14)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import polars as pl
import pytest
import yaml

from baleen.environments.lexicon import file_sha256

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "analyze_confirm_v2.py"


def _script():
    spec = importlib.util.spec_from_file_location("analyze_confirm_v2", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_dir(tmp_path: Path, *, dirty: bool = False) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    config = {
        "name": "pilot_synthetic",
        "test_seed": 7,
        "family": {"name": "f3_mixed", "params": {"salt_question_ids": False}},
        "partitions": 1,
        "n_envs": {"train": 1, "val": 1, "test": 1},
        "discovery": {"methods": [{"name": "random_search", "label": "random_freq"}, {"name": "evolution", "label": "E_fs"}], "seeds": 1, "budgets": [8000]},
        "K": [5],
    }
    (run / "config.yaml").write_text(yaml.safe_dump(config))
    pl.DataFrame({"partition": [0], "split": ["test"], "env_id": ["v0-p0-test-000"], "category_ids": ["c1;c2"]}).write_csv(run / "environments.csv")
    pl.DataFrame({"partition": [0, 0], "env_id": ["v0-p0-test-000"] * 2, "question_id": ["c1", "c2"], "episode_score": [1.0, 2.0]}).write_csv(run / "episodes.csv")
    digests = {}
    for name in ("config.yaml", "episodes.csv", "environments.csv"):
        digests[name] = file_sha256(run / name)
    manifest = {"git": {"dirty": dirty, "sha": "abc"}, "validation": {"errors": 0}, "config_hash": "h", "output_sha256": digests}
    (run / "manifest.json").write_text(json.dumps(manifest))
    return run


def test_untampered_run_loads_with_contexts_and_grid(tmp_path):
    module = _script()
    episodes, meta = module.load_run(_run_dir(tmp_path))
    assert meta["anchored"] and episodes.height == 2
    assert meta["contexts"] == frozenset({(0, "v0-p0-test-000", "c1"), (0, "v0-p0-test-000", "c2")})
    grid = module.grid_from_config(meta["config"], meta["contexts"])
    assert grid.arms == ("random_freq", "E_fs") and grid.experiment == "pilot_synthetic" and grid.contexts == meta["contexts"]


def test_tampered_episodes_are_refused(tmp_path):
    module = _script()
    run = _run_dir(tmp_path)
    text = (run / "episodes.csv").read_text().replace("2.0", "9.0")
    (run / "episodes.csv").write_text(text)
    with pytest.raises(SystemExit, match="sha256"):
        module.load_run(run)


def test_dirty_run_is_refused(tmp_path):
    module = _script()
    with pytest.raises(SystemExit, match="dirty"):
        module.load_run(_run_dir(tmp_path, dirty=True))
