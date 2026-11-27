"""`baleen run <config>` and `baleen report <results_dir>`."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import yaml

from baleen.cli import main

ROOT = Path(__file__).resolve().parents[2]


def _write_config(path: Path, **overrides) -> Path:
    data = {
        "name": "cli_test",
        "root_seed": 3,
        "test_seed": 30003,
        "family": {"name": "test.fake_family"},
        "n_envs": {"train": 2, "val": 1, "test": 2},
        "discovery": {
            "methods": [{"name": "test.fake_discovery", "label": "fake_a"}, {"name": "test.fixed_pool"}],
            "budgets": [20],
            "seeds": 1,
        },
        "regime": "static",
        "K": [1, 3],
        "load_plugins": False,
        "plugin_modules": ["evaluation.runner_plugins"],
        "bootstrap_n": 100,
    }
    for key, value in overrides.items():
        data[key] = value
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def test_cli_run_then_report(tmp_path, capsys):
    config = _write_config(tmp_path / "cfg.yaml")
    out = tmp_path / "results"
    assert main(["run", str(config), "--out", str(out), "--workers", "1"]) == 0
    assert (out / "summary.csv").exists()
    capsys.readouterr()
    assert main(["report", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "cli_test" in printed
    assert "fake_a" in printed
    assert "test.fixed_pool" in printed
    assert "episode_score" in printed
    assert "K=3" in printed


def test_cli_refuses_to_overwrite_without_flag(tmp_path):
    config = _write_config(tmp_path / "cfg.yaml")
    out = tmp_path / "results"
    assert main(["run", str(config), "--out", str(out)]) == 0
    assert main(["run", str(config), "--out", str(out)]) != 0
    assert main(["run", str(config), "--out", str(out), "--overwrite"]) == 0


def test_cli_report_missing_dir_fails(tmp_path):
    assert main(["report", str(tmp_path / "nope")]) != 0


def test_module_entry_point_runs_with_workers(tmp_path):
    config = _write_config(tmp_path / "cfg.yaml")
    out = tmp_path / "results"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "tests")
    completed = subprocess.run(
        [sys.executable, "-m", "baleen.cli", "run", str(config), "--out", str(out), "--workers", "2"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert (out / "manifest.json").exists()
