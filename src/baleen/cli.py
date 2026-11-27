"""Command line: ``baleen run <config.yaml>`` and ``baleen report <results_dir>``.

``python -m baleen.cli run configs/smoke.yaml [--out DIR] [--workers N] [--overwrite]``
``python -m baleen.cli report results/smoke [--metric episode_score]``
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import polars as pl

from baleen.evaluation.config import ExperimentConfig
from baleen.evaluation.runner import run_experiment


def _format_interval(mean: Any, lo: Any, hi: Any) -> str:
    if mean is None or (type(mean) is float and math.isnan(mean)):
        return "—"
    return f"{mean:.2f} [{lo:.2f}, {hi:.2f}]"


def _header(results_dir: Path) -> list[str]:
    path = results_dir / "manifest.json"
    if not path.exists():
        return [f"results: {results_dir} (no manifest.json)"]
    manifest = json.loads(path.read_text())
    git = manifest.get("git", {})
    sha = (git.get("sha") or "unknown")[:10]
    dirty = git.get("dirty")
    state = "dirty" if dirty else ("clean" if dirty is False else "unknown")
    validation = manifest.get("validation", {})
    budget = manifest.get("budget", {})
    return [
        f"experiment {manifest.get('experiment')} | config {str(manifest.get('config_hash'))[:12]} | "
        f"git {sha} ({state}) | units {manifest.get('n_units')} | observations {manifest.get('n_observations')}",
        f"validation errors {validation.get('errors')} | duplicate ids {validation.get('duplicate_observation_ids')} | "
        f"all within budget {budget.get('all_within_budget')} | finished {manifest.get('finished_at')}",
    ]


def format_summary_tables(summary: pl.DataFrame, metric: str = "episode_score") -> str:
    """One table per (variant, regime, policy): rows = (method, D), columns = K."""
    mean_col = f"{metric}_mean"
    if mean_col not in summary.columns:
        raise ValueError(f"summary has no column {mean_col!r}")
    lines: list[str] = []
    k_values = sorted(set(summary["K"].to_list()))
    for block in summary.partition_by(["variant_index", "variant", "regime", "policy"], maintain_order=True):
        first = block.row(0, named=True)
        lines.append("")
        lines.append(
            f"variant={first['variant']} · regime={first['regime']} · policy={first['policy']} · "
            f"{metric} mean [95% CI]"
        )
        method_width = 6
        for name in block["method"].to_list():
            method_width = max(method_width, len(name))
        header = f"{'method':<{method_width}}  {'D':>6}"
        for k in k_values:
            header += f"  {'K=' + str(k):<22}"
        lines.append(header)
        for row_block in block.partition_by(["method_index", "method", "D"], maintain_order=True):
            row_first = row_block.row(0, named=True)
            cells: dict[int, str] = {}
            for row in row_block.iter_rows(named=True):
                cells[row["K"]] = _format_interval(row[mean_col], row[f"{metric}_lo"], row[f"{metric}_hi"])
            line = f"{row_first['method']:<{method_width}}  {row_first['D']:>6}"
            for k in k_values:
                line += f"  {cells.get(k, ''):<22}"
            lines.append(line)
    return "\n".join(lines)


def render_report(results_dir: Path, metric: str = "episode_score") -> str:
    summary = pl.read_csv(results_dir / "summary.csv")
    lines = _header(results_dir)
    lines.append(format_summary_tables(summary, metric))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="baleen", description="Baleen experiment runner")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run an experiment config")
    run.add_argument("config", type=Path)
    run.add_argument("--out", type=Path, default=None, help="results directory (default results/<name>)")
    run.add_argument("--workers", type=int, default=None, help="override n_workers")
    run.add_argument("--overwrite", action="store_true", help="replace existing results in --out")
    report = commands.add_parser("report", help="print summary tables of a results directory")
    report.add_argument("results_dir", type=Path)
    report.add_argument("--metric", default="episode_score")
    args = parser.parse_args(argv)

    if args.command == "run":
        cfg = ExperimentConfig.from_yaml(args.config)
        try:
            manifest = run_experiment(cfg, args.out, n_workers=args.workers, overwrite=args.overwrite)
        except FileExistsError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        out = args.out if args.out is not None else Path("results") / cfg.name
        print(f"{manifest.n_units} units, {manifest.n_observations} observations -> {out}")
        print(f"validation errors: {manifest.validation.errors}; duplicate ids: {manifest.validation.duplicate_observation_ids}")
        if manifest.validation.errors > 0 or manifest.validation.duplicate_observation_ids > 0:
            for message in manifest.validation.messages[:20]:
                print(f"  {message}", file=sys.stderr)
            return 1
        return 0

    results_dir: Path = args.results_dir
    if not (results_dir / "summary.csv").exists():
        print(f"error: {results_dir / 'summary.csv'} not found", file=sys.stderr)
        return 1
    print(render_report(results_dir, args.metric))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
