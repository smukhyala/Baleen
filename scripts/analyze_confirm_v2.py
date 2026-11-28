"""Run the pre-registered v2 analysis (baleen.evaluation.confirmatory) on one results directory.

    python scripts/analyze_confirm_v2.py results/<run> [--extra f1_fuzzy=results/<f1 run>] [--n-boot 10000]

The script refuses a run whose manifest is dirty or reports validation errors. The analysis seed
is the run's own test_seed, so the analysis is fully determined by the run. Outputs go to
<run>/analysis/: primary.csv, secondary.csv and decision.md.

A run whose name starts with "pilot_" is labelled a DEV-ONLY REHEARSAL throughout, and it never
counts as a confirmatory result.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402
import yaml  # noqa: E402

from baleen.evaluation.confirmatory import ContrastResult, analyze  # noqa: E402


def load_run(path: Path) -> tuple[pl.DataFrame, dict]:
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["git"]["dirty"]:
        raise SystemExit(f"{path}: manifest is dirty; refusing to analyse")
    if manifest["validation"]["errors"] != 0:
        raise SystemExit(f"{path}: {manifest['validation']['errors']} validation errors; refusing to analyse")
    config = yaml.safe_load((path / "config.yaml").read_text())
    episodes = pl.read_csv(path / "episodes.csv", infer_schema_length=20000)
    return episodes, {"manifest": manifest, "config": config}


def row(result: ContrastResult, role: str, p_holm: float | None) -> dict:
    return {
        "role": role,
        "contrast": result.name,
        "K": result.K,
        "D": result.D,
        "mean": round(result.mean, 12),
        "t_p": round(result.t_p, 12),
        "p_holm": None if p_holm is None else round(p_holm, 12),
        "signflip_p": round(result.signflip_p, 12),
        "boot_lo": round(result.boot_lo, 12),
        "boot_hi": round(result.boot_hi, 12),
        "clusters": result.n_clusters,
        "clusters_positive": result.n_positive,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--extra", action="append", default=[], help="family=results_dir for secondary families")
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()
    episodes, meta = load_run(args.run)
    name = meta["config"]["name"]
    rehearsal = name.startswith("pilot_")
    label = "DEV-ONLY REHEARSAL (not a confirmatory result)" if rehearsal else "CONFIRMATORY"
    extras = {}
    for item in args.extra:
        family, _sep, path = item.partition("=")
        extra_episodes, _extra_meta = load_run(Path(path))
        extras[family] = extra_episodes
    seed = int(meta["config"]["test_seed"])
    report = analyze(episodes, seed=seed, n_boot=args.n_boot, extra_families=extras or None)
    out = args.run / "analysis"
    out.mkdir(exist_ok=True)
    pl.DataFrame([row(report.primary, "primary", None), row(report.guard, "guard (K=20)", None)]).write_csv(out / "primary.csv")
    secondary_rows = []
    for result, p_holm in report.secondary:
        secondary_rows.append(row(result, "secondary", p_holm))
    pl.DataFrame(secondary_rows).write_csv(out / "secondary.csv")
    p = report.primary
    lines = [
        f"# v2 analysis: {name}",
        "",
        f"**{label}.** Run at git `{meta['manifest']['git']['sha'][:8]}`, clean manifest, 0 validation errors; analysis seed = test_seed {seed}; {args.n_boot} bootstrap resamples.",
        "",
        f"- **Primary** ({p.name}, K = {p.K}, D = {p.D}): mean {p.mean:+.3f} per question, 95% bootstrap CI [{p.boot_lo:+.3f}, {p.boot_hi:+.3f}], t p = {p.t_p:.4g}, sign-flip p = {p.signflip_p:.4g}, {p.n_positive}/{p.n_clusters} partitions positive. **Decision: {report.primary_decision}.**",
        f"- **Guard** (K = {report.guard.K}): mean {report.guard.mean:+.3f}, t p = {report.guard.t_p:.4g}. {'TRIGGERED: the conclusion must state K-dependence.' if report.guard_triggered else 'Not triggered.'}",
        "- **Secondary** (Holm as one family):",
    ]
    for result, p_holm in report.secondary:
        lines.append(f"  - {result.name} (K = {result.K}, D = {result.D}): {result.mean:+.3f}, t p = {result.t_p:.4g}, Holm p = {p_holm:.4g}")
    (out / "decision.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
