"""Run the pre-registered v2 analysis (baleen.evaluation.confirmatory) on one results directory.

    python scripts/analyze_confirm_v2.py results/<run> [--extra f1_fuzzy=results/<f1 run>] [--n-boot 10000]

The script refuses a run whose manifest is dirty or reports validation errors. The analysis seed
is the run's own test_seed, so the analysis is fully determined by the run. Outputs go to
<run>/analysis/: primary.csv, secondary.csv and decision.md.

Labels (Agent E2 review 4.3):
- A run whose name starts with "pilot_" is a DEV-ONLY REHEARSAL.
- A run is CONFIRMATORY only if it uses the sealed pools file AND its manifest config hash is in
  ``REGISTERED_CONFIG_HASHES``. That set stays empty until registration.
- Every other run is labelled NOT CONFIRMATORY.

Completeness: every run is checked against its own config grid (review 4.1). A confirmatory analysis
must include exactly the registered extra families (review 4.2).
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402
import yaml  # noqa: E402

from baleen.evaluation.confirmatory import (  # noqa: E402
    REGISTERED_EXTRA_FAMILIES,
    ContrastResult,
    GridSpec,
    analyze,
    run_status,
)


def grid_from_config(config: dict) -> GridSpec:
    """The run's own registered grid, read from its config.yaml (review 4.1)."""
    arms = []
    for method in config["discovery"]["methods"]:
        arms.append(method["label"])
    return GridSpec(
        partitions=int(config["partitions"]),
        test_envs=int(config["n_envs"]["test"]),
        arms=tuple(arms),
        seeds=int(config["discovery"]["seeds"]),
        budgets=tuple(int(b) for b in config["discovery"]["budgets"]),
        ks=tuple(int(k) for k in config["K"]),
    )


def status(meta: dict) -> str:
    """REHEARSAL for pilot runs; CONFIRMATORY only for a registered, sealed-pool run (review 4.3)."""
    return run_status(meta["config"]["name"], meta["config"].get("category_pools"), meta["manifest"].get("config_hash"))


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
    run_status = status(meta)
    labels = {
        "rehearsal": "DEV-ONLY REHEARSAL (not a confirmatory result)",
        "confirmatory": "CONFIRMATORY",
        "unregistered": "NOT CONFIRMATORY (config hash not registered or pools file not the sealed one)",
    }
    label = labels[run_status]
    extras = {}
    extra_grids = {}
    for item in args.extra:
        family, _sep, path = item.partition("=")
        extra_episodes, extra_meta = load_run(Path(path))
        if run_status == "confirmatory":
            if status(extra_meta) != "confirmatory":
                raise SystemExit(f"extra family {family}: run is not a registered confirmatory run")
            if extra_meta["config"].get("category_pools") != meta["config"].get("category_pools"):
                raise SystemExit(f"extra family {family}: different category_pools from the primary run")
            if int(extra_meta["config"]["test_seed"]) == int(meta["config"]["test_seed"]):
                raise SystemExit(f"extra family {family}: must use its own test_seed")
        extras[family] = extra_episodes
        extra_grids[family] = grid_from_config(extra_meta["config"])
    if run_status == "confirmatory" and tuple(sorted(extras)) != tuple(sorted(REGISTERED_EXTRA_FAMILIES)):
        raise SystemExit(f"a confirmatory analysis must include exactly the registered extra families {REGISTERED_EXTRA_FAMILIES}; got {sorted(extras)}")
    seed = int(meta["config"]["test_seed"])
    report = analyze(
        episodes,
        seed=seed,
        n_boot=args.n_boot,
        extra_families=extras or None,
        expected=grid_from_config(meta["config"]),
        expected_extra=extra_grids or None,
    )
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
        f"- **Secondary** (Holm as one family of {len(report.secondary)}):",
    ]
    for result, p_holm in report.secondary:
        lines.append(f"  - {result.name} (K = {result.K}, D = {result.D}): {result.mean:+.3f}, t p = {result.t_p:.4g}, Holm p = {p_holm:.4g}")
    (out / "decision.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
