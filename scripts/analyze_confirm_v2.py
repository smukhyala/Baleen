"""Run the pre-registered v2 analysis (baleen.evaluation.confirmatory) on one results directory.

    python scripts/analyze_confirm_v2.py results/<run> [--extra f1_fuzzy=results/<f1 run>]
        [--missing-family f1_fuzzy=results/<failed f1 run>] [--n-boot 10000]

**Refusals.** The script refuses a run whose manifest is dirty or reports validation errors. It also
refuses a run whose config.yaml, episodes.csv or environments.csv differs from the sha256 recorded
in its manifest (round-2 review N2). A confirmatory analysis further requires that anchor to exist.

**Labels** (E2 review 4.3; round-2 N5, N7, N8):
- A run whose name starts with "pilot_" is a DEV-ONLY REHEARSAL.
- A run is CONFIRMATORY only if all of the following hold:
  - its name starts with "confirm_";
  - it uses the sealed pools file, and its recorded digest equals ``SEALED_POOLS_SHA256``;
  - its config hash equals the registered hash for its role;
  - its commit differs from ``REGISTRATION_COMMIT`` only in ``COMPLETION_PATHS`` (within src/,
    configs/ and scripts/).
- Every other run is NOT CONFIRMATORY.

**Completeness** (E2 4.1; round-2 N1). Each run is checked against its config grid AND its exact test
contexts. The contexts come from its hashed environments.csv.

**Holm family** (E2 4.2; round-2 N4). A confirmatory analysis must include exactly the registered
extra families. A registered family whose run failed is given via ``--missing-family``: its
directory must hold the registered config but no manifest. It then enters the Holm family with
p = 1, as protocol step 7 requires.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402
import yaml  # noqa: E402

from baleen.environments.families import salted_question_id  # noqa: E402
from baleen.environments.lexicon import file_sha256  # noqa: E402
from baleen.evaluation.config import ExperimentConfig  # noqa: E402
from baleen.evaluation.confirmatory import (  # noqa: E402
    COMPLETION_PATHS,
    PRIMARY_ROLE,
    REGISTERED_EXTRA_FAMILIES,
    REGISTERED_ROLES,
    REGISTRATION_COMMIT,
    ContrastResult,
    GridSpec,
    analyze,
    run_status,
)

ANCHORED = ("config.yaml", "episodes.csv", "environments.csv")


def test_contexts(path: Path, config: dict) -> frozenset[tuple[int, str, str]]:
    """The exact (partition, env_id, question_id) test contexts, from the run's environments.csv."""
    salted = bool(config.get("family", {}).get("params", {}).get("salt_question_ids", False))
    envs = pl.read_csv(path / "environments.csv", infer_schema_length=20000).filter(pl.col("split") == "test")
    out = set()
    for row in envs.iter_rows(named=True):
        for cid in str(row["category_ids"]).split(";"):
            qid = salted_question_id(cid) if salted else cid
            out.add((int(row["partition"]), str(row["env_id"]), qid))
    return frozenset(out)


def grid_from_config(config: dict, contexts: frozenset[tuple[int, str, str]] | None = None) -> GridSpec:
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
        contexts=contexts,
        experiment=str(config["name"]),
    )


def status(meta: dict, role: str) -> str:
    return run_status(
        meta["config"]["name"],
        meta["config"].get("category_pools"),
        meta["manifest"].get("config_hash"),
        pools_sha256=meta["manifest"].get("category_pools_sha256"),
        role=role,
    )


def load_run(path: Path) -> tuple[pl.DataFrame, dict]:
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["git"]["dirty"]:
        raise SystemExit(f"{path}: manifest is dirty; refusing to analyse")
    if manifest["validation"]["errors"] != 0:
        raise SystemExit(f"{path}: {manifest['validation']['errors']} validation errors; refusing to analyse")
    digests = manifest.get("output_sha256") or {}
    anchored = True
    for name in ANCHORED:
        if name not in digests:
            anchored = False
            continue
        if file_sha256(path / name) != digests[name]:
            raise SystemExit(f"{path}/{name} does not match the sha256 recorded in its manifest; refusing to analyse")
    config = yaml.safe_load((path / "config.yaml").read_text())
    episodes = pl.read_csv(path / "episodes.csv", infer_schema_length=20000)
    return episodes, {"manifest": manifest, "config": config, "anchored": anchored, "contexts": test_contexts(path, config)}


def check_registration_commit(manifest_sha: str) -> None:
    """Confirmatory runs may differ from the registration commit only in COMPLETION_PATHS (round-2 N7)."""
    if not REGISTRATION_COMMIT:
        raise SystemExit("REGISTRATION_COMMIT is not set; no run can be confirmatory")
    changed = subprocess.run(
        ["git", "diff", "--name-only", REGISTRATION_COMMIT, manifest_sha, "--", "src", "configs", "scripts"],
        check=True, capture_output=True, text=True,
    ).stdout.split()
    outside = sorted(set(changed) - COMPLETION_PATHS)
    if outside:
        raise SystemExit(f"run commit {manifest_sha[:8]} changes code beyond the completion commit: {outside}")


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
    parser.add_argument("--missing-family", action="append", default=[], help="family=dir of a registered secondary run that failed (no manifest)")
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()
    episodes, meta = load_run(args.run)
    name = meta["config"]["name"]
    primary_status = status(meta, PRIMARY_ROLE)
    labels = {
        "rehearsal": "DEV-ONLY REHEARSAL (not a confirmatory result)",
        "confirmatory": "CONFIRMATORY",
        "unregistered": "NOT CONFIRMATORY (not a registered confirm_ run on the pinned sealed pools)",
    }
    if primary_status == "confirmatory":
        if not meta["anchored"]:
            raise SystemExit("a confirmatory run must carry output hashes in its manifest")
        check_registration_commit(meta["manifest"]["git"]["sha"])
    extras = {}
    extra_grids = {}
    for item in args.extra:
        family, _sep, path = item.partition("=")
        extra_episodes, extra_meta = load_run(Path(path))
        if primary_status == "confirmatory":
            if status(extra_meta, family) != "confirmatory" or not extra_meta["anchored"]:
                raise SystemExit(f"extra family {family}: not the registered, anchored {family} run")
            check_registration_commit(extra_meta["manifest"]["git"]["sha"])
            if extra_meta["config"].get("category_pools") != meta["config"].get("category_pools"):
                raise SystemExit(f"extra family {family}: different category_pools from the primary run")
            if int(extra_meta["config"]["test_seed"]) == int(meta["config"]["test_seed"]):
                raise SystemExit(f"extra family {family}: must use its own test_seed")
        extras[family] = extra_episodes
        extra_grids[family] = grid_from_config(extra_meta["config"], extra_meta["contexts"])
    missing = []
    for item in args.missing_family:
        family, _sep, path = item.partition("=")
        run_dir = Path(path)
        if primary_status != "confirmatory":
            raise SystemExit("--missing-family is only for confirmatory analyses")
        if (run_dir / "manifest.json").exists():
            raise SystemExit(f"{run_dir} has a manifest: the run completed; pass it with --extra")
        failed_hash = ExperimentConfig.from_yaml(run_dir / "config.yaml").config_hash()
        if REGISTERED_ROLES.get(family) != failed_hash:
            raise SystemExit(f"{run_dir}/config.yaml is not the registered {family} config")
        missing.append(family)
    if primary_status == "confirmatory" and tuple(sorted([*extras, *missing])) != tuple(sorted(REGISTERED_EXTRA_FAMILIES)):
        raise SystemExit(f"a confirmatory analysis must cover exactly the registered extra families {REGISTERED_EXTRA_FAMILIES}; got {sorted([*extras, *missing])}")
    seed = int(meta["config"]["test_seed"])
    report = analyze(
        episodes,
        seed=seed,
        n_boot=args.n_boot,
        extra_families=extras or None,
        expected=grid_from_config(meta["config"], meta["contexts"]),
        expected_extra=extra_grids or None,
        missing_families=tuple(missing),
    )
    primary_rows = episodes.filter((pl.col("K") == 5) & (pl.col("D") == 8000))
    zero_answer = primary_rows.filter(pl.col("oracle_upper") == 0).select(["partition", "env_id", "question_id"]).unique().height
    n_questions = primary_rows.select(["partition", "env_id", "question_id"]).unique().height
    out = args.run / "analysis"
    out.mkdir(exist_ok=True)
    pl.DataFrame([row(report.primary, "primary", None), row(report.guard, "guard (K=20)", None)]).write_csv(out / "primary.csv")
    secondary_rows = []
    for result, p_holm in report.secondary:
        secondary_rows.append(row(result, "secondary", p_holm))
    pl.DataFrame(secondary_rows).write_csv(out / "secondary.csv")
    p = report.primary
    integrity = "outputs match the manifest's sha256 anchors" if meta["anchored"] else "NO output hashes in the manifest (pre-anchor run)"
    lines = [
        f"# v2 analysis: {name}",
        "",
        f"**{labels[primary_status]}.** Run at git `{meta['manifest']['git']['sha'][:8]}`, clean manifest, 0 validation errors, {integrity}. The analysis seed is test_seed {seed}, with {args.n_boot} bootstrap resamples.",
        "",
        f"- **Primary** ({p.name}, K = {p.K}, D = {p.D}): mean {p.mean:+.3f} per question, 95% bootstrap CI [{p.boot_lo:+.3f}, {p.boot_hi:+.3f}], t p = {p.t_p:.4g}, sign-flip p = {p.signflip_p:.4g}, {p.n_positive}/{p.n_clusters} partitions positive. **Decision: {report.primary_decision}.**",
        f"- **Guard** (K = {report.guard.K}): mean {report.guard.mean:+.3f}, t p = {report.guard.t_p:.4g}. {'TRIGGERED: the conclusion must state K-dependence.' if report.guard_triggered else 'Not triggered.'}",
        f"- **Zero-answer test questions** (protocol step 6): {zero_answer} of {n_questions}.",
        f"- **Secondary** (Holm as one family of {len(report.secondary)}):",
    ]
    for result, p_holm in report.secondary:
        lines.append(f"  - {result.name} (K = {result.K}, D = {result.D}): {result.mean:+.3f}, t p = {result.t_p:.4g}, Holm p = {p_holm:.4g}")
    (out / "decision.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
