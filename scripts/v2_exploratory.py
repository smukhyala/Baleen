"""EXPLORATORY analyses X1-X6 of the v2 confirmatory runs (docs/v2_exploratory_plan.md).

    python scripts/v2_exploratory.py --f3 results/confirm_v2_f3 --f1 results/confirm_v2_f1 \
        --out results/v2_exploratory [--only X1,X3] [--n-boot 2000]

**Status.** Every output row and file is EXPLORATORY. None of it can change the registered primary
or secondary decisions of docs/preregistration_v2.md. The script refuses to run before the f3 run's
``analysis/decision.md`` exists, because the plan says every analysis runs after it.

**Inputs** (read-only): the two run directories. Every input file read is hashed, checked against
the sha256 anchor in the run's manifest when there is one, and its digest is listed in README.md.

**Analyses.**
- X1 pilot calibration: per-partition means of the registered primary contrast leaves
  (``confirmatory.contrast_leaves``), their between-partition SD vs the predicted 0.185-0.210, and
  the overall effect vs the planning effect 0.15 and the dev rehearsal +0.273. The overall mean must
  equal the registered estimate in ``analysis/primary.csv``.
- X2 answer-aware counterfactual: ``scripts/answer_aware_selection.py`` run unmodified as a
  subprocess, in a scratch directory under ``--out``, so its relative output lands there.
- X3 K and D profile: the runner's ``summary.csv`` rows, as written, for every arm x K x D.
- X4 heterogeneity by hidden matcher: each TEST environment's matcher is re-drawn from its
  ``instance_seed`` with the family's own draw (``make_rng(instance_seed, family.name, "matcher")``,
  exactly as ``make_environment`` does). No environment is built and no category member is read.
  Evaluation-side truth, descriptive only.
- X5 structure of the deployed top-20 strings, E_fs vs random_freq at D = 8000, with the
  ``baleen.analysis.structure`` functions and the lineage dedup of scripts/run_structure_analysis.py.
  ``discovery.csv`` ``rank`` is the deployed order (runner ``_discovery_rows``), which is checked
  against the test-phase submissions when ``raw/observations.parquet`` is present.
- X6 f1 vs f3: per-category primary contrasts in each run, joined by category id (via each run's
  environments.csv), paired difference with a bootstrap over categories.

**Seeds** (fixed constants, not in data/burned_seeds.txt and not among the 7 unlisted used seeds):
``X4_SEED`` = 2026112941 (cluster bootstrap) and ``X6_SEED`` = 2026112946 (category bootstrap).
X1, X3 and X5 use no randomness. X2's script uses none.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

from baleen.analysis.structure import cv_pattern_distribution, suffix_prefix_enrichment  # noqa: E402
from baleen.core.registry import FAMILIES  # noqa: E402
from baleen.core.seeding import make_rng  # noqa: E402
from baleen.environments.families import salted_question_id  # noqa: E402
from baleen.evaluation.config import ExperimentConfig  # noqa: E402
from baleen.evaluation.confirmatory import LEAF, PRIMARY, PRIMARY_D, PRIMARY_K, contrast_leaves  # noqa: E402
from baleen.evaluation.stats import cluster_bootstrap_test, cluster_level_test  # noqa: E402
from baleen.generators.distance import edit_families  # noqa: E402
from baleen.plugins import load_all  # noqa: E402

LABEL = "EXPLORATORY"
ANALYSES: tuple[str, ...] = ("X1", "X2", "X3", "X4", "X5", "X6")
X4_SEED = 2026112941
X6_SEED = 2026112946
ROUND = 12

# Reference values fixed by docs/v2_exploratory_plan.md and docs/preregistration_v2.md. They are
# comparison targets, not results of the runs analysed here.
PREDICTED_SD_BAND = (0.185, 0.210)  # prereg "Power": 38 x 6, 16 seeds, floor 0 / floor 0.10
WITHIN_SEED_VARIANCE = 0.548  # prereg item 2: within-partition seed variance at 10 test envs
SD_FLOOR = 0.10  # prereg item 4: the assumed between-partition floor of the upper band
PLANNING_EFFECT = 0.15
DEV_REHEARSAL_EFFECT = 0.273
DEV_ANSWER_AWARE: dict[str, float] = {"E_fs": 0.048, "random_freq": 0.010}  # f3 rehearsal, K = 5, D = 8000
X3_KS: tuple[int, ...] = (5, 20)
X3_DS: tuple[int, ...] = (2000, 8000)
X4_FACTORS: tuple[str, ...] = ("metric", "threshold", "normalizers")
X5_TOP_N = 20
X5_D = PRIMARY_D
X5_ARMS: tuple[str, str] = ("E_fs", "random_freq")
ANSWER_AWARE_SCRIPT = Path(__file__).resolve().parent / "answer_aware_selection.py"
ANCHORABLE = ("config.yaml", "episodes.csv", "environments.csv", "summary.csv", "discovery.csv", "raw/observations.parquet", "raw/truth.parquet")


class MissingInputError(FileNotFoundError):
    """An input file an analysis needs does not exist."""


# ---------------------------------------------------------------------------- inputs


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


class Run:
    """One run directory, read-only. ``digests`` records every input file read; frames are cached."""

    def __init__(self, path: Path, config: dict[str, Any], anchors: dict[str, str]) -> None:
        self.path = path
        self.config = config
        self.anchors = anchors
        self.digests: dict[str, str] = {}
        self._frames: dict[str, pl.DataFrame] = {}

    @property
    def name(self) -> str:
        return str(self.config["name"])

    def file(self, relative: str, why: str) -> Path:
        """The path of an input file, after the existence and manifest-anchor checks."""
        path = self.path / relative
        if not path.exists():
            raise MissingInputError(f"{why} needs {path}, which does not exist")
        if relative not in self.digests:
            digest = sha256_file(path)
            if relative in self.anchors and self.anchors[relative] != digest:
                raise ValueError(f"{path} does not match the sha256 recorded in its manifest; refusing to analyse")
            self.digests[relative] = digest
        return path

    def csv(self, relative: str, why: str, schema_overrides: dict[str, pl.DataType] | None = None) -> pl.DataFrame:
        """Read a CSV once per run (callers pass the same overrides for the same file)."""
        path = self.file(relative, why)
        if relative not in self._frames:
            self._frames[relative] = pl.read_csv(path, infer_schema_length=20000, schema_overrides=schema_overrides)
        return self._frames[relative]

    def anchored(self, relative: str) -> bool:
        return relative in self.anchors


def load_run(path: Path) -> Run:
    config_path = path / "config.yaml"
    if not config_path.exists():
        raise MissingInputError(f"run directory {path} has no config.yaml")
    anchors: dict[str, str] = {}
    manifest_path = path / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        recorded = manifest.get("output_sha256") or {}
        for name in ANCHORABLE:
            if name in recorded:
                anchors[name] = str(recorded[name])
    run = Run(path=path, config={}, anchors=anchors)
    run.file("config.yaml", "every analysis")
    run.config = yaml.safe_load(config_path.read_text())
    return run


def arm_labels(config: dict[str, Any]) -> list[str]:
    out = []
    for method in config["discovery"]["methods"]:
        out.append(str(method["label"]))
    return out


def is_salted(config: dict[str, Any]) -> bool:
    return bool(config.get("family", {}).get("params", {}).get("salt_question_ids", False))


# ---------------------------------------------------------------------------- output helpers


def finish(df: pl.DataFrame, analysis: str) -> pl.DataFrame:
    """Round floats to 12 places and prepend the EXPLORATORY label and the analysis id."""
    rounded = df.with_columns(pl.col(pl.Float64).round(ROUND))
    return rounded.select([pl.lit(LABEL).alias("label"), pl.lit(analysis).alias("analysis"), pl.all()])


def mean_sd(values: Sequence[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 0:
        return math.nan, math.nan
    mean = float(array.mean())
    if len(array) < 2:
        return mean, math.nan
    return mean, float(array.std(ddof=1))


# ---------------------------------------------------------------------------- X1


def partition_means(episodes: pl.DataFrame, *, K: int = PRIMARY_K, D: int = PRIMARY_D) -> pl.DataFrame:
    """Per-partition means of the registered primary contrast leaves (one row per partition)."""
    leaves = contrast_leaves(episodes, PRIMARY, K=K, D=D)
    wide = leaves.pivot(on="method", index=list(LEAF), values="episode_score").sort(list(LEAF))
    wide = wide.with_columns((pl.col("pos") - pl.col("neg")).alias("contrast"))
    positive = []
    negative = []
    for arm, weight in PRIMARY.weights:
        if weight > 0:
            positive.append(arm)
        else:
            negative.append(arm)
    per = wide.group_by("partition", maintain_order=True).agg(
        pl.len().alias("n_envs"),
        pl.col("pos").mean().alias("positive_mean"),
        pl.col("neg").mean().alias("negative_mean"),
        pl.col("contrast").mean().alias("contrast_mean"),
    )
    per = per.sort("partition").with_columns(
        pl.lit(PRIMARY.name).alias("contrast_name"),
        pl.lit("+".join(positive)).alias("positive_arms"),
        pl.lit("+".join(negative)).alias("negative_arms"),
        pl.lit(K).alias("K"),
        pl.lit(D).alias("D"),
    )
    return per.select(["contrast_name", "K", "D", "partition", "n_envs", "positive_arms", "positive_mean", "negative_arms", "negative_mean", "contrast_mean"])


def registered_primary_mean(primary: pl.DataFrame) -> float:
    """The registered estimate from analysis/primary.csv (role primary, K = 5, D = 8000)."""
    rows = primary.filter((pl.col("role") == "primary") & (pl.col("K") == PRIMARY_K) & (pl.col("D") == PRIMARY_D) & (pl.col("contrast") == PRIMARY.name))
    if rows.height != 1:
        raise ValueError(f"analysis/primary.csv has {rows.height} primary rows for {PRIMARY.name} at K={PRIMARY_K}, D={PRIMARY_D}")
    return float(rows["mean"][0])


def predicted_sd_band(n_seeds: int) -> tuple[float, float]:
    """The prereg power model's cluster SD at ``n_seeds`` seeds: floor 0 and floor 0.10."""
    return (math.sqrt(WITHIN_SEED_VARIANCE / n_seeds), math.sqrt(WITHIN_SEED_VARIANCE / n_seeds + SD_FLOOR**2))


def _band(value: float, lo: float, hi: float) -> str:
    if math.isnan(value):
        return "undefined"
    if value < lo:
        return "below band"
    if value > hi:
        return "above band"
    return "within band"


def calibration(per: pl.DataFrame, *, n_seeds: int, registered_mean: float | None, registered_code_mean: float) -> pl.DataFrame:
    """X1: observed SD and effect vs the registered predictions (one row per quantity)."""
    values = per["contrast_mean"].to_list()
    mean, sd = mean_sd(values)
    k = len(values)
    positive = 0
    for value in values:
        if value > 0:
            positive += 1
    sd_lo = math.nan
    sd_hi = math.nan
    if k >= 2 and not math.isnan(sd):
        sd_lo = sd * math.sqrt((k - 1) / stats.chi2.ppf(0.975, k - 1))
        sd_hi = sd * math.sqrt((k - 1) / stats.chi2.ppf(0.025, k - 1))
    scaled_lo, scaled_hi = predicted_sd_band(n_seeds)
    rows: list[dict[str, Any]] = []

    def add(quantity: str, value: float, lo: float | None, hi: float | None, comparison: str, note: str) -> None:
        rows.append({"quantity": quantity, "value": float(value), "reference_lo": lo, "reference_hi": hi, "comparison": comparison, "note": note})

    add("partitions", k, None, None, "", "clusters of the registered analysis")
    add("partitions positive", positive, None, None, "", "")
    add("discovery seeds", n_seeds, None, None, "", "from the run's config.yaml")
    add("overall mean (mean of partition means)", mean, None, None, "", "the registered estimator")
    add("registered code mean (cluster_level_test)", registered_code_mean, mean, mean, "match" if abs(registered_code_mean - mean) <= 1e-12 else "MISMATCH", "baleen.evaluation.stats.cluster_level_test on the same leaves")
    if registered_mean is None:
        add("registered analysis mean (analysis/primary.csv)", math.nan, mean, mean, "not available", "analysis/primary.csv missing")
    else:
        add("registered analysis mean (analysis/primary.csv)", registered_mean, mean, mean, "match" if abs(registered_mean - mean) <= 1e-9 else "MISMATCH", "primary.csv is rounded to 12 places; tolerance 1e-9")
    add("between-partition SD (ddof 1)", sd, PREDICTED_SD_BAND[0], PREDICTED_SD_BAND[1], _band(sd, PREDICTED_SD_BAND[0], PREDICTED_SD_BAND[1]), "registered prediction 0.185-0.210 for 38 x 6 at 16 seeds")
    add("between-partition SD vs prediction at this run's seeds", sd, scaled_lo, scaled_hi, _band(sd, scaled_lo, scaled_hi), f"sqrt(0.548 / {n_seeds}) and sqrt(0.548 / {n_seeds} + 0.10^2), the prereg power model")
    add("between-partition SD 95% CI (chi-square)", sd, sd_lo, sd_hi, "", "reference_lo/hi hold the CI, which assumes normal partition means")
    add("overall mean vs planning effect", mean, PLANNING_EFFECT, PLANNING_EFFECT, f"{mean - PLANNING_EFFECT:+.3f}", "difference = mean - 0.15")
    add("overall mean vs dev rehearsal", mean, DEV_REHEARSAL_EFFECT, DEV_REHEARSAL_EFFECT, f"{mean - DEV_REHEARSAL_EFFECT:+.3f}", "difference = mean - 0.273 (dev rehearsal, 16 seeds)")
    schema = {"quantity": pl.String, "value": pl.Float64, "reference_lo": pl.Float64, "reference_hi": pl.Float64, "comparison": pl.String, "note": pl.String}
    return pl.DataFrame(rows, schema=schema)


def run_x1(f3: Run, out: Path) -> list[str]:
    episodes = f3.csv("episodes.csv", "X1")
    per = partition_means(episodes)
    leaves = contrast_leaves(episodes, PRIMARY, K=PRIMARY_K, D=PRIMARY_D)
    code = cluster_level_test(leaves, "episode_score", "pos", "neg", clusters=LEAF)
    primary_path = f3.path / "analysis" / "primary.csv"
    registered = None
    if primary_path.exists():
        registered = registered_primary_mean(f3.csv("analysis/primary.csv", "X1"))
    table = calibration(per, n_seeds=int(f3.config["discovery"]["seeds"]), registered_mean=registered, registered_code_mean=code.mean)
    finish(per.with_columns(pl.lit(f3.name).alias("run")), "X1").write_csv(out / "x1_partition_means.csv")
    finish(table.with_columns(pl.lit(f3.name).alias("run")), "X1").write_csv(out / "x1_calibration.csv")
    return ["x1_partition_means.csv", "x1_calibration.csv"]


# ---------------------------------------------------------------------------- X2


def run_answer_aware(run_dir: Path, label: str, work: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Run scripts/answer_aware_selection.py unmodified with cwd = ``work``; return (summary, units)."""
    work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["POLARS_MAX_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(ANSWER_AWARE_SCRIPT), str(run_dir.resolve()), label],
        cwd=work, env=env, capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"answer_aware_selection.py failed ({proc.returncode}):\n{proc.stderr[-4000:]}")
    base = work / "results" / "answer_aware"
    summary = pl.read_csv(base / f"{label}_summary.csv", infer_schema_length=20000)
    units = pl.read_csv(base / f"{label}_units.csv", infer_schema_length=20000)
    return summary, units


def answer_aware_table(summary: pl.DataFrame, *, D: int = PRIMARY_D) -> pl.DataFrame:
    """X2: aware - baseline for E_fs and random_freq at K = 5, D = 8000, vs the dev values."""
    rows = []
    for method in ("E_fs", "random_freq"):
        match = summary.filter((pl.col("method") == method) & (pl.col("D") == D) & (pl.col("contrast") == "aware - baseline"))
        if match.height != 1:
            raise ValueError(f"answer-aware summary has {match.height} 'aware - baseline' rows for {method} at D={D}")
        row = match.row(0, named=True)
        mismatches = int(row["baseline_mismatches"])
        effect = float(row["effect"])
        rows.append({
            "method": method,
            "K": 5,
            "D": D,
            "contrast": "aware - baseline",
            "baseline_level": float(row["baseline_level"]),
            "effect": effect,
            "sd": None if row["sd"] is None else float(row["sd"]),
            "t_p": None if row["t_p"] is None else float(row["t_p"]),
            "clusters": int(row["clusters"]),
            "clusters_positive": None if row["clusters_positive"] is None else int(row["clusters_positive"]),
            "dev_reference": DEV_ANSWER_AWARE[method],
            "effect_minus_dev": effect - DEV_ANSWER_AWARE[method],
            "baseline_questions_checked": int(row["baseline_questions_checked"]),
            "baseline_mismatches": mismatches,
            "baseline_check": "pass" if mismatches == 0 else "FAIL",
        })
    return pl.DataFrame(rows)


def run_x2(f3: Run, out: Path) -> list[str]:
    f3.file("episodes.csv", "X2")
    f3.file("raw/observations.parquet", "X2")
    f3.file("raw/truth.parquet", "X2")
    work = out / "_x2_work"
    summary, units = run_answer_aware(f3.path, f3.name, work)
    table = answer_aware_table(summary)
    finish(units, "X2").write_csv(out / "x2_answer_aware_units.csv")
    finish(summary, "X2").write_csv(out / "x2_answer_aware_summary.csv")
    finish(table.with_columns(pl.lit(f3.name).alias("run")), "X2").write_csv(out / "x2_answer_aware.csv")
    shutil.rmtree(work)
    return ["x2_answer_aware.csv", "x2_answer_aware_summary.csv", "x2_answer_aware_units.csv"]


# ---------------------------------------------------------------------------- X3


X3_COLUMNS = ("n_units", "n_partitions", "n_envs", "n_episodes", "episode_score_mean", "episode_score_lo", "episode_score_hi")


def kd_profile(summary: pl.DataFrame, arms: Sequence[str], *, ks: Sequence[int] = X3_KS, ds: Sequence[int] = X3_DS) -> pl.DataFrame:
    """X3: the runner summary's episode_score mean and cluster-bootstrap CI per arm x D x K, as written."""
    rows = []
    for arm in arms:
        for budget in ds:
            for k in ks:
                condition = (pl.col("method") == arm) & (pl.col("D") == budget) & (pl.col("K") == k)
                if "regime" in summary.columns:
                    condition = condition & (pl.col("regime") == "static")
                match = summary.filter(condition)
                if match.height != 1:
                    raise ValueError(f"summary.csv has {match.height} rows for {arm} at D={budget}, K={k} (expected 1)")
                row = match.row(0, named=True)
                entry: dict[str, Any] = {"method": arm, "D": int(budget), "K": int(k)}
                for column in X3_COLUMNS:
                    entry[column] = row[column]
                rows.append(entry)
    return pl.DataFrame(rows)


def run_x3(f3: Run, out: Path) -> list[str]:
    summary = f3.csv("summary.csv", "X3")
    table = kd_profile(summary, arm_labels(f3.config))
    finish(table.with_columns(pl.lit(f3.name).alias("run")), "X3").write_csv(out / "x3_kd_profile.csv")
    return ["x3_kd_profile.csv"]


# ---------------------------------------------------------------------------- X4


def recover_matcher_specs(config: ExperimentConfig, environments: pl.DataFrame) -> pl.DataFrame:
    """Each TEST environment's hidden matcher, re-drawn from its instance_seed (no environment built).

    ``make_environment`` draws ``spec = family._draw_matcher(make_rng(instance_seed, family.name,
    "matcher"))`` before touching any category, so the same call reproduces it from the seed alone.
    """
    load_all()
    families: dict[int, Any] = {}
    rows = []
    test = environments.filter(pl.col("split") == "test").sort(["partition", "env_id"])
    for row in test.iter_rows(named=True):
        variant_index = int(row["variant_index"])
        if variant_index not in families:
            families[variant_index] = FAMILIES.build(config.variant_family(variant_index))
        family = families[variant_index]
        instance_seed = int(row["instance_seed"])
        spec = family._draw_matcher(make_rng(instance_seed, family.name, "matcher"))
        normalizers = "none"
        if spec.normalizers:
            normalizers = "+".join(spec.normalizers)
        rows.append({
            "partition": int(row["partition"]),
            "env_id": str(row["env_id"]),
            "instance_seed": str(instance_seed),
            "family": family.name,
            "metric": spec.metric,
            "threshold": spec.threshold,
            "normalizers": normalizers,
            "collision": spec.collision,
            "spec_label": spec.label(),
        })
    return pl.DataFrame(rows)


def heterogeneity(episodes: pl.DataFrame, specs: pl.DataFrame, *, n_boot: int, seed: int, factors: Sequence[str] = X4_FACTORS) -> pl.DataFrame:
    """X4: the primary contrast per level of each matcher factor (descriptive; no tests).

    ``mean`` is the mean leaf contrast over the level's test environments, which is the hierarchical
    bootstrap's point estimate; the CI resamples partitions, then environments
    (``cluster_bootstrap_test``). With equal environments per partition, the "all" row equals
    the registered estimate.
    """
    leaves = contrast_leaves(episodes, PRIMARY, K=PRIMARY_K, D=PRIMARY_D)
    keep = [*LEAF, *factors]
    joined = leaves.join(specs.select(keep), on=list(LEAF), how="left")
    missing = joined.filter(pl.col(factors[0]).is_null()).select(list(LEAF)).unique().height
    if missing > 0:
        raise ValueError(f"{missing} test environments of the episodes have no recovered matcher spec")
    note = "descriptive; no multiplicity correction"
    rows = []
    groups: list[tuple[str, str, pl.DataFrame]] = [("all", "all", joined)]
    for factor in factors:
        for level in sorted(joined[factor].unique().to_list()):
            groups.append((factor, str(level), joined.filter(pl.col(factor) == level)))
    for factor, level, subset in groups:
        boot = cluster_bootstrap_test(subset, "episode_score", "pos", "neg", clusters=LEAF, n=n_boot, seed=seed)
        rows.append({
            "factor": factor,
            "level": level,
            "n_envs": boot.n_leaves,
            "n_partitions": boot.n_clusters,
            "mean": boot.mean,
            "boot_lo": boot.lo,
            "boot_hi": boot.hi,
            "contrast": PRIMARY.name,
            "K": PRIMARY_K,
            "D": PRIMARY_D,
            "n_boot": n_boot,
            "seed": seed,
            "note": note,
        })
    return pl.DataFrame(rows)


def run_x4(f3: Run, out: Path, *, n_boot: int) -> list[str]:
    config = ExperimentConfig.from_yaml(f3.file("config.yaml", "X4"))
    environments = f3.csv("environments.csv", "X4", schema_overrides={"instance_seed": pl.String, "world_seed": pl.String})
    specs = recover_matcher_specs(config, environments)
    episodes = f3.csv("episodes.csv", "X4")
    table = heterogeneity(episodes, specs, n_boot=n_boot, seed=X4_SEED)
    finish(specs.with_columns(pl.lit(f3.name).alias("run")), "X4").write_csv(out / "x4_env_specs.csv")
    finish(table.with_columns(pl.lit(f3.name).alias("run")), "X4").write_csv(out / "x4_heterogeneity.csv")
    return ["x4_env_specs.csv", "x4_heterogeneity.csv"]


# ---------------------------------------------------------------------------- X5


def deployed_top(discovery: pl.DataFrame, method: str, *, D: int = X5_D, top_n: int = X5_TOP_N) -> pl.DataFrame:
    """The deployed top-``top_n`` strings of every unit of ``method`` at ``D`` (rank = deployed order)."""
    subset = discovery.filter((pl.col("method") == method) & (pl.col("D") == D) & pl.col("rank").is_not_null() & (pl.col("rank") < top_n))
    subset = subset.filter(pl.col("string").is_not_null())
    return subset.select(["partition", "discovery_seed", "unit_id", "rank", "string"]).sort(["partition", "discovery_seed", "rank"])


def lineage_representatives(top: pl.DataFrame) -> list[str]:
    """One string per edit-distance-1 family within each (partition, seed) unit (run_structure_analysis)."""
    out = []
    for _key, unit in top.group_by(["partition", "discovery_seed"], maintain_order=True):
        for family in edit_families(unit.sort("rank")["string"].to_list(), max_distance=1):
            out.append(family[0])
    return out


def length_table(deployed: dict[str, list[str]], representatives: dict[str, list[str]]) -> pl.DataFrame:
    rows = []
    for method in sorted(deployed):
        counts: dict[int, int] = {}
        rep_counts: dict[int, int] = {}
        for s in deployed[method]:
            counts[len(s)] = counts.get(len(s), 0) + 1
        for s in representatives[method]:
            rep_counts[len(s)] = rep_counts.get(len(s), 0) + 1
        lengths = sorted(set(counts) | set(rep_counts))
        for length in lengths:
            n = counts.get(length, 0)
            r = rep_counts.get(length, 0)
            rows.append({
                "method": method,
                "length": length,
                "n_deployed": n,
                "share_deployed": n / max(len(deployed[method]), 1),
                "n_representatives": r,
                "share_representatives": r / max(len(representatives[method]), 1),
            })
    return pl.DataFrame(rows)


def structure_comparison(discovery: pl.DataFrame, *, arms: tuple[str, str] = X5_ARMS, D: int = X5_D, top_n: int = X5_TOP_N) -> dict[str, pl.DataFrame]:
    """X5: lengths, CV patterns and affix enrichment of the deployed top-20, each arm vs the other.

    Lineage dedup follows scripts/run_structure_analysis.py. The reference for each direction is the
    other arm's deployed representatives (not length-matched), so both directions are reported.
    """
    deployed: dict[str, list[str]] = {}
    representatives: dict[str, list[str]] = {}
    summary_rows = []
    for method in arms:
        top = deployed_top(discovery, method, D=D, top_n=top_n)
        if top.height == 0:
            raise ValueError(f"discovery.csv has no deployed strings for {method} at D={D}")
        deployed[method] = top["string"].to_list()
        representatives[method] = lineage_representatives(top)
        rep_lengths = []
        for s in representatives[method]:
            rep_lengths.append(len(s))
        dep_lengths = []
        for s in deployed[method]:
            dep_lengths.append(len(s))
        summary_rows.append({
            "method": method,
            "D": D,
            "top_n": top_n,
            "n_units": top["unit_id"].n_unique(),
            "n_deployed": len(deployed[method]),
            "n_unique_deployed": len(set(deployed[method])),
            "n_representatives": len(representatives[method]),
            "mean_length_deployed": float(np.mean(dep_lengths)),
            "mean_length_representatives": float(np.mean(rep_lengths)),
            "median_length_representatives": float(np.median(rep_lengths)),
        })
    cv_tables = []
    affix_tables = []
    directions = [(arms[0], arms[1]), (arms[1], arms[0])]
    for found, reference in directions:
        tag = [pl.lit(found).alias("found_method"), pl.lit(reference).alias("reference_method")]
        cv = cv_pattern_distribution(representatives[found], representatives[reference])
        cv_tables.append(cv.select([*tag, pl.all()]))
        affix = suffix_prefix_enrichment(representatives[found], representatives[reference])
        affix_tables.append(affix.select([*tag, pl.all()]))
    return {
        "summary": pl.DataFrame(summary_rows),
        "lengths": length_table(deployed, representatives),
        "cv": pl.concat(cv_tables, how="vertical"),
        "affix": pl.concat(affix_tables, how="vertical"),
    }


def deployed_order_check(observations: Path, discovery: pl.DataFrame, *, arms: Sequence[str] = X5_ARMS, D: int = X5_D) -> dict[str, Any]:
    """Do discovery.csv ranks equal the test-phase submission order? (query_index = rank)."""
    units = discovery.filter(pl.col("method").is_in(list(arms)) & (pl.col("D") == D)).select("unit_id").unique()["unit_id"].to_list()
    submitted = (
        pl.scan_parquet(observations)
        .filter((pl.col("phase") == "test") & pl.col("unit_id").is_in(units))
        .select(["unit_id", "query_index", "input_string"])
        .collect()
    )
    ranks = discovery.filter(pl.col("unit_id").is_in(units)).select(["unit_id", pl.col("rank").alias("query_index"), "string"])
    joined = submitted.join(ranks, on=["unit_id", "query_index"], how="left")
    unrecorded = joined.filter(pl.col("string").is_null()).height
    mismatches = joined.filter(pl.col("string").is_not_null() & (pl.col("string") != pl.col("input_string"))).height
    return {
        "units_checked": len(units),
        "submissions_checked": joined.height,
        "submissions_beyond_report_top_n": unrecorded,
        "order_mismatches": mismatches,
        "deployed_order_check": "pass" if mismatches == 0 else "FAIL",
    }


def run_x5(f3: Run, out: Path) -> list[str]:
    discovery = f3.csv("discovery.csv", "X5", schema_overrides={"string": pl.String, "parent_ids": pl.String})
    tables = structure_comparison(discovery)
    summary = tables["summary"]
    observations = f3.path / "raw" / "observations.parquet"
    if observations.exists():
        check = deployed_order_check(f3.file("raw/observations.parquet", "X5"), discovery)
    else:
        check = {"units_checked": 0, "submissions_checked": 0, "submissions_beyond_report_top_n": 0, "order_mismatches": 0, "deployed_order_check": "not checked (no raw/observations.parquet)"}
    for key, value in check.items():
        summary = summary.with_columns(pl.lit(value).alias(key))
    names = {"summary": "x5_summary.csv", "lengths": "x5_lengths.csv", "cv": "x5_cv_patterns.csv", "affix": "x5_affix_enrichment.csv"}
    written = []
    for key, name in names.items():
        table = summary if key == "summary" else tables[key]
        finish(table.with_columns(pl.lit(f3.name).alias("run")), "X5").write_csv(out / name)
        written.append(name)
    return written


# ---------------------------------------------------------------------------- X6


def question_categories(environments: pl.DataFrame, *, salted: bool) -> pl.DataFrame:
    """(partition, env_id, category_id, question_id) for every TEST context of a run's environments.csv."""
    rows = []
    test = environments.filter(pl.col("split") == "test").sort(["partition", "env_id"])
    for row in test.iter_rows(named=True):
        for cid in str(row["category_ids"]).split(";"):
            qid = salted_question_id(cid) if salted else cid
            rows.append({"partition": int(row["partition"]), "env_id": str(row["env_id"]), "category_id": cid, "question_id": qid})
    return pl.DataFrame(rows, schema={"partition": pl.Int64, "env_id": pl.String, "category_id": pl.String, "question_id": pl.String})


def context_mismatches(episodes: pl.DataFrame, contexts: pl.DataFrame) -> int:
    """Test contexts present in exactly one of episodes.csv and environments.csv."""
    observed = episodes.select(["partition", "env_id", "question_id"]).unique()
    expected = contexts.select(["partition", "env_id", "question_id"]).unique()
    only_observed = observed.join(expected, on=["partition", "env_id", "question_id"], how="anti").height
    only_expected = expected.join(observed, on=["partition", "env_id", "question_id"], how="anti").height
    return only_observed + only_expected


def category_contrasts(episodes: pl.DataFrame, contexts: pl.DataFrame, *, K: int = PRIMARY_K, D: int = PRIMARY_D) -> pl.DataFrame:
    """Per-category primary contrast: per (partition, env, question) arm means over seeds, weighted
    by the PRIMARY contrast, then averaged over the category's test environments.

    The mean over categories of this equals the registered estimate when every partition has the
    same number of environments and categories.
    """
    arms = PRIMARY.arms()
    keys = ["partition", "env_id", "question_id"]
    subset = episodes.filter((pl.col("K") == K) & (pl.col("D") == D) & pl.col("method").is_in(arms))
    if subset.height == 0:
        raise ValueError(f"no episodes for {PRIMARY.name} at K={K}, D={D}")
    ordered = subset.select([*keys, "method", "episode_score"]).sort([*keys, "method", "episode_score"])
    means = ordered.group_by([*keys, "method"], maintain_order=True).agg(pl.col("episode_score").mean()).sort([*keys, "method"])
    wide = means.pivot(on="method", index=keys, values="episode_score").sort(keys)
    contrast = pl.lit(0.0)
    for arm, weight in PRIMARY.weights:
        if arm not in wide.columns or wide[arm].null_count() > 0:
            raise ValueError(f"incomplete run: arm {arm} is missing for some questions at K={K}, D={D}")
        contrast = contrast + pl.col(arm) * weight
    wide = wide.with_columns(contrast.alias("contrast"))
    per = wide.group_by(["partition", "question_id"], maintain_order=True).agg(pl.len().alias("n_envs"), pl.col("contrast").mean()).sort(["partition", "question_id"])
    mapping = contexts.select(["partition", "question_id", "category_id"]).unique().sort(["partition", "question_id"])
    joined = per.join(mapping, on=["partition", "question_id"], how="left")
    unmapped = joined.filter(pl.col("category_id").is_null()).height
    if unmapped > 0:
        raise ValueError(f"{unmapped} (partition, question) cells of episodes.csv have no category in environments.csv")
    repeats = joined.group_by("category_id").agg(pl.len().alias("n")).filter(pl.col("n") > 1).height
    if repeats > 0:
        raise ValueError(f"{repeats} categories appear in more than one partition; per-category contrasts are ambiguous")
    return joined.select(["category_id", "question_id", "partition", "n_envs", "contrast"]).sort("category_id")


def bootstrap_mean_ci(values: np.ndarray, *, n_boot: int, seed: int, level: float = 0.95) -> tuple[float, float]:
    """Percentile CI of the mean, resampling the values i.i.d. (rng = make_rng(seed, "x6_category_bootstrap"))."""
    n = len(values)
    if n == 0:
        return math.nan, math.nan
    rng = make_rng(seed, "x6_category_bootstrap")
    picks = rng.integers(0, n, size=(n_boot, n))
    boot = values[picks].mean(axis=1)
    alpha = 1.0 - level
    return float(np.quantile(boot, alpha / 2.0)), float(np.quantile(boot, 1.0 - alpha / 2.0))


def paired_by_category(f3_categories: pl.DataFrame, f1_categories: pl.DataFrame, *, n_boot: int, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """X6: per-category (f1 - f3) on the categories both runs test; bootstrap over categories."""
    left = f3_categories.select([
        "category_id",
        pl.col("question_id").alias("f3_question_id"),
        pl.col("partition").alias("f3_partition"),
        pl.col("n_envs").alias("f3_n_envs"),
        pl.col("contrast").alias("f3_contrast"),
    ])
    right = f1_categories.select([
        "category_id",
        pl.col("question_id").alias("f1_question_id"),
        pl.col("partition").alias("f1_partition"),
        pl.col("n_envs").alias("f1_n_envs"),
        pl.col("contrast").alias("f1_contrast"),
    ])
    paired = left.join(right, on="category_id", how="inner").sort("category_id")
    paired = paired.with_columns((pl.col("f1_contrast") - pl.col("f3_contrast")).alias("f1_minus_f3"))
    diffs = paired["f1_minus_f3"].to_numpy().astype(np.float64)
    f3_values = paired["f3_contrast"].to_numpy().astype(np.float64)
    f1_values = paired["f1_contrast"].to_numpy().astype(np.float64)
    lo, hi = bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed)
    pearson = math.nan
    if len(diffs) >= 3 and float(f3_values.std()) > 0 and float(f1_values.std()) > 0:
        pearson = float(np.corrcoef(f3_values, f1_values)[0, 1])
    _diff_mean, diff_sd = mean_sd(diffs.tolist())
    summary = pl.DataFrame([{
        "contrast": PRIMARY.name,
        "K": PRIMARY_K,
        "D": PRIMARY_D,
        "n_categories": len(diffs),
        "f3_mean": float(f3_values.mean()) if len(diffs) else math.nan,
        "f1_mean": float(f1_values.mean()) if len(diffs) else math.nan,
        "f1_minus_f3_mean": float(diffs.mean()) if len(diffs) else math.nan,
        "f1_minus_f3_sd": diff_sd,
        "boot_lo": lo,
        "boot_hi": hi,
        "pearson_f3_f1": pearson,
        "n_boot": n_boot,
        "seed": seed,
        "note": "bootstrap resamples categories i.i.d.; categories sharing a partition share discovery pools, so the CI is optimistic",
    }])
    categories = paired.select(["f3_question_id", "f1_question_id", "f3_partition", "f1_partition", "f3_n_envs", "f1_n_envs", "f3_contrast", "f1_contrast", "f1_minus_f3"])
    return categories, summary


def join_check(runs: dict[str, tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]]) -> pl.DataFrame:
    """How the two runs' test categories line up. ``runs[name] = (episodes, contexts, categories)``."""
    rows = []
    category_sets: dict[str, set[str]] = {}
    question_of: dict[str, dict[str, str]] = {}
    for name in sorted(runs):
        episodes, contexts, categories = runs[name]
        primary = episodes.filter((pl.col("K") == PRIMARY_K) & (pl.col("D") == PRIMARY_D))
        rows.append({"run": name, "quantity": "partitions", "value": contexts["partition"].n_unique()})
        rows.append({"run": name, "quantity": "test categories (environments.csv)", "value": contexts["category_id"].n_unique()})
        rows.append({"run": name, "quantity": "test contexts (environments.csv)", "value": contexts.select(["partition", "env_id", "question_id"]).unique().height})
        rows.append({"run": name, "quantity": "test contexts (episodes.csv, K=5, D=8000)", "value": primary.select(["partition", "env_id", "question_id"]).unique().height})
        rows.append({"run": name, "quantity": "context mismatches between environments.csv ids and episodes.csv question_id", "value": context_mismatches(primary, contexts)})
        category_sets[name] = set(categories["category_id"].to_list())
        mapping: dict[str, str] = {}
        for row in categories.iter_rows(named=True):
            mapping[row["category_id"]] = row["question_id"]
        question_of[name] = mapping
    names = sorted(runs)
    first = names[0]
    second = names[1]
    common = category_sets[first] & category_sets[second]
    same_qid = 0
    for cid in common:
        if question_of[first][cid] == question_of[second][cid]:
            same_qid += 1
    rows.append({"run": "both", "quantity": "categories in both runs", "value": len(common)})
    rows.append({"run": "both", "quantity": f"categories only in {first}", "value": len(category_sets[first] - category_sets[second])})
    rows.append({"run": "both", "quantity": f"categories only in {second}", "value": len(category_sets[second] - category_sets[first])})
    rows.append({"run": "both", "quantity": "common categories with the same question_id in both runs", "value": same_qid})
    return pl.DataFrame(rows, schema={"run": pl.String, "quantity": pl.String, "value": pl.Int64})


def run_x6(f3: Run, f1: Run, out: Path, *, n_boot: int) -> list[str]:
    inputs: dict[str, tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]] = {}
    for tag, run in (("f3", f3), ("f1", f1)):
        episodes = run.csv("episodes.csv", "X6")
        environments = run.csv("environments.csv", "X6", schema_overrides={"instance_seed": pl.String, "world_seed": pl.String})
        contexts = question_categories(environments, salted=is_salted(run.config))
        categories = category_contrasts(episodes, contexts)
        inputs[f"{tag}:{run.name}"] = (episodes, contexts, categories)
    f3_key = f"f3:{f3.name}"
    f1_key = f"f1:{f1.name}"
    categories, summary = paired_by_category(inputs[f3_key][2], inputs[f1_key][2], n_boot=n_boot, seed=X6_SEED)
    check = join_check(inputs)
    summary = summary.with_columns(pl.lit(f3.name).alias("f3_run"), pl.lit(f1.name).alias("f1_run"))
    finish(check, "X6").write_csv(out / "x6_join_check.csv")
    finish(categories.with_columns(pl.lit(f3.name).alias("f3_run"), pl.lit(f1.name).alias("f1_run")), "X6").write_csv(out / "x6_categories.csv")
    finish(summary, "X6").write_csv(out / "x6_paired.csv")
    return ["x6_join_check.csv", "x6_categories.csv", "x6_paired.csv"]


# ---------------------------------------------------------------------------- driver


DESCRIPTIONS: dict[str, str] = {
    "x1_partition_means.csv": "X1: per-partition means of the registered primary contrast leaves (E_fs - random_freq, K = 5, D = 8000).",
    "x1_calibration.csv": "X1: between-partition SD vs the predicted 0.185-0.210 (and vs the seed-scaled power model), the overall effect vs 0.15 and +0.273, and the match with analysis/primary.csv.",
    "x2_answer_aware.csv": "X2: answer-aware minus baseline for E_fs and random_freq at K = 5, D = 8000, vs dev +0.048 / +0.010, with the baseline-reproduction check (must be 0 mismatches).",
    "x2_answer_aware_summary.csv": "X2: the full summary written by scripts/answer_aware_selection.py (unmodified run), with the label column added.",
    "x2_answer_aware_units.csv": "X2: the per-unit table written by scripts/answer_aware_selection.py, with the label column added.",
    "x3_kd_profile.csv": "X3: summary.csv episode_score mean and cluster-bootstrap CI, every arm x D x K, as the runner wrote them.",
    "x4_env_specs.csv": "X4: each test environment's hidden matcher, re-drawn from its instance_seed (evaluation-side truth).",
    "x4_heterogeneity.csv": "X4: the primary contrast by metric, threshold and normalizer set; n environments, mean, cluster-bootstrap CI. Descriptive; no multiplicity correction.",
    "x5_summary.csv": "X5: counts and mean lengths of the deployed top-20 strings at D = 8000, plus the deployed-order check against the test submissions.",
    "x5_lengths.csv": "X5: length distribution of the deployed top-20 (raw and lineage representatives).",
    "x5_cv_patterns.csv": "X5: consonant/vowel patterns, each arm's representatives vs the other arm's (Fisher one-sided, Holm over all patterns).",
    "x5_affix_enrichment.csv": "X5: prefix/suffix n-gram enrichment, each arm's representatives vs the other arm's.",
    "x6_join_check.csv": "X6: how the f3 and f1 test categories and question ids line up.",
    "x6_categories.csv": "X6: per-category primary contrast in each run and the paired f1 - f3 difference.",
    "x6_paired.csv": "X6: mean paired difference over common categories with a category bootstrap CI.",
}


def parse_only(text: str | None) -> list[str]:
    if text is None:
        return list(ANALYSES)
    out = []
    for part in text.split(","):
        name = part.strip().upper()
        if not name:
            continue
        if name not in ANALYSES:
            raise SystemExit(f"--only: unknown analysis {name!r}; expected some of {','.join(ANALYSES)}")
        if name not in out:
            out.append(name)
    return out


def git_state() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs", "scripts"], cwd=root, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"sha": "unavailable", "dirty": None}
    return {"sha": sha, "dirty": bool(status.strip())}


def write_readme(out: Path, *, args: argparse.Namespace, selected: list[str], written: list[str], runs: list[Run]) -> None:
    state = git_state()
    lines = [
        "# v2 exploratory analyses (EXPLORATORY)",
        "",
        "**EXPLORATORY.** These outputs follow docs/v2_exploratory_plan.md. None of them can change the registered",
        "primary or secondary decisions of docs/preregistration_v2.md, and nothing here feeds back into any discovery,",
        "selection or registered analysis. X2 and X4 read evaluation-side truth, for description only.",
        "",
        f"- Command: `python scripts/v2_exploratory.py --f3 {args.f3} --f1 {args.f1} --out <this directory> --only {','.join(selected)} --n-boot {args.n_boot}`",
        f"- Code: git `{state['sha']}`, src/configs/scripts dirty = {state['dirty']}",
        f"- Seeds: X4 cluster bootstrap {X4_SEED}, X6 category bootstrap {X6_SEED}; n_boot = {args.n_boot}",
        "",
        "## Files (every row carries label = EXPLORATORY)",
        "",
    ]
    for name in written:
        lines.append(f"- `{name}`: {DESCRIPTIONS[name]}")
    lines.extend(["", "## Inputs read (sha256; 'anchored' = matched the run manifest)", ""])
    for run in runs:
        for relative in sorted(run.digests):
            anchor = "anchored" if run.anchored(relative) else "no manifest anchor"
            lines.append(f"- `{run.path / relative}`: `{run.digests[relative]}` ({anchor})")
    (out / "README.md").write_text("\n".join(lines) + "\n")


def main(argv: Sequence[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(description="EXPLORATORY analyses X1-X6 of the v2 confirmatory runs")
    parser.add_argument("--f3", type=Path, required=True, help="the f3_mixed run directory")
    parser.add_argument("--f1", type=Path, default=None, help="the f1_fuzzy run directory (needed by X6)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", default=None, help="comma-separated subset of X1..X6")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args(argv)
    selected = parse_only(args.only)
    f3 = load_run(args.f3)
    decision = args.f3 / "analysis" / "decision.md"
    if not decision.exists():
        raise MissingInputError(f"{decision} does not exist: the plan runs every exploratory analysis after the registered decision is written")
    runs = [f3]
    f1 = None
    if "X6" in selected:
        if args.f1 is None:
            raise MissingInputError("X6 needs --f1 (the f1_fuzzy run directory)")
        f1 = load_run(args.f1)
        runs.append(f1)
    args.out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for name in selected:
        if name == "X1":
            written.extend(run_x1(f3, args.out))
        elif name == "X2":
            written.extend(run_x2(f3, args.out))
        elif name == "X3":
            written.extend(run_x3(f3, args.out))
        elif name == "X4":
            written.extend(run_x4(f3, args.out, n_boot=args.n_boot))
        elif name == "X5":
            written.extend(run_x5(f3, args.out))
        elif name == "X6":
            written.extend(run_x6(f3, f1, args.out, n_boot=args.n_boot))
        print(f"{name} done", file=sys.stderr, flush=True)
    write_readme(args.out, args=args, selected=selected, written=written, runs=runs)
    written.append("README.md")
    return written


if __name__ == "__main__":
    main()
