"""VALIDATION-ONLY null calibration of the v2 universal-string criterion (review M5).

**No test split is touched.**
- Every config is copied with ``n_envs.test = 0``, so no test environment is ever built.
- Train/val environments and pools are unchanged: the top-20 strings reproduce
  ``results/exp04_structure/top_strings.csv``.
- Only VALIDATION categories are scored.

**Settings** (session-1 configs):
- null settings: ``f1_strict``; ``f4_latent`` with ``p_shared: 0``.
- non-null settings: ``f1_fuzzy``; ``f4_latent`` with ``p_shared: 0.4``.

**Pools.**
- Built with ``run_discovery_unit``, methods ``random_search`` (config label
  ``random_uniform``) and ``evolution``, D = 2000.
- Tested set: the top 20 after ``diversify_pool``, exactly as in Exp-4.

**Fresh instances.**
- For every validation category c, ``N_INSTANCES`` single-category environments, with
  ``instance_seed = derive_seed(root_seed, "universal_v2_fresh_val", variant, partition, c, i)``.
- One environment per (category, instance) means no instance-level draw is shared across
  categories. In f3/f4 the matcher is drawn per environment, so Exp-4's multi-category
  instances shared a matcher across categories, a dependence v2's null does not allow.

**Modes** (category-selection bias): each discovery run reranks its pool on 8 validation
(env, question) contexts, the evaluations with ``phase == "rerank"``.
- ``val_unreranked``: session-1 pools, scored only on validation categories that the run did
  NOT rerank on. There is no category-selection bias, but few categories remain: in f4 at most
  2 of 6, which cannot produce a claim because of the floor.
- ``val_all``: session-1 pools, scored on all validation categories. Biased toward claims,
  because the top 20 were reranked on some of these categories.
- ``val_all_trainonly``: the same methods with ``rerank_frac = 0``, so pools are selected on
  train categories only, scored on all validation categories. No category-selection bias and
  the full n, but these are NOT the session-1 pools.

**Pre-declared** (fixed before the first calibration run; nothing was tuned):
- v2 defaults: alpha 0.05, ref_quantile 0.95, floor 1/C, strict-majority per-category
  rule, 20 frequency-matched reference strings per tested string, letter pseudocount 0.5,
  min_ref 20.
- ``N_INSTANCES = 5``. Discovery seeds: 0-19 for f1 (6 partitions), 0-4 for f4 (30 worlds).
- Target: the claim rate, i.e. the share of (partition, seed) runs with at least one claim, is
  at most 5% on null settings.

**Positive control** (``--part positive_control``; ORACLE, power only):
- Each f4 world's planted morphemes of length >= 3, read from hidden world parameters, are
  tested with the same instances and defaults.
- At ``p_shared = 0`` they are never planted, so that row is a null check.
- At ``p_shared = 0.4`` the row measures power when real shared structure exists.

**Usage.** Plain ``.venv/bin/python scripts/calibrate_universal_v2.py`` imports the working
tree. When other agents hold uncommitted edits, run against committed HEAD instead:
1. ``git archive HEAD src data/lexicons | tar -x -C SNAP``;
2. copy the analysis module under test into ``SNAP/src/baleen/analysis/``;
3. run ``PYTHONPATH=SNAP/src .venv/bin/python scripts/calibrate_universal_v2.py``.

Configs are read from this repo; outputs go to this repo. The manifest records which imported
files differ from HEAD.

**Outputs** (``results/universal_v2/``):
- ``calibration.csv``: claim rate with a Wilson 95% CI per (setting, mode, method), plus methods pooled;
- ``runs.csv``: one row per run;
- ``claims.csv``: every claimed string;
- ``manifest.json``.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation (review R2-N5)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

import baleen  # noqa: E402
from baleen.analysis.structure import clopper_pearson_lower, universal_claim_table_v2  # noqa: E402
from baleen.core.registry import FAMILIES  # noqa: E402
from baleen.core.seeding import derive_seed, make_rng  # noqa: E402
from baleen.evaluation.config import ExperimentConfig, LabeledSpec  # noqa: E402
from baleen.evaluation.runner import (  # noqa: E402
    build_split_environments,
    git_state,
    package_versions,
    run_discovery_unit,
)
from baleen.evaluation.selection import diversify_pool  # noqa: E402
from baleen.plugins import load_all  # noqa: E402

REPO = Path(__file__).resolve().parents[1]  # the repo this script lives in, not the imported package
OUT = REPO / "results" / "universal_v2"
D = 2000
TOP_N = 20
N_INSTANCES = 5
ALPHA = 0.05
TARGET = 0.05
METHODS = ("random_uniform", "evolution")
MODES = ("val_unreranked", "val_all", "val_all_trainonly")

# (setting, role, config, variant_index, expected variant label, discovery seeds)
SETTINGS: list[tuple[str, str, str, int, str, int]] = [
    ("f1_strict", "null", "configs/exp01_f1_strict.yaml", 0, "base", 20),
    ("f4_p0", "null", "configs/exp01_f4_latent.yaml", 0, "p_shared=0.0", 5),
    ("f1_fuzzy", "non_null", "configs/exp01_f1_fuzzy.yaml", 0, "base", 20),
    ("f4_p04", "non_null", "configs/exp01_f4_latent.yaml", 2, "p_shared=0.4", 5),
]


def validation_only(cfg: ExperimentConfig) -> ExperimentConfig:
    """The same config with zero test environments (``model_copy`` skips the ``ge=1`` check)."""
    return cfg.model_copy(update={"n_envs": cfg.n_envs.model_copy(update={"test": 0})})


def train_only(method: LabeledSpec) -> LabeledSpec:
    params = dict(method.params)
    params["rerank_frac"] = 0.0
    return method.model_copy(update={"params": params})


def fresh_instances(cfg: ExperimentConfig, variant_index: int, envs) -> dict[str, list]:
    """Independent single-category validation instances, ``N_INSTANCES`` per category."""
    family = FAMILIES.build(cfg.variant_family(variant_index))
    out: dict[str, list] = {}
    for category in envs.split.categories("val"):
        instances = []
        for i in range(N_INSTANCES):
            instances.append(
                family.make_environment(
                    env_id=f"uv2-v{variant_index}-p{envs.partition}-{category}-{i}",
                    split="val",
                    category_ids=[category],
                    instance_seed=derive_seed(cfg.root_seed, "universal_v2_fresh_val", envs.variant_label, envs.partition, category, i),
                    world_seed=envs.world_seed,
                )
            )
        out[category] = instances
    return out


class Scorer:
    """Evaluator-side acceptance of strings on the fresh validation instances (cached)."""

    def __init__(self, instances: dict[str, list]) -> None:
        self.instances = instances
        self.cache: dict[str, dict[str, list[bool]]] = {}

    def _score(self, s: str) -> dict[str, list[bool]]:
        if s not in self.cache:
            per_category: dict[str, list[bool]] = {}
            for category in sorted(self.instances):
                row = []
                for env in self.instances[category]:
                    row.append(env._resolve(category, s) is not None)
                per_category[category] = row
            self.cache[s] = per_category
        return self.cache[s]

    def outcome_fn(self, categories: list[str]):
        def fn(strings: list[str]) -> dict[str, dict[str, list[bool]]]:
            out: dict[str, dict[str, list[bool]]] = {}
            for s in strings:
                full = self._score(s)
                restricted: dict[str, list[bool]] = {}
                for category in categories:
                    restricted[category] = full[category]
                out[s] = restricted
            return out

        return fn


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def evaluate_run(top: list[str], categories: list[str], scorer: Scorer, rng_key: tuple) -> pl.DataFrame:
    fn = scorer.outcome_fn(categories)
    found = fn(top)
    return universal_claim_table_v2(found, outcome_fn=fn, rng=make_rng(*rng_key), alpha=ALPHA)


def claim_possible(table: pl.DataFrame) -> bool:
    """Could ANY tested string be claimed if it were accepted in every observed category?"""
    for n, level, threshold in zip(table["n"].to_list(), table["level"].to_list(), table["threshold"].to_list(), strict=True):
        if threshold is not None and n > 0 and clopper_pearson_lower(n, n, level) > threshold:
            return True
    return False


def run_row(key: dict, table: pl.DataFrame, n_categories: int) -> dict:
    row = dict(key)
    n_universal = int(table["universal"].sum()) if table.height else 0
    row["n_categories"] = n_categories
    row["n_tested"] = table.height
    row["n_universal"] = n_universal
    row["any_universal"] = n_universal > 0
    row["claim_possible"] = claim_possible(table) if table.height else False
    row["floor"] = float(table["floor"][0]) if table.height else math.nan
    thresholds = table["threshold"].drop_nulls()
    row["mean_threshold"] = float(thresholds.mean()) if thresholds.len() else math.nan
    row["best_string"] = table["string"][0] if table.height else None
    row["best_k"] = int(table["k"][0]) if table.height else None
    row["best_n"] = int(table["n"][0]) if table.height else None
    row["best_lower"] = float(table["lower"][0]) if table.height else math.nan
    row["best_threshold"] = table["threshold"][0] if table.height else None
    return row


def calibrate(selected: list[str]) -> tuple[list[dict], list[pl.DataFrame]]:
    runs: list[dict] = []
    claims: list[pl.DataFrame] = []
    for setting, role, config_path, variant_index, expected_label, n_seeds in SETTINGS:
        if setting not in selected:
            continue
        cfg = validation_only(ExperimentConfig.from_yaml(REPO / config_path))
        label = cfg.variant_labels()[variant_index]
        if label != expected_label:
            raise ValueError(f"{setting}: variant {variant_index} is {label!r}, expected {expected_label!r}")
        methods: dict[str, LabeledSpec] = {}
        for method in cfg.discovery.methods:
            methods[method.display] = method
        for partition in range(cfg.partitions):
            envs = build_split_environments(cfg, variant_index, partition)
            if envs.test:
                raise RuntimeError("a test environment was built; this harness is validation-only")
            val_categories = sorted(envs.split.categories("val"))
            scorer = Scorer(fresh_instances(cfg, variant_index, envs))
            for seed in range(n_seeds):
                for method_label in METHODS:
                    for pool_kind in ("session1", "trainonly"):
                        spec = methods[method_label] if pool_kind == "session1" else train_only(methods[method_label])
                        outcome = run_discovery_unit(cfg, envs, spec, D, seed)
                        reranked: set[str] = set()
                        for evaluation in outcome.result.evaluations:
                            if evaluation.phase == "rerank":
                                reranked.add(evaluation.question_id)
                        if pool_kind == "trainonly" and reranked:
                            raise RuntimeError("rerank_frac = 0 still reranked")
                        top = []
                        for entry in diversify_pool(outcome.result.pool, cfg.pool_diversity_radius)[:TOP_N]:
                            top.append(entry.candidate.string)
                        mode_categories: dict[str, list[str]] = {}
                        if pool_kind == "session1":
                            unreranked = []
                            for category in val_categories:
                                if category not in reranked:
                                    unreranked.append(category)
                            mode_categories["val_unreranked"] = unreranked
                            mode_categories["val_all"] = val_categories
                        else:
                            mode_categories["val_all_trainonly"] = val_categories
                        rng_key = (cfg.root_seed, "universal_v2_reference", setting, partition, seed, method_label, pool_kind)
                        for mode, categories in mode_categories.items():
                            table = evaluate_run(top, categories, scorer, rng_key)
                            key = {
                                "setting": setting,
                                "role": role,
                                "mode": mode,
                                "method": method_label,
                                "partition": partition,
                                "seed": seed,
                                "n_rerank_categories": len(reranked),
                                "rerank_categories": ";".join(sorted(reranked)),
                            }
                            runs.append(run_row(key, table, len(categories)))
                            claimed = table.filter(pl.col("universal"))
                            if claimed.height:
                                claims.append(claimed.with_columns(
                                    pl.lit(setting).alias("setting"),
                                    pl.lit(role).alias("role"),
                                    pl.lit(mode).alias("mode"),
                                    pl.lit(method_label).alias("method"),
                                    pl.lit(partition).alias("partition"),
                                    pl.lit(seed).alias("seed"),
                                ))
            print(f"{setting} partition {partition} done", file=sys.stderr, flush=True)
    return runs, claims


def summarize(runs: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for setting, role, _path, _variant, _label, _seeds in SETTINGS:
        for mode in MODES:
            subset_all = runs.filter((pl.col("setting") == setting) & (pl.col("mode") == mode))
            if subset_all.height == 0:
                continue
            for method in (*METHODS, "pooled"):
                subset = subset_all if method == "pooled" else subset_all.filter(pl.col("method") == method)
                n = subset.height
                k = int(subset["any_universal"].sum())
                lo, hi = wilson(k, n)
                partitions_with_claim = subset.filter(pl.col("any_universal"))["partition"].n_unique()
                row = {
                    "setting": setting,
                    "role": role,
                    "mode": mode,
                    "method": method,
                    "n_runs": n,
                    "n_runs_with_claim": k,
                    "claim_rate": k / n if n else math.nan,
                    "wilson_lo": lo,
                    "wilson_hi": hi,
                    "n_partitions": subset["partition"].n_unique(),
                    "n_partitions_with_claim": partitions_with_claim,
                    "n_claimed_strings": int(subset["n_universal"].sum()),
                    "mean_n_categories": float(subset["n_categories"].mean()),
                    "share_runs_claim_possible": float(subset["claim_possible"].mean()),
                    "target": TARGET if role == "null" else None,
                    "meets_target": (k / n <= TARGET) if role == "null" and n else None,
                    "wilson_hi_below_target": (hi <= TARGET) if role == "null" and n else None,
                }
                rows.append(row)
    return pl.DataFrame(rows)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def imported_source() -> dict:
    """Which ``baleen`` source actually ran, and how it differs from HEAD (read-only git).

    Other agents may hold uncommitted edits in the working tree, so the calibration can be run
    against a snapshot of committed HEAD (``git archive HEAD src``) on ``PYTHONPATH``.
    """
    package_dir = Path(baleen.__file__).resolve().parent
    tree = hashlib.sha256()
    differs: list[str] = []
    for path in sorted(package_dir.rglob("*.py")):
        rel = "src/baleen/" + path.relative_to(package_dir).as_posix()
        data = path.read_bytes()
        tree.update(rel.encode("utf-8"))
        tree.update(data)
        completed = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{rel}"], capture_output=True, check=False)
        if completed.returncode != 0:
            differs.append(rel + " (not in HEAD)")
        elif completed.stdout != data:
            differs.append(rel)
    return {"package_dir": str(package_dir), "tree_sha256": tree.hexdigest(), "differs_from_HEAD": differs}


POSITIVE_SETTINGS = [("f4_p0", 0, "p_shared=0.0"), ("f4_p04", 2, "p_shared=0.4")]
POSITIVE_MIN_LEN = 3


def positive_control() -> pl.DataFrame:
    """ORACLE power check: are the planted f4 morphemes themselves claimed?

    The tested set of each world is its planted morphemes of length >= 3, read from the hidden
    world parameters (``_hidden_spec()["world"]["morphemes"]``). This is an evaluator-side
    upper reference that no agent could use; it never feeds discovery. They are scored on the
    same fresh per-category validation instances, with the same v2 defaults (the
    frequency-matched reference is built from the morphemes' own letters). At ``p_shared = 0``
    the morphemes are drawn but never planted, so this is also a null check.
    """
    cfg = validation_only(ExperimentConfig.from_yaml(REPO / "configs/exp01_f4_latent.yaml"))
    rows = []
    for setting, variant_index, expected_label in POSITIVE_SETTINGS:
        if cfg.variant_labels()[variant_index] != expected_label:
            raise ValueError(f"{setting}: unexpected variant label {cfg.variant_labels()[variant_index]!r}")
        for partition in range(cfg.partitions):
            envs = build_split_environments(cfg, variant_index, partition)
            if envs.test:
                raise RuntimeError("a test environment was built; this harness is validation-only")
            instances = fresh_instances(cfg, variant_index, envs)
            scorer = Scorer(instances)
            first = instances[sorted(instances)[0]][0]
            morphemes = []
            for m in first._hidden_spec()["world"]["morphemes"]:
                if len(m) >= POSITIVE_MIN_LEN and m not in morphemes:
                    morphemes.append(m)
            categories = sorted(envs.split.categories("val"))
            rng_key = (cfg.root_seed, "universal_v2_positive_reference", setting, partition)
            table = evaluate_run(morphemes, categories, scorer, rng_key)
            key = {"setting": setting, "mode": "oracle_morphemes_val_all", "method": "oracle_morphemes", "partition": partition, "seed": 0}
            row = run_row(key, table, len(categories))
            row["morphemes"] = ";".join(sorted(morphemes))
            row["claimed"] = ";".join(table.filter(pl.col("universal"))["string"].to_list())
            rows.append(row)
        print(f"positive control {setting} done", file=sys.stderr, flush=True)
    return pl.DataFrame(rows)


def write_positive_control(state, source: dict) -> None:
    runs = positive_control()
    OUT.mkdir(parents=True, exist_ok=True)
    runs.write_csv(OUT / "positive_control_runs.csv", float_precision=6)
    rows = []
    for setting, _variant, _label in POSITIVE_SETTINGS:
        subset = runs.filter(pl.col("setting") == setting)
        n = subset.height
        k = int(subset["any_universal"].sum())
        lo, hi = wilson(k, n)
        rows.append({
            "setting": setting,
            "tested_set": f"planted morphemes, length >= {POSITIVE_MIN_LEN} (oracle)",
            "n_worlds": n,
            "n_worlds_with_claim": k,
            "claim_rate": k / n if n else math.nan,
            "wilson_lo": lo,
            "wilson_hi": hi,
            "mean_n_tested": float(subset["n_tested"].mean()),
            "n_claimed_strings": int(subset["n_universal"].sum()),
            "share_worlds_claim_possible": float(subset["claim_possible"].mean()),
        })
    summary = pl.DataFrame(rows)
    summary.write_csv(OUT / "positive_control.csv", float_precision=6)
    manifest = {
        "script": "scripts/calibrate_universal_v2.py --part positive_control",
        "git_sha": state.sha,
        "dirty": state.dirty,
        "dirty_paths": state.dirty_paths,
        "imported_source": source,
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "validation_only": True,
        "test_environments_built": 0,
        "oracle": "tested strings are hidden planted morphemes (evaluator-side power reference only)",
        "n_instances_per_category": N_INSTANCES,
        "criterion": "universal_claim_table_v2 defaults (as in manifest.json)",
        "tuning": "none: designed before it was run; criterion parameters unchanged",
    }
    (OUT / "positive_control.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with pl.Config(tbl_width_chars=220):
        print(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    all_settings = []
    for entry in SETTINGS:
        all_settings.append(entry[0])
    parser.add_argument("--part", choices=["calibration", "positive_control"], default="calibration")
    parser.add_argument("--settings", nargs="*", default=all_settings)
    args = parser.parse_args()
    load_all()
    state = git_state(REPO)  # recorded when the run STARTS
    source = imported_source()
    if args.part == "positive_control":
        write_positive_control(state, source)
        return
    runs, claims = calibrate(args.settings)
    OUT.mkdir(parents=True, exist_ok=True)
    runs_df = pl.DataFrame(runs)
    runs_df.write_csv(OUT / "runs.csv")
    if claims:
        pl.concat(claims, how="diagonal_relaxed").write_csv(OUT / "claims.csv")
    else:
        pl.DataFrame({"setting": [], "mode": [], "string": []}, schema={"setting": pl.String, "mode": pl.String, "string": pl.String}).write_csv(OUT / "claims.csv")
    summary = summarize(runs_df)
    summary.write_csv(OUT / "calibration.csv", float_precision=6)
    settings_meta = []
    for setting, role, config_path, variant_index, label, n_seeds in SETTINGS:
        if setting in args.settings:
            settings_meta.append({"setting": setting, "role": role, "config": config_path, "variant_index": variant_index, "variant_label": label, "discovery_seeds": list(range(n_seeds))})
    manifest = {
        "script": "scripts/calibrate_universal_v2.py",
        "git_sha": state.sha,
        "dirty": state.dirty,
        "dirty_paths": state.dirty_paths,
        "imported_source": source,
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "packages": package_versions(),
        "validation_only": True,
        "test_environments_built": 0,
        "D": D,
        "top_n": TOP_N,
        "n_instances_per_category": N_INSTANCES,
        "instances": "one single-category environment per (validation category, instance)",
        "methods": list(METHODS),
        "modes": list(MODES),
        "criterion": {
            "function": "baleen.analysis.structure.universal_claim_table_v2",
            "alpha": ALPHA,
            "ref_quantile": 0.95,
            "min_ref": 20,
            "floor": "1 / n_categories",
            "per_category_rule": "strict majority of observed instances (share > 0.5)",
            "reference": "frequency-matched, 20 length-matched strings per tested string, letter pseudocount 0.5",
            "multiplicity": "Bonferroni over tested strings (alpha / m)",
        },
        "target": f"claim rate <= {TARGET} on null settings",
        "tuning": "none: every parameter above was fixed before the first calibration run",
        "settings": settings_meta,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with pl.Config(tbl_rows=60, tbl_width_chars=220):
        print(summary.select(["setting", "role", "mode", "method", "n_runs", "n_runs_with_claim", "claim_rate", "wilson_lo", "wilson_hi", "n_partitions_with_claim", "mean_n_categories", "share_runs_claim_possible"]))


if __name__ == "__main__":
    main()
