"""Leave-one-out bigram reference for universal criterion v2 at large C (Agent B5).

Repeats B4's v3 ORACLE design (``scripts/universal_v3_reference.py``, left unchanged) with NEW
seeds, scoring every tested set against four generated references of
``universal_claim_table_v2``:
- ``unigram``: the v2 default (``frequency_matched_reference``);
- ``bigram``: ``bigram_matched_reference`` (fitted on all tested strings, B4);
- ``bigram_loo``: ``bigram_loo_reference``: each tested string's reference is drawn from the
  bigram model (same smoothing: ``pseudocount 0.5``, ``prior_strength 1``) fitted on the OTHER
  tested strings only, so it cannot copy itself;
- ``bigram_lofo``: leave-one-FAMILY-out, also excluding tested strings within edit distance
  ``LOFO_RADIUS`` (2) of it, so a morpheme shared by several tested strings cannot leak.
- ``bigram_lolo`` (POST-HOC, added after the first run's results, same seeds, paired): also
  excludes every tested string of the same length, because the v2 threshold pools all
  same-length draws and LOO/LOFO draws of OTHER same-length strings still copy a tested string.
  The four pre-declared references are byte-identical with and without it.

Dev data and synthetic worlds only. **No test-split environment is ever built** (``n_envs.test
= 0``), the sealed confirmatory pool (``data/lexicons/v2_pools.json``) is never read, and no
session-1 seed is used.

**Scoring pools** (as in the v2 power script).
- f4: worlds with 114 categories, split 28 train / 6 val / 80 untouched scoring categories.
- natural: f1_strict on ``lexicon: v2, category_pool: dev`` with the DEV-only pseudo-pool
  ``results/pilot_v2/pools/size_matched_r0.json``. Train/val come from its ``dev`` key; scoring
  categories come from its ``confirmatory`` key (DEV categories no train/val step touches).
- The first C categories of a seeded permutation are scored (nested C). Scoring members within
  edit distance 1 of a train/val member are excluded. ``N_INSTANCES`` fresh single-category
  instances per category, seeded by (group, partition, category, i) only, so the f4 doses are
  paired.

**Settings.**
- ORACLE positive (evaluator-side power reference only): redesigned f4 (``dose_mode: replace,
  match_lengths: true``) at p_shared 0.4. The tested set is the hidden planted morphemes of
  length >= 3 (m = 5: a seeded choice of 5; m = 20: all of them plus ``freq_weighted`` fillers
  of length 3-4). Detection = at least one MORPHEME claimed.
- Nulls (false claim = any tested string claimed): redesigned f4 at p_shared 0 (same morpheme
  strings, never planted); session-1 f4 options (insert, unmatched) at p_shared 0; f1_strict
  with m ``freq_weighted`` strings of length 3-4.
- C in ``C_VALUES``, m in ``M_VALUES``, both references; ``R`` replicates per group.
- Plug-in extrapolation (``oracle_extrapolation.csv``): each tested string's rate and threshold
  at C = 80 are plugged into ``universal_v2_power`` for C in ``EXTRAPOLATE_C``;
  P(at least one claim) = 1 - prod(1 - power_s), independence across strings assumed.
- Diagnostics (pre-declared): ``ref_share_tested`` = share of reference draws that equal a
  tested string; ``ref_share_self`` = share of each string's own draws that equal it.

**Pre-declared** (fixed before the first run): every constant below. Targets: null false-claim
rate <= 0.05, detection >= 0.80.

**Usage.** ``.venv/bin/python scripts/universal_v4_reference.py --workers 4``
Outputs in ``results/universal_v4_reference/``: ``oracle_runs.csv``, ``oracle_summary.csv``,
``oracle_extrapolation.csv``, ``manifest.json``.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

from baleen.analysis.structure import (  # noqa: E402
    LOFO_RADIUS,
    bigram_lofo_reference,
    bigram_lolo_reference,
    bigram_loo_reference,
    bigram_matched_reference,
    clopper_pearson_lower,
    frequency_matched_reference,
    universal_claim_table_v2,
    universal_v2_power,
)
from baleen.core.registry import FAMILIES  # noqa: E402
from baleen.core.seeding import derive_seed, make_rng  # noqa: E402
from baleen.data.splits import pooled_category_split  # noqa: E402
from baleen.evaluation.config import ExperimentConfig  # noqa: E402
from baleen.evaluation.runner import build_split_environments, git_state, package_versions, seed_key  # noqa: E402
from baleen.generators.random import FreqWeightedGenerator  # noqa: E402
from baleen.plugins import load_all  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "universal_v4_reference"
NAT_POOLS = "results/pilot_v2/pools/size_matched_r0.json"  # DEV-only pseudo-pools

# --- pre-declared constants (fixed before the first run) ---------------------------------
F4_ROOT = 3316624  # digits of sqrt(11); fixed before the first run, unused by sessions 1-v3
F4_TEST = 3316625
NAT_ROOT = 3605551  # digits of sqrt(13)
NAT_TEST = 3605552
SEED = 4123105  # digits of sqrt(17)
F4_N_CATEGORIES = 114
F4_SPLIT = (28, 6, 80)
C_VALUES = (20, 40, 80)
C_MAX = 80
M_VALUES = (5, 20)
PREDECLARED_REFERENCES = ("unigram", "bigram", "bigram_loo", "bigram_lofo")
POST_HOC_REFERENCES = ("bigram_lolo",)  # added after the first run (see the docstring)
REFERENCES = PREDECLARED_REFERENCES + POST_HOC_REFERENCES
N_INSTANCES = 5
ALPHA = 0.05
TARGET_NULL = 0.05
TARGET_DETECTION = 0.80
MIN_MORPHEME_LEN = 3
FILLER_LEN = (3, 4)
R = 60
EXTRAPOLATE_C = (80, 120, 160, 225)
SAMPLERS = {
    "unigram": frequency_matched_reference,
    "bigram": bigram_matched_reference,
    "bigram_loo": bigram_loo_reference,
    "bigram_lofo": bigram_lofo_reference,
    "bigram_lolo": bigram_lolo_reference,
}
PER_STRING = 20  # the v2 default

F4_GROUPS = {
    "f4r": {"dose_mode": "replace", "match_lengths": True, "n_categories": F4_N_CATEGORIES},
    "f4v1": {"n_categories": F4_N_CATEGORIES},
}
# (setting, group, variant index or natural family, role)
SETTINGS = (
    ("f4r_p04", "f4r", 1, "positive"),
    ("f4r_p0", "f4r", 0, "null"),
    ("f4v1_p0", "f4v1", 0, "null"),
    ("nat_f1_strict", "nat", "f1_strict", "null"),
)
GROUPS = ("f4r", "f4v1", "nat")


# --- configs (no discovery is run; the schema needs one method) ------------------------------

_DISCOVERY = {"methods": [{"name": "random_search", "label": "unused"}], "budgets": [0], "seeds": 1}


def _no_test(cfg: ExperimentConfig) -> ExperimentConfig:
    """The same config with zero test environments (``model_copy`` skips the ``ge=1`` check)."""
    return cfg.model_copy(update={"n_envs": cfg.n_envs.model_copy(update={"test": 0})})


def f4_config(group: str) -> ExperimentConfig:
    total = F4_N_CATEGORIES
    cfg = ExperimentConfig(
        name=f"uv4_reference_{group}",
        root_seed=F4_ROOT,
        test_seed=F4_TEST,
        family={"name": "f4_latent", "params": dict(F4_GROUPS[group])},
        family_grid=[{"p_shared": 0.0}, {"p_shared": 0.4}],
        seed_scope="partition",
        partitions=R,
        n_envs={"train": 10, "val": 5, "test": 1},
        split_fractions=(F4_SPLIT[0] / total, F4_SPLIT[1] / total, F4_SPLIT[2] / total),
        near_duplicate_against=["train", "val"],
        discovery=_DISCOVERY,
        regime="static",
        K=[5, 20],
        pool_diversity_radius=1,
    )
    return _no_test(cfg)


def nat_config(family: str) -> ExperimentConfig:
    cfg = ExperimentConfig(
        name=f"uv4_reference_nat_{family}",
        root_seed=NAT_ROOT,
        test_seed=NAT_TEST,
        family={"name": family, "params": {"lexicon": "v2", "category_pool": "dev", "salt_question_ids": True}},
        partitions=R,
        n_envs={"train": 10, "val": 5, "test": 1},
        split_mode="pooled",
        category_pools=str(REPO / NAT_POOLS),
        test_categories_per_partition=1,  # required by the schema; no test environment is built
        near_duplicate_against=["train", "val"],
        discovery=_DISCOVERY,
        regime="static",
        K=[5, 20],
        pool_diversity_radius=1,
    )
    return _no_test(cfg)


# --- scoring pools and instances ------------------------------------------------------------


@dataclass
class ScoringPool:
    group: str
    partition: int
    categories: list[str]  # ordered; the first C are scored
    exclusions: frozenset[str]
    world_seed: int


def _union(dropped: dict[str, list[str]]) -> frozenset[str]:
    out: set[str] = set()
    for members in dropped.values():
        for member in members:
            out.add(member)
    return frozenset(out)


def _ordered(group: str, partition: int, pool: list[str]) -> list[str]:
    order = make_rng(SEED, "category_order", group, partition).permutation(len(pool))
    out = []
    for index in order[:C_MAX]:
        out.append(pool[int(index)])
    return out


def f4_scoring_pool(envs, group: str) -> ScoringPool:
    counts = []
    for split_name in ("train", "val", "test"):
        counts.append(len(envs.split.categories(split_name)))
    if tuple(counts) != F4_SPLIT:
        raise RuntimeError(f"{group} partition {envs.partition}: split {counts}, expected {F4_SPLIT}")
    pool = sorted(envs.split.categories("test"))
    return ScoringPool(group, envs.partition, _ordered(group, envs.partition, pool), _union(envs.split.dropped_test_members), envs.world_seed)


def nat_scoring_pool(cfg: ExperimentConfig, envs, group: str) -> ScoringPool:
    """The pseudo-pool's ``confirmatory`` DEV categories, near-duplicates against train/val removed."""
    universe = FAMILIES.build(cfg.variant_family(0)).universe(envs.world_seed)
    pools = json.loads((REPO / NAT_POOLS).read_text())
    dev: dict[str, frozenset[str]] = {}
    for cid in pools["dev"]:
        if cid in universe:
            dev[cid] = universe[cid]
    scoring: dict[str, frozenset[str]] = {}
    for cid in pools["confirmatory"]:
        if cid in universe:
            scoring[cid] = universe[cid]
    fractions = cfg.split_fractions
    split = pooled_category_split(
        dev,
        scoring,
        partition=0,
        test_per_partition=len(scoring),
        train_val_fractions=(fractions[0], fractions[1]),
        seed=derive_seed(cfg.root_seed, "split", seed_key(cfg, cfg.variant_labels()[0]), envs.partition),  # as the runner
        slice_seed=derive_seed(SEED, "nat_scoring_slice"),
        against=tuple(cfg.near_duplicate_against),
    )
    for split_name in ("train", "val"):
        if sorted(split.categories(split_name)) != sorted(envs.split.categories(split_name)):
            raise RuntimeError(f"natural partition {envs.partition}: train/val split differs from the runner's")
    for cid in scoring:
        if cid in dev:
            raise RuntimeError(f"scoring category {cid} is also a dev category")
    return ScoringPool(group, envs.partition, _ordered(group, envs.partition, sorted(scoring)), _union(split.dropped_test_members), envs.world_seed)


class Scorer:
    """Evaluator-side acceptance on fresh single-category instances of the scoring pool (cached)."""

    def __init__(self, family, pool: ScoringPool) -> None:
        self.pool = pool
        self.instances: dict[str, list[tuple[object, str]]] = {}
        for category in pool.categories:
            row = []
            for i in range(N_INSTANCES):
                env = family.make_environment(
                    env_id=f"uv4-{pool.group}-p{pool.partition}-{category}-{i}",
                    split="val",
                    category_ids=[category],
                    instance_seed=derive_seed(SEED, "instance", pool.group, pool.partition, category, i),
                    world_seed=pool.world_seed,
                    exclude_members=pool.exclusions,
                )
                row.append((env, env.contexts()[0].question_id))
            self.instances[category] = row
        self.cache: dict[str, dict[str, list[bool]]] = {}

    def _score(self, s: str) -> dict[str, list[bool]]:
        if s not in self.cache:
            per_category: dict[str, list[bool]] = {}
            for category in self.pool.categories:
                outcomes = []
                for env, question_id in self.instances[category]:
                    outcomes.append(env._resolve(question_id, s) is not None)
                per_category[category] = outcomes
            self.cache[s] = per_category
        return self.cache[s]

    def outcome_fn(self, n_categories: int):
        categories = self.pool.categories[:n_categories]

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


# --- tested sets ----------------------------------------------------------------------------


def fillers(n: int, exclude: set[str], rng) -> list[str]:
    """``n`` distinct ``freq_weighted`` strings of length 3-4 that are not in ``exclude``."""
    generator = FreqWeightedGenerator(min_len=FILLER_LEN[0], max_len=FILLER_LEN[1])
    out: list[str] = []
    seen = set(exclude)
    while len(out) < n:
        for candidate in generator.propose(n, rng):
            if len(out) < n and candidate.string not in seen:
                seen.add(candidate.string)
                out.append(candidate.string)
    return out


def oracle_tested_set(morphemes: list[str], m: int, rng) -> tuple[list[str], list[str]]:
    """``(tested, tested_morphemes)``: up to m morphemes (seeded choice) plus fillers to size m."""
    distinct = []
    for morpheme in sorted(morphemes):
        if len(morpheme) >= MIN_MORPHEME_LEN and morpheme not in distinct:
            distinct.append(morpheme)
    if len(distinct) > m:
        picks = rng.choice(len(distinct), size=m, replace=False)
        chosen = []
        for index in sorted(picks.tolist()):
            chosen.append(distinct[int(index)])
    else:
        chosen = list(distinct)
    tested = list(chosen)
    for filler in fillers(m - len(chosen), set(distinct), rng):
        tested.append(filler)
    return tested, chosen


# --- one evaluation --------------------------------------------------------------------------


def claim_possible(table: pl.DataFrame) -> bool:
    for n, level, threshold in zip(table["n"].to_list(), table["level"].to_list(), table["threshold"].to_list(), strict=True):
        if threshold is not None and n > 0 and clopper_pearson_lower(n, n, level) > threshold:
            return True
    return False


def table_row(key: dict, table: pl.DataFrame, focus: list[str]) -> dict:
    """Summary of one claim table; ``focus`` = the strings whose claims count as detections."""
    row = dict(key)
    claimed = table.filter(pl.col("universal"))["string"].to_list()
    focus_set = set(focus)
    focus_claims = []
    other_claims = []
    for s in claimed:
        if s in focus_set:
            focus_claims.append(s)
        else:
            other_claims.append(s)
    thresholds = table["threshold"].drop_nulls()
    focus_rates = []
    other_rates = []
    for s, rate in zip(table["string"].to_list(), table["rate"].to_list(), strict=True):
        if rate is None:
            continue
        if s in focus_set:
            focus_rates.append(rate)
        else:
            other_rates.append(rate)
    row["n_tested"] = table.height
    row["n_focus"] = len(focus)
    row["n_claims"] = len(claimed)
    row["any_claim"] = len(claimed) > 0
    row["n_focus_claims"] = len(focus_claims)
    row["detected"] = len(focus_claims) > 0
    row["n_other_claims"] = len(other_claims)
    row["claim_possible"] = claim_possible(table) if table.height else False
    row["mean_threshold"] = float(thresholds.mean()) if thresholds.len() else math.nan
    row["mean_focus_rate"] = sum(focus_rates) / len(focus_rates) if focus_rates else math.nan
    row["mean_other_rate"] = sum(other_rates) / len(other_rates) if other_rates else math.nan
    row["claimed"] = ";".join(sorted(claimed))
    return row


def extrapolation_rows(key: dict, table: pl.DataFrame, focus: list[str]) -> list[dict]:
    """Plug-in P(>= 1 claim) at larger C, from the C = C_MAX rates and thresholds (held fixed)."""
    level = float(table["level"][0]) if table.height else ALPHA
    focus_set = set(focus)
    rows = []
    for c_target in EXTRAPOLATE_C:
        miss_focus = 1.0
        miss_any = 1.0
        for s, rate, threshold in zip(table["string"].to_list(), table["rate"].to_list(), table["threshold"].to_list(), strict=True):
            if rate is None or threshold is None:
                continue
            power = universal_v2_power(float(rate), c_target, float(threshold), level)
            miss_any *= 1.0 - power
            if s in focus_set:
                miss_focus *= 1.0 - power
        row = dict(key)
        row["C_target"] = c_target
        row["p_detect_plugin"] = 1.0 - miss_focus
        row["p_any_claim_plugin"] = 1.0 - miss_any
        rows.append(row)
    return rows


def task(args: tuple[str, int]) -> tuple[list[dict], list[dict]]:
    group, partition = args
    load_all()
    runs: list[dict] = []
    extrap: list[dict] = []
    for setting, setting_group, variant, role in SETTINGS:
        if setting_group != group:
            continue
        if group == "nat":
            cfg = nat_config(str(variant))
            variant_index = 0
        else:
            cfg = f4_config(group)
            variant_index = int(variant)
        envs = build_split_environments(cfg, variant_index, partition)
        if envs.test:
            raise RuntimeError("a test environment was built")
        pool = nat_scoring_pool(cfg, envs, group) if group == "nat" else f4_scoring_pool(envs, group)
        scorer = Scorer(FAMILIES.build(cfg.variant_family(variant_index)), pool)
        morphemes: list[str] = []
        if group != "nat":
            first_env = scorer.instances[pool.categories[0]][0][0]
            morphemes = list(first_env._hidden_spec()["world"]["morphemes"])  # ORACLE (evaluator only)
        for m in M_VALUES:
            pick_rng = make_rng(SEED, "tested_set", group, partition, m)
            if group == "nat":
                tested = fillers(m, set(), pick_rng)
                focus: list[str] = []
            else:
                tested, focus = oracle_tested_set(morphemes, m, pick_rng)
            tested_set = set(tested)
            for reference in REFERENCES:
                rng_key = (SEED, "reference", reference, group, partition, m)
                draws = SAMPLERS[reference](sorted(tested), make_rng(*rng_key))  # same draws as inside the table
                verbatim = 0
                for s in draws:
                    if s in tested_set:
                        verbatim += 1
                self_copies = 0
                ordered = sorted(tested)
                for index, s in enumerate(draws):
                    if s == ordered[index // PER_STRING]:
                        self_copies += 1
                for c in C_VALUES:
                    fn = scorer.outcome_fn(c)
                    table = universal_claim_table_v2(fn(tested), outcome_fn=fn, rng=make_rng(*rng_key), alpha=ALPHA, reference_model=reference)
                    key = {"setting": setting, "group": group, "role": role, "reference": reference, "partition": partition, "C": c, "m": m}
                    row = table_row(key, table, focus)
                    row["ref_share_tested"] = verbatim / len(draws) if draws else math.nan
                    row["ref_share_self"] = self_copies / len(draws) if draws else math.nan
                    row["morphemes"] = ";".join(sorted(morphemes))
                    row["tested"] = ";".join(tested)
                    runs.append(row)
                    if c == C_MAX:
                        extrap.extend(extrapolation_rows({"setting": setting, "role": role, "reference": reference, "partition": partition, "m": m}, table, focus))
    print(f"{group} partition {partition} done", file=sys.stderr, flush=True)
    return runs, extrap


# --- summaries ----------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def summarize(runs: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for setting, _group, _variant, role in SETTINGS:
        for reference in REFERENCES:
            for c in C_VALUES:
                for m in M_VALUES:
                    subset = runs.filter(
                        (pl.col("setting") == setting) & (pl.col("reference") == reference) & (pl.col("C") == c) & (pl.col("m") == m)
                    )
                    n = subset.height
                    if n == 0:
                        continue
                    outcome = "detected" if role == "positive" else "any_claim"
                    k = int(subset[outcome].sum())
                    lo, hi = wilson(k, n)
                    focus_rates = subset["mean_focus_rate"].drop_nans()
                    rows.append({
                        "setting": setting,
                        "role": role,
                        "reference": reference,
                        "C": c,
                        "m": m,
                        "outcome": outcome,
                        "n_replicates": n,
                        "k": k,
                        "rate": k / n,
                        "wilson_lo": lo,
                        "wilson_hi": hi,
                        "n_other_claims_total": int(subset["n_other_claims"].sum()),
                        "share_claim_possible": float(subset["claim_possible"].mean()),
                        "mean_threshold": float(subset["mean_threshold"].mean()),
                        "mean_focus_rate": float(focus_rates.mean()) if focus_rates.len() else math.nan,
                        "mean_ref_share_tested": float(subset["ref_share_tested"].mean()),
                        "mean_ref_share_self": float(subset["ref_share_self"].mean()),
                        "target": TARGET_DETECTION if role == "positive" else TARGET_NULL,
                        "meets_target": (k / n >= TARGET_DETECTION) if role == "positive" else (k / n <= TARGET_NULL),
                    })
    return pl.DataFrame(rows)


def summarize_extrapolation(extrap: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for setting, _group, _variant, role in SETTINGS:
        for reference in REFERENCES:
            for m in M_VALUES:
                for c_target in EXTRAPOLATE_C:
                    subset = extrap.filter(
                        (pl.col("setting") == setting) & (pl.col("reference") == reference) & (pl.col("m") == m) & (pl.col("C_target") == c_target)
                    )
                    if subset.height == 0:
                        continue
                    rows.append({
                        "setting": setting,
                        "role": role,
                        "reference": reference,
                        "m": m,
                        "C_target": c_target,
                        "n_replicates": subset.height,
                        "mean_p_detect_plugin": float(subset["p_detect_plugin"].mean()) if role == "positive" else None,
                        "mean_p_any_claim_plugin": float(subset["p_any_claim_plugin"].mean()),
                        "basis": f"plug-in from C = {C_MAX} rates and thresholds (extrapolation, not simulated)",
                    })
    return pl.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers > 4:
        raise SystemExit("at most 4 workers (shared machine)")
    load_all()
    state = git_state(REPO)  # recorded when the run STARTS
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[str, int]] = []
    for group in GROUPS:
        for partition in range(R):
            tasks.append((group, partition))
    runs: list[dict] = []
    extrap: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for task_runs, task_extrap in executor.map(task, tasks):
            runs.extend(task_runs)
            extrap.extend(task_extrap)
    runs_df = pl.DataFrame(runs).sort(["setting", "reference", "partition", "m", "C"])
    runs_df.write_csv(OUT / "oracle_runs.csv", float_precision=6)
    summary = summarize(runs_df)
    summary.write_csv(OUT / "oracle_summary.csv", float_precision=6)
    extrap_summary = summarize_extrapolation(pl.DataFrame(extrap))
    extrap_summary.write_csv(OUT / "oracle_extrapolation.csv", float_precision=6)
    seconds = time.time() - start
    manifest = {
        "script": "scripts/universal_v4_reference.py",
        "git_sha": state.sha,
        "dirty": state.dirty,
        "dirty_paths": state.dirty_paths,
        "script_sha256": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        "structure_py_sha256": hashlib.sha256((REPO / "src" / "baleen" / "analysis" / "structure.py").read_bytes()).hexdigest(),
        "packages": package_versions(),
        "test_environments_built": 0,
        "sealed_confirmatory_pool_read": False,
        "seeds": {"F4_ROOT": F4_ROOT, "F4_TEST": F4_TEST, "NAT_ROOT": NAT_ROOT, "NAT_TEST": NAT_TEST, "SEED": SEED},
        "natural_pools": NAT_POOLS,
        "f4": {"n_categories": F4_N_CATEGORIES, "split_train_val_scoring": list(F4_SPLIT), "groups": F4_GROUPS},
        "C_values": list(C_VALUES),
        "m_values": list(M_VALUES),
        "references": {
            "unigram": "frequency_matched_reference (v2 default)",
            "bigram": "bigram_matched_reference (pseudocount 0.5, prior_strength 1.0)",
            "bigram_loo": "bigram_loo_reference: fitted on the other tested strings (pseudocount 0.5, prior_strength 1.0)",
            "bigram_lofo": f"bigram_loo_reference with family_radius {LOFO_RADIUS} (leave-one-family-out)",
            "bigram_lolo": f"bigram_loo_reference with family_radius {LOFO_RADIUS} and leave_length_out (POST-HOC)",
        },
        "predeclared_references": list(PREDECLARED_REFERENCES),
        "post_hoc_references": list(POST_HOC_REFERENCES),
        "n_instances_per_category": N_INSTANCES,
        "R": R,
        "oracle": "positive tested strings are hidden planted morphemes (evaluator-side power reference only)",
        "targets": {"null_false_claim_rate_max": TARGET_NULL, "oracle_detection_min": TARGET_DETECTION},
        "tuning": "none: every constant was fixed before the first run",
        "workers": args.workers,
        "runtime_seconds": round(seconds, 1),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    with pl.Config(tbl_rows=160, tbl_width_chars=220):
        print(summary.select(["setting", "reference", "C", "m", "k", "n_replicates", "rate", "wilson_lo", "wilson_hi", "mean_threshold", "mean_ref_share_self"]))
    print(f"runtime {seconds:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
