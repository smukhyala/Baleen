"""Power of universal-string criterion v2 on DEDICATED, UNTOUCHED scoring categories (Agent B4).

Dev data and synthetic worlds only. **No test-split environment is ever built** (``n_envs.test
= 0``), the sealed confirmatory pool (``data/lexicons/v2_pools.json``) is never read, and no
session-1 seed is used. New seeds: ``F4_ROOT``/``F4_TEST``, ``NAT_ROOT``/``NAT_TEST``,
``POWER_SEED``.

**Scoring pools ("untouched" = no train/val/rerank step ever saw them).**
- f4 (synthetic): worlds with ``n_categories = 114``, split by ``component_category_split`` into
  28 train / 6 val / 80 scoring categories (``split_fractions`` 28/114, 6/114, 80/114).
  Discovery sees only train/val. The 80 "test"-split categories are the scoring pool, but no
  test environment is built.
- natural (f1_strict / f1_fuzzy, ``lexicon: v2, category_pool: dev``): ``split_mode: pooled``
  with the DEV-only pilot pseudo-pool ``results/pilot_v2/pools/size_matched_r0.json``. Train/val
  come from its ``dev`` key (115); the scoring pool is its ``confirmatory`` key (96 DEV
  categories that no train/val step touches; size-matched to the sealed pool's sizes).
- Scoring categories per (group, partition): a seeded permutation of the pool; the first C are
  used, so C in ``C_VALUES`` is NESTED within a replicate.
- Near-duplicate exclusion: scoring members within edit distance 1 of any train/val member are
  removed, exactly as for test environments (``near_duplicate_against: [train, val]``).
- Fresh instances: ``N_INSTANCES`` single-category environments per scoring category, with
  ``instance_seed = derive_seed(POWER_SEED, "instance", group, partition, category, i)``. The
  seed does not depend on the dose (f4) or the matcher family (natural), so p_shared = 0 / 0.4
  and f1_strict / f1_fuzzy are paired (common random numbers).

**Criterion.** ``universal_claim_table_v2`` with its defaults (alpha 0.05, frequency-matched
reference, threshold max(q95, 1/C), one-sided Clopper-Pearson at alpha/m). The reference rng is
keyed by (group, partition, m, part), not by C or dose, so the reference strings are identical
across C (restricted to the first C categories) and paired across doses.

**Part 1, ORACLE positive control** (``--part oracle``; evaluator-side power reference only).
- Tested set from the hidden world (``_hidden_spec()["world"]["morphemes"]``, length >= 3).
  m = 5: five morphemes chosen by a seeded rng (all of them, plus fillers, if fewer than 5).
  m = 20: every morpheme plus fillers up to 20. Fillers: ``freq_weighted`` strings of length 3-4
  (distinct, not morphemes). The hidden morphemes never feed discovery.
- Settings: redesigned f4 (``dose_mode: replace, match_lengths: true``) at p_shared 0.4
  (positive) and 0 (null; same morpheme strings, never planted); session-1 f4 options (insert,
  unmatched) for comparison; a natural-language null: f1_strict with m ``freq_weighted``
  strings of length 3-4.
- Detection (positive settings) = at least one MORPHEME claimed. False claim (null settings) =
  any tested string claimed.
- Plug-in extrapolation to larger C (``oracle_extrapolation.csv``): per world, each tested
  string's observed rate and threshold at C = 80 are plugged into ``universal_v2_power``, and
  P(at least one claim) = 1 - prod(1 - power_s) (independence across strings assumed).

**Part 2, found strings** (``--part found``). For each partition: ``run_discovery_unit`` with
the v2 baseline ``random_freq`` and arm ``E_fs`` at D = ``D_FOUND``, discovery seed 0; tested set
= top m of ``diversify_pool(pool, 1)`` (top 5 is a prefix of top 20); scored on the untouched
pool. Settings: f4 redesigned p = 0.4 vs 0; f1_fuzzy vs f1_strict. Claim rate = share of runs
with at least one claim.

**Pre-declared** (fixed before the first run): every constant below. Target: null false-claim
rate <= 0.05; recommendation = the smallest C (and m) with oracle detection >= 0.80 while every
null at that (C, m) stays <= 0.05.

**Outputs** (``results/universal_v2_power/``): ``oracle_runs.csv``, ``oracle_summary.csv``,
``oracle_extrapolation.csv``, ``found_runs.csv``, ``found_summary.csv``, ``manifest_<part>.json``.

**Usage.**
``.venv/bin/python scripts/universal_v2_power.py --part oracle --workers 4``
``.venv/bin/python scripts/universal_v2_power.py --part found --workers 4``
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation
os.environ.setdefault("OMP_NUM_THREADS", "1")  # at most --workers busy cores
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
    clopper_pearson_lower,
    universal_claim_table_v2,
    universal_v2_power,
)
from baleen.core.registry import FAMILIES  # noqa: E402
from baleen.core.seeding import derive_seed, make_rng  # noqa: E402
from baleen.data.splits import pooled_category_split  # noqa: E402
from baleen.evaluation.config import ExperimentConfig  # noqa: E402
from baleen.evaluation.runner import (  # noqa: E402
    build_split_environments,
    git_state,
    package_versions,
    run_discovery_unit,
    seed_key,
)
from baleen.evaluation.selection import diversify_pool  # noqa: E402
from baleen.generators.random import FreqWeightedGenerator  # noqa: E402
from baleen.plugins import load_all  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "universal_v2_power"
NAT_POOLS = "results/pilot_v2/pools/size_matched_r0.json"  # DEV-only pseudo-pools

# --- pre-declared constants (fixed before the first run) ---------------------------------
F4_ROOT = 5772156
F4_TEST = 5772157
NAT_ROOT = 6180339
NAT_TEST = 6180340
POWER_SEED = 1414213
F4_N_CATEGORIES = 114
F4_SPLIT = (28, 6, 80)
C_VALUES = (6, 12, 20, 40, 80)  # 80 is a pre-declared extension beyond the brief's {6, 12, 20, 40}
C_MAX = 80
M_VALUES = (5, 20)
N_INSTANCES = 5
ALPHA = 0.05
TARGET_NULL = 0.05
TARGET_DETECTION = 0.80
MIN_MORPHEME_LEN = 3
FILLER_LEN = (3, 4)
R_ORACLE = 60  # worlds / replicates per oracle group
R_FOUND = 20  # partitions per found-string group
D_FOUND = 2000
EXTRAPOLATE_C = (80, 120, 160, 225)
FOUND_METHODS = (
    {"name": "random_search", "params": {"generator": {"name": "freq_weighted", "params": {}}}, "label": "random_freq"},
    {
        "name": "evolution",
        "params": {
            "pop": 16,
            "offspring": 32,
            "immigrants": 0.25,
            "init_generator": {"name": "freq_weighted", "params": {}},
            "surrogate": {"name": "logreg", "params": {}},
        },
        "label": "E_fs",
    },
)

# group -> (kind, settings as (setting, variant_index, role, dose label))
F4_GROUPS = {
    "f4r": {"dose_mode": "replace", "match_lengths": True, "n_categories": F4_N_CATEGORIES},
    "f4v1": {"n_categories": F4_N_CATEGORIES},
}
# (setting, group, variant_index or family, role)
ORACLE_SETTINGS = (
    ("f4r_p04", "f4r", 1, "positive"),
    ("f4r_p0", "f4r", 0, "null"),
    ("f4v1_p04", "f4v1", 1, "positive"),
    ("f4v1_p0", "f4v1", 0, "null"),
    ("nat_f1_strict", "nat", "f1_strict", "null"),
)
FOUND_SETTINGS = (
    ("f4r_p04", "f4r", 1, "non_null"),
    ("f4r_p0", "f4r", 0, "null"),
    ("f1_fuzzy", "nat", "f1_fuzzy", "non_null"),
    ("f1_strict", "nat", "f1_strict", "null"),
)


# --- configs ------------------------------------------------------------------------------


def _discovery() -> dict:
    methods = []
    for method in FOUND_METHODS:
        methods.append(dict(method))
    return {"methods": methods, "budgets": [D_FOUND], "seeds": 1}


def _no_test(cfg: ExperimentConfig) -> ExperimentConfig:
    """The same config with zero test environments (``model_copy`` skips the ``ge=1`` check)."""
    return cfg.model_copy(update={"n_envs": cfg.n_envs.model_copy(update={"test": 0})})


def f4_config(group: str, partitions: int) -> ExperimentConfig:
    total = F4_N_CATEGORIES
    cfg = ExperimentConfig(
        name=f"uv2_power_{group}",
        root_seed=F4_ROOT,
        test_seed=F4_TEST,
        family={"name": "f4_latent", "params": dict(F4_GROUPS[group])},
        family_grid=[{"p_shared": 0.0}, {"p_shared": 0.4}],
        seed_scope="partition",
        partitions=partitions,
        n_envs={"train": 10, "val": 5, "test": 1},
        split_fractions=(F4_SPLIT[0] / total, F4_SPLIT[1] / total, F4_SPLIT[2] / total),
        near_duplicate_against=["train", "val"],
        discovery=_discovery(),
        regime="static",
        K=[5, 20],
        pool_diversity_radius=1,
    )
    return _no_test(cfg)


def nat_config(family: str, partitions: int) -> ExperimentConfig:
    cfg = ExperimentConfig(
        name=f"uv2_power_nat_{family}",
        root_seed=NAT_ROOT,
        test_seed=NAT_TEST,
        family={"name": family, "params": {"lexicon": "v2", "category_pool": "dev", "salt_question_ids": True}},
        partitions=partitions,
        n_envs={"train": 10, "val": 5, "test": 1},
        split_mode="pooled",
        category_pools=str(REPO / NAT_POOLS),
        test_categories_per_partition=1,  # required by the schema; no test environment is built
        near_duplicate_against=["train", "val"],
        discovery=_discovery(),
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
    order = make_rng(POWER_SEED, "category_order", group, partition).permutation(len(pool))
    out = []
    for index in order[:C_MAX]:
        out.append(pool[int(index)])
    return out


def f4_scoring_pool(cfg: ExperimentConfig, envs, group: str) -> ScoringPool:
    pool = sorted(envs.split.categories("test"))
    counts = []
    for split_name in ("train", "val", "test"):
        counts.append(len(envs.split.categories(split_name)))
    if tuple(counts) != F4_SPLIT:
        raise RuntimeError(f"{group} partition {envs.partition}: split {counts}, expected {F4_SPLIT}")
    return ScoringPool(group, envs.partition, _ordered(group, envs.partition, pool), _union(envs.split.dropped_test_members), envs.world_seed)


def nat_scoring_pool(cfg: ExperimentConfig, envs, group: str) -> ScoringPool:
    """The pseudo-pool's ``confirmatory`` DEV categories, near-duplicates against train/val removed."""
    family = FAMILIES.build(cfg.variant_family(0))
    universe = family.universe(envs.world_seed)
    pools = json.loads((REPO / NAT_POOLS).read_text())
    dev: dict[str, frozenset[str]] = {}
    for cid in pools["dev"]:
        if cid in universe:
            dev[cid] = universe[cid]
    scoring: dict[str, frozenset[str]] = {}
    for cid in pools["confirmatory"]:
        if cid in universe:
            scoring[cid] = universe[cid]
    label = cfg.variant_labels()[0]
    fractions = cfg.split_fractions
    split = pooled_category_split(
        dev,
        scoring,
        partition=0,
        test_per_partition=len(scoring),
        train_val_fractions=(fractions[0], fractions[1]),
        seed=derive_seed(cfg.root_seed, "split", seed_key(cfg, label), envs.partition),  # as the runner
        slice_seed=derive_seed(POWER_SEED, "nat_scoring_slice"),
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
                    env_id=f"uv2p-{pool.group}-p{pool.partition}-{category}-{i}",
                    split="val",
                    category_ids=[category],
                    instance_seed=derive_seed(POWER_SEED, "instance", pool.group, pool.partition, category, i),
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


def evaluate(tested: list[str], scorer: Scorer, n_categories: int, rng_key: tuple):
    fn = scorer.outcome_fn(n_categories)
    return universal_claim_table_v2(fn(tested), outcome_fn=fn, rng=make_rng(*rng_key), alpha=ALPHA)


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
    row["m_effective"] = int(round(ALPHA / float(table["level"][0]))) if table.height else 0
    row["n_claims"] = len(claimed)
    row["any_claim"] = len(claimed) > 0
    row["n_focus_claims"] = len(focus_claims)
    row["detected"] = len(focus_claims) > 0
    row["n_other_claims"] = len(other_claims)
    row["claim_possible"] = claim_possible(table) if table.height else False
    row["floor"] = float(table["floor"][0]) if table.height else math.nan
    row["mean_threshold"] = float(thresholds.mean()) if thresholds.len() else math.nan
    row["mean_focus_rate"] = sum(focus_rates) / len(focus_rates) if focus_rates else math.nan
    row["mean_other_rate"] = sum(other_rates) / len(other_rates) if other_rates else math.nan
    row["best_string"] = table["string"][0] if table.height else None
    row["best_lower"] = float(table["lower"][0]) if table.height else math.nan
    row["claimed"] = ";".join(sorted(claimed))
    return row


def extrapolation_rows(key: dict, table: pl.DataFrame, focus: list[str]) -> list[dict]:
    """Plug-in P(>= 1 claim) at larger C, from the C = C_MAX rates and thresholds (fixed)."""
    level = float(table["level"][0]) if table.height else ALPHA
    m = max(1, int(round(ALPHA / level)))
    focus_set = set(focus)
    rows = []
    for c_target in EXTRAPOLATE_C:
        level_target = ALPHA / m
        miss_focus = 1.0
        miss_any = 1.0
        for s, rate, threshold in zip(table["string"].to_list(), table["rate"].to_list(), table["threshold"].to_list(), strict=True):
            if rate is None or threshold is None:
                continue
            power = universal_v2_power(float(rate), c_target, float(threshold), level_target)
            miss_any *= 1.0 - power
            if s in focus_set:
                miss_focus *= 1.0 - power
        row = dict(key)
        row["C_target"] = c_target
        row["p_detect_plugin"] = 1.0 - miss_focus
        row["p_any_claim_plugin"] = 1.0 - miss_any
        rows.append(row)
    return rows


# --- part 1: oracle ---------------------------------------------------------------------------


def _family_for(group: str, variant, partitions: int):
    if group == "nat":
        cfg = nat_config(str(variant), partitions)
        return cfg, 0
    return f4_config(group, partitions), int(variant)


def oracle_task(args: tuple[str, int]) -> tuple[list[dict], list[dict]]:
    group, partition = args
    load_all()
    runs: list[dict] = []
    extrap: list[dict] = []
    settings = []
    for entry in ORACLE_SETTINGS:
        if entry[1] == group:
            settings.append(entry)
    for setting, _group, variant, role in settings:
        cfg, variant_index = _family_for(group, variant, R_ORACLE)
        envs = build_split_environments(cfg, variant_index, partition)
        if envs.test:
            raise RuntimeError("a test environment was built")
        pool = nat_scoring_pool(cfg, envs, group) if group == "nat" else f4_scoring_pool(cfg, envs, group)
        family = FAMILIES.build(cfg.variant_family(variant_index))
        scorer = Scorer(family, pool)
        morphemes: list[str] = []
        if group != "nat":
            first_env = scorer.instances[pool.categories[0]][0][0]
            morphemes = list(first_env._hidden_spec()["world"]["morphemes"])  # ORACLE (evaluator only)
        for m in M_VALUES:
            pick_rng = make_rng(POWER_SEED, "tested_set", group, partition, m)
            if group == "nat":
                tested = fillers(m, set(), pick_rng)
                focus: list[str] = []
            else:
                tested, focus = oracle_tested_set(morphemes, m, pick_rng)
            rng_key = (POWER_SEED, "reference", group, partition, m, "oracle")
            for c in C_VALUES:
                table = evaluate(tested, scorer, c, rng_key)
                key = {"setting": setting, "group": group, "role": role, "partition": partition, "C": c, "m": m}
                row = table_row(key, table, focus)
                row["morphemes"] = ";".join(sorted(morphemes))
                row["tested"] = ";".join(tested)
                runs.append(row)
                if c == C_MAX:
                    extrap.extend(extrapolation_rows({"setting": setting, "role": role, "partition": partition, "m": m}, table, focus))
    print(f"oracle {group} partition {partition} done", file=sys.stderr, flush=True)
    return runs, extrap


# --- part 2: found strings --------------------------------------------------------------------


def found_task(args: tuple[str, int]) -> list[dict]:
    group, partition = args
    load_all()
    runs: list[dict] = []
    settings = []
    for entry in FOUND_SETTINGS:
        if entry[1] == group:
            settings.append(entry)
    for setting, _group, variant, role in settings:
        cfg, variant_index = _family_for(group, variant, R_FOUND)
        envs = build_split_environments(cfg, variant_index, partition)
        if envs.test:
            raise RuntimeError("a test environment was built")
        pool = nat_scoring_pool(cfg, envs, group) if group == "nat" else f4_scoring_pool(cfg, envs, group)
        trainval: set[str] = set()
        for split_name in ("train", "val"):
            for cid in envs.split.categories(split_name):
                trainval.add(cid)
        for cid in pool.categories:
            if cid in trainval:
                raise RuntimeError(f"scoring category {cid} was seen by discovery")
        family = FAMILIES.build(cfg.variant_family(variant_index))
        scorer = Scorer(family, pool)
        for method in cfg.discovery.methods:
            outcome = run_discovery_unit(cfg, envs, method, D_FOUND, 0)
            top = []
            for entry in diversify_pool(outcome.result.pool, cfg.pool_diversity_radius)[: max(M_VALUES)]:
                top.append(entry.candidate.string)
            for m in M_VALUES:
                tested = top[:m]
                rng_key = (POWER_SEED, "reference", group, partition, m, "found", method.display)
                for c in C_VALUES:
                    table = evaluate(tested, scorer, c, rng_key)
                    key = {"setting": setting, "group": group, "role": role, "method": method.display, "partition": partition, "C": c, "m": m}
                    row = table_row(key, table, tested)
                    row["tested"] = ";".join(tested)
                    runs.append(row)
    print(f"found {group} partition {partition} done", file=sys.stderr, flush=True)
    return runs


# --- summaries ----------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def summarize(runs: pl.DataFrame, by: list[str], settings) -> pl.DataFrame:
    rows = []
    for entry in settings:
        setting, role = entry[0], entry[3]
        subset_setting = runs.filter(pl.col("setting") == setting)
        if subset_setting.height == 0:
            continue
        groups = subset_setting.select(by).unique().sort(by)
        for values in groups.iter_rows(named=True):
            subset = subset_setting
            for column, value in values.items():
                subset = subset.filter(pl.col(column) == value)
            n = subset.height
            positive = role != "null"
            outcome = "detected" if (positive and "morphemes" in subset.columns) else "any_claim"
            k = int(subset[outcome].sum())
            lo, hi = wilson(k, n)
            row = {"setting": setting, "role": role}
            for column, value in values.items():
                row[column] = value
            row["outcome"] = outcome
            row["n_replicates"] = n
            row["k"] = k
            row["rate"] = k / n if n else math.nan
            row["wilson_lo"] = lo
            row["wilson_hi"] = hi
            row["n_any_claim"] = int(subset["any_claim"].sum())
            row["n_other_claims_total"] = int(subset["n_other_claims"].sum())
            row["share_claim_possible"] = float(subset["claim_possible"].mean())
            row["mean_threshold"] = float(subset["mean_threshold"].mean())
            row["mean_focus_rate"] = float(subset["mean_focus_rate"].drop_nans().mean()) if subset["mean_focus_rate"].drop_nans().len() else math.nan
            row["mean_other_rate"] = float(subset["mean_other_rate"].drop_nans().mean()) if subset["mean_other_rate"].drop_nans().len() else math.nan
            if positive:
                row["target"] = TARGET_DETECTION
                row["meets_target"] = (k / n) >= TARGET_DETECTION if n else None
            else:
                row["target"] = TARGET_NULL
                row["meets_target"] = (k / n) <= TARGET_NULL if n else None
            rows.append(row)
    return pl.DataFrame(rows)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(part: str, state, seconds: float, workers: int) -> dict:
    return {
        "script": f"scripts/universal_v2_power.py --part {part}",
        "git_sha": state.sha,
        "dirty": state.dirty,
        "dirty_paths": state.dirty_paths,
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "packages": package_versions(),
        "test_environments_built": 0,
        "sealed_confirmatory_pool_read": False,
        "seeds": {"F4_ROOT": F4_ROOT, "F4_TEST": F4_TEST, "NAT_ROOT": NAT_ROOT, "NAT_TEST": NAT_TEST, "POWER_SEED": POWER_SEED},
        "natural_pools": NAT_POOLS,
        "f4": {"n_categories": F4_N_CATEGORIES, "split_train_val_scoring": list(F4_SPLIT), "groups": F4_GROUPS},
        "C_values": list(C_VALUES),
        "C_note": "C = 80 is a pre-declared extension beyond the brief's {6, 12, 20, 40}",
        "m_values": list(M_VALUES),
        "n_instances_per_category": N_INSTANCES,
        "R_oracle": R_ORACLE,
        "R_found": R_FOUND,
        "D_found": D_FOUND,
        "found_methods": list(FOUND_METHODS),
        "criterion": "universal_claim_table_v2 defaults (alpha 0.05, q95 reference, floor 1/C, Bonferroni alpha/m)",
        "oracle": "part 1 tested strings are hidden planted morphemes (evaluator-side power reference only)",
        "targets": {"null_false_claim_rate_max": TARGET_NULL, "oracle_detection_min": TARGET_DETECTION},
        "tuning": "none: every constant was fixed before the first run",
        "workers": workers,
        "runtime_seconds": round(seconds, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--part", choices=["oracle", "found"], required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers > 4:
        raise SystemExit("at most 4 workers (shared machine)")
    load_all()
    state = git_state(REPO)  # recorded when the run STARTS
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[str, int]] = []
    if args.part == "oracle":
        for group in ("f4r", "f4v1", "nat"):
            for partition in range(R_ORACLE):
                tasks.append((group, partition))
        runs: list[dict] = []
        extrap: list[dict] = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for task_runs, task_extrap in pool.map(oracle_task, tasks):
                runs.extend(task_runs)
                extrap.extend(task_extrap)
        runs_df = pl.DataFrame(runs).sort(["setting", "partition", "m", "C"])
        runs_df.write_csv(OUT / "oracle_runs.csv", float_precision=6)
        summary = summarize(runs_df, ["C", "m"], ORACLE_SETTINGS)
        summary.write_csv(OUT / "oracle_summary.csv", float_precision=6)
        extrap_df = pl.DataFrame(extrap)
        ex_rows = []
        for setting, _group, _variant, role in ORACLE_SETTINGS:
            for m in M_VALUES:
                for c_target in EXTRAPOLATE_C:
                    subset = extrap_df.filter((pl.col("setting") == setting) & (pl.col("m") == m) & (pl.col("C_target") == c_target))
                    if subset.height == 0:
                        continue
                    ex_rows.append({
                        "setting": setting,
                        "role": role,
                        "m": m,
                        "C_target": c_target,
                        "n_replicates": subset.height,
                        "mean_p_detect_plugin": float(subset["p_detect_plugin"].mean()) if role != "null" else None,
                        "mean_p_any_claim_plugin": float(subset["p_any_claim_plugin"].mean()),
                        "basis": f"plug-in from C = {C_MAX} rates and thresholds (extrapolation, not simulated)",
                    })
        pl.DataFrame(ex_rows).write_csv(OUT / "oracle_extrapolation.csv", float_precision=6)
        with pl.Config(tbl_rows=80, tbl_width_chars=220):
            print(summary.select(["setting", "C", "m", "n_replicates", "k", "rate", "wilson_lo", "wilson_hi", "mean_threshold", "mean_focus_rate", "share_claim_possible"]))
            print(pl.DataFrame(ex_rows).select(["setting", "m", "C_target", "mean_p_detect_plugin", "mean_p_any_claim_plugin"]))
    else:
        for group in ("f4r", "nat"):
            for partition in range(R_FOUND):
                tasks.append((group, partition))
        runs = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for task_runs in pool.map(found_task, tasks):
                runs.extend(task_runs)
        runs_df = pl.DataFrame(runs).sort(["setting", "method", "partition", "m", "C"])
        runs_df.write_csv(OUT / "found_runs.csv", float_precision=6)
        summary = summarize(runs_df, ["method", "C", "m"], FOUND_SETTINGS)
        summary.write_csv(OUT / "found_summary.csv", float_precision=6)
        with pl.Config(tbl_rows=100, tbl_width_chars=220):
            print(summary.select(["setting", "method", "C", "m", "n_replicates", "k", "rate", "wilson_lo", "wilson_hi", "mean_threshold", "mean_focus_rate", "share_claim_possible"]))
    seconds = time.time() - start
    (OUT / f"manifest_{args.part}.json").write_text(json.dumps(manifest(args.part, state, seconds, args.workers), indent=2, default=str) + "\n")
    print(f"runtime {seconds:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
