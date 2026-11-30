"""Independent-corpus reference for universal criterion v2 at large C (Agent B6).

**Question.** B4 and B5 showed that criterion v2 cannot be used at C = 80 scoring categories:
- the unigram reference lets English-like letter pairs through (null false claims rise);
- every bigram fitted on the TESTED strings (all, leave-one-out, leave-family-out) rebuilds the
  planted morphemes through the pooled same-length threshold (detection collapses).
Here the reference model is fitted on an INDEPENDENT corpus of strings that discovery found in
OTHER worlds or partitions, never on the tested set. The tested strings contribute only their
lengths (``baleen.analysis.structure.corpus_ngram_reference``).

**PRE-SPECIFIED DESIGN** (written, with every constant below, before the first run).

Dev data and synthetic worlds only. **No test-split environment is ever built** (``n_envs.test
= 0``). The sealed confirmatory categories are never used: the natural family runs with
``category_pool: dev`` (the lexicon restricted to the DEV ids) and the DEV-only pseudo-pool
``results/pilot_v2/pools/size_matched_r0.json``. No config file is written, and no seed in
``data/burned_seeds.txt`` is used: all seeds are new, from 779000-779999.

*Oracle design and groups: B5's* (``scripts/universal_v4_reference.py``, unchanged; the helper
code is copied):
- f4r: redesigned f4 (``dose_mode: replace, match_lengths: true``), 114 categories split
  28 train / 6 val / 80 untouched scoring, p_shared in {0, 0.4}. ``seed_scope: partition``, so
  both doses share each partition's world (paired).
- f4v1: session-1 f4 options (insert, unmatched) at p_shared 0.
- nat: f1_strict, ``lexicon: v2, category_pool: dev``. Train/val come from the pseudo-pool's
  ``dev`` key; the scoring categories are its ``confirmatory`` key (96 DEV categories that no
  train/val step touches).
- Scoring: the first C of a seeded permutation of the scoring pool (nested C). Members within edit
  distance 1 of a train/val member are excluded. ``N_INSTANCES`` fresh single-category instances
  per category.
- Tested sets: the ORACLE positive is f4r p0.4. Its tested set is the hidden planted morphemes of
  length >= 3 (m = 5: a seeded choice of 5; m = 20: all of them plus ``freq_weighted`` fillers of
  length 3-4); detection = at least one MORPHEME claimed. Nulls (false claim = any tested string
  claimed): f4r p0 (the same morpheme strings, never planted), f4v1 p0, and nat f1_strict (m
  ``freq_weighted`` strings of length 3-4).

*Phase 1: the discovery corpus.*
- In every (setting, partition), for the settings f4r_p04, f4r_p0, f4v1_p0 and nat_f1_strict and
  partitions 0..R-1, run B4's two found-string methods, ``random_freq`` and ``E_fs``. Each runs at
  D = ``D_CORPUS`` with discovery seed 0, on that partition's train/val environments only.
- Record the top ``CORPUS_TOP`` of ``diversify_pool(pool, 1)`` for each method
  (``corpus_pools.csv``).
- The **corpus of tested partition r** in setting S is the recorded top lists of both methods in
  partitions ``(r + j) mod R``, j = 1..``N_CORPUS``, of the SAME setting (same family variant and
  dose). That is 20 x 2 x 20 = 800 strings, with duplicates across partitions kept. Partition r
  itself never enters its own corpus.
  - f4: every partition is a different world (``world_seed = derive_seed(root, "world", key,
    partition)``) with its own morpheme bank. So the corpus comes from worlds whose planted
    morphemes are not the tested world's. Only the English base bigram is common to all worlds,
    and that is the transferable structure the reference should absorb. Diagnostic
    (evaluator-side): ``corpus_morpheme_overlap`` = share of the tested world's morphemes
    (length >= 3) that occur as a substring of some corpus string.
  - nat: there is one natural world. Partitions differ in their train/val splits of the 115 DEV
    categories, and no discovery ever touches the scoring categories (checked).

*References* (all ``per_string = 20``, ``pseudocount = 0.5``, ``prior_strength = 1``, min_ref 20,
quantile 0.95, alpha 0.05, floor 1/C, as in v2):
- ``unigram``: the v2 default, fitted on the tested strings. This is the comparator (it
  replicates B5's unigram cells on new seeds).
- ``corpus_bigram``: **PRIMARY.** The smoothed bigram (``bigram_transitions``) fitted on the
  corpus, with exact-length draws.
- ``corpus_unigram``: secondary. Letters i.i.d. from the corpus letter distribution; it separates
  the effect of the corpus from the effect of letter pairs.
- ``corpus_trigram``: secondary. A smoothed trigram backing off to the corpus bigram.

*Found strings* (secondary, descriptive; f4r p0.4 and f4r p0 only; references ``unigram`` and
``corpus_bigram`` only):
- The tested set is the top m of the partition's OWN phase-1 diversified pool, for each method.
- Outcomes: ``any_claim``; ``morpheme_claim`` = a claimed string contains one of the world's
  morphemes of length >= 3 (evaluator-side; at p0 they are never planted).
- Natural found strings are not run: there, other partitions share the world and their train/val
  categories, so their corpus is not independent of the tested strings.

*Grid.* C in {40, 80}, m in {5, 20}, R = 96 replicates per setting (Wilson 95% intervals).

*Run-size notes* (both decided before any outcome existed).
1. Compute. The draft had R = 120 and all four references on the found strings. A timing-only
   smoke check (smoke seeds; only row counts and runtimes were printed) and a profile showed that
   96% of the time goes to evaluator-side ``_resolve`` scoring of reference draws, and that the
   machine is shared at load ~12. So R was cut to 100 and the found strings to two references.
2. Feasibility. The first full launch (R = 100) stopped in phase 1 (discovery only, before any
   claim table existed). The natural pooled split carves one pseudo-pool slice per partition
   index, and the DEV pseudo-pool's ``confirmatory`` key has 96 categories, so natural partitions
   >= 96 cannot be built. R is therefore 96 for every setting.

**SUCCESS CRITERION (fixed in advance; PRIMARY reference ``corpus_bigram`` only).** Both must hold:
1. Nulls: for every null setting (f4r_p0, f4v1_p0, nat_f1_strict), every C in {40, 80} and every
   m in {5, 20}, the false-claim rate (share of replicates with >= 1 claim) is <= 0.05. The
   Wilson upper bound is reported and is not required to be <= 0.05.
2. Detection: oracle detection on f4r_p04 at C = 80 is >= 0.80 for m = 5 AND for m = 20.

Secondary references and found-string results are reported. They never rescue a failed primary
criterion. Anything decided after seeing results is labelled POST-HOC.

**Usage.**
``PYTHONPATH=$(pwd)/src POLARS_MAX_THREADS=1 .venv/bin/python scripts/universal_v5_reference.py --workers 4``.
Outputs go in ``results/universal_v5_reference/``: ``corpus_pools.csv``, ``oracle_runs.csv``,
``oracle_summary.csv``, ``found_runs.csv``, ``found_summary.csv``, ``criterion.csv`` and
``manifest.json``.

``--smoke --out DIR`` runs a tiny pipeline check on separate smoke seeds and prints only row
counts and runtime.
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
    CORPUS_ORDERS,
    clopper_pearson_lower,
    corpus_ngram_reference,
    frequency_matched_reference,
    universal_claim_table_v2,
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
OUT = REPO / "results" / "universal_v5_reference"
NAT_POOLS = "results/pilot_v2/pools/size_matched_r0.json"  # DEV-only pseudo-pools

# --- pre-declared constants (fixed before the first run) ---------------------------------
SEEDS = {"F4_ROOT": 779101, "F4_TEST": 779102, "NAT_ROOT": 779201, "NAT_TEST": 779202, "SEED": 779301}
SMOKE_SEEDS = {"F4_ROOT": 779901, "F4_TEST": 779902, "NAT_ROOT": 779911, "NAT_TEST": 779912, "SEED": 779921}
F4_N_CATEGORIES = 114
F4_SPLIT = (28, 6, 80)
C_VALUES = (40, 80)
C_MAX = 80
M_VALUES = (5, 20)
N_INSTANCES = 5
ALPHA = 0.05
TARGET_NULL = 0.05
TARGET_DETECTION = 0.80
MIN_MORPHEME_LEN = 3
FILLER_LEN = (3, 4)
R = 96  # the natural pooled split supports at most 96 partitions (see the run-size notes)
N_CORPUS = 20  # corpus partitions per tested partition: (r + 1 .. r + N_CORPUS) mod R
CORPUS_TOP = 20  # top of each method's diversified pool
D_CORPUS = 2000
DIVERSITY_RADIUS = 1
PER_STRING = 20  # the v2 default
SMOKE_R = 4
SMOKE_N_CORPUS = 2
PRIMARY = "corpus_bigram"
REFERENCES = ("unigram", "corpus_bigram", "corpus_unigram", "corpus_trigram")
FOUND_REFERENCES = ("unigram", "corpus_bigram")
REFERENCE_ROLES = {"unigram": "comparator", "corpus_bigram": "primary", "corpus_unigram": "secondary", "corpus_trigram": "secondary"}
METHODS = (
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
)  # B4's FOUND_METHODS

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
FOUND_SETTINGS = {"f4r_p04": "non_null", "f4r_p0": "null"}
GROUPS = ("f4r", "f4v1", "nat")
NULL_SETTINGS = ("f4r_p0", "f4v1_p0", "nat_f1_strict")


@dataclass(frozen=True)
class Plan:
    """Run-size parameters: the pre-declared run or the smoke check."""

    seeds: dict[str, int]
    replicates: int
    n_corpus: int


FULL = Plan(SEEDS, R, N_CORPUS)
SMOKE = Plan(SMOKE_SEEDS, SMOKE_R, SMOKE_N_CORPUS)


# --- configs (no test environment is built) ---------------------------------------------------


def _discovery() -> dict:
    methods = []
    for method in METHODS:
        methods.append(dict(method))
    return {"methods": methods, "budgets": [D_CORPUS], "seeds": 1}


def _no_test(cfg: ExperimentConfig) -> ExperimentConfig:
    """The same config with zero test environments (``model_copy`` skips the ``ge=1`` check)."""
    return cfg.model_copy(update={"n_envs": cfg.n_envs.model_copy(update={"test": 0})})


def f4_config(plan: Plan, group: str) -> ExperimentConfig:
    total = F4_N_CATEGORIES
    cfg = ExperimentConfig(
        name=f"uv5_reference_{group}",
        root_seed=plan.seeds["F4_ROOT"],
        test_seed=plan.seeds["F4_TEST"],
        family={"name": "f4_latent", "params": dict(F4_GROUPS[group])},
        family_grid=[{"p_shared": 0.0}, {"p_shared": 0.4}],
        seed_scope="partition",
        partitions=plan.replicates,
        n_envs={"train": 10, "val": 5, "test": 1},
        split_fractions=(F4_SPLIT[0] / total, F4_SPLIT[1] / total, F4_SPLIT[2] / total),
        near_duplicate_against=["train", "val"],
        discovery=_discovery(),
        regime="static",
        K=[5, 20],
        pool_diversity_radius=DIVERSITY_RADIUS,
    )
    return _no_test(cfg)


def nat_config(plan: Plan, family: str) -> ExperimentConfig:
    cfg = ExperimentConfig(
        name=f"uv5_reference_nat_{family}",
        root_seed=plan.seeds["NAT_ROOT"],
        test_seed=plan.seeds["NAT_TEST"],
        family={"name": family, "params": {"lexicon": "v2", "category_pool": "dev", "salt_question_ids": True}},
        partitions=plan.replicates,
        n_envs={"train": 10, "val": 5, "test": 1},
        split_mode="pooled",
        category_pools=str(REPO / NAT_POOLS),
        test_categories_per_partition=1,  # required by the schema; no test environment is built
        near_duplicate_against=["train", "val"],
        discovery=_discovery(),
        regime="static",
        K=[5, 20],
        pool_diversity_radius=DIVERSITY_RADIUS,
    )
    return _no_test(cfg)


def setting_config(plan: Plan, group: str, variant) -> tuple[ExperimentConfig, int]:
    if group == "nat":
        return nat_config(plan, str(variant)), 0
    return f4_config(plan, group), int(variant)


def setting_entry(setting: str) -> tuple[str, str, object, str]:
    for entry in SETTINGS:
        if entry[0] == setting:
            return entry
    raise KeyError(setting)


# --- scoring pools and instances (B5's code) ---------------------------------------------------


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


def _ordered(seed: int, group: str, partition: int, pool: list[str]) -> list[str]:
    order = make_rng(seed, "category_order", group, partition).permutation(len(pool))
    out = []
    for index in order[:C_MAX]:
        out.append(pool[int(index)])
    return out


def f4_scoring_pool(plan: Plan, envs, group: str) -> ScoringPool:
    counts = []
    for split_name in ("train", "val", "test"):
        counts.append(len(envs.split.categories(split_name)))
    if tuple(counts) != F4_SPLIT:
        raise RuntimeError(f"{group} partition {envs.partition}: split {counts}, expected {F4_SPLIT}")
    pool = sorted(envs.split.categories("test"))
    ordered = _ordered(plan.seeds["SEED"], group, envs.partition, pool)
    return ScoringPool(group, envs.partition, ordered, _union(envs.split.dropped_test_members), envs.world_seed)


def nat_scoring_categories() -> list[str]:
    """The DEV pseudo-pool's ``confirmatory`` key (DEV categories; never the sealed pool)."""
    pools = json.loads((REPO / NAT_POOLS).read_text())
    return list(pools["confirmatory"])


def nat_scoring_pool(plan: Plan, cfg: ExperimentConfig, envs, group: str) -> ScoringPool:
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
        slice_seed=derive_seed(plan.seeds["SEED"], "nat_scoring_slice"),
        against=tuple(cfg.near_duplicate_against),
    )
    for split_name in ("train", "val"):
        if sorted(split.categories(split_name)) != sorted(envs.split.categories(split_name)):
            raise RuntimeError(f"natural partition {envs.partition}: train/val split differs from the runner's")
    for cid in scoring:
        if cid in dev:
            raise RuntimeError(f"scoring category {cid} is also a dev category")
    ordered = _ordered(plan.seeds["SEED"], group, envs.partition, sorted(scoring))
    return ScoringPool(group, envs.partition, ordered, _union(split.dropped_test_members), envs.world_seed)


class Scorer:
    """Evaluator-side acceptance on fresh single-category instances of the scoring pool (cached)."""

    def __init__(self, family, pool: ScoringPool, seed: int) -> None:
        self.pool = pool
        self.instances: dict[str, list[tuple[object, str]]] = {}
        for category in pool.categories:
            row = []
            for i in range(N_INSTANCES):
                env = family.make_environment(
                    env_id=f"uv5-{pool.group}-p{pool.partition}-{category}-{i}",
                    split="val",
                    category_ids=[category],
                    instance_seed=derive_seed(seed, "instance", pool.group, pool.partition, category, i),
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


# --- tested sets (B5's code) ----------------------------------------------------------------------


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


def long_morphemes(morphemes: list[str]) -> list[str]:
    distinct = []
    for morpheme in sorted(morphemes):
        if len(morpheme) >= MIN_MORPHEME_LEN and morpheme not in distinct:
            distinct.append(morpheme)
    return distinct


def oracle_tested_set(morphemes: list[str], m: int, rng) -> tuple[list[str], list[str]]:
    """``(tested, tested_morphemes)``: up to m morphemes (seeded choice) plus fillers to size m."""
    distinct = long_morphemes(morphemes)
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


# --- phase 1: discovery corpus -----------------------------------------------------------------


def corpus_task(args: tuple[Plan, str, int]) -> list[dict]:
    """Top ``CORPUS_TOP`` diversified strings of each method in one (setting, partition)."""
    plan, setting, partition = args
    load_all()
    _setting, group, variant, _role = setting_entry(setting)
    cfg, variant_index = setting_config(plan, group, variant)
    envs = build_split_environments(cfg, variant_index, partition)
    if envs.test:
        raise RuntimeError("a test environment was built")
    trainval: set[str] = set()
    for split_name in ("train", "val"):
        for cid in envs.split.categories(split_name):
            trainval.add(cid)
    if group == "nat":
        scoring = nat_scoring_categories()
    else:
        scoring = list(envs.split.categories("test"))
    for cid in scoring:
        if cid in trainval:
            raise RuntimeError(f"scoring category {cid} is seen by discovery")
    rows: list[dict] = []
    for method in cfg.discovery.methods:
        outcome = run_discovery_unit(cfg, envs, method, D_CORPUS, 0)
        top = []
        for entry in diversify_pool(outcome.result.pool, DIVERSITY_RADIUS)[:CORPUS_TOP]:
            top.append(entry.candidate.string)
        for rank, s in enumerate(top):
            rows.append({"setting": setting, "partition": partition, "method": method.display, "rank": rank, "string": s})
    print(f"corpus {setting} partition {partition} done", file=sys.stderr, flush=True)
    return rows


def method_order() -> list[str]:
    out = []
    for method in METHODS:
        out.append(str(method["label"]))
    return out


def pools_by_partition(pools: pl.DataFrame, setting: str) -> dict[int, dict[str, list[str]]]:
    """``{partition: {method: top strings in rank order}}`` of one setting."""
    out: dict[int, dict[str, list[str]]] = {}
    subset = pools.filter(pl.col("setting") == setting).sort(["partition", "method", "rank"])
    for partition, method, s in zip(subset["partition"].to_list(), subset["method"].to_list(), subset["string"].to_list(), strict=True):
        out.setdefault(int(partition), {}).setdefault(str(method), []).append(str(s))
    return out


def corpus_for(by_partition: dict[int, dict[str, list[str]]], partition: int, plan: Plan) -> tuple[list[str], list[int]]:
    """The corpus of tested ``partition``: both methods' top lists in the next ``n_corpus`` partitions (ring)."""
    corpus: list[str] = []
    sources: list[int] = []
    for j in range(1, plan.n_corpus + 1):
        source = (partition + j) % plan.replicates
        if source == partition:
            raise RuntimeError("a partition would enter its own corpus")
        sources.append(source)
        for method in method_order():
            for s in by_partition[source][method]:
                corpus.append(s)
    return corpus, sources


# --- phase 2: claim tables -----------------------------------------------------------------------


def draw_reference(reference: str, tested: list[str], corpus: list[str], rng) -> list[str]:
    """The same draws ``universal_claim_table_v2`` makes for ``reference`` with this rng."""
    if reference == "unigram":
        return frequency_matched_reference(sorted(tested), rng, PER_STRING)
    return corpus_ngram_reference(sorted(tested), rng, corpus, per_string=PER_STRING, order=CORPUS_ORDERS[reference])


def claim_table(reference: str, tested: list[str], corpus: list[str], scorer: Scorer, c: int, rng_key: tuple) -> pl.DataFrame:
    fn = scorer.outcome_fn(c)
    kwargs: dict = {}
    if reference != "unigram":
        kwargs["reference_corpus"] = corpus
    return universal_claim_table_v2(fn(tested), outcome_fn=fn, rng=make_rng(*rng_key), alpha=ALPHA, reference_model=reference, **kwargs)


def claim_possible(table: pl.DataFrame) -> bool:
    for n, level, threshold in zip(table["n"].to_list(), table["level"].to_list(), table["threshold"].to_list(), strict=True):
        if threshold is not None and n > 0 and clopper_pearson_lower(n, n, level) > threshold:
            return True
    return False


def contains_any(s: str, substrings: list[str]) -> bool:
    for sub in substrings:
        if sub in s:
            return True
    return False


def table_row(key: dict, table: pl.DataFrame, focus: list[str], morphemes: list[str]) -> dict:
    """Summary of one claim table; ``focus`` = the strings whose claims count as detections."""
    row = dict(key)
    claimed = table.filter(pl.col("universal"))["string"].to_list()
    focus_set = set(focus)
    focus_claims = []
    other_claims = []
    morpheme_claims = []
    for s in claimed:
        if s in focus_set:
            focus_claims.append(s)
        else:
            other_claims.append(s)
        if contains_any(s, morphemes):
            morpheme_claims.append(s)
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
    row["morpheme_claim"] = len(morpheme_claims) > 0
    row["claim_possible"] = claim_possible(table) if table.height else False
    row["mean_threshold"] = float(thresholds.mean()) if thresholds.len() else math.nan
    row["mean_focus_rate"] = sum(focus_rates) / len(focus_rates) if focus_rates else math.nan
    row["mean_other_rate"] = sum(other_rates) / len(other_rates) if other_rates else math.nan
    row["claimed"] = ";".join(sorted(claimed))
    return row


def draw_diagnostics(draws: list[str], tested: list[str]) -> tuple[float, float]:
    """(share of draws equal to some tested string, share of each string's own draws equal to it)."""
    tested_set = set(tested)
    verbatim = 0
    self_copies = 0
    ordered = sorted(tested)
    for index, s in enumerate(draws):
        if s in tested_set:
            verbatim += 1
        if s == ordered[index // PER_STRING]:
            self_copies += 1
    if not draws:
        return math.nan, math.nan
    return verbatim / len(draws), self_copies / len(draws)


def share_in(strings: list[str], pool: set[str]) -> float:
    if not strings:
        return math.nan
    hits = 0
    for s in strings:
        if s in pool:
            hits += 1
    return hits / len(strings)


def morpheme_overlap(morphemes: list[str], corpus: list[str]) -> float:
    """Share of the world's morphemes (length >= 3) occurring as a substring of some corpus string."""
    long = long_morphemes(morphemes)
    if not long:
        return math.nan
    hits = 0
    for morpheme in long:
        for s in corpus:
            if morpheme in s:
                hits += 1
                break
    return hits / len(long)


def evaluate_tested(
    key: dict,
    tested: list[str],
    focus: list[str],
    morphemes: list[str],
    corpus: list[str],
    scorer: Scorer,
    rng_base: tuple,
    extra: dict,
    references: tuple[str, ...],
) -> list[dict]:
    rows = []
    corpus_set = set(corpus)
    for reference in references:
        rng_key = rng_base[:2] + (reference,) + rng_base[2:]
        draws = draw_reference(reference, tested, corpus, make_rng(*rng_key))
        share_tested, share_self = draw_diagnostics(draws, tested)
        for c in C_VALUES:
            table = claim_table(reference, tested, corpus, scorer, c, rng_key)
            full_key = dict(key)
            full_key["reference"] = reference
            full_key["C"] = c
            row = table_row(full_key, table, focus, morphemes)
            row["ref_share_tested"] = share_tested
            row["ref_share_self"] = share_self
            row["ref_share_in_corpus"] = share_in(draws, corpus_set)
            for name in sorted(extra):
                row[name] = extra[name]
            row["tested"] = ";".join(tested)
            rows.append(row)
    return rows


def score_task(args: tuple[Plan, str, int, dict[str, list[str]], dict[str, dict[str, list[str]]], dict[str, list[int]]]) -> tuple[list[dict], list[dict]]:
    plan, group, partition, corpora, own_pools, sources = args
    load_all()
    oracle_rows: list[dict] = []
    found_rows: list[dict] = []
    seed = plan.seeds["SEED"]
    for setting, setting_group, variant, role in SETTINGS:
        if setting_group != group:
            continue
        cfg, variant_index = setting_config(plan, group, variant)
        envs = build_split_environments(cfg, variant_index, partition)
        if envs.test:
            raise RuntimeError("a test environment was built")
        pool = nat_scoring_pool(plan, cfg, envs, group) if group == "nat" else f4_scoring_pool(plan, envs, group)
        scorer = Scorer(FAMILIES.build(cfg.variant_family(variant_index)), pool, seed)
        morphemes: list[str] = []
        if group != "nat":
            first_env = scorer.instances[pool.categories[0]][0][0]
            morphemes = list(first_env._hidden_spec()["world"]["morphemes"])  # ORACLE (evaluator only)
        corpus = corpora[setting]
        corpus_set = set(corpus)
        extra_base = {
            "corpus_size": len(corpus),
            "corpus_distinct": len(corpus_set),
            "corpus_sources": ";".join(str(s) for s in sources[setting]),
            "corpus_morpheme_overlap": morpheme_overlap(morphemes, corpus),
        }
        long = long_morphemes(morphemes)
        for m in M_VALUES:
            pick_rng = make_rng(seed, "tested_set", group, partition, m)
            if group == "nat":
                tested = fillers(m, set(), pick_rng)
                focus: list[str] = []
            else:
                tested, focus = oracle_tested_set(morphemes, m, pick_rng)
            extra = dict(extra_base)
            extra["tested_in_corpus"] = share_in(tested, corpus_set)
            extra["morphemes"] = ";".join(sorted(morphemes))
            key = {"setting": setting, "group": group, "role": role, "partition": partition, "m": m}
            oracle_rows.extend(evaluate_tested(key, tested, focus, long, corpus, scorer, (seed, "reference", group, partition, m), extra, REFERENCES))
            if setting not in FOUND_SETTINGS:
                continue
            for method in method_order():
                found = own_pools[setting][method][:m]
                found_extra = dict(extra_base)
                found_extra["tested_in_corpus"] = share_in(found, corpus_set)
                found_extra["morphemes"] = ";".join(sorted(morphemes))
                found_key = {"setting": setting, "group": group, "role": FOUND_SETTINGS[setting], "method": method, "partition": partition, "m": m}
                found_base = (seed, "reference", group, partition, m, "found", method)
                found_rows.extend(evaluate_tested(found_key, found, found, long, corpus, scorer, found_base, found_extra, FOUND_REFERENCES))
    print(f"score {group} partition {partition} done", file=sys.stderr, flush=True)
    return oracle_rows, found_rows


# --- summaries ----------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _mean(series: pl.Series) -> float:
    values = series.drop_nulls().drop_nans()
    return float(values.mean()) if values.len() else math.nan


def summarize_oracle(runs: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for setting, _group, _variant, role in SETTINGS:
        for reference in REFERENCES:
            for c in C_VALUES:
                for m in M_VALUES:
                    subset = runs.filter((pl.col("setting") == setting) & (pl.col("reference") == reference) & (pl.col("C") == c) & (pl.col("m") == m))
                    n = subset.height
                    if n == 0:
                        continue
                    outcome = "detected" if role == "positive" else "any_claim"
                    k = int(subset[outcome].sum())
                    lo, hi = wilson(k, n)
                    target = TARGET_DETECTION if role == "positive" else TARGET_NULL
                    rows.append({
                        "setting": setting,
                        "role": role,
                        "reference": reference,
                        "reference_role": REFERENCE_ROLES[reference],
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
                        "mean_threshold": _mean(subset["mean_threshold"]),
                        "mean_focus_rate": _mean(subset["mean_focus_rate"]),
                        "mean_other_rate": _mean(subset["mean_other_rate"]),
                        "mean_ref_share_tested": _mean(subset["ref_share_tested"]),
                        "mean_ref_share_self": _mean(subset["ref_share_self"]),
                        "mean_ref_share_in_corpus": _mean(subset["ref_share_in_corpus"]),
                        "mean_tested_in_corpus": _mean(subset["tested_in_corpus"]),
                        "mean_corpus_morpheme_overlap": _mean(subset["corpus_morpheme_overlap"]),
                        "mean_corpus_distinct": _mean(subset["corpus_distinct"].cast(pl.Float64)),
                        "target": target,
                        "meets_target": (k / n >= target) if role == "positive" else (k / n <= target),
                    })
    return pl.DataFrame(rows)


def summarize_found(runs: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for setting in FOUND_SETTINGS:
        for method in method_order():
            for reference in FOUND_REFERENCES:
                for c in C_VALUES:
                    for m in M_VALUES:
                        subset = runs.filter(
                            (pl.col("setting") == setting)
                            & (pl.col("method") == method)
                            & (pl.col("reference") == reference)
                            & (pl.col("C") == c)
                            & (pl.col("m") == m)
                        )
                        n = subset.height
                        if n == 0:
                            continue
                        k_any = int(subset["any_claim"].sum())
                        k_morpheme = int(subset["morpheme_claim"].sum())
                        lo, hi = wilson(k_any, n)
                        mlo, mhi = wilson(k_morpheme, n)
                        rows.append({
                            "setting": setting,
                            "role": FOUND_SETTINGS[setting],
                            "method": method,
                            "reference": reference,
                            "reference_role": REFERENCE_ROLES[reference],
                            "C": c,
                            "m": m,
                            "n_replicates": n,
                            "k_any_claim": k_any,
                            "rate_any_claim": k_any / n,
                            "wilson_lo": lo,
                            "wilson_hi": hi,
                            "k_morpheme_claim": k_morpheme,
                            "rate_morpheme_claim": k_morpheme / n,
                            "morpheme_wilson_lo": mlo,
                            "morpheme_wilson_hi": mhi,
                            "n_claims_total": int(subset["n_claims"].sum()),
                            "mean_threshold": _mean(subset["mean_threshold"]),
                            "mean_found_rate": _mean(subset["mean_focus_rate"]),
                            "mean_ref_share_tested": _mean(subset["ref_share_tested"]),
                            "mean_tested_in_corpus": _mean(subset["tested_in_corpus"]),
                        })
    return pl.DataFrame(rows)


def criterion_table(summary: pl.DataFrame) -> pl.DataFrame:
    """The pre-specified criterion, evaluated for every reference (it binds only for PRIMARY)."""
    rows = []
    for reference in REFERENCES:
        all_pass = True
        for setting in NULL_SETTINGS:
            for c in C_VALUES:
                for m in M_VALUES:
                    cell = summary.filter((pl.col("setting") == setting) & (pl.col("reference") == reference) & (pl.col("C") == c) & (pl.col("m") == m))
                    rate = float(cell["rate"][0])
                    passed = rate <= TARGET_NULL
                    all_pass = all_pass and passed
                    rows.append({
                        "reference": reference,
                        "reference_role": REFERENCE_ROLES[reference],
                        "component": "null_false_claim_rate",
                        "setting": setting,
                        "C": c,
                        "m": m,
                        "k": int(cell["k"][0]),
                        "n_replicates": int(cell["n_replicates"][0]),
                        "rate": rate,
                        "wilson_lo": float(cell["wilson_lo"][0]),
                        "wilson_hi": float(cell["wilson_hi"][0]),
                        "rule": f"rate <= {TARGET_NULL}",
                        "passes": passed,
                    })
        for m in M_VALUES:
            cell = summary.filter((pl.col("setting") == "f4r_p04") & (pl.col("reference") == reference) & (pl.col("C") == C_MAX) & (pl.col("m") == m))
            rate = float(cell["rate"][0])
            passed = rate >= TARGET_DETECTION
            all_pass = all_pass and passed
            rows.append({
                "reference": reference,
                "reference_role": REFERENCE_ROLES[reference],
                "component": "oracle_detection",
                "setting": "f4r_p04",
                "C": C_MAX,
                "m": m,
                "k": int(cell["k"][0]),
                "n_replicates": int(cell["n_replicates"][0]),
                "rate": rate,
                "wilson_lo": float(cell["wilson_lo"][0]),
                "wilson_hi": float(cell["wilson_hi"][0]),
                "rule": f"rate >= {TARGET_DETECTION}",
                "passes": passed,
            })
        rows.append({
            "reference": reference,
            "reference_role": REFERENCE_ROLES[reference],
            "component": "OVERALL (binding for the primary only)",
            "setting": "",
            "C": None,
            "m": None,
            "k": None,
            "n_replicates": None,
            "rate": None,
            "wilson_lo": None,
            "wilson_hi": None,
            "rule": "every null component and both detection components pass",
            "passes": all_pass,
        })
    return pl.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="tiny pipeline check on separate smoke seeds")
    parser.add_argument("--out", type=Path, default=None, help="output directory (required with --smoke)")
    args = parser.parse_args()
    if args.workers > 4:
        raise SystemExit("at most 4 workers (shared machine)")
    plan = SMOKE if args.smoke else FULL
    out = OUT if args.out is None else args.out
    if args.smoke and args.out is None:
        raise SystemExit("--smoke needs --out (smoke outputs never go to results/)")
    load_all()
    state = git_state(REPO)  # recorded when the run STARTS
    start = time.time()
    out.mkdir(parents=True, exist_ok=True)

    corpus_tasks: list[tuple[Plan, str, int]] = []
    for setting, _group, _variant, _role in SETTINGS:
        for partition in range(plan.replicates):
            corpus_tasks.append((plan, setting, partition))
    pool_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for rows in executor.map(corpus_task, corpus_tasks):
            pool_rows.extend(rows)
    pools = pl.DataFrame(pool_rows).sort(["setting", "partition", "method", "rank"])
    pools.write_csv(out / "corpus_pools.csv")
    phase1_seconds = time.time() - start

    by_setting: dict[str, dict[int, dict[str, list[str]]]] = {}
    for setting, _group, _variant, _role in SETTINGS:
        by_setting[setting] = pools_by_partition(pools, setting)
    score_tasks = []
    for group in GROUPS:
        for partition in range(plan.replicates):
            corpora: dict[str, list[str]] = {}
            own: dict[str, dict[str, list[str]]] = {}
            sources: dict[str, list[int]] = {}
            for setting, setting_group, _variant, _role in SETTINGS:
                if setting_group != group:
                    continue
                corpus, used = corpus_for(by_setting[setting], partition, plan)
                corpora[setting] = corpus
                sources[setting] = used
                own[setting] = by_setting[setting][partition]
            score_tasks.append((plan, group, partition, corpora, own, sources))
    oracle_rows: list[dict] = []
    found_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for task_oracle, task_found in executor.map(score_task, score_tasks):
            oracle_rows.extend(task_oracle)
            found_rows.extend(task_found)
    oracle = pl.DataFrame(oracle_rows).sort(["setting", "reference", "partition", "m", "C"])
    found = pl.DataFrame(found_rows).sort(["setting", "method", "reference", "partition", "m", "C"])
    seconds = time.time() - start
    if args.smoke:
        oracle.write_csv(out / "oracle_runs.csv", float_precision=6)
        found.write_csv(out / "found_runs.csv", float_precision=6)
        print(f"smoke: {pools.height} pool rows, {oracle.height} oracle rows, {found.height} found rows")
        print(f"smoke runtime {seconds:.1f} s (phase 1 {phase1_seconds:.1f} s)")
        return
    oracle.write_csv(out / "oracle_runs.csv", float_precision=6)
    found.write_csv(out / "found_runs.csv", float_precision=6)
    summary = summarize_oracle(oracle)
    summary.write_csv(out / "oracle_summary.csv", float_precision=6)
    found_summary = summarize_found(found)
    found_summary.write_csv(out / "found_summary.csv", float_precision=6)
    criterion = criterion_table(summary)
    criterion.write_csv(out / "criterion.csv", float_precision=6)
    manifest = {
        "script": "scripts/universal_v5_reference.py",
        "git_sha": state.sha,
        "dirty": state.dirty,
        "dirty_paths": state.dirty_paths,
        "script_sha256": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        "structure_py_sha256": hashlib.sha256((REPO / "src" / "baleen" / "analysis" / "structure.py").read_bytes()).hexdigest(),
        "packages": package_versions(),
        "test_environments_built": 0,
        "sealed_confirmatory_categories_used": False,
        "natural_category_pool": "dev (the v2 lexicon restricted to the DEV ids; scoring = the DEV pseudo-pool's confirmatory key)",
        "seeds": dict(plan.seeds),
        "natural_pools": NAT_POOLS,
        "f4": {"n_categories": F4_N_CATEGORIES, "split_train_val_scoring": list(F4_SPLIT), "groups": F4_GROUPS},
        "C_values": list(C_VALUES),
        "m_values": list(M_VALUES),
        "R": plan.replicates,
        "corpus": {
            "methods": method_order(),
            "D": D_CORPUS,
            "discovery_seed": 0,
            "top": CORPUS_TOP,
            "diversity_radius": DIVERSITY_RADIUS,
            "n_corpus_partitions": plan.n_corpus,
            "rule": "partitions (r + 1 .. r + n_corpus) mod R of the same setting; duplicates kept; r never in its own corpus",
        },
        "references": {
            "unigram": "frequency_matched_reference fitted on the tested strings (v2 default; comparator)",
            "corpus_bigram": "PRIMARY: corpus_ngram_reference order 2 (bigram_transitions on the corpus; pseudocount 0.5, prior_strength 1.0)",
            "corpus_unigram": "secondary: corpus_ngram_reference order 1 (corpus letter distribution)",
            "corpus_trigram": "secondary: corpus_ngram_reference order 3 (trigram backing off to the corpus bigram)",
        },
        "found_references": list(FOUND_REFERENCES),
        "run_size_note": (
            "R cut 120 -> 100 and found references cut to unigram + corpus_bigram on compute alone (timing-only smoke); "
            "then R 100 -> 96 because the natural pooled split supports at most 96 partitions (first launch stopped in phase 1). "
            "No outcome was seen before either change."
        ),
        "n_instances_per_category": N_INSTANCES,
        "per_string": PER_STRING,
        "oracle": "positive tested strings are hidden planted morphemes (evaluator-side power reference only)",
        "criterion": {
            "reference": PRIMARY,
            "nulls": f"every null setting {list(NULL_SETTINGS)}, C {list(C_VALUES)}, m {list(M_VALUES)}: false-claim rate <= {TARGET_NULL}",
            "detection": f"f4r_p04 oracle detection at C = {C_MAX} >= {TARGET_DETECTION} for m = 5 and m = 20",
        },
        "tuning": "none: every constant was fixed before the first run",
        "workers": args.workers,
        "phase1_seconds": round(phase1_seconds, 1),
        "runtime_seconds": round(seconds, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    with pl.Config(tbl_rows=200, tbl_width_chars=220):
        print(criterion)
    print(f"runtime {seconds:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
