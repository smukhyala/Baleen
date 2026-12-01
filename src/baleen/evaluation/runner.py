"""Experiment runner: matched-seed discovery + static/adaptive test regimes.

A work unit is ``(variant, partition, method, D, discovery_seed)``:

1. discovery through ``DiscoveryAccess`` with budget D on train (and rerank-on-val) contexts;
2. fit the reward model on the unit's ``phase == "discovery"`` evaluations (train only);
3. run the test regime on held-out test environments.

Seeds (``derive_seed``):

- ``world_seed = derive_seed(root_seed, "world", variant, p)``
- category split: ``derive_seed(root_seed, "split", variant, p)``
- train/val environment instances: ``derive_seed(root_seed, "instance", variant, p, split, i)``
- test environment instances: ``derive_seed(test_seed, "instance", variant, p, "test", i)``
- discovery rngs: ``root_seed`` branch keyed by (variant, p, D, seed), not by method (matched)
- test-phase rngs (episode masking, question order, policy): ``test_seed`` branch

Environment construction never depends on the method, so every method sees identical
train/val/test environments for a given (variant, p). The runner asserts this via
environment fingerprints. Building blocks are public so experiments can compose them.
"""

from __future__ import annotations

import importlib
import inspect
import json
import multiprocessing
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from baleen.core.access import DiscoveryAccess, EpisodeHandle, open_episode
from baleen.core.interfaces import Environment, EnvironmentFamily, Policy, Recorder, RewardModel
from baleen.core.registry import DISCOVERY, FAMILIES, POLICIES, REWARD_MODELS
from baleen.core.seeding import derive_seed, make_rng, stable_hex
from baleen.core.truth import QueryTruth
from baleen.core.types import (
    Candidate,
    ComponentSpec,
    Context,
    DiscoveryResult,
    Evaluation,
    Feedback,
    FeedbackPolicy,
    PoolEntry,
    QueryMeta,
    Split,
)
from baleen.data.recorder import RunRecorder
from baleen.data.splits import (
    SplitAssignment,
    component_category_split,
    pooled_category_split,
    temporal_category_split,
)
from baleen.data.store import (
    OBSERVATION_SCHEMA,
    TRUTH_SCHEMA,
    observations_frame,
    summarize_observations,
    truth_frame,
)
from baleen.data.validation import validate
from baleen.environments.lexicon import (
    V2_POOLS_PATH,
    V3_POOLS_PATH,
    file_sha256,
    load_category_pools,
)
from baleen.evaluation import oracle
from baleen.evaluation.config import ExperimentConfig, LabeledSpec
from baleen.evaluation.metrics import (
    EpisodeMetrics,
    TruthQuery,
    diversity,
    episode_metrics,
    regret_vs,
)
from baleen.evaluation.registration import check_launch_seeds, sealed_confirmatory_ids
from baleen.evaluation.selection import answer_aware_order, diversify_pool
from baleen.evaluation.stats import cluster_bootstrap_mean

STATIC_POLICY = "static"
STATIC_POLICY_VERSION = "prefix-v1"
MAX_ACTIONS_PER_QUESTION = 10_000
_CACHE_LIMIT = 4


class LeakageError(RuntimeError):
    """Training data touched an environment outside the training split."""


# ---------------------------------------------------------------------------- plugins


def prepare_plugins(cfg: ExperimentConfig) -> None:
    """Run component registrations (idempotent; also called inside each spawned worker)."""
    if cfg.load_plugins:
        from baleen.plugins import load_all

        load_all()
    for module in cfg.plugin_modules:
        importlib.import_module(module)


def check_components(cfg: ExperimentConfig) -> None:
    """Fail fast on unknown registry names before any work starts."""
    FAMILIES.get(cfg.family.name)
    for method in cfg.discovery.methods:
        DISCOVERY.get(method.name)
    if cfg.reward_model is not None:
        REWARD_MODELS.get(cfg.reward_model.name)
    for policy in cfg.policies:
        POLICIES.get(policy.name)


# ---------------------------------------------------------------------------- environments


@dataclass(frozen=True)
class SplitEnvironments:
    """The matched environments of one (variant, partition)."""

    variant_index: int
    variant_label: str
    partition: int
    world_seed: int
    split: SplitAssignment
    train: list[Environment]
    val: list[Environment]
    test: list[Environment]
    instance_seeds: dict[str, int]
    categories: dict[str, list[str]]

    def all_envs(self) -> list[Environment]:
        return [*self.train, *self.val, *self.test]

    def feedback_policies(self) -> dict[str, FeedbackPolicy]:
        out = {}
        for env in self.all_envs():
            out[env.env_id] = env.feedback_policy
        return out


def _choose_categories(pool: Sequence[str], k: int | None, rng: np.random.Generator) -> list[str]:
    if k is None:
        return list(pool)
    if k > len(pool):
        raise ValueError(f"questions_per_env={k} exceeds the {len(pool)} categories of the split")
    chosen = rng.choice(len(pool), size=k, replace=False)
    out = []
    for index in chosen:
        out.append(pool[int(index)])
    return sorted(out)


def seed_key(cfg: ExperimentConfig, label: str) -> str:
    """The variant component of seed derivations.

    ``seed_scope: variant`` (default, session 1) keys every RNG by the variant label, so variants
    are independent draws. ``seed_scope: partition`` shares worlds, splits, environment instances
    and discovery/test streams across variants (e.g. f4 doses), giving a paired dose comparison.
    """
    if cfg.seed_scope == "partition":
        return "shared-across-variants"
    return label


def load_verified_pools(path: str | Path) -> dict[str, Any]:
    """Read a pools file and verify it (Agent E2 review 5.1/3.4).

    - The sealed format (``dev_sha256``, ``confirmatory_sha256`` and ``lexicon_sha256``) goes
      through ``load_category_pools``. That checks the id hashes, the lexicon hash, sortedness and
      that every id is in the lexicon.
    - Any pools file must also have disjoint ``dev`` and ``confirmatory`` lists.
    - A sealed pools file (v2 or v3), or any file listing a sealed confirmatory id (a copy), must
      carry its hash fields, so a stripped copy cannot skip verification (round-2 review N8).
    """
    body = json.loads(Path(str(path)).read_text())
    sealed_keys = "dev_sha256" in body and "confirmatory_sha256" in body and "lexicon_sha256" in body
    if not sealed_keys:
        resolved = Path(str(path)).resolve()
        is_sealed = False
        for sealed_path in (V2_POOLS_PATH, V3_POOLS_PATH):
            if resolved == sealed_path.resolve():
                is_sealed = True
        listed = set(body.get("dev", [])) | set(body.get("confirmatory", []))
        if listed & sealed_confirmatory_ids():
            is_sealed = True
        if is_sealed:
            raise ValueError(f"{path} is or copies a sealed pools file but lacks its hash fields (round-2 review N8)")
    if sealed_keys:
        load_category_pools(path)
    if set(body["dev"]) & set(body["confirmatory"]):
        raise ValueError(f"{path}: dev and confirmatory pools overlap")
    return body


def _pooled_split(cfg: ExperimentConfig, universe: dict[str, frozenset[str]], label: str, partition: int) -> SplitAssignment:
    """Dev-pool train/val plus a disjoint confirmatory-pool test slice for this partition."""
    pools = load_verified_pools(str(cfg.category_pools))
    dev: dict[str, frozenset[str]] = {}
    for cid in pools["dev"]:
        if cid in universe:
            dev[cid] = universe[cid]
    confirmatory: dict[str, frozenset[str]] = {}
    for cid in pools["confirmatory"]:
        if cid in universe:
            confirmatory[cid] = universe[cid]
    fractions = cfg.split_fractions
    return pooled_category_split(
        dev,
        confirmatory,
        partition=partition,
        test_per_partition=int(cfg.test_categories_per_partition or 0),
        train_val_fractions=(fractions[0], fractions[1]),
        seed=derive_seed(cfg.root_seed, "split", seed_key(cfg, label), partition),
        slice_seed=derive_seed(cfg.test_seed, "test_slices", seed_key(cfg, label)),
        against=tuple(cfg.near_duplicate_against),
    )


def build_split_environments(cfg: ExperimentConfig, variant_index: int, partition: int) -> SplitEnvironments:
    """Universe -> component category split -> independent environment instances per split."""
    label = cfg.variant_labels()[variant_index]
    family: EnvironmentFamily = FAMILIES.build(cfg.variant_family(variant_index))
    world_seed = derive_seed(cfg.root_seed, "world", seed_key(cfg, label), partition)
    universe = family.universe(world_seed)
    if cfg.split_mode == "pooled":
        split = _pooled_split(cfg, universe, label, partition)
    elif cfg.split_mode == "temporal":
        assert cfg.temporal_split is not None
        all_dates = family.category_dates(world_seed)
        dates: dict[str, str] = {}
        for cid in universe:
            dates[cid] = all_dates[cid]
        split = temporal_category_split(
            dates,
            val_from=cfg.temporal_split.val_from,
            test_from=cfg.temporal_split.test_from,
            partition=partition,
            test_per_partition=cfg.test_categories_per_partition,
            slice_seed=derive_seed(cfg.test_seed, "test_slices", seed_key(cfg, label)),
        )
    else:
        split = component_category_split(
            universe,
            cfg.split_fractions,
            seed=derive_seed(cfg.root_seed, "split", seed_key(cfg, label), partition),
            against=tuple(cfg.near_duplicate_against),
        )
    built: dict[str, list[Environment]] = {"train": [], "val": [], "test": []}
    instance_seeds: dict[str, int] = {}
    categories: dict[str, list[str]] = {}
    counts: list[tuple[Split, int]] = [("train", cfg.n_envs.train), ("val", cfg.n_envs.val), ("test", cfg.n_envs.test)]
    near_duplicates: set[str] = set()
    for members in split.dropped_test_members.values():
        for member in members:
            near_duplicates.add(member)
    test_exclusions = frozenset(near_duplicates)
    for split_name, count in counts:
        branch_root = cfg.test_seed if split_name == "test" else cfg.root_seed
        exclusions: frozenset[str] = frozenset()
        if split_name == "test":
            exclusions = test_exclusions
        split_categories = split.categories(split_name)
        if count > 0 and not split_categories:
            raise ValueError(f"split '{split_name}' has no categories for variant {label!r}, partition {partition}")
        for i in range(count):
            env_id = f"v{variant_index}-p{partition}-{split_name}-{i:03d}"
            instance_seed = derive_seed(branch_root, "instance", seed_key(cfg, label), partition, split_name, i)
            rng = make_rng(branch_root, "env_categories", seed_key(cfg, label), partition, split_name, i)
            chosen = _choose_categories(split_categories, cfg.questions_per_env, rng)
            env = family.make_environment(
                env_id=env_id,
                split=split_name,
                category_ids=chosen,
                instance_seed=instance_seed,
                world_seed=world_seed,
                exclude_members=exclusions,
            )
            built[split_name].append(env)
            instance_seeds[env_id] = instance_seed
            categories[env_id] = chosen
    return SplitEnvironments(
        variant_index=variant_index,
        variant_label=label,
        partition=partition,
        world_seed=world_seed,
        split=split,
        train=built["train"],
        val=built["val"],
        test=built["test"],
        instance_seeds=instance_seeds,
        categories=categories,
    )


_ENV_CACHE: dict[tuple[str, int, int], SplitEnvironments] = {}


def _cached_split_environments(cfg: ExperimentConfig, variant_index: int, partition: int) -> SplitEnvironments:
    key = (cfg.config_hash(), variant_index, partition)
    if key not in _ENV_CACHE:
        if len(_ENV_CACHE) >= _CACHE_LIMIT:
            _ENV_CACHE.clear()
        _ENV_CACHE[key] = build_split_environments(cfg, variant_index, partition)
    return _ENV_CACHE[key]


def environment_fingerprint(env: Environment) -> str:
    """A stable hash of an environment's observable and hidden definition (evaluator-only)."""
    parts: list[object] = [
        env.env_id,
        env.family,
        env.split,
        env.salt,
        env.feedback_policy.model_dump_json(),
        json.dumps(env._hidden_spec(), sort_keys=True, default=str),
    ]
    for context in env.contexts():
        parts.append(context.question_id)
        parts.append(context.question_text)
        records = sorted(env._answer_pool(context.question_id), key=lambda r: (r.canonical_id, r.canonical_text))
        for record in records:
            parts.append(record.canonical_id)
            parts.append(record.canonical_text)
            parts.append(repr(float(record.raw_reward)))
    return stable_hex(*parts, n_bytes=16)


# ---------------------------------------------------------------------------- unit keys


def unit_id_for(variant_label: str, partition: int, method_label: str, budget: int, discovery_seed: int) -> str:
    return f"{variant_label}|p{partition}|{method_label}|D{budget}|s{discovery_seed}"


class UnitKey(BaseModel):
    model_config = ConfigDict(frozen=True)

    experiment: str
    variant_index: int
    variant_label: str
    partition: int
    method_index: int
    method_label: str
    budget: int
    discovery_seed: int

    @property
    def unit_id(self) -> str:
        return unit_id_for(self.variant_label, self.partition, self.method_label, self.budget, self.discovery_seed)

    def sort_key(self) -> tuple[int, int, int, int, int]:
        return (self.variant_index, self.partition, self.method_index, self.budget, self.discovery_seed)

    @classmethod
    def for_unit(
        cls,
        cfg: ExperimentConfig,
        *,
        variant_index: int,
        partition: int,
        method_index: int,
        budget: int,
        discovery_seed: int,
    ) -> UnitKey:
        return cls(
            experiment=cfg.name,
            variant_index=variant_index,
            variant_label=cfg.variant_labels()[variant_index],
            partition=partition,
            method_index=method_index,
            method_label=cfg.discovery.methods[method_index].display,
            budget=budget,
            discovery_seed=discovery_seed,
        )


def plan_units(cfg: ExperimentConfig) -> list[UnitKey]:
    units = []
    for variant_index in range(len(cfg.family_grid)):
        for partition in range(cfg.partitions):
            for method_index in range(len(cfg.discovery.methods)):
                for budget in cfg.discovery.budgets:
                    for seed in range(cfg.discovery.seeds):
                        units.append(
                            UnitKey.for_unit(
                                cfg,
                                variant_index=variant_index,
                                partition=partition,
                                method_index=method_index,
                                budget=budget,
                                discovery_seed=seed,
                            )
                        )
    units.sort(key=lambda unit: unit.sort_key())
    return units


# ---------------------------------------------------------------------------- recording


class _Capture:
    """Forwards to an optional recorder and keeps the (kind, hidden match) of every query."""

    def __init__(self, inner: Recorder | None) -> None:
        self.inner = inner
        self.queries: list[TruthQuery] = []
        # Agent-observable rerank feedback (opaque answer ids), for deployment_rule: answer_aware.
        self.rerank_feedback: list[tuple[str, str, bool, str | None, float | None]] = []

    def record(self, context: Context, feedback: Feedback, truth: QueryTruth, meta: QueryMeta) -> None:
        canonical_id = None
        raw_reward = None
        if truth.match is not None:
            canonical_id = truth.match.canonical_id
            raw_reward = float(truth.match.raw_reward)
        self.queries.append(TruthQuery(kind=meta.kind, canonical_id=canonical_id, raw_reward=raw_reward))
        if meta.phase == "rerank":
            self.rerank_feedback.append((f"{meta.env_id}/{context.question_id}", feedback.input_string, bool(feedback.accepted), feedback.answer_id, feedback.reward))
        if self.inner is not None:
            self.inner.record(context, feedback, truth, meta)


# ---------------------------------------------------------------------------- discovery


@dataclass(frozen=True)
class DiscoveryOutcome:
    result: DiscoveryResult
    queries_metered: int
    discovery_answers: frozenset[str]
    rerank_feedback: tuple[tuple[str, str, bool, str | None, float | None], ...] = ()


def run_discovery_unit(
    cfg: ExperimentConfig,
    envs: SplitEnvironments,
    method: LabeledSpec,
    budget: int,
    discovery_seed: int,
    *,
    recorder: Recorder | None = None,
) -> DiscoveryOutcome:
    """Run one discovery method with budget D on the train/val environments of ``envs``."""
    label = envs.variant_label
    partition = envs.partition
    unit_id = unit_id_for(label, partition, method.display, budget, discovery_seed)
    capture = _Capture(recorder)
    instance = DISCOVERY.build(method.component())
    access = DiscoveryAccess(
        envs.train,
        envs.val,
        budget,
        capture,
        make_rng(cfg.root_seed, "discovery_access", seed_key(cfg, label), partition, budget, discovery_seed),
        run_key=f"{unit_id}/disc",
        taint=cfg.taint,
    )
    result = instance.run(access, budget, make_rng(cfg.root_seed, "discovery_method", seed_key(cfg, label), partition, budget, discovery_seed))
    answers = set()
    for query in capture.queries:
        if query.canonical_id is not None:
            answers.add(query.canonical_id)
    return DiscoveryOutcome(result=result, queries_metered=access.used, discovery_answers=frozenset(answers), rerank_feedback=tuple(capture.rerank_feedback))


def training_evaluations(
    outcome: DiscoveryOutcome,
    envs: SplitEnvironments,
    phases: Sequence[str] = ("discovery",),
) -> list[Evaluation]:
    """The unit's evaluations in ``phases``; raises on any split violation.

    ``discovery`` evaluations must come from TRAIN environments and ``rerank`` evaluations from
    VALIDATION environments. Nothing from a test environment can ever enter model fitting.
    """
    allowed_ids: dict[str, set[str]] = {"discovery": set(), "rerank": set()}
    for env in envs.train:
        allowed_ids["discovery"].add(env.env_id)
    for env in envs.val:
        allowed_ids["rerank"].add(env.env_id)
    test_ids = set()
    for env in envs.test:
        test_ids.add(env.env_id)
    out = []
    for evaluation in outcome.result.evaluations:
        if evaluation.env_id in test_ids:
            raise LeakageError(f"evaluation on test environment {evaluation.env_id} reached model fitting")
        if evaluation.phase not in phases:
            continue
        if evaluation.phase not in allowed_ids or evaluation.env_id not in allowed_ids[evaluation.phase]:
            raise LeakageError(f"{evaluation.phase} evaluation on wrong-split environment {evaluation.env_id}")
        out.append(evaluation)
    return out


def fit_reward_model(
    cfg: ExperimentConfig,
    envs: SplitEnvironments,
    outcome: DiscoveryOutcome,
    *,
    seed: int | None = None,
) -> RewardModel | None:
    """Fit ``cfg.reward_model`` on train discovery evaluations.

    When ``seed`` is given and the model factory accepts a ``seed`` keyword that the config
    does not set, a per-unit seed is injected so bootstrap ensembles differ across units.
    """
    if cfg.reward_model is None:
        return None
    spec = cfg.reward_model
    if seed is not None and "seed" not in spec.params:
        factory = REWARD_MODELS.get(spec.name)
        if "seed" in inspect.signature(factory).parameters:
            params = dict(spec.params)
            params["seed"] = seed
            spec = ComponentSpec(name=spec.name, params=params)
    model: RewardModel = REWARD_MODELS.build(spec)
    model.fit(training_evaluations(outcome, envs, cfg.reward_model_phases))
    return model


# ---------------------------------------------------------------------------- test regimes


class EpisodeRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    experiment: str
    variant: str
    variant_index: int
    partition: int
    method: str
    method_index: int
    D: int
    discovery_seed: int
    unit_id: str
    regime: str
    policy: str
    K: int
    K_effective: int
    env_id: str
    question_id: str
    question_order: int
    pool_size: int
    n_queries: int
    n_submissions: int
    n_distinct_answers: int
    episode_score: float
    best_reward: float
    acceptance_rate: float
    reward_per_query: float
    high_rate: float
    high_hit: float
    novel_answer_score: float
    oracle_upper: float | None
    oracle_best_in_pool: float | None
    regret_upper: float | None
    regret_best_in_pool: float | None


def _episode_row(
    unit: UnitKey,
    *,
    regime: str,
    policy: str,
    K: int,
    env: Environment,
    context: Context,
    question_order: int,
    pool_size: int,
    metrics: EpisodeMetrics,
    reachable: dict[str, float] | None,
) -> EpisodeRow:
    upper = None
    best = None
    regret_upper = None
    regret_best = None
    if reachable is not None:
        upper = oracle.answer_upper_bound(env, context.question_id, K)
        best = oracle.best_in_pool_from_reachable(env, reachable, K)
        regret_upper = regret_vs(metrics.episode_score, upper)
        regret_best = regret_vs(metrics.episode_score, best)
    return EpisodeRow(
        experiment=unit.experiment,
        variant=unit.variant_label,
        variant_index=unit.variant_index,
        partition=unit.partition,
        method=unit.method_label,
        method_index=unit.method_index,
        D=unit.budget,
        discovery_seed=unit.discovery_seed,
        unit_id=unit.unit_id,
        regime=regime,
        policy=policy,
        K=K,
        K_effective=max(0, min(K, env.feedback_policy.submissions_per_question, pool_size)),
        env_id=env.env_id,
        question_id=context.question_id,
        question_order=question_order,
        pool_size=pool_size,
        n_queries=metrics.n_queries,
        n_submissions=metrics.n_submissions,
        n_distinct_answers=metrics.n_distinct_answers,
        episode_score=metrics.episode_score,
        best_reward=metrics.best_reward,
        acceptance_rate=metrics.acceptance_rate,
        reward_per_query=metrics.reward_per_query,
        high_rate=metrics.high_rate,
        high_hit=metrics.high_hit,
        novel_answer_score=metrics.novel_answer_score,
        oracle_upper=upper,
        oracle_best_in_pool=best,
        regret_upper=regret_upper,
        regret_best_in_pool=regret_best,
    )


def _pool_strings(pool: Sequence[PoolEntry]) -> list[str]:
    out = []
    for entry in pool:
        out.append(entry.candidate.string)
    return out


@dataclass(frozen=True)
class RankStat:
    n: int
    raw_reward_sum: float
    n_accepted: int


@dataclass(frozen=True)
class StaticTestOutcome:
    rows: list[EpisodeRow]
    rank_stats: dict[int, RankStat]


def run_static_test(
    cfg: ExperimentConfig,
    envs: SplitEnvironments,
    pool: Sequence[PoolEntry],
    *,
    unit: UnitKey,
    recorder: Recorder | None = None,
    discovery_answers: frozenset[str] = frozenset(),
) -> StaticTestOutcome:
    """Submit the pool's first max(K) strings, in order, to every test question.

    Metrics at each K come from the first K submissions. This prefix evaluation is valid
    because the submitted list is fixed. The episode stops early if the pool is shorter.
    """
    k_values = sorted(set(cfg.K))
    k_max = k_values[-1]
    strings = _pool_strings(pool)
    rows: list[EpisodeRow] = []
    totals: dict[int, list[float]] = {}
    for env in envs.test:
        contexts = env.contexts()
        for order, context in enumerate(contexts):
            capture = _Capture(recorder)
            handle = open_episode(
                env,
                context.question_id,
                k_max,
                capture,
                make_rng(cfg.test_seed, "episode", seed_key(cfg, envs.variant_label), envs.partition, env.env_id, context.question_id),
                episode_id=f"{unit.unit_id}/test/{STATIC_POLICY}/{env.env_id}/{context.question_id}",
                phase="test",
                taint=cfg.taint,
            )
            n_submit = min(len(pool), handle.budget_remaining)
            for rank in range(n_submit):
                candidate = pool[rank].candidate
                handle.submit(candidate.string, origin=candidate.origin, parent_ids=candidate.parent_ids)
            for rank in range(n_submit):
                query = capture.queries[rank]
                if rank not in totals:
                    totals[rank] = [0.0, 0.0, 0.0]
                totals[rank][0] += 1.0
                if query.canonical_id is not None:
                    totals[rank][1] += float(query.raw_reward or 0.0)
                    totals[rank][2] += 1.0
            reachable = None
            if cfg.oracles:
                reachable = oracle.reachable_answers(env, context.question_id, strings)
            for K in k_values:
                rows.append(
                    _episode_row(
                        unit,
                        regime="static",
                        policy=STATIC_POLICY,
                        K=K,
                        env=env,
                        context=context,
                        question_order=order,
                        pool_size=len(pool),
                        metrics=episode_metrics(capture.queries, K, discovery_answers=discovery_answers),
                        reachable=reachable,
                    )
                )
    rank_stats = {}
    for rank in sorted(totals):
        values = totals[rank]
        rank_stats[rank] = RankStat(n=int(values[0]), raw_reward_sum=values[1], n_accepted=int(values[2]))
    return StaticTestOutcome(rows=rows, rank_stats=rank_stats)


def question_order(cfg: ExperimentConfig, envs: SplitEnvironments, env: Environment) -> list[Context]:
    """Seeded question order for a deployment run; identical across methods, policies and K."""
    contexts = env.contexts()
    rng = make_rng(cfg.test_seed, "question_order", seed_key(cfg, envs.variant_label), envs.partition, env.env_id)
    permutation = rng.permutation(len(contexts))
    out = []
    for index in permutation:
        out.append(contexts[int(index)])
    return out


def _drive_question(agent: Policy, handle: EpisodeHandle, by_string: dict[str, Candidate], label: str) -> None:
    steps = 0
    while not handle.done:
        action = agent.select()
        if action.kind == "stop":
            return
        if action.string is None:
            raise ValueError(f"policy {label} returned a {action.kind} action without a string")
        candidate = by_string.get(action.string)
        origin = f"policy:{label}"
        parents: tuple[str, ...] = ()
        if candidate is not None:
            origin = candidate.origin
            parents = candidate.parent_ids
        if action.kind == "submit":
            feedback = handle.submit(action.string, origin=origin, parent_ids=parents)
        else:
            feedback = handle.probe(action.string, origin=origin, parent_ids=parents)
        agent.observe(feedback)
        steps += 1
        if steps > MAX_ACTIONS_PER_QUESTION:
            raise RuntimeError(f"policy {label} exceeded {MAX_ACTIONS_PER_QUESTION} actions on one question")


def run_adaptive_test(
    cfg: ExperimentConfig,
    envs: SplitEnvironments,
    pool: Sequence[PoolEntry],
    model: RewardModel | None,
    policy: LabeledSpec,
    K: int,
    *,
    unit: UnitKey,
    recorder: Recorder | None = None,
    discovery_answers: frozenset[str] = frozenset(),
) -> list[EpisodeRow]:
    """One deployment run per test environment: a fresh policy, questions in seeded order."""
    by_string: dict[str, Candidate] = {}
    for entry in pool:
        if entry.candidate.string not in by_string:
            by_string[entry.candidate.string] = entry.candidate
    strings = _pool_strings(pool)
    rows: list[EpisodeRow] = []
    for env in envs.test:
        agent: Policy = POLICIES.build(policy.component())
        agent.begin_run(
            list(pool),
            model,
            make_rng(cfg.test_seed, "policy", seed_key(cfg, envs.variant_label), envs.partition, unit.budget, unit.discovery_seed, env.env_id),
        )
        for position, context in enumerate(question_order(cfg, envs, env)):
            capture = _Capture(recorder)
            handle = open_episode(
                env,
                context.question_id,
                K,
                capture,
                make_rng(cfg.test_seed, "episode", seed_key(cfg, envs.variant_label), envs.partition, env.env_id, context.question_id),
                episode_id=f"{unit.unit_id}/test/{policy.display}/K{K}/{env.env_id}/{context.question_id}",
                phase="test",
                taint=cfg.taint,
            )
            agent.begin_question(context, handle.budget_remaining)
            _drive_question(agent, handle, by_string, policy.display)
            agent.end_question()
            reachable = None
            if cfg.oracles:
                reachable = oracle.reachable_answers(env, context.question_id, strings)
            rows.append(
                _episode_row(
                    unit,
                    regime="adaptive",
                    policy=policy.display,
                    K=K,
                    env=env,
                    context=context,
                    question_order=position,
                    pool_size=len(pool),
                    metrics=episode_metrics(capture.queries, None, discovery_answers=discovery_answers),
                    reachable=reachable,
                )
            )
        agent.end_run()
    return rows


# ---------------------------------------------------------------------------- unit execution


@dataclass(frozen=True)
class UnitTask:
    cfg: ExperimentConfig
    unit: UnitKey
    index: int
    shard_dir: str


@dataclass(frozen=True)
class UnitResult:
    unit: UnitKey
    episode_rows: list[dict[str, Any]]
    discovery_rows: list[dict[str, Any]]
    environment_rows: list[dict[str, Any]]
    split_manifest: dict[str, Any]
    queries_metered: int
    queries_reported: int
    validation_errors: int
    validation_messages: list[str]
    n_observations: int
    obs_shard: str
    truth_shard: str


def _pool_is_sorted(pool: Sequence[PoolEntry]) -> bool:
    for i in range(1, len(pool)):
        if pool[i].selection_score > pool[i - 1].selection_score:
            return False
    return True


def _discovery_rows(
    cfg: ExperimentConfig,
    unit: UnitKey,
    outcome: DiscoveryOutcome,
    rank_stats: dict[int, RankStat],
    validation_errors: int,
    *,
    deployed: Sequence[PoolEntry] | None = None,
) -> list[dict[str, Any]]:
    """Rows in DEPLOYED order (after ``pool_diversity_radius``), so ranks match ``rank_stats``."""
    discovered = outcome.result.pool
    pool = list(discovered) if deployed is None else list(deployed)
    evaluations = outcome.result.evaluations
    n_discovery = 0
    n_rerank = 0
    for evaluation in evaluations:
        if evaluation.phase == "discovery":
            n_discovery += 1
        elif evaluation.phase == "rerank":
            n_rerank += 1
    deployed = []
    for index in range(min(max(cfg.K), len(pool))):
        deployed.append(pool[index].candidate.string)
    spread = diversity(deployed)
    base: dict[str, Any] = {
        "experiment": unit.experiment,
        "variant": unit.variant_label,
        "variant_index": unit.variant_index,
        "partition": unit.partition,
        "method": unit.method_label,
        "method_index": unit.method_index,
        "D": unit.budget,
        "discovery_seed": unit.discovery_seed,
        "unit_id": unit.unit_id,
        "queries_metered": outcome.queries_metered,
        "queries_reported": outcome.result.queries_used,
        "within_budget": outcome.queries_metered <= unit.budget,
        "reported_matches_metered": outcome.result.queries_used == outcome.queries_metered,
        "n_evaluations": len(evaluations),
        "n_discovery_evaluations": n_discovery,
        "n_rerank_evaluations": n_rerank,
        "pool_size": len(pool),
        "pool_sorted": _pool_is_sorted(discovered),
        "pool_diversity_radius": cfg.pool_diversity_radius,
        "diversity_mean_edit": spread.mean_edit_distance,
        "diversity_edit1_families": spread.n_edit1_families,
        "validation_errors": validation_errors,
    }
    empty_entry: dict[str, Any] = {
        "rank": None,
        "string": None,
        "origin": None,
        "parent_ids": None,
        "cid": None,
        "n_train": None,
        "train_mean": None,
        "train_accept_rate": None,
        "n_val": None,
        "val_mean": None,
        "val_accept_rate": None,
        "selection_score": None,
        "test_n": None,
        "test_mean_raw": None,
        "test_accept_rate": None,
    }
    top = min(cfg.report_top_n, len(pool))
    if top == 0:
        row = dict(base)
        row.update(empty_entry)
        return [row]
    rows = []
    for rank in range(top):
        entry = pool[rank]
        row = dict(base)
        row.update(empty_entry)
        row["rank"] = rank
        row["string"] = entry.candidate.string
        row["origin"] = entry.candidate.origin
        row["parent_ids"] = ";".join(entry.candidate.parent_ids)
        row["cid"] = entry.candidate.cid
        row["n_train"] = entry.n_train
        row["train_mean"] = entry.train_mean
        row["train_accept_rate"] = entry.train_accept_rate
        row["n_val"] = entry.n_val
        row["val_mean"] = entry.val_mean
        row["val_accept_rate"] = entry.val_accept_rate
        row["selection_score"] = entry.selection_score
        if rank in rank_stats and rank_stats[rank].n > 0:
            stat = rank_stats[rank]
            row["test_n"] = stat.n
            row["test_mean_raw"] = stat.raw_reward_sum / stat.n
            row["test_accept_rate"] = stat.n_accepted / stat.n
        rows.append(row)
    return rows


def _environment_rows(envs: SplitEnvironments) -> list[dict[str, Any]]:
    rows = []
    for env in envs.all_envs():
        rows.append(
            {
                "variant": envs.variant_label,
                "variant_index": envs.variant_index,
                "partition": envs.partition,
                "split": env.split,
                "env_id": env.env_id,
                "instance_seed": str(envs.instance_seeds[env.env_id]),
                "world_seed": str(envs.world_seed),
                "n_questions": len(env.contexts()),
                "category_ids": ";".join(envs.categories[env.env_id]),
                "fingerprint": environment_fingerprint(env),
                "split_sha256": envs.split.sha256,
            }
        )
    return rows


def execute_unit(task: UnitTask) -> UnitResult:
    """Discovery -> model fit -> test regime for one unit. Top-level and spawn-safe."""
    cfg = task.cfg
    unit = task.unit
    prepare_plugins(cfg)
    envs = _cached_split_environments(cfg, unit.variant_index, unit.partition)
    method = cfg.discovery.methods[unit.method_index]
    recorder = RunRecorder(run_id=cfg.name, unit_id=unit.unit_id)
    recorder.set_metadata(policy_name=f"discovery:{method.display}", policy_version=method.version(), model_checkpoint=None)
    outcome = run_discovery_unit(cfg, envs, method, unit.budget, unit.discovery_seed, recorder=recorder)
    model = fit_reward_model(
        cfg, envs, outcome, seed=derive_seed(cfg.root_seed, "reward_model", unit.unit_id)
    )
    checkpoint = None
    if model is not None:
        checkpoint = model.checkpoint_id()
    pool = diversify_pool(outcome.result.pool, cfg.pool_diversity_radius, ngram=cfg.pool_diversity_ngram)
    if cfg.deployment_rule == "answer_aware":
        top = 0
        for k in cfg.K:
            top = max(top, k)
        pool = answer_aware_order(pool, outcome.rerank_feedback, top=top)
    rows: list[EpisodeRow] = []
    rank_stats: dict[int, RankStat] = {}
    if cfg.regime == "static":
        recorder.set_metadata(policy_name=STATIC_POLICY, policy_version=STATIC_POLICY_VERSION, model_checkpoint=checkpoint)
        static = run_static_test(
            cfg, envs, pool, unit=unit, recorder=recorder, discovery_answers=outcome.discovery_answers
        )
        rows = static.rows
        rank_stats = static.rank_stats
    else:
        for policy in cfg.policies:
            for K in sorted(set(cfg.K)):
                recorder.set_metadata(policy_name=policy.display, policy_version=policy.version(), model_checkpoint=checkpoint)
                rows.extend(
                    run_adaptive_test(
                        cfg,
                        envs,
                        pool,
                        model,
                        policy,
                        K,
                        unit=unit,
                        recorder=recorder,
                        discovery_answers=outcome.discovery_answers,
                    )
                )
    report = validate(recorder.observations, truths=recorder.truths, policies=envs.feedback_policies())
    messages = []
    for issue in report.issues[:20]:
        messages.append(f"{unit.unit_id}: {issue.check}: {issue.message} (episode={issue.episode_id})")
    shard_stem = f"{task.index:06d}-{stable_hex(unit.unit_id)}"
    obs_shard = Path(task.shard_dir) / f"{shard_stem}.obs.parquet"
    truth_shard = Path(task.shard_dir) / f"{shard_stem}.truth.parquet"
    observations_frame(recorder.observations).write_parquet(obs_shard, compression="zstd")
    truth_frame(recorder.truths).write_parquet(truth_shard, compression="zstd")
    episode_dicts = []
    for row in rows:
        episode_dicts.append(row.model_dump())
    return UnitResult(
        unit=unit,
        episode_rows=episode_dicts,
        discovery_rows=_discovery_rows(cfg, unit, outcome, rank_stats, len(report.issues), deployed=pool),
        environment_rows=_environment_rows(envs),
        split_manifest=envs.split.manifest(),
        queries_metered=outcome.queries_metered,
        queries_reported=outcome.result.queries_used,
        validation_errors=len(report.issues),
        validation_messages=messages,
        n_observations=len(recorder.observations),
        obs_shard=str(obs_shard),
        truth_shard=str(truth_shard),
    )


def _execute(tasks: list[UnitTask], n_workers: int) -> list[UnitResult]:
    if n_workers <= 1 or len(tasks) <= 1:
        results = []
        for task in tasks:
            results.append(execute_unit(task))
        return results
    context = multiprocessing.get_context("spawn")
    executor = ProcessPoolExecutor(max_workers=min(n_workers, len(tasks)), mp_context=context)
    try:
        futures = []
        for task in tasks:
            futures.append(executor.submit(execute_unit, task))
        results = []
        for future in futures:
            results.append(future.result())
    except BaseException:
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    executor.shutdown(wait=True)
    return results


# ---------------------------------------------------------------------------- outputs

EPISODE_SCHEMA: dict[str, pl.DataType] = {
    "experiment": pl.String(),
    "variant": pl.String(),
    "variant_index": pl.Int64(),
    "partition": pl.Int64(),
    "method": pl.String(),
    "method_index": pl.Int64(),
    "D": pl.Int64(),
    "discovery_seed": pl.Int64(),
    "unit_id": pl.String(),
    "regime": pl.String(),
    "policy": pl.String(),
    "K": pl.Int64(),
    "K_effective": pl.Int64(),
    "env_id": pl.String(),
    "question_id": pl.String(),
    "question_order": pl.Int64(),
    "pool_size": pl.Int64(),
    "n_queries": pl.Int64(),
    "n_submissions": pl.Int64(),
    "n_distinct_answers": pl.Int64(),
    "episode_score": pl.Float64(),
    "best_reward": pl.Float64(),
    "acceptance_rate": pl.Float64(),
    "reward_per_query": pl.Float64(),
    "high_rate": pl.Float64(),
    "high_hit": pl.Float64(),
    "novel_answer_score": pl.Float64(),
    "oracle_upper": pl.Float64(),
    "oracle_best_in_pool": pl.Float64(),
    "regret_upper": pl.Float64(),
    "regret_best_in_pool": pl.Float64(),
}

DISCOVERY_SCHEMA: dict[str, pl.DataType] = {
    "experiment": pl.String(),
    "variant": pl.String(),
    "variant_index": pl.Int64(),
    "partition": pl.Int64(),
    "method": pl.String(),
    "method_index": pl.Int64(),
    "D": pl.Int64(),
    "discovery_seed": pl.Int64(),
    "unit_id": pl.String(),
    "queries_metered": pl.Int64(),
    "queries_reported": pl.Int64(),
    "within_budget": pl.Boolean(),
    "reported_matches_metered": pl.Boolean(),
    "n_evaluations": pl.Int64(),
    "n_discovery_evaluations": pl.Int64(),
    "n_rerank_evaluations": pl.Int64(),
    "pool_size": pl.Int64(),
    "pool_sorted": pl.Boolean(),
    "diversity_mean_edit": pl.Float64(),
    "diversity_edit1_families": pl.Int64(),
    "validation_errors": pl.Int64(),
    "rank": pl.Int64(),
    "string": pl.String(),
    "origin": pl.String(),
    "parent_ids": pl.String(),
    "cid": pl.String(),
    "n_train": pl.Int64(),
    "train_mean": pl.Float64(),
    "train_accept_rate": pl.Float64(),
    "n_val": pl.Int64(),
    "val_mean": pl.Float64(),
    "val_accept_rate": pl.Float64(),
    "selection_score": pl.Float64(),
    "test_n": pl.Int64(),
    "test_mean_raw": pl.Float64(),
    "test_accept_rate": pl.Float64(),
}

ENVIRONMENT_SCHEMA: dict[str, pl.DataType] = {
    "variant": pl.String(),
    "variant_index": pl.Int64(),
    "partition": pl.Int64(),
    "split": pl.String(),
    "env_id": pl.String(),
    "instance_seed": pl.String(),
    "world_seed": pl.String(),
    "n_questions": pl.Int64(),
    "category_ids": pl.String(),
    "fingerprint": pl.String(),
    "split_sha256": pl.String(),
}

SUMMARY_KEYS: list[str] = ["variant", "variant_index", "method", "method_index", "D", "regime", "policy", "K"]
SUMMARY_METRICS: tuple[str, ...] = (
    "episode_score",
    "best_reward",
    "acceptance_rate",
    "reward_per_query",
    "high_rate",
    "high_hit",
    "novel_answer_score",
    "n_submissions",
    "regret_upper",
    "regret_best_in_pool",
)


def _summary_schema() -> dict[str, pl.DataType]:
    schema: dict[str, pl.DataType] = {"experiment": pl.String()}
    for key in SUMMARY_KEYS:
        schema[key] = EPISODE_SCHEMA[key]
    schema["n_units"] = pl.Int64()
    schema["n_partitions"] = pl.Int64()
    schema["n_envs"] = pl.Int64()
    schema["n_episodes"] = pl.Int64()
    for metric in SUMMARY_METRICS:
        schema[f"{metric}_mean"] = pl.Float64()
        schema[f"{metric}_lo"] = pl.Float64()
        schema[f"{metric}_hi"] = pl.Float64()
    return schema


def summarize_episodes(episodes: pl.DataFrame, *, experiment: str, root_seed: int, n_boot: int) -> pl.DataFrame:
    """Per (variant, method, D, regime, policy, K): mean and 95% hierarchical cluster-bootstrap CI.

    Leaves are (partition, env_id): questions and discovery seeds within a test environment
    are averaged before resampling partitions, then environments within partitions.
    """
    rows = []
    if episodes.height > 0:
        for part in episodes.partition_by(SUMMARY_KEYS, maintain_order=True):
            first = part.row(0, named=True)
            row: dict[str, Any] = {"experiment": experiment}
            for key in SUMMARY_KEYS:
                row[key] = first[key]
            row["n_units"] = part["unit_id"].n_unique()
            row["n_partitions"] = part["partition"].n_unique()
            row["n_envs"] = part.select(["partition", "env_id"]).unique().height
            row["n_episodes"] = part.height
            for metric in SUMMARY_METRICS:
                seed = derive_seed(
                    root_seed, "summary", first["variant"], first["method"], first["D"], first["policy"], first["K"], metric
                )
                result = cluster_bootstrap_mean(part, metric, clusters=("partition", "env_id"), n=n_boot, seed=seed)
                row[f"{metric}_mean"] = result.mean
                row[f"{metric}_lo"] = result.lo
                row[f"{metric}_hi"] = result.hi
            rows.append(row)
    frame = pl.DataFrame(rows, schema=_summary_schema())
    # Polars' parallel group-by can change floating-point summation order between runs, which
    # perturbs the last bit of leaf means. Round aggregated floats so summaries are byte-stable.
    frame = frame.with_columns(pl.col(pl.Float64).round(12))
    return frame.sort(["variant_index", "method_index", "D", "policy", "K"], maintain_order=True)


def _merge_shards(paths: list[str], out: Path, schema: dict[str, pl.DataType]) -> None:
    if not paths:
        pl.DataFrame([], schema=schema).write_parquet(out, compression="zstd")
        return
    scans = []
    for path in paths:
        scans.append(pl.scan_parquet(path))
    pl.concat(scans, how="vertical").sink_parquet(out, compression="zstd")


# ---------------------------------------------------------------------------- provenance


class GitState(BaseModel):
    available: bool
    sha: str | None
    dirty: bool | None
    dirty_paths: list[str]


GitRunner = Callable[[list[str]], tuple[int, str]]


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _subprocess_git(repo_root: Path) -> GitRunner:
    def run(args: list[str]) -> tuple[int, str]:
        try:
            completed = subprocess.run(
                ["git", "-C", str(repo_root), *args], capture_output=True, text=True, timeout=30, check=False
            )
        except (OSError, subprocess.TimeoutExpired):
            return 127, ""
        return completed.returncode, completed.stdout

    return run


def git_state(repo_root: Path, runner: GitRunner | None = None) -> GitState:
    """Read-only git provenance: HEAD sha and a dirty flag over ``src/``, ``configs/`` and ``scripts/``."""
    run = runner if runner is not None else _subprocess_git(repo_root)
    code, out = run(["rev-parse", "HEAD"])
    if code != 0:
        return GitState(available=False, sha=None, dirty=None, dirty_paths=[])
    code, status = run(["status", "--porcelain", "--untracked-files=all", "--", "src", "configs", "scripts"])
    if code != 0:
        return GitState(available=True, sha=out.strip(), dirty=None, dirty_paths=[])
    paths = []
    for line in status.splitlines():
        if line.strip() != "":
            paths.append(line.strip())
    return GitState(available=True, sha=out.strip(), dirty=len(paths) > 0, dirty_paths=paths[:50])


_PACKAGES = (
    "baleen",
    "numpy",
    "scipy",
    "scikit-learn",
    "polars",
    "pydantic",
    "matplotlib",
    "pyyaml",
    "rapidfuzz",
    "jellyfish",
    "wordfreq",
    "wn",
)


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


class ValidationSummary(BaseModel):
    errors: int
    units_with_errors: int
    duplicate_observation_ids: int
    messages: list[str]


class BudgetSummary(BaseModel):
    all_within_budget: bool
    all_reported_match_metered: bool
    max_queries_metered: int


class RunManifest(BaseModel):
    experiment: str
    config_hash: str
    git: GitState
    packages: dict[str, str | None]
    python: str
    platform: str
    seeds: dict[str, Any]
    n_units: int
    n_workers: int
    n_observations: int
    started_at: str
    finished_at: str
    validation: ValidationSummary
    budget: BudgetSummary
    splits: list[dict[str, Any]]
    outputs: list[str]
    category_pools_sha256: str | None = None  # sha256 of the pools file actually read (review 5.1)
    # sha256 of every output file (except the manifest itself): the integrity anchor for analysis
    # of gitignored outputs such as episodes.csv (round-2 review N2).
    output_sha256: dict[str, str] = {}


HASHED_OUTPUTS = (
    "config.yaml",
    "episodes.csv",
    "summary.csv",
    "discovery.csv",
    "environments.csv",
    "splits.json",
    "observations_summary.csv",
    "raw/observations.parquet",
    "raw/truth.parquet",
)


def _output_digests(out: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for name in HASHED_OUTPUTS:
        path = out / name
        if path.exists():
            digests[name] = file_sha256(path)
    return digests


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _check_matched_environments(results: Sequence[UnitResult]) -> dict[tuple[int, int], UnitResult]:
    first_by_cell: dict[tuple[int, int], UnitResult] = {}
    for result in results:
        cell = (result.unit.variant_index, result.unit.partition)
        if cell not in first_by_cell:
            first_by_cell[cell] = result
            continue
        reference = first_by_cell[cell]
        if result.environment_rows != reference.environment_rows:
            raise RuntimeError(f"unit {result.unit.unit_id} saw different environments than {reference.unit.unit_id}")
    return first_by_cell


def run_experiment(
    cfg: ExperimentConfig,
    out_dir: Path | None = None,
    *,
    n_workers: int | None = None,
    overwrite: bool = False,
) -> RunManifest:
    """Run every unit of ``cfg`` and write results under ``out_dir`` (default ``results/<name>``)."""
    check_launch_seeds(cfg.name, cfg.category_pools, cfg.root_seed, cfg.test_seed)
    if n_workers is not None:
        cfg = cfg.model_copy(update={"n_workers": n_workers})
    out = Path(out_dir) if out_dir is not None else Path("results") / cfg.name
    if (out / "manifest.json").exists() and not overwrite:
        raise FileExistsError(f"{out / 'manifest.json'} exists; pass overwrite=True to replace these results")
    started_at = _now()
    git = git_state(default_repo_root())
    prepare_plugins(cfg)
    check_components(cfg)

    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw"
    shard_dir = raw / "units"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True)
    cfg.to_yaml(out / "config.yaml")

    tasks = []
    for index, unit in enumerate(plan_units(cfg)):
        tasks.append(UnitTask(cfg=cfg, unit=unit, index=index, shard_dir=str(shard_dir)))
    results = _execute(tasks, cfg.n_workers)
    results.sort(key=lambda result: result.unit.sort_key())
    first_by_cell = _check_matched_environments(results)

    episode_rows: list[dict[str, Any]] = []
    discovery_rows: list[dict[str, Any]] = []
    obs_shards: list[str] = []
    truth_shards: list[str] = []
    messages: list[str] = []
    total_errors = 0
    units_with_errors = 0
    n_observations = 0
    for result in results:
        episode_rows.extend(result.episode_rows)
        discovery_rows.extend(result.discovery_rows)
        obs_shards.append(result.obs_shard)
        truth_shards.append(result.truth_shard)
        n_observations += result.n_observations
        total_errors += result.validation_errors
        if result.validation_errors > 0:
            units_with_errors += 1
            messages.extend(result.validation_messages)

    environment_rows: list[dict[str, Any]] = []
    splits_payload: list[dict[str, Any]] = []
    split_summaries: list[dict[str, Any]] = []
    for cell in sorted(first_by_cell):
        reference = first_by_cell[cell]
        environment_rows.extend(reference.environment_rows)
        manifest = reference.split_manifest
        splits_payload.append(
            {"variant": reference.unit.variant_label, "variant_index": cell[0], "partition": cell[1], "split": manifest}
        )
        counts = {"train": 0, "val": 0, "test": 0}
        for value in manifest["assignment"].values():
            counts[value] += 1
        n_dropped = 0
        for members in manifest["dropped_test_members"].values():
            n_dropped += len(members)
        split_summaries.append(
            {
                "variant": reference.unit.variant_label,
                "partition": cell[1],
                "sha256": manifest["sha256"],
                "n_train": counts["train"],
                "n_val": counts["val"],
                "n_test": counts["test"],
                "n_dropped_test_members": n_dropped,
            }
        )

    episodes = pl.DataFrame(episode_rows, schema=EPISODE_SCHEMA)
    episodes.write_csv(out / "episodes.csv")
    pl.DataFrame(discovery_rows, schema=DISCOVERY_SCHEMA).write_csv(out / "discovery.csv")
    pl.DataFrame(environment_rows, schema=ENVIRONMENT_SCHEMA).write_csv(out / "environments.csv")
    summarize_episodes(episodes, experiment=cfg.name, root_seed=cfg.root_seed, n_boot=cfg.bootstrap_n).write_csv(
        out / "summary.csv"
    )
    (out / "splits.json").write_text(json.dumps(splits_payload, indent=2, sort_keys=True) + "\n")

    observations_path = raw / "observations.parquet"
    truth_path = raw / "truth.parquet"
    _merge_shards(obs_shards, observations_path, OBSERVATION_SCHEMA)
    _merge_shards(truth_shards, truth_path, TRUTH_SCHEMA)
    shutil.rmtree(shard_dir)
    counts_frame = pl.scan_parquet(observations_path).select(
        pl.len().alias("n"), pl.col("observation_id").n_unique().alias("unique")
    ).collect()
    duplicates = int(counts_frame["n"][0]) - int(counts_frame["unique"][0])
    summarize_observations(pl.scan_parquet(observations_path)).write_csv(out / "observations_summary.csv")

    within = True
    reported = True
    max_metered = 0
    for result in results:
        if result.queries_metered > result.unit.budget:
            within = False
        if result.queries_reported != result.queries_metered:
            reported = False
        if result.queries_metered > max_metered:
            max_metered = result.queries_metered

    pools_digest = None
    if cfg.category_pools is not None:
        pools_digest = file_sha256(str(cfg.category_pools))
    manifest = RunManifest(
        experiment=cfg.name,
        category_pools_sha256=pools_digest,
        config_hash=cfg.config_hash(),
        git=git,
        packages=package_versions(),
        python=sys.version.split()[0],
        platform=f"{platform.system()}-{platform.machine()}",
        seeds={
            "root_seed": cfg.root_seed,
            "test_seed": cfg.test_seed,
            "discovery_seeds": list(range(cfg.discovery.seeds)),
        },
        n_units=len(results),
        n_workers=cfg.n_workers,
        n_observations=n_observations,
        started_at=started_at,
        finished_at=_now(),
        validation=ValidationSummary(
            errors=total_errors,
            units_with_errors=units_with_errors,
            duplicate_observation_ids=duplicates,
            messages=messages[:200],
        ),
        budget=BudgetSummary(
            all_within_budget=within, all_reported_match_metered=reported, max_queries_metered=max_metered
        ),
        splits=split_summaries,
        outputs=[
            "config.yaml",
            "manifest.json",
            "episodes.csv",
            "summary.csv",
            "discovery.csv",
            "environments.csv",
            "splits.json",
            "observations_summary.csv",
            "raw/observations.parquet",
            "raw/truth.parquet",
        ],
        output_sha256=_output_digests(out),
    )
    (out / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    return manifest
