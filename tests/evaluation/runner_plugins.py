"""Fake components registered under unique test names for runner tests.

Imported by name (``evaluation.runner_plugins``) through ``ExperimentConfig.plugin_modules``
so that spawned worker processes register them too.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from baleen.core.interfaces import DiscoveryMethod, Environment, EnvironmentFamily
from baleen.core.registry import DISCOVERY, FAMILIES, POLICIES, REWARD_MODELS
from baleen.core.seeding import make_rng
from baleen.core.types import (
    DiscoveryResult,
    Evaluation,
    FeedbackPolicy,
    PoolEntry,
    Split,
    make_evaluation,
)
from fakes import FakeEnvironment, FakePolicy, FakeRewardModel, make_test_candidate

PREFIXES = "defghijklmnopqrstuvwxyz"
SUFFIX_LETTERS = "abc"

# Evaluations passed to SpyRewardModel.fit in this process (n_workers=1 runs only).
FIT_LOG: list[Evaluation] = []


class FakeFamily(EnvironmentFamily):
    """Categories with distinct one-letter prefixes; members are prefix + 2 letters of 'abc'."""

    name = "test.fake_family"

    def __init__(
        self,
        n_categories: int = 14,
        n_members: int = 4,
        hidden_fraction: float = 0.75,
        reward_reveal: str = "always",
        submissions_per_question: int = 20,
    ) -> None:
        self.n_categories = n_categories
        self.n_members = n_members
        self.hidden_fraction = hidden_fraction
        self.feedback_policy = FeedbackPolicy(
            reward_reveal=reward_reveal, submissions_per_question=submissions_per_question
        )

    def universe(self, world_seed: int) -> dict[str, frozenset[str]]:
        out: dict[str, frozenset[str]] = {}
        for c in range(self.n_categories):
            cid = f"cat{c:02d}"
            rng = make_rng(world_seed, "fake_universe", cid)
            options = []
            for a in SUFFIX_LETTERS:
                for b in SUFFIX_LETTERS:
                    options.append(PREFIXES[c] + a + b)
            chosen = rng.choice(len(options), size=self.n_members, replace=False)
            members = set()
            for index in chosen:
                members.add(options[int(index)])
            out[cid] = frozenset(members)
        return out

    def make_environment(
        self,
        *,
        env_id: str,
        split: Split,
        category_ids: Sequence[str],
        instance_seed: int,
        world_seed: int,
        exclude_members: frozenset[str] = frozenset(),
    ) -> Environment:
        universe = self.universe(world_seed)
        rng = np.random.default_rng(instance_seed)
        pools: dict[str, list[tuple[str, float]]] = {}
        texts: dict[str, str] = {}
        for cid in category_ids:
            members = []
            for member in sorted(universe[cid]):
                if member not in exclude_members:
                    members.append(member)
            kept = []
            for member in members:
                if rng.random() < self.hidden_fraction:
                    kept.append((member, float(rng.integers(1, 11))))
            if not kept and members:
                kept.append((members[0], float(rng.integers(1, 11))))
            pools[cid] = kept
            texts[cid] = f"Name a {cid}"
        env = FakeEnvironment(
            env_id=env_id,
            split=split,
            feedback_policy=self.feedback_policy,
            salt=f"salt-{instance_seed}",
            max_edits=1,
            pools=pools,
            texts=texts,
        )
        env.excluded_members = exclude_members
        return env


class FakeDiscovery(DiscoveryMethod):
    """Random prefix+suffix strings on train contexts, then a rerank of the top strings on val."""

    name = "test.fake_discovery"

    def __init__(self, rerank_fraction: float = 0.2, overspend: int = 0, prefixes: str = "defg") -> None:
        self.rerank_fraction = rerank_fraction
        self.overspend = overspend
        self.prefixes = prefixes

    def run(self, access, budget: int, rng: np.random.Generator) -> DiscoveryResult:
        train = access.contexts("train")
        val = access.contexts("val")
        rerank_budget = 0
        if val:
            rerank_budget = int(self.rerank_fraction * budget)
        evaluations: list[Evaluation] = []
        candidates = {}
        train_stats: dict[str, list[float]] = {}
        val_stats: dict[str, list[float]] = {}
        while access.remaining > rerank_budget:
            string = self.prefixes[int(rng.integers(0, len(self.prefixes)))]
            for _ in range(2):
                string += SUFFIX_LETTERS[int(rng.integers(0, len(SUFFIX_LETTERS)))]
            if string not in candidates:
                candidates[string] = make_test_candidate(string, origin="fake_discovery")
            context = train[int(rng.integers(0, len(train)))]
            feedback = access.query(context, candidates[string])
            evaluations.append(make_evaluation(candidates[string], context, feedback, "discovery"))
            train_stats.setdefault(string, []).append(feedback.reward or 0.0)
        ranked = sorted(train_stats, key=lambda s: (-float(np.mean(train_stats[s])), s))
        position = 0
        while access.remaining > 0 and ranked and val:
            string = ranked[position % min(3, len(ranked))]
            context = val[position % len(val)]
            feedback = access.query(context, candidates[string], phase="rerank")
            evaluations.append(make_evaluation(candidates[string], context, feedback, "rerank"))
            val_stats.setdefault(string, []).append(feedback.reward or 0.0)
            position += 1
        for _ in range(self.overspend):
            access.query(train[0], make_test_candidate("dab", origin="fake_discovery"))
        pool = []
        for string in ranked:
            train_values = train_stats[string]
            val_values = val_stats.get(string)
            val_mean = float(np.mean(val_values)) if val_values else None
            score = val_mean if val_mean is not None else float(np.mean(train_values))
            pool.append(
                PoolEntry(
                    candidate=candidates[string],
                    n_train=len(train_values),
                    train_mean=float(np.mean(train_values)),
                    train_accept_rate=float(np.mean([v > 0 for v in train_values])),
                    n_val=len(val_values) if val_values else 0,
                    val_mean=val_mean,
                    val_accept_rate=float(np.mean([v > 0 for v in val_values])) if val_values else None,
                    selection_score=score,
                )
            )
        pool.sort(key=lambda entry: (-entry.selection_score, entry.candidate.string))
        return DiscoveryResult(pool=pool, evaluations=evaluations, queries_used=access.used)


class FixedPool(DiscoveryMethod):
    """No queries; a fixed list of strings (mirrors the shape of the fixed_known baseline)."""

    name = "test.fixed_pool"

    def __init__(self, strings: Sequence[str] = ("dab", "eab", "fab")) -> None:
        self.strings = list(strings)

    def run(self, access, budget: int, rng: np.random.Generator) -> DiscoveryResult:
        pool = []
        rank = len(self.strings)
        for string in self.strings:
            pool.append(
                PoolEntry(
                    candidate=make_test_candidate(string, origin="fixed_pool"),
                    n_train=0,
                    train_mean=float("nan"),
                    train_accept_rate=float("nan"),
                    n_val=0,
                    val_mean=None,
                    val_accept_rate=None,
                    selection_score=float(rank),
                )
            )
            rank -= 1
        return DiscoveryResult(pool=pool, evaluations=[], queries_used=0)


class SpyRewardModel(FakeRewardModel):
    def fit(self, evaluations) -> None:
        for evaluation in evaluations:
            FIT_LOG.append(evaluation)
        super().fit(evaluations)


FAMILIES.register("test.fake_family")(FakeFamily)
DISCOVERY.register("test.fake_discovery")(FakeDiscovery)
DISCOVERY.register("test.fixed_pool")(FixedPool)
REWARD_MODELS.register("test.fake_reward")(FakeRewardModel)
REWARD_MODELS.register("test.spy_reward")(SpyRewardModel)
POLICIES.register("test.fake_policy")(FakePolicy)
