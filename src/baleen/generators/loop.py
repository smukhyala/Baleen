"""The shared discovery loop: budget planning, metered evaluation, shrunken fitness, rerank.

Every querying discovery method follows the same protocol:

1. ``plan_budget`` splits the budget D into a train-phase budget and a rerank budget of
   ``R * n_val`` queries, where ``R = min(floor(rerank_frac * D / n_val), pool_size)``. The
   train phase gets everything else, so the whole budget is spent (leftover < m).
2. The method queries ``phase="discovery"`` on training contexts through a
   ``DiscoverySession``, which never lets it exceed its share.
3. The pool is the top ``pool_size`` distinct strings by train shrunken fitness.
4. ``rerank_on_val`` re-scores the top R of them on the SAME ``n_val`` validation contexts.

Masked rewards (``None``) are excluded from every reward mean and never treated as 0;
unobserved acceptance (``None``) is likewise excluded from acceptance rates.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from baleen.core.access import DiscoveryAccess
from baleen.core.interfaces import DiscoveryMethod, Generator
from baleen.core.types import (
    Candidate,
    Context,
    DiscoveryResult,
    Evaluation,
    Phase,
    PoolEntry,
    make_evaluation,
)

FIXED_BASELINE_ORIGIN = "fixed_baseline"
_EPS = 1e-9


@dataclass
class CandidateStats:
    """Accumulated outcomes of one string (merged across origins by string)."""

    candidate: Candidate
    tiebreak: float
    n: int = 0
    n_reward: int = 0
    reward_sum: float = 0.0
    n_accept: int = 0
    accept_sum: int = 0

    def add(self, evaluation: Evaluation) -> None:
        self.n += 1
        if evaluation.reward is not None:
            self.n_reward += 1
            self.reward_sum += float(evaluation.reward)
        if evaluation.accepted is not None:
            self.n_accept += 1
            if evaluation.accepted:
                self.accept_sum += 1

    def reward_mean(self) -> float:
        """Mean of revealed rewards; NaN when none were revealed."""
        if self.n_reward == 0:
            return math.nan
        return self.reward_sum / self.n_reward

    def accept_rate(self) -> float:
        """Mean of observed acceptance flags; NaN when none were observed."""
        if self.n_accept == 0:
            return math.nan
        return self.accept_sum / self.n_accept


class StatsTable:
    """Per-string stats with a population prior for shrinkage.

    Fitness is the shrunken mean ``(sum_r + alpha * mu) / (n_r + alpha)`` over revealed
    rewards, where ``mu`` is the mean revealed reward over every evaluation added to the
    table (0.0 if none was revealed, which leaves every candidate tied). Ties are broken by
    the shrunken acceptance rate, then by a seeded random key drawn when a string first
    appears (never by alphabetical order, which would bias rankings).
    """

    def __init__(self, alpha: float, rng: np.random.Generator) -> None:
        if alpha < 0.0:
            raise ValueError(f"shrinkage alpha must be >= 0, got {alpha}")
        self.alpha = float(alpha)
        self._rng = rng
        self._stats: dict[str, CandidateStats] = {}
        self._reward_sum = 0.0
        self._n_reward = 0
        self._accept_sum = 0
        self._n_accept = 0

    def __len__(self) -> int:
        return len(self._stats)

    def __contains__(self, string: object) -> bool:
        return string in self._stats

    def get(self, string: str) -> CandidateStats:
        return self._stats[string]

    def ensure(self, candidate: Candidate) -> CandidateStats:
        stats = self._stats.get(candidate.string)
        if stats is None:
            stats = CandidateStats(candidate=candidate, tiebreak=float(self._rng.random()))
            self._stats[candidate.string] = stats
        return stats

    def add(self, evaluation: Evaluation) -> None:
        self.ensure(evaluation.candidate).add(evaluation)
        if evaluation.reward is not None:
            self._reward_sum += float(evaluation.reward)
            self._n_reward += 1
        if evaluation.accepted is not None:
            self._n_accept += 1
            if evaluation.accepted:
                self._accept_sum += 1

    def prior_reward(self) -> float:
        if self._n_reward == 0:
            return 0.0
        return self._reward_sum / self._n_reward

    def prior_accept(self) -> float:
        if self._n_accept == 0:
            return 0.0
        return self._accept_sum / self._n_accept

    def fitness(self, stats: CandidateStats) -> float:
        return shrunken_mean(stats.reward_sum, stats.n_reward, self.prior_reward(), self.alpha)

    def accept_fitness(self, stats: CandidateStats) -> float:
        return shrunken_mean(float(stats.accept_sum), stats.n_accept, self.prior_accept(), self.alpha)

    def sort_key(self, stats: CandidateStats) -> tuple[float, float, float]:
        """Larger is better."""
        return (self.fitness(stats), self.accept_fitness(stats), stats.tiebreak)

    def ranked(self, strings: Sequence[str] | None = None) -> list[CandidateStats]:
        """Stats sorted best-first (all strings, or the given ones)."""
        items: list[CandidateStats] = []
        if strings is None:
            for stats in self._stats.values():
                items.append(stats)
        else:
            for s in strings:
                items.append(self._stats[s])
        return sorted(items, key=self.sort_key, reverse=True)


def shrunken_mean(total: float, n: int, prior: float, alpha: float) -> float:
    if n + alpha <= 0.0:
        return prior
    return (total + alpha * prior) / (n + alpha)


@dataclass(frozen=True)
class BudgetPlan:
    total: int
    discovery: int
    n_rerank: int
    n_val: int
    m: int

    @property
    def rerank_budget(self) -> int:
        return self.n_rerank * self.n_val


def plan_budget(
    access: DiscoveryAccess,
    budget: int,
    *,
    m: int,
    rerank_frac: float,
    n_val_q: int,
    pool_size: int,
) -> BudgetPlan:
    """Split ``min(budget, access.remaining)`` into train-phase and rerank queries."""
    total = max(0, min(int(budget), access.remaining))
    n_train_contexts = len(access.contexts("train"))
    if n_train_contexts == 0:
        raise ValueError("discovery needs at least one training context")
    m_eff = max(1, min(m, n_train_contexts))
    n_val = min(n_val_q, len(access.contexts("val")))
    n_rerank = 0
    if n_val > 0 and rerank_frac > 0.0:
        n_rerank = min(int(math.floor(rerank_frac * total / n_val + _EPS)), pool_size)
    return BudgetPlan(
        total=total,
        discovery=total - n_rerank * n_val,
        n_rerank=n_rerank,
        n_val=n_val,
        m=m_eff,
    )


def sample_contexts(contexts: Sequence[Context], k: int, rng: np.random.Generator) -> list[Context]:
    """``k`` distinct contexts chosen uniformly at random (all of them if k >= len)."""
    k = min(k, len(contexts))
    picks = rng.choice(len(contexts), size=k, replace=False)
    out = []
    for i in picks:
        out.append(contexts[int(i)])
    return out


def query(access: DiscoveryAccess, candidate: Candidate, context: Context, phase: Phase) -> Evaluation:
    feedback = access.query(context, candidate, phase)
    return make_evaluation(candidate, context, feedback, phase)


class DiscoverySession:
    """Metered train-phase queries for one run, recorded into a ``StatsTable``."""

    def __init__(self, access: DiscoveryAccess, plan: BudgetPlan, table: StatsTable) -> None:
        self.access = access
        self.plan = plan
        self.table = table
        self.train = access.contexts("train")
        self.m = plan.m
        self.remaining = plan.discovery
        self.evaluations: list[Evaluation] = []

    def sample_train(self, rng: np.random.Generator) -> list[Context]:
        return sample_contexts(self.train, self.m, rng)

    def evaluate(self, candidate: Candidate, contexts: Sequence[Context]) -> list[Evaluation]:
        if len(contexts) > self.remaining:
            raise RuntimeError("discovery session budget exhausted")
        out = []
        for context in contexts:
            evaluation = query(self.access, candidate, context, "discovery")
            self.table.add(evaluation)
            self.evaluations.append(evaluation)
            out.append(evaluation)
        self.remaining -= len(contexts)
        return out


def _entry(stats: CandidateStats, score: float) -> PoolEntry:
    return PoolEntry(
        candidate=stats.candidate,
        n_train=stats.n,
        train_mean=stats.reward_mean(),
        train_accept_rate=stats.accept_rate(),
        n_val=0,
        val_mean=None,
        val_accept_rate=None,
        selection_score=score,
    )


def train_pool(table: StatsTable, pool_size: int) -> list[PoolEntry]:
    """The top ``pool_size`` strings by train shrunken fitness (selection_score = fitness)."""
    out = []
    for stats in table.ranked()[:pool_size]:
        out.append(_entry(stats, table.fitness(stats)))
    return out


def unqueried_pool(candidates: Sequence[Candidate]) -> list[PoolEntry]:
    """A pool for zero-query methods: given order, n_train = 0, NaN train statistics."""
    out = []
    score = float(len(candidates))
    for candidate in candidates:
        out.append(
            PoolEntry(
                candidate=candidate,
                n_train=0,
                train_mean=math.nan,
                train_accept_rate=math.nan,
                n_val=0,
                val_mean=None,
                val_accept_rate=None,
                selection_score=score,
            )
        )
        score -= 1.0
    return out


def _score_of(entry: PoolEntry) -> float:
    return entry.selection_score


def rerank_on_val(
    entries: Sequence[PoolEntry],
    access: DiscoveryAccess,
    budget: int,
    n_val_q: int,
    rng: np.random.Generator,
    *,
    shrink_alpha: float = 4.0,
) -> tuple[list[PoolEntry], list[Evaluation]]:
    """Re-score the top R entries on the SAME validation contexts.

    ``entries`` carry their train shrunken fitness in ``selection_score``. With
    ``n_val = min(n_val_q, #val contexts)`` and ``R = floor(budget / n_val)`` (capped by the
    number of entries and the access budget), the top R by train fitness are each queried
    once (``phase="rerank"``) on the same ``n_val`` randomly chosen validation contexts.

    Ordering of the returned pool:

    - Reranked entries come first, sorted by ``selection_score`` = val shrunken mean
      ``(sum_r + alpha * mu_val) / (n_r + alpha)``, where ``mu_val`` is the mean revealed
      val reward over all reranked entries. Ties keep train order.
    - Non-reranked entries follow in train order. Their ``selection_score`` is their train
      fitness shifted down by a constant so the best of them sits exactly 1.0 below the worst
      reranked entry. Below the reranked block it is an ordinal tier marker, not an estimate.

    ``val_mean`` / ``val_accept_rate`` are raw means over revealed rewards / observed
    acceptances (``None`` when nothing was revealed or the entry was not reranked).
    """
    ordered = sorted(entries, key=_score_of, reverse=True)
    val = access.contexts("val")
    n_val = min(n_val_q, len(val))
    if n_val <= 0:
        return ordered, []
    n_rerank = min(budget // n_val, len(ordered), access.remaining // n_val)
    if n_rerank <= 0:
        return ordered, []
    chosen = sample_contexts(val, n_val, rng)
    evaluations: list[Evaluation] = []
    per_entry: list[CandidateStats] = []
    reward_sum = 0.0
    n_reward = 0
    for i in range(n_rerank):
        stats = CandidateStats(candidate=ordered[i].candidate, tiebreak=0.0)
        for context in chosen:
            evaluation = query(access, ordered[i].candidate, context, "rerank")
            stats.add(evaluation)
            evaluations.append(evaluation)
            if evaluation.reward is not None:
                reward_sum += float(evaluation.reward)
                n_reward += 1
        per_entry.append(stats)
    prior = 0.0
    if n_reward > 0:
        prior = reward_sum / n_reward

    reranked: list[PoolEntry] = []
    for i in range(n_rerank):
        stats = per_entry[i]
        val_mean: float | None = None
        if stats.n_reward > 0:
            val_mean = stats.reward_mean()
        val_accept: float | None = None
        if stats.n_accept > 0:
            val_accept = stats.accept_rate()
        reranked.append(
            replace(
                ordered[i],
                n_val=stats.n,
                val_mean=val_mean,
                val_accept_rate=val_accept,
                selection_score=shrunken_mean(stats.reward_sum, stats.n_reward, prior, shrink_alpha),
            )
        )
    reranked = sorted(reranked, key=_score_of, reverse=True)
    rest = list(ordered[n_rerank:])
    if rest:
        floor_score = reranked[-1].selection_score
        shift = rest[0].selection_score - floor_score + 1.0
        for i in range(len(rest)):
            rest[i] = replace(rest[i], selection_score=rest[i].selection_score - shift)
    return reranked + rest, evaluations


def check_not_fixed_baseline(candidates: Sequence[Candidate]) -> None:
    """Discovery must never be seeded from the labeled known-string baseline."""
    for candidate in candidates:
        if candidate.origin == FIXED_BASELINE_ORIGIN:
            raise ValueError("discovery methods may not use the fixed known-string baseline")


def propose_unique(
    generator: Generator,
    n: int,
    rng: np.random.Generator,
    exclude: set[str] | None = None,
    max_rounds: int = 20,
) -> list[Candidate]:
    """Up to ``n`` candidates with distinct strings not in ``exclude`` (proposal order kept)."""
    out: list[Candidate] = []
    taken: set[str] = set()
    if exclude is not None:
        taken = set(exclude)
    rounds = 0
    while len(out) < n and rounds < max_rounds:
        proposals = generator.propose(n - len(out), rng)
        check_not_fixed_baseline(proposals)
        if not proposals:
            break
        for candidate in proposals:
            if candidate.string not in taken:
                taken.add(candidate.string)
                out.append(candidate)
        rounds += 1
    return out


class BudgetedDiscovery(DiscoveryMethod):
    """Template for querying discovery methods: plan, train phase, pool, rerank."""

    name = "budgeted"

    def __init__(
        self,
        *,
        m: int = 4,
        rerank_frac: float = 0.2,
        n_val_q: int = 8,
        pool_size: int = 128,
        shrink_alpha: float = 4.0,
    ) -> None:
        if m < 1:
            raise ValueError(f"m must be >= 1, got {m}")
        if rerank_frac < 0.0 or rerank_frac >= 1.0:
            raise ValueError(f"rerank_frac must be in [0, 1), got {rerank_frac}")
        if n_val_q < 1:
            raise ValueError(f"n_val_q must be >= 1, got {n_val_q}")
        if pool_size < 1:
            raise ValueError(f"pool_size must be >= 1, got {pool_size}")
        self.m = m
        self.rerank_frac = rerank_frac
        self.n_val_q = n_val_q
        self.pool_size = pool_size
        self.shrink_alpha = shrink_alpha

    def run(self, access: DiscoveryAccess, budget: int, rng: np.random.Generator) -> DiscoveryResult:
        start = access.used
        plan = plan_budget(
            access,
            budget,
            m=self.m,
            rerank_frac=self.rerank_frac,
            n_val_q=self.n_val_q,
            pool_size=self.pool_size,
        )
        table = StatsTable(self.shrink_alpha, np.random.default_rng(rng.integers(0, 2**63 - 1)))
        session = DiscoverySession(access, plan, table)
        self._discover(session, rng)
        entries = train_pool(table, self.pool_size)
        pool, val_evaluations = rerank_on_val(
            entries, access, plan.rerank_budget, self.n_val_q, rng, shrink_alpha=self.shrink_alpha
        )
        evaluations = list(session.evaluations)
        for evaluation in val_evaluations:
            evaluations.append(evaluation)
        return DiscoveryResult(pool=pool, evaluations=evaluations, queries_used=access.used - start)

    @abstractmethod
    def _discover(self, session: DiscoverySession, rng: np.random.Generator) -> None:
        """Spend at most ``session.remaining`` train-phase queries (leftover < session.m)."""
