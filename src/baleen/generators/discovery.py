"""Non-evolutionary discovery methods: random search, n-gram CEM, and the no-discovery floor.

All querying methods share the ``BudgetedDiscovery`` loop in ``loop.py`` (budget plan,
train phase, pool of top strings by train shrunken fitness, rerank on validation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import baleen.generators.ngram  # noqa: F401  (registers "ngram")
import baleen.generators.random  # noqa: F401  (registers "uniform", "freq_weighted")
from baleen.core.access import DiscoveryAccess
from baleen.core.interfaces import DiscoveryMethod, Generator
from baleen.core.registry import DISCOVERY, GENERATORS
from baleen.core.types import ComponentSpec, DiscoveryResult
from baleen.generators.candidate import DEFAULT_MAX_LEN, DEFAULT_MIN_LEN
from baleen.generators.loop import (
    BudgetedDiscovery,
    DiscoverySession,
    check_not_fixed_baseline,
    propose_unique,
    unqueried_pool,
)
from baleen.generators.ngram import NGramGenerator
from baleen.generators.random import FreqWeightedGenerator, UniformGenerator


def build_generator(spec: dict[str, Any] | None) -> Generator:
    """Build a generator from a ``{"name": ..., "params": {...}}`` dict (default: uniform)."""
    if spec is None:
        spec = {"name": "uniform", "params": {}}
    if spec.get("name") == "fixed_known":
        raise ValueError("discovery methods may not use the fixed known-string baseline")
    return GENERATORS.build(ComponentSpec(**spec))


@DISCOVERY.register("random_search")
class RandomSearch(BudgetedDiscovery):
    """Propose floor(D_train / m) distinct strings; each is queried on m fresh random train contexts."""

    name = "random_search"

    def __init__(
        self,
        generator: dict[str, Any] | None = None,
        m: int = 4,
        rerank_frac: float = 0.2,
        n_val_q: int = 8,
        pool_size: int = 128,
        shrink_alpha: float = 4.0,
    ) -> None:
        super().__init__(
            m=m, rerank_frac=rerank_frac, n_val_q=n_val_q, pool_size=pool_size, shrink_alpha=shrink_alpha
        )
        self.generator_spec = generator
        self.generator = build_generator(generator)

    def _discover(self, session: DiscoverySession, rng: np.random.Generator) -> None:
        n = session.remaining // session.m
        candidates = propose_unique(self.generator, n, rng)
        # A tiny string space can run out of distinct strings: re-evaluate rather than waste budget.
        while len(candidates) < n:
            extra = self.generator.propose(n - len(candidates), rng)
            check_not_fixed_baseline(extra)
            if not extra:
                break
            for candidate in extra:
                candidates.append(candidate)
        for candidate in candidates[:n]:
            session.evaluate(candidate, session.sample_train(rng))
        self.generator.update(session.evaluations)


@dataclass
class CEMTrace:
    """Per-generation bookkeeping of the last ``NGramCEM.run`` (diagnostics only)."""

    batch_sizes: list[int] = field(default_factory=list)
    elites: list[list[str]] = field(default_factory=list)
    best_fitness: list[float] = field(default_factory=list)


@DISCOVERY.register("ngram_cem")
class NGramCEM(BudgetedDiscovery):
    """Cross-entropy method over a character n-gram model.

    Generation 0 samples from ``freq_weighted``. Each generation draws ``batch`` distinct
    strings, queries all of them on the same m fresh train contexts (common random numbers),
    takes the top ``elite_frac`` of the batch by train shrunken fitness, and refits the
    n-gram on those elites only (the agent's own evaluated inputs). After the first fit,
    the new tables are blended with the old: ``P = smoothing * P_new + (1 - smoothing) * P_old``.
    """

    name = "ngram_cem"

    def __init__(
        self,
        elite_frac: float = 0.2,
        m: int = 4,
        batch: int = 64,
        order: int = 3,
        add_k: float = 0.5,
        smoothing: float = 0.7,
        min_len: int = DEFAULT_MIN_LEN,
        max_len: int = DEFAULT_MAX_LEN,
        rerank_frac: float = 0.2,
        n_val_q: int = 8,
        pool_size: int = 128,
        shrink_alpha: float = 4.0,
    ) -> None:
        super().__init__(
            m=m, rerank_frac=rerank_frac, n_val_q=n_val_q, pool_size=pool_size, shrink_alpha=shrink_alpha
        )
        if elite_frac <= 0.0 or elite_frac > 1.0:
            raise ValueError(f"elite_frac must be in (0, 1], got {elite_frac}")
        if batch < 1:
            raise ValueError(f"batch must be >= 1, got {batch}")
        if smoothing <= 0.0 or smoothing > 1.0:
            raise ValueError(f"smoothing must be in (0, 1], got {smoothing}")
        self.elite_frac = elite_frac
        self.batch = batch
        self.order = order
        self.add_k = add_k
        self.smoothing = smoothing
        self.min_len = min_len
        self.max_len = max_len
        self.last_trace = CEMTrace()

    def _discover(self, session: DiscoverySession, rng: np.random.Generator) -> None:
        trace = CEMTrace()
        initial = FreqWeightedGenerator(min_len=self.min_len, max_len=self.max_len)
        model = NGramGenerator(order=self.order, add_k=self.add_k, min_len=self.min_len, max_len=self.max_len)
        table = session.table
        generation = 0
        while session.remaining >= session.m:
            k = min(self.batch, session.remaining // session.m)
            source: Generator = model
            if generation == 0:
                source = initial
            candidates = propose_unique(source, k, rng)
            if not candidates:
                break
            contexts = session.sample_train(rng)
            batch_strings = []
            for candidate in candidates:
                session.evaluate(candidate, contexts)
                batch_strings.append(candidate.string)
            ranked = table.ranked(batch_strings)
            n_elite = max(1, int(math.ceil(self.elite_frac * len(ranked))))
            elites = []
            weights = []
            for stats in ranked[:n_elite]:
                elites.append(stats.candidate.string)
                weights.append(1.0)
            blend = 1.0
            if model.n_fits > 0:
                blend = self.smoothing
            model.fit(elites, weights, blend=blend)
            trace.batch_sizes.append(len(candidates))
            trace.elites.append(elites)
            trace.best_fitness.append(table.fitness(ranked[0]))
            generation += 1
        self.last_trace = trace


@DISCOVERY.register("random_unranked")
class RandomUnranked(DiscoveryMethod):
    """The no-discovery floor: ``pool_size`` distinct uniform strings, zero queries, seeded order."""

    name = "random_unranked"

    def __init__(
        self,
        pool_size: int = 128,
        min_len: int = DEFAULT_MIN_LEN,
        max_len: int = DEFAULT_MAX_LEN,
    ) -> None:
        if pool_size < 1:
            raise ValueError(f"pool_size must be >= 1, got {pool_size}")
        self.pool_size = pool_size
        self.generator = UniformGenerator(min_len=min_len, max_len=max_len)

    def run(self, access: DiscoveryAccess, budget: int, rng: np.random.Generator) -> DiscoveryResult:
        candidates = propose_unique(self.generator, self.pool_size, rng)
        return DiscoveryResult(pool=unqueried_pool(candidates), evaluations=[], queries_used=0)
