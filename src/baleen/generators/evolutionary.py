"""Evolutionary string discovery with crowding-based diversity and an optional surrogate.

Each generation:

1. Samples m fresh train contexts, shared by the whole generation (common random numbers).
2. Breeds ``offspring`` distinct children (mutation, or crossover with prob ``crossover``)
   from binary-tournament parents. A fraction ``immigrants`` of the children are instead
   fresh strings from the init generator (default 0.0: off), which lets the search leave
   regions with no fitness signal. Children never duplicate a population string; if
   breeding cannot find enough distinct children, the shortfall is filled from the init
   generator too. With a
   surrogate, ``prescreen_factor x offspring`` children are bred and only the top
   ``offspring`` by ``predict(strings, None).expected`` are queried, so the query budget
   equals the non-surrogate run's.
3. Queries the surviving elites AND the offspring on those contexts, so no candidate is ever
   scored only on questions where it already succeeded.
4. Selects survivors by train shrunken fitness ``(sum_r + alpha * mu_pop) / (n_r + alpha)``:
   - ``diversity=True``: deterministic crowding by edit distance. Each offspring (in
     random order) competes with its nearest population member if that member is within
     ``niche_radius``; otherwise it founds a new niche by competing with the worst member.
     It replaces the member only if strictly fitter. Similar strings thus compete with each
     other, which preserves families of distinct promising strings.
   - ``diversity=False`` (ablation): (mu + lambda) truncation to the ``pop`` fittest.

The initial population, immigrants and fill-up children come from the init generator.
By default (``init_generator=None``) that is ``UniformGenerator(min_len, max_len)``, i.e.
uniform random strings, exactly as before the option existed (pinned bit-for-bit in
``tests/generators/test_evolution_init.py``). ``init_generator`` may instead name any
registered input-space generator as a ComponentSpec-like dict, e.g.
``{"name": "freq_weighted", "params": {}}``. This is an exploratory follow-up to Exp-1:
does the search add value over the prior? The spec's ``min_len``/``max_len`` default to
evolution's. Explicit ones must lie within evolution's range, so every init string is a
valid evolution string. The generator is a fixed prior: its ``update`` hook is never
called. Mutation and crossover never use it. The known-string baseline can never be the
init source: ``build_generator`` rejects ``fixed_known`` by name, and
``check_not_fixed_baseline`` rejects a ``fixed_baseline`` origin at run time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

import baleen.generators.random  # noqa: F401  (registers "uniform")
from baleen.core.interfaces import Generator, RewardModel
from baleen.core.registry import DISCOVERY, REWARD_MODELS
from baleen.core.types import Candidate, ComponentSpec, Context
from baleen.generators.candidate import DEFAULT_MAX_LEN, DEFAULT_MIN_LEN, check_length_bounds
from baleen.generators.discovery import build_generator
from baleen.generators.distance import edit_distance_matrix, edit_families
from baleen.generators.loop import (
    BudgetedDiscovery,
    DiscoverySession,
    StatsTable,
    check_not_fixed_baseline,
    propose_unique,
)
from baleen.generators.mutations import crossover as crossover_op
from baleen.generators.mutations import mutate
from baleen.generators.random import UniformGenerator


@dataclass(frozen=True)
class GenerationRecord:
    index: int
    contexts: tuple[tuple[str, str], ...]
    evaluated: tuple[str, ...]
    population: tuple[str, ...]
    n_families: int
    best_fitness: float
    mean_fitness: float


@dataclass
class EvolutionTrace:
    """Per-generation bookkeeping of the last ``Evolution.run`` (diagnostics only)."""

    generations: list[GenerationRecord] = field(default_factory=list)
    surrogate_fits: int = 0


def bounded_init_spec(spec: dict[str, Any], min_len: int, max_len: int) -> dict[str, Any]:
    """A copy of a generator spec whose length bounds lie within ``[min_len, max_len]``.

    Missing (or null) ``params`` and missing ``min_len``/``max_len`` are filled in from the
    given bounds. Explicit bounds may narrow the range but not leave it (ValueError). The
    caller's dict is never mutated. The generator must accept ``min_len``/``max_len``
    (``uniform``, ``freq_weighted`` and ``ngram`` all do).
    """
    params: dict[str, Any] = {}
    given = spec.get("params")
    if given is not None:
        for key, value in given.items():
            params[key] = value
    if "min_len" not in params:
        params["min_len"] = min_len
    if "max_len" not in params:
        params["max_len"] = max_len
    if int(params["min_len"]) < min_len or int(params["max_len"]) > max_len:
        raise ValueError(
            f"init_generator length bounds [{params['min_len']}, {params['max_len']}] must lie "
            f"within evolution's [{min_len}, {max_len}]"
        )
    out: dict[str, Any] = {}
    for key, value in spec.items():
        out[key] = value
    out["params"] = params
    return out


def _strings(candidates: list[Candidate]) -> list[str]:
    out = []
    for c in candidates:
        out.append(c.string)
    return out


@DISCOVERY.register("evolution")
class Evolution(BudgetedDiscovery):
    """Unconditional evolutionary search over input strings (baselines 5 and 7)."""

    name = "evolution"

    def __init__(
        self,
        pop: int = 64,
        offspring: int = 64,
        crossover: float = 0.2,
        niche_radius: int = 2,
        shrink_alpha: float = 4.0,
        diversity: bool = True,
        surrogate: dict[str, Any] | None = None,
        prescreen_factor: int = 4,
        m: int = 4,
        rerank_frac: float = 0.2,
        n_val_q: int = 8,
        pool_size: int = 128,
        min_len: int = DEFAULT_MIN_LEN,
        max_len: int = DEFAULT_MAX_LEN,
        tournament: int = 2,
        immigrants: float = 0.0,
        init_generator: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            m=m, rerank_frac=rerank_frac, n_val_q=n_val_q, pool_size=pool_size, shrink_alpha=shrink_alpha
        )
        if pop < 1 or offspring < 1:
            raise ValueError("pop and offspring must be >= 1")
        if crossover < 0.0 or crossover > 1.0:
            raise ValueError(f"crossover must be in [0, 1], got {crossover}")
        if niche_radius < 0:
            raise ValueError(f"niche_radius must be >= 0, got {niche_radius}")
        if prescreen_factor < 1:
            raise ValueError(f"prescreen_factor must be >= 1, got {prescreen_factor}")
        if tournament < 1:
            raise ValueError(f"tournament must be >= 1, got {tournament}")
        if immigrants < 0.0 or immigrants > 1.0:
            raise ValueError(f"immigrants must be in [0, 1], got {immigrants}")
        check_length_bounds(min_len, max_len)
        self.pop = pop
        self.offspring = offspring
        self.crossover = crossover
        self.niche_radius = niche_radius
        self.diversity = diversity
        self.surrogate_spec: ComponentSpec | None = None
        if surrogate is not None:
            self.surrogate_spec = ComponentSpec(**surrogate)
        self.prescreen_factor = prescreen_factor
        self.min_len = min_len
        self.max_len = max_len
        self.tournament = tournament
        self.immigrants = immigrants
        # Source of the initial population, immigrants and fill-up children (module docstring).
        # None keeps the original UniformGenerator, constructed exactly as before.
        self.init_generator_spec: dict[str, Any] | None = None
        self.init_generator: Generator
        if init_generator is None:
            self.init_generator = UniformGenerator(min_len=min_len, max_len=max_len)
        else:
            self.init_generator_spec = bounded_init_spec(init_generator, min_len, max_len)
            self.init_generator = build_generator(self.init_generator_spec)
        self.last_trace = EvolutionTrace()

    # --- main loop -------------------------------------------------------------------

    def _discover(self, session: DiscoverySession, rng: np.random.Generator) -> None:
        trace = EvolutionTrace()
        self.last_trace = trace
        surrogate: RewardModel | None = None
        if self.surrogate_spec is not None:
            surrogate = REWARD_MODELS.build(self.surrogate_spec)
        table = session.table

        n0 = min(self.pop, session.remaining // session.m)
        if n0 <= 0:
            return
        population = propose_unique(self.init_generator, n0, rng)
        contexts = session.sample_train(rng)
        for candidate in population:
            session.evaluate(candidate, contexts)
        self._record(trace, table, contexts, population, population)

        while session.remaining >= session.m:
            slots = session.remaining // session.m
            elites = population
            if slots < len(population):
                # Final partial generation: re-evaluate only the fittest elites that fit.
                elites = self._ranked(table, population)[:slots]
            n_off = min(self.offspring, slots - len(elites))
            children: list[Candidate] = []
            if n_off > 0:
                children = self._breed(population, n_off, table, session, surrogate, trace, rng)
            contexts = session.sample_train(rng)
            evaluated = []
            for candidate in elites:
                session.evaluate(candidate, contexts)
                evaluated.append(candidate)
            for candidate in children:
                session.evaluate(candidate, contexts)
                evaluated.append(candidate)
            if children:
                if self.diversity:
                    population = self._crowding(population, children, table, rng)
                else:
                    population = self._truncation(population, children, table)
            self._record(trace, table, contexts, evaluated, population)

    # --- variation -------------------------------------------------------------------

    def _tournament(self, population: list[Candidate], keys: list[tuple[float, float, float]], rng: np.random.Generator) -> int:
        best = int(rng.integers(0, len(population)))
        for _ in range(self.tournament - 1):
            other = int(rng.integers(0, len(population)))
            if keys[other] > keys[best]:
                best = other
        return best

    def _breed(
        self,
        population: list[Candidate],
        n_off: int,
        table: StatsTable,
        session: DiscoverySession,
        surrogate: RewardModel | None,
        trace: EvolutionTrace,
        rng: np.random.Generator,
    ) -> list[Candidate]:
        n_generate = n_off
        if surrogate is not None:
            n_generate = n_off * self.prescreen_factor
        keys = []
        for candidate in population:
            keys.append(table.sort_key(table.get(candidate.string)))
        taken: set[str] = set(_strings(population))
        children: list[Candidate] = []
        n_immigrants = int(round(self.immigrants * n_generate))
        if n_immigrants > 0:
            for candidate in propose_unique(self.init_generator, n_immigrants, rng, exclude=taken):
                taken.add(candidate.string)
                children.append(candidate)
        attempts = 0
        max_attempts = 50 * n_generate
        while len(children) < n_generate and attempts < max_attempts:
            attempts += 1
            a = self._tournament(population, keys, rng)
            if len(population) >= 2 and rng.random() < self.crossover:
                b = self._tournament(population, keys, rng)
                if b == a:
                    b = (a + 1 + int(rng.integers(0, len(population) - 1))) % len(population)
                child = crossover_op(population[a], population[b], rng, min_len=self.min_len, max_len=self.max_len)
            else:
                child = mutate(population[a], rng, min_len=self.min_len, max_len=self.max_len)
            if child.string in taken:
                continue
            taken.add(child.string)
            children.append(child)
        if len(children) < n_generate:
            extra = propose_unique(self.init_generator, n_generate - len(children), rng, exclude=taken)
            for candidate in extra:
                children.append(candidate)
        check_not_fixed_baseline(children)
        if surrogate is None:
            return children[:n_off]
        surrogate.fit(session.evaluations)
        trace.surrogate_fits += 1
        prediction = surrogate.predict(_strings(children), None)
        order = np.argsort(-np.asarray(prediction.expected, dtype=float), kind="stable")
        chosen = []
        for i in order[:n_off]:
            chosen.append(children[int(i)])
        return chosen

    # --- selection -------------------------------------------------------------------

    def _ranked(self, table: StatsTable, population: list[Candidate]) -> list[Candidate]:
        by_string: dict[str, Candidate] = {}
        for candidate in population:
            by_string[candidate.string] = candidate
        out = []
        for stats in table.ranked(_strings(population)):
            out.append(by_string[stats.candidate.string])
        return out

    def _truncation(self, population: list[Candidate], children: list[Candidate], table: StatsTable) -> list[Candidate]:
        combined = list(population)
        for child in children:
            combined.append(child)
        return self._ranked(table, combined)[: self.pop]

    def _crowding(
        self,
        population: list[Candidate],
        children: list[Candidate],
        table: StatsTable,
        rng: np.random.Generator,
    ) -> list[Candidate]:
        population = list(population)
        pop_keys = []
        for candidate in population:
            pop_keys.append(table.sort_key(table.get(candidate.string)))
        child_strings = _strings(children)
        distances = edit_distance_matrix(child_strings, _strings(population))
        for order_index in rng.permutation(len(children)):
            i = int(order_index)
            child_key = table.sort_key(table.get(child_strings[i]))
            nearest = int(np.argmin(distances[i]))
            target = nearest
            if int(distances[i, nearest]) > self.niche_radius:
                target = 0
                for j in range(1, len(population)):
                    if pop_keys[j] < pop_keys[target]:
                        target = j
            if child_key > pop_keys[target]:
                population[target] = children[i]
                pop_keys[target] = child_key
                distances[:, target] = edit_distance_matrix(child_strings, [child_strings[i]])[:, 0]
        return population

    # --- bookkeeping -----------------------------------------------------------------

    def _record(
        self,
        trace: EvolutionTrace,
        table: StatsTable,
        contexts: list[Context],
        evaluated: list[Candidate],
        population: list[Candidate],
    ) -> None:
        context_keys = []
        for context in contexts:
            context_keys.append((context.env_id, context.question_id))
        fitness = []
        for candidate in population:
            fitness.append(table.fitness(table.get(candidate.string)))
        pop_strings = _strings(population)
        trace.generations.append(
            GenerationRecord(
                index=len(trace.generations),
                contexts=tuple(context_keys),
                evaluated=tuple(_strings(evaluated)),
                population=tuple(pop_strings),
                n_families=len(edit_families(pop_strings, 1)),
                best_fitness=float(max(fitness)),
                mean_fitness=float(np.mean(fitness)),
            )
        )
