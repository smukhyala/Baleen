"""Evolution's ``init_generator`` option (exploratory follow-up to pre-registered Exp-1).

Exp-1 found ``random_search`` with ``freq_weighted`` beating ``evolution`` in most families,
while evolution's initial population and immigrants were uniform random strings. These
tests cover the option that seeds evolution from a generator spec instead, so a follow-up
can ask whether the search adds value over the prior:

- ``init_generator=None`` (default) is pinned BIT-FOR-BIT to the code at commit 15dcf19
  (the branch base): same evaluations, pool, scores and per-generation trace.
- When set, the initial population, immigrants and fill-up proposals use it; mutations
  and crossover are unchanged.
- Length bounds are inherited from evolution's ``min_len``/``max_len``.
- The fixed known-string baseline can never be the init source.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest
from scipy.stats import chisquare

import baleen.generators.discovery  # noqa: F401  (registers generators and discovery methods)
import baleen.generators.evolutionary  # noqa: F401
import baleen.generators.fixed_baseline  # noqa: F401  ("fixed_known" exists, so its rejection is real)
from baleen.core.access import DiscoveryAccess
from baleen.core.interfaces import Generator
from baleen.core.registry import DISCOVERY, GENERATORS, REWARD_MODELS
from baleen.core.types import Candidate, ComponentSpec
from baleen.generators.candidate import ALPHABET, DEFAULT_MAX_LEN, DEFAULT_MIN_LEN, make_candidate
from baleen.generators.evolutionary import Evolution
from baleen.generators.random import FreqWeightedGenerator, UniformGenerator, letter_probabilities
from fakes import FakeRewardModel, ListRecorder, make_fake_envs

SURROGATE_NAME = "agent_b_test_fake_surrogate"
if SURROGATE_NAME not in REWARD_MODELS:
    REWARD_MODELS.register(SURROGATE_NAME)(FakeRewardModel)

FREQ = {"name": "freq_weighted", "params": {}}
EXP01 = {"pop": 16, "offspring": 32, "immigrants": 0.25}  # Exp-1's evolution arm
# pop=1 over lengths 1..2: one parent's mutations reach < 100 distinct strings, so every
# breeding generation falls back to fill-up proposals from the init generator.
FILL_UP = {"pop": 1, "offspring": 100, "min_len": 1, "max_len": 2}


def _access(budget: int, seed: int = 0) -> DiscoveryAccess:
    train = make_fake_envs(5, "train")
    val = make_fake_envs(4, "val")
    return DiscoveryAccess(train, val, budget, ListRecorder(), np.random.default_rng(seed))


def _run(params: dict, budget: int, seed: int = 1, access_seed: int = 0):
    method = DISCOVERY.build(ComponentSpec(name="evolution", params=params))
    access = _access(budget, access_seed)
    result = method.run(access, budget, np.random.default_rng(seed))
    return method, result, access


def _with_init(params: dict, init: dict | None) -> dict:
    out = dict(params)
    if init is not None:
        out["init_generator"] = init
    return out


# --- bit-for-bit pin of the default ---------------------------------------------------


def _digest(rows: list) -> str:
    return hashlib.blake2b(repr(rows).encode("utf-8"), digest_size=16).hexdigest()


def fingerprint(params: dict, budget: int) -> dict:
    """Everything observable about one fixed-seed run, with exact floats.

    ``rng_after`` is the run rng's next draw after ``run`` returns, so it pins how much
    randomness the run consumed.
    """
    method = DISCOVERY.build(ComponentSpec(name="evolution", params=params))
    access = _access(budget)
    rng = np.random.default_rng(1)
    result = method.run(access, budget, rng)
    rng_after = int(rng.integers(0, 2**62))
    eval_rows = []
    for ev in result.evaluations:
        c = ev.candidate
        eval_rows.append((c.string, c.origin, c.parent_ids, c.cid, ev.env_id, ev.question_id, ev.phase, ev.accepted, ev.reward))
    pool_rows = []
    for e in result.pool:
        pool_rows.append(
            (
                e.candidate.string,
                e.candidate.origin,
                e.candidate.cid,
                e.n_train,
                e.train_mean,
                e.train_accept_rate,
                e.n_val,
                e.val_mean,
                e.val_accept_rate,
                e.selection_score,
            )
        )
    trace_rows = []
    for record in method.last_trace.generations:
        trace_rows.append((record.contexts, record.evaluated, record.population, record.best_fitness, record.mean_fitness))
    pool_head = []
    for e in result.pool[:6]:
        pool_head.append((e.candidate.string, e.selection_score))
    return {
        "queries_used": result.queries_used,
        "access_used": access.used,
        "n_evaluations": len(result.evaluations),
        "n_generations": len(method.last_trace.generations),
        "pool_size": len(result.pool),
        "initial_head": list(method.last_trace.generations[0].evaluated[:8]),
        "pool_head": pool_head,
        "rng_after": rng_after,
        "evaluations": _digest(eval_rows),
        "pool": _digest(pool_rows),
        "trace": _digest(trace_rows),
    }


PINNED_CASES: dict[str, tuple[dict, int]] = {
    "default": ({}, 600),
    "exp01": (dict(EXP01), 1000),
    "exp01_nodiv": ({"pop": 16, "offspring": 32, "immigrants": 0.25, "diversity": False}, 1000),
    "exp01_surrogate": (
        {"pop": 16, "offspring": 32, "immigrants": 0.25, "surrogate": {"name": SURROGATE_NAME, "params": {}}},
        1000,
    ),
    "fill_up": (dict(FILL_UP), 2000),
}

# Recorded from the unmodified code at commit 15dcf19 (before init_generator existed) with
# ``fingerprint`` above. Digests are blake2b-128 over the repr of every evaluation (string,
# origin, parents, cid, context, phase, accepted, reward), every pool entry (all fields,
# exact floats) and every generation record (contexts, evaluated, population, fitness).
# ``rng_after`` pins the run rng's consumption. The "exp01" case is Exp-1's evolution arm.
PINNED: dict[str, dict] = {
    "default": {
        "queries_used": 600,
        "access_used": 600,
        "n_evaluations": 600,
        "n_generations": 2,
        "pool_size": 64,
        "initial_head": ["lujpuxl", "snwljblq", "uwf", "pnr", "ovbrtuw", "oujemcfw", "rwvw", "xavq"],
        "pool_head": [("lvssojh", 0.0), ("ubhcn", 0.0), ("jqt", 0.0), ("rgth", 0.0), ("cmof", 0.0), ("rwvw", 0.0)],
        "rng_after": 2301168845488945577,
        "evaluations": "8408421d36b7cc2249a88ef272f60f0e",
        "pool": "aaa0bc979caf13fd02bdebc3d46906d5",
        "trace": "18755fb4c77ba6d0a50fc27aab63e0e3",
    },
    "exp01": {
        "queries_used": 1000,
        "access_used": 1000,
        "n_evaluations": 1000,
        "n_generations": 5,
        "pool_size": 128,
        "initial_head": ["cawtvnv", "ludhdlzd", "jkx", "bhm", "cshoyhs", "izknhdlq", "lujp", "snwl"],
        "pool_head": [
            ("vigzoycj", 0.0),
            ("vgizoycj", 0.0),
            ("knaqgkop", 0.0),
            ("vgizowft", 0.0),
            ("lwjp", 0.0),
            ("cawtnv", 0.0),
        ],
        "rng_after": 3857239802671239300,
        "evaluations": "e91f5cd09739ad756e0a8f786c079ca7",
        "pool": "c838b8e240acdc49d968b24458d7fd3d",
        "trace": "183e402f49bd8fc082131a61740ba11d",
    },
    "exp01_nodiv": {
        "queries_used": 1000,
        "access_used": 1000,
        "n_evaluations": 1000,
        "n_generations": 5,
        "pool_size": 128,
        "initial_head": ["cawtvnv", "ludhdlzd", "jkx", "bhm", "cshoyhs", "izknhdlq", "lujp", "snwl"],
        "pool_head": [
            ("rld", 0.34),
            ("grzgrtxf", 0.006666666666666667),
            ("iusxq", 0.006666666666666667),
            ("kwgrxf", 0.006666666666666667),
            ("uee", 0.006666666666666667),
            ("rggrxh", 0.006666666666666667),
        ],
        "rng_after": 2931441147417072286,
        "evaluations": "caab7fea57a5d96175f3e11f3c448068",
        "pool": "8b9fb7cdf58e71676d455de8b45ae199",
        "trace": "5484e4c3f473b2f1e3ae996388577a1f",
    },
    "exp01_surrogate": {
        "queries_used": 1000,
        "access_used": 1000,
        "n_evaluations": 1000,
        "n_generations": 5,
        "pool_size": 128,
        "initial_head": ["cawtvnv", "ludhdlzd", "jkx", "bhm", "cshoyhs", "izknhdlq", "lujp", "snwl"],
        "pool_head": [
            ("sbfpguiv", 0.0),
            ("cawtvnkx", 0.0),
            ("sbfpugiv", 0.0),
            ("zdfpugiv", 0.0),
            ("ludtdkuw", 0.0),
            ("nhuyhxtp", 0.0),
        ],
        "rng_after": 1880528224270611476,
        "evaluations": "7895ae55534425f74313cec135bcff9b",
        "pool": "d3de4e275456e3032a14cd820de162b6",
        "trace": "eb1c2e96b9206dc6d7bb8acc5b537f7a",
    },
    "fill_up": {
        "queries_used": 2000,
        "access_used": 2000,
        "n_evaluations": 2000,
        "n_generations": 5,
        "pool_size": 128,
        "initial_head": ["ya"],
        "pool_head": [("uk", 0.0), ("jh", 0.0), ("kw", 0.0), ("up", 0.0), ("vr", 0.0), ("mj", 0.0)],
        "rng_after": 2710381245293471146,
        "evaluations": "144f842f2a25f01ab4c64fa5204b4ca8",
        "pool": "7e56130709029f8c048d4635c9fc3844",
        "trace": "478b0dbe2da26d19917c8767f2b2db25",
    },
}


@pytest.mark.parametrize("case", sorted(PINNED_CASES))
def test_default_is_bit_identical_to_base_commit(case):
    params, budget = PINNED_CASES[case]
    assert fingerprint(params, budget) == PINNED[case]


@pytest.mark.parametrize("case", sorted(PINNED_CASES))
def test_explicit_none_equals_omitted(case):
    params, budget = PINNED_CASES[case]
    explicit = dict(params)
    explicit["init_generator"] = None
    assert fingerprint(explicit, budget) == PINNED[case]


def _origins_of_new_children(method, result) -> list[str]:
    """Origins of every child evaluated after generation 0 that was not a surviving elite."""
    origin_of: dict[str, str] = {}
    for ev in result.evaluations:
        origin_of.setdefault(ev.candidate.string, ev.candidate.origin)
    gens = method.last_trace.generations
    out = []
    for g in range(1, len(gens)):
        previous = set(gens[g - 1].population)
        for s in gens[g].evaluated:
            if s not in previous:
                out.append(origin_of[s])
    return out


def test_pinned_cases_exercise_immigrant_and_fill_up_paths():
    # Without this, a pin could pass while never touching the code paths that changed.
    for case in ("exp01", "fill_up"):
        params, budget = PINNED_CASES[case]
        method, result, _ = _run(params, budget)
        origins = _origins_of_new_children(method, result)
        assert origins.count("uniform") >= 8, (case, origins.count("uniform"))
    assert PINNED_CASES["fill_up"][0].get("immigrants", 0.0) == 0.0  # so "uniform" children are fill-ups


# --- the option -------------------------------------------------------------------------


def test_default_init_generator_is_uniform_with_evolution_bounds():
    method = Evolution(min_len=4, max_len=6)
    assert type(method.init_generator) is UniformGenerator
    assert method.init_generator.min_len == 4 and method.init_generator.max_len == 6
    assert method.init_generator.length_mode == "random"
    assert method.init_generator_spec is None


def test_length_bounds_are_inherited_when_spec_omits_them():
    spec = {"name": "freq_weighted", "params": {}}
    method = Evolution(min_len=4, max_len=6, init_generator=spec)
    assert type(method.init_generator) is FreqWeightedGenerator
    assert method.init_generator.min_len == 4 and method.init_generator.max_len == 6
    assert method.init_generator_spec == {"name": "freq_weighted", "params": {"min_len": 4, "max_len": 6}}
    assert spec == {"name": "freq_weighted", "params": {}}, "the caller's spec must not be mutated"
    bare = Evolution(init_generator={"name": "freq_weighted"})
    assert bare.init_generator.min_len == DEFAULT_MIN_LEN and bare.init_generator.max_len == DEFAULT_MAX_LEN
    null_params = Evolution(init_generator={"name": "freq_weighted", "params": None})
    assert null_params.init_generator.min_len == DEFAULT_MIN_LEN


def test_explicit_narrower_bounds_are_kept_and_other_params_pass_through():
    method = Evolution(init_generator={"name": "uniform", "params": {"min_len": 5, "length_mode": "stratified"}})
    assert method.init_generator.min_len == 5 and method.init_generator.max_len == DEFAULT_MAX_LEN
    assert method.init_generator.length_mode == "stratified"


@pytest.mark.parametrize("bounds", [{"min_len": 2}, {"max_len": 9}, {"min_len": 2, "max_len": 9}])
def test_bounds_outside_evolution_range_are_rejected(bounds):
    with pytest.raises(ValueError, match="init_generator"):
        Evolution(init_generator={"name": "freq_weighted", "params": bounds})


def test_init_strings_respect_evolution_bounds_in_a_run():
    params = {"pop": 32, "offspring": 16, "immigrants": 0.5, "min_len": 4, "max_len": 6, "init_generator": FREQ}
    _, result, _ = _run(params, 1000)
    assert result.evaluations
    for ev in result.evaluations:
        assert 4 <= len(ev.candidate.string) <= 6


def test_fixed_known_is_rejected_as_init_source():
    assert "fixed_known" in GENERATORS
    with pytest.raises(ValueError, match="fixed known-string baseline"):
        Evolution(init_generator={"name": "fixed_known", "params": {}})
    with pytest.raises(ValueError, match="fixed known-string baseline"):
        DISCOVERY.build(ComponentSpec(name="evolution", params={"init_generator": {"name": "fixed_known"}}))


class _FixedOriginGenerator(Generator):
    """Smuggles candidates labeled as the fixed baseline under an innocent name.

    Deliberately NOT registered: ``tests/generators/test_generators.py`` checks that no
    registered generator other than ``fixed_known`` emits the fixed-baseline origin.
    """

    name = "test_fixed_origin"

    def __init__(self) -> None:
        self.count = 0

    def propose(self, n: int, rng: np.random.Generator) -> list[Candidate]:
        out = []
        for _ in range(n):
            self.count += 1
            out.append(make_candidate("zq" + ALPHABET[self.count % 26] * 2, "fixed_baseline"))
        return out


def test_fixed_baseline_origin_from_init_generator_is_caught_at_run_time():
    method = DISCOVERY.build(ComponentSpec(name="evolution", params={"init_generator": FREQ}))
    method.init_generator = _FixedOriginGenerator()
    access = _access(500)
    with pytest.raises(ValueError, match="fixed known-string baseline"):
        method.run(access, 500, np.random.default_rng(0))
    assert access.used == 0, "no query may be made with a fixed-baseline candidate"


def test_freq_init_seeds_population_and_immigrants_but_mutations_stay():
    params = {"pop": 16, "offspring": 16, "immigrants": 0.5, "init_generator": FREQ}
    method, result, _ = _run(params, 1000)
    gens = method.last_trace.generations
    n_initial = len(gens[0].evaluated)
    for ev in result.evaluations[: n_initial * 4]:
        assert ev.candidate.origin == "freq_weighted"
    for ev in result.evaluations:
        assert ev.candidate.origin != "uniform"
        assert ev.candidate.origin != "fixed_baseline"
    origins = _origins_of_new_children(method, result)
    n_freq = 0
    n_varied = 0
    for origin in origins:
        if origin == "freq_weighted":
            n_freq += 1
        elif origin.startswith("mut:") or origin == "crossover":
            n_varied += 1
        else:
            raise AssertionError(f"unexpected child origin {origin!r}")
    # 8 immigrants per full breeding generation (round(0.5 * 16)); the last may be partial.
    assert n_freq >= 8 * (len(gens) - 2)
    assert n_varied > 0


def test_freq_init_is_used_for_fill_up():
    method, result, _ = _run(_with_init(FILL_UP, FREQ), 2000)
    origins = _origins_of_new_children(method, result)
    assert origins.count("freq_weighted") >= 8
    assert "uniform" not in origins
    for ev in result.evaluations:
        assert ev.candidate.origin != "uniform"


@pytest.mark.parametrize("config", ["exp01", "fill_up"])
@pytest.mark.parametrize("budget", [3, 37, 500, 2000])
def test_budget_fully_accounted_with_freq_init(config, budget):
    base = {"exp01": EXP01, "fill_up": FILL_UP}[config]
    method, result, access = _run(_with_init(base, FREQ), budget)
    assert result.queries_used == access.used == len(result.evaluations)
    assert result.queries_used <= budget
    assert budget - result.queries_used < 4
    n_rerank = 0
    for ev in result.evaluations:
        if ev.phase == "rerank":
            n_rerank += 1
    assert n_rerank == min(math.floor(0.2 * budget / 8), 128) * 8


@pytest.mark.parametrize("config", ["exp01", "fill_up"])
def test_freq_init_is_deterministic(config):
    base = {"exp01": EXP01, "fill_up": FILL_UP}[config]
    params = _with_init(base, FREQ)
    a = fingerprint(params, 1000)
    b = fingerprint(params, 1000)
    assert a == b
    method, c, _ = _run(params, 1000, seed=2)
    assert list(method.last_trace.generations[0].evaluated[:8]) != a["initial_head"]


def test_freq_init_changes_the_run_relative_to_default():
    params, budget = PINNED_CASES["exp01"]
    assert fingerprint(_with_init(params, FREQ), budget)["evaluations"] != PINNED["exp01"]["evaluations"]


# --- statistical test: the initial population follows the frequency prior --------------


def _initial_letter_counts(init: dict | None) -> np.ndarray:
    """Letter counts over the initial population of a pop=256 run (about 1400 letters)."""
    method, _, _ = _run(_with_init({"pop": 256, "offspring": 16}, init), 1400, seed=3)
    initial = method.last_trace.generations[0].evaluated
    assert len(initial) == 256
    counts = np.zeros(len(ALPHABET))
    for s in initial:
        for ch in s:
            counts[ALPHABET.index(ch)] += 1
    return counts


def _total_variation(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.abs(p - q).sum())


def test_freq_init_moves_initial_letter_distribution_to_frequency_table():
    freq = letter_probabilities()
    uniform = np.full(len(ALPHABET), 1.0 / len(ALPHABET))
    log_ratio = np.log(freq / uniform)

    counts_freq = _initial_letter_counts(FREQ)
    counts_unif = _initial_letter_counts(None)
    emp_freq = counts_freq / counts_freq.sum()
    emp_unif = counts_unif / counts_unif.sum()

    # Goodness of fit against uniform (every expected count is > 50, so chi-square applies).
    assert chisquare(counts_unif, counts_unif.sum() * uniform).pvalue > 1e-3
    assert chisquare(counts_freq, counts_freq.sum() * uniform).pvalue < 1e-12

    # Per-letter log-likelihood ratio log(p_freq / p_uniform): about +KL(freq||unif) = +0.36
    # nats under the frequency table, and about -KL(unif||freq) (negative) under uniform.
    llr_freq = float(emp_freq @ log_ratio)
    llr_unif = float(emp_unif @ log_ratio)
    assert llr_freq > 0.25, llr_freq
    assert llr_unif < 0.0, llr_unif

    # The freq-init sample sits near the table and far from uniform; the default the reverse.
    gap = _total_variation(freq, uniform)
    assert _total_variation(emp_freq, freq) < gap / 3
    assert _total_variation(emp_unif, uniform) < gap / 3
    assert _total_variation(emp_freq, uniform) > 2 * gap / 3
