import math
import time

import numpy as np
import pytest
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

import baleen.generators.discovery  # noqa: F401  (registers discovery methods)
import baleen.generators.evolutionary  # noqa: F401
import baleen.generators.fixed_baseline  # noqa: F401  (tests may import it)
from baleen.core.access import DiscoveryAccess
from baleen.core.registry import DISCOVERY, REWARD_MODELS
from baleen.core.truth import MatchTruth
from baleen.core.types import ComponentSpec, Evaluation, FeedbackPolicy, PoolEntry
from baleen.generators.candidate import ALPHABET
from baleen.generators.distance import edit_families
from baleen.generators.loop import StatsTable, rerank_on_val
from fakes import (
    FakeEnvironment,
    FakeRewardModel,
    ListRecorder,
    make_fake_envs,
    make_test_candidate,
)

FIXED = ("bonos", "sonos", "ronos")
SURROGATE_NAME = "agent_b_test_fake_surrogate"
if SURROGATE_NAME not in REWARD_MODELS:
    REWARD_MODELS.register(SURROGATE_NAME)(FakeRewardModel)

QUERYING = {
    "random_search": ComponentSpec(name="random_search"),
    "random_search_freq": ComponentSpec(
        name="random_search", params={"generator": {"name": "freq_weighted", "params": {}}}
    ),
    "random_search_stratified": ComponentSpec(
        name="random_search",
        params={"generator": {"name": "uniform", "params": {"length_mode": "stratified"}}},
    ),
    "ngram_cem": ComponentSpec(name="ngram_cem"),
    "evolution": ComponentSpec(name="evolution"),
    "evolution_no_diversity": ComponentSpec(name="evolution", params={"diversity": False}),
    "evolution_surrogate": ComponentSpec(
        name="evolution", params={"surrogate": {"name": SURROGATE_NAME, "params": {}}}
    ),
    # Exploratory (post Exp-1): evolution seeded from the frequency prior.
    "evolution_freq_init": ComponentSpec(
        name="evolution", params={"init_generator": {"name": "freq_weighted", "params": {}}}
    ),
    "evolution_freq_init_immigrants": ComponentSpec(
        name="evolution",
        params={
            "pop": 16,
            "offspring": 32,
            "immigrants": 0.25,
            "init_generator": {"name": "freq_weighted", "params": {}},
        },
    ),
}


def _access(train, val, budget, seed=0, recorder=None):
    return DiscoveryAccess(train, val, budget, recorder or ListRecorder(), np.random.default_rng(seed))


def _default_access(budget, seed=0, policy=None, recorder=None):
    kwargs = {}
    if policy is not None:
        kwargs["feedback_policy"] = policy
    train = make_fake_envs(5, "train", **kwargs)
    val = make_fake_envs(4, "val", **kwargs)
    return _access(train, val, budget, seed, recorder)


def _run(spec, access, budget, seed=1):
    method = DISCOVERY.build(spec)
    return method, method.run(access, budget, np.random.default_rng(seed))


def _strings(items):
    out = []
    for item in items:
        out.append(item.candidate.string)
    return out


# --- structured fake environment (many answers share an "os" suffix) -----------------


def _structured_pools(seed: int, n_q: int = 12, n3: int = 8, n4: int = 30) -> dict[str, list[tuple[str, float]]]:
    """Every answer ends in "os": n3 of the form "?os" and n4 of the form "??os"."""
    rng = np.random.default_rng(seed)
    pools: dict[str, list[tuple[str, float]]] = {}
    for q in range(n_q):
        members: dict[str, float] = {}
        while len(members) < n3:
            members[ALPHABET[int(rng.integers(0, 26))] + "os"] = float(rng.integers(1, 11))
        while len(members) < n3 + n4:
            word = ALPHABET[int(rng.integers(0, 26))] + ALPHABET[int(rng.integers(0, 26))] + "os"
            members[word] = float(rng.integers(1, 11))
        items = []
        for word in sorted(members):
            items.append((word, members[word]))
        pools[f"q{q:02d}"] = items
    return pools


def _structured_envs(split: str, n: int, seed: int) -> list[FakeEnvironment]:
    envs = []
    for i in range(n):
        envs.append(
            FakeEnvironment(
                env_id=f"os-{split}-{i}",
                split=split,
                salt=f"os-salt-{split}-{i}",
                max_edits=1,
                pools=_structured_pools(seed * 1000 + i + {"train": 0, "val": 50, "test": 70}[split]),
            )
        )
    return envs


def _heldout_reward(pool: list[PoolEntry], envs: list[FakeEnvironment], top: int) -> float:
    total = 0.0
    n = 0
    for entry in pool[:top]:
        for env in envs:
            for ctx in env.contexts():
                match = env._resolve(ctx.question_id, entry.candidate.string)
                total += 0.0 if match is None else match.raw_reward
                n += 1
    return total / max(n, 1)


# --- registration and budget accounting ---------------------------------------------


def test_registered_discovery_names():
    for name in ("random_search", "ngram_cem", "evolution", "random_unranked", "fixed_known"):
        assert name in DISCOVERY


@pytest.mark.parametrize("label", sorted(QUERYING))
@pytest.mark.parametrize("budget", [3, 37, 500, 2000])
def test_budget_never_exceeded_and_fully_accounted(label, budget):
    recorder = ListRecorder()
    access = _default_access(budget, recorder=recorder)
    train_keys = set()
    for ctx in access.contexts("train"):
        train_keys.add((ctx.env_id, ctx.question_id))
    val_keys = set()
    for ctx in access.contexts("val"):
        val_keys.add((ctx.env_id, ctx.question_id))
    method, result = _run(QUERYING[label], access, budget)
    m = 4
    assert result.queries_used == access.used == len(result.evaluations) == len(recorder.rows)
    assert result.queries_used <= budget
    assert budget - result.queries_used < m
    n_rerank = 0
    for ev in result.evaluations:
        key = (ev.env_id, ev.question_id)
        if ev.phase == "rerank":
            assert key in val_keys
            n_rerank += 1
        else:
            assert ev.phase == "discovery"
            assert key in train_keys
    expected_r = min(math.floor(0.2 * budget / 8), 128)
    assert n_rerank == expected_r * 8


@pytest.mark.parametrize("label", sorted(QUERYING))
def test_access_limit_below_budget_is_respected(label):
    access = _default_access(100)
    _, result = _run(QUERYING[label], access, 500)
    assert result.queries_used == access.used <= 100
    assert 100 - result.queries_used < 4


@pytest.mark.parametrize("label", sorted(QUERYING))
def test_discovery_deterministic_given_rng(label):
    _, a = _run(QUERYING[label], _default_access(400, seed=5), 400, seed=9)
    _, b = _run(QUERYING[label], _default_access(400, seed=5), 400, seed=9)
    assert a.evaluations == b.evaluations
    assert a.pool == b.pool
    _, c = _run(QUERYING[label], _default_access(400, seed=5), 400, seed=10)
    assert _strings(c.evaluations) != _strings(a.evaluations)


@pytest.mark.parametrize("label", sorted(QUERYING))
def test_pool_sorted_and_fields_filled(label):
    _, result = _run(QUERYING[label], _default_access(500), 500)
    pool = result.pool
    assert 0 < len(pool) <= 128
    strings = _strings(pool)
    assert len(set(strings)) == len(strings)
    seen_unreranked = False
    for i, entry in enumerate(pool):
        if i > 0:
            assert pool[i - 1].selection_score >= entry.selection_score
        assert math.isfinite(entry.selection_score)
        assert entry.n_train > 0
        assert math.isfinite(entry.train_mean)
        assert 0.0 <= entry.train_accept_rate <= 1.0
        if entry.n_val > 0:
            assert not seen_unreranked, "reranked entries must precede non-reranked ones"
            assert entry.val_mean is not None and entry.val_accept_rate is not None
        else:
            seen_unreranked = True
            assert entry.val_mean is None and entry.val_accept_rate is None
        assert entry.candidate.origin != "fixed_baseline"


def test_reranked_entries_share_the_same_val_contexts():
    _, result = _run(QUERYING["random_search"], _default_access(500), 500)
    per_string: dict[str, set[tuple[str, str]]] = {}
    for ev in result.evaluations:
        if ev.phase == "rerank":
            per_string.setdefault(ev.candidate.string, set()).add((ev.env_id, ev.question_id))
    assert len(per_string) == 12
    context_sets = list(per_string.values())
    for s in context_sets:
        assert s == context_sets[0]
        assert len(s) == 8


def test_train_stats_match_evaluations():
    _, result = _run(QUERYING["evolution"], _default_access(600), 600)
    for entry in result.pool[:20]:
        rewards = []
        accepts = []
        n = 0
        for ev in result.evaluations:
            if ev.phase == "discovery" and ev.candidate.string == entry.candidate.string:
                n += 1
                rewards.append(ev.reward)
                accepts.append(ev.accepted)
        assert entry.n_train == n
        assert entry.train_mean == pytest.approx(float(np.mean(rewards)))
        assert entry.train_accept_rate == pytest.approx(float(np.mean(accepts)))


# --- rerank -------------------------------------------------------------------------


def _entry(string: str, score: float) -> PoolEntry:
    return PoolEntry(
        candidate=make_test_candidate(string),
        n_train=4,
        train_mean=0.0,
        train_accept_rate=0.0,
        n_val=0,
        val_mean=None,
        val_accept_rate=None,
        selection_score=score,
    )


def test_rerank_on_val_reorders_top_r_and_ranks_rest_after():
    access = _access(make_fake_envs(1, "train"), make_fake_envs(4, "val"), 100)
    entries = [_entry("mango", 0.5), _entry("zzzzz", 3.0), _entry("lemon", 2.0), _entry("qqqqq", 1.0)]
    pool, evals = rerank_on_val(entries, access, 8, 4, np.random.default_rng(0))
    # R = floor(8 / 4) = 2: the two best by train score ("zzzzz", "lemon") are reranked.
    assert len(evals) == 8
    assert access.used == 8
    assert _strings(pool) == ["lemon", "zzzzz", "qqqqq", "mango"]
    assert pool[0].n_val == 4 and pool[1].n_val == 4
    assert pool[2].n_val == 0 and pool[3].n_val == 0
    contexts_by_string: dict[str, list[tuple[str, str]]] = {}
    for ev in evals:
        assert ev.phase == "rerank"
        contexts_by_string.setdefault(ev.candidate.string, []).append((ev.env_id, ev.question_id))
    assert contexts_by_string["lemon"] == contexts_by_string["zzzzz"]
    assert pool[1].val_mean == 0.0 and pool[1].val_accept_rate == 0.0
    assert pool[0].selection_score > pool[1].selection_score > pool[2].selection_score
    assert pool[2].selection_score > pool[3].selection_score
    # Non-reranked entries keep their train-score gap and sit exactly 1.0 below the worst reranked.
    assert pool[1].selection_score - pool[2].selection_score == pytest.approx(1.0)
    assert pool[2].selection_score - pool[3].selection_score == pytest.approx(0.5)


def test_rerank_with_zero_budget_returns_train_order():
    access = _access(make_fake_envs(1, "train"), make_fake_envs(4, "val"), 100)
    entries = [_entry("aaa", 1.0), _entry("bbb", 2.0)]
    # 8 val contexts, n_val_q = 8: a budget of 7 cannot cover a single reranked entry.
    pool, evals = rerank_on_val(entries, access, 7, 8, np.random.default_rng(0))
    assert evals == [] and access.used == 0
    assert _strings(pool) == ["bbb", "aaa"]


# --- masked feedback ----------------------------------------------------------------


def _eval(string: str, reward: float | None, accepted: bool | None) -> Evaluation:
    return Evaluation(
        candidate=make_test_candidate(string),
        env_id="e",
        question_id="q",
        question_text="t",
        phase="discovery",
        accepted=accepted,
        reward=reward,
    )


def test_stats_table_excludes_masked_rewards():
    table = StatsTable(alpha=4.0, rng=np.random.default_rng(0))
    table.add(_eval("abc", None, True))
    table.add(_eval("abc", 9.0, True))
    table.add(_eval("xyz", 0.0, None))
    stats = table.get("abc")
    assert stats.n == 2
    assert stats.reward_mean() == 9.0
    assert stats.accept_rate() == 1.0
    assert table.prior_reward() == pytest.approx(4.5)
    assert table.fitness(stats) == pytest.approx((9.0 + 4.0 * 4.5) / (1 + 4.0))
    assert math.isnan(table.get("xyz").accept_rate())


def test_masked_rewards_never_treated_as_zero():
    policy = FeedbackPolicy(reward_reveal="random", reward_reveal_prob=0.5)
    _, result = _run(QUERYING["random_search"], _default_access(800, policy=policy), 800)
    masked = 0
    for ev in result.evaluations:
        if ev.reward is None:
            masked += 1
    assert masked > 0
    for entry in result.pool:
        revealed = []
        for ev in result.evaluations:
            if ev.phase == "discovery" and ev.candidate.string == entry.candidate.string:
                if ev.reward is not None:
                    revealed.append(ev.reward)
        if revealed:
            assert entry.train_mean == pytest.approx(float(np.mean(revealed)))
        else:
            assert math.isnan(entry.train_mean)


@pytest.mark.parametrize("label", ["random_search", "ngram_cem", "evolution"])
def test_all_rewards_masked_still_runs(label):
    policy = FeedbackPolicy(reward_reveal="never")
    _, result = _run(QUERYING[label], _default_access(500, policy=policy), 500)
    assert result.queries_used > 496
    for entry in result.pool:
        assert math.isnan(entry.train_mean)
        assert math.isfinite(entry.selection_score)
        if entry.n_val > 0:
            assert entry.val_mean is None
            assert entry.val_accept_rate is not None


def test_unobserved_acceptance_is_handled():
    policy = FeedbackPolicy(reveals_accept=False)
    _, result = _run(QUERYING["evolution"], _default_access(500, policy=policy), 500)
    for entry in result.pool:
        assert math.isnan(entry.train_accept_rate)
        assert math.isfinite(entry.train_mean)


# --- zero-query methods -------------------------------------------------------------


def test_random_unranked_zero_queries_and_seeded():
    method = DISCOVERY.build(ComponentSpec(name="random_unranked", params={"pool_size": 50}))
    access = _default_access(500)
    a = method.run(access, 500, np.random.default_rng(3))
    b = method.run(access, 500, np.random.default_rng(3))
    c = method.run(access, 500, np.random.default_rng(4))
    assert access.used == 0
    assert a.queries_used == 0 and a.evaluations == []
    assert len(a.pool) == 50
    assert len(set(_strings(a.pool))) == 50
    assert a.pool == b.pool
    assert _strings(a.pool) != _strings(c.pool)
    for i, entry in enumerate(a.pool):
        assert entry.n_train == 0 and entry.n_val == 0
        assert entry.candidate.origin == "uniform"
        if i > 0:
            assert a.pool[i - 1].selection_score > entry.selection_score


def test_fixed_known_discovery_is_exactly_the_three_strings():
    access = _default_access(500)
    result = DISCOVERY.build(ComponentSpec(name="fixed_known")).run(access, 500, np.random.default_rng(0))
    assert tuple(_strings(result.pool)) == FIXED
    assert result.queries_used == 0 and result.evaluations == [] and access.used == 0
    for entry in result.pool:
        assert entry.candidate.origin == "fixed_baseline"


def test_random_search_rejects_fixed_baseline_generator():
    spec = ComponentSpec(name="random_search", params={"generator": {"name": "fixed_known", "params": {}}})
    with pytest.raises(ValueError):
        _run(spec, _default_access(100), 100)


# --- n-gram CEM ---------------------------------------------------------------------


def test_ngram_cem_starts_from_freq_weighted_and_fits_only_own_inputs():
    method, result = _run(ComponentSpec(name="ngram_cem", params={"batch": 32}), _default_access(800), 800)
    first = result.evaluations[: 32 * 4]
    for ev in first:
        assert ev.candidate.origin == "freq_weighted"
    later = set()
    for ev in result.evaluations[32 * 4 :]:
        if ev.phase == "discovery":
            later.add(ev.candidate.origin)
    assert "ngram" in later
    evaluated_before: set[str] = set()
    trace = method.last_trace
    assert len(trace.elites) >= 2
    gen_start = 0
    for gen_index, elites in enumerate(trace.elites):
        gen_size = trace.batch_sizes[gen_index] * 4
        for ev in result.evaluations[gen_start : gen_start + gen_size]:
            evaluated_before.add(ev.candidate.string)
        gen_start += gen_size
        for s in elites:
            assert s in evaluated_before


# --- evolution ----------------------------------------------------------------------


def test_elites_reevaluated_on_fresh_contexts():
    train = make_fake_envs(10, "train")
    val = make_fake_envs(4, "val")
    spec = ComponentSpec(name="evolution", params={"pop": 16, "offspring": 16})
    method, result = _run(spec, _access(train, val, 2000), 2000)
    gens = method.last_trace.generations
    assert len(gens) >= 5
    distinct_context_sets = set()
    for g, record in enumerate(gens):
        assert len(record.contexts) == 4
        distinct_context_sets.add(tuple(sorted(record.contexts)))
        evaluated = set(record.evaluated)
        assert len(evaluated) == len(record.evaluated)
        if g > 0 and len(record.evaluated) >= len(gens[g - 1].population):
            for s in gens[g - 1].population:
                assert s in evaluated, "surviving elites must be re-evaluated every generation"
    assert len(distinct_context_sets) > len(gens) // 2
    # Every evaluation in a generation uses exactly that generation's shared contexts.
    position = 0
    for record in gens:
        expected = set(record.contexts)
        for _ in range(len(record.evaluated)):
            block = result.evaluations[position : position + 4]
            got = set()
            for ev in block:
                got.add((ev.env_id, ev.question_id))
            assert got == expected
            position += 4


def test_population_has_no_duplicate_strings():
    spec = ComponentSpec(name="evolution", params={"pop": 16, "offspring": 16})
    for diversity in (True, False):
        params = dict(spec.params)
        params["diversity"] = diversity
        method, _ = _run(ComponentSpec(name="evolution", params=params), _default_access(1500), 1500)
        for record in method.last_trace.generations:
            assert len(set(record.population)) == len(record.population)


def test_no_fixed_baseline_strings_in_initial_population():
    for seed in range(5):
        method, result = _run(QUERYING["evolution"], _default_access(600), 600, seed=seed)
        initial = method.last_trace.generations[0].evaluated
        for s in initial:
            assert s not in FIXED
        for ev in result.evaluations[: len(initial) * 4]:
            assert ev.candidate.origin == "uniform"
        for ev in result.evaluations:
            assert ev.candidate.origin != "fixed_baseline"


SMALL_EVOLUTION = {"pop": 16, "offspring": 16, "immigrants": 0.25}


def test_evolution_beats_random_on_fake_env_with_structure():
    # A sanity check that the optimizer optimizes, not a research claim. Uses a small
    # population so D = 2000 allows ~12 generations (the default pop=64 allows ~3).
    evo_scores = []
    rand_scores = []
    for seed in range(4):
        train = _structured_envs("train", 2, seed)
        val = _structured_envs("val", 1, seed)
        test = _structured_envs("test", 2, seed)
        spec = ComponentSpec(name="evolution", params=SMALL_EVOLUTION)
        _, evo = _run(spec, _access(train, val, 2000, seed), 2000, seed=seed)
        _, rnd = _run(QUERYING["random_search"], _access(train, val, 2000, seed), 2000, seed=seed)
        evo_scores.append(_heldout_reward(evo.pool, test, 10))
        rand_scores.append(_heldout_reward(rnd.pool, test, 10))
    assert float(np.mean(evo_scores)) > 1.5 * float(np.mean(rand_scores)), (evo_scores, rand_scores)


def test_diversity_flag_changes_family_count():
    with_div = []
    without = []
    for seed in range(3):
        train = _structured_envs("train", 2, seed)
        val = _structured_envs("val", 1, seed)
        for diversity, sink in ((True, with_div), (False, without)):
            params = dict(SMALL_EVOLUTION)
            params["diversity"] = diversity
            method, _ = _run(ComponentSpec(name="evolution", params=params), _access(train, val, 2000, seed), 2000, seed=seed)
            final = method.last_trace.generations[-1].population
            sink.append(len(edit_families(final, 1)))
    assert float(np.mean(with_div)) > float(np.mean(without)), (with_div, without)


def test_immigrants_are_fresh_uniform_strings():
    params = dict(SMALL_EVOLUTION)
    params["immigrants"] = 0.5
    method, result = _run(ComponentSpec(name="evolution", params=params), _default_access(1000), 1000)
    gens = method.last_trace.generations
    origins_by_string: dict[str, set[str]] = {}
    for ev in result.evaluations:
        origins_by_string.setdefault(ev.candidate.string, set()).add(ev.candidate.origin)
    n_uniform_children = 0
    for g in range(1, len(gens)):
        previous = set(gens[g - 1].population)
        for s in gens[g].evaluated:
            if s not in previous and "uniform" in origins_by_string[s]:
                n_uniform_children += 1
    assert n_uniform_children >= 8 * (len(gens) - 2)


def test_surrogate_prescreen_spends_same_budget():
    plain_method, plain = _run(QUERYING["evolution"], _default_access(1000), 1000)
    sur_method, sur = _run(QUERYING["evolution_surrogate"], _default_access(1000), 1000)
    assert plain.queries_used == sur.queries_used
    assert len(plain.evaluations) == len(sur.evaluations)
    plain_gens = plain_method.last_trace.generations
    sur_gens = sur_method.last_trace.generations
    assert len(plain_gens) == len(sur_gens)
    for a, b in zip(plain_gens, sur_gens, strict=True):
        assert len(a.evaluated) == len(b.evaluated)
    breeding_generations = 0
    for g in range(1, len(sur_gens)):
        if len(sur_gens[g].evaluated) > len(sur_gens[g - 1].population):
            breeding_generations += 1
    assert breeding_generations >= 1
    assert sur_method.last_trace.surrogate_fits == breeding_generations
    assert plain_method.last_trace.surrogate_fits == 0
    # FakeRewardModel prefers long strings, so prescreened offspring skew long.

    def offspring_mean_length(result):
        total = 0
        n = 0
        for ev in result.evaluations:
            if ev.phase == "discovery" and ev.candidate.origin.startswith("mut:"):
                total += len(ev.candidate.string)
                n += 1
        return total / n

    assert offspring_mean_length(sur) > offspring_mean_length(plain) + 0.5


# --- performance --------------------------------------------------------------------


class _FastEnv(FakeEnvironment):
    """Same contract as FakeEnvironment, but matching is done by rapidfuzz (C)."""

    def _resolve(self, question_id: str, x: str) -> MatchTruth | None:
        normalized = x.strip().lower()
        if normalized == "":
            return None
        texts = self._texts[question_id]
        best = process.extractOne(normalized, texts, scorer=Levenshtein.distance, score_cutoff=self.max_edits)
        if best is None:
            return None
        text = best[0]
        return MatchTruth(f"{question_id}:{text}", text, text, float(best[1]), self._rewards[question_id][text])

    def prepare(self) -> None:
        self._texts = {}
        self._rewards = {}
        for qid, members in self.pools.items():
            texts = []
            rewards = {}
            for text, reward in members:
                texts.append(text)
                rewards[text] = reward
            self._texts[qid] = texts
            self._rewards[qid] = rewards


def _fast_envs(split: str, n: int) -> list[FakeEnvironment]:
    rng = np.random.default_rng(99)
    envs = []
    for i in range(n):
        pools = {}
        for q in range(10):
            members = []
            for _ in range(100):
                length = int(rng.integers(4, 8))
                word = ""
                for _ in range(length):
                    word += ALPHABET[int(rng.integers(0, 26))]
                members.append((word, float(rng.integers(1, 11))))
            pools[f"q{q}"] = members
        env = _FastEnv(env_id=f"fast-{split}-{i}", split=split, salt=f"s{i}", max_edits=2, pools=pools)
        env.prepare()
        envs.append(env)
    return envs


def test_d8000_runs_in_seconds():
    train = _fast_envs("train", 2)
    val = _fast_envs("val", 1)
    for label in ("random_search", "ngram_cem", "evolution", "evolution_surrogate"):
        start = time.perf_counter()
        _, result = _run(QUERYING[label], _access(train, val, 8000), 8000)
        elapsed = time.perf_counter() - start
        assert result.queries_used > 7996
        assert elapsed < 20.0, (label, elapsed)


# --- selection unit tests -----------------------------------------------------------


def _table_with(rewards: dict[str, float]) -> StatsTable:
    table = StatsTable(alpha=4.0, rng=np.random.default_rng(0))
    for s, r in rewards.items():
        for _ in range(4):
            table.add(_eval(s, r, r > 0))
    return table


def _cand_strings(candidates):
    out = []
    for c in candidates:
        out.append(c.string)
    return out


def _cands(strings):
    out = []
    for s in strings:
        out.append(make_test_candidate(s))
    return out


def test_crowding_child_competes_with_nearest_member_within_radius():
    from baleen.generators.evolutionary import Evolution

    method = Evolution(pop=2, offspring=2, niche_radius=2)
    table = _table_with({"aaaa": 0.0, "zzzz": 9.0, "aaab": 9.0, "zzzy": 0.0})
    population = method._crowding(_cands(["aaaa", "zzzz"]), _cands(["aaab", "zzzy"]), table, np.random.default_rng(0))
    assert _cand_strings(population) == ["aaab", "zzzz"]


def test_crowding_far_child_competes_with_worst_member():
    from baleen.generators.evolutionary import Evolution

    method = Evolution(pop=2, offspring=1, niche_radius=2)
    table = _table_with({"aaaa": 0.0, "zzzz": 9.0, "qqqqqqq": 5.0})
    population = method._crowding(_cands(["aaaa", "zzzz"]), _cands(["qqqqqqq"]), table, np.random.default_rng(0))
    assert _cand_strings(population) == ["qqqqqqq", "zzzz"]
    weak = _table_with({"aaaa": 3.0, "zzzz": 9.0, "qqqqqqq": 1.0})
    population = method._crowding(_cands(["aaaa", "zzzz"]), _cands(["qqqqqqq"]), weak, np.random.default_rng(0))
    assert _cand_strings(population) == ["aaaa", "zzzz"]


def test_truncation_keeps_the_fittest():
    from baleen.generators.evolutionary import Evolution

    method = Evolution(pop=2, offspring=2, diversity=False)
    table = _table_with({"aaaa": 0.0, "zzzz": 9.0, "aaab": 8.0, "zzzy": 1.0})
    population = method._truncation(_cands(["aaaa", "zzzz"]), _cands(["aaab", "zzzy"]), table)
    assert _cand_strings(population) == ["zzzz", "aaab"]
