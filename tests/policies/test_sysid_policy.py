"""``sysid_dedup``: a transparent wrapper that skips predicted repeats and spends probes once per run."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

import baleen.environments.families  # noqa: F401 - registers the families (tests may build envs)
from baleen.core.access import open_episode
from baleen.core.interfaces import Environment, Policy
from baleen.core.registry import FAMILIES, POLICIES
from baleen.core.types import ComponentSpec, Context, Feedback, PoolEntry
from baleen.identification.probes import diagnostic_probes
from baleen.policies import bandits, greedy, random_policy, ranking  # noqa: F401 - registrations
from baleen.policies.ranking import FixedRankingPolicy
from baleen.policies.sysid import SysidDedupPolicy
from fakes import FakeEnvironment, FakeRewardModel, ListRecorder, make_pool
from test_firewall import scan_source

SYSID_SOURCE = Path(__file__).resolve().parents[2] / "src" / "baleen" / "policies" / "sysid.py"

# Levenshtein <= 1 on 4-5 letter strings is levenshtein/strict with case folding, which is in H54.
DUP_POOLS: dict[str, list[tuple[str, float]]] = {
    "q0": [
        ("lemon", 9.0),
        ("lemons", 4.0),
        ("mango", 5.0),
        ("peach", 7.0),
        ("guava", 3.0),
        ("apple", 1.0),
    ],
    "q1": [("mauve", 9.0), ("teal", 6.0), ("red", 1.0), ("olive", 4.0)],
    "q2": [("cedar", 8.0), ("maple", 6.0), ("birch", 3.0)],
}
DUP_TEXTS = {"q0": "Name a fruit", "q1": "Name a color", "q2": "Name a tree"}
# Clusters of near-variants: many pool strings autocorrect to the same answer.
DUP_POOL_STRINGS = [
    "lemon",
    "lemmn",
    "LEMON",
    "lemen",
    "mango",
    "mangu",
    "MANGO",
    "peach",
    "peech",
    "PEACH",
    "mauve",
    "mavve",
    "MAUVE",
    "teal",
    "teel",
    "TEAL",
    "olive",
    "olivv",
    "cedar",
    "cedor",
    "CEDAR",
    "maple",
    "mapel",
    "guava",
    "birch",
    "apple",
    "olove",
    "red",
]
BASES = {
    "fixed_ranking": {"name": "fixed_ranking", "params": {}},
    "random_pool": {"name": "random_pool", "params": {}},
    "greedy": {"name": "greedy", "params": {}},
    "eps_greedy": {"name": "eps_greedy", "params": {"eps": 0.3}},
    "ucb": {"name": "ucb", "params": {"beta": 1.0}},
    "thompson": {"name": "thompson", "params": {}},
}


class SpyRanking(FixedRankingPolicy):
    """fixed_ranking that records the lifecycle calls it receives."""

    name = "spy_ranking"

    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[str, str | None, int | None]] = []

    def begin_question(self, context: Context, budget: int) -> None:
        super().begin_question(context, budget)
        self.events.append(("begin_question", context.question_id, budget))

    def select(self):
        action = super().select()
        self.events.append(("select", action.string, None))
        return action

    def observe(self, feedback: Feedback) -> None:
        self.events.append(("observe", feedback.input_string, None))
        super().observe(feedback)


if "spy_ranking" not in POLICIES:
    POLICIES.register("spy_ranking")(SpyRanking)


def _dup_envs(n: int) -> list[FakeEnvironment]:
    envs = []
    for i in range(n):
        envs.append(
            FakeEnvironment(
                env_id=f"dup-{i}",
                split="val",
                salt=f"dup-salt-{i}",
                pools=DUP_POOLS,
                texts=DUP_TEXTS,
            )
        )
    return envs


def _deploy(
    policy: Policy,
    envs: Sequence[Environment],
    pool: Sequence[PoolEntry],
    K: int,
    seed: int,
    model=None,
) -> tuple[list[tuple[str, str, str, Feedback]], float]:
    """Drive the policy the way ``runner._drive_question`` does. Returns (log, total score)."""
    log: list[tuple[str, str, str, Feedback]] = []
    score = 0.0
    for e, env in enumerate(envs):
        policy.begin_run(list(pool), model, np.random.default_rng(seed + e))
        for context in env.contexts():
            handle = open_episode(
                env,
                context.question_id,
                K,
                ListRecorder(),
                np.random.default_rng(1000 + e),
                episode_id=f"{env.env_id}/{context.question_id}",
            )
            policy.begin_question(context, handle.budget_remaining)
            while not handle.done:
                action = policy.select()
                if action.kind == "stop":
                    break
                assert action.kind == "submit"  # probes are ordinary submissions
                feedback = handle.submit(action.string)
                policy.observe(feedback)
                log.append((env.env_id, context.question_id, action.string, feedback))
                score += float(feedback.reward or 0.0)
            policy.end_question()
        policy.end_run()
    return log, score


def _strings(log) -> list[tuple[str, str, str]]:
    out = []
    for env_id, qid, string, _ in log:
        out.append((env_id, qid, string))
    return out


def _sysid(**params) -> SysidDedupPolicy:
    return POLICIES.build(ComponentSpec(name="sysid_dedup", params=params))


@pytest.mark.parametrize("label", sorted(BASES))
@pytest.mark.parametrize("K", [1, 3, 7, 40])
def test_wrapper_is_transparent_at_threshold_one_without_probes(label, K):
    pool = make_pool(DUP_POOL_STRINGS)
    envs = _dup_envs(2)
    for model in (None, FakeRewardModel()):
        base_log, base_score = _deploy(
            POLICIES.build(ComponentSpec(**BASES[label])), envs, pool, K, 7, model
        )
        wrapped = _sysid(base=BASES[label], dedup_threshold=1.0, probes=0)
        log, score = _deploy(wrapped, envs, pool, K, 7, model)
        assert _strings(log) == _strings(base_log)
        assert score == base_score
        assert wrapped.n_probes == 0 and wrapped.n_fallbacks == 0


@pytest.mark.parametrize("max_skips", [0, 1, 2, 64])
def test_max_skips_bounds_base_proposals_per_select(max_skips):
    pool = make_pool(DUP_POOL_STRINGS)
    K = 8
    policy = _sysid(base={"name": "spy_ranking"}, max_skips=max_skips)
    env = _dup_envs(1)[0]
    policy.begin_run(pool, None, np.random.default_rng(0))
    spy = policy.base
    n_submitted = 0
    for context in env.contexts():
        handle = open_episode(
            env,
            context.question_id,
            K,
            ListRecorder(),
            np.random.default_rng(1),
            episode_id=context.question_id,
        )
        policy.begin_question(context, handle.budget_remaining)
        while not handle.done:
            before = 0
            for kind, _s, _b in spy.events:
                before += int(kind == "select")
            action = policy.select()
            after = 0
            for kind, _s, _b in spy.events:
                after += int(kind == "select")
            assert after - before <= max(1, max_skips + 1)
            if action.kind == "stop":
                break
            policy.observe(handle.submit(action.string))
            n_submitted += 1
        policy.end_question()
    assert n_submitted == K * len(env.contexts())  # the budget is always spent with this pool


@pytest.mark.parametrize("label", ["fixed_ranking", "greedy"])
@pytest.mark.parametrize("K", [4, 5, 6])
def test_dedup_scores_strictly_higher_than_base_at_equal_k(label, K):
    """Deterministic bases. (From K = 8 on, the next q0 strings in this pool are all rejections,
    so removing repeats cannot add score there; the two tie, which is also correct.)"""
    pool = make_pool(DUP_POOL_STRINGS)
    envs = _dup_envs(3)
    base_log, base_score = _deploy(POLICIES.build(ComponentSpec(**BASES[label])), envs, pool, K, 11)
    dedup = _sysid(base=BASES[label], dedup_threshold=0.5)
    log, score = _deploy(dedup, envs, pool, K, 11)
    assert score > base_score
    n_dup_base = 0
    for *_, feedback in base_log:
        n_dup_base += int(bool(feedback.duplicate))
    n_dup = 0
    for *_, feedback in log:
        n_dup += int(bool(feedback.duplicate))
    assert n_dup < n_dup_base
    assert dedup.n_skips > 0
    # equal K: the same number of submissions per question (budget is never left unused here)
    assert len(log) == len(base_log)


def test_dedup_never_loses_on_the_first_question_with_a_random_base():
    """random_pool draws once per select over the same remaining arms whether the wrapper submits
    or skips, so in a run's FIRST question the wrapper's proposals are exactly the base's: it
    submits them minus predicted repeats, then continues. That is a paired comparison per seed.
    (Later questions are not paired: the extra draws shift the rng stream.)"""
    pool = make_pool(DUP_POOL_STRINGS)
    base_total = 0.0
    dedup_total = 0.0
    for seed in range(20):
        base_log, _ = _deploy(
            POLICIES.build(ComponentSpec(name="random_pool")), _dup_envs(1), pool, 5, 100 + seed
        )
        log, _ = _deploy(_sysid(base={"name": "random_pool"}), _dup_envs(1), pool, 5, 100 + seed)
        base_q0 = 0.0
        for _e, qid, _s, feedback in base_log:
            if qid == "q0":
                base_q0 += float(feedback.reward or 0.0)
        dedup_q0 = 0.0
        for _e, qid, _s, feedback in log:
            if qid == "q0":
                dedup_q0 += float(feedback.reward or 0.0)
        assert dedup_q0 >= base_q0, seed
        base_total += base_q0
        dedup_total += dedup_q0
    assert dedup_total > base_total


def test_skipped_strings_are_deferred_and_used_when_the_pool_runs_out():
    """Only variants of one answer: every later proposal is a predicted repeat. The wrapper must
    still spend the budget (least-likely duplicate first), then stop once nothing is left."""
    pool = make_pool(["lemon", "lemmn", "LEMON", "lemen"])
    policy = _sysid(dedup_threshold=0.5)
    log, _ = _deploy(policy, _dup_envs(1)[:1], pool, 10, 0)
    q0 = []
    for _env, qid, string, _fb in log:
        if qid == "q0":
            q0.append(string)
    assert q0[0] == "lemon"
    assert sorted(q0) == sorted(["lemon", "lemmn", "LEMON", "lemen"])  # all spent, none repeated
    assert policy.n_fallbacks == 3


def test_probes_cost_budget_are_counted_and_can_score():
    """battery strategy: probes are UPPER, Title, +s of the anchor. "lemons" is a real answer."""
    pool = make_pool(DUP_POOL_STRINGS)
    K = 6
    base_log, _ = _deploy(
        POLICIES.build(ComponentSpec(name="fixed_ranking")), _dup_envs(2), pool, K, 5
    )
    policy = _sysid(dedup_threshold=1.0, probes=3, probe_strategy="battery")
    log, _ = _deploy(policy, _dup_envs(2), pool, K, 5)
    by_question: dict[tuple[str, str], list[tuple[str, Feedback]]] = {}
    for env_id, qid, string, feedback in log:
        by_question.setdefault((env_id, qid), []).append((string, feedback))
    base_by_question: dict[tuple[str, str], list[str]] = {}
    for env_id, qid, string, _ in base_log:
        base_by_question.setdefault((env_id, qid), []).append(string)
    for env_id in ("dup-0", "dup-1"):
        q0 = by_question[(env_id, "q0")]
        strings = []
        for string, _ in q0:
            strings.append(string)
        # anchor, 3 probes, then the base resumes; "LEMON" (also a pool string) is never resubmitted
        assert strings == ["lemon", "LEMON", "Lemon", "lemons", "lemmn", "lemen"]
        assert len(strings) == K  # probes consumed budget
        assert q0[3][1].reward == 4.0  # the plural probe hit a new answer and scored
        for qid in ("q1", "q2"):  # no probes outside the probe question
            later = []
            for string, _ in by_question[(env_id, qid)]:
                later.append(string)
            assert later == base_by_question[(env_id, qid)]
    assert policy.n_probes == 3  # counter is per run (the last run here)
    assert policy.probe_question == "q0"


@pytest.mark.parametrize("strategy", ["eig", "random"])
def test_probes_are_diagnostic_probes_of_the_anchor_once_per_run(strategy):
    pool = make_pool(DUP_POOL_STRINGS)
    K = 8
    policy = _sysid(probes=3, probe_strategy=strategy)
    log, _ = _deploy(policy, _dup_envs(2), pool, K, 9)
    probe_strings = set()
    for probe in diagnostic_probes("lemon"):
        probe_strings.add(probe.string)
    pool_set = set(DUP_POOL_STRINGS)
    for env_id in ("dup-0", "dup-1"):
        per_question: dict[str, list[str]] = {}
        for e, qid, string, _ in log:
            if e == env_id:
                per_question.setdefault(qid, []).append(string)
        assert per_question["q0"][0] == "lemon"
        non_pool_q0 = []
        for string in per_question["q0"]:
            if string not in pool_set:
                non_pool_q0.append(string)
        assert 1 <= len(non_pool_q0) <= 3
        for string in non_pool_q0:
            assert string in probe_strings
        assert len(per_question["q0"]) == K
        for qid in ("q1", "q2"):
            for string in per_question[qid]:
                assert string in pool_set
    assert policy.n_probes == 3


def test_no_probes_when_the_anchor_uses_the_last_unit_of_budget():
    pool = make_pool(DUP_POOL_STRINGS)
    base_log, _ = _deploy(
        POLICIES.build(ComponentSpec(name="fixed_ranking")), _dup_envs(1), pool, 1, 2
    )
    policy = _sysid(dedup_threshold=1.0, probes=3)
    log, _ = _deploy(policy, _dup_envs(1), pool, 1, 2)
    assert _strings(log) == _strings(base_log)
    assert policy.n_probes == 0 and policy.probe_question is None


def test_base_lifecycle_is_consistent_under_skips_and_probes():
    pool = make_pool(DUP_POOL_STRINGS)
    K = 7
    policy = _sysid(base={"name": "spy_ranking"}, dedup_threshold=0.5, probes=3)
    log, _ = _deploy(policy, _dup_envs(1), pool, K, 4)
    spy = policy.base
    assert spy.events[0] == ("begin_question", "q0", K * (policy.max_skips + 1))
    proposed: set[str] = set()
    observed: set[str] = set()
    pool_set = set(DUP_POOL_STRINGS)
    n_observe = 0
    for kind, string, budget in spy.events:
        if kind == "begin_question":
            assert budget is not None and budget >= K
            proposed = set()
            observed = set()
        elif kind == "select" and string is not None:
            proposed.add(string)
        elif kind == "observe":
            n_observe += 1
            assert string in proposed  # only feedback for its own proposals
            assert string not in observed  # each at most once per question
            assert string in pool_set
            observed.add(string)
    n_non_pool = 0
    for _env, _qid, string, _fb in log:
        if string not in pool_set:
            n_non_pool += 1
    assert policy.n_probes == 3
    assert 1 <= n_non_pool <= 3  # a probe may coincide with a pool string ("LEMON")
    assert n_observe == len(log) - policy.n_probes  # probe feedback never reaches the base
    assert policy.n_skips > 0


@pytest.mark.parametrize("label", ["eps_greedy", "thompson"])
@pytest.mark.parametrize("strategy", ["eig", "random"])
def test_deterministic_given_rng(label, strategy):
    pool = make_pool(DUP_POOL_STRINGS)
    params = {"base": BASES[label], "dedup_threshold": 0.5, "probes": 3, "probe_strategy": strategy}
    first, score_1 = _deploy(_sysid(**params), _dup_envs(2), pool, 6, 21)
    reused = _sysid(**params)
    _deploy(reused, _dup_envs(2), pool, 6, 99)  # a different run first; begin_run must reset
    second, score_2 = _deploy(reused, _dup_envs(2), pool, 6, 21)
    assert _strings(first) == _strings(second)
    assert score_1 == score_2


def test_posterior_sees_every_feedback_and_is_fresh_per_run():
    pool = make_pool(DUP_POOL_STRINGS)
    policy = _sysid(probes=2)
    log, _ = _deploy(policy, _dup_envs(1), pool, 5, 1)
    posterior = policy.posterior
    assert posterior is not None
    informative = 0
    for *_, feedback in log:
        if feedback.accepted is not None:
            informative += 1
    assert posterior.n_informative == informative
    first = policy.posterior
    _deploy(policy, _dup_envs(1), pool, 5, 1)
    assert policy.posterior is not first


def test_real_family_env_transparent_and_dedup_runs():
    """A real f3_mixed validation environment (hidden matcher drawn from H54)."""
    family = FAMILIES.build(ComponentSpec(name="f3_mixed"))
    cids = sorted(family.universe(0))[:4]
    env = family.make_environment(
        env_id="f3-val-0", split="val", category_ids=cids, instance_seed=17, world_seed=0
    )
    rng = np.random.default_rng(3)
    letters = "aeioulnrst"
    strings: list[str] = []
    while len(strings) < 30:
        chars = []
        for _ in range(int(rng.integers(3, 7))):
            chars.append(letters[int(rng.integers(0, len(letters)))])
        s = "".join(chars)
        if s not in strings:
            strings.append(s)
    with_variants: list[str] = []
    for s in strings:
        with_variants.append(s)
        with_variants.append(s.upper())
    pool = make_pool(with_variants)
    base_log, _ = _deploy(POLICIES.build(ComponentSpec(name="fixed_ranking")), [env], pool, 12, 0)
    log, _ = _deploy(_sysid(dedup_threshold=1.0), [env], pool, 12, 0)
    assert _strings(log) == _strings(base_log)
    dedup_log, _ = _deploy(_sysid(dedup_threshold=0.5, probes=3), [env], pool, 12, 0)
    per_question: dict[str, list[str]] = {}
    for _e, qid, string, _ in dedup_log:
        per_question.setdefault(qid, []).append(string)
    for strings_in_q in per_question.values():
        assert len(strings_in_q) <= 12
        assert len(set(strings_in_q)) == len(strings_in_q)  # never resubmits within a question


def test_constructor_validates_and_builds_from_yaml_params():
    policy = _sysid(
        base={"name": "ucb", "params": {"beta": 2.0}},
        dedup_threshold=0.3,
        max_skips=5,
        probes=2,
        probe_strategy="random",
    )
    assert policy.base.beta == 2.0
    assert policy.base_spec.name == "ucb"
    assert _sysid().base_spec.name == "fixed_ranking"
    with pytest.raises(ValueError):
        _sysid(dedup_threshold=1.5)
    with pytest.raises(ValueError):
        _sysid(max_skips=-1)
    with pytest.raises(ValueError):
        _sysid(probes=-1)
    with pytest.raises(KeyError):
        _sysid(probe_strategy="nope")
    with pytest.raises(RuntimeError):
        _sysid().select()


def test_sysid_module_respects_the_firewall():
    assert scan_source("policies/sysid.py", SYSID_SOURCE.read_text()) == []
    assert "answer_text" not in SYSID_SOURCE.read_text().replace("answer text", "")


# ------------------------------------------------------------------------- pi_new modes

# (score, blake2b-8 of "env/qid/string/reward|..." for K = 6, seed 11, 2 dup envs), produced by
# the code at commit 29f1306, before pi_new_mode existed.
GOLDEN_CONSTANT_RUNS = {
    ("fixed_ranking", 0): (42.0, "473aaae6f74d3c06"),
    ("fixed_ranking", 3): (42.0, "faaf79b315cd9b55"),
    ("greedy", 0): (58.0, "b649fe7dd52c7cca"),
    ("greedy", 3): (42.0, "c6e71e12a6d5824c"),
    ("thompson", 0): (72.0, "85cfac06bc65dc89"),
    ("thompson", 3): (37.0, "810936002f85d445"),
}


def _digest(log) -> str:
    parts = []
    for env_id, qid, string, feedback in log:
        parts.append(f"{env_id}/{qid}/{string}/{feedback.reward}")
    return hashlib.blake2b("|".join(parts).encode(), digest_size=8).hexdigest()


@pytest.mark.parametrize("key", sorted(GOLDEN_CONSTANT_RUNS))
def test_constant_mode_reproduces_the_pre_option_runs_bit_for_bit(key):
    base, probes = key
    pool = make_pool(DUP_POOL_STRINGS)
    for extra in (
        {},
        {"pi_new_mode": "constant"},
        {"pi_new_mode": "constant", "pi0": 0.3, "gamma": 7.0},
    ):
        policy = _sysid(base={"name": base}, probes=probes, **extra)
        log, score = _deploy(policy, _dup_envs(2), pool, 6, 11)
        assert (score, _digest(log)) == GOLDEN_CONSTANT_RUNS[key], extra


@pytest.mark.parametrize("label", ["fixed_ranking", "thompson"])
def test_distance_mode_is_transparent_at_threshold_one(label):
    pool = make_pool(DUP_POOL_STRINGS)
    base_log, _ = _deploy(POLICIES.build(ComponentSpec(**BASES[label])), _dup_envs(2), pool, 7, 3)
    log, _ = _deploy(
        _sysid(base=BASES[label], dedup_threshold=1.0, pi_new_mode="distance"),
        _dup_envs(2),
        pool,
        7,
        3,
    )
    assert _strings(log) == _strings(base_log)


def test_distance_mode_still_skips_exact_repeats_but_not_near_threshold_variants():
    """After "lemon" is credited, "LEMON" repeats it exactly under every case-folding hypothesis
    (d = 0) and is skipped; "lemmn"/"lemen" sit ON the strict bound (d / tau = 1) and, while
    the posterior is still broad, are no longer predicted repeats (they are in this tiny pool)."""
    pool = make_pool(DUP_POOL_STRINGS)
    base_log, _ = _deploy(
        POLICIES.build(ComponentSpec(name="fixed_ranking")), _dup_envs(1), pool, 4, 0
    )
    policy = _sysid(pi_new_mode="distance", pi0=0.05, gamma=2.0)
    log, _ = _deploy(policy, _dup_envs(1), pool, 4, 0)
    base_q0 = []
    for _e, qid, string, _fb in base_log:
        if qid == "q0":
            base_q0.append(string)
    q0 = []
    for _e, qid, string, _fb in log:
        if qid == "q0":
            q0.append(string)
    assert base_q0 == ["lemon", "lemmn", "LEMON", "lemen"]
    assert q0 == ["lemon", "lemmn", "lemen", "mango"]
    assert policy.n_skips >= 1


def test_distance_mode_is_deterministic_and_validated():
    pool = make_pool(DUP_POOL_STRINGS)
    params = {
        "base": BASES["thompson"],
        "probes": 3,
        "probe_strategy": "random",
        "pi_new_mode": "distance",
    }
    first, _ = _deploy(_sysid(**params), _dup_envs(2), pool, 6, 21)
    second, _ = _deploy(_sysid(**params), _dup_envs(2), pool, 6, 21)
    assert _strings(first) == _strings(second)
    with pytest.raises(ValueError):
        _sysid(pi_new_mode="nope")
    with pytest.raises(ValueError):
        _sysid(pi_new_mode="distance", pi0=1.0)
    with pytest.raises(ValueError):
        _sysid(pi_new_mode="distance", gamma=-0.5)
