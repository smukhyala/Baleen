from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
import pytest

from baleen.core.access import open_episode
from baleen.core.interfaces import EnsembleRewardModel, Policy, RewardModel
from baleen.core.registry import POLICIES
from baleen.core.types import ComponentSpec, Context, Feedback, PoolEntry, RewardPrediction
from baleen.policies import bandits, greedy, random_policy, ranking  # noqa: F401 - registrations
from fakes import FakeEnvironment, FakeRewardModel, ListRecorder, make_pool

POLICY_SPECS = {
    "random_pool": ComponentSpec(name="random_pool"),
    "fixed_ranking": ComponentSpec(name="fixed_ranking"),
    "greedy": ComponentSpec(name="greedy"),
    "eps_greedy": ComponentSpec(name="eps_greedy", params={"eps": 0.3}),
    "ucb": ComponentSpec(name="ucb", params={"beta": 1.0}),
    "thompson": ComponentSpec(name="thompson"),
}
ADAPTIVE = ["greedy", "eps_greedy", "ucb", "thompson"]
CTX = Context(env_id="e0", question_id="q0", question_text="Name a fruit")
CTX2 = Context(env_id="e0", question_id="q1", question_text="Name a color")
CTX3 = Context(env_id="e0", question_id="q2", question_text="Name a planet")

POOL_STRINGS = [
    "lemon", "mango", "apple", "lemmn", "mauve", "teal", "red", "rad", "mangu", "aple",
    "zzzzz", "qqqq", "lemons", "teals", "mavue", "xyz",
]


class StubModel(RewardModel):
    """Fixed expected rewards and stds per string; counts predict calls."""

    def __init__(self, expected: dict[str, float], std: dict[str, float] | None = None) -> None:
        self.expected = expected
        self.std = std if std is not None else {}
        self.calls = 0

    def fit(self, evaluations) -> None:
        return None

    def predict(self, strings: Sequence[str], context: Context | None) -> RewardPrediction:
        self.calls += 1
        e = np.array([self.expected.get(s, 1.0) for s in strings], dtype=float)
        sd = np.array([self.std.get(s, 0.0) for s in strings], dtype=float)
        p = np.full(len(strings), 0.5)
        return RewardPrediction(p, e / 0.5, e, sd, p * 0.2)


class StubEnsemble(EnsembleRewardModel):
    def __init__(self, members: list[StubModel]) -> None:
        self._members = members
        self.calls = 0

    @property
    def members(self) -> list[RewardModel]:
        return list(self._members)

    def fit(self, evaluations) -> None:
        return None

    def predict(self, strings: Sequence[str], context: Context | None) -> RewardPrediction:
        self.calls += 1
        preds = [m.predict(strings, context) for m in self._members]
        e = np.vstack([p.expected for p in preds])
        mean = e.mean(axis=0)
        p = np.full(len(strings), 0.5)
        return RewardPrediction(p, mean / 0.5, mean, e.std(axis=0, ddof=1), p * 0.2)


def build(label: str, **overrides: object) -> Policy:
    spec = POLICY_SPECS[label]
    params = dict(spec.params)
    for key, value in overrides.items():
        params[key] = value
    return POLICIES.build(ComponentSpec(name=spec.name, params=params))


def fb(
    s: str,
    accepted: bool | None,
    reward: float | None,
    duplicate: bool | None = False,
    kind: str = "submit",
) -> Feedback:
    return Feedback(
        kind=kind,
        input_string=s,
        accepted=accepted,
        answer_id="a1" if accepted else None,
        answer_text=None,
        reward=reward,
        duplicate=duplicate,
        budget_remaining=1,
        terminal=False,
    )


def deploy(
    policy: Policy,
    envs: Sequence[FakeEnvironment],
    pool: Sequence[PoolEntry],
    model: RewardModel | None,
    seed: int,
    budget: int,
) -> list[list[str]]:
    """Run the runner's protocol; return the submitted strings per question."""
    out: list[list[str]] = []
    for env_index, env in enumerate(envs):
        policy.begin_run(pool, model, np.random.default_rng(seed + env_index))
        for context in env.contexts():
            handle = open_episode(
                env,
                context.question_id,
                budget,
                ListRecorder(),
                np.random.default_rng(1000 + env_index),
                episode_id=f"{env.env_id}-{context.question_id}",
            )
            policy.begin_question(context, handle.budget_remaining)
            submitted: list[str] = []
            while not handle.done:
                action = policy.select()
                if action.kind == "stop":
                    break
                assert action.kind == "submit" and action.string is not None
                feedback = handle.submit(action.string)
                policy.observe(feedback)
                submitted.append(action.string)
            policy.end_question()
            out.append(submitted)
        policy.end_run()
    return out


def envs(n: int = 2) -> list[FakeEnvironment]:
    out = []
    for i in range(n):
        out.append(FakeEnvironment(env_id=f"test-{i}", split="test", salt=f"s{i}"))
    return out


# ---------------------------------------------------------------- exclusion and exhaustion


@pytest.mark.parametrize("label", sorted(POLICY_SPECS))
def test_no_resubmission_within_question(label):
    pool = make_pool(POOL_STRINGS + ["lemon", "teal"])  # duplicate strings in the pool
    for model in (None, FakeRewardModel()):
        runs = deploy(build(label), envs(), pool, model, seed=5, budget=12)
        for submitted in runs:
            assert len(submitted) == len(set(submitted)) == 12


@pytest.mark.parametrize("label", sorted(POLICY_SPECS))
def test_pool_smaller_than_k_stops(label):
    pool = make_pool(["bonos", "sonos", "ronos"])
    runs = deploy(build(label), envs(), pool, None, seed=1, budget=10)
    assert len(runs) == 4
    for submitted in runs:
        assert sorted(submitted) == ["bonos", "ronos", "sonos"]
    policy = build(label)
    policy.begin_run(pool, None, np.random.default_rng(0))
    policy.begin_question(CTX, 10)
    for _ in range(3):
        assert policy.select().kind == "submit"
    assert policy.select().kind == "stop"
    assert policy.select().kind == "stop"


@pytest.mark.parametrize("label", sorted(POLICY_SPECS))
def test_zero_budget_and_empty_pool_stop(label):
    policy = build(label)
    policy.begin_run(make_pool(["bonos"]), None, np.random.default_rng(0))
    policy.begin_question(CTX, 0)
    assert policy.select().kind == "stop"
    empty = build(label)
    empty.begin_run([], FakeRewardModel(), np.random.default_rng(0))
    empty.begin_question(CTX, 5)
    assert empty.select().kind == "stop"


@pytest.mark.parametrize("label", sorted(POLICY_SPECS))
def test_exclusion_resets_each_question(label):
    pool = make_pool(["bonos", "sonos"])
    policy = build(label)
    policy.begin_run(pool, None, np.random.default_rng(0))
    for context in (CTX, CTX2):
        policy.begin_question(context, 5)
        chosen = []
        for _ in range(2):
            action = policy.select()
            chosen.append(action.string)
            policy.observe(fb(action.string, False, 0.0))
        assert sorted(chosen) == ["bonos", "sonos"]
        assert policy.select().kind == "stop"


# ---------------------------------------------------------------- ordering


def test_fixed_ranking_follows_pool_order_without_adapting():
    pool = make_pool(["c", "a", "b", "d"])
    policy = build("fixed_ranking")
    policy.begin_run(pool, FakeRewardModel(), np.random.default_rng(0))
    for context in (CTX, CTX2):
        policy.begin_question(context, 4)
        order = []
        for _ in range(4):
            action = policy.select()
            order.append(action.string)
            policy.observe(fb(action.string, True, 10.0 if action.string == "d" else 0.0))
        assert order == ["c", "a", "b", "d"]


def test_thompson_explores_ucb_optimism_ordering():
    pool = make_pool(["steady", "risky"])
    model = StubModel({"steady": 3.0, "risky": 3.0}, {"steady": 0.1, "risky": 4.0})

    ucb = build("ucb")
    ucb.begin_run(pool, model, np.random.default_rng(0))
    ucb.begin_question(CTX, 2)
    assert ucb.select().string == "risky"

    greedy_policy = build("greedy")
    greedy_policy.begin_run(pool, model, np.random.default_rng(0))
    greedy_policy.begin_question(CTX, 2)
    assert greedy_policy.select().string == "steady"  # equal means: pool order breaks the tie

    firsts = {"steady": 0, "risky": 0}
    for seed in range(200):
        ts = build("thompson")
        ts.begin_run(pool, model, np.random.default_rng(seed))
        ts.begin_question(CTX, 2)
        firsts[ts.select().string] += 1
    assert firsts["steady"] > 40 and firsts["risky"] > 40


def test_ucb_beta_trades_mean_against_std():
    pool = make_pool(["good", "unsure"])
    model = StubModel({"good": 4.0, "unsure": 3.0}, {"good": 0.0, "unsure": 3.0})
    low = build("ucb", beta=0.0)
    low.begin_run(pool, model, np.random.default_rng(0))
    low.begin_question(CTX, 2)
    assert low.select().string == "good"
    high = build("ucb", beta=3.0)
    high.begin_run(pool, model, np.random.default_rng(0))
    high.begin_question(CTX, 2)
    assert high.select().string == "unsure"


def test_thompson_samples_ensemble_members():
    pool = make_pool(["alpha", "omega"])
    members = [StubModel({"alpha": 9.0, "omega": 0.0}), StubModel({"alpha": 0.0, "omega": 9.0})]
    model = StubEnsemble(members)
    firsts = {"alpha": 0, "omega": 0}
    for seed in range(100):
        ts = build("thompson", prior_std_floor=0.01, ridge=1e6)
        ts.begin_run(pool, model, np.random.default_rng(seed))
        ts.begin_question(CTX, 2)
        firsts[ts.select().string] += 1
    # the member draw decides almost every first choice
    assert firsts["alpha"] > 25 and firsts["omega"] > 25


def test_eps_zero_matches_greedy_and_eps_one_is_random():
    pool = make_pool(POOL_STRINGS)
    model = StubModel({"teal": 9.0, "mauve": 8.0})
    greedy_runs = deploy(build("greedy"), envs(1), pool, model, seed=3, budget=6)
    eps0_runs = deploy(build("eps_greedy", eps=0.0), envs(1), pool, model, seed=3, budget=6)
    assert greedy_runs == eps0_runs
    firsts = set()
    for seed in range(30):
        policy = build("eps_greedy", eps=1.0)
        policy.begin_run(pool, model, np.random.default_rng(seed))
        policy.begin_question(CTX, 3)
        firsts.add(policy.select().string)
    assert len(firsts) > 5


# ---------------------------------------------------------------- determinism and budget-agnosticism


@pytest.mark.parametrize("label", sorted(POLICY_SPECS))
def test_policies_deterministic_given_rng(label):
    pool = make_pool(POOL_STRINGS)
    model = FakeRewardModel()
    a = deploy(build(label), envs(), pool, model, seed=7, budget=5)
    b = deploy(build(label), envs(), pool, model, seed=7, budget=5)
    assert a == b
    if label in ("random_pool", "thompson", "eps_greedy"):
        different = False
        for seed in range(8, 14):
            if deploy(build(label), envs(), pool, model, seed=seed, budget=5) != a:
                different = True
        assert different


@pytest.mark.parametrize("label", sorted(POLICY_SPECS))
def test_policy_object_reuse_matches_fresh_policy(label):
    pool = make_pool(POOL_STRINGS)
    reused = build(label)
    deploy(reused, envs(), pool, None, seed=1, budget=5)
    again = deploy(reused, envs(), pool, None, seed=2, budget=5)
    fresh = deploy(build(label), envs(), pool, None, seed=2, budget=5)
    assert again == fresh  # begin_run resets all run state


@pytest.mark.parametrize("label", sorted(POLICY_SPECS))
def test_budget_agnostic_prefix(label):
    pool = make_pool(POOL_STRINGS)
    short = deploy(build(label), envs(1), pool, FakeRewardModel(), seed=4, budget=3)
    long = deploy(build(label), envs(1), pool, FakeRewardModel(), seed=4, budget=8)
    assert long[0][:3] == short[0]


# ---------------------------------------------------------------- learning from feedback


def _greedy_mean(policy: Policy, s: str) -> float:
    return float(policy.posterior.mean()[policy.arms.index[s]])


@pytest.mark.parametrize("label", ADAPTIVE)
def test_masked_and_duplicate_feedback_do_not_update(label):
    policy = build(label)
    policy.begin_run(make_pool(["bonos", "tonos", "zq"]), StubModel({}), np.random.default_rng(0))
    policy.begin_question(CTX, 3)
    before = policy.posterior.mean().copy()
    policy.observe(fb("bonos", True, None))  # masked reward
    policy.observe(fb("bonos", True, 0.0, duplicate=True))  # repeat of a credited answer
    policy.observe(fb("bonos", True, 7.0, kind="probe"))  # not a scoring submission
    policy.observe(fb("unknown-string", True, 7.0))  # not an arm
    assert policy.posterior.n_updates == 0
    assert np.array_equal(policy.posterior.mean(), before)
    policy.observe(fb("bonos", False, 0.0))  # rejections DO update
    assert policy.posterior.n_updates == 1
    assert _greedy_mean(policy, "tonos") < before[1]


@pytest.mark.parametrize("label", ADAPTIVE)
def test_residuals_carry_across_questions_and_reset_per_run(label):
    pool = make_pool(["abcs", "xyzs", "xyzk"])
    model = StubModel({"abcs": 2.0, "xyzs": 2.0, "xyzk": 2.0})
    policy = build(label)
    policy.begin_run(pool, model, np.random.default_rng(0))
    policy.begin_question(CTX, 3)
    policy.observe(fb("abcs", True, 10.0))
    policy.begin_question(CTX2, 3)
    assert _greedy_mean(policy, "xyzs") > _greedy_mean(policy, "xyzk") > 2.0 - 1e-9
    policy.begin_run(pool, model, np.random.default_rng(0))
    policy.begin_question(CTX2, 3)
    assert _greedy_mean(policy, "xyzs") == pytest.approx(2.0)


def test_greedy_switches_after_rejections():
    # "bbbaa" shares every arm feature with "aaaaa" (length 5, suffixes "a"/"aa"); "cc" shares
    # only the bias. With ridge 0.5 one rejection (residual -3) moves the shared direction by -2.
    pool = make_pool(["aaaaa", "bbbaa", "cc"])
    model = StubModel({"aaaaa": 3.0, "bbbaa": 2.9, "cc": 2.0})
    policy = build("greedy", ridge=0.5)
    policy.begin_run(pool, model, np.random.default_rng(0))
    policy.begin_question(CTX, 3)
    first = policy.select()
    assert first.string == "aaaaa"
    policy.observe(fb("aaaaa", False, 0.0))
    assert policy.select().string == "cc"  # the look-alike arm shared the bad news


def test_offline_option_disables_updates():
    policy = build("greedy", online=False)
    policy.begin_run(make_pool(["bonos", "tonos"]), StubModel({}), np.random.default_rng(0))
    policy.begin_question(CTX, 2)
    policy.observe(fb("bonos", True, 10.0))
    assert policy.posterior.n_updates == 0


def test_empirical_prior_used_without_model():
    pool = make_pool(["low", "high"])
    pool[1] = PoolEntry(pool[1].candidate, 3, 1.0, 0.5, 5, 6.0, 0.5, pool[1].selection_score)
    policy = build("greedy")
    policy.begin_run(pool, None, np.random.default_rng(0))
    policy.begin_question(CTX, 2)
    assert policy.select().string == "high"


# ---------------------------------------------------------------- model usage


def test_one_predict_per_question():
    pool = make_pool(POOL_STRINGS)
    for label in ("greedy", "eps_greedy", "ucb"):
        model = StubModel({})
        deploy(build(label), envs(1), pool, model, seed=0, budget=5)
        assert model.calls == 2  # two questions
    members = [StubModel({}), StubModel({}), StubModel({})]
    ensemble = StubEnsemble(members)
    deploy(build("thompson"), envs(1), pool, ensemble, seed=0, budget=5)
    assert ensemble.calls == 2
    for member in members:
        assert member.calls == 4  # once through the ensemble, once directly, per question
    for label in ("random_pool", "fixed_ranking"):
        model = StubModel({})
        deploy(build(label), envs(1), pool, model, seed=0, budget=5)
        assert model.calls == 0


def test_registry_builds_every_policy_with_params():
    names = set(POLICIES.names())
    for name in ("random_pool", "fixed_ranking", "greedy", "eps_greedy", "ucb", "thompson"):
        assert name in names
    built = POLICIES.build(
        ComponentSpec(
            name="ucb",
            params={"beta": 2.0, "noise_std": 2.0, "ridge": 2.0, "prior_std_floor": 0.3, "empirical_scale": 2.0},
        )
    )
    assert built.name == "ucb" and built.beta == 2.0
    with pytest.raises(ValueError):
        POLICIES.build(ComponentSpec(name="eps_greedy", params={"eps": 1.5}))


def test_select_before_begin_run_raises():
    policy = build("greedy")
    with pytest.raises(RuntimeError):
        policy.select()


# ---------------------------------------------------------------- undefined statistics (NaN)


def _nan_pool(strings: Sequence[str]) -> list[PoolEntry]:
    nan = float("nan")
    out = []
    for entry in make_pool(strings):
        out.append(PoolEntry(entry.candidate, 0, nan, nan, 0, None, None, nan))
    return out


@pytest.mark.parametrize("label", sorted(POLICY_SPECS))
def test_all_nan_pool_runs_without_nan(label):
    pool = _nan_pool(["bonos", "sonos", "ronos"])
    runs = deploy(build(label), envs(), pool, None, seed=2, budget=5)
    for submitted in runs:
        assert sorted(submitted) == ["bonos", "ronos", "sonos"]
    if label in ADAPTIVE:
        policy = build(label)
        policy.begin_run(pool, None, np.random.default_rng(0))
        policy.begin_question(CTX, 3)
        policy.observe(fb("bonos", True, 9.0))
        assert np.all(np.isfinite(policy.posterior.mean()))
        assert np.all(np.isfinite(policy.posterior.std()))


@pytest.mark.parametrize("label", ADAPTIVE)
def test_nan_model_predictions_are_filled(label):
    pool = make_pool(["good", "nanny", "okay"])
    members = [StubModel({"good": 5.0, "nanny": float("nan"), "okay": 1.0})] * 2
    model = StubEnsemble(members)
    policy = build(label)
    policy.begin_run(pool, model, np.random.default_rng(0))
    policy.begin_question(CTX, 3)
    assert np.all(np.isfinite(policy.posterior.mean()))
    chosen = []
    for _ in range(3):
        action = policy.select()
        chosen.append(action.string)
        policy.observe(fb(action.string, True, 2.0))
    assert sorted(chosen) == ["good", "nanny", "okay"]
    assert np.all(np.isfinite(policy.posterior.mean()))


# ---------------------------------------------------------------- per-arm residual term

# Recorded from the policies BEFORE per_arm_tau existed (same scenario as _golden_run):
# (blake2b digest of posterior mean/std bytes after every question, submitted strings).
PRE_PER_ARM_GOLDENS = {
    ("greedy", "none"): ("313df92872d8bd10", ['lemon', 'lemmn', 'mango', 'apple', 'mangu', 'zzzzz', 'lemon', 'mango', 'lemmn', 'apple', 'mangu', 'mauve', 'lemon', 'lemmn', 'mango', 'apple', 'mangu', 'zzzzz', 'lemon', 'mango', 'lemmn', 'apple', 'mangu', 'mauve']),
    ("greedy", "fake"): ("de0820dc6eed687b", ['lemons', 'zzzzz', 'teals', 'lemon', 'mango', 'apple', 'lemons', 'mango', 'lemon', 'mangu', 'mauve', 'mavue', 'lemons', 'zzzzz', 'teals', 'lemon', 'mango', 'apple', 'lemons', 'mango', 'lemon', 'mangu', 'mauve', 'mavue']),
    ("eps_greedy", "none"): ("382de6458ceef766", ['lemon', 'lemmn', 'mango', 'aple', 'apple', 'mauve', 'lemon', 'mango', 'lemmn', 'qqqq', 'rad', 'lemons', 'lemon', 'lemmn', 'teal', 'mango', 'apple', 'mangu', 'lemon', 'mango', 'lemmn', 'apple', 'mangu', 'zzzzz']),
    ("eps_greedy", "fake"): ("9a36bcfb2c6b9f1a", ['lemons', 'zzzzz', 'teals', 'red', 'lemon', 'mango', 'lemons', 'mango', 'lemon', 'zzzzz', 'red', 'qqqq', 'lemons', 'zzzzz', 'lemmn', 'teals', 'lemon', 'mango', 'lemons', 'mango', 'lemon', 'apple', 'mangu', 'teal']),
    ("ucb", "none"): ("c1479bcc31613685", ['lemon', 'lemmn', 'mango', 'apple', 'mangu', 'zzzzz', 'lemon', 'mango', 'lemmn', 'mangu', 'mauve', 'mavue', 'lemon', 'lemmn', 'mango', 'apple', 'mangu', 'zzzzz', 'lemon', 'mango', 'lemmn', 'mangu', 'mauve', 'mavue']),
    ("ucb", "fake"): ("69dacde92d7ce677", ['lemons', 'zzzzz', 'teals', 'lemon', 'mango', 'apple', 'lemons', 'mango', 'lemon', 'mangu', 'teal', 'qqqq', 'lemons', 'zzzzz', 'teals', 'lemon', 'mango', 'apple', 'lemons', 'mango', 'lemon', 'mangu', 'teal', 'qqqq']),
    ("thompson", "none"): ("153dc4ccddf4ef36", ['apple', 'rad', 'lemon', 'teal', 'zzzzz', 'lemmn', 'mangu', 'qqqq', 'zzzzz', 'rad', 'mauve', 'mavue', 'apple', 'teals', 'mango', 'mangu', 'zzzzz', 'mauve', 'apple', 'red', 'lemmn', 'rad', 'mauve', 'mavue']),
    ("thompson", "fake"): ("0acd08826620e7d1", ['mangu', 'rad', 'lemons', 'zzzzz', 'lemon', 'lemmn', 'mangu', 'qqqq', 'teals', 'lemons', 'apple', 'mavue', 'apple', 'teals', 'mango', 'mangu', 'teal', 'zzzzz', 'apple', 'rad', 'lemon', 'lemons', 'mauve', 'mavue']),
}  # fmt: skip


def _golden_run(policy: Policy, model: RewardModel | None) -> tuple[str, list[str]]:
    pool = make_pool(POOL_STRINGS)
    seq: list[str] = []
    digest = hashlib.blake2b(digest_size=8)
    for env_index in range(2):
        env = FakeEnvironment(env_id=f"g-{env_index}", split="test", salt=f"gs{env_index}")
        policy.begin_run(pool, model, np.random.default_rng(40 + env_index))
        for context in env.contexts():
            handle = open_episode(
                env, context.question_id, 6, ListRecorder(), np.random.default_rng(50 + env_index), episode_id="g"
            )
            policy.begin_question(context, handle.budget_remaining)
            while not handle.done:
                action = policy.select()
                if action.kind == "stop":
                    break
                policy.observe(handle.submit(action.string))
                seq.append(action.string)
            digest.update(policy.posterior.mean().tobytes())
            digest.update(policy.posterior.std().tobytes())
    return digest.hexdigest(), seq


@pytest.mark.parametrize("key", sorted(PRE_PER_ARM_GOLDENS))
def test_per_arm_tau_zero_recovers_previous_behavior_exactly(key):
    label, model_label = key
    model = FakeRewardModel() if model_label == "fake" else None
    policy = build(label, per_arm_tau=0.0)
    assert _golden_run(policy, model) == PRE_PER_ARM_GOLDENS[key]
    # and the default (per-arm term on) really is a different policy on the same scenario
    if label in ("greedy", "ucb"):
        assert _golden_run(build(label), model)[0] != PRE_PER_ARM_GOLDENS[key][0]


def test_arm_that_scored_ranks_above_identical_untried_arm_next_question():
    # identical arm features (length 5, suffixes "s"/"os") and identical model priors;
    # the untried twin comes FIRST in the pool, so it wins every tie
    pool = make_pool(["xyzos", "abcos", "qqqqk"])
    model = StubModel({"xyzos": 2.0, "abcos": 2.0, "qqqqk": 2.0})
    for tau, expected_first in ((2.0, "abcos"), (0.0, "xyzos")):
        policy = build("greedy", per_arm_tau=tau)
        policy.begin_run(pool, model, np.random.default_rng(0))
        policy.begin_question(CTX, 3)
        policy.observe(fb("abcos", True, 9.0))
        policy.begin_question(CTX2, 3)
        if tau > 0.0:
            assert _greedy_mean(policy, "abcos") > _greedy_mean(policy, "xyzos")
        else:
            assert _greedy_mean(policy, "abcos") == _greedy_mean(policy, "xyzos")
        assert policy.select().string == expected_first


def test_thompson_samples_the_per_arm_term():
    pool = make_pool(["xyzos", "abcos"])
    model = StubModel({"xyzos": 2.0, "abcos": 2.0})
    counts = {}
    for tau in (0.0, 2.0):
        winner_first = 0
        for seed in range(200):
            policy = build("thompson", per_arm_tau=tau)
            policy.begin_run(pool, model, np.random.default_rng(seed))
            for context in (CTX, CTX2):  # "abcos" scored on two earlier questions
                policy.begin_question(context, 2)
                policy.observe(fb("abcos", True, 10.0))
            policy.begin_question(CTX3, 2)
            if policy.select().string == "abcos":
                winner_first += 1
        counts[tau] = winner_first
    assert 70 < counts[0.0] < 130  # shared-only: the twins are exchangeable
    assert counts[2.0] > 150  # the per-arm draw favours the arm that scored


@pytest.mark.parametrize("label", ADAPTIVE)
def test_per_arm_state_resets_and_skips_masked_and_duplicates(label):
    pool = make_pool(["abcos", "xyzos"])
    model = StubModel({"abcos": 2.0, "xyzos": 2.0})
    policy = build(label, per_arm_tau=2.0)
    policy.begin_run(pool, model, np.random.default_rng(0))
    policy.begin_question(CTX, 2)
    policy.observe(fb("abcos", True, None))
    policy.observe(fb("abcos", True, 0.0, duplicate=True))
    assert np.all(policy.posterior.arm_count == 0.0)
    policy.observe(fb("abcos", True, 9.0))
    assert policy.posterior.arm_count[policy.arms.index["abcos"]] == 1.0
    policy.begin_run(pool, model, np.random.default_rng(0))
    policy.begin_question(CTX2, 2)
    assert np.all(policy.posterior.arm_count == 0.0)
    assert _greedy_mean(policy, "abcos") == pytest.approx(2.0)
    assert _greedy_mean(policy, "xyzos") == pytest.approx(2.0)
