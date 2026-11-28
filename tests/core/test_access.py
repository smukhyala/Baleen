import numpy as np
import pytest

from baleen.core.access import BudgetExceeded, DiscoveryAccess, EpisodeHandle, open_episode
from baleen.core.types import Feedback, FeedbackPolicy
from fakes import FakeEnvironment, ListRecorder, make_fake_envs, make_test_candidate


def _open(env, budget, recorder=None, taint=False, qid="q0"):
    return open_episode(
        env,
        qid,
        budget,
        recorder or ListRecorder(),
        np.random.default_rng(0),
        episode_id="ep-0",
        taint=taint,
    )


def test_handle_budget_enforced():
    handle = _open(FakeEnvironment(), 2)
    assert handle.budget_remaining == 2
    handle.submit("zzzzz")
    assert handle.budget_remaining == 1
    handle.submit("yyyyy")
    assert handle.budget_remaining == 0
    assert handle.done
    with pytest.raises(BudgetExceeded):
        handle.submit("xxxxx")


def test_budget_capped_by_game_rules():
    env = FakeEnvironment(feedback_policy=FeedbackPolicy(submissions_per_question=3))
    assert _open(env, 10).budget_remaining == 3


def test_accept_and_reward_revealed_by_default():
    fb = _open(FakeEnvironment(), 3).submit("mangp")
    assert fb.accepted is True
    assert fb.reward == 5.0
    assert fb.answer_text == "mango"
    assert fb.answer_id is not None
    assert fb.duplicate is False


def test_rejection_scores_zero_and_consumes_budget():
    handle = _open(FakeEnvironment(), 3)
    fb = handle.submit("qqqqq")
    assert fb.accepted is False
    assert fb.reward == 0.0
    assert fb.answer_id is None
    assert handle.budget_remaining == 2


def test_duplicate_scores_zero():
    recorder = ListRecorder()
    handle = _open(FakeEnvironment(), 3, recorder)
    first = handle.submit("mango")
    second = handle.submit("mangp")
    assert first.reward == 5.0
    assert second.reward == 0.0
    assert second.duplicate is True
    assert first.answer_id == second.answer_id
    assert recorder.rows[1][2].credited_reward == 0.0
    assert recorder.rows[1][2].duplicate is True


def test_resubmitting_same_string_consumes_budget_and_scores_zero():
    handle = _open(FakeEnvironment(), 2)
    handle.submit("lemon")
    again = handle.submit("lemon")
    assert again.reward == 0.0
    assert handle.done


def test_k_zero_handle_terminal():
    handle = _open(FakeEnvironment(), 0)
    assert handle.done
    with pytest.raises(BudgetExceeded):
        handle.submit("apple")


def test_masked_reward_is_none():
    env = FakeEnvironment(feedback_policy=FeedbackPolicy(reward_reveal="never"))
    recorder = ListRecorder()
    fb = _open(env, 2, recorder).submit("lemon")
    assert fb.accepted is True
    assert fb.reward is None
    truth = recorder.rows[0][2]
    assert truth.credited_reward == 9.0
    assert truth.reward_revealed is False


def test_random_reveal_is_seeded():
    env = FakeEnvironment(feedback_policy=FeedbackPolicy(reward_reveal="random", reward_reveal_prob=0.5))
    outcomes = []
    for _ in range(2):
        handle = _open(env, 20)
        row = []
        for _ in range(20):
            row.append(handle.submit("lemon").reward is None)
        outcomes.append(row)
    assert outcomes[0] == outcomes[1]
    assert any(outcomes[0]) and not all(outcomes[0])


def test_answer_text_hidden_when_policy_says_so():
    env = FakeEnvironment(feedback_policy=FeedbackPolicy(reveals_answer_text=False))
    fb = _open(env, 1).submit("lemon")
    assert fb.accepted is True
    assert fb.answer_text is None
    assert fb.answer_id is not None


def test_answer_ids_are_salted_per_environment():
    a = _open(FakeEnvironment(salt="a"), 1).submit("lemon")
    b = _open(FakeEnvironment(salt="b"), 1).submit("lemon")
    assert a.answer_id != b.answer_id


def test_handle_exposes_no_hidden_state():
    handle = _open(FakeEnvironment(), 2)
    public = []
    for name in dir(handle):
        if not name.startswith("_"):
            public.append(name)
    assert sorted(public) == ["budget_remaining", "context", "done", "history", "probe", "submit"]
    assert not hasattr(handle, "__dict__")
    for name in ("pools", "_resolve", "_answer_pool", "env"):
        assert not hasattr(handle, name)
    hidden_fields = {"canonical_id", "canonical_text", "surface", "distance", "raw_reward", "credited_reward"}
    assert hidden_fields.isdisjoint(set(Feedback.model_fields))


def test_probe_requires_declared_channel():
    with pytest.raises(ValueError):
        _open(FakeEnvironment(), 2).probe("lemon")


def test_probe_channel_does_not_credit():
    policy = FeedbackPolicy(probe_channel=True, probe_cost=1, probe_reveals_reward=True)
    recorder = ListRecorder()
    handle = _open(FakeEnvironment(feedback_policy=policy), 3, recorder)
    probe = handle.probe("lemon")
    assert probe.kind == "probe"
    assert probe.reward == 9.0
    assert recorder.rows[0][2].credited_reward == 0.0
    submit = handle.submit("lemon")
    assert submit.reward == 9.0
    assert submit.duplicate is False


def test_recorder_meta_indexes_queries():
    recorder = ListRecorder()
    handle = _open(FakeEnvironment(), 3, recorder)
    handle.submit("a")
    handle.submit("b")
    indices = []
    for _, _, _, meta in recorder.rows:
        indices.append(meta.query_index)
    assert indices == [0, 1]
    assert recorder.rows[0][3].episode_id == "ep-0"


def test_taint_replaces_answer_text_only():
    clean = _open(FakeEnvironment(), 1).submit("lemon")
    dirty = _open(FakeEnvironment(), 1, taint=True).submit("lemon")
    assert dirty.answer_text != clean.answer_text
    assert abs(len(dirty.answer_text) - len(clean.answer_text)) <= 3
    assert dirty.accepted == clean.accepted
    assert dirty.answer_id == clean.answer_id
    assert dirty.reward == clean.reward


def test_discovery_meter_charges_each_query():
    recorder = ListRecorder()
    access = DiscoveryAccess(
        make_fake_envs(2, "train"),
        make_fake_envs(1, "val"),
        3,
        recorder,
        np.random.default_rng(0),
    )
    ctx = access.contexts("train")[0]
    cand = make_test_candidate("lemon")
    access.query(ctx, cand)
    access.query(ctx, cand)
    assert access.used == 2
    assert access.remaining == 1
    access.query(access.contexts("val")[0], cand, phase="rerank")
    with pytest.raises(BudgetExceeded):
        access.query(ctx, cand)
    assert len(recorder.rows) == 3


def test_discovery_queries_are_fresh_one_shot_episodes():
    access = DiscoveryAccess(make_fake_envs(1, "train"), [], 5, ListRecorder(), np.random.default_rng(0))
    ctx = access.contexts("train")[0]
    first = access.query(ctx, make_test_candidate("apple"))
    second = access.query(ctx, make_test_candidate("apple"))
    assert first.reward == second.reward == 1.0
    assert second.duplicate is False


def test_discovery_phase_split_enforced():
    access = DiscoveryAccess(make_fake_envs(1, "train"), make_fake_envs(1, "val"), 10, ListRecorder(), np.random.default_rng(0))
    with pytest.raises(ValueError):
        access.query(access.contexts("val")[0], make_test_candidate("apple"), phase="discovery")
    with pytest.raises(ValueError):
        access.query(access.contexts("train")[0], make_test_candidate("apple"), phase="rerank")
    with pytest.raises(ValueError):
        access.query(access.contexts("train")[0], make_test_candidate("apple"), phase="test")


def test_discovery_rejects_overlapping_splits():
    env = FakeEnvironment()
    with pytest.raises(ValueError):
        DiscoveryAccess([env], [env], 5, ListRecorder(), np.random.default_rng(0))


def test_discovery_access_exposes_no_environment():
    access = DiscoveryAccess(make_fake_envs(1, "train"), [], 5, ListRecorder(), np.random.default_rng(0))
    public = []
    for name in dir(access):
        if not name.startswith("_"):
            public.append(name)
    assert sorted(public) == ["contexts", "limit", "query", "remaining", "used"]


def test_episode_handle_type_is_slotted():
    assert "__dict__" not in EpisodeHandle.__dict__
