"""validate(): one test per check, each with a hand-built bad record set."""

from __future__ import annotations

import numpy as np

from baleen.core.access import DiscoveryAccess, open_episode
from baleen.core.types import FeedbackPolicy
from baleen.data.recorder import RunRecorder
from baleen.data.schemas import ObservationRecord, TruthRecord
from baleen.data.store import observations_frame, truth_frame
from baleen.data.validation import validate, validate_frames
from fakes import FakeEnvironment, make_fake_envs, make_test_candidate


def _clock() -> str:
    return "2026-11-27T00:00:00+00:00"


def _good_unit() -> tuple[list[ObservationRecord], list[TruthRecord], dict[str, FeedbackPolicy]]:
    """Discovery on train/val fakes plus two test episodes, all through the real access layer."""
    recorder = RunRecorder(run_id="run", unit_id="unit", clock=_clock)
    train = make_fake_envs(1, "train")
    val = make_fake_envs(1, "val")
    access = DiscoveryAccess(train, val, 4, recorder, np.random.default_rng(0), run_key="unit/disc")
    train_ctx = access.contexts("train")
    val_ctx = access.contexts("val")
    access.query(train_ctx[0], make_test_candidate("mango"))
    access.query(train_ctx[1], make_test_candidate("zzzzz"))
    access.query(val_ctx[0], make_test_candidate("lemon"), phase="rerank")
    test_env = FakeEnvironment(
        env_id="test-0",
        split="test",
        pools={"q2": [("plum", 4.0), ("kiwi", 8.0)]},
        texts={"q2": "Name a small fruit"},
    )
    handle = open_episode(test_env, "q2", 3, recorder, np.random.default_rng(1), episode_id="unit/test/q2")
    handle.submit("plum")
    handle.submit("plum")
    handle.submit("kiwi")
    policies: dict[str, FeedbackPolicy] = {}
    for env in [*train, *val, test_env]:
        policies[env.env_id] = env.feedback_policy
    return recorder.observations, recorder.truths, policies


def _test_episode_indices(records: list[ObservationRecord]) -> list[int]:
    out = []
    for i, record in enumerate(records):
        if record.phase == "test":
            out.append(i)
    return out


def _replace(records: list[ObservationRecord], index: int, **update: object) -> list[ObservationRecord]:
    out = list(records)
    out[index] = records[index].model_copy(update=update)
    return out


def test_good_records_validate_clean():
    obs, truths, policies = _good_unit()
    report = validate(obs, truths=truths, policies=policies)
    assert report.ok, report.issues
    assert report.n_records == len(obs)


def test_duplicate_observation_ids():
    obs, truths, _ = _good_unit()
    report = validate([*obs, obs[0]])
    assert "duplicate_id" in report.checks()


def test_non_contiguous_query_index():
    obs, _, _ = _good_unit()
    test_idx = _test_episode_indices(obs)
    bad = _replace(obs, test_idx[1], query_index=5)
    assert "query_index_gap" in validate(bad).checks()


def test_budget_not_monotone():
    obs, _, _ = _good_unit()
    test_idx = _test_episode_indices(obs)
    bad = _replace(obs, test_idx[2], budget_remaining=2)
    assert "budget_not_monotone" in validate(bad).checks()


def test_budget_negative():
    obs, _, _ = _good_unit()
    test_idx = _test_episode_indices(obs)
    bad = _replace(obs, test_idx[2], budget_remaining=-1)
    assert "budget_negative" in validate(bad).checks()


def test_budget_impossible_under_game_rules():
    obs, _, policies = _good_unit()
    tight = dict(policies)
    tight["test-0"] = FeedbackPolicy(submissions_per_question=2)
    assert "budget_impossible" in validate(obs, policies=tight).checks()


def test_reward_outside_range():
    obs, _, _ = _good_unit()
    test_idx = _test_episode_indices(obs)
    bad = _replace(obs, test_idx[0], reward=11.0)
    assert "invalid_reward" in validate(bad).checks()


def test_reward_nan():
    obs, _, _ = _good_unit()
    test_idx = _test_episode_indices(obs)
    bad = _replace(obs, test_idx[0], reward=float("nan"))
    assert "invalid_reward" in validate(bad).checks()


def test_positive_reward_on_rejection_is_invalid():
    obs, _, _ = _good_unit()
    rejected = None
    for i, record in enumerate(obs):
        if record.accepted is False:
            rejected = i
    assert rejected is not None
    bad = _replace(obs, rejected, reward=3.0)
    assert "invalid_reward" in validate(bad).checks()


def test_masked_but_imputed_reward_detected_from_truth():
    obs, truths, _ = _good_unit()
    bad_truths = list(truths)
    bad_truths[0] = truths[0].model_copy(update={"reward_revealed": False})
    report = validate(obs, truths=bad_truths)
    assert "masked_reward_imputed" in report.checks()


def test_masked_but_imputed_reward_detected_from_policy():
    obs, _, policies = _good_unit()
    never = dict(policies)
    never["test-0"] = FeedbackPolicy(reward_reveal="never")
    assert "masked_reward_imputed" in validate(obs, policies=never).checks()


def test_multiple_terminal_records_in_episode():
    obs, _, _ = _good_unit()
    test_idx = _test_episode_indices(obs)
    bad = _replace(obs, test_idx[1], terminal=True)
    assert "multiple_terminal" in validate(bad).checks()


def test_terminal_before_last_record():
    obs, _, _ = _good_unit()
    test_idx = _test_episode_indices(obs)
    bad = _replace(obs, test_idx[0], terminal=True)
    bad = _replace(bad, test_idx[2], terminal=False)
    assert "terminal_not_last" in validate(bad).checks()


def test_episode_spanning_two_questions():
    obs, _, _ = _good_unit()
    test_idx = _test_episode_indices(obs)
    bad = _replace(obs, test_idx[1], question_id="q9")
    assert "episode_mixed_context" in validate(bad).checks()


def test_test_question_in_training_records():
    obs, _, _ = _good_unit()
    test_idx = _test_episode_indices(obs)
    # A training record on the same question (category) as a test record of the same unit.
    leaked = obs[0].model_copy(
        update={"observation_id": "leak", "episode_id": "unit/disc:leak", "question_id": "q2"}
    )
    report = validate([*obs, leaked])
    assert "test_question_in_training" in report.checks()
    assert obs[test_idx[0]].question_id == "q2"


def test_leakage_check_is_scoped_per_unit():
    obs, _, _ = _good_unit()
    other_unit = obs[0].model_copy(
        update={
            "observation_id": "other",
            "unit_id": "another-partition",
            "episode_id": "other/disc:0",
            "question_id": "q2",
        }
    )
    assert "test_question_in_training" not in validate([*obs, other_unit]).checks()


def test_missing_accept_label_when_policy_reveals_it():
    obs, _, policies = _good_unit()
    test_idx = _test_episode_indices(obs)
    bad = _replace(obs, test_idx[0], accepted=None)
    assert "missing_label" in validate(bad, policies=policies).checks()


def test_missing_reward_label_when_policy_always_reveals():
    obs, _, policies = _good_unit()
    test_idx = _test_episode_indices(obs)
    bad = _replace(obs, test_idx[0], reward=None)
    assert "missing_label" in validate(bad, policies=policies).checks()
    # Without a declared policy a blank reward is just masked, not missing.
    assert "missing_label" not in validate(bad).checks()


def test_revealed_reward_disagrees_with_truth():
    obs, truths, _ = _good_unit()
    test_idx = _test_episode_indices(obs)
    bad = _replace(obs, test_idx[0], reward=7.0)
    assert "revealed_reward_mismatch" in validate(bad, truths=truths).checks()


def test_observation_without_truth_row():
    obs, truths, _ = _good_unit()
    assert "missing_truth" in validate(obs, truths=truths[1:]).checks()


def test_validate_frames_matches_validate_records():
    obs, truths, policies = _good_unit()
    bad = _replace(obs, _test_episode_indices(obs)[2], budget_remaining=-1)
    from_records = validate(bad, truths=truths, policies=policies)
    from_frames = validate_frames(observations_frame(bad), truth_frame(truths), policies=policies)
    assert from_frames.checks() == from_records.checks()
    assert len(from_frames.issues) == len(from_records.issues)
