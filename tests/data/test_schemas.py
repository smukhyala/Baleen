"""Observation/truth schemas and the recording Recorder."""

from __future__ import annotations

import uuid

import numpy as np
import pytest
from pydantic import ValidationError

from baleen.core.access import DiscoveryAccess, open_episode
from baleen.core.types import FeedbackPolicy
from baleen.data.recorder import RunRecorder
from baleen.data.schemas import (
    OBSERVATION_NAMESPACE,
    ObservationRecord,
    TruthRecord,
    observation_id_for,
)
from fakes import FakeEnvironment, make_fake_envs, make_test_candidate


def _fixed_clock() -> str:
    return "2026-11-27T00:00:00+00:00"


def test_observation_id_is_uuid5_of_run_episode_index():
    expected = str(uuid.uuid5(OBSERVATION_NAMESPACE, "run-a|ep-1|3"))
    assert observation_id_for("run-a", "ep-1", 3) == expected
    assert observation_id_for("run-a", "ep-1", 4) != expected


def test_records_are_frozen_and_forbid_extra_fields():
    recorder = RunRecorder(run_id="r", unit_id="u", clock=_fixed_clock)
    handle = open_episode(
        FakeEnvironment(), "q0", 2, recorder, np.random.default_rng(0), episode_id="ep"
    )
    handle.submit("mangp")
    record = recorder.observations[0]
    with pytest.raises(ValidationError):
        record.reward = 3.0  # type: ignore[misc]
    data = record.model_dump()
    data["secret"] = 1
    with pytest.raises(ValidationError):
        ObservationRecord(**data)


def test_recorder_builds_observation_and_truth_from_episode():
    recorder = RunRecorder(
        run_id="run-1",
        unit_id="unit-1",
        policy_name="static",
        policy_version="v1",
        model_checkpoint="ckpt",
        clock=_fixed_clock,
    )
    env = FakeEnvironment(env_id="e0", split="test")
    handle = open_episode(env, "q0", 2, recorder, np.random.default_rng(0), episode_id="ep-a")
    handle.submit("mangp", origin="evolution", parent_ids=("p1", "p2"))
    handle.submit("mango")

    assert len(recorder.observations) == 2
    assert len(recorder.truths) == 2
    first = recorder.observations[0]
    assert first.observation_id == observation_id_for("run-1", "ep-a", 0)
    assert first.run_id == "run-1"
    assert first.unit_id == "unit-1"
    assert first.env_id == "e0"
    assert first.env_family == "fake"
    assert first.split == "test"
    assert first.is_synthetic is True
    assert first.question_id == "q0"
    assert first.question_text == "Name a fruit"
    assert first.phase == "test"
    assert first.kind == "submit"
    assert first.input_string == "mangp"
    assert first.origin == "evolution"
    assert first.parent_ids == ("p1", "p2")
    assert first.accepted is True
    assert first.answer_text == "mango"
    assert first.reward == 5.0
    assert first.budget_remaining == 1
    assert first.terminal is False
    assert first.policy_name == "static"
    assert first.policy_version == "v1"
    assert first.model_checkpoint == "ckpt"
    assert first.timestamp == "2026-11-27T00:00:00+00:00"
    assert first.logical_clock == 0
    assert recorder.observations[1].logical_clock == 1
    assert recorder.observations[1].terminal is True

    truth_first = recorder.truths[0]
    assert truth_first.observation_id == first.observation_id
    assert truth_first.canonical_id == "q0:mango"
    assert truth_first.canonical_text == "mango"
    assert truth_first.raw_reward == 5.0
    assert truth_first.credited_reward_true == 5.0
    assert truth_first.duplicate_true is False
    assert truth_first.reward_revealed is True

    truth_second = recorder.truths[1]
    assert truth_second.duplicate_true is True
    assert truth_second.credited_reward_true == 0.0


def test_truth_kept_even_when_reward_masked():
    recorder = RunRecorder(run_id="r", unit_id="u", clock=_fixed_clock)
    env = FakeEnvironment(feedback_policy=FeedbackPolicy(reward_reveal="never"))
    handle = open_episode(env, "q1", 1, recorder, np.random.default_rng(0), episode_id="ep")
    handle.submit("mauve")
    assert recorder.observations[0].reward is None
    assert recorder.truths[0].raw_reward == 9.0
    assert recorder.truths[0].credited_reward_true == 9.0
    assert recorder.truths[0].reward_revealed is False


def test_rejected_query_has_no_canonical_truth():
    recorder = RunRecorder(run_id="r", unit_id="u", clock=_fixed_clock)
    handle = open_episode(FakeEnvironment(), "q0", 1, recorder, np.random.default_rng(0), episode_id="ep")
    handle.submit("qqqqq")
    truth = recorder.truths[0]
    assert truth.canonical_id is None
    assert truth.canonical_text is None
    assert truth.raw_reward is None
    assert truth.credited_reward_true == 0.0


def test_recorder_metadata_can_change_between_phases():
    recorder = RunRecorder(run_id="r", unit_id="u", clock=_fixed_clock)
    train = make_fake_envs(1, "train")
    val = make_fake_envs(1, "val")
    access = DiscoveryAccess(train, val, 3, recorder, np.random.default_rng(0), run_key="u/disc")
    ctx = access.contexts("train")[0]
    recorder.set_metadata(policy_name="method-x", policy_version="h1", model_checkpoint=None)
    access.query(ctx, make_test_candidate("mango", origin="gen"))
    recorder.set_metadata(policy_name="static", policy_version="v1", model_checkpoint="m")
    env = FakeEnvironment(env_id="t0", split="test")
    open_episode(env, "q0", 1, recorder, np.random.default_rng(0), episode_id="u/test").submit("lemon")

    assert recorder.observations[0].policy_name == "method-x"
    assert recorder.observations[0].phase == "discovery"
    assert recorder.observations[0].episode_id == "u/disc:0"
    assert recorder.observations[0].origin == "gen"
    assert recorder.observations[1].policy_name == "static"
    assert recorder.observations[1].model_checkpoint == "m"


def test_truth_record_schema_is_separate_from_observations():
    obs_fields = set(ObservationRecord.model_fields)
    truth_fields = set(TruthRecord.model_fields)
    assert obs_fields & truth_fields == {"observation_id"}
    for hidden in ("canonical_id", "canonical_text", "raw_reward", "credited_reward_true"):
        assert hidden not in obs_fields
