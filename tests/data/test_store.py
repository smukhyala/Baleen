"""Parquet store, CSV summary and the answer-free training loader."""

from __future__ import annotations

import dataclasses

import numpy as np
import polars as pl
import pytest

from baleen.core.access import DiscoveryAccess, open_episode
from baleen.core.types import Evaluation
from baleen.data.recorder import RunRecorder
from baleen.data.store import ObservationStore, load_evaluations, observations_frame
from fakes import FakeEnvironment, make_fake_envs, make_test_candidate


def _clock() -> str:
    return "2026-11-27T00:00:00+00:00"


def _records() -> RunRecorder:
    recorder = RunRecorder(run_id="run", unit_id="unit", clock=_clock)
    access = DiscoveryAccess(
        make_fake_envs(1, "train"), make_fake_envs(1, "val"), 5, recorder, np.random.default_rng(0), run_key="d"
    )
    train_ctx = access.contexts("train")
    access.query(train_ctx[0], make_test_candidate("mango", origin="gen", parents=("a", "b")))
    access.query(train_ctx[1], make_test_candidate("zzzzz", origin="gen"))
    access.query(access.contexts("val")[0], make_test_candidate("lemon", origin="gen"), phase="rerank")
    test_env = FakeEnvironment(env_id="test-0", split="test")
    open_episode(test_env, "q0", 1, recorder, np.random.default_rng(0), episode_id="t").submit("apple")
    return recorder


def test_write_roundtrip_parquet_zstd_and_csv_summary(tmp_path):
    recorder = _records()
    store = ObservationStore(tmp_path / "raw", summary_path=tmp_path / "observations_summary.csv")
    store.write(recorder.observations, recorder.truths)
    assert store.observations_path.exists()
    assert store.truth_path.exists()
    obs = store.read_observations()
    truth = store.read_truth()
    assert obs.height == 4
    assert truth.height == 4
    assert obs["parent_ids"].to_list()[0] == ["a", "b"]
    assert "canonical_text" not in obs.columns
    assert "answer_text" not in truth.columns
    summary = pl.read_csv(tmp_path / "observations_summary.csv")
    assert set(summary.columns) >= {"split", "phase", "kind", "n"}
    assert int(summary["n"].sum()) == 4


def test_all_null_columns_keep_declared_dtypes():
    recorder = _records()
    frame = observations_frame(recorder.observations)
    assert frame.schema["model_checkpoint"] == pl.String
    assert frame.schema["reward"] == pl.Float64


def test_load_evaluations_has_no_truth_or_answer_text(tmp_path):
    recorder = _records()
    store = ObservationStore(tmp_path)
    store.write(recorder.observations, recorder.truths)
    evaluations = load_evaluations(store.observations_path, split="train")
    assert len(evaluations) == 2
    field_names = set()
    for field in dataclasses.fields(Evaluation):
        field_names.add(field.name)
    assert "answer_text" not in field_names
    first = evaluations[0]
    assert first.candidate.string == "mango"
    assert first.candidate.parent_ids == ("a", "b")
    # Rebuilt from logged provenance; matches generators.candidate.make_candidate's formula.
    assert first.candidate.cid == make_test_candidate("mango", origin="gen", parents=("a", "b")).cid
    assert first.reward == 5.0
    assert first.phase == "discovery"


def test_load_evaluations_never_reads_truth_table(tmp_path):
    recorder = _records()
    store = ObservationStore(tmp_path)
    store.write(recorder.observations, recorder.truths)
    store.truth_path.write_bytes(b"not a parquet file")
    evaluations = load_evaluations(tmp_path, split="val")
    assert len(evaluations) == 1
    assert evaluations[0].phase == "rerank"


def test_load_evaluations_filters_split_and_phase(tmp_path):
    recorder = _records()
    store = ObservationStore(tmp_path)
    store.write(recorder.observations, recorder.truths)
    assert load_evaluations(tmp_path, split="train", phases=("rerank",)) == []
    for evaluation in load_evaluations(tmp_path, split="train"):
        assert evaluation.env_id != "test-0"


def test_load_evaluations_refuses_test_split_by_default(tmp_path):
    recorder = _records()
    store = ObservationStore(tmp_path)
    store.write(recorder.observations, recorder.truths)
    with pytest.raises(ValueError):
        load_evaluations(tmp_path, split="test")
    assert len(load_evaluations(tmp_path, split="test", allow_test=True)) == 1
