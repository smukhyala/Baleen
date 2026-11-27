"""Truth-table metrics, diversity, and the approximate oracles."""

from __future__ import annotations

import math

import numpy as np

from baleen.core.access import open_episode
from baleen.core.types import FeedbackPolicy
from baleen.data.recorder import RunRecorder
from baleen.data.store import observations_frame, truth_frame
from baleen.evaluation.metrics import (
    TruthQuery,
    diversity,
    episode_metrics,
    episode_table,
    levenshtein,
    regret_vs,
)
from baleen.evaluation.oracle import answer_upper_bound, best_in_pool
from fakes import FakeEnvironment


def _q(canonical: str | None, reward: float | None, kind: str = "submit") -> TruthQuery:
    return TruthQuery(kind=kind, canonical_id=canonical, raw_reward=reward)


def test_duplicate_answers_count_once():
    queries = [_q("a", 5.0), _q("a", 5.0), _q("b", 9.0), _q(None, None)]
    metrics = episode_metrics(queries)
    assert metrics.episode_score == 14.0
    assert metrics.n_distinct_answers == 2
    assert metrics.best_reward == 9.0
    assert metrics.acceptance_rate == 0.75
    assert metrics.reward_per_query == 14.0 / 4
    assert metrics.high_rate == 0.25
    assert metrics.high_hit == 1.0


def test_prefix_uses_first_k_submissions():
    queries = [_q("a", 2.0), _q("b", 3.0), _q("c", 9.0)]
    assert episode_metrics(queries, K=2).episode_score == 5.0
    assert episode_metrics(queries, K=2).n_submissions == 2
    assert episode_metrics(queries, K=10).n_submissions == 3


def test_k_zero_scores_zero_with_undefined_rates():
    metrics = episode_metrics([_q("a", 2.0)], K=0)
    assert metrics.episode_score == 0.0
    assert metrics.best_reward == 0.0
    assert metrics.n_submissions == 0
    assert math.isnan(metrics.acceptance_rate)
    assert math.isnan(metrics.reward_per_query)
    assert metrics.high_hit == 0.0


def test_probes_do_not_score_but_count_as_queries():
    queries = [_q("a", 9.0, kind="probe"), _q("a", 9.0), _q("b", 1.0)]
    metrics = episode_metrics(queries)
    assert metrics.episode_score == 10.0
    assert metrics.n_submissions == 2
    assert metrics.n_queries == 3
    assert metrics.reward_per_query == 10.0 / 3


def test_novel_answer_score_excludes_discovery_matches():
    queries = [_q("a", 5.0), _q("b", 9.0)]
    metrics = episode_metrics(queries, discovery_answers=frozenset({"a"}))
    assert metrics.novel_answer_score == 9.0
    assert metrics.episode_score == 14.0


def test_metrics_use_truth_not_revealed_reward():
    recorder = RunRecorder(run_id="r", unit_id="u", clock=lambda: "t")
    env = FakeEnvironment(env_id="e", split="test", feedback_policy=FeedbackPolicy(reward_reveal="never"))
    handle = open_episode(env, "q0", 3, recorder, np.random.default_rng(0), episode_id="ep")
    handle.submit("lemon")
    handle.submit("lemnn")
    handle.submit("mango")
    for record in recorder.observations:
        assert record.reward is None
    obs = observations_frame(recorder.observations)
    truth = truth_frame(recorder.truths)
    table = episode_table(obs, truth)
    assert table["episode_score"].to_list() == [14.0]
    assert table["best_reward"].to_list() == [9.0]

    garbage = obs.with_columns(reward=999.0, accepted=False)
    assert episode_table(garbage, truth)["episode_score"].to_list() == [14.0]
    assert episode_table(garbage, truth, K=1)["episode_score"].to_list() == [9.0]


def test_levenshtein_and_diversity_known_values():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    result = diversity(["abc", "abd", "xyz"])
    assert math.isclose(result.mean_edit_distance, 7.0 / 3.0)
    assert result.n_edit1_families == 2
    single = diversity(["abc"])
    assert math.isnan(single.mean_edit_distance)
    assert single.n_edit1_families == 1
    assert diversity([]).n_edit1_families == 0


def test_regret_vs():
    assert regret_vs(4.0, 10.0) == 6.0


def test_answer_upper_bound_top_k_and_cap():
    env = FakeEnvironment()
    assert answer_upper_bound(env, "q0", 2) == 14.0
    assert answer_upper_bound(env, "q0", 0) == 0.0
    assert answer_upper_bound(env, "q0", 10) == 15.0
    capped = FakeEnvironment(feedback_policy=FeedbackPolicy(submissions_per_question=1))
    assert answer_upper_bound(capped, "q0", 3) == 9.0


def test_best_in_pool_dedups_by_canonical():
    env = FakeEnvironment()
    pool = ["mangp", "mango", "zzzzz", "lemn"]
    assert best_in_pool(env, "q0", pool, 1) == 9.0
    assert best_in_pool(env, "q0", pool, 2) == 14.0
    assert best_in_pool(env, "q0", pool, 3) == 14.0
    assert best_in_pool(env, "q0", [], 3) == 0.0
