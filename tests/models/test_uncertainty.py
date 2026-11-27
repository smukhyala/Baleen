from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
import pytest

from baleen.core.interfaces import EnsembleRewardModel, RewardModel
from baleen.core.registry import REWARD_MODELS
from baleen.core.types import ComponentSpec, Context, Evaluation, RewardPrediction
from baleen.models import reward as reward_module  # noqa: F401 - registers logreg/hgb
from baleen.models.uncertainty import BootstrapEnsemble
from fakes import make_test_candidate

CTX = Context(env_id="e0", question_id="q0", question_text="Name a fruit")
RECORDER_NAME = "_test_recording_model"


class RecordingModel(RewardModel):
    """Remembers exactly which evaluations it was fitted on."""

    def __init__(self) -> None:
        self.seen: list[Evaluation] = []

    def fit(self, evaluations: Sequence[Evaluation]) -> None:
        self.seen = list(evaluations)

    def predict(self, strings: Sequence[str], context: Context | None) -> RewardPrediction:
        n = len(strings)
        p = np.full(n, 0.5)
        r = np.full(n, float(len(self.seen) % 7 + 1))
        return RewardPrediction(p, r, p * r, np.zeros(n), p * 0.1)

    def checkpoint_id(self) -> str:
        return f"rec-{len(self.seen)}"


if RECORDER_NAME not in REWARD_MODELS:
    REWARD_MODELS.register(RECORDER_NAME)(RecordingModel)


def rows_with_clusters() -> list[Evaluation]:
    rows: list[Evaluation] = []
    sizes = {("e0", "q0"): 3, ("e0", "q1"): 5, ("e1", "q0"): 2, ("e1", "q7"): 4, ("e2", "q0"): 6}
    for (env, qid), size in sizes.items():
        for i in range(size):
            accepted = i % 2 == 0
            reward = float(1 + i) if accepted else 0.0
            cand = make_test_candidate(f"{env}{qid}s{i}")
            rows.append(Evaluation(cand, env, qid, f"text {qid}", "discovery", accepted, reward))
    return rows


def test_registry_builds_ensemble_implementing_contract():
    model = REWARD_MODELS.build(
        ComponentSpec(name="ensemble", params={"base": {"name": "logreg", "params": {"C": 0.5}}, "n_members": 4})
    )
    assert EnsembleRewardModel in type(model).__mro__
    model.fit(rows_with_clusters())
    assert len(model.members) == 4
    pred = model.predict(["e0q0s0", "zzz"], CTX)
    assert pred.expected.shape == (2,)


def test_cluster_bootstrap_resamples_questions():
    rows = rows_with_clusters()
    cluster_sizes: Counter[tuple[str, str]] = Counter()
    for row in rows:
        cluster_sizes[(row.env_id, row.question_id)] += 1
    model = BootstrapEnsemble(base={"name": RECORDER_NAME, "params": {}}, n_members=25, cluster="question")
    model.fit(rows)

    saw_duplicate_cluster = False
    saw_missing_cluster = False
    for member in model.members:
        counts: Counter[tuple[str, str]] = Counter()
        per_row: Counter[str] = Counter()
        for row in member.seen:
            counts[(row.env_id, row.question_id)] += 1
            per_row[row.candidate.cid] += 1
        # each member sees as many clusters as there are (with replacement), whole clusters only
        n_draws = 0
        for key, count in counts.items():
            assert count % cluster_sizes[key] == 0
            multiplicity = count // cluster_sizes[key]
            n_draws += multiplicity
            for row in rows:
                if (row.env_id, row.question_id) == key:
                    assert per_row[row.candidate.cid] == multiplicity
            if multiplicity > 1:
                saw_duplicate_cluster = True
        assert n_draws == len(cluster_sizes)
        if len(counts) < len(cluster_sizes):
            saw_missing_cluster = True
    assert saw_duplicate_cluster and saw_missing_cluster


def test_same_question_id_in_different_envs_is_a_different_cluster():
    rows = rows_with_clusters()
    model = BootstrapEnsemble(base={"name": RECORDER_NAME, "params": {}}, n_members=3)
    model.fit(rows)
    assert model.n_clusters == 5


def test_row_bootstrap_option():
    rows = rows_with_clusters()
    model = BootstrapEnsemble(base={"name": RECORDER_NAME, "params": {}}, n_members=3, cluster="row")
    model.fit(rows)
    assert model.n_clusters == len(rows)
    for member in model.members:
        assert len(member.seen) == len(rows)


def test_unknown_cluster_rejected():
    with pytest.raises(ValueError):
        BootstrapEnsemble(cluster="planet")
    with pytest.raises(ValueError):
        BootstrapEnsemble(n_members=0)


def test_mixture_prediction_identities():
    model = BootstrapEnsemble(base={"name": "logreg", "params": {}}, n_members=5)
    rows = []
    rng = np.random.default_rng(0)
    for i in range(60):
        for q in range(8):
            accepted = bool(rng.random() < (0.7 if i % 3 == 0 else 0.15))
            reward = float(rng.integers(1, 11)) if accepted else 0.0
            rows.append(
                Evaluation(make_test_candidate(f"w{i}x{i % 5}"), "e0", f"q{q}", f"t{q}", "discovery", accepted, reward)
            )
    model.fit(rows)
    strings = ["w0x0", "w1x1", "zz", "w3x3s"]
    pred = model.predict(strings, CTX)
    member_p = []
    member_e = []
    for member in model.members:
        mp = member.predict(strings, CTX)
        member_p.append(mp.p_accept)
        member_e.append(mp.expected)
    p_stack = np.vstack(member_p)
    e_stack = np.vstack(member_e)
    assert np.allclose(pred.p_accept, p_stack.mean(axis=0))
    assert np.allclose(pred.expected, e_stack.mean(axis=0))
    assert np.allclose(pred.expected, pred.p_accept * pred.r_given_accept)
    assert np.allclose(pred.expected_std, e_stack.std(axis=0, ddof=1))
    assert np.all(pred.expected_std > 0.0)


def test_single_member_has_zero_std():
    model = BootstrapEnsemble(n_members=1)
    model.fit(rows_with_clusters())
    assert np.all(model.predict(["abc"], CTX).expected_std == 0.0)


def test_ensemble_is_deterministic_given_seed():
    rows = rows_with_clusters()
    a = BootstrapEnsemble(n_members=4, seed=3)
    a.fit(rows)
    b = BootstrapEnsemble(n_members=4, seed=3)
    b.fit(list(rows))
    c = BootstrapEnsemble(n_members=4, seed=4)
    c.fit(rows)
    assert a.checkpoint_id() == b.checkpoint_id()
    assert a.checkpoint_id() != c.checkpoint_id()
    assert np.array_equal(a.predict(["abc"], CTX).expected, b.predict(["abc"], CTX).expected)


def test_empty_fit_gives_prior_members():
    model = BootstrapEnsemble(n_members=3)
    model.fit([])
    pred = model.predict(["abc", "def"], CTX)
    assert np.all(np.isfinite(pred.expected))
    assert np.all(pred.expected_std == 0.0)
