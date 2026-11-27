"""Epistemic uncertainty by cluster bootstrap.

``BootstrapEnsemble`` fits ``n_members`` copies of a base reward model, each on a bootstrap
resample of training CLUSTERS. With ``cluster="question"`` (the default) a cluster is a
distinct ``(env_id, question_id)`` pair: the same question id in two environments is two
clusters. Rows within a question are strongly dependent (same hidden answer pool), so
resampling rows would understate uncertainty about unseen questions. ``cluster="row"`` is an
ordinary row bootstrap, kept for comparison.

Predictions are the equal-weight mixture of the members:

- ``p_accept = mean_m p_m``
- ``expected = mean_m p_m * r_m``
- ``r_given_accept = expected / p_accept`` (the mixture's E[r | accept])
- ``p_high = mean_m p_high_m``
- ``expected_std = std_m(p_m * r_m)`` (sample std, ``ddof=1``; zero for one member)

so ``expected == p_accept * r_given_accept`` holds exactly as the contract requires.

``fit`` receives no rng, so the bootstrap draws come from ``make_rng(seed, "bootstrap", cluster)``.
Clusters are sorted by key before drawing, so draws do not depend on evaluation order.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from baleen.core.interfaces import EnsembleRewardModel, RewardModel
from baleen.core.registry import REWARD_MODELS
from baleen.core.seeding import make_rng, stable_hex
from baleen.core.types import ComponentSpec, Context, Evaluation, RewardPrediction

CLUSTER_MODES = ("question", "row")


@REWARD_MODELS.register("ensemble")
class BootstrapEnsemble(EnsembleRewardModel):
    """Cluster-bootstrap ensemble of a registry-built base reward model."""

    def __init__(
        self,
        base: dict[str, Any] | None = None,
        n_members: int = 10,
        cluster: str = "question",
        seed: int = 0,
    ) -> None:
        if cluster not in CLUSTER_MODES:
            raise ValueError(f"cluster must be one of {CLUSTER_MODES}, got {cluster!r}")
        if n_members < 1:
            raise ValueError("n_members must be at least 1")
        spec_fields: dict[str, Any] = {"name": "logreg", "params": {}}
        if base is not None:
            spec_fields = dict(base)
        self.base_spec = ComponentSpec(**spec_fields)
        self.n_members = int(n_members)
        self.cluster = cluster
        self.seed = int(seed)
        self.n_clusters = 0
        self.member_draws: list[list[int]] = []
        self._members: list[RewardModel] = []
        self._checkpoint = "unfitted"

    @property
    def members(self) -> list[RewardModel]:
        return list(self._members)

    def _clusters(self, evaluations: Sequence[Evaluation]) -> list[list[Evaluation]]:
        if self.cluster == "row":
            groups = []
            for evaluation in evaluations:
                groups.append([evaluation])
            return groups
        by_key: dict[tuple[str, str], list[Evaluation]] = {}
        for evaluation in evaluations:
            key = (evaluation.env_id, evaluation.question_id)
            if key not in by_key:
                by_key[key] = []
            by_key[key].append(evaluation)
        groups = []
        for key in sorted(by_key):
            groups.append(by_key[key])
        return groups

    def fit(self, evaluations: Sequence[Evaluation]) -> None:
        groups = self._clusters(evaluations)
        n_clusters = len(groups)
        rng = make_rng(self.seed, "bootstrap", self.cluster)
        members: list[RewardModel] = []
        draws_per_member: list[list[int]] = []
        for _ in range(self.n_members):
            draws: list[int] = []
            if n_clusters > 0:
                for value in rng.integers(0, n_clusters, size=n_clusters):
                    draws.append(int(value))
            rows: list[Evaluation] = []
            for index in draws:
                rows.extend(groups[index])
            member = REWARD_MODELS.build(self.base_spec)
            member.fit(rows)
            members.append(member)
            draws_per_member.append(draws)
        self._members = members
        self.member_draws = draws_per_member
        self.n_clusters = n_clusters
        member_ids = []
        for member in members:
            member_ids.append(member.checkpoint_id())
        self._checkpoint = stable_hex(
            "ensemble",
            self.base_spec.model_dump_json(),
            self.n_members,
            self.cluster,
            self.seed,
            *member_ids,
        )

    def predict(self, strings: Sequence[str], context: Context | None) -> RewardPrediction:
        if not self._members:
            raise RuntimeError("fit() must be called before predict()")
        p_rows = []
        r_rows = []
        e_rows = []
        h_rows = []
        for member in self._members:
            pred = member.predict(strings, context)
            p_rows.append(pred.p_accept)
            r_rows.append(pred.r_given_accept)
            e_rows.append(pred.expected)
            h_rows.append(pred.p_high)
        p_stack = np.vstack(p_rows)
        e_stack = np.vstack(e_rows)
        p_accept = p_stack.mean(axis=0)
        expected = e_stack.mean(axis=0)
        mean_r = np.vstack(r_rows).mean(axis=0)
        r_given_accept = np.divide(expected, p_accept, out=mean_r.copy(), where=p_accept > 0.0)
        if len(self._members) > 1:
            expected_std = e_stack.std(axis=0, ddof=1)
        else:
            expected_std = np.zeros(p_accept.shape[0], dtype=np.float64)
        return RewardPrediction(
            p_accept=p_accept,
            r_given_accept=r_given_accept,
            expected=p_accept * r_given_accept,
            expected_std=expected_std,
            p_high=np.vstack(h_rows).mean(axis=0),
        )

    def checkpoint_id(self) -> str:
        return self._checkpoint
