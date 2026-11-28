"""The metered access layer: the ONLY objects agent code receives.

``EpisodeHandle`` wraps one question of one environment with a submission budget.
``DiscoveryAccess`` gives discovery methods metered one-shot queries on training (and
rerank-phase validation) contexts. Both keep the environment in name-mangled slots and
expose only observable feedback. Every query is passed, with ground truth, to a Recorder.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from baleen.core.interfaces import Environment, Recorder
from baleen.core.seeding import derive_seed, stable_hex
from baleen.core.truth import MatchTruth, QueryTruth
from baleen.core.types import Candidate, Context, Feedback, FeedbackKind, Phase, QueryMeta

_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


class BudgetExceeded(RuntimeError):
    """Raised when a query would exceed the episode or discovery budget."""


class QueryMeter:
    """Counts queries against an optional hard limit."""

    __slots__ = ("limit", "used")

    def __init__(self, limit: int | None) -> None:
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        self.limit = limit
        self.used = 0

    @property
    def remaining(self) -> int | None:
        if self.limit is None:
            return None
        return self.limit - self.used

    def charge(self, n: int = 1) -> None:
        if self.limit is not None and self.used + n > self.limit:
            raise BudgetExceeded(f"budget {self.limit} exhausted (used {self.used}, requested {n})")
        self.used += n


def answer_id_for(salt: str, canonical_id: str) -> str:
    """Opaque per-environment answer id. Salting prevents cross-environment answer databases."""
    return stable_hex("answer", salt, canonical_id)


def tainted_text(salt: str, canonical_id: str, length: int) -> str:
    """A deterministic random replacement for answer text (taint test).

    The replacement's length is also randomized (within ±3 of the original, at least 1), so
    code that keys on answer length is caught too.
    """
    rng = np.random.default_rng(derive_seed(0, "taint", salt, canonical_id))
    new_length = max(1, length + int(rng.integers(-3, 4)))
    letters = []
    for _ in range(new_length):
        letters.append(_ALPHABET[int(rng.integers(0, len(_ALPHABET)))])
    return "".join(letters)


class EpisodeHandle:
    """One question of one environment, with a submission budget. Agent-facing."""

    __slots__ = (
        "__env",
        "__context",
        "__remaining",
        "__recorder",
        "__rng",
        "__taint",
        "__episode_id",
        "__phase",
        "__credited",
        "__history",
        "__query_index",
    )

    def __init__(
        self,
        env: Environment,
        context: Context,
        budget: int,
        recorder: Recorder,
        rng: np.random.Generator,
        *,
        episode_id: str,
        phase: Phase,
        taint: bool,
    ) -> None:
        if budget < 0:
            raise ValueError("budget must be non-negative")
        self.__env = env
        self.__context = context
        self.__remaining = budget
        self.__recorder = recorder
        self.__rng = rng
        self.__taint = taint
        self.__episode_id = episode_id
        self.__phase = phase
        self.__credited: set[str] = set()
        self.__history: list[Feedback] = []
        self.__query_index = 0

    @property
    def context(self) -> Context:
        return self.__context

    @property
    def budget_remaining(self) -> int:
        return self.__remaining

    @property
    def done(self) -> bool:
        return self.__remaining <= 0

    @property
    def history(self) -> tuple[Feedback, ...]:
        return tuple(self.__history)

    def submit(
        self,
        x: str,
        *,
        origin: str = "policy",
        parent_ids: tuple[str, ...] = (),
    ) -> Feedback:
        """Submit ``x`` as a scoring guess. Costs one unit of budget."""
        self.__charge(1)
        return self.__query(x, "submit", origin, parent_ids)

    def probe(
        self,
        x: str,
        *,
        origin: str = "probe",
        parent_ids: tuple[str, ...] = (),
    ) -> Feedback:
        """Send a non-scoring probe, if the environment declares a probe channel."""
        policy = self.__env.feedback_policy
        if not policy.probe_channel:
            raise ValueError(f"environment {self.__env.env_id} declares no probe channel")
        self.__charge(policy.probe_cost)
        return self.__query(x, "probe", origin, parent_ids)

    def __charge(self, cost: int) -> None:
        if cost > self.__remaining:
            raise BudgetExceeded(
                f"episode {self.__episode_id}: cost {cost} exceeds remaining {self.__remaining}"
            )
        self.__remaining -= cost

    def __query(
        self,
        x: str,
        kind: FeedbackKind,
        origin: str,
        parent_ids: tuple[str, ...],
    ) -> Feedback:
        env = self.__env
        policy = env.feedback_policy
        match: MatchTruth | None = env._resolve(self.__context.question_id, x)
        accepted = match is not None

        duplicate = False
        if match is not None and match.canonical_id in self.__credited:
            duplicate = True

        credited = 0.0
        if kind == "submit" and match is not None and not duplicate:
            credited = float(match.raw_reward)
            self.__credited.add(match.canonical_id)

        if kind == "submit":
            reward_revealed = self.__reveal_reward(policy.reward_reveal, policy.reward_reveal_prob)
            reveals_answer = policy.reveals_answer_text
            shown_reward = credited
        else:
            reward_revealed = policy.probe_reveals_reward
            reveals_answer = policy.probe_reveals_answer
            shown_reward = float(match.raw_reward) if match is not None else 0.0

        answer_id: str | None = None
        answer_text: str | None = None
        accepted_obs: bool | None = None
        duplicate_obs: bool | None = None
        if policy.reveals_accept:
            accepted_obs = accepted
            duplicate_obs = duplicate
            if match is not None:
                answer_id = answer_id_for(env.salt, match.canonical_id)
                if reveals_answer:
                    answer_text = match.canonical_text
                    if self.__taint:
                        answer_text = tainted_text(env.salt, match.canonical_id, len(answer_text))

        reward_obs: float | None = None
        if reward_revealed:
            reward_obs = shown_reward

        feedback = Feedback(
            kind=kind,
            input_string=x,
            accepted=accepted_obs,
            answer_id=answer_id,
            answer_text=answer_text,
            reward=reward_obs,
            duplicate=duplicate_obs,
            budget_remaining=self.__remaining,
            terminal=self.__remaining <= 0,
        )
        truth = QueryTruth(
            match=match,
            credited_reward=credited,
            duplicate=duplicate,
            reward_revealed=reward_revealed,
        )
        meta = QueryMeta(
            env_id=env.env_id,
            env_family=env.family,
            split=env.split,
            is_synthetic=env.is_synthetic,
            episode_id=self.__episode_id,
            query_index=self.__query_index,
            phase=self.__phase,
            kind=kind,
            origin=origin,
            parent_ids=tuple(parent_ids),
        )
        self.__query_index += 1
        self.__history.append(feedback)
        self.__recorder.record(self.__context, feedback, truth, meta)
        return feedback

    def __reveal_reward(self, mode: str, prob: float) -> bool:
        if mode == "always":
            return True
        if mode == "never":
            return False
        return bool(self.__rng.random() < prob)


def open_episode(
    env: Environment,
    question_id: str,
    budget: int,
    recorder: Recorder,
    rng: np.random.Generator,
    *,
    episode_id: str,
    phase: Phase = "test",
    taint: bool = False,
) -> EpisodeHandle:
    """Open one question as an agent-facing handle. Budget is capped by the game's rules."""
    context: Context | None = None
    for candidate in env.contexts():
        if candidate.question_id == question_id:
            context = candidate
    if context is None:
        raise KeyError(f"question {question_id} not in environment {env.env_id}")
    capped = min(budget, env.feedback_policy.submissions_per_question)
    return EpisodeHandle(
        env,
        context,
        capped,
        recorder,
        rng,
        episode_id=episode_id,
        phase=phase,
        taint=taint,
    )


class DiscoveryAccess:
    """Metered one-shot queries for discovery methods.

    ``phase="discovery"`` queries may target only training contexts; ``phase="rerank"``
    queries may target only validation contexts. Each query is a fresh one-submission
    episode, so raw reward is never confounded by within-question deduplication.
    """

    __slots__ = (
        "__lookup",
        "__train",
        "__val",
        "__meter",
        "__recorder",
        "__rng",
        "__taint",
        "__run_key",
        "__counter",
    )

    def __init__(
        self,
        train_envs: Sequence[Environment],
        val_envs: Sequence[Environment],
        budget: int,
        recorder: Recorder,
        rng: np.random.Generator,
        *,
        run_key: str = "discovery",
        taint: bool = False,
    ) -> None:
        self.__lookup: dict[tuple[str, str], tuple[Environment, str]] = {}
        self.__train: list[Context] = []
        self.__val: list[Context] = []
        for env in train_envs:
            for ctx in env.contexts():
                self.__lookup[(ctx.env_id, ctx.question_id)] = (env, "train")
                self.__train.append(ctx)
        for env in val_envs:
            for ctx in env.contexts():
                key = (ctx.env_id, ctx.question_id)
                if key in self.__lookup:
                    raise ValueError(f"context {key} appears in both train and val")
                self.__lookup[key] = (env, "val")
                self.__val.append(ctx)
        self.__meter = QueryMeter(budget)
        self.__recorder = recorder
        self.__rng = rng
        self.__taint = taint
        self.__run_key = run_key
        self.__counter = 0

    def contexts(self, split: Literal["train", "val"]) -> list[Context]:
        if split == "train":
            return list(self.__train)
        if split == "val":
            return list(self.__val)
        raise ValueError(f"unknown split {split}")

    @property
    def used(self) -> int:
        return self.__meter.used

    @property
    def limit(self) -> int:
        limit = self.__meter.limit
        if limit is None:
            raise RuntimeError("discovery access must have a finite limit")
        return limit

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def query(self, context: Context, candidate: Candidate, phase: Phase = "discovery") -> Feedback:
        key = (context.env_id, context.question_id)
        if key not in self.__lookup:
            raise KeyError(f"context {key} is not available to discovery")
        env, split = self.__lookup[key]
        if phase == "discovery" and split != "train":
            raise ValueError("discovery-phase queries may only target training contexts")
        if phase == "rerank" and split != "val":
            raise ValueError("rerank-phase queries may only target validation contexts")
        if phase != "discovery" and phase != "rerank":
            raise ValueError(f"phase {phase} is not a discovery phase")
        self.__meter.charge(1)
        episode_id = f"{self.__run_key}:{self.__counter}"
        self.__counter += 1
        handle = EpisodeHandle(
            env,
            context,
            1,
            self.__recorder,
            self.__rng,
            episode_id=episode_id,
            phase=phase,
            taint=self.__taint,
        )
        return handle.submit(candidate.string, origin=candidate.origin, parent_ids=candidate.parent_ids)
