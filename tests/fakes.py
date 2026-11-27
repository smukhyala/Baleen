"""Small, dependency-free fakes implementing the core contracts.

Builder agents test against these until the real components land. They are deliberately
simple: a pure-python Levenshtein matcher over a tiny hand-written pool.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from baleen.core.interfaces import Environment, Policy, RewardModel
from baleen.core.seeding import stable_hex
from baleen.core.truth import AnswerRecord, MatchTruth, QueryTruth
from baleen.core.types import (
    Action,
    Candidate,
    Context,
    Evaluation,
    Feedback,
    FeedbackPolicy,
    PoolEntry,
    QueryMeta,
    RewardPrediction,
    Split,
)

DEFAULT_POOLS: dict[str, list[tuple[str, float]]] = {
    "q0": [("apple", 1.0), ("mango", 5.0), ("lemon", 9.0)],
    "q1": [("red", 1.0), ("teal", 6.0), ("mauve", 9.0)],
}
DEFAULT_TEXTS: dict[str, str] = {"q0": "Name a fruit", "q1": "Name a color"}


def levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        current = [i]
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[len(b)]


class FakeEnvironment(Environment):
    """Levenshtein <= max_edits against a small pool; nearest wins, ties broken alphabetically."""

    def __init__(
        self,
        env_id: str = "fake-0",
        split: Split = "train",
        feedback_policy: FeedbackPolicy | None = None,
        salt: str = "salt-0",
        max_edits: int = 1,
        pools: dict[str, list[tuple[str, float]]] | None = None,
        texts: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            env_id=env_id,
            family="fake",
            split=split,
            feedback_policy=feedback_policy or FeedbackPolicy(),
            salt=salt,
        )
        self.max_edits = max_edits
        self.pools = pools if pools is not None else DEFAULT_POOLS
        self.texts = texts if texts is not None else DEFAULT_TEXTS

    def contexts(self) -> list[Context]:
        out = []
        for qid in sorted(self.pools):
            text = self.texts.get(qid, f"Question {qid}")
            out.append(Context(env_id=self.env_id, question_id=qid, question_text=text))
        return out

    def _resolve(self, question_id: str, x: str) -> MatchTruth | None:
        normalized = x.strip().lower()
        if normalized == "":
            return None
        best: tuple[int, str, float] | None = None
        for text, reward in self.pools[question_id]:
            d = levenshtein(normalized, text)
            if d > self.max_edits:
                continue
            if best is None or (d, text) < (best[0], best[1]):
                best = (d, text, reward)
        if best is None:
            return None
        return MatchTruth(
            canonical_id=f"{question_id}:{best[1]}",
            canonical_text=best[1],
            surface=best[1],
            distance=float(best[0]),
            raw_reward=best[2],
        )

    def _answer_pool(self, question_id: str) -> list[AnswerRecord]:
        out = []
        for text, reward in self.pools[question_id]:
            out.append(AnswerRecord(f"{question_id}:{text}", text, reward))
        return out

    def _hidden_spec(self) -> dict[str, object]:
        return {"metric": "levenshtein", "max_edits": self.max_edits}


def make_fake_envs(n: int, split: Split, **kwargs: object) -> list[FakeEnvironment]:
    envs = []
    for i in range(n):
        envs.append(FakeEnvironment(env_id=f"fake-{split}-{i}", split=split, salt=f"salt-{split}-{i}", **kwargs))
    return envs


def make_test_candidate(string: str, origin: str = "test", parents: tuple[str, ...] = ()) -> Candidate:
    return Candidate(string=string, origin=origin, parent_ids=parents, cid=stable_hex(string, origin, *parents))


class ListRecorder:
    """Keeps every recorded query in memory."""

    def __init__(self) -> None:
        self.rows: list[tuple[Context, Feedback, QueryTruth, QueryMeta]] = []

    def record(self, context: Context, feedback: Feedback, truth: QueryTruth, meta: QueryMeta) -> None:
        self.rows.append((context, feedback, truth, meta))


class FakeGenerator:
    """Cycles through a fixed list of strings (or random letters when none are given)."""

    name = "fake"

    def __init__(self, strings: Sequence[str] | None = None, length: int = 5) -> None:
        self.strings = list(strings) if strings is not None else None
        self.length = length
        self.position = 0
        self.seen: list[Evaluation] = []

    def propose(self, n: int, rng: np.random.Generator) -> list[Candidate]:
        out = []
        for _ in range(n):
            if self.strings is not None:
                s = self.strings[self.position % len(self.strings)]
                self.position += 1
            else:
                letters = []
                for _ in range(self.length):
                    letters.append(chr(ord("a") + int(rng.integers(0, 26))))
                s = "".join(letters)
            out.append(make_test_candidate(s, origin="fake"))
        return out

    def update(self, evaluations: Sequence[Evaluation]) -> None:
        for evaluation in evaluations:
            self.seen.append(evaluation)


class FakeRewardModel(RewardModel):
    """Predicts expected reward proportional to string length (a deterministic stub)."""

    def __init__(self) -> None:
        self.fitted_on = 0

    def fit(self, evaluations: Sequence[Evaluation]) -> None:
        self.fitted_on = len(evaluations)

    def predict(self, strings: Sequence[str], context: Context | None) -> RewardPrediction:
        lengths = np.array([float(len(s)) for s in strings])
        p = np.clip(lengths / 10.0, 0.0, 1.0)
        r = np.full(len(strings), 5.0)
        return RewardPrediction(
            p_accept=p,
            r_given_accept=r,
            expected=p * r,
            expected_std=np.zeros(len(strings)),
            p_high=p * 0.5,
        )

    def checkpoint_id(self) -> str:
        return f"fake-{self.fitted_on}"


class FakePolicy(Policy):
    """Submits pool strings in pool order, never repeating within a question."""

    name = "fake"

    def __init__(self) -> None:
        self.pool: list[PoolEntry] = []
        self.submitted: set[str] = set()
        self.observed: list[Feedback] = []

    def begin_run(self, pool: Sequence[PoolEntry], model: RewardModel | None, rng: np.random.Generator) -> None:
        self.pool = list(pool)

    def begin_question(self, context: Context, budget: int) -> None:
        self.submitted = set()

    def select(self) -> Action:
        for entry in self.pool:
            if entry.candidate.string not in self.submitted:
                self.submitted.add(entry.candidate.string)
                return Action.submit(entry.candidate.string)
        return Action.stop()

    def observe(self, feedback: Feedback) -> None:
        self.observed.append(feedback)


def make_pool(strings: Sequence[str]) -> list[PoolEntry]:
    pool = []
    rank = len(strings)
    for s in strings:
        pool.append(
            PoolEntry(
                candidate=make_test_candidate(s),
                n_train=1,
                train_mean=0.0,
                train_accept_rate=0.0,
                n_val=0,
                val_mean=None,
                val_accept_rate=None,
                selection_score=float(rank),
            )
        )
        rank -= 1
    return pool
