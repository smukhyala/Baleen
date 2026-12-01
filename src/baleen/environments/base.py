"""``SimEnvironment``: a simulated black box over a hidden answer pool and a hidden matcher.

Each question holds hidden answers (canonical id, canonical text, surfaces = canonical +
aliases, Zipf frequency, reward). ``_resolve`` runs the hidden ``Matcher`` over the question's
surfaces and converts the matching library's ``MatchResult`` into ``MatchTruth``:

- ``canonical_id`` / ``canonical_text``: the answer owning the winning surface
- ``surface``: the matched surface as written in the lexicon (canonical or alias)
- ``distance``: the raw matching cost in edit units (``MatchResult.raw``)
- ``raw_reward``: the answer's reward

The access layer dedups credit by ``canonical_id``, so an alias hit on an already-credited
answer scores 0.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from baleen.core.interfaces import Environment
from baleen.core.truth import AnswerRecord, MatchTruth
from baleen.core.types import Context, FeedbackPolicy, Split
from baleen.matching.matcher import Matcher, MatcherSpec, SurfaceIndex
from baleen.matching.tiered import TieredIndex, TieredMatcher, TieredSpec


@dataclass(frozen=True)
class HiddenAnswer:
    canonical_id: str
    canonical_text: str
    surfaces: tuple[str, ...]  # canonical first, then aliases
    zipf: float
    reward: float  # integers 1..10 for the obscurity rule; tier score / 10 for the Krillion archive


@dataclass(frozen=True)
class HiddenQuestion:
    question_id: str
    question_text: str
    answers: tuple[HiddenAnswer, ...]


class _QuestionState:
    __slots__ = ("context", "answers", "index", "owner", "surface_text", "records", "by_id")

    def __init__(self, context: Context, question: HiddenQuestion, matcher: Matcher | TieredMatcher) -> None:
        self.context = context
        self.answers = question.answers
        surfaces: list[str] = []
        keys: list[str] = []
        priors: list[float] = []
        owner: list[int] = []
        for answer_index, answer in enumerate(question.answers):
            for surface in answer.surfaces:
                surfaces.append(surface)
                keys.append(answer.canonical_id)
                priors.append(answer.zipf)
                owner.append(answer_index)
        self.index: SurfaceIndex | TieredIndex = matcher.build_index(surfaces, keys, priors)
        self.owner = owner
        self.surface_text = surfaces
        records: list[AnswerRecord] = []
        by_id: dict[str, HiddenAnswer] = {}
        for answer in question.answers:
            records.append(AnswerRecord(answer.canonical_id, answer.canonical_text, float(answer.reward)))
            by_id[answer.canonical_id] = answer
        self.records = records
        self.by_id = by_id


class SimEnvironment(Environment):
    """A simulated environment. All matching rules and pools are hidden state."""

    def __init__(
        self,
        *,
        env_id: str,
        family: str,
        split: Split,
        feedback_policy: FeedbackPolicy,
        salt: str,
        questions: Sequence[HiddenQuestion],
        matcher_spec: MatcherSpec | TieredSpec,
        hidden_meta: dict[str, Any],
        is_synthetic: bool = True,
    ) -> None:
        super().__init__(
            env_id=env_id,
            family=family,
            split=split,
            feedback_policy=feedback_policy,
            salt=salt,
            is_synthetic=is_synthetic,
        )
        self._matcher_spec = matcher_spec
        self._matcher = matcher_spec.build()
        self._hidden_meta = hidden_meta
        self._order: list[str] = []
        self._questions: dict[str, _QuestionState] = {}
        for question in questions:
            if question.question_id in self._questions:
                raise ValueError(f"duplicate question {question.question_id}")
            context = Context(env_id=env_id, question_id=question.question_id, question_text=question.question_text)
            self._questions[question.question_id] = _QuestionState(context, question, self._matcher)
            self._order.append(question.question_id)

    def contexts(self) -> list[Context]:
        out: list[Context] = []
        for question_id in self._order:
            out.append(self._questions[question_id].context)
        return out

    def _resolve(self, question_id: str, x: str) -> MatchTruth | None:
        state = self._questions[question_id]
        result = self._matcher.match(x, state.index)
        if result is None:
            return None
        answer = state.answers[state.owner[result.surface_index]]
        return MatchTruth(
            canonical_id=answer.canonical_id,
            canonical_text=answer.canonical_text,
            surface=state.surface_text[result.surface_index],
            distance=float(result.raw),
            raw_reward=float(answer.reward),
        )

    def _answer_pool(self, question_id: str) -> list[AnswerRecord]:
        return list(self._questions[question_id].records)

    def _aliases_of(self, question_id: str, canonical_id: str) -> tuple[str, ...]:
        """HIDDEN. Non-canonical surfaces of one answer (tests and analysis only)."""
        answer = self._questions[question_id].by_id[canonical_id]
        return answer.surfaces[1:]

    def _hidden_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = copy.deepcopy(self._hidden_meta)
        spec["family"] = self.family
        spec["matcher"] = self._matcher_spec.model_dump(mode="json")
        return spec
