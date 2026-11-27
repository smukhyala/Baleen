"""Hidden ground truth. EVALUATION-ONLY.

Importable only by ``environments/``, ``evaluation/``, ``data/`` and ``core/`` (enforced by
``tests/test_firewall.py``). Agent code (generators, models, policies, identification,
analysis) must never see these objects.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MatchTruth:
    """What the hidden matcher actually did with one input string."""

    canonical_id: str
    canonical_text: str
    surface: str
    distance: float
    raw_reward: float


@dataclass(frozen=True)
class QueryTruth:
    """Ground truth for one query, known to the evaluator even when feedback is masked."""

    match: MatchTruth | None
    credited_reward: float
    duplicate: bool
    reward_revealed: bool


@dataclass(frozen=True)
class AnswerRecord:
    """One hidden pool member, for oracles and analysis."""

    canonical_id: str
    canonical_text: str
    raw_reward: float
