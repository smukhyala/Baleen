"""Episode metrics computed FROM THE TRUTH TABLE, never from revealed rewards.

A question's score is the sum of raw rewards over distinct canonical answers matched by its
submissions (repeats and alias re-hits score 0). Revealed rewards may be masked (None) and
are deliberately never read here (Review Focus #3).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl
from pydantic import BaseModel, ConfigDict

from baleen.data.splits import within_one_edit

HIGH_REWARD = 8.0

# Observation columns metrics may use: keys and ordering only. Never ``reward``/``accepted``.
_OBSERVATION_KEY_COLUMNS: list[str] = [
    "observation_id",
    "run_id",
    "unit_id",
    "env_id",
    "episode_id",
    "question_id",
    "query_index",
    "kind",
    "phase",
]


@dataclass(frozen=True, slots=True)
class TruthQuery:
    """One query as the evaluator sees it: its kind plus the hidden match."""

    kind: str
    canonical_id: str | None
    raw_reward: float | None


class EpisodeMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_queries: int
    n_submissions: int
    n_distinct_answers: int
    episode_score: float
    best_reward: float
    acceptance_rate: float
    reward_per_query: float
    high_rate: float
    high_hit: float
    novel_answer_score: float


def _ratio(numerator: float, denominator: int) -> float:
    if denominator == 0:
        return math.nan
    return numerator / denominator


def episode_metrics(
    queries: Sequence[TruthQuery],
    K: int | None = None,
    *,
    discovery_answers: frozenset[str] = frozenset(),
    high_threshold: float = HIGH_REWARD,
) -> EpisodeMetrics:
    """Metrics over the queries up to and including the ``K``-th submission (all if None).

    ``discovery_answers`` are canonical ids matched during the unit's discovery; the
    ``novel_answer_score`` credits only answers outside that set.
    """
    credited: set[str] = set()
    n_queries = 0
    n_submissions = 0
    n_accepted = 0
    n_high = 0
    score = 0.0
    novel = 0.0
    best = 0.0
    for query in queries:
        if K is not None and n_submissions >= K:
            break
        n_queries += 1
        if query.kind != "submit":
            continue
        n_submissions += 1
        if query.canonical_id is None:
            continue
        n_accepted += 1
        reward = float(query.raw_reward) if query.raw_reward is not None else 0.0
        if reward > best:
            best = reward
        if query.canonical_id in credited:
            continue
        credited.add(query.canonical_id)
        score += reward
        if query.canonical_id not in discovery_answers:
            novel += reward
        if reward >= high_threshold:
            n_high += 1
    return EpisodeMetrics(
        n_queries=n_queries,
        n_submissions=n_submissions,
        n_distinct_answers=len(credited),
        episode_score=score,
        best_reward=best,
        acceptance_rate=_ratio(float(n_accepted), n_submissions),
        reward_per_query=_ratio(score, n_queries),
        high_rate=_ratio(float(n_high), n_submissions),
        high_hit=1.0 if n_high > 0 else 0.0,
        novel_answer_score=novel,
    )


def episode_table(
    observations: pl.DataFrame,
    truths: pl.DataFrame,
    K: int | None = None,
    *,
    phases: Sequence[str] = ("test",),
) -> pl.DataFrame:
    """Per-episode metrics from raw logs: observation keys joined to the truth table."""
    keys = observations.select(_OBSERVATION_KEY_COLUMNS).filter(pl.col("phase").is_in(list(phases)))
    joined = keys.join(
        truths.select(["observation_id", "canonical_id", "raw_reward"]), on="observation_id", how="left"
    ).sort(["run_id", "unit_id", "episode_id", "query_index"])
    episodes: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    order: list[tuple[str, str, str]] = []
    for row in joined.iter_rows(named=True):
        key = (row["run_id"], row["unit_id"], row["episode_id"])
        if key not in episodes:
            episodes[key] = []
            order.append(key)
        episodes[key].append(row)
    out = []
    for key in order:
        rows = episodes[key]
        queries = []
        for row in rows:
            queries.append(TruthQuery(kind=row["kind"], canonical_id=row["canonical_id"], raw_reward=row["raw_reward"]))
        metrics = episode_metrics(queries, K)
        record: dict[str, object] = {
            "run_id": key[0],
            "unit_id": key[1],
            "episode_id": key[2],
            "env_id": rows[0]["env_id"],
            "question_id": rows[0]["question_id"],
        }
        record.update(metrics.model_dump())
        out.append(record)
    return pl.DataFrame(out)


def levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        current = [i]
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[len(b)]


class Diversity(BaseModel):
    model_config = ConfigDict(frozen=True)

    mean_edit_distance: float
    n_edit1_families: int


def diversity(strings: Sequence[str]) -> Diversity:
    """Mean pairwise edit distance and the number of edit-distance-1 connected families."""
    unique = sorted(set(strings))
    total = 0
    pairs = 0
    parent = list(range(len(unique)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(strings)):
        for j in range(i + 1, len(strings)):
            total += levenshtein(strings[i], strings[j])
            pairs += 1
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            if within_one_edit(unique[i], unique[j]):
                a = find(i)
                b = find(j)
                if a != b:
                    parent[b] = a
    roots = set()
    for i in range(len(unique)):
        roots.add(find(i))
    mean = math.nan
    if pairs > 0:
        mean = total / pairs
    return Diversity(mean_edit_distance=mean, n_edit1_families=len(roots))


def regret_vs(score: float, oracle_score: float) -> float:
    """Regret against an (approximate) oracle score."""
    return oracle_score - score
