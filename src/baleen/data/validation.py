"""Integrity checks over observation logs (spec §10, plan Task 9).

Checks (``ValidationIssue.check``):

- ``duplicate_id``: an ``observation_id`` appears more than once.
- ``query_index_gap``: an episode's query indices are not exactly 0..n-1.
- ``budget_not_monotone``: remaining budget rises, or a submit does not cost exactly 1.
- ``budget_negative``: remaining budget below zero.
- ``budget_impossible``: remaining budget above what the game rules allow.
- ``invalid_reward``: NaN/inf, outside {0} ∪ [lo, hi], or positive on a rejection/duplicate.
- ``masked_reward_imputed``: a reward is present although it was not revealed.
- ``missing_label``: a label the env's ``FeedbackPolicy`` reveals (or the truth table says
  was revealed) is blank.
- ``revealed_reward_mismatch``: a revealed reward disagrees with the truth table.
- ``missing_truth``: truths were supplied but an observation has no truth row.
- ``multiple_terminal`` / ``terminal_not_last`` / ``terminal_inconsistent``: episode boundaries.
- ``episode_mixed_context``: one episode spans several (env, question) pairs.
- ``test_question_in_training``: within one (run, unit) a question id appears in both the
  test split and a train/val split. This assumes question ids identify categories.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict

from baleen.core.types import FeedbackPolicy
from baleen.data.schemas import ObservationRecord, TruthRecord

Row = Mapping[str, Any]


class ValidationIssue(BaseModel):
    model_config = ConfigDict(frozen=True)

    check: str
    message: str
    observation_id: str | None = None
    episode_id: str | None = None


class ValidationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_records: int
    issues: tuple[ValidationIssue, ...]

    @property
    def ok(self) -> bool:
        return len(self.issues) == 0

    def checks(self) -> set[str]:
        out = set()
        for issue in self.issues:
            out.add(issue.check)
        return out

    def count(self, check: str) -> int:
        n = 0
        for issue in self.issues:
            if issue.check == check:
                n += 1
        return n


def validate(
    records: Sequence[ObservationRecord],
    *,
    truths: Sequence[TruthRecord] | None = None,
    policies: Mapping[str, FeedbackPolicy] | None = None,
    reward_range: tuple[float, float] = (1.0, 10.0),
) -> ValidationReport:
    rows = []
    for record in records:
        rows.append(record.model_dump())
    truth_rows = None
    if truths is not None:
        truth_rows = []
        for truth in truths:
            truth_rows.append(truth.model_dump())
    return validate_rows(rows, truth_rows, policies=policies, reward_range=reward_range)


def validate_frames(
    observations: pl.DataFrame,
    truths: pl.DataFrame | None = None,
    *,
    policies: Mapping[str, FeedbackPolicy] | None = None,
    reward_range: tuple[float, float] = (1.0, 10.0),
) -> ValidationReport:
    rows = list(observations.iter_rows(named=True))
    truth_rows = None
    if truths is not None:
        truth_rows = list(truths.iter_rows(named=True))
    return validate_rows(rows, truth_rows, policies=policies, reward_range=reward_range)


def validate_rows(
    rows: Sequence[Row],
    truth_rows: Sequence[Row] | None,
    *,
    policies: Mapping[str, FeedbackPolicy] | None = None,
    reward_range: tuple[float, float] = (1.0, 10.0),
) -> ValidationReport:
    issues: list[ValidationIssue] = []
    _check_duplicate_ids(rows, issues)
    truth_by_id: dict[str, Row] | None = None
    if truth_rows is not None:
        truth_by_id = {}
        for truth in truth_rows:
            truth_by_id[truth["observation_id"]] = truth
    for row in rows:
        _check_row(row, reward_range, issues)
        if policies is not None and row["env_id"] in policies:
            _check_row_against_policy(row, policies[row["env_id"]], issues)
        if truth_by_id is not None:
            _check_row_against_truth(row, truth_by_id.get(row["observation_id"]), issues)
    _check_episodes(rows, issues)
    _check_leakage(rows, issues)
    return ValidationReport(n_records=len(rows), issues=tuple(issues))


def _issue(issues: list[ValidationIssue], check: str, message: str, row: Row | None = None) -> None:
    observation_id = None
    episode_id = None
    if row is not None:
        observation_id = row.get("observation_id")
        episode_id = row.get("episode_id")
    issues.append(ValidationIssue(check=check, message=message, observation_id=observation_id, episode_id=episode_id))


def _check_duplicate_ids(rows: Sequence[Row], issues: list[ValidationIssue]) -> None:
    counts: dict[str, int] = {}
    for row in rows:
        key = row["observation_id"]
        counts[key] = counts.get(key, 0) + 1
    for key in sorted(counts):
        if counts[key] > 1:
            issues.append(
                ValidationIssue(check="duplicate_id", message=f"observation_id appears {counts[key]} times", observation_id=key)
            )


def _check_row(row: Row, reward_range: tuple[float, float], issues: list[ValidationIssue]) -> None:
    reward = row["reward"]
    lo, hi = reward_range
    if reward is not None:
        if not math.isfinite(reward):
            _issue(issues, "invalid_reward", f"reward {reward} is not finite", row)
        elif reward != 0.0 and not (lo <= reward <= hi):
            _issue(issues, "invalid_reward", f"reward {reward} outside {{0}} ∪ [{lo}, {hi}]", row)
        elif reward > 0.0 and row["accepted"] is False:
            _issue(issues, "invalid_reward", f"positive reward {reward} on a rejected query", row)
        elif reward > 0.0 and row["kind"] == "submit" and row["duplicate"] is True:
            _issue(issues, "invalid_reward", f"positive reward {reward} on a duplicate submission", row)
    budget = row["budget_remaining"]
    if budget is not None and budget < 0:
        _issue(issues, "budget_negative", f"budget_remaining {budget} < 0", row)


def _check_row_against_policy(row: Row, policy: FeedbackPolicy, issues: list[ValidationIssue]) -> None:
    kind = row["kind"]
    budget = row["budget_remaining"]
    if budget is not None:
        cost = 1
        if kind == "probe":
            cost = policy.probe_cost
        allowed = policy.submissions_per_question - cost
        if budget > allowed:
            _issue(issues, "budget_impossible", f"budget_remaining {budget} > {allowed} allowed by game rules", row)

    reward = row["reward"]
    if kind == "submit":
        reward_revealed_always = policy.reward_reveal == "always"
        reward_never = policy.reward_reveal == "never"
        answer_revealed = policy.reveals_answer_text
    else:
        reward_revealed_always = policy.probe_reveals_reward
        reward_never = not policy.probe_reveals_reward
        answer_revealed = policy.probe_reveals_answer
    if reward_never and reward is not None:
        _issue(issues, "masked_reward_imputed", "reward present although the policy never reveals it", row)
    if reward_revealed_always and reward is None:
        _issue(issues, "missing_label", "reward blank although the policy always reveals it", row)
    if policy.reveals_accept:
        if row["accepted"] is None:
            _issue(issues, "missing_label", "accepted blank although the policy reveals acceptance", row)
        if row["accepted"] is True and row["answer_id"] is None:
            _issue(issues, "missing_label", "answer_id blank on an accepted query", row)
        if row["accepted"] is True and answer_revealed and row["answer_text"] is None:
            _issue(issues, "missing_label", "answer_text blank although the policy reveals it", row)


def _check_row_against_truth(row: Row, truth: Row | None, issues: list[ValidationIssue]) -> None:
    if truth is None:
        _issue(issues, "missing_truth", "no truth row for this observation", row)
        return
    reward = row["reward"]
    if not truth["reward_revealed"]:
        if reward is not None:
            _issue(issues, "masked_reward_imputed", f"reward {reward} present but truth says it was masked", row)
        return
    if reward is None:
        _issue(issues, "missing_label", "reward blank but truth says it was revealed", row)
        return
    if row["kind"] == "submit":
        expected = float(truth["credited_reward_true"])
    else:
        expected = 0.0
        if truth["raw_reward"] is not None:
            expected = float(truth["raw_reward"])
    if math.isfinite(reward) and reward != expected:
        _issue(issues, "revealed_reward_mismatch", f"revealed {reward} != true {expected}", row)


def _check_episodes(rows: Sequence[Row], issues: list[ValidationIssue]) -> None:
    episodes: dict[tuple[str, str], list[Row]] = {}
    for row in rows:
        key = (row["run_id"], row["episode_id"])
        if key not in episodes:
            episodes[key] = []
        episodes[key].append(row)
    for key in sorted(episodes):
        members = sorted(episodes[key], key=_episode_order)
        _check_one_episode(members, issues)


def _episode_order(row: Row) -> tuple[int, int]:
    return (int(row["query_index"]), int(row["logical_clock"]))


def _check_one_episode(members: list[Row], issues: list[ValidationIssue]) -> None:
    first = members[0]
    contexts = set()
    for row in members:
        contexts.add((row["env_id"], row["question_id"]))
    if len(contexts) > 1:
        _issue(issues, "episode_mixed_context", f"episode spans {len(contexts)} (env, question) pairs", first)

    for position, row in enumerate(members):
        if int(row["query_index"]) != position:
            _issue(issues, "query_index_gap", f"query_index {row['query_index']} at position {position}", row)
            break

    for position in range(1, len(members)):
        previous = members[position - 1]["budget_remaining"]
        current_row = members[position]
        current = current_row["budget_remaining"]
        if previous is None or current is None:
            continue
        if current > previous:
            _issue(issues, "budget_not_monotone", f"budget rose from {previous} to {current}", current_row)
        elif current_row["kind"] == "submit" and current != previous - 1:
            _issue(issues, "budget_not_monotone", f"submit moved budget {previous} -> {current}", current_row)

    terminal_positions = []
    for position, row in enumerate(members):
        if row["terminal"] is True:
            terminal_positions.append(position)
        budget = row["budget_remaining"]
        if row["terminal"] is not None and budget is not None and row["terminal"] != (budget <= 0):
            _issue(issues, "terminal_inconsistent", f"terminal={row['terminal']} with budget {budget}", row)
    if len(terminal_positions) > 1:
        _issue(issues, "multiple_terminal", f"{len(terminal_positions)} terminal records", first)
    for position in terminal_positions:
        if position != len(members) - 1:
            _issue(issues, "terminal_not_last", f"terminal record at position {position} of {len(members)}", members[position])


def _check_leakage(rows: Sequence[Row], issues: list[ValidationIssue]) -> None:
    test_questions: dict[tuple[str, str], set[str]] = {}
    train_questions: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        scope = (row["run_id"], row.get("unit_id") or "")
        split = row["split"]
        if split == "test":
            if scope not in test_questions:
                test_questions[scope] = set()
            test_questions[scope].add(row["question_id"])
        elif split == "train" or split == "val":
            if scope not in train_questions:
                train_questions[scope] = set()
            train_questions[scope].add(row["question_id"])
    for scope in sorted(test_questions):
        overlap = test_questions[scope] & train_questions.get(scope, set())
        for question_id in sorted(overlap):
            issues.append(
                ValidationIssue(
                    check="test_question_in_training",
                    message=f"question {question_id} appears in test and train/val of run={scope[0]} unit={scope[1]}",
                )
            )
