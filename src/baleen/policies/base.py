"""Shared bookkeeping for every pool policy.

Behavior common to all registered policies:

- The pool is deduplicated by string at ``begin_run`` (the first entry of a string wins), so
  arms are distinct strings in pool order (best-first by ``selection_score``).
- A string is never resubmitted within a question: an arm is marked at ``select`` time, so
  exclusion holds even if the runner skips ``observe``.
- ``select`` returns ``Action.stop()`` once every arm was submitted in the current question
  (K larger than the pool) or once ``budget`` selections were made (including K = 0).
- **Budget-agnostic.** Which arm is chosen never depends on ``budget`` or on how much of it
  remains; the budget only decides when to stop. So the first k submissions under budget
  K >= k are exactly the submissions under budget k (prefix curves are valid).
- All randomness comes from the rng given to ``begin_run``; a policy is deterministic given it.
- ``begin_run`` resets all run state, so one policy object can drive several runs.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence

import numpy as np

from baleen.core.interfaces import Policy, RewardModel
from baleen.core.types import Action, Context, Feedback, PoolEntry


class ArmSet:
    """Distinct pool strings in pool order, with per-question availability."""

    def __init__(self, pool: Sequence[PoolEntry]) -> None:
        self.strings: list[str] = []
        self.entries: list[PoolEntry] = []
        self.index: dict[str, int] = {}
        for entry in pool:
            s = entry.candidate.string
            if s in self.index:
                continue
            self.index[s] = len(self.strings)
            self.strings.append(s)
            self.entries.append(entry)
        self.available = np.ones(len(self.strings), dtype=bool)

    def __len__(self) -> int:
        return len(self.strings)

    def reset(self) -> None:
        self.available[:] = True

    def mark(self, arm: int) -> None:
        self.available[arm] = False

    def available_indices(self) -> np.ndarray:
        return np.flatnonzero(self.available)


def best_available(scores: np.ndarray, available: np.ndarray) -> int:
    """Index of the highest finite score among available arms; ties go to pool order."""
    usable = available & np.isfinite(scores)
    if not usable.any():
        return int(np.flatnonzero(available)[0])
    masked = np.where(usable, scores, -np.inf)
    return int(np.argmax(masked))


class PoolPolicy(Policy):
    """Exclusion, exhaustion and budget handling; subclasses implement ``_choose``."""

    name = "pool"

    def __init__(self) -> None:
        self.arms: ArmSet | None = None
        self.model: RewardModel | None = None
        self.rng: np.random.Generator | None = None
        self.context: Context | None = None
        self.budget = 0
        self.n_selected = 0

    def begin_run(
        self,
        pool: Sequence[PoolEntry],
        model: RewardModel | None,
        rng: np.random.Generator,
    ) -> None:
        self.arms = ArmSet(pool)
        self.model = model
        self.rng = rng
        self.context = None
        self.budget = 0
        self.n_selected = 0

    def begin_question(self, context: Context, budget: int) -> None:
        arms = self._require_arms()
        arms.reset()
        self.context = context
        self.budget = int(budget)
        self.n_selected = 0

    def select(self) -> Action:
        arms = self._require_arms()
        if self.n_selected >= self.budget or not arms.available.any():
            return Action.stop()
        arm = self._choose()
        arms.mark(arm)
        self.n_selected += 1
        return Action.submit(arms.strings[arm])

    def observe(self, feedback: Feedback) -> None:  # noqa: B027 - non-adaptive default
        """Non-adaptive policies ignore feedback."""

    @abstractmethod
    def _choose(self) -> int:
        """Pick an available arm index (at least one arm is available)."""

    def _require_arms(self) -> ArmSet:
        if self.arms is None:
            raise RuntimeError(f"{self.name}: begin_run() must be called first")
        return self.arms

    def _require_rng(self) -> np.random.Generator:
        if self.rng is None:
            raise RuntimeError(f"{self.name}: begin_run() must be called first")
        return self.rng
