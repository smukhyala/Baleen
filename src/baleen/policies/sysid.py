"""``sysid_dedup``: system identification that changes decisions (H5).

Within one deployment run the hidden matcher is shared by every question, so a posterior over
the 54 matcher hypotheses (``identification.HypothesisPosterior``) accumulates evidence across
questions. Inside a question, once answers are known, it predicts whether a candidate string
would autocorrect to an ALREADY-CREDITED answer (``duplicate_probability``). Such a repeat
scores 0 and wastes budget, so this wrapper skips it.

**Wrapper, not a new ranking.** A base policy (any registered ``Policy``, default
``fixed_ranking``) proposes strings; the wrapper decides per proposal:

- ``duplicate_probability(s) <= dedup_threshold``: submit ``s``.
- otherwise skip it: ``s`` is *deferred* (kept, not discarded) and the base is asked again.
  Strings already submitted in this question are skipped and never resubmitted.
- after ``max_skips`` skips in one ``select``, or once the base stops (pool exhausted), submit
  the deferred string with the LOWEST current duplicate probability (recomputed now; ties go to
  the earliest deferred). Stop only when the base is exhausted AND nothing is deferred, so
  budget is never left unused while untried pool strings remain.

**Base lifecycle.** The base sees ``begin_run -> (begin_question -> select/observe ...)* ->
end_run`` with these guarantees:

- It observes feedback only for strings it proposed itself (submitted directly or after
  deferral). A deferred string's feedback arrives after later selects, which C's pool
  policies handle because ``observe`` keys on ``feedback.input_string``.
- A skipped proposal is a ``select`` with no ``observe``. ``PoolPolicy`` marks arms at select
  time precisely so that this is safe, and the arm posterior is not updated, which is correct
  because nothing was learned about that string.
- Probe submissions are never shown to the base.
- The base receives ``budget * (max_skips + 1)`` as its budget, an upper bound on the
  proposals it can be asked for, so only the wrapper's real budget binds. This relies on the
  documented budget-agnostic contract of ``policies.base.PoolPolicy``: which arm is chosen
  never depends on the budget. The wrapper tracks the real remaining budget from
  ``feedback.budget_remaining``.

So with ``dedup_threshold = 1.0`` (never exceeded, since a duplicate probability is at most
``(1 - eps)(1 - pi_new) + eps < 1``) and ``probes = 0`` the submissions equal the base's exactly.

**Probes** (``probes > 0``). These are ordinary submissions: they cost budget and can score.
They are spent at most once per run, in ONE question: the first question in which a submission
is accepted with a revealed answer id while budget remains. That first accepted submission is
the *anchor*. The next ``probes`` selects of that question submit diagnostic probes of the
anchor (``identification.probes.diagnostic_probes``), each chosen by the probe strategy
(``eig`` or ``random``, from ``PROBE_STRATEGIES``), skipping strings already submitted. Probing
ends when ``probes`` were spent, the candidates run out, or the question ends, and never
resumes in that run. If a question's anchor uses its last unit of budget, probing waits for
the next question's anchor. The ``random`` strategy draws from ``rng.spawn(1)``, so the base's
rng stream is untouched.

**Posterior.** ``begin_run`` creates a fresh ``HypothesisPosterior(hypothesis_grid())`` (with
the class's default epsilon / pi_new), and ``begin_question`` sets ``context_key =
context.question_id``. Every observed ``Feedback``, probes included, updates it. The policy
never reads the answer text itself: whole ``Feedback`` objects are handed to the posterior
(``identification/`` may read it; ``policies/`` may not, see ``tests/test_firewall.py``).

**Duplicate model** (``pi_new_mode``). ``"constant"`` (default) is the posterior's own constant
pi_new: under a hypothesis that maps ``s`` to a known answer, an unrevealed answer still catches
``s`` with probability 0.1. ``"distance"`` makes that probability grow with how much of the
hypothesis' threshold the match uses (``identification.inference.distance_pi_new``, params
``pi0`` and ``gamma``): exact repeats after normalization stay likely repeats, matches near the
threshold do not, because in large pools an unrevealed answer is often at least as close.

Run-level counters for analysis: ``n_probes``, ``n_skips``, ``n_fallbacks``, ``probe_question``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

import baleen.policies.ranking  # noqa: F401 - registers the default base "fixed_ranking"
from baleen.core.interfaces import Policy, RewardModel
from baleen.core.registry import POLICIES, PROBE_STRATEGIES
from baleen.core.types import Action, ComponentSpec, Context, Feedback, PoolEntry
from baleen.identification.hypotheses import hypothesis_grid
from baleen.identification.inference import (
    DISTANCE_GAMMA,
    DISTANCE_PI0,
    PI_NEW_MODES,
    HypothesisPosterior,
    distance_pi_new,
)
from baleen.identification.probes import CandidateProbe, ProbeStrategy, diagnostic_probes

DEFAULT_BASE: dict[str, Any] = {"name": "fixed_ranking", "params": {}}

Source = Literal["none", "base", "deferred", "probe", "passthrough"]
ProbeState = Literal["pending", "active", "done"]


@POLICIES.register("sysid_dedup")
class SysidDedupPolicy(Policy):
    """Wraps a base policy; skips predicted repeats; optionally spends diagnostic probes.

    Params (all YAML-able):

    - ``base`` (``None`` = ``{"name": "fixed_ranking", "params": {}}``): the wrapped policy,
      built with ``POLICIES.build(ComponentSpec(**base))``
    - ``dedup_threshold`` (0.5): skip a proposal whose duplicate probability exceeds this
    - ``max_skips`` (64): skips allowed per ``select`` before falling back
    - ``probes`` (0): diagnostic-probe submissions spent once per run
    - ``probe_strategy`` ("eig"): a ``PROBE_STRATEGIES`` name (``eig``, ``random``, ``battery``)
    - ``pi_new_mode`` ("constant"): how ``duplicate_probability`` models an unrevealed answer
      catching the string; ``"distance"`` makes it grow with the match's ``d / tau``
    - ``pi0``, ``gamma``: parameters of the ``"distance"`` mode (ignored by ``"constant"``)
    """

    name = "sysid_dedup"

    def __init__(
        self,
        base: dict[str, Any] | None = None,
        dedup_threshold: float = 0.5,
        max_skips: int = 64,
        probes: int = 0,
        probe_strategy: str = "eig",
        pi_new_mode: str = "constant",
        pi0: float = DISTANCE_PI0,
        gamma: float = DISTANCE_GAMMA,
    ) -> None:
        if dedup_threshold < 0.0 or dedup_threshold > 1.0:
            raise ValueError("dedup_threshold must be in [0, 1]")
        if pi_new_mode not in PI_NEW_MODES:
            raise ValueError(f"unknown pi_new_mode '{pi_new_mode}'. Known: {list(PI_NEW_MODES)}")
        distance_pi_new(0.0, pi0, gamma)  # validates pi0 and gamma
        if max_skips < 0:
            raise ValueError("max_skips must be non-negative")
        if probes < 0:
            raise ValueError("probes must be non-negative")
        spec_dict = DEFAULT_BASE if base is None else base
        self.base_spec = ComponentSpec(**spec_dict)
        self.base: Policy = POLICIES.build(self.base_spec)
        self.strategy: ProbeStrategy = PROBE_STRATEGIES.build(ComponentSpec(name=probe_strategy))
        self.dedup_threshold = float(dedup_threshold)
        self.max_skips = int(max_skips)
        self.probes = int(probes)
        self.probe_strategy = probe_strategy
        self.pi_new_mode = pi_new_mode
        self.pi0 = float(pi0)
        self.gamma = float(gamma)
        # run state
        self.posterior: HypothesisPosterior | None = None
        self.probe_rng: np.random.Generator | None = None
        self.probe_state: ProbeState = "done"
        self.probe_question: str | None = None
        self.n_probes = 0
        self.n_skips = 0
        self.n_fallbacks = 0
        # question state
        self.context_key: str | None = None
        self.remaining = 0
        self.anchor: str | None = None
        self._submitted: set[str] = set()
        self._deferred: list[str] = []
        self._probe_candidates: list[CandidateProbe] = []
        self._probes_left = 0
        self._last: Source = "none"

    # ------------------------------------------------------------------ lifecycle
    def begin_run(
        self,
        pool: Sequence[PoolEntry],
        model: RewardModel | None,
        rng: np.random.Generator,
    ) -> None:
        self.base.begin_run(pool, model, rng)
        self.posterior = HypothesisPosterior(hypothesis_grid())
        self.probe_rng = None
        self.probe_state = "done"
        if self.probes > 0:
            self.probe_rng = rng.spawn(1)[0]  # leaves the base's stream untouched
            self.probe_state = "pending"
        self.probe_question = None
        self.n_probes = 0
        self.n_skips = 0
        self.n_fallbacks = 0
        self.context_key = None

    def begin_question(self, context: Context, budget: int) -> None:
        if self.posterior is None:
            raise RuntimeError(f"{self.name}: begin_run() must be called first")
        self._close_probe_phase()
        self.context_key = context.question_id
        self.remaining = int(budget)
        self.anchor = None
        self._submitted = set()
        self._deferred = []
        self._probe_candidates = []
        self._probes_left = 0
        self._last = "none"
        self.base.begin_question(context, max(0, int(budget)) * (self.max_skips + 1))

    def select(self) -> Action:
        posterior = self._require_posterior()
        if self.remaining <= 0:
            return Action.stop()
        if self.probe_state == "active":
            probe = self._next_probe(posterior)
            if probe is not None:
                return probe
        skips = 0
        while True:
            action = self.base.select()
            if action.kind == "stop":
                break
            if action.kind != "submit" or action.string is None:
                self._last = "passthrough"
                return action
            proposal = action.string
            if proposal not in self._submitted:
                if self._duplicate_probability(posterior, proposal) <= self.dedup_threshold:
                    return self._submit(proposal, "base")
                self._deferred.append(proposal)
            skips += 1
            self.n_skips += 1
            if skips >= self.max_skips:
                break
        return self._fallback(posterior)

    def observe(self, feedback: Feedback) -> None:
        posterior = self._require_posterior()
        posterior.update(feedback, self._key())
        self.remaining = int(feedback.budget_remaining)
        source = self._last
        self._last = "none"
        if source == "base" or source == "deferred" or source == "passthrough":
            self.base.observe(feedback)
        if self.anchor is None and feedback.kind == "submit" and feedback.accepted is True:
            if feedback.answer_id is not None:
                self.anchor = feedback.input_string
                self._maybe_open_probe_phase()

    def end_question(self) -> None:
        self._close_probe_phase()
        self.base.end_question()

    def end_run(self) -> None:
        self.base.end_run()

    # ------------------------------------------------------------------ helpers
    def _duplicate_probability(self, posterior: HypothesisPosterior, string: str) -> float:
        if self.pi_new_mode == "constant":
            return posterior.duplicate_probability(string, self._key())
        return posterior.duplicate_probability(
            string, self._key(), self.pi_new_mode, self.pi0, self.gamma
        )

    def _submit(self, string: str, source: Source) -> Action:
        self._submitted.add(string)
        self._last = source
        return Action.submit(string)

    def _fallback(self, posterior: HypothesisPosterior) -> Action:
        """The least-likely-duplicate deferred string (ties: earliest), or stop if none."""
        if not self._deferred:
            return Action.stop()
        best = 0
        best_value = np.inf
        for i, string in enumerate(self._deferred):
            value = self._duplicate_probability(posterior, string)
            if value < best_value:
                best = i
                best_value = value
        chosen = self._deferred.pop(best)
        self.n_fallbacks += 1
        return self._submit(chosen, "deferred")

    def _maybe_open_probe_phase(self) -> None:
        if self.probe_state != "pending" or self.anchor is None or self.remaining <= 0:
            return
        key = self._key()
        candidates: list[CandidateProbe] = []
        for probe in diagnostic_probes(self.anchor):
            candidates.append(CandidateProbe(0, key, self.anchor, probe))
        self._probe_candidates = candidates
        self._probes_left = self.probes
        self.probe_state = "active"
        self.probe_question = key

    def _next_probe(self, posterior: HypothesisPosterior) -> Action | None:
        available: list[CandidateProbe] = []
        for candidate in self._probe_candidates:
            if candidate.probe.string not in self._submitted:
                available.append(candidate)
        if self._probes_left <= 0 or not available:
            self.probe_state = "done"
            return None
        rng = self.probe_rng
        if rng is None:
            raise RuntimeError(f"{self.name}: probe rng missing")
        chosen = available[self.strategy.choose(posterior, available, rng)]
        remaining: list[CandidateProbe] = []
        for candidate in self._probe_candidates:
            if candidate is not chosen:
                remaining.append(candidate)
        self._probe_candidates = remaining
        self._probes_left -= 1
        self.n_probes += 1
        if self._probes_left <= 0:
            self.probe_state = "done"
        return self._submit(chosen.probe.string, "probe")

    def _close_probe_phase(self) -> None:
        if self.probe_state == "active":
            self.probe_state = "done"

    def _key(self) -> str:
        if self.context_key is None:
            raise RuntimeError(f"{self.name}: begin_question() must be called first")
        return self.context_key

    def _require_posterior(self) -> HypothesisPosterior:
        if self.posterior is None:
            raise RuntimeError(f"{self.name}: begin_run() must be called first")
        return self.posterior
