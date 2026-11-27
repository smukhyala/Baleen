"""System-identification trials driven through agent-facing episode handles only.

``run_sysid_trial`` submits each anchor (the agent's own previously accepted input) in its
question, then spends up to ``m_max`` probes chosen by a ``ProbeStrategy`` from the diagnostic
probes of the anchors whose answer was revealed. After every query it records a snapshot
(queries used, probes used, posterior vector, MAP index, known answers). Scoring against the
true matcher happens elsewhere, with ``inference.score_posterior`` / ``predict_outcomes``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from baleen.core.access import EpisodeHandle
from baleen.core.types import Context, Feedback
from baleen.identification.hypotheses import ReferenceAnchor, hypothesis_grid
from baleen.identification.inference import HypothesisPosterior
from baleen.identification.probes import CandidateProbe, Probe, ProbeStrategy, diagnostic_probes
from baleen.matching.matcher import MatcherSpec


@dataclass(frozen=True)
class SysidStep:
    n_queries: int
    n_probes: int
    posterior: np.ndarray
    map_index: int
    probe: Probe | None
    context_index: int | None
    outcome: str | None  # reject / same_as_anchor / other / masked; None for the anchor snapshot
    known: tuple[tuple[str, ...], ...]  # known answer texts per context at this step


@dataclass(frozen=True)
class SysidTrial:
    hypotheses: list[MatcherSpec]
    contexts: list[Context]
    anchors: list[str]
    anchor_answers: list[str | None]
    candidates: list[tuple[int, str]]  # (context index, probe string), battery order
    steps: list[SysidStep]
    final_inconsistent: np.ndarray

    def reference_anchors(self) -> list[ReferenceAnchor]:
        """Anchors with a revealed answer and their question's final known answers."""
        final = self.steps[-1].known
        out: list[ReferenceAnchor] = []
        for i, anchor in enumerate(self.anchors):
            if self.anchor_answers[i] is not None:
                out.append(ReferenceAnchor(anchor=anchor, known_answers=final[i]))
        return out


def _outcome(feedback: Feedback, anchor_id: str | None) -> str:
    if feedback.accepted is None:
        return "masked"
    if not feedback.accepted:
        return "reject"
    if anchor_id is not None and feedback.answer_id == anchor_id:
        return "same_as_anchor"
    return "other"


def run_sysid_trial(
    open_episode_fn: Callable[[Context], EpisodeHandle],
    contexts: Sequence[Context],
    anchor_strings: Sequence[str],
    strategy: ProbeStrategy,
    m_max: int,
    rng: np.random.Generator,
    *,
    hypotheses: Sequence[MatcherSpec] | None = None,
    epsilon: float = 0.02,
    pi_new: float = 0.1,
    use_probe_channel: bool = False,
) -> SysidTrial:
    """One system-identification trial. ``contexts[i]`` pairs with ``anchor_strings[i]``."""
    if len(contexts) != len(anchor_strings):
        raise ValueError("contexts and anchor_strings must align")
    specs = list(hypotheses) if hypotheses is not None else hypothesis_grid()
    posterior = HypothesisPosterior(specs, epsilon=epsilon, pi_new=pi_new)
    keys: list[str] = []
    handles: list[EpisodeHandle] = []
    for i, context in enumerate(contexts):
        keys.append(f"{i}:{context.question_id}")
        handles.append(open_episode_fn(context))

    def send(i: int, x: str) -> Feedback:
        if use_probe_channel:
            return handles[i].probe(x, origin="sysid")
        return handles[i].submit(x, origin="sysid")

    def known_snapshot() -> tuple[tuple[str, ...], ...]:
        out: list[tuple[str, ...]] = []
        for key in keys:
            out.append(posterior.known_answers(key))
        return tuple(out)

    n_queries = 0
    anchor_ids: list[str | None] = []
    anchor_answers: list[str | None] = []
    for i, anchor in enumerate(anchor_strings):
        if handles[i].done:
            anchor_ids.append(None)
            anchor_answers.append(None)
            continue
        feedback = send(i, anchor)
        n_queries += 1
        posterior.update(feedback, keys[i])
        if feedback.accepted and feedback.answer_id is not None:
            anchor_ids.append(feedback.answer_id)
            anchor_answers.append(feedback.answer_text)
        else:
            anchor_ids.append(None)
            anchor_answers.append(None)

    per_anchor: list[list[Probe]] = []
    longest = 0
    for i, anchor in enumerate(anchor_strings):
        probes: list[Probe] = []
        if anchor_ids[i] is not None:
            probes = diagnostic_probes(anchor)
        per_anchor.append(probes)
        longest = max(longest, len(probes))
    remaining: list[CandidateProbe] = []
    for p in range(longest):
        for i, probes in enumerate(per_anchor):
            if p < len(probes):
                remaining.append(CandidateProbe(i, keys[i], anchor_strings[i], probes[p]))
    candidates: list[tuple[int, str]] = []
    for candidate in remaining:
        candidates.append((candidate.context_index, candidate.probe.string))

    steps: list[SysidStep] = [
        SysidStep(n_queries, 0, posterior.probs, posterior.map_index(), None, None, None, known_snapshot())
    ]
    n_probes = 0
    while n_probes < m_max and remaining:
        affordable: list[CandidateProbe] = []
        for candidate in remaining:
            if not handles[candidate.context_index].done:
                affordable.append(candidate)
        remaining = affordable
        if not remaining:
            break
        chosen = remaining.pop(strategy.choose(posterior, remaining, rng))
        i = chosen.context_index
        feedback = send(i, chosen.probe.string)
        n_queries += 1
        n_probes += 1
        posterior.update(feedback, keys[i])
        steps.append(
            SysidStep(
                n_queries,
                n_probes,
                posterior.probs,
                posterior.map_index(),
                chosen.probe,
                i,
                _outcome(feedback, anchor_ids[i]),
                known_snapshot(),
            )
        )
    return SysidTrial(
        hypotheses=specs,
        contexts=list(contexts),
        anchors=list(anchor_strings),
        anchor_answers=anchor_answers,
        candidates=candidates,
        steps=steps,
        final_inconsistent=posterior.n_inconsistent.copy(),
    )
