"""Diagnostic probes and probe-selection strategies.

``diagnostic_probes(anchor)`` perturbs the agent's OWN accepted input string, one property at a
time. It is a function of the anchor string only and never sees answer text (spec
constraint 1). Battery order (also the order used by the ``battery`` strategy):

| property      | probes                                                              |
|---------------|---------------------------------------------------------------------|
| case          | UPPER, Title                                                         |
| plural        | append ``s``                                                         |
| article       | prepend ``the ``                                                     |
| whitespace    | pad (``"  x "``), insert a space in the middle                       |
| transposition | swap adjacent characters at start / middle / end                     |
| substitution  | rot13 the first / last letter; rot13 the last two letters            |
| deletion      | drop first / last character; drop the last 2 / 3 characters          |
| repeat        | double the middle character                                          |
| insertion     | prepend ``z``                                                         |
| length        | append ``z``, ``zq``, ``zqx``                                        |

Probes equal to the anchor, blank, or duplicated are skipped.

Strategies (registered in ``PROBE_STRATEGIES``): ``eig`` picks the candidate with maximal
expected information gain under the current posterior (ties: first in battery order),
``random`` picks uniformly with the trial rng, ``battery`` takes candidates in battery order.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from baleen.core.registry import PROBE_STRATEGIES

if TYPE_CHECKING:
    from baleen.identification.inference import HypothesisPosterior

PROPERTIES: tuple[str, ...] = (
    "case",
    "plural",
    "article",
    "whitespace",
    "transposition",
    "substitution",
    "deletion",
    "repeat",
    "insertion",
    "length",
)
_FILLER = "zqx"


@dataclass(frozen=True)
class Probe:
    string: str
    property: str
    detail: str


@dataclass(frozen=True)
class CandidateProbe:
    """A probe bound to the context (question) whose anchor it perturbs."""

    context_index: int
    context_key: str
    anchor: str
    probe: Probe


def _rot13(char: str) -> str:
    if "a" <= char <= "z":
        return chr((ord(char) - ord("a") + 13) % 26 + ord("a"))
    if "A" <= char <= "Z":
        return chr((ord(char) - ord("A") + 13) % 26 + ord("A"))
    return "z"


def _swap(text: str, i: int) -> str:
    return text[:i] + text[i + 1] + text[i] + text[i + 2 :]


def _raw_probes(anchor: str) -> list[tuple[str, str, str]]:
    n = len(anchor)
    mid = n // 2
    out: list[tuple[str, str, str]] = []
    out.append((anchor.upper(), "case", "upper"))
    out.append((anchor[:1].upper() + anchor[1:], "case", "title"))
    out.append((anchor + "s", "plural", "append_s"))
    out.append(("the " + anchor, "article", "prepend_the"))
    out.append(("  " + anchor + " ", "whitespace", "pad"))
    if n >= 2:
        out.append((anchor[:mid] + " " + anchor[mid:], "whitespace", "insert_space_middle"))
        out.append((_swap(anchor, 0), "transposition", "start"))
    if n >= 3:
        out.append((_swap(anchor, mid - 1), "transposition", "middle"))
    if n >= 2:
        out.append((_swap(anchor, n - 2), "transposition", "end"))
    if n >= 1:
        out.append((_rot13(anchor[0]) + anchor[1:], "substitution", "start"))
        out.append((anchor[:-1] + _rot13(anchor[-1]), "substitution", "end"))
    if n >= 3:
        out.append((anchor[:-2] + _rot13(anchor[-2]) + _rot13(anchor[-1]), "substitution", "end_x2"))
    if n >= 2:
        out.append((anchor[1:], "deletion", "start"))
        out.append((anchor[:-1], "deletion", "end"))
    if n >= 4:
        out.append((anchor[:-2], "deletion", "end_x2"))
    if n >= 5:
        out.append((anchor[:-3], "deletion", "end_x3"))
    if n >= 1:
        out.append((anchor[:mid] + anchor[mid] + anchor[mid:], "repeat", "middle"))
    out.append((_FILLER[0] + anchor, "insertion", "start"))
    for k in range(1, len(_FILLER) + 1):
        out.append((anchor + _FILLER[:k], "length", f"plus_{k}"))
    return out


def diagnostic_probes(anchor: str) -> list[Probe]:
    """One-property perturbations of ``anchor`` (the agent's own accepted input) in battery order."""
    seen: set[str] = {anchor}
    probes: list[Probe] = []
    for string, prop, detail in _raw_probes(anchor):
        if string in seen or string.strip() == "":
            continue
        seen.add(string)
        probes.append(Probe(string=string, property=prop, detail=detail))
    return probes


class ProbeStrategy(ABC):
    """Chooses the next probe among the remaining candidates."""

    name: str = "strategy"

    @abstractmethod
    def choose(
        self,
        posterior: HypothesisPosterior,
        candidates: Sequence[CandidateProbe],
        rng: np.random.Generator,
    ) -> int:
        """Index into ``candidates``."""


@PROBE_STRATEGIES.register("eig")
class EigStrategy(ProbeStrategy):
    name = "eig"

    def choose(
        self,
        posterior: HypothesisPosterior,
        candidates: Sequence[CandidateProbe],
        rng: np.random.Generator,
    ) -> int:
        best = 0
        best_value = -np.inf
        for i, candidate in enumerate(candidates):
            value = posterior.eig(candidate.probe.string, candidate.context_key)
            if value > best_value + 1e-12:
                best = i
                best_value = value
        return best


@PROBE_STRATEGIES.register("random")
class RandomStrategy(ProbeStrategy):
    name = "random"

    def choose(
        self,
        posterior: HypothesisPosterior,
        candidates: Sequence[CandidateProbe],
        rng: np.random.Generator,
    ) -> int:
        return int(rng.integers(0, len(candidates)))


@PROBE_STRATEGIES.register("battery")
class BatteryStrategy(ProbeStrategy):
    name = "battery"

    def choose(
        self,
        posterior: HypothesisPosterior,
        candidates: Sequence[CandidateProbe],
        rng: np.random.Generator,
    ) -> int:
        return 0
