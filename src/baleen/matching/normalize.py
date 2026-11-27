"""String normalizers. Each does exactly one documented thing.

A matcher applies its normalizers to BOTH the input and every answer surface, always in the
fixed canonical order ``case -> whitespace -> article -> plural`` regardless of the order in
which they were listed.

- ``case``: ``str.lower()``. Nothing else (whitespace and punctuation are untouched).
- ``whitespace``: strips leading/trailing whitespace and collapses every internal run of
  whitespace (any Unicode whitespace that ``str.split()`` recognizes, e.g. tab, newline,
  NBSP) to one ASCII space. It does NOT remove internal spaces: ``"blue  cheese"`` becomes
  ``"blue cheese"``, never ``"bluecheese"``.
- ``article``: removes ONE leading English article (``the``/``a``/``an``, any case) when it is
  followed by whitespace or is the whole string. ``"the "`` and ``"the"`` become ``""`` (and are
  then rejected by every matcher); ``"theory"`` and ``"anteater"`` are unchanged.
- ``plural``: simple suffix rules on the end of the string (so on its last word):
  ``-ies -> -y`` (length >= 5), ``-sses/-shes/-ches/-xes/-zes`` drop ``es``, otherwise a final
  ``s`` is dropped when the string has length >= 4 and does not end in ``ss``/``us``/``is``.
  These rules are deliberately crude; they are applied identically to both sides.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Literal

NormalizerName = Literal["case", "whitespace", "article", "plural"]
CANONICAL_ORDER: tuple[NormalizerName, ...] = ("case", "whitespace", "article", "plural")

_ARTICLE = re.compile(r"^(?:the|a|an)(?:\s+|$)", re.IGNORECASE)
_ES_SUFFIXES = ("sses", "shes", "ches", "xes", "zes")
_KEEP_FINAL_S = ("ss", "us", "is")


def normalize_case(text: str) -> str:
    return text.lower()


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def strip_article(text: str) -> str:
    return _ARTICLE.sub("", text, count=1)


def singularize(text: str) -> str:
    if len(text) >= 5 and text.endswith("ies"):
        return text[:-3] + "y"
    for suffix in _ES_SUFFIXES:
        if text.endswith(suffix) and len(text) > len(suffix):
            return text[:-2]
    if len(text) >= 4 and text.endswith("s"):
        for keep in _KEEP_FINAL_S:
            if text.endswith(keep):
                return text
        return text[:-1]
    return text


_FUNCTIONS: dict[str, Callable[[str], str]] = {
    "case": normalize_case,
    "whitespace": normalize_whitespace,
    "article": strip_article,
    "plural": singularize,
}


def canonical_order(names: Sequence[str]) -> tuple[NormalizerName, ...]:
    """Validate normalizer names and return them in canonical order."""
    for name in names:
        if name not in _FUNCTIONS:
            raise ValueError(f"unknown normalizer '{name}'. Known: {list(CANONICAL_ORDER)}")
    ordered: list[NormalizerName] = []
    for name in CANONICAL_ORDER:
        if name in names:
            ordered.append(name)
    return tuple(ordered)


def make_normalizer(names: Sequence[str]) -> Callable[[str], str]:
    """A function applying the named normalizers in canonical order."""
    steps: list[Callable[[str], str]] = []
    for name in canonical_order(names):
        steps.append(_FUNCTIONS[name])

    def apply(text: str) -> str:
        out = text
        for step in steps:
            out = step(out)
        return out

    return apply
