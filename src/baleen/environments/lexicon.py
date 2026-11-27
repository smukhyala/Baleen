"""Lexicons: the natural OEWN category lexicon and the shared data model.

**Deterministic category rule** (applied by ``scripts/build_lexicon.py`` to Open English
WordNet noun synsets; implemented here so it can be tested on toy graphs):

1. Lemma normalization: lowercase, ``_`` -> space, collapse whitespace; keep only lemmas that
   fully match ``[a-z ]+`` with length 3-20 (others, e.g. non-ASCII or hyphenated, are dropped).
2. A synset is a candidate when the closure of its hyponyms and instance hyponyms (excluding
   itself) has 40-400 distinct normalized lemmas, and it has a valid lemma of its own.
3. Each closure synset with a valid lemma is one member. Its canonical is the most frequent
   lemma (``phrase_zipf``, ties by WordNet lemma order); its other lemmas are natural aliases.
   Within a category, members are processed in synset-id order: a member whose canonical is
   already a canonical is dropped; aliases equal to any canonical, to an earlier alias, or to a
   lemma of the root are removed; a member whose canonical is a root lemma is dropped.
4. Greedy selection over candidates sorted by (closure lemma count descending, synset id):
   accept a candidate whose member surfaces are disjoint from every accepted category, up to
   60 categories. Disjointness implies the plan's pairwise Jaccard < 0.3 and makes every
   category its own connected component, so component-based splits are not degenerate.
   (Jaccard < 0.3 alone left 57 of 60 categories in one connected component.)
5. ``question_text = "Name a kind of <head>"`` with head the root's most frequent valid lemma.
6. Member ``zipf`` comes from ``baleen.matching.frequency.phrase_zipf`` (wordfreq, CC-BY-SA 4.0).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from baleen.matching.frequency import phrase_zipf

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LEXICON_PATH = REPO_ROOT / "data" / "lexicons" / "oewn_categories.jsonl"

_VALID_LEMMA = re.compile(r"[a-z ]+")
_ZIPF_DIGITS = 4


@dataclass(frozen=True)
class Member:
    canonical: str
    aliases: tuple[str, ...]
    zipf: float

    def surfaces(self) -> tuple[str, ...]:
        return (self.canonical, *self.aliases)


@dataclass(frozen=True)
class Category:
    cid: str
    question_text: str
    members: tuple[Member, ...]


@dataclass(frozen=True)
class Lexicon:
    """Categories plus provenance. ``hidden`` holds generator internals (never observations)."""

    categories: dict[str, Category]
    source: str
    is_synthetic: bool
    hidden: dict[str, Any] = field(default_factory=dict)

    def surfaces(self, cid: str) -> frozenset[str]:
        out: set[str] = set()
        for member in self.categories[cid].members:
            for surface in member.surfaces():
                out.add(surface)
        return frozenset(out)


@dataclass(frozen=True)
class CategoryRule:
    min_lemmas: int = 40
    max_lemmas: int = 400
    max_categories: int = 60
    min_len: int = 3
    max_len: int = 20


@dataclass(frozen=True)
class LemmaGraph:
    """A noun hierarchy: synset id -> raw lemmas, synset id -> hyponym + instance-hyponym ids."""

    lemmas: dict[str, tuple[str, ...]]
    children: dict[str, tuple[str, ...]]
    lexfiles: dict[str, str]


def normalize_lemma(raw: str, min_len: int = 3, max_len: int = 20) -> str | None:
    text = " ".join(raw.lower().replace("_", " ").split())
    if not _VALID_LEMMA.fullmatch(text):
        return None
    if len(text) < min_len or len(text) > max_len:
        return None
    return text


def jaccard(a: frozenset[str] | set[str], b: frozenset[str] | set[str]) -> float:
    union = len(a | b)
    if union == 0:
        return 0.0
    return len(a & b) / union


def _valid_lemmas(raw_lemmas: Sequence[str], rule: CategoryRule) -> list[str]:
    out: list[str] = []
    for raw in raw_lemmas:
        lemma = normalize_lemma(raw, rule.min_len, rule.max_len)
        if lemma is not None and lemma not in out:
            out.append(lemma)
    return out


def _most_frequent(lemmas: Sequence[str], frequency: Callable[[str], float]) -> str:
    best = lemmas[0]
    best_value = frequency(best)
    for lemma in lemmas[1:]:
        value = frequency(lemma)
        if value > best_value:
            best = lemma
            best_value = value
    return best


def _closure(graph: LemmaGraph, root: str, valid: dict[str, list[str]], cap: int) -> tuple[list[str], int] | None:
    """Closure synset ids (sorted) and distinct lemma count, or None when it exceeds ``cap``."""
    seen: set[str] = set()
    lemmas: set[str] = set()
    stack = list(graph.children.get(root, ()))
    while stack:
        node = stack.pop()
        if node in seen or node == root:
            continue
        seen.add(node)
        for lemma in valid.get(node, ()):
            lemmas.add(lemma)
        if len(lemmas) > cap:
            return None
        for child in graph.children.get(node, ()):
            stack.append(child)
    return sorted(seen), len(lemmas)


def _members(
    closure: Sequence[str],
    root_lemmas: Sequence[str],
    valid: dict[str, list[str]],
    frequency: Callable[[str], float],
) -> list[dict[str, Any]]:
    root_set = set(root_lemmas)
    canonicals: dict[str, str] = {}
    order: list[tuple[str, str, list[str]]] = []
    for sid in closure:
        lemmas = valid.get(sid, [])
        if not lemmas:
            continue
        canonical = _most_frequent(lemmas, frequency)
        if canonical in canonicals or canonical in root_set:
            continue
        canonicals[canonical] = sid
        order.append((sid, canonical, lemmas))
    used_aliases: set[str] = set()
    members: list[dict[str, Any]] = []
    for sid, canonical, lemmas in order:
        aliases: list[str] = []
        for lemma in lemmas:
            if lemma == canonical or lemma in canonicals or lemma in used_aliases or lemma in root_set:
                continue
            aliases.append(lemma)
            used_aliases.add(lemma)
        members.append(
            {
                "synset": sid,
                "canonical": canonical,
                "aliases": aliases,
                "zipf": round(frequency(canonical), _ZIPF_DIGITS),
            }
        )
    return members


def _member_surfaces(members: Sequence[dict[str, Any]]) -> frozenset[str]:
    out: set[str] = set()
    for member in members:
        out.add(member["canonical"])
        for alias in member["aliases"]:
            out.add(alias)
    return frozenset(out)


def select_categories(
    graph: LemmaGraph,
    rule: CategoryRule | None = None,
    frequency: Callable[[str], float] = phrase_zipf,
) -> list[dict[str, Any]]:
    """Apply the deterministic category rule; returns JSON-ready category records."""
    if rule is None:
        rule = CategoryRule()
    valid: dict[str, list[str]] = {}
    for sid in sorted(graph.lemmas):
        valid[sid] = _valid_lemmas(graph.lemmas[sid], rule)
    candidates: list[tuple[int, str, list[str]]] = []
    for sid in sorted(graph.lemmas):
        if not valid[sid] or not graph.children.get(sid):
            continue
        result = _closure(graph, sid, valid, rule.max_lemmas)
        if result is None:
            continue
        closure, n_lemmas = result
        if n_lemmas < rule.min_lemmas:
            continue
        candidates.append((n_lemmas, sid, closure))
    candidates.sort(key=_candidate_order)
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for n_lemmas, sid, closure in candidates:
        if len(selected) >= rule.max_categories:
            break
        members = _members(closure, valid[sid], valid, frequency)
        surfaces = _member_surfaces(members)
        if not surfaces or surfaces & used:
            continue
        head = _most_frequent(valid[sid], frequency)
        selected.append(
            {
                "cid": sid,
                "head": head,
                "question_text": f"Name a kind of {head}",
                "lexfile": graph.lexfiles.get(sid, ""),
                "n_lemmas": n_lemmas,
                "members": members,
            }
        )
        for surface in surfaces:
            used.add(surface)
    return selected


def _candidate_order(candidate: tuple[int, str, list[str]]) -> tuple[int, str]:
    return (-candidate[0], candidate[1])


def records_to_jsonl(records: Sequence[dict[str, Any]]) -> str:
    lines: list[str] = []
    for record in records:
        lines.append(json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
    return "\n".join(lines) + "\n"


def lexicon_from_records(records: Sequence[dict[str, Any]], source: str) -> Lexicon:
    categories: dict[str, Category] = {}
    for record in records:
        members: list[Member] = []
        for member in record["members"]:
            members.append(
                Member(
                    canonical=member["canonical"],
                    aliases=tuple(member["aliases"]),
                    zipf=float(member["zipf"]),
                )
            )
        categories[record["cid"]] = Category(
            cid=record["cid"],
            question_text=record["question_text"],
            members=tuple(members),
        )
    return Lexicon(categories=categories, source=source, is_synthetic=False)


@lru_cache(maxsize=8)
def _load_cached(path: str) -> Lexicon:
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return lexicon_from_records(records, source=f"file:{Path(path).name}")


def load_natural_lexicon(path: str | Path = DEFAULT_LEXICON_PATH) -> Lexicon:
    """Load (and cache per path) a category JSONL produced by ``scripts/build_lexicon.py``."""
    return _load_cached(str(Path(path).resolve()))
