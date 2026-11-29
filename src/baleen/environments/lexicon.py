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

**v2 rule** (benchmark v2, ``scripts/build_lexicon.py --version v2``; ``V2_RULE``): the same
steps with ``min_lemmas = 12``, a new ``min_members = 12`` (counted after member construction,
checked before disjointness, so a rejected candidate never blocks a later one) and no practical
category cap. Member-disjointness is unchanged. Because the candidate order is unchanged and
v1's categories all have >= 41 members, the 60 v1 categories are the first 60 accepted, and they
reappear in v2 with identical records.

**v2 pools** (``partition_pools``): every v2 category sharing a normalized member surface with
any v1 category is *burned* and goes to ``dev``. The remaining (eligible) categories are ordered
by (lexfile, member count, seeded uniform key) and split by seeded systematic sampling with
fraction ``V2_CONFIRMATORY_FRACTION``: position ``i`` is confirmatory iff
``floor((i + 1) f + u) > floor(i f + u)`` with a seeded offset ``u``. This stratifies the split
by lexfile and size. The rest go to ``dev``. ``load_category_pools`` re-checks the stored
hashes and the v2 lexicon hash on every load, so an edited pool file fails loudly.

**v3 rule** (benchmark v3, ``--version v3``; ``V3_RULE`` + ``V3_FRESH``; rule ``R3-10`` of
``scripts/v3_feasibility.py``, chosen there by a criterion fixed before any count). The v2
candidates and greedy order are kept, with ``min_lemmas = min_members = 10``, and EVERY v1 and v2
category is burned:

- Every member sharing any normalized surface with any v1 or v2 category is dropped before the
  floor applies (``select_fresh_categories`` with ``member_burn``).
- A candidate whose question text equals a v1 or v2 question text is skipped.

The v2 rule unchanged yields 0 fresh categories, and a whole-category burn needs a floor of 7
(member counts 7-11). So v3 categories are natural hyponym categories minus their burned members.
No v3 surface, id or question text appears in v1 or v2. The v3 pools use the v2 split with seed
``V3_POOL_SEED`` and rng label ``V3_POOLS_LABEL``. Nothing is burned within v3, so all v3
categories are eligible.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from baleen.core.seeding import make_rng
from baleen.matching.frequency import phrase_zipf

REPO_ROOT = Path(__file__).resolve().parents[3]
LEXICON_DIR = REPO_ROOT / "data" / "lexicons"
DEFAULT_LEXICON_PATH = LEXICON_DIR / "oewn_categories.jsonl"
V2_LEXICON_PATH = LEXICON_DIR / "oewn_categories_v2.jsonl"
V2_POOLS_PATH = LEXICON_DIR / "v2_pools.json"
V2_POOLS_MANIFEST_PATH = LEXICON_DIR / "v2_pools.manifest.json"
V3_LEXICON_PATH = LEXICON_DIR / "oewn_categories_v3.jsonl"
V3_POOLS_PATH = LEXICON_DIR / "v3_pools.json"
V3_POOLS_MANIFEST_PATH = LEXICON_DIR / "v3_pools.manifest.json"
LEXICON_PATHS: dict[str, Path] = {"v1": DEFAULT_LEXICON_PATH, "v2": V2_LEXICON_PATH, "v3": V3_LEXICON_PATH}
POOLS_PATHS: dict[str, Path] = {"v2": V2_POOLS_PATH, "v3": V3_POOLS_PATH}
POOL_NAMES: tuple[str, ...] = ("dev", "confirmatory")
V2_POOL_SEED = 271828
V2_CONFIRMATORY_FRACTION = 0.6
V3_POOL_SEED = 314159
V3_CONFIRMATORY_FRACTION = 0.6
V3_POOLS_LABEL = "v3_pools"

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
    """Parameters of the category rule. The defaults are the v1 rule (session 1).

    ``min_members`` (v2) rejects a candidate with fewer members after member construction,
    before the disjointness check, so a rejected candidate never blocks a later one. The
    default 1 only rejects empty candidates, which v1 already did.
    """

    min_lemmas: int = 40
    max_lemmas: int = 400
    max_categories: int = 60
    min_len: int = 3
    max_len: int = 20
    min_members: int = 1


V2_RULE = CategoryRule(min_lemmas=12, max_lemmas=400, max_categories=100_000, min_members=12)
V3_RULE = CategoryRule(min_lemmas=10, max_lemmas=400, max_categories=100_000, min_members=10)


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


def _valid_map(graph: LemmaGraph, rule: CategoryRule) -> dict[str, list[str]]:
    valid: dict[str, list[str]] = {}
    for sid in sorted(graph.lemmas):
        valid[sid] = _valid_lemmas(graph.lemmas[sid], rule)
    return valid


def _candidate_list(graph: LemmaGraph, rule: CategoryRule, valid: dict[str, list[str]]) -> list[tuple[int, str, list[str]]]:
    """Candidates ``(closure lemma count, synset id, closure)`` in the greedy order."""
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
    return candidates


def select_categories(
    graph: LemmaGraph,
    rule: CategoryRule | None = None,
    frequency: Callable[[str], float] = phrase_zipf,
) -> list[dict[str, Any]]:
    """Apply the deterministic category rule; returns JSON-ready category records."""
    if rule is None:
        rule = CategoryRule()
    valid = _valid_map(graph, rule)
    candidates = _candidate_list(graph, rule, valid)
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for n_lemmas, sid, closure in candidates:
        if len(selected) >= rule.max_categories:
            break
        members = _members(closure, valid[sid], valid, frequency)
        if len(members) < rule.min_members:
            continue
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


@dataclass(frozen=True)
class FreshRule:
    """How a fresh (v3) lexicon avoids earlier lexicons (see ``select_fresh_categories``).

    ``member_burn`` False excludes a candidate with any burned surface whole (the v2 treatment
    of v1). True drops each burned member and applies ``CategoryRule.min_members`` to the rest.
    ``question_template`` formats the root's head; ``cid_suffix`` namespaces non-hyponym ids.
    """

    member_burn: bool = False
    question_template: str = "Name a kind of {head}"
    cid_suffix: str = ""


V3_FRESH = FreshRule(member_burn=True)


def category_candidates(graph: LemmaGraph, rule: CategoryRule) -> list[tuple[int, str, list[str]]]:
    """The candidates of ``rule`` in greedy order: ``(closure lemma count, synset id, closure)``.

    A list computed for a lower ``min_lemmas`` can be passed to ``select_fresh_categories`` for
    a higher one (it re-applies ``min_lemmas``), so a floor sweep computes closures once.
    """
    return _candidate_list(graph, rule, _valid_map(graph, rule))


def _surfaces_normalized(members: Sequence[dict[str, Any]]) -> frozenset[str]:
    out: set[str] = set()
    for surface in _member_surfaces(members):
        out.add(_normalize_surface(surface))
    return frozenset(out)


def select_fresh_categories(
    graph: LemmaGraph,
    rule: CategoryRule,
    fresh: FreshRule,
    burned_surfaces: frozenset[str],
    burned_questions: frozenset[str],
    frequency: Callable[[str], float] = phrase_zipf,
    candidates: list[tuple[int, str, list[str]]] | None = None,
    report: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """The category rule with earlier lexicons burned (benchmark v3).

    The candidate set and greedy order are those of ``select_categories``. In addition, a
    candidate whose question text is in ``burned_questions`` is skipped, and no accepted member
    surface is in ``burned_surfaces``: a candidate touching them is skipped whole, or, with
    ``fresh.member_burn``, its burned members are dropped first. Accepted categories stay
    member-disjoint. ``candidates`` may pass a precomputed ``_candidate_list`` for ``rule``.

    ``report``, if given, receives AGGREGATE counts only: ``skipped_question`` (candidates),
    and over accepted categories ``natural_members``, ``dropped_members`` and
    ``pruned_categories``.
    """
    burned: set[str] = set()
    for surface in burned_surfaces:
        burned.add(_normalize_surface(surface))
    valid = _valid_map(graph, rule)
    if candidates is None:
        candidates = _candidate_list(graph, rule, valid)
    totals = {"skipped_question": 0, "natural_members": 0, "dropped_members": 0, "pruned_categories": 0}
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for n_lemmas, sid, closure in candidates:
        if len(selected) >= rule.max_categories:
            break
        if n_lemmas < rule.min_lemmas:
            continue
        head = _most_frequent(valid[sid], frequency)
        question = fresh.question_template.format(head=head)
        if question in burned_questions:
            totals["skipped_question"] += 1
            continue
        natural = _members(closure, valid[sid], valid, frequency)
        members = natural
        if fresh.member_burn:
            kept: list[dict[str, Any]] = []
            for member in natural:
                if not _surfaces_normalized([member]) & burned:
                    kept.append(member)
            members = kept
        if len(members) < rule.min_members:
            continue
        surfaces = _surfaces_normalized(members)
        if not surfaces or surfaces & used or surfaces & burned:
            continue
        totals["natural_members"] += len(natural)
        totals["dropped_members"] += len(natural) - len(members)
        if len(members) < len(natural):
            totals["pruned_categories"] += 1
        selected.append(
            {
                "cid": sid + fresh.cid_suffix,
                "head": head,
                "question_text": question,
                "lexfile": graph.lexfiles.get(sid, ""),
                "n_lemmas": n_lemmas,
                "members": members,
            }
        )
        for surface in surfaces:
            used.add(surface)
    if report is not None:
        for key, value in totals.items():
            report[key] = report.get(key, 0) + value
    return selected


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


# ---------------------------------------------------------------------------- v2 pools


def _normalize_surface(text: str) -> str:
    return " ".join(text.lower().split())


def record_surfaces(record: dict[str, Any]) -> frozenset[str]:
    """Normalized member surfaces (canonicals and aliases) of one category record."""
    out: set[str] = set()
    for surface in _member_surfaces(record["members"]):
        out.add(_normalize_surface(surface))
    return frozenset(out)


def ids_sha256(ids: Sequence[str]) -> str:
    """sha256 of sorted ids joined by newlines with a trailing newline (shell: ``sort | shasum``)."""
    lines: list[str] = []
    for cid in sorted(ids):
        lines.append(f"{cid}\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def partition_pools(
    records: Sequence[dict[str, Any]],
    burned_surfaces: frozenset[str],
    *,
    seed: int = V2_POOL_SEED,
    confirmatory_fraction: float = V2_CONFIRMATORY_FRACTION,
    label: str = "v2_pools",
) -> dict[str, list[str]]:
    """Split categories into ``dev`` and ``confirmatory`` (see the module docstring).

    Returns sorted id lists ``dev``, ``confirmatory`` and ``burned`` (burned ids are in dev).
    ``label`` names the rng stream, ``make_rng(seed, label)``; v3 uses ``"v3_pools"``.
    """
    if not 0.0 <= confirmatory_fraction <= 1.0:
        raise ValueError("confirmatory_fraction must be in [0, 1]")
    burned_norm: set[str] = set()
    for surface in burned_surfaces:
        burned_norm.add(_normalize_surface(surface))
    burned: list[str] = []
    eligible: list[dict[str, Any]] = []
    for record in sorted(records, key=_record_cid):
        if record_surfaces(record) & burned_norm:
            burned.append(record["cid"])
        else:
            eligible.append(record)
    rng = make_rng(seed, label)
    keys = rng.random(len(eligible))
    offset = float(rng.random())
    keyed: list[tuple[str, int, float, str]] = []
    for i, record in enumerate(eligible):
        keyed.append((record.get("lexfile", ""), len(record["members"]), float(keys[i]), record["cid"]))
    keyed.sort()
    dev: list[str] = list(burned)
    confirmatory: list[str] = []
    for i, entry in enumerate(keyed):
        if math.floor((i + 1) * confirmatory_fraction + offset) > math.floor(i * confirmatory_fraction + offset):
            confirmatory.append(entry[3])
        else:
            dev.append(entry[3])
    return {"dev": sorted(dev), "confirmatory": sorted(confirmatory), "burned": sorted(burned)}


def _record_cid(record: dict[str, Any]) -> str:
    return record["cid"]


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=4)
def _load_pools_cached(pools_path: str, lexicon_path: str) -> dict[str, frozenset[str]]:
    body = json.loads(Path(pools_path).read_text(encoding="utf-8"))
    lexicon_digest = file_sha256(lexicon_path)
    if body["lexicon_sha256"] != lexicon_digest:
        raise ValueError(f"{pools_path} was built for lexicon sha256 {body['lexicon_sha256'][:12]}, found {lexicon_digest[:12]}")
    lexicon = load_natural_lexicon(lexicon_path)
    out: dict[str, frozenset[str]] = {}
    for name in POOL_NAMES:
        ids = body[name]
        if list(ids) != sorted(ids):
            raise ValueError(f"pool '{name}' in {pools_path} is not sorted")
        if ids_sha256(ids) != body[f"{name}_sha256"]:
            raise ValueError(f"pool '{name}' in {pools_path} does not match its sha256 (sealed pool edited?)")
        for cid in ids:
            if cid not in lexicon.categories:
                raise ValueError(f"pool '{name}' lists {cid}, which is not in {lexicon_path}")
        out[name] = frozenset(ids)
    if out["dev"] & out["confirmatory"]:
        raise ValueError("dev and confirmatory pools overlap")
    return out


def pools_lexicon_path(pools_path: str | Path) -> Path:
    """The lexicon a sealed pools file names (its ``lexicon`` field, a file in ``LEXICON_DIR``).

    Files without the field resolve to the v2 lexicon, as before v3.
    """
    body = json.loads(Path(pools_path).read_text(encoding="utf-8"))
    name = body.get("lexicon")
    if not name:
        return V2_LEXICON_PATH
    return LEXICON_DIR / Path(str(name)).name


def load_category_pools(
    pools_path: str | Path = V2_POOLS_PATH, lexicon_path: str | Path | None = None
) -> dict[str, frozenset[str]]:
    """Sealed pools, ``{"dev": ids, "confirmatory": ids}``, verified against their hashes.

    ``lexicon_path`` defaults to the lexicon the pools file names (``pools_lexicon_path``), so
    ``v2_pools.json`` is checked against the v2 lexicon and ``v3_pools.json`` against v3.
    """
    if lexicon_path is None:
        lexicon_path = pools_lexicon_path(pools_path)
    return _load_pools_cached(str(Path(pools_path).resolve()), str(Path(lexicon_path).resolve()))


@lru_cache(maxsize=8)
def _pooled_cached(lexicon_path: str, pools_path: str, pool: str) -> Lexicon:
    full = load_natural_lexicon(lexicon_path)
    keep = load_category_pools(pools_path, lexicon_path)[pool]
    categories: dict[str, Category] = {}
    for cid, category in full.categories.items():
        if cid in keep:
            categories[cid] = category
    return Lexicon(categories=categories, source=f"{full.source}#{pool}", is_synthetic=False)


def load_pooled_lexicon(
    pool: str, lexicon_path: str | Path = V2_LEXICON_PATH, pools_path: str | Path = V2_POOLS_PATH
) -> Lexicon:
    """A lexicon (default v2) restricted to one sealed pool (``dev`` or ``confirmatory``)."""
    if pool not in POOL_NAMES:
        raise ValueError(f"unknown category pool '{pool}'; expected one of {POOL_NAMES}")
    return _pooled_cached(str(Path(lexicon_path).resolve()), str(Path(pools_path).resolve()), pool)
