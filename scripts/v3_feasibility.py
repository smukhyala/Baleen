"""Benchmark v3 feasibility: how many fresh OEWN categories survive the v1/v2 burn?

Usage: ``PYTHONPATH=src .venv/bin/python scripts/v3_feasibility.py`` (needs ``data/external/wn``).

Writes ``data/lexicons/v3_feasibility.csv`` (one row per rule, plus v1/v2 reference rows) and
``data/lexicons/v3_feasibility_lexfiles.csv`` (long format: rule, lexfile, n, share).

The rules and the selection criterion below were written down (Agent A6, 2026-11-29) BEFORE any
candidate count was computed. They are not edited after seeing the counts.

**Scope.** This is lexicon data only. Nothing here builds an environment or computes a reward,
acceptance or matcher statistic, on any category.

**Burn sets (common to every rule).**

- ``B``: every normalized member surface (canonical or alias; lowercase, whitespace collapsed)
  of every category in the committed v1 and v2 lexicon files. v2 contains every v1 category,
  so this is "any v1 or v2 category, dev or confirmatory".
- ``Q``: every ``question_text`` of a v1 or v2 category.
- ``C``: every v1 or v2 category id.
- The sealed v2 confirmatory pool enters only as members of these sets. No string, id or
  per-category quantity derived from it is printed or written. The near-neighbour statistic
  (edit distance 1) is computed against v1 and v2-DEV surfaces only.

**Common construction (unchanged from v2 unless stated).**

- OEWN 2024 noun synsets, with v1/v2 lemma normalization (``[a-z ]``, length 3-20).
- v1/v2 member construction: the canonical is the most frequent lemma, other lemmas are
  aliases, and root lemmas are removed.
- At most 400 distinct closure lemmas.
- Greedy acceptance in (closure lemma count desc, synset id) order. Accepted categories have
  pairwise disjoint member surfaces.
- New in v3: a candidate whose question text is in ``Q`` is skipped. Non-hyponym categories get
  ids ``<synset>#part`` or ``<synset>#topic``, so no v3 id can equal an id in ``C``.

**Rule axes.**

- Relation (the edges whose closure defines the members):
  - ``hyponym``: hyponym + instance_hyponym, "Name a kind of <head>" (the v1/v2 relation).
  - ``meronym``: mero_part + mero_substance, "Name a part of <head>". mero_member is left out:
    in OEWN it mostly links a taxon to its genera/species or a group to its members.
  - ``topic``: has_domain_topic, restricted to noun targets, "Name a <head> term".
- Burn mode:
  - ``category``: a candidate with ANY member surface in ``B`` is excluded whole. This is how
    v2 treated v1.
  - ``member``: every member with any surface in ``B`` is dropped, and the floor then applies to
    the remaining members.
- Floor ``k``: minimum closure lemmas = minimum members = ``k``, for k in {12, 11, 10, 9, 8, 7, 6}.

**Named rows.**

- ``R0`` = hyponym/category/12, the v2 rule unchanged. Expected 0 by construction: v2's greedy
  pass accepted every candidate with >= 12 members that was disjoint from earlier acceptances,
  so every other such candidate shares a surface with v2.
- ``R1-k`` = hyponym/category/k for k = 11..6 (lower floor).
- ``R2-k`` = meronym/category/k and ``R2m-k`` = meronym/member/k.
- ``R3-k`` = hyponym/member/k (member-level pruning).
- ``R5-k`` = topic/category/k and ``R5m-k`` = topic/member/k.
- ``R4`` (nested): hyponym/category/6 candidates whose root lies inside the hyponym closure of a
  v1 or v2-DEV category. Expected 0 by construction: a nested closure's lemmas are surfaces or
  root lemmas of the enclosing category. It is computed against dev roots only, so no sealed id
  is used structurally; the same argument covers confirmatory roots.

**Reported per rule.**

- The category count.
- Member-count quantiles and total members.
- The KS distance of the member-count distribution vs ``v2_minus_v1``: the 379 v2 categories
  not in v1, the population the v2 confirmatory pool was stratified from. It is an aggregate
  over the whole lexicon file; the pools file is not used.
- The number of lexfiles and the total-variation distance of lexfile shares vs ``v2_minus_v1``.
- Difficulty proxies:
  - the median over categories of mean member zipf;
  - the mean share of zipf-0 members (unknown to wordfreq, so tied for the top reward);
  - the mean canonical length;
  - the multiword share;
  - surfaces per member.

**Selection criterion (pre-declared).**

1. A rule is feasible iff it yields >= 380 categories. Then a 0.6 confirmatory fraction (as in
   v2) gives >= 228 confirmatory and >= 152 dev categories.
2. Relation preference: hyponym (keeps the v2 question type) > meronym > topic. A less
   preferred relation is considered only if no rule of a more preferred relation is feasible.
3. Within that relation, choose the feasible rule with the smallest member-count KS distance
   to ``v2_minus_v1``. Ties go to category burn, then to the higher floor.
4. If no rule is feasible, choose the hyponym rule with the most categories (ties: the smaller
   KS distance) and report plainly that a v2-sized study is not feasible.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from typing import Any

import numpy as np
from build_lexicon import _burn_sets, _ensure_lexicon, _graph, _read_records, _relation_graph

from baleen.environments.lexicon import (
    DEFAULT_LEXICON_PATH,
    LEXICON_DIR,
    V2_LEXICON_PATH,
    V2_POOLS_PATH,
    CategoryRule,
    FreshRule,
    LemmaGraph,
    category_candidates,
    select_fresh_categories,
)

TABLE_PATH = LEXICON_DIR / "v3_feasibility.csv"
LEXFILE_PATH = LEXICON_DIR / "v3_feasibility_lexfiles.csv"
FLOORS: tuple[int, ...] = (12, 11, 10, 9, 8, 7, 6)
MAX_LEMMAS = 400
FEASIBLE_N = 380
RELATION_ORDER: tuple[str, ...] = ("hyponym", "meronym", "topic")
RELATIONS: dict[str, dict[str, Any]] = {
    "hyponym": {"edges": ("hyponym", "instance_hyponym"), "template": "Name a kind of {head}", "suffix": ""},
    "meronym": {"edges": ("mero_part", "mero_substance"), "template": "Name a part of {head}", "suffix": "#part"},
    "topic": {"edges": ("has_domain_topic",), "template": "Name a {head} term", "suffix": "#topic"},
}
COLUMNS: tuple[str, ...] = (
    "rule",
    "relation",
    "burn_mode",
    "floor",
    "n_categories",
    "feasible",
    "selected",
    "members_min",
    "members_p10",
    "members_p25",
    "members_median",
    "members_p75",
    "members_p90",
    "members_max",
    "members_mean",
    "members_total",
    "ks_members_vs_v2",
    "n_lexfiles",
    "tv_lexfile_vs_v2",
    "top_lexfile",
    "top_lexfile_share",
    "zipf_mean_median",
    "zipf0_share_mean",
    "canonical_len_mean",
    "multiword_share",
    "surfaces_per_member",
)


def rule_name(relation: str, mode: str, floor: int) -> str:
    if relation == "hyponym" and mode == "category":
        if floor == 12:
            return "R0"
        return f"R1-{floor}"
    if relation == "hyponym":
        return f"R3-{floor}"
    prefix = "R2" if relation == "meronym" else "R5"
    if mode == "member":
        return f"{prefix}m-{floor}"
    return f"{prefix}-{floor}"


def make_rule(floor: int) -> CategoryRule:
    return CategoryRule(min_lemmas=floor, max_lemmas=MAX_LEMMAS, max_categories=100_000, min_members=floor)


def make_fresh(relation: str, member_burn: bool) -> FreshRule:
    spec = RELATIONS[relation]
    return FreshRule(member_burn=member_burn, question_template=spec["template"], cid_suffix=spec["suffix"])


def member_counts(records: Sequence[dict[str, Any]]) -> np.ndarray:
    out = np.zeros(len(records), dtype=np.int64)
    for i, record in enumerate(records):
        out[i] = len(record["members"])
    return out


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic sup_x |F_a(x) - F_b(x)|."""
    sorted_a = np.sort(a)
    sorted_b = np.sort(b)
    support = np.union1d(sorted_a, sorted_b)
    cdf_a = np.searchsorted(sorted_a, support, side="right") / len(sorted_a)
    cdf_b = np.searchsorted(sorted_b, support, side="right") / len(sorted_b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def lexfile_counts(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        lexfile = record.get("lexfile", "")
        counts[lexfile] = counts.get(lexfile, 0) + 1
    out: dict[str, int] = {}
    for lexfile in sorted(counts):
        out[lexfile] = counts[lexfile]
    return out


def tv_distance(p: dict[str, int], q: dict[str, int]) -> float:
    n_p = sum(p.values())
    n_q = sum(q.values())
    total = 0.0
    for key in sorted(set(p) | set(q)):
        total += abs(p.get(key, 0) / n_p - q.get(key, 0) / n_q)
    return 0.5 * total


def _r(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def _count_order(item: tuple[str, int]) -> tuple[int, str]:
    return (-item[1], item[0])


def stats(records: Sequence[dict[str, Any]], reference: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Lexicon-only size and difficulty proxies (no matcher, reward or acceptance statistic)."""
    row: dict[str, Any] = {"n_categories": len(records)}
    if not records:
        return row
    counts = member_counts(records)
    for name, q in (("p10", 10), ("p25", 25), ("median", 50), ("p75", 75), ("p90", 90)):
        row[f"members_{name}"] = _r(np.percentile(counts, q), 2)
    row["members_min"] = int(counts.min())
    row["members_max"] = int(counts.max())
    row["members_mean"] = _r(counts.mean(), 2)
    row["members_total"] = int(counts.sum())
    row["ks_members_vs_v2"] = _r(ks_distance(counts, member_counts(reference)))
    by_lexfile = lexfile_counts(records)
    row["n_lexfiles"] = len(by_lexfile)
    row["tv_lexfile_vs_v2"] = _r(tv_distance(by_lexfile, lexfile_counts(reference)))
    top = sorted(by_lexfile.items(), key=_count_order)[0]
    row["top_lexfile"] = top[0]
    row["top_lexfile_share"] = _r(top[1] / len(records))
    zipf_means: list[float] = []
    zero_shares: list[float] = []
    lengths: list[int] = []
    n_multiword = 0
    n_members = 0
    n_surfaces = 0
    for record in records:
        zipfs: list[float] = []
        zeros = 0
        for member in record["members"]:
            zipfs.append(float(member["zipf"]))
            if float(member["zipf"]) == 0.0:
                zeros += 1
            lengths.append(len(member["canonical"]))
            if " " in member["canonical"]:
                n_multiword += 1
            n_members += 1
            n_surfaces += 1 + len(member["aliases"])
        zipf_means.append(float(np.mean(zipfs)))
        zero_shares.append(zeros / len(zipfs))
    row["zipf_mean_median"] = _r(np.median(zipf_means))
    row["zipf0_share_mean"] = _r(np.mean(zero_shares))
    row["canonical_len_mean"] = _r(np.mean(lengths), 2)
    row["multiword_share"] = _r(n_multiword / n_members)
    row["surfaces_per_member"] = _r(n_surfaces / n_members)
    return row


def _closure_ids(graph: LemmaGraph, root: str) -> set[str]:
    seen: set[str] = set()
    stack = list(graph.children.get(root, ()))
    while stack:
        node = stack.pop()
        if node in seen or node == root:
            continue
        seen.add(node)
        for child in graph.children.get(node, ()):
            stack.append(child)
    return seen


def nested_candidates(graph: LemmaGraph, candidates: Sequence[tuple[int, str, list[str]]]) -> list[tuple[int, str, list[str]]]:
    """R4: candidates rooted inside the hyponym closure of a v1 or v2-DEV category (dev roots only)."""
    dev_ids = json.loads(V2_POOLS_PATH.read_text(encoding="utf-8"))["dev"]
    inside: set[str] = set()
    for cid in dev_ids:
        for sid in _closure_ids(graph, cid):
            inside.add(sid)
    out: list[tuple[int, str, list[str]]] = []
    for candidate in candidates:
        if candidate[1] in inside:
            out.append(candidate)
    return out


def _csv(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        clean: dict[str, Any] = {}
        for column in columns:
            clean[column] = row.get(column, "")
        writer.writerow(clean)
    return buffer.getvalue()


def _feasible_order(row: dict[str, Any]) -> tuple[float, int, int]:
    return (float(row["ks_members_vs_v2"]), 0 if row["burn_mode"] == "category" else 1, -int(row["floor"]))


def _fallback_order(row: dict[str, Any]) -> tuple[int, float]:
    return (-int(row["n_categories"]), float(row.get("ks_members_vs_v2", 1.0)))


def choose(rows: Sequence[dict[str, Any]]) -> str:
    """Apply the pre-declared selection criterion (module docstring) to the rule rows."""
    for relation in RELATION_ORDER:
        feasible: list[dict[str, Any]] = []
        for row in rows:
            if row["relation"] == relation and row["n_categories"] >= FEASIBLE_N:
                feasible.append(row)
        if feasible:
            feasible.sort(key=_feasible_order)
            return feasible[0]["rule"]
    fallback: list[dict[str, Any]] = []
    for row in rows:
        if row["relation"] == "hyponym" and row["n_categories"] > 0:
            fallback.append(row)
    fallback.sort(key=_fallback_order)
    return fallback[0]["rule"]


def _lexfile_rows(name: str, records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for lexfile, n in lexfile_counts(records).items():
        out.append({"rule": name, "lexfile": lexfile, "n": n, "share": _r(n / len(records))})
    return out


def main() -> None:
    lexicon_id = _ensure_lexicon()
    burned, questions, _ = _burn_sets()
    v1 = _read_records(DEFAULT_LEXICON_PATH)
    v2 = _read_records(V2_LEXICON_PATH)
    v1_ids: set[str] = set()
    for record in v1:
        v1_ids.add(record["cid"])
    v2_minus_v1: list[dict[str, Any]] = []
    for record in v2:
        if record["cid"] not in v1_ids:
            v2_minus_v1.append(record)
    rows: list[dict[str, Any]] = []
    lexfile_rows: list[dict[str, Any]] = []
    for name, records in (("ref_v1", v1), ("ref_v2_all", v2), ("ref_v2_minus_v1", v2_minus_v1)):
        row = stats(records, v2_minus_v1)
        row.update({"rule": name, "relation": "reference"})
        rows.append(row)
        lexfile_rows.extend(_lexfile_rows(name, records))
    for relation in RELATION_ORDER:
        if relation == "hyponym":
            graph = _graph(lexicon_id)
        else:
            graph = _relation_graph(lexicon_id, RELATIONS[relation]["edges"])
        candidates = category_candidates(graph, make_rule(min(FLOORS)))
        for mode in ("category", "member"):
            fresh = make_fresh(relation, mode == "member")
            for floor in FLOORS:
                records = select_fresh_categories(graph, make_rule(floor), fresh, burned, questions, candidates=candidates)
                name = rule_name(relation, mode, floor)
                row = stats(records, v2_minus_v1)
                row.update({"rule": name, "relation": relation, "burn_mode": mode, "floor": floor})
                row["feasible"] = int(len(records) >= FEASIBLE_N)
                rows.append(row)
                if records:
                    lexfile_rows.extend(_lexfile_rows(name, records))
                print(f"{name:8s} {relation:8s} {mode:9s} floor {floor:2d}: {len(records)} categories", flush=True)
        if relation == "hyponym":
            nested = nested_candidates(graph, candidates)
            survivors = select_fresh_categories(graph, make_rule(6), make_fresh("hyponym", False), burned, questions, candidates=nested)
            row = stats(survivors, v2_minus_v1)
            row.update({"rule": "R4", "relation": "hyponym-nested", "burn_mode": "category", "floor": 6})
            row["feasible"] = int(len(survivors) >= FEASIBLE_N)
            rows.append(row)
            print(f"R4 nested: {len(nested)} floor-6 candidates inside v1/v2-dev closures; {len(survivors)} survive the burn", flush=True)
    candidates_rows: list[dict[str, Any]] = []
    for row in rows:
        if row["relation"] in RELATION_ORDER:
            candidates_rows.append(row)
    chosen = choose(candidates_rows)
    for row in rows:
        if row["relation"] != "reference":
            row["selected"] = int(row["rule"] == chosen)
    TABLE_PATH.write_text(_csv(rows, COLUMNS), encoding="utf-8")
    LEXFILE_PATH.write_text(_csv(lexfile_rows, ("rule", "lexfile", "n", "share")), encoding="utf-8")
    print(f"selected rule: {chosen}")
    print(f"wrote {TABLE_PATH} and {LEXFILE_PATH}")


if __name__ == "__main__":
    main()
