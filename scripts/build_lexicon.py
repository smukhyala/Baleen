"""Build data/lexicons/oewn_categories.jsonl from Open English WordNet (one-time download).

Usage: ``.venv/bin/python scripts/build_lexicon.py [--version v1|v2|v3] [--check]`` (or ``make lexicon``).

Downloads OEWN (CC-BY 4.0) with ``wn`` into ``data/external/wn`` (gitignored), applies the
deterministic category rule in ``baleen.environments.lexicon``, and writes:

- ``--version v1`` (default, session 1, unchanged):
  - ``data/lexicons/oewn_categories.jsonl``: one category per line
  - ``data/lexicons/oewn_categories.meta.json``: source and version, rule parameters, sha256
- ``--version v2`` (benchmark v2; never touches the v1 files):
  - ``data/lexicons/oewn_categories_v2.jsonl`` and ``oewn_categories_v2.meta.json`` (``V2_RULE``)
  - ``data/lexicons/v2_pools.json``: sorted ``dev`` and ``confirmatory`` id lists with sha256s
  - ``data/lexicons/v2_pools.manifest.json``: counts, hashes, the pool rule and seed

- ``--version v3`` (benchmark v3; never touches the v1 or v2 files):
  - ``data/lexicons/oewn_categories_v3.jsonl`` and ``oewn_categories_v3.meta.json``
    (``V3_RULE`` + ``V3_FRESH``: rule R3-10 of ``scripts/v3_feasibility.py``)
  - ``data/lexicons/v3_pools.json`` and ``v3_pools.manifest.json`` (seed ``V3_POOL_SEED``)

v2 pools are burned against the COMMITTED v1 file (read, never rebuilt). v3 burns every
COMMITTED v1 and v2 category, using them as set membership only (``_burn_sets``). ``--check``
rebuilds in memory and compares with the files on disk without writing anything.

If the ``oewn:2024`` download fails, the newest available ``oewn`` version is used and recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import wn
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from baleen.environments.lexicon import (
    DEFAULT_LEXICON_PATH,
    REPO_ROOT,
    V2_CONFIRMATORY_FRACTION,
    V2_LEXICON_PATH,
    V2_POOL_SEED,
    V2_POOLS_MANIFEST_PATH,
    V2_POOLS_PATH,
    V2_RULE,
    V3_CONFIRMATORY_FRACTION,
    V3_FRESH,
    V3_LEXICON_PATH,
    V3_POOL_SEED,
    V3_POOLS_LABEL,
    V3_POOLS_MANIFEST_PATH,
    V3_POOLS_PATH,
    V3_RULE,
    CategoryRule,
    LemmaGraph,
    ids_sha256,
    partition_pools,
    record_surfaces,
    records_to_jsonl,
    select_categories,
    select_fresh_categories,
)
from baleen.matching.frequency import MULTIWORD_PENALTY

PREFERRED = "oewn:2024"
WN_DIR = REPO_ROOT / "data" / "external" / "wn"


def _ensure_lexicon() -> str:
    wn.config.data_directory = str(WN_DIR)
    for lexicon in wn.lexicons():
        if f"{lexicon.id}:{lexicon.version}" == PREFERRED:
            return PREFERRED
    try:
        wn.download(PREFERRED)
        return PREFERRED
    except Exception as error:  # noqa: BLE001 - fall back to any available oewn
        print(f"download of {PREFERRED} failed ({error}); trying newest oewn", file=sys.stderr)
    best: str | None = None
    for project in wn.projects():
        if project["id"] != "oewn":
            continue
        for available in project["versions"]:
            candidate = f"oewn:{available}"
            if best is None or available > best.split(":")[1]:
                best = candidate
    if best is None:
        raise RuntimeError("no oewn version available")
    wn.download(best)
    return best


def _graph(lexicon_id: str) -> LemmaGraph:
    wordnet = wn.Wordnet(lexicon_id)
    lemmas: dict[str, tuple[str, ...]] = {}
    children: dict[str, tuple[str, ...]] = {}
    lexfiles: dict[str, str] = {}
    for synset in wordnet.synsets(pos="n"):
        lemmas[synset.id] = tuple(synset.lemmas())
        kids: set[str] = set()
        for hyponym in synset.hyponyms():
            kids.add(hyponym.id)
        for instance in synset.get_related("instance_hyponym"):
            kids.add(instance.id)
        children[synset.id] = tuple(sorted(kids))
        lexfiles[synset.id] = synset.lexfile() or ""
    return LemmaGraph(lemmas=lemmas, children=children, lexfiles=lexfiles)


def _relation_graph(lexicon_id: str, relations: tuple[str, ...]) -> LemmaGraph:
    """Noun graph whose children are the NOUN targets of ``relations`` (``_graph`` is the v1/v2 one)."""
    wordnet = wn.Wordnet(lexicon_id)
    lemmas: dict[str, tuple[str, ...]] = {}
    children: dict[str, tuple[str, ...]] = {}
    lexfiles: dict[str, str] = {}
    for synset in wordnet.synsets(pos="n"):
        lemmas[synset.id] = tuple(synset.lemmas())
        kids: set[str] = set()
        for relation in relations:
            for target in synset.get_related(relation):
                if target.pos == "n":
                    kids.add(target.id)
        children[synset.id] = tuple(sorted(kids))
        lexfiles[synset.id] = synset.lexfile() or ""
    return LemmaGraph(lemmas=lemmas, children=children, lexfiles=lexfiles)


def main() -> None:
    lexicon_id = _ensure_lexicon()
    rule = CategoryRule()
    records = select_categories(_graph(lexicon_id), rule)
    text = records_to_jsonl(records)
    DEFAULT_LEXICON_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_LEXICON_PATH.write_text(text, encoding="utf-8")
    n_members = 0
    n_aliases = 0
    for record in records:
        n_members += len(record["members"])
        for member in record["members"]:
            n_aliases += len(member["aliases"])
    meta = {
        "source": lexicon_id,
        "source_license": "CC-BY-4.0",
        "wn_version": version("wn"),
        "wordfreq_version": version("wordfreq"),
        "frequency_license": "CC-BY-SA-4.0",
        "multiword_penalty": MULTIWORD_PENALTY,
        "rule": {
            "min_lemmas": rule.min_lemmas,
            "max_lemmas": rule.max_lemmas,
            "max_categories": rule.max_categories,
            "lemma_length": [rule.min_len, rule.max_len],
            "lemma_charset": "[a-z ]",
            "relations": ["hyponym", "instance_hyponym"],
            "selection": "closure lemma count desc, synset id; member surfaces disjoint",
        },
        "n_categories": len(records),
        "n_members": n_members,
        "n_aliases": n_aliases,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    meta_path = Path(str(DEFAULT_LEXICON_PATH).replace(".jsonl", ".meta.json"))
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{lexicon_id}: {len(records)} categories, {n_members} members, {n_aliases} aliases")
    print(f"wrote {DEFAULT_LEXICON_PATH} (sha256 {meta['sha256'][:16]}...)")


def _read_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def _burn_sets() -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Normalized member surfaces, question texts and ids of every v1 and v2 category.

    v3 uses these ONLY for set membership. They include the sealed v2 confirmatory pool, so
    nothing derived from them per category may be printed or written.
    """
    surfaces: set[str] = set()
    questions: set[str] = set()
    cids: set[str] = set()
    for path in (DEFAULT_LEXICON_PATH, V2_LEXICON_PATH):
        for record in _read_records(path):
            for surface in record_surfaces(record):
                surfaces.add(surface)
            questions.add(record["question_text"])
            cids.add(record["cid"])
    return frozenset(surfaces), frozenset(questions), frozenset(cids)


def _dump(body: dict[str, Any]) -> str:
    return json.dumps(body, indent=2, sort_keys=True) + "\n"


def _near_v1(confirmatory: list[dict[str, Any]], v1_surfaces: frozenset[str]) -> dict[str, int]:
    """Informational: confirmatory surfaces within Levenshtein distance 1 of a v1 surface."""
    reference = sorted(v1_surfaces)
    n_categories = 0
    n_surfaces = 0
    for record in confirmatory:
        queries = sorted(record_surfaces(record))
        matrix = process.cdist(queries, reference, scorer=Levenshtein.distance, score_cutoff=1, workers=1)
        hits = 0
        for row in matrix:
            if int(row.min()) <= 1:
                hits += 1
        n_surfaces += hits
        if hits:
            n_categories += 1
    return {"n_categories_with_edit1_neighbor": n_categories, "n_surfaces_within_edit1": n_surfaces}


def build_v2(lexicon_id: str, graph: LemmaGraph | None = None) -> dict[Path, str]:
    """Every v2 output file -> its exact text (nothing is written here)."""
    rule = V2_RULE
    if graph is None:
        graph = _graph(lexicon_id)
    records = select_categories(graph, rule)
    text = records_to_jsonl(records)
    n_members = 0
    n_aliases = 0
    for record in records:
        n_members += len(record["members"])
        for member in record["members"]:
            n_aliases += len(member["aliases"])
    lexicon_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    meta = {
        "version": "v2",
        "source": lexicon_id,
        "source_license": "CC-BY-4.0",
        "wn_version": version("wn"),
        "wordfreq_version": version("wordfreq"),
        "frequency_license": "CC-BY-SA-4.0",
        "multiword_penalty": MULTIWORD_PENALTY,
        "rule": {
            "min_lemmas": rule.min_lemmas,
            "max_lemmas": rule.max_lemmas,
            "min_members": rule.min_members,
            "max_categories": rule.max_categories,
            "lemma_length": [rule.min_len, rule.max_len],
            "lemma_charset": "[a-z ]",
            "relations": ["hyponym", "instance_hyponym"],
            "selection": "closure lemma count desc, synset id; min_members before disjointness; member surfaces disjoint",
        },
        "n_categories": len(records),
        "n_members": n_members,
        "n_aliases": n_aliases,
        "sha256": lexicon_sha,
    }
    v1_records = _read_records(DEFAULT_LEXICON_PATH)
    v1_surfaces: set[str] = set()
    for record in v1_records:
        for surface in record_surfaces(record):
            v1_surfaces.add(surface)
    burned_surfaces = frozenset(v1_surfaces)
    pools = partition_pools(records, burned_surfaces, seed=V2_POOL_SEED, confirmatory_fraction=V2_CONFIRMATORY_FRACTION)
    by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        by_id[record["cid"]] = record
    confirmatory_records: list[dict[str, Any]] = []
    for cid in pools["confirmatory"]:
        confirmatory_records.append(by_id[cid])
    pools_body = {
        "lexicon": V2_LEXICON_PATH.name,
        "lexicon_sha256": lexicon_sha,
        "dev": pools["dev"],
        "confirmatory": pools["confirmatory"],
        "dev_sha256": ids_sha256(pools["dev"]),
        "confirmatory_sha256": ids_sha256(pools["confirmatory"]),
    }
    v1_meta = json.loads(Path(str(DEFAULT_LEXICON_PATH).replace(".jsonl", ".meta.json")).read_text())
    member_counts: dict[str, list[int]] = {"dev": [], "confirmatory": []}
    for name in ("dev", "confirmatory"):
        for cid in pools[name]:
            member_counts[name].append(len(by_id[cid]["members"]))
    manifest = {
        "lexicon": V2_LEXICON_PATH.name,
        "lexicon_sha256": lexicon_sha,
        "v1_lexicon": DEFAULT_LEXICON_PATH.name,
        "v1_lexicon_sha256": hashlib.sha256(DEFAULT_LEXICON_PATH.read_bytes()).hexdigest(),
        "v1_meta_sha256": v1_meta["sha256"],
        "n_categories": len(records),
        "n_dev": len(pools["dev"]),
        "n_confirmatory": len(pools["confirmatory"]),
        "n_burned": len(pools["burned"]),
        "n_members_dev": sum(member_counts["dev"]),
        "n_members_confirmatory": sum(member_counts["confirmatory"]),
        "dev_sha256": pools_body["dev_sha256"],
        "confirmatory_sha256": pools_body["confirmatory_sha256"],
        "pools_file_sha256": hashlib.sha256(_dump(pools_body).encode("utf-8")).hexdigest(),
        "hash_rule": "sha256 of the sorted ids, each followed by a newline",
        "seed": V2_POOL_SEED,
        "confirmatory_fraction": V2_CONFIRMATORY_FRACTION,
        "rule": {
            "burned": "a v2 category sharing ANY normalized member surface (canonical or alias; lowercase, whitespace collapsed) with ANY v1 category; burned categories go to dev",
            "split": "eligible categories ordered by (lexfile, member count, seeded uniform key); seeded systematic sampling: position i is confirmatory iff floor((i+1)f + u) > floor(i f + u)",
            "rng": "baleen.core.seeding.make_rng(seed, 'v2_pools'): keys = rng.random(n_eligible), then u = rng.random()",
        },
        "confirmatory_near_v1": _near_v1(confirmatory_records, burned_surfaces),
    }
    meta_path = Path(str(V2_LEXICON_PATH).replace(".jsonl", ".meta.json"))
    return {
        V2_LEXICON_PATH: text,
        meta_path: _dump(meta),
        V2_POOLS_PATH: _dump(pools_body),
        V2_POOLS_MANIFEST_PATH: _dump(manifest),
    }


def _lexicon_meta(version_name: str, lexicon_id: str, rule: CategoryRule, records: list[dict[str, Any]], text: str) -> dict[str, Any]:
    n_members = 0
    n_aliases = 0
    for record in records:
        n_members += len(record["members"])
        for member in record["members"]:
            n_aliases += len(member["aliases"])
    return {
        "version": version_name,
        "source": lexicon_id,
        "source_license": "CC-BY-4.0",
        "wn_version": version("wn"),
        "wordfreq_version": version("wordfreq"),
        "frequency_license": "CC-BY-SA-4.0",
        "multiword_penalty": MULTIWORD_PENALTY,
        "rule": {
            "min_lemmas": rule.min_lemmas,
            "max_lemmas": rule.max_lemmas,
            "min_members": rule.min_members,
            "max_categories": rule.max_categories,
            "lemma_length": [rule.min_len, rule.max_len],
            "lemma_charset": "[a-z ]",
            "relations": ["hyponym", "instance_hyponym"],
        },
        "n_categories": len(records),
        "n_members": n_members,
        "n_aliases": n_aliases,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def build_v3(lexicon_id: str, graph: LemmaGraph | None = None) -> dict[Path, str]:
    """Every v3 output file -> its exact text (nothing is written here).

    The v1 and v2 lexicon files (v2 includes its sealed confirmatory pool) are read ONLY to
    build the burn sets of ``_burn_sets``. They are used as set membership, and only aggregate
    counts are written. The near-neighbour statistic uses v1 and v2-DEV surfaces only.
    """
    rule = V3_RULE
    if graph is None:
        graph = _graph(lexicon_id)
    burned, questions, burned_ids = _burn_sets()
    report: dict[str, int] = {}
    records = select_fresh_categories(graph, rule, V3_FRESH, burned, questions, report=report)
    n_surface_hits = 0
    n_id_hits = 0
    n_question_hits = 0
    for record in records:
        if record_surfaces(record) & burned:
            n_surface_hits += 1
        if record["cid"] in burned_ids:
            n_id_hits += 1
        if record["question_text"] in questions:
            n_question_hits += 1
    if n_surface_hits or n_id_hits or n_question_hits:
        raise SystemExit(f"v3 isolation check failed: {n_surface_hits} surface, {n_id_hits} id, {n_question_hits} question collisions")
    text = records_to_jsonl(records)
    meta = _lexicon_meta("v3", lexicon_id, rule, records, text)
    meta["rule"]["selection"] = (
        "closure lemma count desc, synset id; members sharing a surface with v1/v2 dropped, then "
        "min_members; question text not in v1/v2; member surfaces disjoint"
    )
    meta["rule"]["burn"] = (
        "member: every member sharing ANY normalized surface (canonical or alias) with ANY v1 or v2 "
        "category (dev or confirmatory) is dropped before min_members; a candidate whose question "
        "text equals a v1 or v2 question text is skipped"
    )
    meta["rule"]["feasibility_rule"] = "R3-10 (scripts/v3_feasibility.py, data/lexicons/v3_feasibility.csv)"
    lexicon_sha = meta["sha256"]
    pools = partition_pools(
        records, burned, seed=V3_POOL_SEED, confirmatory_fraction=V3_CONFIRMATORY_FRACTION, label=V3_POOLS_LABEL
    )
    if pools["burned"]:
        raise SystemExit("v3 categories must not touch the burn set")
    by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        by_id[record["cid"]] = record
    pools_body = {
        "lexicon": V3_LEXICON_PATH.name,
        "lexicon_sha256": lexicon_sha,
        "dev": pools["dev"],
        "confirmatory": pools["confirmatory"],
        "dev_sha256": ids_sha256(pools["dev"]),
        "confirmatory_sha256": ids_sha256(pools["confirmatory"]),
    }
    member_counts: dict[str, list[int]] = {"dev": [], "confirmatory": []}
    for name in ("dev", "confirmatory"):
        for cid in pools[name]:
            member_counts[name].append(len(by_id[cid]["members"]))
    confirmatory_records: list[dict[str, Any]] = []
    for cid in pools["confirmatory"]:
        confirmatory_records.append(by_id[cid])
    v1_surfaces: set[str] = set()
    for record in _read_records(DEFAULT_LEXICON_PATH):
        for surface in record_surfaces(record):
            v1_surfaces.add(surface)
    v2_dev = set(json.loads(V2_POOLS_PATH.read_text(encoding="utf-8"))["dev"])
    v1_v2dev_surfaces: set[str] = set(v1_surfaces)
    for record in _read_records(V2_LEXICON_PATH):
        if record["cid"] in v2_dev:
            for surface in record_surfaces(record):
                v1_v2dev_surfaces.add(surface)
    v1_meta = json.loads(Path(str(DEFAULT_LEXICON_PATH).replace(".jsonl", ".meta.json")).read_text())
    manifest = {
        "lexicon": V3_LEXICON_PATH.name,
        "lexicon_sha256": lexicon_sha,
        "v1_lexicon": DEFAULT_LEXICON_PATH.name,
        "v1_lexicon_sha256": hashlib.sha256(DEFAULT_LEXICON_PATH.read_bytes()).hexdigest(),
        "v1_meta_sha256": v1_meta["sha256"],
        "v2_lexicon": V2_LEXICON_PATH.name,
        "v2_lexicon_sha256": hashlib.sha256(V2_LEXICON_PATH.read_bytes()).hexdigest(),
        "v2_pools_file_sha256": hashlib.sha256(V2_POOLS_PATH.read_bytes()).hexdigest(),
        "n_categories": len(records),
        "n_dev": len(pools["dev"]),
        "n_confirmatory": len(pools["confirmatory"]),
        "n_burned": len(pools["burned"]),
        "n_members_dev": sum(member_counts["dev"]),
        "n_members_confirmatory": sum(member_counts["confirmatory"]),
        "dev_sha256": pools_body["dev_sha256"],
        "confirmatory_sha256": pools_body["confirmatory_sha256"],
        "pools_file_sha256": hashlib.sha256(_dump(pools_body).encode("utf-8")).hexdigest(),
        "hash_rule": "sha256 of the sorted ids, each followed by a newline",
        "seed": V3_POOL_SEED,
        "confirmatory_fraction": V3_CONFIRMATORY_FRACTION,
        "rule": {
            "burned": "none within v3: every v3 category is disjoint from every v1 and v2 category by construction (oewn_categories_v3.meta.json rule.burn), so all are eligible",
            "split": "eligible categories ordered by (lexfile, member count, seeded uniform key); seeded systematic sampling: position i is confirmatory iff floor((i+1)f + u) > floor(i f + u)",
            "rng": f"baleen.core.seeding.make_rng(seed, '{V3_POOLS_LABEL}'): keys = rng.random(n_eligible), then u = rng.random()",
        },
        "exclusion_check": {
            "disclosure": (
                "The committed v1 and v2 lexicon files, including the sealed v2 confirmatory pool, were "
                "read to form three sets: member surfaces, question texts and category ids. They were used "
                "only for set-membership exclusion, plus the aggregate counts below. No v2-confirmatory "
                "string, id or per-category quantity is written to any v3 file. No environment was built "
                "and no reward, acceptance or matcher statistic was computed on any v2 or v3 category."
            ),
            "n_burned_surfaces": len(burned),
            "n_burned_question_texts": len(questions),
            "n_burned_ids": len(burned_ids),
            "v3_categories_sharing_a_surface_with_v1_v2": n_surface_hits,
            "v3_ids_in_v1_v2": n_id_hits,
            "v3_question_texts_in_v1_v2": n_question_hits,
            "candidates_skipped_for_question_text": report["skipped_question"],
            "natural_members_of_v3_categories": report["natural_members"],
            "members_dropped_as_burned": report["dropped_members"],
            "v3_categories_with_dropped_members": report["pruned_categories"],
        },
        "confirmatory_near_v1": _near_v1(confirmatory_records, frozenset(v1_surfaces)),
        "confirmatory_near_v1_v2dev": _near_v1(confirmatory_records, frozenset(v1_v2dev_surfaces)),
    }
    meta_path = Path(str(V3_LEXICON_PATH).replace(".jsonl", ".meta.json"))
    return {
        V3_LEXICON_PATH: text,
        meta_path: _dump(meta),
        V3_POOLS_PATH: _dump(pools_body),
        V3_POOLS_MANIFEST_PATH: _dump(manifest),
    }


def _check_or_write(outputs: dict[Path, str], check: bool) -> None:
    if check:
        ok = True
        for path, text in outputs.items():
            same = path.exists() and path.read_text(encoding="utf-8") == text
            print(f"{'ok  ' if same else 'DIFF'} {path.name}")
            ok = ok and same
        if not ok:
            raise SystemExit(1)
        return
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path} (sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}...)")


def main_v3(check: bool) -> None:
    lexicon_id = _ensure_lexicon()
    outputs = build_v3(lexicon_id)
    _check_or_write(outputs, check)
    manifest = json.loads(outputs[V3_POOLS_MANIFEST_PATH])
    print(
        f"{lexicon_id}: v3 {manifest['n_categories']} categories; dev {manifest['n_dev']}, "
        f"confirmatory {manifest['n_confirmatory']}"
    )


def main_v2(check: bool) -> None:
    lexicon_id = _ensure_lexicon()
    outputs = build_v2(lexicon_id)
    if check:
        ok = True
        for path, text in outputs.items():
            same = path.exists() and path.read_text(encoding="utf-8") == text
            print(f"{'ok  ' if same else 'DIFF'} {path.name}")
            ok = ok and same
        if not ok:
            raise SystemExit(1)
        return
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path} (sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}...)")
    manifest = json.loads(outputs[V2_POOLS_MANIFEST_PATH])
    print(
        f"{lexicon_id}: v2 {manifest['n_categories']} categories; dev {manifest['n_dev']} "
        f"(burned {manifest['n_burned']}), confirmatory {manifest['n_confirmatory']}"
    )


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", choices=("v1", "v2", "v3"), default="v1")
    parser.add_argument("--check", action="store_true", help="v2/v3 only: rebuild in memory and compare, write nothing")
    args = parser.parse_args()
    if args.version == "v1":
        if args.check:
            parser.error("--check is implemented for v2 and v3 only")
        main()
    elif args.version == "v2":
        main_v2(args.check)
    else:
        main_v3(args.check)


if __name__ == "__main__":
    cli()
