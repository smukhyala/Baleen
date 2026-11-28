"""Build data/lexicons/oewn_categories.jsonl from Open English WordNet (one-time download).

Usage: ``.venv/bin/python scripts/build_lexicon.py [--version v1|v2]`` (or ``make lexicon``).

Downloads OEWN (CC-BY 4.0) with ``wn`` into ``data/external/wn`` (gitignored), applies the
deterministic category rule in ``baleen.environments.lexicon``, and writes:

- ``--version v1`` (default, session 1, unchanged):
  - ``data/lexicons/oewn_categories.jsonl``: one category per line
  - ``data/lexicons/oewn_categories.meta.json``: source and version, rule parameters, sha256
- ``--version v2`` (benchmark v2; never touches the v1 files):
  - ``data/lexicons/oewn_categories_v2.jsonl`` and ``oewn_categories_v2.meta.json`` (``V2_RULE``)
  - ``data/lexicons/v2_pools.json``: sorted ``dev`` and ``confirmatory`` id lists with sha256s
  - ``data/lexicons/v2_pools.manifest.json``: counts, hashes, the pool rule and seed

v2 pools are burned against the COMMITTED v1 file (read, never rebuilt). ``--check`` rebuilds
in memory and compares with the files on disk without writing anything.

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
    CategoryRule,
    LemmaGraph,
    ids_sha256,
    partition_pools,
    record_surfaces,
    records_to_jsonl,
    select_categories,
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
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--check", action="store_true", help="v2 only: rebuild in memory and compare, write nothing")
    args = parser.parse_args()
    if args.version == "v1":
        if args.check:
            parser.error("--check is implemented for v2 only")
        main()
    else:
        main_v2(args.check)


if __name__ == "__main__":
    cli()
