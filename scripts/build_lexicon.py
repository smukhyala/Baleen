"""Build data/lexicons/oewn_categories.jsonl from Open English WordNet (one-time download).

Usage: ``.venv/bin/python scripts/build_lexicon.py`` (or ``make lexicon``).

Downloads OEWN (CC-BY 4.0) with ``wn`` into ``data/external/wn`` (gitignored), applies the
deterministic category rule in ``baleen.environments.lexicon``, and writes:

- ``data/lexicons/oewn_categories.jsonl``: one category per line
- ``data/lexicons/oewn_categories.meta.json``: source and version, rule parameters, sha256

If the ``oewn:2024`` download fails, the newest available ``oewn`` version is used and recorded.
"""

from __future__ import annotations

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import wn

from baleen.environments.lexicon import (
    DEFAULT_LEXICON_PATH,
    REPO_ROOT,
    CategoryRule,
    LemmaGraph,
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


if __name__ == "__main__":
    main()
