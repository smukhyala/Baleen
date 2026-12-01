"""Krillion archive environments: real prompts and real answer lists, hypothesized matcher.

**Source.** The third-party archive at krilliongame.com stores krillion.io's public daily reveal
data: prompt text, accepted answer text, tier and score. ``scripts/fetch_krillion_archive.py``
downloads it into ``data/external/krillion_archive/``, which is gitignored and never
redistributed. ``scripts/build_krillion_lexicon.py`` builds the lexicon JSONL there, and records
its sha256 in the committed ``data/lexicons/krillion_archive_v1.manifest.json``. The default
lexicon is checked against that manifest on every load, so a changed download fails loudly.

**What is real and what is a hypothesis.**

- *Real* (as far as the archive is faithful): the prompt texts, the answers of each prompt, their
  tiers and scores, and the dates.
- *Hypothesis*: the matcher (as in every family), the answer normalization below, and the
  collision prior. The prior is wordfreq ``phrase_zipf``, as in the natural families.
- *Missing*:
  - The game's aliases. The official FAQ says autocorrect checks aliases too, and the archive
    stores none.
  - Answers hidden by the archive's blocked-term filter.
  - Answers the archive never stored.

**Answer normalization** (``normalize_answer``, rule ``NORMALIZATION_RULE``), in order:

1. Remove parenthetical segments: ``"Fieldball (Butte school sport)"`` becomes ``"fieldball"``.
2. Expand a few letters NFKD does not decompose (ß, æ, œ, ø, ł, đ, ð, þ, ı), then strip
   diacritics (NFKD minus combining marks).
3. Lowercase.
4. Delete apostrophes (``"Côte d'Ivoire"`` becomes ``"cote divoire"``).
5. Turn every other character outside ``[a-z0-9]`` into a space, then collapse whitespace.
   Answers left empty (e.g. non-Latin scripts) are dropped and counted.

Within a prompt, answers that normalize to the same surface are merged: the highest score
wins, and ties keep the first in archive order. Merges are counted.

**Categories.** Each prompt of each dive is one category, with id ``kr<date>-<prompt id>``
(e.g. ``kr2026-11-24-p3``). Its question text is the prompt text and its date is the dive
date, used by ``split_mode: temporal``. Its pool is the whole stored answer list
(``pool_fraction`` defaults to ``(1, 1)``). Prompts that share answers stay linked, as in the
real game.

**Rewards** (``TIER_REWARD_RULE``): the archive score divided by 10. The six tiers map to
10.0 (One in a Krillion), 8.5 (Deep cut), 6.0 (Rare), 3.0 (Schooler), 1.5 (Too clever) and
1.0 (Plankton), on the 1-10 scale of the other families. "High" (r >= 8) is Deep cut or better.

**Aliases** (opt-in, ``aliases: true``). The archive has no aliases, but the game's
autocorrect checks them (official FAQ). ``scripts/build_krillion_aliases.py`` builds an alias
overlay from the official reveal records saved by the public repo xushuping42-pixel/getkrillion
(pinned commit; the repo has no license, so the data is gitignored and not redistributed). That
gives 8 dives (2026-11-18 .. 2026-11-29, 56 prompts). Aliases are normalized with
``normalize_answer`` and attached to their answer's canonical, so an alias hit credits the
canonical, as in the game. Aliases equal to the canonical, and repeated aliases, are dropped.
Prompts outside those 8 dives keep canonical surfaces only. The overlay's sha256 is pinned in
``data/lexicons/krillion_aliases_v1.manifest.json``.

**Families.**

- ``krillion_fuzzy``: fixed F1 matcher (levenshtein / medium / case+whitespace / nearest).
  It can be overridden with ``matcher``.
- ``krillion_mixed``: matcher drawn uniformly from H54 per environment, as in f3_mixed.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from baleen.core.registry import FAMILIES
from baleen.environments.families import F1_MATCHER, _BaseFamily, _draw_from_grid
from baleen.environments.lexicon import REPO_ROOT, Category, Lexicon, Member
from baleen.matching.frequency import phrase_zipf
from baleen.matching.matcher import MatcherSpec
from baleen.matching.tiered import TieredSpec

ARCHIVE_DIR = REPO_ROOT / "data" / "external" / "krillion_archive"
DEFAULT_LEXICON_PATH = ARCHIVE_DIR / "lexicon_v1.jsonl"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data" / "lexicons" / "krillion_archive_v1.manifest.json"
DEFAULT_ALIAS_PATH = REPO_ROOT / "data" / "external" / "getkrillion" / "aliases_v1.jsonl"
DEFAULT_ALIAS_MANIFEST_PATH = REPO_ROOT / "data" / "lexicons" / "krillion_aliases_v1.manifest.json"
FUZZY_NAME = "krillion_fuzzy"
MIXED_NAME = "krillion_mixed"
TIERED_NAME = "krillion_tiered"
NORMALIZATION_RULE = "kr-norm-v1: drop (...); expand ß/æ/œ/ø/ł/đ/ð/þ/ı; NFKD minus marks; lower; drop apostrophes; non [a-z0-9] -> space; collapse"
TIER_REWARD_RULE = "krillion_tier: r = archive score / 10 (100 -> 10, 85 -> 8.5, 60 -> 6, 30 -> 3, 15 -> 1.5, 10 -> 1)"
TIER_SCORES: dict[str, int] = {
    "krillion": 100,
    "deepcut": 85,
    "rare": 60,
    "schooler": 30,
    "tooclever": 15,
    "plankton": 10,
}

_PARENTHETICAL = re.compile(r"\([^()]*\)")
_APOSTROPHES = re.compile(r"['’‘`´]")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_EXPAND = str.maketrans(
    {"ß": "ss", "æ": "ae", "Æ": "ae", "œ": "oe", "Œ": "oe", "ø": "o", "Ø": "o", "ł": "l", "Ł": "l",
     "đ": "d", "Đ": "d", "ð": "d", "Ð": "d", "þ": "th", "Þ": "th", "ı": "i"}
)
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def normalize_answer(text: str) -> str | None:
    """The matching surface of an archive answer (rule ``NORMALIZATION_RULE``), or None if empty."""
    out = _PARENTHETICAL.sub(" ", text)
    out = out.translate(_EXPAND)
    decomposed = unicodedata.normalize("NFKD", out)
    kept: list[str] = []
    for char in decomposed:
        if not unicodedata.combining(char):
            kept.append(char)
    out = "".join(kept).lower()
    out = _APOSTROPHES.sub("", out)
    out = _NON_ALNUM.sub(" ", out)
    out = " ".join(out.split())
    if out == "":
        return None
    return out


def category_id(date: str, prompt_id: str) -> str:
    return f"kr{date}-{prompt_id}"


def build_records(dives: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Lexicon records (one per prompt, sorted by id) and build statistics.

    Each record is ``{"cid", "date", "prompt_id", "question_text", "n_raw", "members"}``, where
    ``members`` is a list of ``[surface, zipf, score]`` in archive order.
    """
    stats = {"n_raw": 0, "dropped_unnormalizable": 0, "merged": 0, "score_tier_mismatch": 0, "unknown_tier": 0}
    records: list[dict[str, Any]] = []
    for dive in dives:
        date = str(dive["date"])
        if not _DATE.fullmatch(date):
            raise ValueError(f"bad dive date {date!r}")
        for prompt in dive["prompts"]:
            best: dict[str, int] = {}
            order: list[str] = []
            n_raw = 0
            for answer in prompt["answers"]:
                n_raw += 1
                tier = str(answer["tier"])
                score = int(answer["score"])
                if tier not in TIER_SCORES:
                    stats["unknown_tier"] += 1
                elif TIER_SCORES[tier] != score:
                    stats["score_tier_mismatch"] += 1
                surface = normalize_answer(str(answer["answer"]))
                if surface is None:
                    stats["dropped_unnormalizable"] += 1
                    continue
                if surface in best:
                    stats["merged"] += 1
                    if score > best[surface]:
                        best[surface] = score
                    continue
                best[surface] = score
                order.append(surface)
            stats["n_raw"] += n_raw
            members: list[list[Any]] = []
            for surface in order:
                members.append([surface, round(phrase_zipf(surface), 4), best[surface]])
            records.append(
                {
                    "cid": category_id(date, str(prompt["id"])),
                    "date": date,
                    "prompt_id": str(prompt["id"]),
                    "question_text": str(prompt["text"]),
                    "n_raw": n_raw,
                    "members": members,
                }
            )
    records.sort(key=lambda record: record["cid"])
    seen: set[str] = set()
    for record in records:
        if record["cid"] in seen:
            raise ValueError(f"duplicate category {record['cid']}")
        seen.add(record["cid"])
    return records, stats


def write_records(records: Sequence[Mapping[str, Any]], path: Path) -> None:
    """Write lexicon records as JSONL (deterministic bytes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def write_manifest(lexicon_path: Path, manifest_path: Path, extra: Mapping[str, Any]) -> dict[str, Any]:
    """Write the committed provenance manifest of a built lexicon (no answer text)."""
    body: dict[str, Any] = {
        "lexicon_file": Path(lexicon_path).name,
        "lexicon_sha256": file_sha256(Path(lexicon_path)),
        "normalization_rule": NORMALIZATION_RULE,
        "reward_rule": TIER_REWARD_RULE,
    }
    for key, value in extra.items():
        body[key] = value
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
    return body


def verify_lexicon(lexicon_path: Path, manifest_path: Path) -> None:
    """Raise unless the lexicon file's sha256 equals the manifest's."""
    body = json.loads(Path(manifest_path).read_text())
    actual = file_sha256(Path(lexicon_path))
    if actual != body["lexicon_sha256"]:
        raise ValueError(
            f"{lexicon_path}: sha256 {actual} differs from {manifest_path} ({body['lexicon_sha256']}). "
            "The archive download or build changed; rebuild deliberately and commit the new manifest."
        )


def build_alias_records(
    reveals: Sequence[Mapping[str, Any]], archive: Archive
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Alias overlay records, one per prompt with aliases, sorted by id, plus statistics.

    Each record is ``{"cid", "aliases": [[canonical, [alias, ...]], ...]}``, in reveal order. A
    reveal prompt must match its archive category's question text exactly. Reveal answers whose
    normalized form is not an archive member are skipped and counted.
    """
    stats = {"n_prompts": 0, "n_answers": 0, "answers_not_in_archive": 0, "n_aliases": 0, "dropped_aliases": 0}
    records: list[dict[str, Any]] = []
    for reveal in reveals:
        date = str(reveal["date"])
        for prompt in reveal["prompts"]:
            cid = category_id(date, str(prompt["id"]))
            if cid not in archive.lexicon.categories:
                raise ValueError(f"{cid} is not in the archive")
            if archive.lexicon.categories[cid].question_text != prompt["text"]:
                raise ValueError(f"{cid}: question text differs from the archive")
            stats["n_prompts"] += 1
            members = archive.scores[cid]
            by_canonical: dict[str, list[str]] = {}
            order: list[str] = []
            for answer in prompt["answers"]:
                stats["n_answers"] += 1
                canonical = normalize_answer(str(answer["answer"]))
                if canonical is None or canonical not in members:
                    stats["answers_not_in_archive"] += 1
                    continue
                for raw in answer.get("aliases") or []:
                    alias = normalize_answer(str(raw))
                    if alias is None or alias == canonical:
                        stats["dropped_aliases"] += 1
                        continue
                    if canonical not in by_canonical:
                        by_canonical[canonical] = []
                        order.append(canonical)
                    if alias in by_canonical[canonical]:
                        stats["dropped_aliases"] += 1
                        continue
                    by_canonical[canonical].append(alias)
                    stats["n_aliases"] += 1
            pairs: list[list[Any]] = []
            for canonical in order:
                pairs.append([canonical, by_canonical[canonical]])
            if pairs:
                records.append({"cid": cid, "aliases": pairs})
    records.sort(key=lambda record: record["cid"])
    return records, stats


@dataclass(frozen=True)
class Archive:
    """A loaded archive lexicon: categories, hidden scores and dates (and the alias overlay, if any)."""

    lexicon: Lexicon
    scores: dict[str, dict[str, int]]  # category id -> surface -> archive score
    dates: dict[str, str]
    sha256: str
    aliases_sha256: str | None = None


def _read_aliases(path: Path) -> dict[str, dict[str, tuple[str, ...]]]:
    out: dict[str, dict[str, tuple[str, ...]]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            by_canonical: dict[str, tuple[str, ...]] = {}
            for canonical, aliases in record["aliases"]:
                by_canonical[canonical] = tuple(aliases)
            out[record["cid"]] = by_canonical
    return out


def _with_aliases(base: Archive, alias_path: Path) -> Archive:
    overlay = _read_aliases(alias_path)
    categories: dict[str, Category] = {}
    for cid, category in base.lexicon.categories.items():
        extra = overlay.get(cid)
        if extra is None:
            categories[cid] = category
            continue
        members: list[Member] = []
        for member in category.members:
            members.append(Member(canonical=member.canonical, aliases=extra.get(member.canonical, ()), zipf=member.zipf))
        categories[cid] = Category(cid=cid, question_text=category.question_text, members=tuple(members))
    for cid in overlay:
        if cid not in categories:
            raise ValueError(f"alias overlay {alias_path} names {cid}, which is not in the archive")
    lexicon = Lexicon(categories=categories, source=f"{base.lexicon.source}+{alias_path.name}", is_synthetic=False)
    return Archive(lexicon=lexicon, scores=base.scores, dates=base.dates, sha256=base.sha256, aliases_sha256=file_sha256(alias_path))


def _read_archive(path: Path) -> Archive:
    categories: dict[str, Category] = {}
    scores: dict[str, dict[str, int]] = {}
    dates: dict[str, str] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            cid = record["cid"]
            members: list[Member] = []
            by_surface: dict[str, int] = {}
            for surface, zipf, score in record["members"]:
                members.append(Member(canonical=surface, aliases=(), zipf=float(zipf)))
                by_surface[surface] = int(score)
            categories[cid] = Category(cid=cid, question_text=record["question_text"], members=tuple(members))
            scores[cid] = by_surface
            dates[cid] = record["date"]
    lexicon = Lexicon(categories=categories, source=f"file:{path.name}", is_synthetic=False)
    return Archive(lexicon=lexicon, scores=scores, dates=dates, sha256=file_sha256(path))


@lru_cache(maxsize=4)
def _load_cached(path: str, manifest: str | None) -> Archive:
    if manifest is not None:
        verify_lexicon(Path(path), Path(manifest))
    return _read_archive(Path(path))


@lru_cache(maxsize=4)
def _load_aliased(path: str, manifest: str | None, alias_path: str, alias_manifest: str | None) -> Archive:
    if alias_manifest is not None:
        verify_lexicon(Path(alias_path), Path(alias_manifest))
    return _with_aliases(_load_cached(path, manifest), Path(alias_path))


def load_archive(path: str | Path = DEFAULT_LEXICON_PATH, alias_path: str | Path | None = None) -> Archive:
    """Load (and cache) an archive lexicon, optionally with an alias overlay.

    The default lexicon and the default overlay are verified against their committed manifests.
    """
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"{resolved} not found. Build it with: python scripts/fetch_krillion_archive.py && "
            "python scripts/build_krillion_lexicon.py"
        )
    manifest: str | None = None
    if resolved == DEFAULT_LEXICON_PATH.resolve():
        manifest = str(DEFAULT_MANIFEST_PATH)
    if alias_path is None:
        return _load_cached(str(resolved), manifest)
    alias_resolved = Path(alias_path).resolve()
    if not alias_resolved.exists():
        raise FileNotFoundError(f"{alias_resolved} not found. Build it with: python scripts/build_krillion_aliases.py")
    alias_manifest: str | None = None
    if alias_resolved == DEFAULT_ALIAS_PATH.resolve():
        alias_manifest = str(DEFAULT_ALIAS_MANIFEST_PATH)
    return _load_aliased(str(resolved), manifest, str(alias_resolved), alias_manifest)


# ---------------------------------------------------------------------------- raw archive


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _chunked_prompts(folder: Path) -> list[dict[str, Any]]:
    manifest = _read_json(folder / "manifest.json")
    prompts: list[dict[str, Any]] = []
    for prompt in manifest["prompts"]:
        answers: list[dict[str, Any]] = []
        for chunk in prompt["chunks"]:
            body = _read_json(folder / str(chunk["file"]))
            got: list[dict[str, Any]] = []
            for part in body:
                if part["id"] != prompt["id"]:
                    raise ValueError(f"{folder.name}/{chunk['file']}: prompt id {part['id']} != {prompt['id']}")
                for answer in part["answers"]:
                    got.append(answer)
            if len(got) != int(chunk["count"]):
                raise ValueError(f"{folder.name}/{chunk['file']}: {len(got)} answers, manifest count {chunk['count']}")
            for answer in got:
                answers.append(answer)
        if len(answers) != int(prompt["total"]):
            raise ValueError(f"{folder.name} {prompt['id']}: {len(answers)} answers, manifest total {prompt['total']}")
        prompts.append({"id": prompt["id"], "text": prompt["text"], "answers": answers})
    return prompts


def _page_prompts(path: Path) -> list[dict[str, Any]]:
    body = _read_json(path)
    prompts: list[dict[str, Any]] = []
    for prompt in body["prompts"]:
        answers = list(prompt["answers"])
        if "recordCount" in prompt and int(prompt["recordCount"]) != len(answers):
            raise ValueError(f"{path.name} {prompt['id']}: page lists {len(answers)} of {prompt['recordCount']} answers")
        prompts.append({"id": prompt["id"], "text": prompt["text"], "answers": answers})
    return prompts


def assemble_dives(archive_dir: Path = ARCHIVE_DIR) -> list[dict[str, Any]]:
    """Every fetched dive as ``{"date", "prompts": [{"id", "text", "answers"}]}``, by date.

    Refuses incomplete data: chunk counts and totals must match the site's manifest, and a
    page's embedded lists must hold every record it reports.
    """
    log = _read_json(Path(archive_dir) / "fetch_log.json")
    dives: list[dict[str, Any]] = []
    for date in sorted(log["dates"]):
        source = log["sources"][date]
        if source == "chunks":
            prompts = _chunked_prompts(Path(archive_dir) / "v2" / date)
        elif source == "page":
            prompts = _page_prompts(Path(archive_dir) / "pages" / f"{date}.json")
        else:
            raise ValueError(f"{date}: unknown source {source!r}")
        dives.append({"date": date, "prompts": prompts})
    return dives


# ---------------------------------------------------------------------------- families


class _ArchiveFamily(_BaseFamily):
    """Families over the Krillion archive lexicon; ``world_seed`` is ignored."""

    reward_rule = TIER_REWARD_RULE

    def __init__(
        self,
        *,
        lexicon_path: str | None = None,
        aliases: bool = False,
        alias_path: str | None = None,
        pool_fraction: Sequence[float] = (1.0, 1.0),
        **kwargs: Any,
    ) -> None:
        super().__init__(pool_fraction=pool_fraction, **kwargs)
        self._path = Path(lexicon_path) if lexicon_path is not None else DEFAULT_LEXICON_PATH
        if alias_path is not None and not aliases:
            raise ValueError("alias_path needs aliases: true")
        self._alias_path: Path | None = None
        if aliases:
            self._alias_path = Path(alias_path) if alias_path is not None else DEFAULT_ALIAS_PATH

    def _archive(self) -> Archive:
        return load_archive(self._path, self._alias_path)

    def _surfaces(self, member: Member, rng: np.random.Generator, counts: dict[str, int]) -> tuple[str, ...]:
        return member.surfaces()

    def _candidate_surfaces(self, member: Member) -> tuple[str, ...]:
        return member.surfaces()

    def _lexicon(self, world_seed: int) -> Lexicon:
        return self._archive().lexicon

    def _rewards(self, category_id: str, members: Sequence[tuple[str, Member]]) -> dict[str, float]:
        scores = self._archive().scores[category_id]
        out: dict[str, float] = {}
        for canonical_id, member in members:
            out[canonical_id] = scores[member.canonical] / 10.0
        return out

    def category_dates(self, world_seed: int) -> dict[str, str]:
        return dict(self._archive().dates)

    def _extra_meta(self, world_seed: int, lexicon: Lexicon, counts: dict[str, int]) -> dict[str, Any]:
        archive = self._archive()
        meta: dict[str, Any] = {"lexicon_sha256": archive.sha256, "normalization_rule": NORMALIZATION_RULE}
        if archive.aliases_sha256 is not None:
            meta["aliases_sha256"] = archive.aliases_sha256
        return {"archive": meta}


@FAMILIES.register(FUZZY_NAME)
class KrillionFuzzy(_ArchiveFamily):
    """Real archive prompts and answers under the fixed F1 matcher (or ``matcher``)."""

    name = FUZZY_NAME

    def __init__(self, *, matcher: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._spec = MatcherSpec(**(matcher if matcher is not None else F1_MATCHER))

    def _draw_matcher(self, rng: np.random.Generator) -> MatcherSpec:
        return self._spec


@FAMILIES.register(MIXED_NAME)
class KrillionMixed(_ArchiveFamily):
    """Real archive prompts and answers; matcher drawn uniformly from H54 per environment."""

    name = MIXED_NAME

    def _draw_matcher(self, rng: np.random.Generator) -> MatcherSpec:
        return _draw_from_grid(rng)


@FAMILIES.register(TIERED_NAME)
class KrillionTiered(_ArchiveFamily):
    """Real archive prompts and answers under the length-tiered rule (``baleen.matching.tiered``).

    The rule comes from third-party hand probes of the real game, and it is the only one
    consistent with all of them (``scripts/third_party_consistency.py``). ``tiered`` overrides
    the ``TieredSpec`` fields (metric, drop_s, collision).
    """

    name = TIERED_NAME

    def __init__(self, *, tiered: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._spec = TieredSpec(**(tiered if tiered is not None else {}))

    def _draw_matcher(self, rng: np.random.Generator) -> TieredSpec:
        return self._spec

