"""Environment families F1-F4, registered in ``FAMILIES``.

Every family takes YAML-able constructor params, including ``pool_fraction`` (the hidden pool
is a uniform ``[lo, hi]`` fraction of each category's members, drawn per category per
environment instance) and an optional ``feedback`` dict turned into a ``FeedbackPolicy``.
``make_environment`` creates one question per category id (``question_id`` = category id, or its
salted hash with ``salt_question_ids``).
The salt, pools, aliases and drawn matcher derive from ``instance_seed`` only, so environments
in one split are independent draws.

| family       | hidden matcher                                            | surfaces              |
|--------------|-----------------------------------------------------------|-----------------------|
| f1_fuzzy     | fixed: levenshtein / medium / case+whitespace / nearest   | canonical             |
| f1_strict    | fixed: levenshtein / strict / case+whitespace (null #2)   | canonical             |
| f2_aliases   | as f1_fuzzy                                               | + natural + synthetic |
| f3_mixed     | uniform over H54 per environment                          | canonical             |
| f3_misspec   | keyboard / prefix_weighted / phonetic (outside H54)       | canonical             |
| f4_latent    | uniform over H54 per environment, synthetic world         | canonical             |

**Near-duplicate exclusion** (leakage defense). ``exclude_members`` holds normalized surfaces
(lowercase, whitespace collapsed, the form ``universe()`` returns). Every member with ANY surface
it could have in this environment in that set is removed from the category BEFORE the
pool-fraction subsampling and BEFORE rewards are computed, so rewards are relative to the
post-exclusion pool. Checked surfaces: the canonical in every family; in f2 also the natural
aliases and every potential synthetic alias (inclusion is drawn later, so all are checked).
The default empty set reproduces the pre-exclusion environments bit for bit; the counts are
recorded as ``n_excluded`` and ``n_excluded_by_category`` in ``_hidden_spec()``.

**Benchmark-v2 options** (all opt-in; the defaults reproduce session 1 bit for bit, pinned by
``tests/environments/test_v1_reproducibility.py``; non-default values add keys to
``_hidden_spec()``, defaults add none):

- Natural families: ``lexicon`` (``"v1"`` | ``"v2"``), ``category_pool`` (``"all"`` | ``"dev"`` |
  ``"confirmatory"``; non-``"all"`` needs ``lexicon="v2"``; ``universe()`` and
  ``make_environment`` see only the chosen sealed pool) and ``salt_question_ids``. When salted,
  ``question_id`` (and the ``<qid>/`` prefix of hidden canonical ids) is
  ``"q" + stable_hex("baleen-question-id-v2", category_id)``: opaque, stable across environments,
  splits and runs, and never the WordNet synset id. The salt is a public constant, so this removes
  the channel rather than providing secrecy. Pools, aliases and matchers still derive from the
  category id, so salting changes ids only; ``_hidden_spec()["question_ids"]`` maps back.
- ``f4_latent``: ``dose_mode``, ``match_lengths``, ``base_language`` and ``morpheme_source``
  (``"unigram"`` | ``"bigram"``, f4 v3), passed to ``sample_synthetic_world`` (see
  ``environments/synthetic.py``). ``morpheme_source`` adds ``world["morpheme_source"]`` to
  ``_hidden_spec()`` only when non-default. ``junction`` (``"none"`` | ``"conditioned"``, f4 v4;
  needs ``dose_mode="replace"`` and ``morpheme_source="bigram"``) likewise adds
  ``world["junction"]`` only when non-default.

Synthetic aliases (f2) are labeled by kind in ``_hidden_spec()["alias_counts"]``:
``truncation`` (single word, length >= 7 -> first max(4, len // 2) letters), ``initialism``
(>= 2 words -> first letters), ``vowel_drop`` (vowels after the first letter removed; kept
only if it leaves >= 3 letters). Each is included per answer with ``alias_probs[kind]``.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from baleen.core.interfaces import EnvironmentFamily
from baleen.core.registry import FAMILIES
from baleen.core.seeding import make_rng, stable_hex
from baleen.core.types import FeedbackPolicy, Split
from baleen.environments.base import HiddenAnswer, HiddenQuestion, SimEnvironment
from baleen.environments.lexicon import (
    LEXICON_PATHS,
    POOL_NAMES,
    POOLS_PATHS,
    Lexicon,
    Member,
    load_natural_lexicon,
    load_pooled_lexicon,
)
from baleen.environments.rewards import REWARD_RULE, obscurity_reward
from baleen.environments.synthetic import (
    BASE_LANGUAGES,
    DOSE_MODES,
    MORPHEME_SOURCES,
    check_junction,
    sample_synthetic_world,
)
from baleen.matching.grid import (
    GRID_COLLISIONS,
    GRID_NORMALIZER_SETS,
    GRID_THRESHOLDS,
    MISSPEC_METRICS,
    hypothesis_grid,
)
from baleen.matching.matcher import MatcherSpec

FAMILY_NAMES: tuple[str, ...] = ("f1_fuzzy", "f1_strict", "f2_aliases", "f3_mixed", "f3_misspec", "f4_latent")

F1_MATCHER: dict[str, Any] = {
    "metric": "levenshtein",
    "threshold": "medium",
    "normalizers": ["case", "whitespace"],
    "collision": "nearest_then_frequent",
}
F1_STRICT_MATCHER: dict[str, Any] = {
    "metric": "levenshtein",
    "threshold": "strict",
    "normalizers": ["case", "whitespace"],
    "collision": "nearest_then_frequent",
}
SYNTHETIC_ALIAS_KINDS: tuple[str, ...] = ("truncation", "initialism", "vowel_drop")
CATEGORY_POOLS: tuple[str, ...] = ("all", *POOL_NAMES)
QUESTION_ID_SALT = "baleen-question-id-v2"
_VOWELS = frozenset("aeiou")


def salted_question_id(category_id: str) -> str:
    """The opaque, environment-independent question id of a category (``salt_question_ids``)."""
    return "q" + stable_hex(QUESTION_ID_SALT, category_id, n_bytes=8)


def normalize_surface(text: str) -> str:
    """The normalized member form used by ``universe()`` and by the split's exclusion list."""
    return " ".join(text.lower().split())


def truncation_alias(canonical: str) -> str | None:
    if " " in canonical or len(canonical) < 7:
        return None
    return canonical[: max(4, len(canonical) // 2)]


def initialism_alias(canonical: str) -> str | None:
    tokens = canonical.split()
    if len(tokens) < 2:
        return None
    letters: list[str] = []
    for token in tokens:
        letters.append(token[0])
    return "".join(letters)


def vowel_drop_alias(canonical: str) -> str | None:
    if not canonical:
        return None
    kept = [canonical[0]]
    for char in canonical[1:]:
        if char not in _VOWELS:
            kept.append(char)
    alias = "".join(kept)
    if alias == canonical or len(alias.replace(" ", "")) < 3:
        return None
    return alias


_ALIAS_MAKERS = {
    "truncation": truncation_alias,
    "initialism": initialism_alias,
    "vowel_drop": vowel_drop_alias,
}


class _BaseFamily(EnvironmentFamily):
    """Shared pool sampling, reward assignment and environment assembly."""

    name = "base"
    reward_rule: str = REWARD_RULE

    def _rewards(self, category_id: str, members: Sequence[tuple[str, Member]]) -> dict[str, float]:
        """Hidden reward per canonical id. Default: obscurity rank of the pool's Zipf values."""
        zipfs: dict[str, float] = {}
        for canonical_id, member in members:
            zipfs[canonical_id] = member.zipf
        return obscurity_reward(zipfs)

    def __init__(self, *, pool_fraction: Sequence[float] = (0.4, 0.8), feedback: dict[str, Any] | None = None) -> None:
        lo = float(pool_fraction[0])
        hi = float(pool_fraction[1])
        if not 0.0 < lo <= hi <= 1.0:
            raise ValueError(f"pool_fraction must satisfy 0 < lo <= hi <= 1, got {pool_fraction}")
        self._pool_fraction = (lo, hi)
        if feedback is None:
            self._feedback = FeedbackPolicy()
        else:
            self._feedback = FeedbackPolicy(**feedback)

    @abstractmethod
    def _lexicon(self, world_seed: int) -> Lexicon:
        """The category lexicon of a world."""

    @abstractmethod
    def _draw_matcher(self, rng: np.random.Generator) -> MatcherSpec:
        """The hidden matcher of one environment instance."""

    def _surfaces(self, member: Member, rng: np.random.Generator, counts: dict[str, int]) -> tuple[str, ...]:
        return (member.canonical,)

    def _candidate_surfaces(self, member: Member) -> tuple[str, ...]:
        """Every surface ``member`` could have in an environment of this family."""
        return (member.canonical,)

    def _is_excluded(self, member: Member, excluded: frozenset[str]) -> bool:
        for surface in self._candidate_surfaces(member):
            if normalize_surface(surface) in excluded:
                return True
        return False

    def _extra_meta(self, world_seed: int, lexicon: Lexicon, counts: dict[str, int]) -> dict[str, Any]:
        return {}

    def _question_id(self, category_id: str) -> str:
        """The observable question id of a category (the category id unless overridden)."""
        return category_id

    def _id_meta(self, category_ids: Sequence[str]) -> dict[str, Any]:
        return {}

    def universe(self, world_seed: int) -> dict[str, frozenset[str]]:
        lexicon = self._lexicon(world_seed)
        out: dict[str, frozenset[str]] = {}
        for cid in lexicon.categories:
            out[cid] = lexicon.surfaces(cid)
        return out

    def make_environment(
        self,
        *,
        env_id: str,
        split: Split,
        category_ids: Sequence[str],
        instance_seed: int,
        world_seed: int,
        exclude_members: frozenset[str] = frozenset(),
    ) -> SimEnvironment:
        excluded: set[str] = set()
        for surface in exclude_members:
            excluded.add(normalize_surface(surface))
        excluded_set = frozenset(excluded)
        lexicon = self._lexicon(world_seed)
        spec = self._draw_matcher(make_rng(instance_seed, self.name, "matcher"))
        lo, hi = self._pool_fraction
        counts: dict[str, int] = {"natural": 0}
        for kind in SYNTHETIC_ALIAS_KINDS:
            counts[kind] = 0
        fractions: dict[str, float] = {}
        n_excluded_by_category: dict[str, int] = {}
        questions: list[HiddenQuestion] = []
        for cid in category_ids:
            if cid not in lexicon.categories:
                raise KeyError(f"category {cid} not in world {world_seed} of {self.name}")
            category = lexicon.categories[cid]
            eligible: list[Member] = []
            for member in category.members:
                if not excluded_set or not self._is_excluded(member, excluded_set):
                    eligible.append(member)
            n_excluded_by_category[cid] = len(category.members) - len(eligible)
            rng = make_rng(instance_seed, self.name, "pool", cid)
            fraction = float(rng.uniform(lo, hi))
            n_members = len(eligible)
            chosen: list[int] = []
            if n_members > 0:
                k = max(1, int(math.floor(fraction * n_members + 0.5)))
                chosen = sorted(rng.choice(n_members, size=k, replace=False).tolist())
            question_id = self._question_id(cid)
            members: list[tuple[str, Member]] = []
            for i in chosen:
                member = eligible[int(i)]
                canonical_id = f"{question_id}/{member.canonical}"
                members.append((canonical_id, member))
            rewards = self._rewards(cid, members)
            alias_rng = make_rng(instance_seed, self.name, "aliases", cid)
            answers: list[HiddenAnswer] = []
            for canonical_id, member in members:
                answers.append(
                    HiddenAnswer(
                        canonical_id=canonical_id,
                        canonical_text=member.canonical,
                        surfaces=self._surfaces(member, alias_rng, counts),
                        zipf=member.zipf,
                        reward=rewards[canonical_id],
                    )
                )
            questions.append(HiddenQuestion(question_id, category.question_text, tuple(answers)))
            fractions[cid] = fraction
        meta: dict[str, Any] = {
            "reward_rule": self.reward_rule,
            "pool_fraction": fractions,
            "lexicon": lexicon.source,
            "lexicon_is_synthetic": lexicon.is_synthetic,
            "n_excluded": sum(n_excluded_by_category.values()),
            "n_excluded_by_category": n_excluded_by_category,
        }
        extra = self._extra_meta(world_seed, lexicon, counts)
        for key, value in extra.items():
            meta[key] = value
        id_meta = self._id_meta(category_ids)
        for key, value in id_meta.items():
            meta[key] = value
        return SimEnvironment(
            env_id=env_id,
            family=self.name,
            split=split,
            feedback_policy=self._feedback,
            salt=stable_hex("salt", self.name, instance_seed),
            questions=questions,
            matcher_spec=spec,
            hidden_meta=meta,
        )


class _NaturalFamily(_BaseFamily):
    """Families over the natural OEWN lexicon; ``world_seed`` is ignored."""

    def __init__(
        self,
        *,
        lexicon_path: str | None = None,
        lexicon: str = "v1",
        category_pool: str = "all",
        salt_question_ids: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if lexicon not in LEXICON_PATHS:
            raise ValueError(f"unknown lexicon '{lexicon}'; expected one of {sorted(LEXICON_PATHS)}")
        if category_pool not in CATEGORY_POOLS:
            raise ValueError(f"unknown category_pool '{category_pool}'; expected one of {CATEGORY_POOLS}")
        if lexicon_path is not None and lexicon != "v1":
            raise ValueError("pass either lexicon_path or lexicon, not both")
        if category_pool != "all" and (lexicon not in POOLS_PATHS or lexicon_path is not None):
            raise ValueError("category pools are defined over the committed v2 and v3 lexicons only (lexicon='v2' or 'v3')")
        self._path = Path(lexicon_path) if lexicon_path is not None else LEXICON_PATHS[lexicon]
        self._pools_path = POOLS_PATHS.get(lexicon)
        self._lexicon_version = lexicon
        self._category_pool = category_pool
        self._salt_question_ids = bool(salt_question_ids)

    def _lexicon(self, world_seed: int) -> Lexicon:
        if self._category_pool == "all":
            return load_natural_lexicon(self._path)
        return load_pooled_lexicon(self._category_pool, lexicon_path=self._path, pools_path=self._pools_path)

    def _question_id(self, category_id: str) -> str:
        if self._salt_question_ids:
            return salted_question_id(category_id)
        return category_id

    def _id_meta(self, category_ids: Sequence[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self._lexicon_version != "v1":
            out["lexicon_version"] = self._lexicon_version
        if self._category_pool != "all":
            out["category_pool"] = self._category_pool
        if self._salt_question_ids:
            mapping: dict[str, str] = {}
            for cid in category_ids:
                mapping[salted_question_id(cid)] = cid
            out["question_ids"] = mapping
        return out


class _FixedMatcherFamily(_NaturalFamily):
    default_matcher: dict[str, Any] = F1_MATCHER

    def __init__(self, *, matcher: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._spec = MatcherSpec(**(matcher if matcher is not None else self.default_matcher))

    def _draw_matcher(self, rng: np.random.Generator) -> MatcherSpec:
        return self._spec


@FAMILIES.register("f1_fuzzy")
class F1Fuzzy(_FixedMatcherFamily):
    """Simple fuzzy matching: known public vocabulary, hidden answer subsets."""

    name = "f1_fuzzy"
    default_matcher = F1_MATCHER


@FAMILIES.register("f1_strict")
class F1Strict(_FixedMatcherFamily):
    """Null control #2: strict absolute edit threshold, no partial matching."""

    name = "f1_strict"
    default_matcher = F1_STRICT_MATCHER

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if self._spec.metric == "partial":
            raise ValueError("f1_strict never uses partial matching")


@FAMILIES.register("f2_aliases")
class F2Aliases(_FixedMatcherFamily):
    """Hidden aliases: natural WordNet aliases plus labeled synthetic aliases, dedup on canonical."""

    name = "f2_aliases"
    default_matcher = F1_MATCHER

    def __init__(self, *, alias_probs: dict[str, float] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        probs: dict[str, float] = {"truncation": 0.5, "initialism": 0.5, "vowel_drop": 0.5}
        if alias_probs is not None:
            for kind, value in alias_probs.items():
                if kind not in probs:
                    raise ValueError(f"unknown synthetic alias kind '{kind}'")
                probs[kind] = float(value)
        self._alias_probs = probs

    def _surfaces(self, member: Member, rng: np.random.Generator, counts: dict[str, int]) -> tuple[str, ...]:
        out: list[str] = [member.canonical]
        for alias in member.aliases:
            out.append(alias)
            counts["natural"] += 1
        for kind in SYNTHETIC_ALIAS_KINDS:
            draw = float(rng.random())  # always drawn, so streams stay aligned across params
            alias = _ALIAS_MAKERS[kind](member.canonical)
            if alias is None or alias in out:
                continue
            if draw < self._alias_probs[kind]:
                out.append(alias)
                counts[kind] += 1
        return tuple(out)

    def _candidate_surfaces(self, member: Member) -> tuple[str, ...]:
        out: list[str] = [member.canonical]
        for alias in member.aliases:
            out.append(alias)
        for kind in SYNTHETIC_ALIAS_KINDS:
            alias = _ALIAS_MAKERS[kind](member.canonical)
            if alias is not None:
                out.append(alias)
        return tuple(out)

    def _extra_meta(self, world_seed: int, lexicon: Lexicon, counts: dict[str, int]) -> dict[str, Any]:
        return {"alias_counts": dict(counts), "alias_probs": dict(self._alias_probs)}


def _draw_from_grid(rng: np.random.Generator) -> MatcherSpec:
    grid = hypothesis_grid()
    return grid[int(rng.integers(0, len(grid)))]


@FAMILIES.register("f3_mixed")
class F3Mixed(_NaturalFamily):
    """Heterogeneous rules: each environment draws its matcher uniformly from H54."""

    name = "f3_mixed"

    def _draw_matcher(self, rng: np.random.Generator) -> MatcherSpec:
        return _draw_from_grid(rng)


@FAMILIES.register("f3_misspec")
class F3Misspec(_NaturalFamily):
    """Misspecification test: the metric is keyboard, prefix_weighted or phonetic (outside H54)."""

    name = "f3_misspec"

    def _draw_matcher(self, rng: np.random.Generator) -> MatcherSpec:
        metric = MISSPEC_METRICS[int(rng.integers(0, len(MISSPEC_METRICS)))]
        normalizers = GRID_NORMALIZER_SETS[int(rng.integers(0, len(GRID_NORMALIZER_SETS)))]
        threshold = GRID_THRESHOLDS[int(rng.integers(0, len(GRID_THRESHOLDS)))]
        collision = GRID_COLLISIONS[int(rng.integers(0, len(GRID_COLLISIONS)))]
        return MatcherSpec(metric=metric, normalizers=normalizers, threshold=threshold, collision=collision)


@lru_cache(maxsize=32)
def _cached_world(
    seed: int,
    n_categories: int,
    p_shared: float,
    rho: float,
    members_lo: int,
    members_hi: int,
    dose_mode: str = "insert",
    match_lengths: bool = False,
    base_language: str = "english",
    morpheme_source: str = "unigram",
    junction: str = "none",
) -> Lexicon:
    return sample_synthetic_world(
        seed,
        n_categories=n_categories,
        p_shared=p_shared,
        rho=rho,
        members_range=(members_lo, members_hi),
        dose_mode=dose_mode,
        match_lengths=match_lengths,
        base_language=base_language,
        morpheme_source=morpheme_source,
        junction=junction,
    )


@FAMILIES.register("f4_latent")
class F4Latent(_BaseFamily):
    """Transferable latent structure: a synthetic world per ``world_seed``; matcher from H54."""

    name = "f4_latent"

    def __init__(
        self,
        *,
        p_shared: float = 0.4,
        rho: float = 0.5,
        n_categories: int = 40,
        members_range: Sequence[int] = (60, 160),
        dose_mode: str = "insert",
        match_lengths: bool = False,
        base_language: str = "english",
        morpheme_source: str = "unigram",
        junction: str = "none",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if dose_mode not in DOSE_MODES:
            raise ValueError(f"dose_mode must be one of {DOSE_MODES}, got {dose_mode!r}")
        if base_language not in BASE_LANGUAGES:
            raise ValueError(f"base_language must be one of {BASE_LANGUAGES}, got {base_language!r}")
        if morpheme_source not in MORPHEME_SOURCES:
            raise ValueError(f"morpheme_source must be one of {MORPHEME_SOURCES}, got {morpheme_source!r}")
        check_junction(junction, dose_mode, morpheme_source)
        self._p_shared = float(p_shared)
        self._rho = float(rho)
        self._n_categories = int(n_categories)
        self._members = (int(members_range[0]), int(members_range[1]))
        self._dose_mode = dose_mode
        self._match_lengths = bool(match_lengths)
        self._base_language = base_language
        self._morpheme_source = morpheme_source
        self._junction = junction

    def _is_v1_world(self) -> bool:
        return (
            self._dose_mode == "insert"
            and not self._match_lengths
            and self._base_language == "english"
            and self._morpheme_source == "unigram"
        )

    def _lexicon(self, world_seed: int) -> Lexicon:
        if self._is_v1_world():
            return _cached_world(
                int(world_seed), self._n_categories, self._p_shared, self._rho, self._members[0], self._members[1]
            )
        return _cached_world(
            int(world_seed),
            self._n_categories,
            self._p_shared,
            self._rho,
            self._members[0],
            self._members[1],
            self._dose_mode,
            self._match_lengths,
            self._base_language,
            self._morpheme_source,
            self._junction,
        )

    def _draw_matcher(self, rng: np.random.Generator) -> MatcherSpec:
        return _draw_from_grid(rng)

    def _extra_meta(self, world_seed: int, lexicon: Lexicon, counts: dict[str, int]) -> dict[str, Any]:
        world: dict[str, Any] = {
            "seed": int(world_seed),
            "p_shared": self._p_shared,
            "rho": self._rho,
            "n_categories": self._n_categories,
            "morphemes": list(lexicon.hidden["morphemes"]),
        }
        if not self._is_v1_world():
            world["dose_mode"] = self._dose_mode
            world["match_lengths"] = self._match_lengths
            world["base_language"] = self._base_language
        if self._morpheme_source != "unigram":
            world["morpheme_source"] = self._morpheme_source
        if self._junction != "none":
            world["junction"] = self._junction
        return {"world": world}
