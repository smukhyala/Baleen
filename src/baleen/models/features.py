"""Sparse, hash-stable features for candidate strings and question contexts.

Every hashed feature goes through ``baleen.core.seeding.stable_hash`` (blake2b), never the
built-in ``hash()``, so feature matrices are identical across ``PYTHONHASHSEED`` values.
Features are a pure function of the input, so per-string rows are memoized.

String block layout (``StringFeaturizer``), in column order:

1. length one-hot, lengths ``0..max_length`` (longer strings share the last bucket)
2. character counts: 26 lowercase letters plus one "other" bucket
3. hashed boundary-marked character 1-3-grams of ``"^" + s + "$"`` (counts)
4. hashed prefixes and suffixes of length 1-3 (indicators)
5. hashed consonant/vowel pattern of the whole string (``bonos`` -> ``CVCVC``)
6. maximum run length of a repeated character, then vowel ratio

Strings are featurized as given (no case folding): any normalization is a hypothesis about
the hidden matcher, and the model should learn it rather than assume it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from baleen.core.seeding import stable_hash

VOWELS = "aeiou"
LETTERS = "abcdefghijklmnopqrstuvwxyz"
N_CHAR_COUNTS = len(LETTERS) + 1
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ROW_CACHE_LIMIT = 1 << 18


@lru_cache(maxsize=1 << 20)
def hashed_bucket(tag: str, token: str, n_buckets: int) -> int:
    """Stable bucket of ``token`` within a tagged hash space of ``n_buckets``."""
    return stable_hash(tag, token) % n_buckets


def cv_pattern(s: str) -> str:
    """``V`` for a vowel, ``C`` for any other a-z letter, ``O`` for anything else."""
    out = []
    for ch in s:
        if ch in VOWELS:
            out.append("V")
        elif ch in LETTERS:
            out.append("C")
        else:
            out.append("O")
    return "".join(out)


def max_run_length(s: str) -> int:
    best = 0
    run = 0
    previous = ""
    for ch in s:
        if ch == previous:
            run += 1
        else:
            run = 1
            previous = ch
        if run > best:
            best = run
    return best


def vowel_ratio(s: str) -> float:
    if len(s) == 0:
        return 0.0
    count = 0
    for ch in s:
        if ch in VOWELS:
            count += 1
    return count / len(s)


def _rows_to_csr(rows: Sequence[tuple[np.ndarray, np.ndarray]], n_cols: int) -> sp.csr_matrix:
    indptr = np.zeros(len(rows) + 1, dtype=np.int64)
    index_parts = []
    value_parts = []
    position = 0
    for i, (indices, values) in enumerate(rows):
        index_parts.append(indices)
        value_parts.append(values)
        position += len(indices)
        indptr[i + 1] = position
    if position == 0:
        indices_all = np.zeros(0, dtype=np.int32)
        values_all = np.zeros(0, dtype=np.float64)
    else:
        indices_all = np.concatenate(index_parts)
        values_all = np.concatenate(value_parts)
    matrix = sp.csr_matrix((values_all, indices_all, indptr), shape=(len(rows), n_cols))
    matrix.has_sorted_indices = True
    return matrix


def _sorted_row(accumulated: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
    keys = sorted(accumulated)
    indices = np.array(keys, dtype=np.int32)
    values = np.empty(len(keys), dtype=np.float64)
    for i, key in enumerate(keys):
        values[i] = accumulated[key]
    return indices, values


class StringFeaturizer:
    """Sparse character-level features of a candidate string (see module docstring)."""

    def __init__(
        self,
        max_length: int = 16,
        n_ngram_buckets: int = 4096,
        n_affix_buckets: int = 1024,
        n_cv_buckets: int = 256,
    ) -> None:
        if max_length < 1 or n_ngram_buckets < 1 or n_affix_buckets < 1 or n_cv_buckets < 1:
            raise ValueError("featurizer dimensions must be positive")
        self.max_length = max_length
        self.n_ngram_buckets = n_ngram_buckets
        self.n_affix_buckets = n_affix_buckets
        self.n_cv_buckets = n_cv_buckets
        self.length_offset = 0
        self.count_offset = max_length + 1
        self.ngram_offset = self.count_offset + N_CHAR_COUNTS
        self.affix_offset = self.ngram_offset + n_ngram_buckets
        self.cv_offset = self.affix_offset + n_affix_buckets
        self.numeric_offset = self.cv_offset + n_cv_buckets
        self.n_features = self.numeric_offset + 2
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def config(self) -> tuple[int, int, int, int]:
        return (self.max_length, self.n_ngram_buckets, self.n_affix_buckets, self.n_cv_buckets)

    def row(self, s: str) -> tuple[np.ndarray, np.ndarray]:
        """Sorted column indices and values for one string (memoized)."""
        cached = self._cache.get(s)
        if cached is not None:
            return cached
        acc: dict[int, float] = {}

        length_index = self.length_offset + min(len(s), self.max_length)
        acc[length_index] = 1.0

        for ch in s:
            position = LETTERS.find(ch)
            if position < 0:
                position = len(LETTERS)
            column = self.count_offset + position
            acc[column] = acc.get(column, 0.0) + 1.0

        padded = "^" + s + "$"
        for n in (1, 2, 3):
            for start in range(len(padded) - n + 1):
                gram = padded[start : start + n]
                column = self.ngram_offset + hashed_bucket("ngram", gram, self.n_ngram_buckets)
                acc[column] = acc.get(column, 0.0) + 1.0

        for k in (1, 2, 3):
            if len(s) >= k:
                prefix_column = self.affix_offset + hashed_bucket("prefix", s[:k], self.n_affix_buckets)
                acc[prefix_column] = acc.get(prefix_column, 0.0) + 1.0
                suffix_column = self.affix_offset + hashed_bucket("suffix", s[-k:], self.n_affix_buckets)
                acc[suffix_column] = acc.get(suffix_column, 0.0) + 1.0

        cv_column = self.cv_offset + hashed_bucket("cv", cv_pattern(s), self.n_cv_buckets)
        acc[cv_column] = acc.get(cv_column, 0.0) + 1.0

        run = float(max_run_length(s))
        if run != 0.0:
            acc[self.numeric_offset] = run
        ratio = vowel_ratio(s)
        if ratio != 0.0:
            acc[self.numeric_offset + 1] = ratio

        result = _sorted_row(acc)
        if len(self._cache) >= _ROW_CACHE_LIMIT:
            self._cache.clear()
        self._cache[s] = result
        return result

    def transform(self, strings: Sequence[str]) -> sp.csr_matrix:
        rows = []
        for s in strings:
            rows.append(self.row(s))
        return _rows_to_csr(rows, self.n_features)


class ContextFeaturizer:
    """Hashed binary bag of lowercase alphanumeric words over ``question_text``."""

    def __init__(self, n_buckets: int = 512) -> None:
        if n_buckets < 1:
            raise ValueError("n_buckets must be positive")
        self.n_buckets = n_buckets
        self.n_features = n_buckets
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def row(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        tokens: dict[str, None] = {}
        for token in _TOKEN_RE.findall(text.lower()):
            tokens[token] = None
        acc: dict[int, float] = {}
        for token in tokens:
            column = hashed_bucket("ctx", token, self.n_buckets)
            acc[column] = acc.get(column, 0.0) + 1.0
        result = _sorted_row(acc)
        if len(self._cache) >= _ROW_CACHE_LIMIT:
            self._cache.clear()
        self._cache[text] = result
        return result

    def transform(self, texts: Sequence[str]) -> sp.csr_matrix:
        rows = []
        for text in texts:
            rows.append(self.row(text))
        return _rows_to_csr(rows, self.n_features)


class JointFeaturizer:
    """String features, optionally followed by a context block.

    With ``context=None`` the featurizer has no context block at all and never looks at
    question text (the ``use_context=False`` ablation). With a context featurizer but no texts
    (a context-marginal prediction), the context block is all zeros.
    """

    def __init__(self, string: StringFeaturizer, context: ContextFeaturizer | None) -> None:
        self.string = string
        self.context = context
        self.n_features = string.n_features
        if context is not None:
            self.n_features += context.n_features

    def transform(self, strings: Sequence[str], texts: Sequence[str] | None) -> sp.csr_matrix:
        string_part = self.string.transform(strings)
        if self.context is None:
            return string_part
        if texts is None:
            context_part = sp.csr_matrix((len(strings), self.context.n_features), dtype=np.float64)
        else:
            if len(texts) != len(strings):
                raise ValueError("texts must align with strings")
            context_part = self.context.transform(texts)
        return sp.hstack([string_part, context_part], format="csr")
