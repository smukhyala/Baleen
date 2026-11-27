"""Mutation operators in input-string space.

Every operator takes ``Candidate``s and returns a new ``Candidate`` whose ``parent_ids`` are
the parents' cids and whose ``origin`` names the operator actually applied (``mut:<op>``).
Outputs always use the alphabet ``a-z`` and stay within [min_len, max_len]. When an operator
cannot apply (insert at max length, delete at min length, transpose with no distinct
adjacent pair), it falls back to ``substitute`` and the origin says so.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from baleen.core.types import Candidate
from baleen.generators.candidate import (
    ALPHABET,
    DEFAULT_MAX_LEN,
    DEFAULT_MIN_LEN,
    make_candidate,
    random_letters,
)

MUTATION_OPS: tuple[str, ...] = (
    "substitute",
    "insert",
    "delete",
    "transpose",
    "replace_prefix",
    "replace_suffix",
)


def _child(string: str, op: str, parents: Sequence[Candidate]) -> Candidate:
    parent_ids = []
    for parent in parents:
        parent_ids.append(parent.cid)
    return make_candidate(string, f"mut:{op}", parent_ids)


def _different_letter(rng: np.random.Generator, old: str) -> str:
    code = int(rng.integers(0, len(ALPHABET) - 1))
    old_code = ALPHABET.index(old)
    if code >= old_code:
        code += 1
    return ALPHABET[code]


def _different_letters(rng: np.random.Generator, old: str) -> str:
    new = random_letters(rng, len(old))
    while new == old:
        new = random_letters(rng, len(old))
    return new


def substitute(
    c: Candidate,
    rng: np.random.Generator,
    *,
    min_len: int = DEFAULT_MIN_LEN,
    max_len: int = DEFAULT_MAX_LEN,
) -> Candidate:
    """Replace one character with a different letter."""
    s = c.string
    pos = int(rng.integers(0, len(s)))
    new = s[:pos] + _different_letter(rng, s[pos]) + s[pos + 1 :]
    return _child(new, "substitute", (c,))


def insert(
    c: Candidate,
    rng: np.random.Generator,
    *,
    min_len: int = DEFAULT_MIN_LEN,
    max_len: int = DEFAULT_MAX_LEN,
) -> Candidate:
    """Insert one random letter at a random position (falls back to substitute at max_len)."""
    s = c.string
    if len(s) >= max_len:
        return substitute(c, rng, min_len=min_len, max_len=max_len)
    pos = int(rng.integers(0, len(s) + 1))
    new = s[:pos] + random_letters(rng, 1) + s[pos:]
    return _child(new, "insert", (c,))


def delete(
    c: Candidate,
    rng: np.random.Generator,
    *,
    min_len: int = DEFAULT_MIN_LEN,
    max_len: int = DEFAULT_MAX_LEN,
) -> Candidate:
    """Delete one character (falls back to substitute at min_len)."""
    s = c.string
    if len(s) <= min_len:
        return substitute(c, rng, min_len=min_len, max_len=max_len)
    pos = int(rng.integers(0, len(s)))
    new = s[:pos] + s[pos + 1 :]
    return _child(new, "delete", (c,))


def transpose(
    c: Candidate,
    rng: np.random.Generator,
    *,
    min_len: int = DEFAULT_MIN_LEN,
    max_len: int = DEFAULT_MAX_LEN,
) -> Candidate:
    """Swap two adjacent, different characters (falls back to substitute if none differ)."""
    s = c.string
    positions = []
    for i in range(len(s) - 1):
        if s[i] != s[i + 1]:
            positions.append(i)
    if not positions:
        return substitute(c, rng, min_len=min_len, max_len=max_len)
    i = positions[int(rng.integers(0, len(positions)))]
    new = s[:i] + s[i + 1] + s[i] + s[i + 2 :]
    return _child(new, "transpose", (c,))


def replace_prefix(
    c: Candidate,
    rng: np.random.Generator,
    k: int = 1,
    *,
    min_len: int = DEFAULT_MIN_LEN,
    max_len: int = DEFAULT_MAX_LEN,
) -> Candidate:
    """Replace the first ``k`` characters with ``k`` new random letters (length-preserving)."""
    s = c.string
    k = max(1, min(k, len(s)))
    new = _different_letters(rng, s[:k]) + s[k:]
    return _child(new, "replace_prefix", (c,))


def replace_suffix(
    c: Candidate,
    rng: np.random.Generator,
    k: int = 1,
    *,
    min_len: int = DEFAULT_MIN_LEN,
    max_len: int = DEFAULT_MAX_LEN,
) -> Candidate:
    """Replace the last ``k`` characters with ``k`` new random letters (length-preserving)."""
    s = c.string
    k = max(1, min(k, len(s)))
    new = s[: len(s) - k] + _different_letters(rng, s[len(s) - k :])
    return _child(new, "replace_suffix", (c,))


def crossover(
    a: Candidate,
    b: Candidate,
    rng: np.random.Generator,
    *,
    min_len: int = DEFAULT_MIN_LEN,
    max_len: int = DEFAULT_MAX_LEN,
) -> Candidate:
    """One-point crossover with independent cut points: a proper head of ``a`` + a proper tail of ``b``."""
    cuts: list[tuple[int, int]] = []
    for i in range(1, len(a.string)):
        for j in range(1, len(b.string)):
            length = i + len(b.string) - j
            if min_len <= length <= max_len:
                cuts.append((i, j))
    if not cuts:
        return substitute(a, rng, min_len=min_len, max_len=max_len)
    i, j = cuts[int(rng.integers(0, len(cuts)))]
    return _child(a.string[:i] + b.string[j:], "crossover", (a, b))


_UnaryOp = Callable[..., Candidate]
_UNARY: dict[str, _UnaryOp] = {
    "substitute": substitute,
    "insert": insert,
    "delete": delete,
    "transpose": transpose,
}


def mutate(
    c: Candidate,
    rng: np.random.Generator,
    *,
    ops: Sequence[str] = MUTATION_OPS,
    min_len: int = DEFAULT_MIN_LEN,
    max_len: int = DEFAULT_MAX_LEN,
    max_affix: int = 3,
) -> Candidate:
    """Apply one operator drawn uniformly from ``ops``; affix length k ~ U{1..min(max_affix, len-1)}."""
    for op in ops:
        if op not in MUTATION_OPS:
            raise KeyError(f"unknown mutation operator '{op}'. Known: {list(MUTATION_OPS)}")
    op = ops[int(rng.integers(0, len(ops)))]
    if op == "replace_prefix" or op == "replace_suffix":
        k_max = max(1, min(max_affix, len(c.string) - 1))
        k = int(rng.integers(1, k_max + 1))
        if op == "replace_prefix":
            return replace_prefix(c, rng, k, min_len=min_len, max_len=max_len)
        return replace_suffix(c, rng, k, min_len=min_len, max_len=max_len)
    return _UNARY[op](c, rng, min_len=min_len, max_len=max_len)
