"""Candidate construction and the input-string alphabet."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from baleen.core.seeding import stable_hex
from baleen.core.types import Candidate

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
DEFAULT_MIN_LEN = 3
DEFAULT_MAX_LEN = 8
_ALPHABET_SET = frozenset(ALPHABET)


def make_candidate(string: str, origin: str, parents: Sequence[str] = ()) -> Candidate:
    """A candidate whose ``cid`` is a stable hash of (string, origin, *parent cids)."""
    parent_ids = tuple(parents)
    return Candidate(
        string=string,
        origin=origin,
        parent_ids=parent_ids,
        cid=stable_hex(string, origin, *parent_ids),
    )


def is_valid_string(string: str, min_len: int, max_len: int) -> bool:
    """True when ``string`` uses only ``a-z`` and has length in [min_len, max_len]."""
    if len(string) < min_len or len(string) > max_len:
        return False
    for ch in string:
        if ch not in _ALPHABET_SET:
            return False
    return True


def check_length_bounds(min_len: int, max_len: int) -> None:
    if min_len < 1:
        raise ValueError(f"min_len must be >= 1, got {min_len}")
    if max_len < min_len:
        raise ValueError(f"max_len {max_len} < min_len {min_len}")


def random_letters(rng: np.random.Generator, k: int) -> str:
    """``k`` uniform random letters from the alphabet."""
    codes = rng.integers(0, len(ALPHABET), size=k)
    letters = []
    for code in codes:
        letters.append(ALPHABET[int(code)])
    return "".join(letters)


def codes_to_string(codes: np.ndarray) -> str:
    """Letter codes 0..25 to a lowercase string."""
    return (codes.astype(np.uint8) + ord("a")).tobytes().decode("ascii")
