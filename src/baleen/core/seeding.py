"""Deterministic seed derivation and stable hashing.

Never use Python's built-in ``hash()`` for anything persisted or fed into features: it is
randomized per process via PYTHONHASHSEED. Everything here uses blake2b.
"""

from __future__ import annotations

import hashlib

import numpy as np

_SEP = b"\x1f"
_MASK63 = (1 << 63) - 1


def _digest(parts: tuple[object, ...], digest_size: int) -> bytes:
    h = hashlib.blake2b(digest_size=digest_size)
    first = True
    for part in parts:
        if not first:
            h.update(_SEP)
        h.update(str(part).encode("utf-8"))
        first = False
    return h.digest()


def derive_seed(root: int, *keys: str | int) -> int:
    """A stable 63-bit seed derived from a root seed and a path of keys."""
    return int.from_bytes(_digest((root, *keys), 8), "little") & _MASK63


def make_rng(root: int, *keys: str | int) -> np.random.Generator:
    """A numpy Generator seeded from ``derive_seed(root, *keys)``."""
    return np.random.default_rng(derive_seed(root, *keys))


def stable_hash(*parts: object) -> int:
    """A stable non-negative 63-bit integer hash of the given parts (for feature hashing)."""
    return int.from_bytes(_digest(parts, 8), "little") & _MASK63


def stable_hex(*parts: object, n_bytes: int = 8) -> str:
    """A stable hex digest of the given parts (for ids)."""
    return _digest(parts, n_bytes).hex()
