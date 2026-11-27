"""Random string generators: uniform (random or length-stratified) and letter-frequency weighted.

Neither generator ever looks at an answer pool. The frequency table is a published constant.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from baleen.core.interfaces import Generator
from baleen.core.registry import GENERATORS
from baleen.core.types import Candidate
from baleen.generators.candidate import (
    ALPHABET,
    DEFAULT_MAX_LEN,
    DEFAULT_MIN_LEN,
    check_length_bounds,
    codes_to_string,
    make_candidate,
)

# Relative frequency (%) of letters in general English text. Source: R. Lewand (2000),
# "Cryptological Mathematics", as tabulated in the Wikipedia article "Letter frequency".
# Hardcoded on purpose: this is NEVER derived from any answer pool or lexicon in this repo.
ENGLISH_LETTER_FREQ: dict[str, float] = {
    "a": 8.167,
    "b": 1.492,
    "c": 2.782,
    "d": 4.253,
    "e": 12.702,
    "f": 2.228,
    "g": 2.015,
    "h": 6.094,
    "i": 6.966,
    "j": 0.153,
    "k": 0.772,
    "l": 4.025,
    "m": 2.406,
    "n": 6.749,
    "o": 7.507,
    "p": 1.929,
    "q": 0.095,
    "r": 5.987,
    "s": 6.327,
    "t": 9.056,
    "u": 2.758,
    "v": 0.978,
    "w": 2.360,
    "x": 0.150,
    "y": 1.974,
    "z": 0.074,
}

LengthMode = Literal["random", "stratified"]


def letter_probabilities() -> np.ndarray:
    """The frequency table as a probability vector aligned with ``ALPHABET``."""
    values = []
    for ch in ALPHABET:
        values.append(ENGLISH_LETTER_FREQ[ch])
    probs = np.array(values, dtype=float)
    return probs / probs.sum()


def _random_lengths(rng: np.random.Generator, n: int, min_len: int, max_len: int) -> np.ndarray:
    return rng.integers(min_len, max_len + 1, size=n)


def _stratified_lengths(rng: np.random.Generator, n: int, min_len: int, max_len: int) -> np.ndarray:
    """Equal counts per length; the n mod L leftover lengths are chosen at random. Shuffled."""
    n_lengths = max_len - min_len + 1
    counts = np.full(n_lengths, n // n_lengths, dtype=int)
    remainder = n % n_lengths
    if remainder > 0:
        extra = rng.choice(n_lengths, size=remainder, replace=False)
        counts[extra] += 1
    lengths = np.repeat(np.arange(min_len, max_len + 1), counts)
    return rng.permutation(lengths)


def _build(codes: np.ndarray, lengths: np.ndarray, origin: str) -> list[Candidate]:
    out = []
    for i in range(len(lengths)):
        out.append(make_candidate(codes_to_string(codes[i, : int(lengths[i])]), origin))
    return out


@GENERATORS.register("uniform")
class UniformGenerator(Generator):
    """Uniform random letters; length uniform in [min_len, max_len] or exactly stratified."""

    name = "uniform"

    def __init__(
        self,
        min_len: int = DEFAULT_MIN_LEN,
        max_len: int = DEFAULT_MAX_LEN,
        length_mode: LengthMode = "random",
    ) -> None:
        check_length_bounds(min_len, max_len)
        if length_mode != "random" and length_mode != "stratified":
            raise ValueError(f"length_mode must be 'random' or 'stratified', got {length_mode!r}")
        self.min_len = min_len
        self.max_len = max_len
        self.length_mode = length_mode
        self.origin = "uniform" if length_mode == "random" else "uniform_stratified"

    def propose(self, n: int, rng: np.random.Generator) -> list[Candidate]:
        if n <= 0:
            return []
        if self.length_mode == "stratified":
            lengths = _stratified_lengths(rng, n, self.min_len, self.max_len)
        else:
            lengths = _random_lengths(rng, n, self.min_len, self.max_len)
        codes = rng.integers(0, len(ALPHABET), size=(n, self.max_len))
        return _build(codes, lengths, self.origin)


@GENERATORS.register("freq_weighted")
class FreqWeightedGenerator(Generator):
    """Letters drawn i.i.d. from the English letter-frequency table; length uniform."""

    name = "freq_weighted"

    def __init__(self, min_len: int = DEFAULT_MIN_LEN, max_len: int = DEFAULT_MAX_LEN) -> None:
        check_length_bounds(min_len, max_len)
        self.min_len = min_len
        self.max_len = max_len
        self.probs = letter_probabilities()

    def propose(self, n: int, rng: np.random.Generator) -> list[Candidate]:
        if n <= 0:
            return []
        lengths = _random_lengths(rng, n, self.min_len, self.max_len)
        codes = rng.choice(len(ALPHABET), size=(n, self.max_len), p=self.probs)
        return _build(codes, lengths, "freq_weighted")
