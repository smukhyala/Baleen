"""Character n-gram generator with add-k smoothing.

The model is fitted ONLY on strings the agent itself has evaluated (e.g. CEM elites). It
never sees answers. Strings are padded with ``order - 1`` start symbols and terminated with
an end symbol, so the model also learns a length distribution, which is truncated to
[min_len, max_len] at sampling time.
"""

from __future__ import annotations

from collections.abc import Sequence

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

_N_LETTERS = len(ALPHABET)
_START = _N_LETTERS  # context-only symbol
_END = _N_LETTERS  # output-only symbol
_BASE = _N_LETTERS + 1
_N_OUT = _N_LETTERS + 1
_MAX_ORDER = 4


@GENERATORS.register("ngram")
class NGramGenerator(Generator):
    """An order-``order`` character model: P(next | previous order-1 symbols), add-k smoothed."""

    name = "ngram"

    def __init__(
        self,
        order: int = 3,
        add_k: float = 0.5,
        min_len: int = DEFAULT_MIN_LEN,
        max_len: int = DEFAULT_MAX_LEN,
    ) -> None:
        if order < 1 or order > _MAX_ORDER:
            raise ValueError(f"order must be in 1..{_MAX_ORDER}, got {order}")
        if add_k <= 0.0:
            raise ValueError(f"add_k must be > 0, got {add_k}")
        check_length_bounds(min_len, max_len)
        self.order = order
        self.add_k = float(add_k)
        self.min_len = min_len
        self.max_len = max_len
        self.n_contexts = _BASE ** (order - 1)
        self._start_context = self.n_contexts - 1  # every position holds the start symbol
        self._shift = _BASE ** max(order - 2, 0)
        self.probs = np.full((self.n_contexts, _N_OUT), 1.0 / _N_OUT)
        self.n_fits = 0

    def _advance(self, context: np.ndarray | int, code: np.ndarray | int) -> np.ndarray | int:
        if self.order == 1:
            return context * 0
        return (context % self._shift) * _BASE + code

    def fit(self, strings: Sequence[str], weights: Sequence[float], blend: float = 1.0) -> None:
        """Re-estimate from weighted strings; ``blend`` mixes new and old tables (CEM smoothing)."""
        if len(strings) != len(weights):
            raise ValueError("strings and weights must have equal length")
        if blend <= 0.0 or blend > 1.0:
            raise ValueError(f"blend must be in (0, 1], got {blend}")
        counts = np.zeros((self.n_contexts, _N_OUT))
        for s, w in zip(strings, weights, strict=True):
            weight = float(w)
            if weight < 0.0 or not np.isfinite(weight):
                raise ValueError(f"weights must be finite and non-negative, got {w}")
            context = self._start_context
            for ch in s:
                code = ALPHABET.find(ch)
                if code < 0:
                    raise ValueError(f"string {s!r} has a character outside a-z")
                counts[context, code] += weight
                context = int(self._advance(context, code))
            counts[context, _END] += weight
        totals = counts.sum(axis=1, keepdims=True)
        estimate = (counts + self.add_k) / (totals + self.add_k * _N_OUT)
        self.probs = blend * estimate + (1.0 - blend) * self.probs
        self.n_fits += 1

    def propose(self, n: int, rng: np.random.Generator) -> list[Candidate]:
        if n <= 0:
            return []
        codes = np.zeros((n, self.max_len), dtype=np.int64)
        lengths = np.full(n, self.max_len, dtype=np.int64)
        contexts = np.full(n, self._start_context, dtype=np.int64)
        active = np.arange(n)
        for t in range(self.max_len):
            if len(active) == 0:
                break
            rows = self.probs[contexts[active]].copy()
            if t < self.min_len:
                rows[:, _END] = 0.0
            cumulative = rows.cumsum(axis=1)
            u = rng.random(len(active)) * cumulative[:, -1]
            choice = np.argmax(cumulative > u[:, None], axis=1)
            ended = choice == _END
            lengths[active[ended]] = t
            keep = ~ended
            still = active[keep]
            codes[still, t] = choice[keep]
            contexts[still] = self._advance(contexts[still], choice[keep])
            active = still
        out = []
        for i in range(n):
            out.append(make_candidate(codes_to_string(codes[i, : int(lengths[i])]), "ngram"))
        return out
