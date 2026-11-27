"""Calibration diagnostics for predicted probabilities (acceptance, high-score).

Bins are equal-width on [0, 1]; bin ``b`` holds ``b/bins <= p < (b+1)/bins`` and ``p == 1``
falls in the last bin. ECE is the sample-weighted mean absolute gap between mean prediction
and observed frequency per bin. Empty input gives NaN (undefined), not 0.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

ArrayLike = np.ndarray | Sequence[float] | Sequence[bool]


def _validate(p: ArrayLike, y: ArrayLike, bins: int) -> tuple[np.ndarray, np.ndarray]:
    probs = np.asarray(p, dtype=np.float64)
    labels = np.asarray(y, dtype=np.float64)
    if probs.ndim != 1 or probs.shape != labels.shape:
        raise ValueError("p and y must be 1-d arrays of equal length")
    if bins < 1:
        raise ValueError("bins must be at least 1")
    if probs.size > 0:
        if not np.all(np.isfinite(probs)) or probs.min() < 0.0 or probs.max() > 1.0:
            raise ValueError("p must contain probabilities in [0, 1]")
    return probs, labels


def _bin_stats(probs: np.ndarray, labels: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    index = np.minimum((probs * bins).astype(np.int64), bins - 1)
    counts = np.bincount(index, minlength=bins).astype(np.float64)
    sum_p = np.bincount(index, weights=probs, minlength=bins)
    sum_y = np.bincount(index, weights=labels, minlength=bins)
    return counts, sum_p, sum_y


def ece(p: ArrayLike, y: ArrayLike, bins: int = 10) -> float:
    """Expected calibration error with ``bins`` equal-width bins."""
    probs, labels = _validate(p, y, bins)
    n = probs.shape[0]
    if n == 0:
        return float("nan")
    _, sum_p, sum_y = _bin_stats(probs, labels, bins)
    return float(np.abs(sum_p - sum_y).sum() / n)


def reliability_table(p: ArrayLike, y: ArrayLike, bins: int = 10) -> list[dict[str, float]]:
    """One row per bin: ``bin_lo, bin_hi, n, mean_pred, frac_pos`` (NaN means for empty bins)."""
    probs, labels = _validate(p, y, bins)
    counts, sum_p, sum_y = _bin_stats(probs, labels, bins)
    table: list[dict[str, float]] = []
    for b in range(bins):
        n_b = counts[b]
        mean_pred = float("nan")
        frac_pos = float("nan")
        if n_b > 0:
            mean_pred = float(sum_p[b] / n_b)
            frac_pos = float(sum_y[b] / n_b)
        table.append(
            {
                "bin_lo": b / bins,
                "bin_hi": (b + 1) / bins,
                "n": int(n_b),
                "mean_pred": mean_pred,
                "frac_pos": frac_pos,
            }
        )
    return table
