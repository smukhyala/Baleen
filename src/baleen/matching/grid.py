"""The discrete hypothesis space H54 and the metrics deliberately left outside it.

H54 = metric {levenshtein, osa, partial} x normalizer set {(), (case, whitespace),
(case, whitespace, article, plural)} x threshold {strict, medium, loose} x collision
{nearest_then_frequent, frequency_weighted}. ``f3_mixed``/``f4_latent`` draw their hidden
matcher from it; ``f3_misspec`` uses one of ``MISSPEC_METRICS`` instead.
"""

from __future__ import annotations

from baleen.matching.matcher import MatcherSpec

GRID_METRICS: tuple[str, ...] = ("levenshtein", "osa", "partial")
GRID_NORMALIZER_SETS: tuple[tuple[str, ...], ...] = (
    (),
    ("case", "whitespace"),
    ("case", "whitespace", "article", "plural"),
)
GRID_THRESHOLDS: tuple[str, ...] = ("strict", "medium", "loose")
GRID_COLLISIONS: tuple[str, ...] = ("nearest_then_frequent", "frequency_weighted")
MISSPEC_METRICS: tuple[str, ...] = ("keyboard", "prefix_weighted", "phonetic")


def hypothesis_grid() -> list[MatcherSpec]:
    """The 54 grid specs in a fixed order (metric, normalizers, threshold, collision)."""
    grid: list[MatcherSpec] = []
    for metric in GRID_METRICS:
        for normalizers in GRID_NORMALIZER_SETS:
            for threshold in GRID_THRESHOLDS:
                for collision in GRID_COLLISIONS:
                    grid.append(
                        MatcherSpec(
                            metric=metric,
                            normalizers=normalizers,
                            threshold=threshold,
                            collision=collision,
                        )
                    )
    return grid
