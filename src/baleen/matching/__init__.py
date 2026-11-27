"""Pure matching library: normalizers, distances, frequency prior, composable matchers.

It never imports hidden truth or environments; its result type is ``MatchResult``.
"""

from baleen.matching.matcher import (
    FREQUENCY_LAMBDA,
    Matcher,
    MatcherSpec,
    MatchResult,
    SurfaceIndex,
)

__all__ = ["FREQUENCY_LAMBDA", "Matcher", "MatcherSpec", "MatchResult", "SurfaceIndex"]
