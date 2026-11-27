"""Word-frequency prior used for obscurity rewards and frequency-based collision rules.

Source: ``wordfreq`` (data CC-BY-SA 4.0), English, Zipf scale (log10 occurrences per billion
words). Unknown words have Zipf 0 and are treated as the most obscure.

**Multiword rule.** ``wordfreq.zipf_frequency`` on a phrase returns roughly the frequency of
its rarest token, so "blue cheese" (4.46) would look commoner than "cheddar" (3.29). We use

    phrase_zipf(t_1 ... t_n) = max(0, min_i zipf(t_i) - MULTIWORD_PENALTY * (n - 1))

with ``MULTIWORD_PENALTY = 1.5``: each extra token makes the phrase ~30x rarer than its rarest
token. This is a heuristic, not a measured phrase frequency. Its guaranteed properties (tested):
a phrase is never more frequent than any of its tokens, adding a token strictly lowers the
value (until the floor at 0), and any unknown token makes the whole phrase Zipf 0.
"""

from __future__ import annotations

from functools import lru_cache

from wordfreq import zipf_frequency

MULTIWORD_PENALTY = 1.5
LANGUAGE = "en"


@lru_cache(maxsize=200_000)
def token_zipf(token: str) -> float:
    """wordfreq Zipf frequency of a single token (0 when unknown)."""
    return float(zipf_frequency(token, LANGUAGE))


def phrase_zipf(text: str) -> float:
    """Zipf frequency of a (possibly multiword) phrase under the documented rule."""
    tokens = text.split()
    if not tokens:
        return 0.0
    lowest: float | None = None
    for token in tokens:
        value = token_zipf(token)
        if lowest is None or value < lowest:
            lowest = value
    assert lowest is not None
    if lowest <= 0.0:
        return 0.0
    value = lowest - MULTIWORD_PENALTY * (len(tokens) - 1)
    if value < 0.0:
        return 0.0
    return value
