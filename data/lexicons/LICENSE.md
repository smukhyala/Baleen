# Data licenses: `data/lexicons/`

## `oewn_categories.jsonl` and `oewn_categories.meta.json`

These files are **derived data**, produced deterministically by `scripts/build_lexicon.py`.

### Lexical source: Open English WordNet

- Source: Open English WordNet, lexicon id/version `oewn:2024`, downloaded with the `wn` Python package (version 1.1.1).
- Project: https://en-word.net/
- License: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- Attribution: Open English WordNet, by the Open English WordNet team. It builds on Princeton WordNet 3.0 (© Princeton University).
- Changes we made:
  - We selected 60 noun categories using the rule documented in `src/baleen/environments/lexicon.py`.
  - We normalized lemmas (lowercase, `_` → space, `[a-z ]` only, length 3–20).
  - Each closure synset became one member: its most frequent lemma is the canonical, and its other lemmas are aliases.
  - Duplicate surfaces were removed.

### Frequency values: wordfreq

- Every member's `zipf` field is computed from `wordfreq` data, version 3.1.1, through `baleen.matching.frequency.phrase_zipf`.
- Single words use `wordfreq.zipf_frequency(word, "en")` directly.
- Multiword phrases use min-over-tokens minus 1.5 per extra token. This is our heuristic, not a wordfreq value.
- Project: https://github.com/rspeer/wordfreq
- License: the wordfreq data is CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/); the wordfreq code is Apache 2.0.
- Attribution: wordfreq by Robyn Speer, which aggregates several corpora. See the wordfreq README for the full list of upstream sources and their credits.

### License of the derived files

The `zipf` values are adapted from wordfreq data under CC BY-SA 4.0. To honor its ShareAlike term, `oewn_categories.jsonl` and `oewn_categories.meta.json` are distributed under **CC BY-SA 4.0**, with the attributions above. CC BY 4.0 material from Open English WordNet may be included in a CC BY-SA 4.0 adaptation.

## Synthetic worlds

The F4 synthetic lexicons are generated at run time by `src/baleen/environments/synthetic.py` and are not stored here.

- They are clearly labeled synthetic data (`Lexicon.is_synthetic = True`).
- Their base letter-bigram statistics come from the 5000 most frequent English words in wordfreq 3.1.1, whose data is CC BY-SA 4.0.
