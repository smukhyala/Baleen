"""Synthetic worlds for F4 (transferable latent structure). Clearly labeled synthetic data.

Generative process for ``sample_synthetic_world(seed, n_categories, p_shared, rho)``:

1. A base letter bigram model (start/26 letters/end) is estimated from the 5000 most frequent
   English words in ``wordfreq`` that match ``[a-z]{2,}``, with add-one smoothing. Nothing is
   hand-picked.
2. ``n_morphemes`` (12) shared morphemes of length 2-4 are sampled letter by letter from the
   base model's letter unigram frequencies (distinct). They come from the seed, never from a
   designer, and are recorded only in ``Lexicon.hidden``.
3. Each category gets its own bigram model: every row of the base transition matrix is
   perturbed with ``Dirichlet(concentration * row + 0.01)``.
4. Category size is uniform in ``members_range``. Popularity is Zipf by a random rank:
   ``zipf = ZIPF_TOP - log10(rank)``; obscurity ``o = (rank - 1) / (n - 1)``.
5. Each member contains a shared morpheme with probability
   ``clip(p_shared * (1 - rho + 2 * rho * o), 0, 1)``: the mean over ranks is ``p_shared``
   and ``rho`` in [0, 1] tilts the morphemes toward obscure (high-reward) members. If so, a
   uniformly chosen morpheme is spliced into the sampled word at a uniform position.
6. Words are sampled from the category bigram (length 3-12 before splicing) and are unique
   across the whole world, so categories never share members.

With ``p_shared = 0`` no morpheme is ever planted; any occurrences are chance-level.

**Benchmark-v2 options** (opt-in; the defaults ``dose_mode="insert"``, ``match_lengths=False``,
``base_language="english"``, ``morpheme_source="unigram"``, ``junction="none"`` run the
session-1 code path above unchanged, draw for draw):

- ``dose_mode="replace"``: the morpheme *overwrites* ``len(morpheme)`` characters at a uniform
  position ``[0, len(word) - len(morpheme)]``, so planting never changes a member's length. A
  member is planted only with a morpheme that fits (``len <= len(word)``); if none fits, it
  stays unplanted and ``has_morpheme`` records False.
- ``match_lengths=True``: member ``i`` of category ``c`` draws everything from its own stream
  ``make_rng(seed, "synthetic", "member", c, i)``, in a fixed order: target length ``L`` from the
  category model's exact ``_sample_word`` length law on ``[min_len, max_len]`` (rejection below
  ``min_len``, truncation at ``max_len``), then the uniforms for the plant decision, morpheme
  choice and position (always drawn), then a word of exactly the required length (exact
  backward-conditioned bigram sampling). A uniqueness collision resamples at the same length
  and, for a planted member, redraws the morpheme and position; after 200 planted attempts the
  member is left unplanted (pathological; recorded in ``has_morpheme``). So member
  lengths are identical across ``p_shared`` for a given world seed. Planting is coupled across
  doses (common random numbers): a member planted at a lower dose is planted at every higher
  dose. In ``replace`` mode the base words are also shared across doses, so the worlds differ
  mainly by the overwritten morphemes. Uniqueness resamples break this coupling for short
  members, whose collisions depend on the rest of the world. Measured between ``p_shared = 0``
  and ``0.4`` (3 seeds, 40 categories): unplanted members keep the identical word with
  probability 0.65 at length 3, 0.98 at length 4 and 1.00 at length >= 5. Planted members
  differ from their p = 0 word only inside one morpheme window with probability 0.26 at length
  3, 0.54 at length 4, 0.90 at length 5 and >= 0.99 at length >= 6. In ``insert`` mode the base
  word has length ``L - len(morpheme)`` (>= 1), so the final length is still ``L``.
- ``base_language="random"``: the world's base model is not English. A letter distribution
  ``u ~ Dirichlet(RANDOM_BASE_ALPHA * 1_26)`` is drawn per world seed, each base row's letters are
  ``Dirichlet(RANDOM_BASE_ROW_CONCENTRATION * u + 0.01)``, and the END probabilities are copied
  from the English model (its unigram-weighted letter-row END probability, and its start-row END
  probability), so word lengths stay close to the English worlds. Morphemes are sampled from
  ``u``. This is the null for "English-likeness": an English letter prior has no built-in edge.
  Calibration: ``RANDOM_BASE_ALPHA = 1`` gives letter entropies of about 4.1-4.35 bits (English
  base 4.20); ``RANDOM_BASE_ROW_CONCENTRATION = 20`` gives a unigram-weighted mean row
  KL(row || u) of 0.41 over 20 seeds (range 0.35-0.46; English base 0.43), so the shared bigram
  structure has about English strength. Member letter distributions have KL 0.70-1.41 nats
  (median 0.98, 10 seeds, 40 categories) to the Lewand table that ``freq_weighted`` uses; English
  worlds have 0.04-0.05.
- ``morpheme_source="bigram"`` (f4 v3): the shared morphemes come from the world's base
  letter-pair model instead of letter by letter from its unigram frequencies, so planted
  answers keep English-like letter pairs (with unigram morphemes, planted members score -3.04
  nats per transition under an English letter bigram, against -2.63 for unplanted members;
  ``scripts/f4_dose_diagnostic.py``, replace + match_lengths). Morphemes are infixes, so the first letter is drawn from
  the stationary distribution of the base letter chain (``letter_chain``: letter rows with END
  removed and renormalized), each next letter from that chain, and there is no START or END
  state. Length (uniform on 2-4) and uniqueness are as in the unigram bank. With
  ``base_language="random"`` the chain is the random base's. The two splice junctions are not
  conditioned, so a planted member still has up to two chance-level letter pairs. Session-1
  options plus ``morpheme_source="bigram"`` are routed to the v2 sampler, which then reproduces
  the session-1 draw order (insert on the shared category stream) with the bigram bank. The
  option is recorded in ``hidden["morpheme_source"]`` and as a ``:bigram`` suffix of
  ``Lexicon.source`` only when non-default, so unigram worlds keep their fingerprints.
  Measured effect (``scripts/f4_v3_check.py``, ``results/f4_v3_check/``; replace +
  match_lengths, 20 worlds paired across doses; English scorer fitted to the v2 dev pool):
  planted members score -2.87 nats per transition against -2.64 unplanted (unigram bank:
  -3.07), so the all-member shift from p = 0 to 0.4 halves (-0.081 vs -0.156) but is not zero.
  Transitions inside the morpheme window now score -2.73 (unigram bank -3.51; unplanted
  members -2.65), so the residual is the two unconditioned splice junctions, at -3.35. Uniform and ``freq_weighted`` random-string acceptance on train environments
  stays flat within 0.006 absolute (0.084 and 0.201-0.206); strings from an English letter
  bigram lose 0.006 (0.263 -> 0.258; unigram bank: -0.014). The planted morphemes (length
  >= 3) earn 3.62 per question at p = 0.4, against 1.77 at p = 0 and 1.35 for length-matched
  ``freq_weighted`` strings. Near-duplicate exclusion still rises by 0.036 (content channel).
- ``junction="conditioned"`` (f4 v4; default ``"none"``; needs ``dose_mode="replace"`` and
  ``morpheme_source="bigram"``): after the overwrite, the letter just before and the letter
  just after the morpheme window are Gibbs-resampled from the *category* chain given their two
  neighbours (``_condition_junctions``), so the splice junctions are no longer chance-level.
  The uniforms come from a separate per-member stream ``make_rng(seed, "synthetic", "junction",
  c, i)``, two per attempt, always drawn. So the option never touches an unplanted member or
  shifts any other stream: at ``p_shared = 0`` the world is identical to ``"none"``, unplanted
  members keep their words exactly as under ``"none"`` (only uniqueness collisions change
  them), and a planted member differs from its ``"none"`` twin only in the two flank letters.
  A window at the start or end of the word has no flank on that side, so its START or END
  transition stays unconditioned. Recorded in ``hidden["junction"]`` and as a
  ``:junction-conditioned`` source suffix only when non-default. Measured effect
  (``scripts/f4_v4_check.py``, ``results/f4_v4_check/``; replace + match_lengths + bigram, 20
  worlds paired across doses and junction variants; English scorer fitted to the v2 dev pool):
  letter junctions go from -3.50 to -2.80 nats per transition (unplanted transitions -2.65);
  START/END junctions stay at -2.89; planted members score -2.73 (``"none"``: -2.85; unplanted
  -2.64). The all-member shift from p = 0 to 0.4 falls from -0.078 to -0.033 [-0.041, -0.025],
  so it is not zero. English-bigram probe acceptance shifts -0.0033 (``"none"``: -0.0068),
  ``freq_weighted`` +0.0036, uniform +0.0002. Planted morphemes (length >= 3) still earn 3.51
  per question at p = 0.4 against 1.32 for length-matched ``freq_weighted`` strings. A two-letter
  flank (exact joint conditional) gained only 0.03 nats at the letter junctions in a scratch
  probe, for up to twice as many changed letters, so the flank is one letter.
- Known limitation (``match_lengths``): length is fixed before planting, so at high doses the
  3-letter members run out of unique planted strings (a 2-letter morpheme allows at most 52, a
  3-letter one exactly 1) and fall back to unplanted. At ``p_shared = 0.4`` the realized plant
  share is about 0.26 for 3-letter members, against about 0.40 for longer ones (about 0.37-0.39
  overall). ``hidden["has_morpheme"]`` and ``hidden["planted"]`` record the realized plants.
  Matched worlds also keep more 3-letter members than unmatched ones (mean length 7.17 against
  7.40 at ``p_shared = 0``), because unmatched uniqueness resampling pushes short words away.
- Unmatched ``replace`` still shifts lengths slightly (mean 7.40 -> 7.66 at ``p_shared = 0.4``),
  because short planted words collide more often and are resampled at a new length.

**Near-duplicate exclusion across doses.** Measured with ``baleen.data.splits.component_category_split``
(fractions 0.7/0.15/0.15, against train; 6 world seeds and split seeds, each shared across doses;
40 categories). The table shows the share of test-category members dropped, as mean [min, max]
over worlds, at ``p_shared`` = 0 / 0.15 / 0.4:

| options                               | p = 0               | p = 0.15            | p = 0.4             |
|---------------------------------------|---------------------|---------------------|---------------------|
| session 1 (insert, unmatched)         | 0.255 [0.219,0.278] | 0.213 [0.178,0.234] | 0.145 [0.111,0.167] |
| replace                               | 0.255 [0.219,0.278] | 0.253 [0.200,0.277] | 0.248 [0.209,0.290] |
| insert + match_lengths                | 0.299 [0.275,0.312] | 0.305 [0.284,0.322] | 0.330 [0.307,0.345] |
| replace + match_lengths               | 0.299 [0.275,0.312] | 0.308 [0.289,0.319] | 0.324 [0.303,0.342] |
| replace + match_lengths + random base | 0.299 [0.267,0.326] | 0.306 [0.278,0.319] | 0.328 [0.303,0.339] |
| insert + random base                  | 0.259 [0.234,0.282] | 0.214 [0.204,0.226] | 0.149 [0.137,0.162] |

With session-1 options the dropped share falls with dose, because inserted morphemes lengthen
members and longer strings have fewer edit-1 neighbours. ``match_lengths`` removes that length
channel. What remains is a content channel: shared morphemes create cross-category
near-duplicates, which raises the rate slightly (+0.03 from p = 0 to 0.4). Unmatched
``replace`` happens to be nearly flat (-0.007), because its small residual length shift and
the content channel roughly cancel. So exclusion is NOT exactly equalized by any option. A
dose-invariant exclusion would need a runner-level rule, for example excluding at every dose
the members dropped in the coupled world at any dose. Adding val to ``against`` raises every
cell by about 0.01.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache

import numpy as np
from wordfreq import top_n_list

from baleen.core.seeding import make_rng, stable_hex
from baleen.environments.lexicon import Category, Lexicon, Member

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
_START = 26  # row index of the start state
_END = 26  # column index of the end symbol
ZIPF_TOP = 5.0
_BASE_WORDS = 5000
_WORD_PATTERN = re.compile(r"[a-z]{2,}")
DOSE_MODES: tuple[str, ...] = ("insert", "replace")
BASE_LANGUAGES: tuple[str, ...] = ("english", "random")
MORPHEME_SOURCES: tuple[str, ...] = ("unigram", "bigram")
JUNCTIONS: tuple[str, ...] = ("none", "conditioned")
RANDOM_BASE_ALPHA = 1.0
RANDOM_BASE_ROW_CONCENTRATION = 20.0
_MAX_PLANTED_ATTEMPTS = 200
_MAX_ATTEMPTS = 100_000
_MAX_STATIONARY_ITERATIONS = 10_000


@lru_cache(maxsize=1)
def base_bigram_model() -> tuple[np.ndarray, np.ndarray]:
    """(transition matrix [27 states x 27 outcomes], letter unigram probabilities [26])."""
    counts = np.ones((27, 27), dtype=np.float64)
    unigram = np.ones(26, dtype=np.float64)
    for word in top_n_list("en", _BASE_WORDS):
        if not _WORD_PATTERN.fullmatch(word):
            continue
        previous = _START
        for char in word:
            index = ALPHABET.index(char)
            counts[previous, index] += 1.0
            unigram[index] += 1.0
            previous = index
        counts[previous, _END] += 1.0
    transitions = counts / counts.sum(axis=1, keepdims=True)
    return transitions, unigram / unigram.sum()


@lru_cache(maxsize=64)
def random_base_model(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A non-English base model for ``base_language="random"`` (see the module docstring)."""
    english, english_unigram = base_bigram_model()
    end_letter = float(english_unigram @ english[:26, _END])
    end_start = float(english[_START, _END])
    rng = make_rng(seed, "synthetic", "random_base")
    unigram = rng.dirichlet(np.full(26, RANDOM_BASE_ALPHA))
    rows: list[np.ndarray] = []
    for state in range(27):
        letters = rng.dirichlet(RANDOM_BASE_ROW_CONCENTRATION * unigram + 0.01)
        end = end_start if state == _START else end_letter
        row = np.empty(27, dtype=np.float64)
        row[:26] = (1.0 - end) * letters
        row[_END] = end
        rows.append(row)
    return np.vstack(rows), unigram


def _base_model(seed: int, base_language: str) -> tuple[np.ndarray, np.ndarray]:
    if base_language == "english":
        return base_bigram_model()
    return random_base_model(seed)


def _sample_morphemes(rng: np.random.Generator, n: int, unigram: np.ndarray) -> list[str]:
    bank: list[str] = []
    while len(bank) < n:
        length = int(rng.integers(2, 5))
        letters: list[str] = []
        for _ in range(length):
            letters.append(ALPHABET[int(rng.choice(26, p=unigram))])
        morpheme = "".join(letters)
        if morpheme not in bank:
            bank.append(morpheme)
    return bank


def letter_chain(base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(letter-to-letter chain [26 x 26], its stationary distribution [26]) of a base model.

    The chain is the base model's letter rows with the END column removed and each row
    renormalized: the next letter *given that the word continues*. The stationary distribution
    is found by power iteration from uniform (every entry of the chain is positive, so it is
    unique and the iteration converges geometrically).
    """
    letters = base[:26, :26]
    chain = letters / letters.sum(axis=1, keepdims=True)
    stationary = np.full(26, 1.0 / 26.0, dtype=np.float64)
    change = 1.0
    iterations = 0
    while change > 1e-15 and iterations < _MAX_STATIONARY_ITERATIONS:
        updated = stationary @ chain
        updated = updated / updated.sum()
        change = float(np.abs(updated - stationary).max())
        stationary = updated
        iterations += 1
    return chain, stationary


def _sample_bigram_morphemes(rng: np.random.Generator, n: int, chain: np.ndarray, stationary: np.ndarray) -> list[str]:
    """``morpheme_source="bigram"``: a stationary run of the base letter chain, no start or END.

    Same length law (uniform on 2-4) and uniqueness rule as ``_sample_morphemes``. Each letter
    costs one uniform draw in both samplers, so a bank keeps its unigram twin's lengths until
    the first duplicate rejection.
    """
    bank: list[str] = []
    while len(bank) < n:
        length = int(rng.integers(2, 5))
        state = int(rng.choice(26, p=stationary))
        letters: list[str] = [ALPHABET[state]]
        for _ in range(length - 1):
            state = int(rng.choice(26, p=chain[state]))
            letters.append(ALPHABET[state])
        morpheme = "".join(letters)
        if morpheme not in bank:
            bank.append(morpheme)
    return bank


def _morpheme_bank(seed: int, n: int, base: np.ndarray, unigram: np.ndarray, morpheme_source: str) -> list[str]:
    rng = make_rng(seed, "synthetic", "morphemes")
    if morpheme_source == "bigram":
        chain, stationary = letter_chain(base)
        return _sample_bigram_morphemes(rng, n, chain, stationary)
    return _sample_morphemes(rng, n, unigram)


def _category_model(rng: np.random.Generator, base: np.ndarray, concentration: float) -> np.ndarray:
    rows: list[np.ndarray] = []
    for state in range(27):
        rows.append(rng.dirichlet(concentration * base[state] + 0.01))
    return np.vstack(rows)


def _sample_word(rng: np.random.Generator, model: np.ndarray, min_len: int, max_len: int) -> str:
    while True:
        letters: list[str] = []
        state = _START
        while len(letters) < max_len:
            outcome = int(rng.choice(27, p=model[state]))
            if outcome == _END:
                break
            letters.append(ALPHABET[outcome])
            state = outcome
        if len(letters) >= min_len:
            return "".join(letters)


def _length_law(model: np.ndarray, min_len: int, max_len: int) -> np.ndarray:
    """P(length = L), L in [min_len, max_len], of ``_sample_word`` (rejection, truncation)."""
    letters = model[:26, :26]
    ends = model[:26, _END]
    mass = model[_START, :26].copy()  # mass[s]: emitted L letters, no END yet, now in state s
    law = np.zeros(max_len - min_len + 1, dtype=np.float64)
    for length in range(1, max_len):
        if length >= min_len:
            law[length - min_len] = float(mass @ ends)
        mass = mass @ letters
    law[max_len - min_len] = float(mass.sum())  # the loop stops at max_len letters
    return law / law.sum()


def _conditional_cdfs(model: np.ndarray, max_len: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per remaining-letter count k, a [27 states x 26 letters] cumulative weight table.

    Backward messages: ``closed[k][s] = P(exactly k more letters, then END | s)`` and
    ``opened[k][s] = P(at least k more letters | s)`` (the latter for words truncated at
    ``max_len``). The next letter after state ``s`` with ``k`` letters still to come after it has
    weight ``model[s, l] * message[k][l]``; the tables hold its row-wise cumulative sums.
    """
    letters = model[:26, :26]
    closed = model[:26, _END].copy()
    opened = np.ones(26, dtype=np.float64)
    closed_cdf: list[np.ndarray] = []
    opened_cdf: list[np.ndarray] = []
    for _ in range(max_len):
        closed_cdf.append(np.cumsum(model[:, :26] * closed[np.newaxis, :], axis=1))
        opened_cdf.append(np.cumsum(model[:, :26] * opened[np.newaxis, :], axis=1))
        closed = letters @ closed
        opened = letters @ opened
    return closed_cdf, opened_cdf


def _sample_word_of_length(rng: np.random.Generator, cdfs: list[np.ndarray], length: int) -> str:
    """A word of exactly ``length`` letters from the bigram conditioned on that length (inverse CDF)."""
    uniforms = rng.random(length)
    letters: list[str] = []
    state = _START
    for position in range(length):
        row = cdfs[length - position - 1][state]
        index = int(np.searchsorted(row, uniforms[position] * row[-1], side="right"))
        if index > 25:
            index = 25
        letters.append(ALPHABET[index])
        state = index
    return "".join(letters)


def _fitting(bank: list[str], room: int) -> list[str]:
    out: list[str] = []
    for morpheme in bank:
        if len(morpheme) <= room:
            out.append(morpheme)
    return out


def _overwrite(word: str, morpheme: str, position: int) -> str:
    return word[:position] + morpheme + word[position + len(morpheme) :]


def _uniform_index(u: float, n: int) -> int:
    return min(int(u * n), n - 1)


def _inverse_cdf(weights: np.ndarray, u: float) -> int:
    cdf = np.cumsum(weights)
    index = int(np.searchsorted(cdf, u * cdf[-1], side="right"))
    if index > 25:
        index = 25
    return index


def _condition_junctions(
    word: str, morpheme: str, position: int, model: np.ndarray, truncated: bool, left_u: float, right_u: float
) -> str:
    """``junction="conditioned"``: Gibbs-resample the letter on each side of the morpheme window.

    The letter just before the window is redrawn from the category chain given both of its
    neighbours, ``P(x | a, m[0]) ~ model[a, x] * model[x, m[0]]`` (``a`` is the letter before it,
    or START), and the letter just after it from ``P(y | m[-1], d) ~ model[m[-1], y] *
    model[y, d]`` (``d`` is the next letter, or END; a word truncated at ``max_len`` has no END
    factor). Everything else, the window included, is unchanged. A window at the start or the
    end of the word has no letter on that side, so its START or END transition stays as it is.
    """
    letters = list(word)
    stop = position + len(morpheme)
    if position > 0:
        flank = position - 1
        before = _START if flank == 0 else ALPHABET.index(letters[flank - 1])
        weights = model[before, :26] * model[:26, ALPHABET.index(morpheme[0])]
        letters[flank] = ALPHABET[_inverse_cdf(weights, left_u)]
    if stop < len(letters):
        flank = stop
        weights = model[ALPHABET.index(morpheme[-1]), :26].copy()
        if flank + 1 < len(letters):
            weights = weights * model[:26, ALPHABET.index(letters[flank + 1])]
        elif not truncated:
            weights = weights * model[:26, _END]
        letters[flank] = ALPHABET[_inverse_cdf(weights, right_u)]
    return "".join(letters)


class _JunctionStream:
    """Per-member uniforms for ``junction="conditioned"``, two per attempt, always drawn.

    The stream is ``make_rng(seed, "synthetic", "junction", c, i)``, separate from every other
    stream, so it never shifts a base word and a member's flank letters are coupled across doses.
    """

    def __init__(self, seed: int, c: int, i: int) -> None:
        self.rng = make_rng(seed, "synthetic", "junction", c, i)

    def pair(self) -> tuple[float, float]:
        return float(self.rng.random()), float(self.rng.random())


class _MemberSampler:
    """Draws one member word; subclasses implement the dose mode and length matching."""

    def __init__(
        self, seed: int, c: int, model: np.ndarray, bank: list[str], min_len: int, max_len: int, junction: str = "none"
    ) -> None:
        self.seed = seed
        self.c = c
        self.model = model
        self.bank = bank
        self.min_len = min_len
        self.max_len = max_len
        self.junction = junction

    def _junction_stream(self, i: int) -> _JunctionStream | None:
        if self.junction == "conditioned":
            return _JunctionStream(self.seed, self.c, i)
        return None

    def _splice(self, word: str, morpheme: str, position: int, stream: _JunctionStream | None) -> str:
        """Overwrite (``replace``) and, with conditioned junctions, resample the two flank letters."""
        spliced = _overwrite(word, morpheme, position)
        if stream is None:
            return spliced
        left_u, right_u = stream.pair()
        return _condition_junctions(
            spliced, morpheme, position, self.model, len(word) >= self.max_len, left_u, right_u
        )

    def draw(self, rng: np.random.Generator, i: int, p_member: float, used: set[str]) -> tuple[str, str]:
        """(word, planted morpheme or "") for member ``i``."""
        raise NotImplementedError


class _SequentialReplace(_MemberSampler):
    """``replace`` without length matching: the session-1 stream with overwriting."""

    def draw(self, rng: np.random.Generator, i: int, p_member: float, used: set[str]) -> tuple[str, str]:
        planted = bool(rng.random() < p_member)
        stream = self._junction_stream(i) if planted else None
        while True:
            word = _sample_word(rng, self.model, self.min_len, self.max_len)
            morpheme = ""
            if planted:
                fitting = _fitting(self.bank, len(word))
                if fitting:
                    morpheme = fitting[int(rng.integers(0, len(fitting)))]
                    position = int(rng.integers(0, len(word) - len(morpheme) + 1))
                    word = self._splice(word, morpheme, position, stream)
            if word not in used:
                return word, morpheme


class _MatchedLengths(_MemberSampler):
    """``match_lengths``: per-member streams, target length first, coupled across doses."""

    def __init__(
        self,
        seed: int,
        c: int,
        model: np.ndarray,
        bank: list[str],
        min_len: int,
        max_len: int,
        replace: bool,
        junction: str = "none",
    ) -> None:
        super().__init__(seed, c, model, bank, min_len, max_len, junction)
        self.replace = replace
        self.law = _length_law(model, min_len, max_len)
        self.closed, self.opened = _conditional_cdfs(model, max_len)

    def _cdfs(self, length: int) -> list[np.ndarray]:
        if length >= self.max_len:
            return self.opened
        return self.closed

    def draw(self, rng: np.random.Generator, i: int, p_member: float, used: set[str]) -> tuple[str, str]:
        member_rng = make_rng(self.seed, "synthetic", "member", self.c, i)
        target = self.min_len + int(member_rng.choice(len(self.law), p=self.law))
        plant_u = float(member_rng.random())
        choice_u = float(member_rng.random())
        position_u = float(member_rng.random())
        room = target if self.replace else target - 1
        fitting = _fitting(self.bank, room)
        morpheme = ""
        if plant_u < p_member and fitting:
            morpheme = fitting[_uniform_index(choice_u, len(fitting))]
        # Collision redraws of the morpheme/position use their own stream, so the base-word
        # stream stays aligned with the same member's stream at other doses.
        retry_rng: np.random.Generator | None = None
        stream = self._junction_stream(i) if morpheme and self.replace else None
        attempts = 0
        while True:
            if morpheme and attempts >= _MAX_PLANTED_ATTEMPTS:
                morpheme = ""  # pathological: no unused planted word of this length; plant nothing
            elif morpheme and attempts > 0:
                # A collision: redraw the morpheme and position too, else short targets can run
                # out of unused words (e.g. replace, L = 3, a 3-letter morpheme has one word).
                if retry_rng is None:
                    retry_rng = make_rng(self.seed, "synthetic", "member-retry", self.c, i)
                choice_u = float(retry_rng.random())
                position_u = float(retry_rng.random())
                morpheme = fitting[_uniform_index(choice_u, len(fitting))]
            if attempts >= _MAX_ATTEMPTS:
                raise RuntimeError(f"no unused word of length {target} in category {self.c} (seed {self.seed})")
            attempts += 1
            base_len = target
            if morpheme and not self.replace:
                base_len = target - len(morpheme)
            word = _sample_word_of_length(member_rng, self._cdfs(base_len), base_len)
            if morpheme and self.replace:
                word = self._splice(word, morpheme, _uniform_index(position_u, target - len(morpheme) + 1), stream)
            elif morpheme:
                position = _uniform_index(position_u, base_len + 1)
                word = word[:position] + morpheme + word[position:]
            if word not in used:
                return word, morpheme


def sample_synthetic_world(
    seed: int,
    n_categories: int = 40,
    p_shared: float = 0.15,
    rho: float = 0.5,
    *,
    n_morphemes: int = 12,
    members_range: tuple[int, int] = (60, 160),
    concentration: float = 30.0,
    min_len: int = 3,
    max_len: int = 12,
    dose_mode: str = "insert",
    match_lengths: bool = False,
    base_language: str = "english",
    morpheme_source: str = "unigram",
    junction: str = "none",
) -> Lexicon:
    """A seeded synthetic lexicon. Same arguments give an identical world."""
    if not 0.0 <= p_shared <= 1.0:
        raise ValueError("p_shared must be in [0, 1]")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be in [0, 1]")
    if dose_mode not in DOSE_MODES:
        raise ValueError(f"dose_mode must be one of {DOSE_MODES}, got {dose_mode!r}")
    if base_language not in BASE_LANGUAGES:
        raise ValueError(f"base_language must be one of {BASE_LANGUAGES}, got {base_language!r}")
    if morpheme_source not in MORPHEME_SOURCES:
        raise ValueError(f"morpheme_source must be one of {MORPHEME_SOURCES}, got {morpheme_source!r}")
    check_junction(junction, dose_mode, morpheme_source)
    v1_options = (
        dose_mode == "insert" and not match_lengths and base_language == "english" and morpheme_source == "unigram"
    )
    if v1_options:
        return _sample_world_v1(seed, n_categories, p_shared, rho, n_morphemes, members_range, concentration, min_len, max_len)
    return _sample_world_v2(
        seed,
        n_categories,
        p_shared,
        rho,
        n_morphemes,
        members_range,
        concentration,
        min_len,
        max_len,
        dose_mode,
        bool(match_lengths),
        base_language,
        morpheme_source,
        junction,
    )


def check_junction(junction: str, dose_mode: str, morpheme_source: str) -> None:
    """``junction="conditioned"`` is defined only for ``dose_mode="replace"`` with bigram morphemes."""
    if junction not in JUNCTIONS:
        raise ValueError(f"junction must be one of {JUNCTIONS}, got {junction!r}")
    if junction == "conditioned" and (dose_mode != "replace" or morpheme_source != "bigram"):
        raise ValueError('junction="conditioned" needs dose_mode="replace" and morpheme_source="bigram"')


def _sample_world_v2(
    seed: int,
    n_categories: int,
    p_shared: float,
    rho: float,
    n_morphemes: int,
    members_range: tuple[int, int],
    concentration: float,
    min_len: int,
    max_len: int,
    dose_mode: str,
    match_lengths: bool,
    base_language: str,
    morpheme_source: str = "unigram",
    junction: str = "none",
) -> Lexicon:
    """Any non-session-1 option combination (see the module docstring)."""
    base, unigram = _base_model(seed, base_language)
    bank = _morpheme_bank(seed, n_morphemes, base, unigram, morpheme_source)
    tag = stable_hex("synthetic-world", seed, n_bytes=3)
    used: set[str] = set()
    categories: dict[str, Category] = {}
    has_morpheme: dict[str, list[bool]] = {}
    planted_by_category: dict[str, list[str]] = {}
    for c in range(n_categories):
        rng = make_rng(seed, "synthetic", "category", c)
        model = _category_model(rng, base, concentration)
        n_members = int(rng.integers(members_range[0], members_range[1] + 1))
        ranks = rng.permutation(n_members) + 1
        head = _sample_word(rng, model, min_len, max_len)
        while head in used:
            head = _sample_word(rng, model, min_len, max_len)
        used.add(head)
        sampler: _MemberSampler
        if match_lengths:
            sampler = _MatchedLengths(
                seed, c, model, bank, min_len, max_len, replace=dose_mode == "replace", junction=junction
            )
        elif dose_mode == "replace":
            sampler = _SequentialReplace(seed, c, model, bank, min_len, max_len, junction)
        else:
            sampler = _SequentialInsert(seed, c, model, bank, min_len, max_len)
        members: list[Member] = []
        flags: list[bool] = []
        planted: list[str] = []
        for i in range(n_members):
            rank = int(ranks[i])
            obscurity = 0.0 if n_members == 1 else (rank - 1) / (n_members - 1)
            p_member = p_shared * (1.0 - rho + 2.0 * rho * obscurity)
            p_member = min(1.0, max(0.0, p_member))
            word, morpheme = sampler.draw(rng, i, p_member, used)
            used.add(word)
            members.append(Member(canonical=word, aliases=(), zipf=ZIPF_TOP - math.log10(rank)))
            flags.append(morpheme != "")
            planted.append(morpheme)
        cid = f"syn{tag}-{c:02d}"
        categories[cid] = Category(cid=cid, question_text=f"Name a kind of {head}", members=tuple(members))
        has_morpheme[cid] = flags
        planted_by_category[cid] = planted
    hidden = {
        "morphemes": bank,
        "p_shared": p_shared,
        "rho": rho,
        "has_morpheme": has_morpheme,
        "planted": planted_by_category,
        "dose_mode": dose_mode,
        "match_lengths": match_lengths,
        "base_language": base_language,
        "letter_distribution": [float(x) for x in unigram],
    }
    source = f"synthetic:{seed}:{dose_mode}:{'matched' if match_lengths else 'unmatched'}:{base_language}"
    if morpheme_source != "unigram":  # recorded only when non-default: default fingerprints stay put
        hidden["morpheme_source"] = morpheme_source
        source = f"{source}:{morpheme_source}"
    if junction != "none":  # likewise
        hidden["junction"] = junction
        source = f"{source}:junction-{junction}"
    return Lexicon(categories=categories, source=source, is_synthetic=True, hidden=hidden)


class _SequentialInsert(_MemberSampler):
    """Session-1 insertion on the shared category stream (non-English base, or bigram morphemes)."""

    def draw(self, rng: np.random.Generator, i: int, p_member: float, used: set[str]) -> tuple[str, str]:
        planted = bool(rng.random() < p_member)
        while True:
            word = _sample_word(rng, self.model, self.min_len, self.max_len)
            morpheme = ""
            if planted:
                morpheme = self.bank[int(rng.integers(0, len(self.bank)))]
                position = int(rng.integers(0, len(word) + 1))
                word = word[:position] + morpheme + word[position:]
            if word not in used:
                return word, morpheme


def _sample_world_v1(
    seed: int,
    n_categories: int,
    p_shared: float,
    rho: float,
    n_morphemes: int,
    members_range: tuple[int, int],
    concentration: float,
    min_len: int,
    max_len: int,
) -> Lexicon:
    """The session-1 generator, unchanged (pinned by ``test_v1_reproducibility.py``)."""
    base, unigram = base_bigram_model()
    bank = _sample_morphemes(make_rng(seed, "synthetic", "morphemes"), n_morphemes, unigram)
    tag = stable_hex("synthetic-world", seed, n_bytes=3)
    used: set[str] = set()
    categories: dict[str, Category] = {}
    has_morpheme: dict[str, list[bool]] = {}
    for c in range(n_categories):
        rng = make_rng(seed, "synthetic", "category", c)
        model = _category_model(rng, base, concentration)
        n_members = int(rng.integers(members_range[0], members_range[1] + 1))
        ranks = rng.permutation(n_members) + 1
        head = _sample_word(rng, model, min_len, max_len)
        while head in used:
            head = _sample_word(rng, model, min_len, max_len)
        used.add(head)
        members: list[Member] = []
        flags: list[bool] = []
        for i in range(n_members):
            rank = int(ranks[i])
            obscurity = 0.0 if n_members == 1 else (rank - 1) / (n_members - 1)
            p_member = p_shared * (1.0 - rho + 2.0 * rho * obscurity)
            p_member = min(1.0, max(0.0, p_member))
            planted = bool(rng.random() < p_member)
            while True:
                word = _sample_word(rng, model, min_len, max_len)
                if planted:
                    morpheme = bank[int(rng.integers(0, len(bank)))]
                    position = int(rng.integers(0, len(word) + 1))
                    word = word[:position] + morpheme + word[position:]
                if word not in used:
                    break
            used.add(word)
            members.append(Member(canonical=word, aliases=(), zipf=ZIPF_TOP - math.log10(rank)))
            flags.append(planted)
        cid = f"syn{tag}-{c:02d}"
        categories[cid] = Category(cid=cid, question_text=f"Name a kind of {head}", members=tuple(members))
        has_morpheme[cid] = flags
    hidden = {
        "morphemes": bank,
        "p_shared": p_shared,
        "rho": rho,
        "has_morpheme": has_morpheme,
    }
    return Lexicon(categories=categories, source=f"synthetic:{seed}", is_synthetic=True, hidden=hidden)
