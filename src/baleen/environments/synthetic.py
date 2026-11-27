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
) -> Lexicon:
    """A seeded synthetic lexicon. Same arguments give an identical world."""
    if not 0.0 <= p_shared <= 1.0:
        raise ValueError("p_shared must be in [0, 1]")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be in [0, 1]")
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
