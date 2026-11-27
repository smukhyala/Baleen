import numpy as np
import pytest

import baleen.generators.fixed_baseline  # noqa: F401  (registers fixed_known; tests may import it)
import baleen.generators.ngram  # noqa: F401
import baleen.generators.random  # noqa: F401
from baleen.core.registry import GENERATORS
from baleen.core.types import ComponentSpec
from baleen.generators.candidate import ALPHABET, is_valid_string
from baleen.generators.ngram import NGramGenerator
from baleen.generators.random import ENGLISH_LETTER_FREQ, FreqWeightedGenerator, UniformGenerator

FIXED = ("bonos", "sonos", "ronos")


def _strings(cands):
    out = []
    for c in cands:
        out.append(c.string)
    return out


def test_registered_names():
    for name in ("uniform", "freq_weighted", "ngram", "fixed_known"):
        assert name in GENERATORS


def test_uniform_random_lengths_and_alphabet():
    gen = UniformGenerator(min_len=3, max_len=8)
    cands = gen.propose(3000, np.random.default_rng(0))
    assert len(cands) == 3000
    lengths = set()
    for c in cands:
        assert is_valid_string(c.string, 3, 8)
        assert c.origin == "uniform"
        assert c.parent_ids == ()
        lengths.add(len(c.string))
    assert lengths == {3, 4, 5, 6, 7, 8}


def test_stratified_equal_counts_per_length():
    gen = UniformGenerator(min_len=3, max_len=8, length_mode="stratified")
    cands = gen.propose(600, np.random.default_rng(1))
    counts: dict[int, int] = {}
    for c in cands:
        counts[len(c.string)] = counts.get(len(c.string), 0) + 1
    assert counts == {3: 100, 4: 100, 5: 100, 6: 100, 7: 100, 8: 100}
    uneven = gen.propose(605, np.random.default_rng(2))
    counts = {}
    for c in uneven:
        counts[len(c.string)] = counts.get(len(c.string), 0) + 1
    assert max(counts.values()) - min(counts.values()) <= 1
    assert sum(counts.values()) == 605


def test_uniform_rejects_bad_params():
    with pytest.raises(ValueError):
        UniformGenerator(min_len=0)
    with pytest.raises(ValueError):
        UniformGenerator(min_len=5, max_len=4)
    with pytest.raises(ValueError):
        UniformGenerator(length_mode="bogus")


def test_freq_weighted_letter_marginals():
    total = 0.0
    for value in ENGLISH_LETTER_FREQ.values():
        total += value
    assert set(ENGLISH_LETTER_FREQ) == set(ALPHABET)
    gen = FreqWeightedGenerator(min_len=3, max_len=8)
    cands = gen.propose(6000, np.random.default_rng(3))
    counts = dict.fromkeys(ALPHABET, 0)
    n = 0
    for c in cands:
        assert is_valid_string(c.string, 3, 8)
        assert c.origin == "freq_weighted"
        for ch in c.string:
            counts[ch] += 1
            n += 1
    for ch in ALPHABET:
        expected = ENGLISH_LETTER_FREQ[ch] / total
        assert abs(counts[ch] / n - expected) < 0.01, ch
    assert counts["e"] > counts["z"] * 20


def test_ngram_unfitted_is_valid_and_fit_concentrates():
    gen = NGramGenerator(order=3, add_k=0.01, min_len=3, max_len=8)
    for c in gen.propose(500, np.random.default_rng(4)):
        assert is_valid_string(c.string, 3, 8)
        assert c.origin == "ngram"
    gen.fit(["bonzo"] * 20, [1.0] * 20)
    out = _strings(gen.propose(500, np.random.default_rng(5)))
    hits = 0
    for s in out:
        if s == "bonzo":
            hits += 1
    assert hits > 300


def test_ngram_weights_matter():
    gen = NGramGenerator(order=3, add_k=0.01)
    gen.fit(["abcab", "xyzxy"], [10.0, 0.1])
    out = _strings(gen.propose(400, np.random.default_rng(6)))
    a_count = 0
    x_count = 0
    for s in out:
        if s.startswith("a"):
            a_count += 1
        if s.startswith("x"):
            x_count += 1
    assert a_count > 5 * x_count


def test_ngram_fit_blend_keeps_part_of_old_model():
    gen = NGramGenerator(order=2, add_k=0.01)
    gen.fit(["aaaa"], [1.0])
    gen.fit(["zzzz"], [1.0], blend=0.5)
    out = _strings(gen.propose(400, np.random.default_rng(7)))
    a_first = 0
    z_first = 0
    for s in out:
        if s[0] == "a":
            a_first += 1
        if s[0] == "z":
            z_first += 1
    assert a_first > 100 and z_first > 100


def test_ngram_rejects_bad_input():
    gen = NGramGenerator()
    with pytest.raises(ValueError):
        gen.fit(["ABC"], [1.0])
    with pytest.raises(ValueError):
        gen.fit(["abc"], [1.0, 2.0])
    with pytest.raises(ValueError):
        gen.fit(["abc"], [-1.0])
    with pytest.raises(ValueError):
        NGramGenerator(order=0)


@pytest.mark.parametrize(
    "spec",
    [
        ComponentSpec(name="uniform"),
        ComponentSpec(name="uniform", params={"length_mode": "stratified"}),
        ComponentSpec(name="freq_weighted"),
        ComponentSpec(name="ngram"),
        ComponentSpec(name="fixed_known"),
    ],
)
def test_generators_deterministic_given_rng(spec):
    a = GENERATORS.build(spec).propose(200, np.random.default_rng(42))
    b = GENERATORS.build(spec).propose(200, np.random.default_rng(42))
    assert a == b
    if spec.name != "fixed_known":
        c = GENERATORS.build(spec).propose(200, np.random.default_rng(43))
        assert _strings(a) != _strings(c)


def test_fixed_known_generator_is_exactly_the_three_strings():
    gen = GENERATORS.build(ComponentSpec(name="fixed_known"))
    cands = gen.propose(10, np.random.default_rng(0))
    assert tuple(_strings(cands)) == FIXED
    for c in cands:
        assert c.origin == "fixed_baseline"
    assert tuple(_strings(gen.propose(2, np.random.default_rng(0)))) == FIXED[:2]


def test_fixed_baseline_isolated():
    for name in GENERATORS.names():
        if name == "fixed_known":
            continue
        gen = GENERATORS.build(ComponentSpec(name=name))
        for seed in range(3):
            for c in gen.propose(2000, np.random.default_rng(seed)):
                assert c.origin != "fixed_baseline", name
