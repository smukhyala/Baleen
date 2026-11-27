from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from baleen.models.features import (
    ContextFeaturizer,
    JointFeaturizer,
    StringFeaturizer,
    cv_pattern,
    max_run_length,
    vowel_ratio,
)

ROOT = Path(__file__).resolve().parents[2]


def test_scalar_helpers():
    assert cv_pattern("bonos") == "CVCVC"
    assert cv_pattern("a1z") == "VOC"
    assert max_run_length("aabbbc") == 3
    assert max_run_length("") == 0
    assert vowel_ratio("bonos") == 2 / 5
    assert vowel_ratio("") == 0.0


def test_string_block_layout():
    f = StringFeaturizer(max_length=8, n_ngram_buckets=64, n_affix_buckets=32, n_cv_buckets=16)
    assert f.n_features == 9 + 27 + 64 + 32 + 16 + 2
    X = f.transform(["bonos", "zz", ""])
    assert X.shape == (3, f.n_features)
    dense = X.toarray()
    # length one-hot
    assert dense[0, 5] == 1.0 and dense[1, 2] == 1.0 and dense[2, 0] == 1.0
    assert dense[0, :9].sum() == 1.0
    # character counts: b=1, o=2, n=1, s=1
    counts = dense[0, 9 : 9 + 27]
    assert counts[ord("o") - ord("a")] == 2.0
    assert counts.sum() == 5.0
    # numeric tail: max run, vowel ratio
    assert dense[1, -2] == 2.0
    assert dense[0, -1] == 2 / 5
    # boundary-marked 1-3 grams of "^zz$": 4 unigrams + 3 bigrams + 2 trigrams
    ngram_block = dense[1, 36 : 36 + 64]
    assert ngram_block.sum() == 9.0
    # prefix/suffix 1-3 (only 1-2 exist for a 2-char string)
    affix_block = dense[1, 100 : 100 + 32]
    assert affix_block.sum() == 4.0
    # one CV pattern
    assert dense[0, 132 : 132 + 16].sum() == 1.0


def test_long_strings_clip_to_last_length_bucket():
    f = StringFeaturizer(max_length=4, n_ngram_buckets=8, n_affix_buckets=8, n_cv_buckets=8)
    dense = f.transform(["abcdefgh"]).toarray()
    assert dense[0, 4] == 1.0


def test_csr_is_canonical():
    f = StringFeaturizer(n_ngram_buckets=4, n_affix_buckets=4, n_cv_buckets=4)  # forces collisions
    X = f.transform(["aaaaaa", "abcabc"])
    X2 = X.copy()
    X2.sum_duplicates()
    assert X.has_sorted_indices
    assert X.nnz == X2.nnz


def test_context_featurizer_bag_of_words():
    c = ContextFeaturizer(n_buckets=128)
    X = c.transform(["Name a fruit", "name A FRUIT!", "Name a color"])
    dense = X.toarray()
    assert np.array_equal(dense[0], dense[1])
    assert not np.array_equal(dense[0], dense[2])
    assert dense[0].sum() == 3.0


def test_joint_featurizer_zero_context_block_when_texts_missing():
    j = JointFeaturizer(StringFeaturizer(), ContextFeaturizer(n_buckets=32))
    with_ctx = j.transform(["bonos"], ["Name a fruit"]).toarray()
    no_ctx = j.transform(["bonos"], None).toarray()
    n_string = j.string.n_features
    assert np.array_equal(with_ctx[0, :n_string], no_ctx[0, :n_string])
    assert no_ctx[0, n_string:].sum() == 0.0
    assert with_ctx[0, n_string:].sum() == 3.0


def test_joint_featurizer_without_context_has_no_context_block():
    j = JointFeaturizer(StringFeaturizer(), None)
    assert j.n_features == j.string.n_features
    assert j.transform(["bonos"], None).shape == (1, j.n_features)


_SNIPPET = """
import hashlib
from baleen.models.features import StringFeaturizer, ContextFeaturizer, JointFeaturizer
from baleen.models.reward import build_logreg
from baleen.core.types import Candidate, Evaluation
strings = ["bonos", "sonos", "ronos", "xq", "aeiou", "zzzzzzzz", "mauve", "lemon"]
j = JointFeaturizer(StringFeaturizer(), ContextFeaturizer())
X = j.transform(strings, ["Name a fruit"] * len(strings))
h = hashlib.blake2b(X.indices.tobytes() + X.data.tobytes() + X.indptr.tobytes()).hexdigest()
rows = []
for i, s in enumerate(strings * 6):
    cand = Candidate(string=s, origin="t", parent_ids=(), cid=s)
    acc = (i % 3) != 0
    rows.append(Evaluation(cand, "e", f"q{i % 4}", f"Name thing {i % 4}", "discovery", acc, float(1 + i % 10) if acc else 0.0))
m = build_logreg()
m.fit(rows)
print(h, m.checkpoint_id())
"""


def _run_with_hashseed(seed: str) -> str:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = seed
    out = subprocess.run(
        [sys.executable, "-c", _SNIPPET],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def test_features_stable_across_hashseed():
    first = _run_with_hashseed("0")
    second = _run_with_hashseed("4242")
    assert first == second
    assert len(first.split()) == 2


def test_features_match_in_process_value():
    # The featurizer is a pure function of the string: the cache never changes the output.
    f = StringFeaturizer()
    a = f.transform(["bonos", "lemon"])
    b = StringFeaturizer().transform(["lemon", "bonos"])
    assert np.array_equal(a.toarray()[0], b.toarray()[1])
    digest = hashlib.blake2b(a.toarray().tobytes()).hexdigest()
    assert digest == hashlib.blake2b(f.transform(["bonos", "lemon"]).toarray().tobytes()).hexdigest()
