"""Exp-4d (exploratory, review R2-N1/m6): H1 against a letter-frequency-matched null.

Exp-4 compared successful strings with UNIFORM random strings, so any English-like letter
distribution looks like "structure". Here, for each setting and pool method, the top-20
deployed strings from all runs (results/exp04_structure/top_strings.csv) are compared with:

- **uniform**: length-matched, i.i.d. uniform letters (as in Exp-4);
- **freq_matched**: length-matched, i.i.d. letters drawn from the found strings' OWN letter
  distribution. Anything surviving this null is structure beyond unigram letter frequencies.

**Lineage control** (real this time):
- Within each (partition, seed) run, keep one representative per edit-distance <= 2 family.
- Then deduplicate identical strings across runs.

**Letter-level non-uniformity:**
- a chi-square test of the found letter counts against uniform;
- KL divergence of the found distribution to the English table (Lewand) and to uniform.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy import stats  # noqa: E402

from baleen.analysis.structure import neighborhood_density_test, suffix_prefix_enrichment  # noqa: E402
from baleen.core.seeding import make_rng  # noqa: E402
from baleen.evaluation.runner import default_repo_root, git_state  # noqa: E402
from baleen.evaluation.stats import holm  # noqa: E402
from baleen.generators.distance import edit_families  # noqa: E402
from baleen.generators.random import ENGLISH_LETTER_FREQ  # noqa: E402

OUT = Path("results/exp04_structure")
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
PER_STRING = 20


def lineage_representatives(runs: pl.DataFrame) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for _key, run in runs.group_by(["partition", "seed"], maintain_order=True):
        for family in edit_families(run.sort("rank")["string"].to_list(), max_distance=2):
            representative = family[0]
            if representative not in seen:
                seen.add(representative)
                out.append(representative)
    return out


def letter_probs(strings: list[str]) -> np.ndarray:
    counts = np.ones(26)  # add-one smoothing
    for s in strings:
        for ch in s:
            counts[ord(ch) - 97] += 1
    return counts / counts.sum()


def reference(strings: list[str], probs: np.ndarray, rng: np.random.Generator) -> list[str]:
    out = []
    for s in strings:
        for _ in range(PER_STRING):
            idx = rng.choice(26, size=len(s), p=probs)
            out.append("".join(ALPHABET[int(i)] for i in idx))
    return out


def kl(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(p * np.log(p / q)))


def main() -> None:
    top = pl.read_csv(OUT / "top_strings.csv")
    english = np.array([ENGLISH_LETTER_FREQ[ch] for ch in ALPHABET], dtype=float)
    english = english / english.sum()
    uniform = np.full(26, 1 / 26)
    rows = []
    letters = []
    for setting in top["setting"].unique().sort().to_list():
        for method in ("random_uniform", "evolution"):
            runs = top.filter((pl.col("setting") == setting) & (pl.col("method") == method))
            strings = lineage_representatives(runs)
            found = letter_probs(strings)
            counts = np.zeros(26)
            for s in strings:
                for ch in s:
                    counts[ord(ch) - 97] += 1
            chi = stats.chisquare(counts)
            letters.append({
                "setting": setting,
                "method": method,
                "n_strings": len(strings),
                "n_letters": int(counts.sum()),
                "chi2_p_vs_uniform": float(chi.pvalue),
                "kl_to_english": kl(found, english),
                "kl_to_uniform": kl(found, uniform),
            })
            for ref_name, probs in (("uniform", uniform), ("freq_matched", found)):
                rng = make_rng(20261127, "h1_frequency_null", setting, method, ref_name)
                ref = reference(strings, probs, rng)
                enrich = suffix_prefix_enrichment(strings, ref)
                n_sig = enrich.filter(pl.col("p_holm") < 0.05).height
                sig_grams = ",".join(enrich.filter(pl.col("p_holm") < 0.05).sort("p_holm")["gram"].to_list()[:8])
                density = neighborhood_density_test(strings, ref, radius=1, n_resamples=1000, rng=make_rng(20261127, "h1_density", setting, method, ref_name))
                rows.append({
                    "setting": setting,
                    "method": method,
                    "reference": ref_name,
                    "n_strings": len(strings),
                    "n_sig_grams": n_sig,
                    "sig_grams": sig_grams,
                    "density_observed": density["observed_mean"],
                    "density_null": density["null_mean"],
                    "density_p": density["p_value"],
                })
    df = pl.DataFrame(rows)
    frames = []
    for ref_name in ("uniform", "freq_matched"):
        part = df.filter(pl.col("reference") == ref_name)
        frames.append(part.with_columns(pl.Series("density_p_holm", holm(part["density_p"].to_list()))))
    df = pl.concat(frames)
    df.write_csv(OUT / "h1_frequency_null.csv")
    letters_df = pl.DataFrame(letters)
    letters_df.write_csv(OUT / "h1_letter_nonuniformity.csv")
    state = git_state(default_repo_root())
    (OUT / "h1_frequency_null.manifest.json").write_text(json.dumps({"script": "h1_frequency_null.py", "git_sha": state.sha, "dirty": state.dirty, "per_string_reference": PER_STRING, "lineage": "edit<=2 families per run, dedup across runs"}, indent=2))
    with pl.Config(tbl_rows=40, tbl_width_chars=180, fmt_str_lengths=40):
        print(df.sort(["reference", "setting", "method"]))
        print(letters_df)


if __name__ == "__main__":
    main()
