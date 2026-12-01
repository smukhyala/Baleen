"""Check matcher hypotheses against third-party real observations of Krillion's autocorrect.

Reads ``data/real/third_party/observations_v1.csv``, whose README explains the columns. The
hypotheses are the 54 H54 specs (``baleen.matching.grid``) and six variants of the length-tiered
rule (``baleen.matching.tiered``): metric {levenshtein, osa} x drop_s {both, input, none}.

- **Rejection tests.** The game rejected ``typed`` while ``target_surface`` is on the list. A
  hypothesis that accepts ``typed`` against an index holding the target alone is contradicted,
  because the real list holds at least that target.
  - "Strong" tests have target basis ``shown``, ``observed_same_prompt`` or ``stated``.
  - "All" adds ``assumed`` and ``alias_inferred``.
- **Acceptance checks.** The game showed the target. A hypothesis that rejects ``typed`` against
  the target alone "does not reproduce" it. This is weaker evidence, because an alias we can't see
  could close the gap.

Writes ``results/third_party_consistency/{by_hypothesis,by_observation}.csv``.

Usage: PYTHONPATH=src .venv/bin/python scripts/third_party_consistency.py
"""

from __future__ import annotations

import csv
from pathlib import Path

from baleen.matching.grid import hypothesis_grid
from baleen.matching.matcher import Matcher
from baleen.matching.tiered import TieredMatcher, TieredSpec

OBSERVATIONS = Path("data/real/third_party/observations_v1.csv")
OUT = Path("results/third_party_consistency")
STRONG_BASES = ("shown", "observed_same_prompt", "stated")
TIERED_METRICS = ("levenshtein", "osa")
TIERED_DROP_S = ("both", "input", "none")


def hypotheses() -> list[tuple[str, str, object]]:
    out: list[tuple[str, str, object]] = []
    for spec in hypothesis_grid():
        out.append(("H54", spec.label(), Matcher(spec)))
    for metric in TIERED_METRICS:
        for drop_s in TIERED_DROP_S:
            spec = TieredSpec(metric=metric, drop_s=drop_s)
            out.append(("tiered", spec.label(), TieredMatcher(spec)))
    return out


def accepts(matcher, typed: str, target: str) -> bool:
    index = matcher.build_index([target], [target], [0.0])
    return matcher.match(typed, index) is not None


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    with open(OBSERVATIONS, newline="") as handle:
        observations = list(csv.DictReader(handle))
    tested: list[dict] = []
    for row in observations:
        if row["use"] in ("rejection_test", "acceptance_check") and row["target_surface"]:
            tested.append(row)
    by_hypothesis: list[dict] = []
    accepted_by: dict[str, list[str]] = {}
    for row in tested:
        accepted_by[row["obs_id"]] = []
    for family, label, matcher in hypotheses():
        strong_tests = 0
        strong_hits = 0
        all_tests = 0
        all_hits = 0
        checks = 0
        not_reproduced = 0
        contradicted_by: list[str] = []
        missed: list[str] = []
        for row in tested:
            accepted = accepts(matcher, row["typed"], row["target_surface"])
            if accepted:
                accepted_by[row["obs_id"]].append(label)
            if row["use"] == "rejection_test":
                all_tests += 1
                strong = row["target_basis"] in STRONG_BASES
                if strong:
                    strong_tests += 1
                if accepted:
                    all_hits += 1
                    contradicted_by.append(row["obs_id"])
                    if strong:
                        strong_hits += 1
            else:
                checks += 1
                if not accepted:
                    not_reproduced += 1
                    missed.append(row["obs_id"])
        by_hypothesis.append({
            "family": family, "hypothesis": label,
            "strong_rejection_tests": strong_tests, "strong_contradictions": strong_hits,
            "all_rejection_tests": all_tests, "all_contradictions": all_hits,
            "acceptance_checks": checks, "acceptances_not_reproduced": not_reproduced,
            "contradicted_by": " ".join(contradicted_by), "not_reproduced": " ".join(missed),
        })
    by_observation: list[dict] = []
    for row in tested:
        n_h54 = 0
        tiered_labels: list[str] = []
        for label in accepted_by[row["obs_id"]]:
            if label.startswith("tiered/"):
                tiered_labels.append(label)
            else:
                n_h54 += 1
        by_observation.append({
            "obs_id": row["obs_id"], "typed": row["typed"], "target_surface": row["target_surface"],
            "target_basis": row["target_basis"], "use": row["use"], "game": row["result_shown"] or "rejected",
            "h54_specs_accepting": n_h54, "tiered_variants_accepting": " ".join(tiered_labels),
        })
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "by_hypothesis.csv", by_hypothesis)
    write(OUT / "by_observation.csv", by_observation)
    clean_strong = 0
    clean_all = 0
    for row in by_hypothesis:
        if row["family"] == "H54" and row["strong_contradictions"] == 0:
            clean_strong += 1
        if row["family"] == "H54" and row["all_contradictions"] == 0:
            clean_all += 1
    print(f"H54 specs with no strong contradiction: {clean_strong}/54; with none at all: {clean_all}/54")
    for row in by_hypothesis:
        if row["family"] == "tiered":
            print(row["hypothesis"], "| contradictions strong/all:", row["strong_contradictions"], "/", row["all_contradictions"],
                  "| acceptances not reproduced:", row["acceptances_not_reproduced"], row["not_reproduced"])


if __name__ == "__main__":
    main()
