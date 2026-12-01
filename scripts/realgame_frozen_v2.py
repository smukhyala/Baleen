"""Frozen real-game test v2 (docs/realgame_frozen_v2.md).

Two lists of K = 5 strings are built on the simulator (``configs/realgame_frozen_v2.yaml``):
the real archive prompts under the length-tiered rule. They are frozen before any dive dated
2026-12-01 or later is played.

    python -m baleen.cli run configs/realgame_frozen_v2.yaml   # simulator discovery (clean tree)
    PYTHONPATH=src python scripts/realgame_frozen_v2.py freeze  # pick the lists, freeze, write sheets
    PYTHONPATH=src python scripts/realgame_frozen_v2.py predict # exploratory simulated prediction

The selection rule, play order and e-process are v1's (``scripts/realgame_frozen.py``) and are
imported from it, so the two tests cannot drift apart. Nothing here contacts the game.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from baleen.core.seeding import make_rng

ROOT = Path("data/real/realgame_v2")
RUN = Path("results/realgame_frozen_v2")
PROTOCOL = "docs/realgame_frozen_v2.md"
ARMS = (("A", "E_fs"), ("B", "random_freq"))
COIN_SEED = 2026120113  # randomized design: which list each question gets (burned)
PREDICT_SEED = 2026120114  # exploratory prediction: dive resampling and coins (burned)
FIRST_DATE = datetime.date(2026, 12, 1)
LAST_DATE = datetime.date(2027, 5, 31)
QUESTIONS_PER_DIVE = 7
TEST_FROM = "2026-11-18"
N_SEQUENCES = 200
SEQUENCE_DIVES = 150


def _v1():
    spec = importlib.util.spec_from_file_location("realgame_frozen", Path("scripts/realgame_frozen.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["realgame_frozen"] = module
    spec.loader.exec_module(module)
    return module


def assignment(date: str, question_no: int) -> str:
    """The list ("A" or "B") a question gets under the randomized design."""
    coin = int(make_rng(COIN_SEED, date, question_no).integers(2))
    if coin == 0:
        return "A"
    return "B"


def write_assignments(path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("dive", "question_no", "list"))
        day = FIRST_DATE
        while day <= LAST_DATE:
            date = day.isoformat()
            for question_no in range(1, QUESTIONS_PER_DIVE + 1):
                writer.writerow((date, question_no, assignment(date, question_no)))
            day = day + datetime.timedelta(days=1)


def cmd_freeze(_: argparse.Namespace) -> int:
    from baleen.core.types import Candidate
    from baleen.data.manifest import freeze_prediction_manifest
    from baleen.data.store import reconstructed_cid

    v1 = _v1()
    manifest = json.loads((RUN / "manifest.json").read_text())
    if manifest["git"]["dirty"] is not False or manifest["validation"]["errors"] != 0:
        raise SystemExit("the discovery run must be clean with 0 validation errors")
    discovery = RUN / "discovery.csv"
    if hashlib.sha256(discovery.read_bytes()).hexdigest() != manifest["output_sha256"]["discovery.csv"]:
        raise SystemExit("discovery.csv does not match its manifest anchor")
    rows = v1.read_csv(discovery)
    lists: dict[str, list[str]] = {}
    selection: dict[str, dict] = {}
    candidates: list[Candidate] = []
    scores: list[float | None] = []
    for label, method in ARMS:
        seed, chosen, all_scores = v1.select_list(rows, method)
        strings: list[str] = []
        for row in chosen:
            strings.append(row["string"])
            origin = f"realgame_v2:{label}:{method}:seed{seed}"
            candidates.append(Candidate(string=row["string"], origin=origin, parent_ids=(), cid=reconstructed_cid(row["string"], origin, [])))
            scores.append(None if row["val_mean"] == "" else float(row["val_mean"]))
        lists[label] = strings
        selection[label] = {"method": method, "discovery_seed": seed, "val_score": all_scores[seed], "val_score_by_seed": all_scores}
    overlap = set(lists["A"]) & set(lists["B"])
    if overlap:
        raise SystemExit(f"lists A and B share strings {sorted(overlap)}; the protocol has no rule for this")
    meta = {
        "protocol": PROTOCOL,
        "run": str(RUN),
        "run_git_sha": manifest["git"]["sha"],
        "config_hash": manifest["config_hash"],
        "discovery_sha256": manifest["output_sha256"]["discovery.csv"],
        "K": v1.K,
        "D": v1.D,
        "lists": lists,
        "selection": selection,
        "coin_seed": COIN_SEED,
        "first_dive": FIRST_DATE.isoformat(),
    }
    path = freeze_prediction_manifest(candidates, manifest["config_hash"], ROOT / "predictions", scores=scores, metadata=meta)
    v1.write_dive_template(lists["A"], lists["B"], ROOT / "dive_TEMPLATE_paired.csv")
    write_assignments(ROOT / "assignments.csv")
    (ROOT / "log").mkdir(parents=True, exist_ok=True)
    (ROOT / "log" / ".gitkeep").write_text("")
    print(f"froze {path}")
    for label, _ in ARMS:
        print(f"list {label} ({selection[label]['method']}, seed {selection[label]['discovery_seed']}): {', '.join(lists[label])}")
    return 0


def frozen_lists() -> dict[str, list[str]]:
    paths = sorted((ROOT / "predictions").glob("*.json"))
    if len(paths) != 1:
        raise SystemExit(f"expected exactly one frozen manifest in {ROOT / 'predictions'}, found {len(paths)}")
    return json.loads(paths[0].read_text())["metadata"]["lists"]


def _question_scores(archive, cid: str, lists: dict[str, list[str]]) -> dict[str, dict[str, float]]:
    """Paired (sum over distinct answers) and first-accept scores of each list on one prompt."""
    from baleen.matching.tiered import TieredMatcher, TieredSpec

    matcher = TieredMatcher(TieredSpec())
    category = archive.lexicon.categories[cid]
    surfaces: list[str] = []
    keys: list[str] = []
    priors: list[float] = []
    for member in category.members:
        for surface in member.surfaces():
            surfaces.append(surface)
            keys.append(member.canonical)
            priors.append(member.zipf)
    index = matcher.build_index(surfaces, keys, priors)
    out: dict[str, dict[str, float]] = {}
    for label in ("A", "B"):
        credited: dict[str, float] = {}
        first = 0.0
        found = False
        for string in lists[label]:
            result = matcher.match(string, index)
            if result is None:
                continue
            points = float(archive.scores[cid][result.key])
            credited[result.key] = points
            if not found:
                first = points
                found = True
        paired = 0.0
        for value in credited.values():
            paired += value
        out[label] = {"paired": paired, "first": first}
    return out


def _dives_to_cross(v1, dive_stats: list[list[tuple[float, float]]], design: str, rng) -> dict:
    """Resample test-period dives into long sequences and run the frozen e-process.

    ``dive_stats`` holds, per dive, one (score_A, score_B) pair per question.
    """
    threshold = 1.0 / v1.ALPHA
    crossings: list[int] = []  # a sequence that never crosses counts as SEQUENCE_DIVES + 1
    never = 0
    for _ in range(N_SEQUENCES):
        statistics: list[float] = []
        for _ in range(SEQUENCE_DIVES):
            dive = dive_stats[int(rng.integers(len(dive_stats)))]
            total = 0.0
            for score_a, score_b in dive:
                if design == "paired":
                    total += score_a - score_b
                elif int(rng.integers(2)) == 0:
                    total += score_a
                else:
                    total -= score_b
            statistics.append(total)
        path = v1.e_process(statistics)
        first = None
        for t, value in enumerate(path, start=1):
            if value >= threshold:
                first = t
                break
        if first is None:
            never += 1
            crossings.append(SEQUENCE_DIVES + 1)
        else:
            crossings.append(first)
    crossings.sort()
    median = crossings[len(crossings) // 2]
    median_text = str(median)
    if median > SEQUENCE_DIVES:
        median_text = f">{SEQUENCE_DIVES}"
    return {"design": design, "share_never_within": round(never / N_SEQUENCES, 3), "sequence_dives": SEQUENCE_DIVES,
            "median_dives_to_e20": median_text}


def cmd_predict(_: argparse.Namespace) -> int:
    """EXPLORATORY: the frozen lists on the simulated test period (2026-11-18 .. 11-30)."""
    from baleen.environments import krillion_archive as ka

    v1 = _v1()
    lists = frozen_lists()
    rows: list[dict] = []
    summary: list[dict] = []
    for mode, archive in (("archive", ka.load_archive()), ("aliases", ka.load_archive(alias_path=ka.DEFAULT_ALIAS_PATH))):
        by_dive: dict[str, list[tuple[float, float]]] = {}
        first_a = 0.0
        first_b = 0.0
        paired_a = 0.0
        paired_b = 0.0
        n = 0
        for cid in sorted(archive.lexicon.categories):
            date = archive.dates[cid]
            if date < TEST_FROM:
                continue
            if mode == "aliases":
                has_alias = False
                for member in archive.lexicon.categories[cid].members:
                    if member.aliases:
                        has_alias = True
                        break
                if not has_alias:
                    continue
            scores = _question_scores(archive, cid, lists)
            rows.append({"mode": mode, "cid": cid, "date": date, "A_paired": scores["A"]["paired"], "B_paired": scores["B"]["paired"],
                         "A_first": scores["A"]["first"], "B_first": scores["B"]["first"]})
            n += 1
            paired_a += scores["A"]["paired"]
            paired_b += scores["B"]["paired"]
            first_a += scores["A"]["first"]
            first_b += scores["B"]["first"]
            by_dive.setdefault(date, [])
        for design in ("paired", "randomized"):
            dive_stats: list[list[tuple[float, float]]] = []
            for date in sorted(by_dive):
                questions: list[tuple[float, float]] = []
                for row in rows:
                    if row["mode"] == mode and row["date"] == date:
                        if design == "paired":
                            questions.append((row["A_paired"], row["B_paired"]))
                        else:
                            questions.append((row["A_first"], row["B_first"]))
                dive_stats.append(questions)
            power = _dives_to_cross(v1, dive_stats, design, make_rng(PREDICT_SEED, mode, design))
            if design == "paired":
                a_mean, b_mean = paired_a / n, paired_b / n
            else:
                a_mean, b_mean = first_a / n, first_b / n
            summary.append({"mode": mode, "design": design, "n_prompts": n, "n_dives": len(dive_stats),
                            "A_points_per_question": round(a_mean, 2), "B_points_per_question": round(b_mean, 2),
                            **power, "label": "EXPLORATORY SIMULATION (tiered rule; test-period prompts)"})
    out = RUN / "prediction"
    out.mkdir(parents=True, exist_ok=True)
    for path, data in ((out / "prediction_by_prompt.csv", rows), (out / "prediction_summary.csv", summary)):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0].keys()))
            writer.writeheader()
            for row in data:
                writer.writerow(row)
    for row in summary:
        print(row)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze").set_defaults(func=cmd_freeze)
    sub.add_parser("predict").set_defaults(func=cmd_predict)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
