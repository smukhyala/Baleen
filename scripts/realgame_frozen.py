"""Frozen real-game test v1 (docs/realgame_frozen_v1.md; spec §11, frozen-model track).

Two lists of K = 5 strings are frozen before any real question is seen. Both are built on the
simulator from v2 DEV categories only:
- List A, from the method (E_fs);
- List B, from the control (random_freq).

The user types both lists, by hand, into every question of each daily dive and logs what the game
shows. Nothing here contacts the game.

    PYTHONPATH=src python scripts/realgame_frozen.py pools     # write the dev-only pools file (before the run)
    python -m baleen.cli run configs/realgame_frozen_v1.yaml   # simulator discovery (clean tree)
    PYTHONPATH=src python scripts/realgame_frozen.py freeze    # pick the lists, freeze the manifest + play sheet
    PYTHONPATH=src python scripts/realgame_frozen.py analyze   # score the logged dives (anytime-valid)

Log one CSV per dive in data/real/realgame_v1/log/, copied from dive_TEMPLATE.csv. Fill in
``answer_shown`` and ``points_shown``, leaving both blank when the game rejects the string.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

from baleen.core.seeding import make_rng
from baleen.environments.lexicon import ids_sha256

ROOT = Path("data/real/realgame_v1")
POOLS = ROOT / "pools.json"
LOG_DIR = ROOT / "log"
RUN = Path("results/realgame_frozen_v1")
CONFIG = Path("configs/realgame_frozen_v1.yaml")
V2_POOLS = Path("data/lexicons/v2_pools.json")
PROTOCOL = "docs/realgame_frozen_v1.md"

POOLS_SEED = 2026113023  # carves 6 dev categories out as the simulator's (irrelevant) test slice
N_SIM_TEST = 6
K = 5
D = 8000
ARMS = (("A", "E_fs"), ("B", "random_freq"))
QUESTIONS_PER_DIVE = 7
ALPHA = 0.05
LAMBDAS = (-0.8, -0.5, -0.3, -0.15, 0.15, 0.3, 0.5, 0.8)
LOG_COLUMNS = ("dive", "question_no", "question_text", "guess_no", "string", "answer_shown", "points_shown")


# ----------------------------------------------------------------------------- pools
def build_pools() -> dict:
    """v2 DEV categories only: 6 carved out as a simulated test slice, the rest for train/val."""
    v2 = json.loads(V2_POOLS.read_text())
    dev_sorted = sorted(v2["dev"])
    rng = make_rng(POOLS_SEED, "realgame_v1", "sim_test_categories")
    picked = rng.choice(len(dev_sorted), size=N_SIM_TEST, replace=False)
    test_ids: list[str] = []
    for index in sorted(int(i) for i in picked):
        test_ids.append(dev_sorted[index])
    train_val: list[str] = []
    for cid in dev_sorted:
        if cid not in test_ids:
            train_val.append(cid)
    return {
        "note": "Frozen real-game test v1: v2 DEV categories only. 'confirmatory' is a simulated test slice of 6 dev categories, not sealed.",
        "dev": train_val,
        "confirmatory": sorted(test_ids),
        "dev_sha256": ids_sha256(train_val),
        "confirmatory_sha256": ids_sha256(test_ids),
        "lexicon": v2["lexicon"],
        "lexicon_sha256": v2["lexicon_sha256"],
    }


def cmd_pools(_: argparse.Namespace) -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    POOLS.write_text(json.dumps(build_pools(), indent=2) + "\n")
    print(f"wrote {POOLS}")
    return 0


# ----------------------------------------------------------------------------- lists
def unit_rows(discovery_rows: list[dict], method: str) -> dict[int, list[dict]]:
    """Deployed rows (rank < K) of each discovery seed of ``method`` at D, sorted by rank."""
    by_seed: dict[int, list[dict]] = {}
    for row in discovery_rows:
        if row["method"] != method or int(row["D"]) != D:
            continue
        rank = int(row["rank"])
        if rank >= K:
            continue
        seed = int(row["discovery_seed"])
        if seed not in by_seed:
            by_seed[seed] = []
        by_seed[seed].append(row)
    for seed in by_seed:
        by_seed[seed].sort(key=lambda r: int(r["rank"]))
        if len(by_seed[seed]) != K:
            raise SystemExit(f"{method} seed {seed}: expected {K} deployed rows, found {len(by_seed[seed])}")
    return by_seed


def val_score(rows: list[dict]) -> float:
    """Pre-registered selection score: mean raw validation reward of the K deployed strings (missing = 0)."""
    total = 0.0
    for row in rows:
        value = row.get("val_mean")
        if value is None or value == "":
            continue
        total += float(value)
    return total / len(rows)


def select_list(discovery_rows: list[dict], method: str) -> tuple[int, list[dict], dict[int, float]]:
    """Best discovery seed by ``val_score``; ties go to the lowest seed. Uses validation data only."""
    units = unit_rows(discovery_rows, method)
    scores: dict[int, float] = {}
    best_seed = -1
    best_score = -math.inf
    for seed in sorted(units):
        scores[seed] = val_score(units[seed])
        if scores[seed] > best_score:
            best_score = scores[seed]
            best_seed = seed
    return best_seed, units[best_seed], scores


def play_order(list_a: list[str], list_b: list[str], question_no: int) -> list[tuple[str, str]]:
    """Interleave the lists, A first on odd questions and B first on even ones. Returns (label, string) pairs."""
    first, second = ("A", list_a), ("B", list_b)
    if question_no % 2 == 0:
        first, second = second, first
    out: list[tuple[str, str]] = []
    for index in range(K):
        out.append((first[0], first[1][index]))
        out.append((second[0], second[1][index]))
    return out


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_dive_template(list_a: list[str], list_b: list[str], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(LOG_COLUMNS)
        for question_no in range(1, QUESTIONS_PER_DIVE + 1):
            guesses = play_order(list_a, list_b, question_no)
            for guess_no, pair in enumerate(guesses, start=1):
                writer.writerow(["", question_no, "", guess_no, pair[1], "", ""])


def cmd_freeze(_: argparse.Namespace) -> int:
    from baleen.core.types import Candidate
    from baleen.data.manifest import freeze_prediction_manifest
    from baleen.data.store import reconstructed_cid

    manifest = json.loads((RUN / "manifest.json").read_text())
    if manifest["git"]["dirty"] is not False or manifest["validation"]["errors"] != 0:
        raise SystemExit("the discovery run must be clean with 0 validation errors")
    discovery = RUN / "discovery.csv"
    if hashlib.sha256(discovery.read_bytes()).hexdigest() != manifest["output_sha256"]["discovery.csv"]:
        raise SystemExit("discovery.csv does not match its manifest anchor")
    rows = read_csv(discovery)
    lists: dict[str, list[str]] = {}
    selection: dict[str, dict] = {}
    candidates: list[Candidate] = []
    scores: list[float | None] = []
    for label, method in ARMS:
        seed, chosen, all_scores = select_list(rows, method)
        strings: list[str] = []
        for row in chosen:
            strings.append(row["string"])
            origin = f"realgame_v1:{label}:{method}:seed{seed}"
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
        "K": K,
        "D": D,
        "lists": lists,
        "selection": selection,
    }
    path = freeze_prediction_manifest(candidates, manifest["config_hash"], ROOT / "predictions", scores=scores, metadata=meta)
    write_dive_template(lists["A"], lists["B"], ROOT / "dive_TEMPLATE.csv")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / ".gitkeep").write_text("")
    print(f"froze {path}")
    for label, _ in ARMS:
        print(f"list {label} ({selection[label]['method']}, seed {selection[label]['discovery_seed']}): {', '.join(lists[label])}")
    return 0


# ----------------------------------------------------------------------------- scoring
def frozen_lists() -> dict[str, list[str]]:
    paths = sorted((ROOT / "predictions").glob("*.json"))
    if len(paths) != 1:
        raise SystemExit(f"expected exactly one frozen manifest in {ROOT / 'predictions'}, found {len(paths)}")
    body = json.loads(paths[0].read_text())
    return body["metadata"]["lists"]


def normalize_answer(text: str) -> str:
    return " ".join(text.strip().lower().split())


def validate_dive(rows: list[dict], lists: dict[str, list[str]], name: str) -> None:
    questions: dict[int, list[dict]] = {}
    for row in rows:
        question_no = int(row["question_no"])
        if question_no not in questions:
            questions[question_no] = []
        questions[question_no].append(row)
    for question_no, q_rows in questions.items():
        expected = play_order(lists["A"], lists["B"], question_no)
        q_rows.sort(key=lambda r: int(r["guess_no"]))
        if len(q_rows) != len(expected):
            raise SystemExit(f"{name} question {question_no}: {len(q_rows)} guesses logged, expected {len(expected)}")
        for index, row in enumerate(q_rows):
            if row["string"].strip() != expected[index][1]:
                raise SystemExit(f"{name} question {question_no} guess {index + 1}: logged {row['string']!r}, frozen order says {expected[index][1]!r}")
            answer = (row.get("answer_shown") or "").strip()
            points = (row.get("points_shown") or "").strip()
            if answer == "" and points not in ("", "0"):
                raise SystemExit(f"{name} question {question_no} guess {index + 1}: points without an answer")
            if answer != "":
                if points == "":
                    raise SystemExit(f"{name} question {question_no} guess {index + 1}: answer without points")
                if float(points) < 0:
                    raise SystemExit(f"{name} question {question_no} guess {index + 1}: negative points")


def score_question(q_rows: list[dict], lists: dict[str, list[str]]) -> dict[str, float]:
    """Each list's score on one question: the sum over DISTINCT answers its strings hit.

    An answer's points come from any guess that revealed it. The game shows the points again on a
    repeat, so the score of one list does not depend on what the other list hit first.
    """
    points_of: dict[str, float] = {}
    answer_of: dict[str, str] = {}
    for row in q_rows:
        answer = normalize_answer(row.get("answer_shown") or "")
        if answer == "":
            continue
        answer_of[row["string"].strip()] = answer
        value = float(row["points_shown"])
        if answer not in points_of or value > points_of[answer]:
            points_of[answer] = value
    out: dict[str, float] = {}
    for label, strings in lists.items():
        hit: set[str] = set()
        for string in strings:
            if string in answer_of:
                hit.add(answer_of[string])
        total = 0.0
        for answer in sorted(hit):
            total += points_of[answer]
        out[label] = total
    return out


def score_dive(rows: list[dict], lists: dict[str, list[str]]) -> list[dict]:
    questions: dict[int, list[dict]] = {}
    for row in rows:
        question_no = int(row["question_no"])
        if question_no not in questions:
            questions[question_no] = []
        questions[question_no].append(row)
    out = []
    for question_no in sorted(questions):
        scores = score_question(questions[question_no], lists)
        accepted = {"A": 0, "B": 0}
        for row in questions[question_no]:
            if (row.get("answer_shown") or "").strip() == "":
                continue
            for label in ("A", "B"):
                if row["string"].strip() in lists[label]:
                    accepted[label] += 1
        out.append({"question_no": question_no, "A": scores["A"], "B": scores["B"], "diff": scores["A"] - scores["B"],
                    "accepted_A": accepted["A"], "accepted_B": accepted["B"]})
    return out


# ----------------------------------------------------------------------------- anytime-valid test
def betting_terms(dive_diffs: list[float]) -> list[float]:
    """x_t = sign(D_t) * |D_t| / (|D_t| + s_t), with s_t the median |D| of EARLIER dives (1.0 at first or if 0).

    Under H0 (each dive's A - B total is symmetric about 0 given the past), E[x_t | past] = 0,
    because s_t is fixed before dive t.
    """
    terms: list[float] = []
    past: list[float] = []
    for value in dive_diffs:
        scale = 1.0
        if past:
            ordered = sorted(past)
            middle = len(ordered) // 2
            if len(ordered) % 2 == 1:
                median = ordered[middle]
            else:
                median = 0.5 * (ordered[middle - 1] + ordered[middle])
            if median > 0:
                scale = median
        magnitude = abs(value)
        sign = 0.0
        if value > 0:
            sign = 1.0
        elif value < 0:
            sign = -1.0
        terms.append(sign * magnitude / (magnitude + scale))
        past.append(magnitude)
    return terms


def e_process(dive_diffs: list[float]) -> list[float]:
    """Running e-value: the average over LAMBDAS of prod(1 + lambda * x_t). Reject H0 once it is at least 1/ALPHA."""
    wealth: list[float] = []
    for _ in LAMBDAS:
        wealth.append(1.0)
    path: list[float] = []
    for x in betting_terms(dive_diffs):
        total = 0.0
        for index, lam in enumerate(LAMBDAS):
            wealth[index] *= 1.0 + lam * x
            total += wealth[index]
        path.append(total / len(LAMBDAS))
    return path


def cmd_analyze(_: argparse.Namespace) -> int:
    lists = frozen_lists()
    paths = sorted(LOG_DIR.glob("*.csv"))
    if not paths:
        print(f"no logged dives in {LOG_DIR} yet")
        return 0
    per_question: list[dict] = []
    per_dive: list[dict] = []
    for path in paths:
        rows = read_csv(path)
        validate_dive(rows, lists, path.name)
        scored = score_dive(rows, lists)
        dive_total = 0.0
        for item in scored:
            item["dive"] = path.stem
            per_question.append(item)
            dive_total += item["diff"]
        per_dive.append({"dive": path.stem, "questions": len(scored), "diff": dive_total})
    path_e = e_process([d["diff"] for d in per_dive])
    crossed_at = None
    for index, value in enumerate(path_e):
        if value >= 1.0 / ALPHA and crossed_at is None:
            crossed_at = index
    n_q = len(per_question)
    sum_a = 0.0
    sum_b = 0.0
    acc_a = 0
    acc_b = 0
    for item in per_question:
        sum_a += item["A"]
        sum_b += item["B"]
        acc_a += item["accepted_A"]
        acc_b += item["accepted_B"]
    print(f"dives {len(per_dive)}, questions {n_q}")
    print(f"mean score per question: A (method) {sum_a / n_q:.3f}, B (control) {sum_b / n_q:.3f}, A - B {(sum_a - sum_b) / n_q:+.3f}")
    print(f"accepted strings per question: A {acc_a / n_q:.2f} of {K}, B {acc_b / n_q:.2f} of {K}")
    print(f"e-value now {path_e[-1]:.3f} (reject 'no difference' at >= {1.0 / ALPHA:.0f}, checked any time)")
    if crossed_at is None:
        print("decision: not yet; keep logging")
    else:
        direction = "A (method) better" if sum_a > sum_b else "B (control) better"
        print(f"decision: difference detected at dive {crossed_at + 1} ({per_dive[crossed_at]['dive']}); {direction}")
    out = ROOT / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_dive.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dive", "questions", "A_minus_B", "e_value"])
        for index, item in enumerate(per_dive):
            writer.writerow([item["dive"], item["questions"], item["diff"], f"{path_e[index]:.6g}"])
    with (out / "per_question.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dive", "question_no", "A", "B", "A_minus_B", "accepted_A", "accepted_B"])
        for item in per_question:
            writer.writerow([item["dive"], item["question_no"], item["A"], item["B"], item["diff"], item["accepted_A"], item["accepted_B"]])
    print(f"wrote {out}/per_dive.csv and per_question.csv")
    return 0


# ----------------------------------------------------------------------------- chat paste -> log
PASTE_HELP = """Paste format (one dive). Every question 1-7 must appear exactly once:

    2026-12-01
    Q1 (Name a fish): aerota = aria 6, icone = icon 2
    Q2: none
    Q3: skipped
    ...

- 'string = answer points' for every frozen string the game ACCEPTED: the answer as shown, then its points.
- Every frozen string not listed under a question was rejected.
- 'none' means all 10 were rejected. 'skipped' means the question was not played (no rows).
- The question text in parentheses is optional.
"""
DATE_LINE = re.compile(r"^(?:dive\s+)?(\d{4}-\d{2}-\d{2})$", re.IGNORECASE)
QUESTION_LINE = re.compile(r"^q\s*(\d+)\s*(?:\((.*)\))?\s*:\s*(.*)$", re.IGNORECASE)
HIT_ITEM = re.compile(r"^([a-z]+)\s*=\s*(.+?)\s+(\d+(?:\.\d+)?)$", re.IGNORECASE)


def parse_paste(text: str, lists: dict[str, list[str]]) -> tuple[str, list[dict]]:
    """Turn one pasted dive into log rows in the frozen order. Raises SystemExit on anything ambiguous."""
    frozen: set[str] = set()
    for strings in lists.values():
        for string in strings:
            frozen.add(string)
    lines: list[str] = []
    for raw_line in text.splitlines():
        if raw_line.strip() != "":
            lines.append(raw_line.strip())
    if not lines:
        raise SystemExit("empty paste")
    date_match = DATE_LINE.match(lines[0])
    if date_match is None:
        raise SystemExit(f"first line must be the dive date (YYYY-MM-DD), got {lines[0]!r}")
    dive = date_match.group(1)
    questions: dict[int, tuple[str, str]] = {}
    for line in lines[1:]:
        match = QUESTION_LINE.match(line)
        if match is None:
            raise SystemExit(f"cannot read line {line!r}; expected 'Qn: ...'")
        number = int(match.group(1))
        if number < 1 or number > QUESTIONS_PER_DIVE:
            raise SystemExit(f"question number {number} is outside 1-{QUESTIONS_PER_DIVE}")
        if number in questions:
            raise SystemExit(f"question {number} appears twice")
        questions[number] = ((match.group(2) or "").strip(), match.group(3).strip())
    missing = []
    for number in range(1, QUESTIONS_PER_DIVE + 1):
        if number not in questions:
            missing.append(number)
    if missing:
        raise SystemExit(f"questions {missing} are missing; write 'none' or 'skipped' for them")
    rows: list[dict] = []
    for number in range(1, QUESTIONS_PER_DIVE + 1):
        question_text, body = questions[number]
        if body.lower() == "skipped":
            continue
        hits: dict[str, tuple[str, str]] = {}
        if body.lower() != "none":
            for item in body.split(","):
                hit = HIT_ITEM.match(item.strip())
                if hit is None:
                    raise SystemExit(f"Q{number}: cannot read {item.strip()!r}; expected 'string = answer points'")
                string = hit.group(1).lower()
                if string not in frozen:
                    raise SystemExit(f"Q{number}: {string!r} is not one of the 10 frozen strings")
                if string in hits:
                    raise SystemExit(f"Q{number}: {string!r} is listed twice")
                hits[string] = (hit.group(2).strip(), hit.group(3))
        for guess_no, pair in enumerate(play_order(lists["A"], lists["B"], number), start=1):
            answer, points = hits.get(pair[1], ("", ""))
            rows.append({"dive": dive, "question_no": str(number), "question_text": question_text, "guess_no": str(guess_no),
                         "string": pair[1], "answer_shown": answer, "points_shown": points})
    return dive, rows


def cmd_paste(args: argparse.Namespace) -> int:
    lists = frozen_lists()
    raw_path = Path(args.raw)
    dive, rows = parse_paste(raw_path.read_text(), lists)
    validate_dive(rows, lists, raw_path.name)
    out = LOG_DIR / f"{dive}.csv"
    if out.exists():
        raise SystemExit(f"{out} already exists; logged dives are never overwritten (add a dated deviation note instead)")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(LOG_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    played = len({row["question_no"] for row in rows})
    accepted = 0
    for row in rows:
        if row["answer_shown"] != "":
            accepted += 1
    print(f"wrote {out}: {played} questions played, {accepted} accepted guesses")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("pools").set_defaults(func=cmd_pools)
    sub.add_parser("freeze").set_defaults(func=cmd_freeze)
    sub.add_parser("analyze").set_defaults(func=cmd_analyze)
    paste = sub.add_parser("paste", description=PASTE_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    paste.add_argument("raw", help=f"the verbatim paste, saved as {ROOT}/raw/<date>.txt")
    paste.set_defaults(func=cmd_paste)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
