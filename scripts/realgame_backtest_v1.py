"""EXPLORATORY, SIMULATED backtest of the frozen real-game lists (v1) on the Krillion archive.

**What it does.** It runs the two frozen lists of ``docs/realgame_frozen_v1.md``, read from the
immutable prediction manifest, on every archived prompt (966 prompts, 138 dives;
``environments/krillion_archive.py``). It does this under each of the 54 matcher hypotheses
(H54). Scoring follows the frozen protocol: per prompt and list, the sum of points over the
DISTINCT answers the list's strings hit. Points are the real tier scores (100/85/60/30/15/10).
Per dive, D = sum over its prompts of (A - B).

**What it is not.**
- It is not real-game evidence. The answer lists and tiers are real (as stored by the archive),
  but the matcher is our hypothesis and the game's aliases are missing.
- It changes nothing in the frozen real-game test, whose venue stays hand-played dives on
  krillion.io.
- The lists never saw any archive prompt (they were built on OEWN v2 dev categories), so
  every prompt is out of sample.

**Side check (``screen_check.csv``).** The user's 2026-11-30 daily screen (saved verbatim in
``data/real/realgame_v1/excluded/``) shows two typed strings that the game REJECTED, shown in
quotes with 0 points. One is "aerian" on "Name a bone or joint in the human body"; the other is
"aeritl" on "Name a surgery or procedure people get for cosmetic reasons". The screen's question
texts are matched exactly to the archive's 2026-11-30 prompts. For each hypothesis the check
records whether it ACCEPTS those strings. A hypothesis that accepts one is contradicted by a
real observation. Nothing is inferred about the screen's accepted answers, because the screen
does not show which strings produced them.

Outputs in ``results/realgame_backtest_v1/``:
- ``by_spec.csv``: one row per hypothesis.
- ``by_group.csv``: metric x threshold x prompt-size bin.
- ``by_string.csv``: each string alone.
- ``overall.csv``: the uniform mixture over H54, i.e. krillion_mixed in expectation.
- ``screen_check.csv``
- ``raw/per_prompt.csv`` (gitignored).

No answer text is written.

**Alias variants** (added after the first run; the defaults reproduce it):
- ``--aliased-prompts``: only the 56 prompts that have official aliases (8 dives), with no
  aliases. This is the baseline for the next option.
- ``--aliases``: the same 56 prompts WITH the official aliases (``aliases: true``).

Both write to their own output directory. The screen check needs the 2026-11-30 prompts, which
have no alias records, so it is skipped there.

Usage: python scripts/realgame_backtest_v1.py [--workers 6] [--aliased-prompts | --aliases]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from baleen.core.registry import FAMILIES
from baleen.core.types import ComponentSpec
from baleen.environments import krillion_archive as ka
from baleen.matching.grid import hypothesis_grid
from baleen.plugins import load_all

MANIFEST = Path("data/real/realgame_v1/predictions/predictions_20261130T214340Z_08a9dffdaebd3d20.json")
SCREEN = Path("data/real/realgame_v1/excluded/received_2026-11-30_daily_summary.txt")
OUT = Path("results/realgame_backtest_v1")
SCREEN_DATE = "2026-11-30"
SCREEN_REJECTIONS = (
    ("Name a bone or joint in the human body", "aerian"),
    ("Name a surgery or procedure people get for cosmetic reasons", "aeritl"),
)
SIZE_BINS = ((0, 1000, "<1k"), (1000, 10000, "1k-10k"), (10000, 10**9, ">=10k"))


def frozen_lists() -> dict[str, list[str]]:
    body = json.loads(MANIFEST.read_text())
    lists: dict[str, list[str]] = {"A": [], "B": []}
    for candidate in sorted(body["candidates"], key=lambda c: c["rank"]):
        label = candidate["origin"].split(":")[1]
        lists[label].append(candidate["string"])
    if len(lists["A"]) != 5 or len(lists["B"]) != 5:
        raise SystemExit(f"unexpected frozen lists {lists}")
    return lists


def size_bin(n: int) -> str:
    for lo, hi, label in SIZE_BINS:
        if lo <= n < hi:
            return label
    raise ValueError(n)


def aliased_category_ids() -> list[str]:
    archive = ka.load_archive(alias_path=ka.DEFAULT_ALIAS_PATH)
    out: list[str] = []
    for cid, category in archive.lexicon.categories.items():
        for member in category.members:
            if member.aliases:
                out.append(cid)
                break
    return sorted(out)


def run_spec(task: tuple[int, dict, dict[str, list[str]], bool, list[str] | None]) -> dict:
    """All prompts under one hypothesis. Returns per-prompt rows, per-string rows, screen rows."""
    index, spec, lists, aliases, only = task
    load_all()
    params: dict = {"matcher": spec}
    if aliases:
        params["aliases"] = True
        archive = ka.load_archive(alias_path=ka.DEFAULT_ALIAS_PATH)
    else:
        archive = ka.load_archive()
    family = FAMILIES.build(ComponentSpec(name=ka.FUZZY_NAME, params=params))
    category_ids = sorted(archive.lexicon.categories) if only is None else list(only)
    env = family.make_environment(env_id=f"bt{index}", split="test", category_ids=category_ids, instance_seed=0, world_seed=0)
    label = env._matcher_spec.label()
    prompt_rows: list[dict] = []
    string_rows: list[dict] = []
    for cid in category_ids:
        n_answers = len(archive.lexicon.categories[cid].members)
        for list_name in ("A", "B"):
            credited: dict[str, float] = {}
            n_accepted = 0
            for string in lists[list_name]:
                truth = env._resolve(cid, string)
                points = 0.0
                if truth is not None:
                    n_accepted += 1
                    points = truth.raw_reward * 10.0
                    credited[truth.canonical_id] = points
                string_rows.append({"spec": label, "cid": cid, "list": list_name, "string": string,
                                    "accepted": int(truth is not None), "points": points})
            total = 0.0
            for value in credited.values():
                total += value
            prompt_rows.append({"spec": label, "cid": cid, "date": archive.dates[cid], "n_answers": n_answers,
                                "list": list_name, "n_accepted": n_accepted, "n_distinct": len(credited), "points": total})
    screen_rows: list[dict] = []
    texts: dict[str, str] = {}
    for cid in category_ids:
        if archive.dates[cid] == SCREEN_DATE:
            texts[archive.lexicon.categories[cid].question_text] = cid
    for question_text, string in SCREEN_REJECTIONS:
        if question_text not in texts:
            continue
        cid = texts[question_text]
        truth = env._resolve(cid, string)
        screen_rows.append({"spec": label, "cid": cid, "string": string, "accepted_by_hypothesis": int(truth is not None),
                            "observed_in_game": "rejected"})
    spec_fields = env._matcher_spec.model_dump(mode="json")
    return {"label": label, "spec": spec_fields, "prompts": prompt_rows, "strings": string_rows, "screen": screen_rows}


def mean(values: list[float]) -> float:
    total = 0.0
    for value in values:
        total += value
    return total / len(values) if values else float("nan")


def t_interval(values: list[float]) -> tuple[float, float, float]:
    n = len(values)
    m = mean(values)
    if n < 2:
        return m, float("nan"), float("nan")
    ss = 0.0
    for value in values:
        ss += (value - m) ** 2
    se = math.sqrt(ss / (n - 1) / n)
    return m, m - 1.96 * se, m + 1.96 * se


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def r4(value: float) -> float:
    return round(value, 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--aliased-prompts", action="store_true", help="only the 56 prompts with official aliases, no aliases")
    variant.add_argument("--aliases", action="store_true", help="the 56 prompts with official aliases, WITH aliases")
    args = parser.parse_args()
    out = OUT
    only: list[str] | None = None
    if args.aliased_prompts:
        out = Path(str(OUT) + "_aliased_prompts")
        only = aliased_category_ids()
    if args.aliases:
        out = Path(str(OUT) + "_aliases")
        only = aliased_category_ids()
    lists = frozen_lists()
    screen_text = SCREEN.read_text()
    for question_text, string in SCREEN_REJECTIONS:
        if question_text not in screen_text or f'"{string}"' not in screen_text:
            raise SystemExit(f"the saved daily screen does not show {string!r} on {question_text!r}")
    tasks = []
    for i, spec in enumerate(hypothesis_grid()):
        tasks.append((i, spec.model_dump(mode="json"), lists, bool(args.aliases), only))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_spec, tasks))

    all_prompts: list[dict] = []
    by_spec: list[dict] = []
    group_cells: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    dive_diffs_by_spec: dict[str, dict[str, float]] = {}
    for result in results:
        spec = result["spec"]
        points: dict[tuple[str, str], float] = {}
        meta: dict[str, dict] = {}
        accepted = {"A": 0, "B": 0}
        for row in result["prompts"]:
            all_prompts.append(row)
            points[(row["cid"], row["list"])] = row["points"]
            meta[row["cid"]] = row
            accepted[row["list"]] += row["n_accepted"]
        a_values: list[float] = []
        b_values: list[float] = []
        wins = 0
        losses = 0
        dive_diff: dict[str, float] = {}
        for cid in sorted(meta):
            a = points[(cid, "A")]
            b = points[(cid, "B")]
            a_values.append(a)
            b_values.append(b)
            if a > b:
                wins += 1
            elif b > a:
                losses += 1
            date = meta[cid]["date"]
            dive_diff[date] = dive_diff.get(date, 0.0) + (a - b)
            key = (spec["metric"], spec["threshold"], size_bin(meta[cid]["n_answers"]))
            cell = group_cells.setdefault(key, {"A": [], "B": []})
            cell["A"].append(a)
            cell["B"].append(b)
        dive_diffs_by_spec[result["label"]] = dive_diff
        diffs = []
        for date in sorted(dive_diff):
            diffs.append(dive_diff[date])
        d_mean, d_lo, d_hi = t_interval(diffs)
        n_prompts = len(a_values)
        by_spec.append({
            "spec": result["label"], "metric": spec["metric"], "normalizers": "+".join(spec["normalizers"]) or "none",
            "threshold": spec["threshold"], "collision": spec["collision"],
            "A_points_per_prompt": r4(mean(a_values)), "B_points_per_prompt": r4(mean(b_values)),
            "A_minus_B_per_prompt": r4(mean(a_values) - mean(b_values)),
            "A_minus_B_per_dive": r4(d_mean), "per_dive_lo95": r4(d_lo), "per_dive_hi95": r4(d_hi),
            "prompts_A_wins": wins, "prompts_B_wins": losses, "prompts_tied": n_prompts - wins - losses,
            "A_accept_rate": r4(accepted["A"] / (5 * n_prompts)), "B_accept_rate": r4(accepted["B"] / (5 * n_prompts)),
        })
    by_spec.sort(key=lambda row: (row["metric"], row["threshold"], row["normalizers"], row["collision"]))

    by_group: list[dict] = []
    for key in sorted(group_cells):
        cell = group_cells[key]
        by_group.append({"metric": key[0], "threshold": key[1], "prompt_size": key[2], "n_prompt_specs": len(cell["A"]),
                         "A_points_per_prompt": r4(mean(cell["A"])), "B_points_per_prompt": r4(mean(cell["B"])),
                         "A_minus_B": r4(mean(cell["A"]) - mean(cell["B"]))})

    string_cells: dict[tuple[str, str, str, str], list[dict]] = {}
    for result in results:
        spec = result["spec"]
        for row in result["strings"]:
            key = (row["list"], row["string"], spec["metric"], spec["threshold"])
            string_cells.setdefault(key, []).append(row)
    by_string: list[dict] = []
    for key in sorted(string_cells):
        rows = string_cells[key]
        acc = []
        pts = []
        for row in rows:
            acc.append(float(row["accepted"]))
            pts.append(row["points"])
        by_string.append({"list": key[0], "string": key[1], "metric": key[2], "threshold": key[3],
                          "accept_rate": r4(mean(acc)), "points_per_prompt_alone": r4(mean(pts))})

    dates = sorted(next(iter(dive_diffs_by_spec.values())))
    mixture: list[float] = []
    for date in dates:
        values = []
        for label in dive_diffs_by_spec:
            values.append(dive_diffs_by_spec[label][date])
        mixture.append(mean(values))
    m_mean, m_lo, m_hi = t_interval(mixture)
    a_all = []
    b_all = []
    for row in all_prompts:
        if row["list"] == "A":
            a_all.append(row["points"])
        else:
            b_all.append(row["points"])
    positive = 0
    for row in by_spec:
        if row["A_minus_B_per_dive"] > 0:
            positive += 1
    overall = [{
        "label": "EXPLORATORY SIMULATION (real archive answers, hypothesized matcher; uniform over H54)",
        "n_specs": len(results), "n_prompts": len(a_all) // len(results), "n_dives": len(dates),
        "A_points_per_prompt": r4(mean(a_all)), "B_points_per_prompt": r4(mean(b_all)),
        "A_minus_B_per_dive": r4(m_mean), "per_dive_lo95": r4(m_lo), "per_dive_hi95": r4(m_hi),
        "specs_with_A_ahead": positive,
    }]

    screen: list[dict] = []
    for result in results:
        for row in result["screen"]:
            screen.append(row)
    screen.sort(key=lambda row: (row["string"], row["spec"]))

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "by_spec.csv", by_spec)
    write_csv(out / "by_group.csv", by_group)
    write_csv(out / "by_string.csv", by_string)
    write_csv(out / "overall.csv", overall)
    if screen:
        write_csv(out / "screen_check.csv", screen)
    write_csv(out / "raw" / "per_prompt.csv", all_prompts)
    print(json.dumps(overall[0], indent=1))


if __name__ == "__main__":
    main()
