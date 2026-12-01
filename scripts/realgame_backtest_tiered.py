"""EXPLORATORY simulated backtest of the frozen real-game lists under the length-tiered rule.

``scripts/third_party_consistency.py`` found that every one of the 54 H54 hypotheses is
contradicted by third-party hand probes of the real game. The length-tiered rule
(``baleen.matching.tiered``) is consistent with all of them. This script reruns the frozen-list
backtest (``scripts/realgame_backtest_v1.py``) under that rule.

**Variants.** drop_s {both, input} x collision {nearest_then_frequent, nearest_then_infrequent}.
Levenshtein only: OSA is contradicted by the "abjua" probe. The frozen strings have no trailing
"s", so drop_s only changes whether answers ending in "s" lose it.

**Alias modes:**
- ``archive``: every archived prompt (966 prompts, 138 dives), canonical answers only. The real
  game also checks aliases, so this undercounts acceptance.
- ``archive_56``: the same, restricted to the 56 prompts that have official aliases.
- ``aliases_56``: those 56 prompts with their official aliases.

**Scoring** follows the frozen protocol. Per prompt and list, points are summed over the distinct
canonical answers that the list's strings hit. A dive's D is the sum of (A - B) over its prompts.

**Screen check.** The two strings the game rejected on the user's 2026-11-30 daily screen are
checked under each variant (archive lists; that day has no aliases).

**Power.** The same estimate as ``realgame_backtest_v1_consistent.py``: per-dive D totals in
random orders through the frozen e-process, counting the dives needed to reach e >= 20.

Writes ``results/realgame_backtest_tiered/``: ``overall.csv``, ``by_string.csv``,
``screen_check.csv``, ``dives_to_cross.csv`` and the gitignored ``raw/per_prompt.csv``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from baleen.environments import krillion_archive as ka
from baleen.matching.tiered import TieredMatcher, TieredSpec

OUT = Path("results/realgame_backtest_tiered")
DROP_S = ("both", "input")
COLLISIONS = ("nearest_then_frequent", "nearest_then_infrequent")
LABEL = "EXPLORATORY SIMULATION (tiered rule inferred from third-party observations)"


def _module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, Path(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def score_prompts(archive: ka.Archive, cids: list[str], lists: dict[str, list[str]], mode: str) -> tuple[list[dict], list[dict]]:
    prompt_rows: list[dict] = []
    string_rows: list[dict] = []
    for drop_s in DROP_S:
        builder = TieredMatcher(TieredSpec(drop_s=drop_s))
        matchers: list[TieredMatcher] = []
        for collision in COLLISIONS:
            matchers.append(TieredMatcher(TieredSpec(drop_s=drop_s, collision=collision)))
        for cid in cids:
            category = archive.lexicon.categories[cid]
            surfaces: list[str] = []
            keys: list[str] = []
            priors: list[float] = []
            for member in category.members:
                for surface in member.surfaces():
                    surfaces.append(surface)
                    keys.append(member.canonical)
                    priors.append(member.zipf)
            index = builder.build_index(surfaces, keys, priors)
            scores = archive.scores[cid]
            for matcher in matchers:
                label = matcher.spec.label()
                for list_name in ("A", "B"):
                    credited: dict[str, float] = {}
                    n_accepted = 0
                    for string in lists[list_name]:
                        result = matcher.match(string, index)
                        points = 0.0
                        if result is not None:
                            n_accepted += 1
                            points = float(scores[result.key])
                            credited[result.key] = points
                        string_rows.append({"mode": mode, "spec": label, "cid": cid, "list": list_name, "string": string,
                                            "accepted": int(result is not None), "points": points})
                    total = 0.0
                    for value in credited.values():
                        total += value
                    prompt_rows.append({"mode": mode, "spec": label, "cid": cid, "date": archive.dates[cid],
                                        "n_answers": len(category.members), "list": list_name, "n_accepted": n_accepted,
                                        "n_distinct": len(credited), "points": total})
    return prompt_rows, string_rows


def summarize(rows: list[dict], mode: str, spec: str, t_interval, mean) -> dict:
    a_points: list[float] = []
    b_points: list[float] = []
    a_accepted = 0
    b_accepted = 0
    by_dive: dict[str, float] = {}
    for row in rows:
        if row["mode"] != mode or row["spec"] != spec:
            continue
        sign = 1.0
        if row["list"] == "A":
            a_points.append(row["points"])
            a_accepted += row["n_accepted"]
        else:
            sign = -1.0
            b_points.append(row["points"])
            b_accepted += row["n_accepted"]
        by_dive[row["date"]] = by_dive.get(row["date"], 0.0) + sign * row["points"]
    diffs: list[float] = []
    ahead = 0
    behind = 0
    for date in sorted(by_dive):
        diffs.append(by_dive[date])
        if by_dive[date] > 0:
            ahead += 1
        elif by_dive[date] < 0:
            behind += 1
    m, lo, hi = t_interval(diffs)
    n_prompts = len(a_points)
    return {"mode": mode, "spec": spec, "n_prompts": n_prompts, "n_dives": len(diffs),
            "A_accept_rate": round(a_accepted / (5 * n_prompts), 4), "B_accept_rate": round(b_accepted / (5 * n_prompts), 4),
            "A_points_per_prompt": round(mean(a_points), 2), "B_points_per_prompt": round(mean(b_points), 2),
            "A_minus_B_per_dive": round(m, 2), "per_dive_lo95": round(lo, 2), "per_dive_hi95": round(hi, 2),
            "dives_A_ahead": ahead, "dives_B_ahead": behind, "label": LABEL}


def main() -> None:
    v1 = _module("realgame_backtest_v1", "scripts/realgame_backtest_v1.py")
    consistent = _module("realgame_backtest_v1_consistent", "scripts/realgame_backtest_v1_consistent.py")
    lists = v1.frozen_lists()
    print("lists:", lists)

    archive = ka.load_archive()
    all_cids = sorted(archive.lexicon.categories)
    aliased_archive = ka.load_archive(alias_path=ka.DEFAULT_ALIAS_PATH)
    aliased_cids: list[str] = []
    for cid in sorted(aliased_archive.lexicon.categories):
        for member in aliased_archive.lexicon.categories[cid].members:
            if member.aliases:
                aliased_cids.append(cid)
                break

    prompt_rows: list[dict] = []
    string_rows: list[dict] = []
    for mode, source, cids in (("archive", archive, all_cids), ("archive_56", archive, aliased_cids),
                               ("aliases_56", aliased_archive, aliased_cids)):
        rows, strings = score_prompts(source, cids, lists, mode)
        prompt_rows.extend(rows)
        string_rows.extend(strings)
        print(f"{mode}: {len(cids)} prompts scored")

    specs: list[str] = []
    for drop_s in DROP_S:
        for collision in COLLISIONS:
            specs.append(TieredSpec(drop_s=drop_s, collision=collision).label())
    overall: list[dict] = []
    for mode in ("archive", "archive_56", "aliases_56"):
        for spec in specs:
            overall.append(summarize(prompt_rows, mode, spec, consistent.t_interval, consistent.mean))

    by_string: list[dict] = []
    for mode in ("archive", "archive_56", "aliases_56"):
        for spec in specs:
            for list_name in ("A", "B"):
                for string in lists[list_name]:
                    n = 0
                    accepted = 0
                    points = 0.0
                    for row in string_rows:
                        if row["mode"] == mode and row["spec"] == spec and row["string"] == string and row["list"] == list_name:
                            n += 1
                            accepted += row["accepted"]
                            points += row["points"]
                    by_string.append({"mode": mode, "spec": spec, "list": list_name, "string": string, "n_prompts": n,
                                      "accept_rate": round(accepted / n, 4), "points_per_prompt": round(points / n, 2)})

    screen: list[dict] = []
    texts: dict[str, str] = {}
    for cid in all_cids:
        if archive.dates[cid] == v1.SCREEN_DATE:
            texts[archive.lexicon.categories[cid].question_text] = cid
    for question_text, string in v1.SCREEN_REJECTIONS:
        cid = texts.get(question_text)
        if cid is None:
            continue
        for spec in specs:
            for row in string_rows:
                if row["mode"] == "archive" and row["spec"] == spec and row["cid"] == cid and row["string"] == string:
                    screen.append({"spec": spec, "cid": cid, "string": string, "accepted_by_hypothesis": row["accepted"],
                                   "observed_in_game": "rejected"})

    power_rows: list[dict] = []
    for row in prompt_rows:
        if row["mode"] == "archive":
            power_rows.append({"spec": row["spec"], "list": row["list"], "date": row["date"], "points": row["points"]})
    power = consistent.dives_to_cross(set(specs), power_rows)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "raw").mkdir(exist_ok=True)
    v1.write_csv(OUT / "overall.csv", overall)
    v1.write_csv(OUT / "by_string.csv", by_string)
    if screen:
        v1.write_csv(OUT / "screen_check.csv", screen)
    v1.write_csv(OUT / "dives_to_cross.csv", power)
    v1.write_csv(OUT / "raw" / "per_prompt.csv", prompt_rows)
    for row in overall:
        print(row)
    for row in screen:
        print(row)
    for row in power:
        print(row)


if __name__ == "__main__":
    main()
