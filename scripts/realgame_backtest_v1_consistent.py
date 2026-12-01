"""POST-HOC summary of the backtest, restricted to hypotheses consistent with the real rejections.

``scripts/realgame_backtest_v1.py`` found two strings the game rejected on the user's
2026-11-30 daily screen. Every hypothesis that accepts either of them is contradicted by a
real observation. This keeps the hypotheses that reject both: 24 of 54, all levenshtein/osa at
strict or medium thresholds. It then summarizes A vs B over those, overall, by threshold and by
prompt size. It also gives a per-string table.

The rule-outs are robust to two known gaps:
- **Missing aliases.** The real game has every archived answer plus aliases, so an acceptance
  computed from the archive alone would also happen in the game.
- **Normalization.** The contradicting matches are on plain answers, with no parentheticals or
  punctuation.

**POST-HOC.** This restriction was chosen after the backtest results were seen. It is
exploratory and simulated: the matcher family (H54) is itself a hypothesis.

Reads ``results/realgame_backtest_v1/{screen_check.csv, raw/per_prompt.csv}``. Writes
``consistent_overall.csv``, ``consistent_by_size.csv`` and ``consistent_by_string.csv`` there.
It needs the raw per-prompt file, which is gitignored, so rerun the backtest first if it is missing.

``consistent_dives_to_cross.csv`` is a rough power estimate for the real test. For each
consistent hypothesis, it takes that hypothesis's 138 simulated per-dive A - B totals, plays them
in ``N_ORDERS`` random orders (seed ``ORDER_SEED``, burned in ``scripts/burned_seeds.py``)
through the frozen test's own e-process (``scripts/realgame_frozen.py``), and records how many
dives it takes for the e-value to reach 20. This is what the hand-played test would need IF the
game behaved like that hypothesis.
"""

from __future__ import annotations

import csv
import importlib.util
import math
import sys
from pathlib import Path

from baleen.core.seeding import make_rng

OUT = Path("results/realgame_backtest_v1")
SIZE_BINS = ((0, 1000, "<1k"), (1000, 10000, "1k-10k"), (10000, 10**9, ">=10k"))
ORDER_SEED = 2026113052
N_ORDERS = 200


def _frozen_module():
    spec = importlib.util.spec_from_file_location("realgame_frozen", Path("scripts/realgame_frozen.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["realgame_frozen"] = module
    spec.loader.exec_module(module)
    return module


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def dives_to_cross(specs: set[str], prompts: list[dict]) -> list[dict]:
    frozen = _frozen_module()
    threshold = 1.0 / frozen.ALPHA
    out: list[dict] = []
    for spec in sorted(specs):
        by_dive: dict[str, float] = {}
        for row in prompts:
            if row["spec"] == spec:
                sign = 1.0 if row["list"] == "A" else -1.0
                by_dive[row["date"]] = by_dive.get(row["date"], 0.0) + sign * float(row["points"])
        diffs: list[float] = []
        for date in sorted(by_dive):
            diffs.append(by_dive[date])
        rng = make_rng(ORDER_SEED, "dives_to_cross", spec)
        crossings: list[float] = []
        never = 0
        for _ in range(N_ORDERS):
            order = rng.permutation(len(diffs))
            shuffled: list[float] = []
            for index in order:
                shuffled.append(diffs[int(index)])
            path = frozen.e_process(shuffled)
            first = None
            for t, value in enumerate(path, start=1):
                if value >= threshold:
                    first = t
                    break
            if first is None:
                never += 1
                crossings.append(float(len(diffs) + 1))
            else:
                crossings.append(float(first))
        out.append({"spec": spec, "mean_A_minus_B_per_dive": round(mean(diffs), 2),
                    "dives_to_e20_median": quantile(crossings, 0.5), "dives_to_e20_p90": quantile(crossings, 0.9),
                    "share_never_within_138": round(never / N_ORDERS, 3), "n_orders": N_ORDERS})
    return out


def read(path: Path) -> list[dict]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def mean(values: list[float]) -> float:
    total = 0.0
    for value in values:
        total += value
    return total / len(values)


def t_interval(values: list[float]) -> tuple[float, float, float]:
    m = mean(values)
    ss = 0.0
    for value in values:
        ss += (value - m) ** 2
    se = math.sqrt(ss / (len(values) - 1) / len(values))
    return m, m - 1.96 * se, m + 1.96 * se


def size_bin(n: int) -> str:
    for lo, hi, label in SIZE_BINS:
        if lo <= n < hi:
            return label
    raise ValueError(n)


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize(label: str, specs: set[str], prompts: list[dict]) -> dict:
    points: dict[tuple[str, str, str], float] = {}
    dates: dict[str, str] = {}
    for row in prompts:
        if row["spec"] in specs:
            points[(row["spec"], row["cid"], row["list"])] = float(row["points"])
            dates[row["cid"]] = row["date"]
    per_dive: dict[str, list[float]] = {}
    a_all: list[float] = []
    b_all: list[float] = []
    wins = 0
    losses = 0
    for spec in sorted(specs):
        dive_sum: dict[str, float] = {}
        for cid in sorted(dates):
            a = points[(spec, cid, "A")]
            b = points[(spec, cid, "B")]
            a_all.append(a)
            b_all.append(b)
            if a > b:
                wins += 1
            elif b > a:
                losses += 1
            dive_sum[dates[cid]] = dive_sum.get(dates[cid], 0.0) + a - b
        for date, value in dive_sum.items():
            per_dive.setdefault(date, []).append(value)
    mixture: list[float] = []
    dives_a_ahead = 0
    for date in sorted(per_dive):
        value = mean(per_dive[date])
        mixture.append(value)
        if value > 0:
            dives_a_ahead += 1
    m, lo, hi = t_interval(mixture)
    return {
        "subset": label, "n_specs": len(specs), "n_dives": len(mixture),
        "A_points_per_prompt": round(mean(a_all), 2), "B_points_per_prompt": round(mean(b_all), 2),
        "A_minus_B_per_dive": round(m, 2), "per_dive_lo95": round(lo, 2), "per_dive_hi95": round(hi, 2),
        "dives_A_ahead": dives_a_ahead, "prompt_specs_A_wins": wins, "prompt_specs_B_wins": losses,
        "label": "POST-HOC EXPLORATORY SIMULATION",
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUT), help="backtest output directory to summarize")
    parser.add_argument("--screen", default=str(OUT / "screen_check.csv"), help="screen check that defines the rule-outs")
    parser.add_argument("--no-power", action="store_true", help="skip the dives-to-cross estimate (few dives)")
    args = parser.parse_args()
    out = Path(args.out)
    screen = read(Path(args.screen))
    contradicted: set[str] = set()
    every: set[str] = set()
    for row in screen:
        every.add(row["spec"])
        if row["accepted_by_hypothesis"] == "1":
            contradicted.add(row["spec"])
    consistent = every - contradicted
    prompts = read(out / "raw" / "per_prompt.csv")
    strict: set[str] = set()
    medium: set[str] = set()
    for spec in consistent:
        if "/strict/" in spec:
            strict.add(spec)
        elif "/medium/" in spec:
            medium.add(spec)
    overall = [
        summarize("all 54 (uniform over H54)", every, prompts),
        summarize("consistent with both rejections", consistent, prompts),
        summarize("consistent, strict", strict, prompts),
        summarize("consistent, medium", medium, prompts),
        summarize("contradicted by a rejection", contradicted, prompts),
    ]
    write(out / "consistent_overall.csv", overall)

    by_size: list[dict] = []
    for threshold_label, specs in (("strict", strict), ("medium", medium)):
        for _, _, size_label in SIZE_BINS:
            a_values: list[float] = []
            b_values: list[float] = []
            n_prompts: set[str] = set()
            for row in prompts:
                if row["spec"] in specs and size_bin(int(row["n_answers"])) == size_label:
                    n_prompts.add(row["cid"])
                    if row["list"] == "A":
                        a_values.append(float(row["points"]))
                    else:
                        b_values.append(float(row["points"]))
            by_size.append({"threshold": threshold_label, "prompt_size": size_label, "n_prompts": len(n_prompts),
                            "A_points_per_prompt": round(mean(a_values), 2), "B_points_per_prompt": round(mean(b_values), 2),
                            "A_minus_B": round(mean(a_values) - mean(b_values), 2)})
    write(out / "consistent_by_size.csv", by_size)

    by_string: list[dict] = []
    for row in read(out / "by_string.csv"):
        if row["metric"] in ("levenshtein", "osa") and row["threshold"] in ("strict", "medium"):
            by_string.append(row)
    write(out / "consistent_by_string.csv", by_string)
    if not args.no_power:
        write(out / "consistent_dives_to_cross.csv", dives_to_cross(consistent, prompts))
    for row in overall:
        print(row)


if __name__ == "__main__":
    main()
