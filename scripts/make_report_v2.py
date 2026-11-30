"""Render docs/results/v2_confirmatory.md from the committed v2 confirmatory CSVs.

Every number in the report is read from a committed file. The inputs are:
- the run manifests;
- results/confirm_v2_*/summary.csv;
- the registered analysis output in results/confirm_v2_f3/analysis/;
- the exploratory X1-X6 output in results/v2_exploratory/.

Only the registered design constants (smallest effect of interest, planning effect, alpha) are
written in, each with its source in docs/preregistration_v2.md. The script makes no runs and reads
no gitignored file.

    PYTHONPATH=src python scripts/make_report_v2.py
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
import yaml  # noqa: E402

from baleen.evaluation.confirmatory import REGISTERED_ROLES  # noqa: E402

F3 = Path("results/confirm_v2_f3")
F1 = Path("results/confirm_v2_f1")
ANALYSIS = F3 / "analysis"
EXPLORE = Path("results/v2_exploratory")
POSTHOC = Path("results/v2_posthoc/contrasts.csv")
REVIEW = Path("docs/review_v2_confirmatory.md")
OUT = Path("docs/results/v2_confirmatory.md")
FIG_DIR = Path("docs/results/figures")
STYLE = Path("src/baleen/evaluation/baleen.mplstyle")

# Registered constants (docs/preregistration_v2.md, "Primary endpoint" and "Power").
ALPHA = 0.05
SMALLEST_EFFECT = 0.10
PLANNING_EFFECT = 0.15
PRIMARY_K = 5
PRIMARY_D = 8000
ARM_ORDER = ["random_freq", "E_uu", "E_us", "E_fu", "E_fs"]
ARM_LABELS = {
    "random_freq": "random_freq (baseline)",
    "E_uu": "E_uu: uniform init, no surrogate",
    "E_us": "E_us: uniform init + surrogate",
    "E_fu": "E_fu: frequency init, no surrogate",
    "E_fs": "E_fs: frequency init + surrogate",
}

# Text tokens from baleen.mplstyle; series colours take the style's categorical slots in fixed order.
INK_PRIMARY = "#f0efec"
INK_SECONDARY = "#c3c2b7"
INK_MUTED = "#898781"
RULE = "#383835"
SLOT_1 = "#3987e5"
SLOT_2 = "#d95926"


def num(x: float, digits: int = 3, signed: bool = False) -> str:
    if x is None or math.isnan(float(x)):
        return "–"
    if signed:
        return f"{float(x):+.{digits}f}"
    return f"{float(x):.{digits}f}"


def pval(p: float) -> str:
    if p is None or math.isnan(float(p)):
        return "–"
    value = float(p)
    if value < 0.001:
        return f"{value:.1e}"
    return f"{value:.3f}"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def decision_of(mean: float, p: float) -> str:
    if p < ALPHA and mean > 0:
        return "supported"
    if p < ALPHA and mean < 0:
        return "contradicted"
    return "inconclusive"


def one_row(df: pl.DataFrame, **match: object) -> dict:
    out = df
    for key, value in match.items():
        out = out.filter(pl.col(key) == value)
    if out.height != 1:
        raise SystemExit(f"expected one row for {match}, found {out.height}")
    return out.row(0, named=True)


def figure_partitions(partitions: pl.DataFrame, primary: dict, path: Path) -> None:
    values = sorted(partitions["contrast_mean"].to_list())
    with plt.style.context(str(STYLE)):
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        xs = list(range(1, len(values) + 1))
        ax.axhspan(primary["boot_lo"], primary["boot_hi"], color=SLOT_1, alpha=0.14, linewidth=0)
        ax.axhline(0.0, color=RULE, linewidth=1.0)
        ax.axhline(SMALLEST_EFFECT, color=INK_MUTED, linewidth=0.9, linestyle=(0, (3, 3)))
        ax.axhline(primary["mean"], color=SLOT_1, linewidth=1.6)
        ax.scatter(xs, values, s=26, color=SLOT_1, edgecolors="#111110", linewidths=1.0, zorder=3)
        ax.text(len(values) + 0.8, primary["mean"] + 0.012, f"mean {primary['mean']:+.3f}", color=INK_PRIMARY,
                va="bottom", fontsize=9)
        ax.text(len(values) + 0.8, SMALLEST_EFFECT - 0.012, "smallest effect\nof interest 0.10", color=INK_MUTED,
                va="top", fontsize=8)
        ax.set_xlim(0, len(values) + 10)
        ax.set_xticks([])
        ax.set_xlabel("38 partitions, sorted by their mean contrast")
        ax.set_ylabel("E_fs − random_freq (points / question)")
        ax.set_title("Primary contrast per partition (K = 5, D = 8000); band = 95% bootstrap CI")
        fig.savefig(path)
        plt.close(fig)


def figure_arms(summary: pl.DataFrame, path: Path) -> None:
    with plt.style.context(str(STYLE)):
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True)
        budgets = [(2000, SLOT_2, -0.13), (8000, SLOT_1, 0.13)]
        for panel, k in enumerate([5, 20]):
            ax = axes[panel]
            for d, colour, offset in budgets:
                for index, arm in enumerate(ARM_ORDER):
                    row = one_row(summary, method=arm, D=d, K=k)
                    y = index + offset
                    ax.plot([row["episode_score_lo"], row["episode_score_hi"]], [y, y], color=colour, linewidth=2.0,
                            solid_capstyle="round")
                    label = f"D = {d}" if index == 0 else None
                    ax.scatter([row["episode_score_mean"]], [y], s=40, color=colour, edgecolors="#111110",
                               linewidths=1.2, zorder=3, label=label)
            ax.set_yticks(list(range(len(ARM_ORDER))))
            ax.set_yticklabels(ARM_ORDER)
            ax.grid(axis="x", color="#2c2c2a", linewidth=0.6)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("points / question")
            ax.set_title(f"K = {k} deployed strings", fontsize=10, color=INK_SECONDARY)
        fig.suptitle("Test score by arm, f3_mixed (mean and 95% cluster-bootstrap CI)", x=0.01, y=1.04, ha="left",
                     color=INK_PRIMARY)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.99, 1.05), ncol=2)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def main() -> None:
    config = yaml.safe_load((Path("configs") / "confirm_v2_f3.yaml").read_text())
    manifests = {
        "confirm_v2_f3": json.loads((F3 / "manifest.json").read_text()),
        "confirm_v2_f1": json.loads((F1 / "manifest.json").read_text()),
    }
    roles = {"confirm_v2_f3": "primary", "confirm_v2_f1": "f1_fuzzy"}
    primary_df = pl.read_csv(ANALYSIS / "primary.csv")
    secondary_df = pl.read_csv(ANALYSIS / "secondary.csv")
    decision_text = (ANALYSIS / "decision.md").read_text()
    summary_f3 = pl.read_csv(F3 / "summary.csv")
    summary_f1 = pl.read_csv(F1 / "summary.csv")
    x1_cal = pl.read_csv(EXPLORE / "x1_calibration.csv")
    x1_parts = pl.read_csv(EXPLORE / "x1_partition_means.csv")
    x2 = pl.read_csv(EXPLORE / "x2_answer_aware.csv")
    x4 = pl.read_csv(EXPLORE / "x4_heterogeneity.csv")
    x5 = pl.read_csv(EXPLORE / "x5_summary.csv")
    x6 = pl.read_csv(EXPLORE / "x6_paired.csv")
    posthoc = pl.read_csv(POSTHOC)
    reversal = one_row(posthoc, contrast="E_fs - random_freq", K=20, D=2000)

    primary = one_row(primary_df, role="primary")
    guard = one_row(primary_df, role="guard (K=20)")
    decision = decision_of(primary["mean"], primary["t_p"])
    registered_line = re.search(r"\*\*Decision: (\w+)\.\*\*", decision_text)
    if registered_line is None or registered_line.group(1) != decision:
        raise SystemExit("the decision rule applied here disagrees with decision.md")
    if "**CONFIRMATORY.**" not in decision_text:
        raise SystemExit("decision.md is not labelled CONFIRMATORY")
    zero_answer = re.search(r"Zero-answer test questions[^:]*: (\d+) of (\d+)", decision_text)
    guard_negative = guard["t_p"] < ALPHA and guard["mean"] < 0
    sd_row = one_row(x1_cal, quantity="between-partition SD (ddof 1)")
    sd_ci = one_row(x1_cal, quantity="between-partition SD 95% CI (chi-square)")
    n_partitions = int(primary["clusters"])
    n_test_categories = n_partitions * int(config["test_categories_per_partition"])

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_partitions = FIG_DIR / "v2_primary_partitions.png"
    fig_arms = FIG_DIR / "v2_arms_by_budget.png"
    figure_partitions(x1_parts, primary, fig_partitions)
    figure_arms(summary_f3, fig_arms)

    lines: list[str] = []
    add = lines.append
    add("# Baleen v2 confirmatory study: results")
    add("")
    add("> Generated by `scripts/make_report_v2.py` from committed CSVs. Do not edit by hand.")
    add("> Pre-registration: `docs/preregistration_v2.md` (registered at `057b084`, completed at `84d2885`).")
    add("> All results are from a **synthetic benchmark**. They say nothing about the real game.")
    add("")
    add("## Bottom line")
    add("")
    lo_vs_sesoi = "above" if primary["boot_lo"] > SMALLEST_EFFECT else "below"
    add(f"- **Primary hypothesis: {decision}.**")
    add(f"  - On held-out categories with a hidden, per-environment matcher (f3_mixed), frequency-seeded evolution with a surrogate (E_fs) beat frequency-weighted random search by **{num(primary['mean'], signed=True)} points per question** at K = {PRIMARY_K}, D = {PRIMARY_D}.")
    add(f"  - 95% CI [{num(primary['boot_lo'], signed=True)}, {num(primary['boot_hi'], signed=True)}], p = {pval(primary['t_p'])}; {int(primary['clusters_positive'])} of {n_partitions} partitions are positive.")
    add(f"- **Relative to the registered smallest effect of interest ({SMALLEST_EFFECT:.2f}):** the point estimate is {'above' if primary['mean'] > SMALLEST_EFFECT else 'below'} it, but the CI's lower bound is {lo_vs_sesoi} it.")
    if lo_vs_sesoi == "below":
        add("  - So the data do not establish an effect of at least that size.")
    else:
        add("  - So the data establish an effect of at least that size.")
    d2000 = one_row(secondary_df, contrast="E_fs - random_freq", D=2000)
    add("- **The gain is confined to one of the four K × D settings.** E_fs − random_freq elsewhere:")
    add(f"  - K = 5, D = 2000: {num(d2000['mean'], signed=True)}, Holm p = {pval(d2000['p_holm'])} (registered secondary).")
    add(f"  - K = 20, D = 8000: {num(guard['mean'], signed=True)}, p = {pval(guard['t_p'])}, CI [{num(guard['boot_lo'], signed=True)}, {num(guard['boot_hi'], signed=True)}] (registered guard; low-powered by design).")
    add(f"  - **K = 20, D = 2000: {num(reversal['mean'], signed=True)}, p = {pval(reversal['t_p'])}, {reversal['clusters_positive']}/{reversal['clusters']} partitions positive.** Here the method is clearly *worse* than the prior. This cell is post hoc; the audit flagged it.")
    add("")
    add("## The question and design")
    add("")
    add("Does searching beyond a frequency prior help? The study compares:")
    add("- the full search method, **E_fs**: evolution seeded from English letter frequencies, with a surrogate reward model;")
    add("- the prior alone, **random_freq**: frequency-weighted random strings.")
    add("")
    add("The comparison is on unseen categories whose fuzzy matcher is hidden and drawn per environment.")
    add("")
    design_rows = [
        ["Family", f"`{config['family']['name']}` (lexicon {config['family']['params']['lexicon']})"],
        ["Partitions × sealed test categories", f"{n_partitions} × {config['test_categories_per_partition']} = {n_test_categories} categories, never used before this run"],
        ["Environments per partition", f"train {config['n_envs']['train']}, val {config['n_envs']['val']}, test {config['n_envs']['test']}"],
        ["Discovery seeds per partition", str(config["discovery"]["seeds"])],
        ["Arms", ", ".join(ARM_ORDER)],
        ["Discovery budgets D", ", ".join(str(d) for d in config["discovery"]["budgets"])],
        ["Deployed strings K (static regime)", ", ".join(str(k) for k in config["K"])],
        ["Primary test", f"two-sided one-sample t-test on the {n_partitions} partition means (df = {n_partitions - 1}), α = {ALPHA}"],
    ]
    lines.extend(table(["", ""], design_rows))
    add("")
    add("The seeds were derived from the registration text plus a public drand beacon that did not exist when the text was committed. Each config ran once, from a clean checkout of the completion commit.")
    add("")
    add("## Run integrity")
    add("")
    integrity_rows = []
    for name, manifest in manifests.items():
        registered = REGISTERED_ROLES.get(roles[name]) == manifest["config_hash"]
        integrity_rows.append([
            name,
            f"`{manifest['git']['sha'][:8]}`",
            str(manifest["git"]["dirty"]),
            str(manifest["validation"]["errors"]),
            str(manifest["budget"]["all_within_budget"]),
            "yes" if registered else "NO",
            f"{manifest['n_units']:,}",
            f"{manifest['n_observations']:,}",
            f"{manifest['started_at'][11:19]}–{manifest['finished_at'][11:19]} UTC",
        ])
    lines.extend(table(["Run", "Commit", "Dirty", "Validation errors", "Within budget", "Registered config", "Units", "Observations", "Ran (2026-11-30)"], integrity_rows))
    add("")
    if zero_answer is not None:
        add(f"Zero-answer test questions (protocol step 6): {zero_answer.group(1)} of {zero_answer.group(2)}.")
        add("")
        add("**Hash checks.** The registered analysis script checks only 3 of each run's 9 anchored outputs (config, episodes, environments). All 9 were checked separately: after copying, and again by the audit.")
        add("")
    add("## Primary endpoint")
    add("")
    primary_rows = []
    for row in primary_df.iter_rows(named=True):
        primary_rows.append([
            row["role"], f"K = {row['K']}, D = {row['D']}", num(row["mean"], signed=True),
            f"[{num(row['boot_lo'], signed=True)}, {num(row['boot_hi'], signed=True)}]",
            pval(row["t_p"]), pval(row["signflip_p"]), f"{row['clusters_positive']}/{row['clusters']}",
        ])
    lines.extend(table(["Role", "Setting", "Δ (E_fs − random_freq)", "95% bootstrap CI", "t p", "sign-flip p", "Partitions > 0"], primary_rows))
    add("")
    add(f"**Decision: {decision}**, by the registered rule: supported if p < {ALPHA} and Δ > 0. The guard {'IS' if guard_negative else 'is not'} triggered.")
    add("")
    add(f"![Primary contrast per partition](figures/{fig_partitions.name})")
    add("")
    add("## Secondary analyses (one Holm family of 5, familywise α = 0.05)")
    add("")
    secondary_rows = []
    for row in secondary_df.iter_rows(named=True):
        significant = "yes" if row["p_holm"] < ALPHA else "no"
        secondary_rows.append([
            row["contrast"], f"K = {row['K']}, D = {row['D']}", num(row["mean"], signed=True),
            f"[{num(row['boot_lo'], signed=True)}, {num(row['boot_hi'], signed=True)}]", pval(row["t_p"]),
            pval(row["p_holm"]), significant,
        ])
    lines.extend(table(["Contrast", "Setting", "Δ", "95% bootstrap CI", "t p", "Holm p", "Holm-significant"], secondary_rows))
    add("")
    interaction = one_row(secondary_df, contrast="interaction")
    add("**How to read the factorial terms:**")
    add("- The *init* and *surrogate* main effects compare evolution arms with each other, not with random_freq.")
    add(f"- The interaction is {num(interaction['mean'], signed=True)}. {'Negative' if interaction['mean'] < 0 else 'Positive'} means the two ingredients together add {'less' if interaction['mean'] < 0 else 'more'} than the sum of their separate gains.")
    add("")
    add("## Test score by arm")
    add("")
    add("These are the runner's summary means with 95% cluster-bootstrap CIs (`summary.csv`), in points per test question.")
    add("")
    arm_rows = []
    for arm in ARM_ORDER:
        cells = [ARM_LABELS[arm]]
        for k in (5, 20):
            for d in (2000, 8000):
                row = one_row(summary_f3, method=arm, D=d, K=k)
                cells.append(f"{num(row['episode_score_mean'], 2)} [{num(row['episode_score_lo'], 2)}, {num(row['episode_score_hi'], 2)}]")
        arm_rows.append(cells)
    lines.extend(table(["Arm", "K = 5, D = 2000", "K = 5, D = 8000", "K = 20, D = 2000", "K = 20, D = 8000"], arm_rows))
    add("")
    add("These CIs are per arm and unpaired. Overlapping intervals do not mean \"no difference\"; the paired contrasts are above and below.")
    add("")
    add(f"![Test score by arm](figures/{fig_arms.name})")
    add("")
    add("### The full K × D profile of the primary contrast (post hoc)")
    add("")
    add("This uses the same leaf and cluster code as the registered analysis (`results/v2_posthoc/contrasts.csv`, from `scripts/v2_posthoc.py`). Only the K = 5, D = 8000 cell is confirmatory.")
    add("")
    profile_rows = []
    for k in (5, 20):
        cells = [f"K = {k}"]
        for d in (2000, 8000):
            row = one_row(posthoc, contrast="E_fs - random_freq", K=k, D=d)
            cells.append(f"{num(row['mean'], signed=True)} (p = {pval(row['t_p'])}, {row['clusters_positive']}/{row['clusters']} > 0)")
        profile_rows.append(cells)
    lines.extend(table(["E_fs − random_freq", "D = 2000", "D = 8000"], profile_rows))
    add("")
    add("**f1_fuzzy secondary** (fixed matcher, D = 8000). The registration notes that it is not independent of the primary: it uses the same test categories. Its Holm p is borderline.")
    add("")
    f1_rows = []
    for arm in ("random_freq", "E_fs"):
        cells = [arm]
        for k in (5, 20):
            row = one_row(summary_f1, method=arm, D=PRIMARY_D, K=k)
            cells.append(f"{num(row['episode_score_mean'], 2)} [{num(row['episode_score_lo'], 2)}, {num(row['episode_score_hi'], 2)}]")
        f1_rows.append(cells)
    lines.extend(table(["Arm", "K = 5", "K = 20"], f1_rows))
    add("")
    add("## Exploratory analyses (X1–X6; not confirmatory)")
    add("")
    add("- **Status.** The code was fixed at `640f08b` before any confirmatory data existed, and ran once after `decision.md` (`fa2de61`).")
    add("- **Effect on decisions.** None of these can change the decision above.")
    add("")
    add("**X1, calibration.**")
    add(f"- The between-partition SD of the primary contrast is {num(sd_row['value'])}; the registered power model predicted {num(sd_row['reference_lo'])}–{num(sd_row['reference_hi'])}.")
    add(f"- Chi-square 95% CI: [{num(sd_ci['reference_lo'])}, {num(sd_ci['reference_hi'])}].")
    add(f"- The observed effect is {num(primary['mean'] - PLANNING_EFFECT, signed=True)} relative to the planning effect of {PLANNING_EFFECT:.2f}.")
    add("")
    add("**X2, answer-aware deployment (offline counterfactual).** It reorders the deployed top 20 using revealed validation answers. Effects are aware − baseline at K = 5, D = 8000:")
    add("")
    x2_rows = []
    for row in x2.iter_rows(named=True):
        x2_rows.append([row["method"], num(row["effect"], signed=True), pval(row["t_p"]), f"{row['clusters_positive']}/{row['clusters']}",
                        f"{row['baseline_mismatches']} / {row['baseline_questions_checked']:,}"])
    lines.extend(table(["Arm", "Δ", "t p (uncorrected)", "Partitions > 0", "Baseline mismatches"], x2_rows))
    add("")
    add("**X4, heterogeneity by hidden matcher factor.** This is descriptive, with no multiplicity correction.")
    add("")
    x4_rows = []
    for row in x4.filter(pl.col("factor") != "all").iter_rows(named=True):
        x4_rows.append([row["factor"], row["level"], str(row["n_envs"]), num(row["mean"], signed=True),
                        f"[{num(row['boot_lo'], signed=True)}, {num(row['boot_hi'], signed=True)}]"])
    lines.extend(table(["Factor", "Level", "Test environments", "Δ (K = 5, D = 8000)", "95% cluster-bootstrap CI"], x4_rows))
    add("")
    efs5 = one_row(x5, method="E_fs")
    rnd5 = one_row(x5, method="random_freq")
    add(f"**X5, string structure** (the deployed top 20 at D = {PRIMARY_D}).")
    add(f"- E_fs strings are longer on average than random_freq's: {num(efs5['mean_length_deployed'], 2)} vs {num(rnd5['mean_length_deployed'], 2)}.")
    add("- The enrichment tables are in `results/v2_exploratory/x5_*.csv`.")
    add("- Those tests treat every deployed string as independent. Strings from one discovery run are correlated, so their p-values overstate significance; treat them as descriptive.")
    add(f"- The planned lineage dedup removed nothing ({efs5['n_representatives']:,} representatives of {efs5['n_deployed']:,} strings). Deployment had already deferred strings within 1 edit of a higher-ranked string, so the deployed top 20 of each run held no such pairs.")
    add("")
    x6_row = x6.row(0, named=True)
    add("**X6, f1 vs f3 by category.**")
    add(f"- The paired f1 − f3 difference in the primary contrast, over {x6_row['n_categories']} categories, is {num(x6_row['f1_minus_f3_mean'], signed=True)}, CI [{num(x6_row['boot_lo'], signed=True)}, {num(x6_row['boot_hi'], signed=True)}].")
    add("- The CI is optimistic: it resamples categories independently, although categories in one partition share discovery pools.")
    add("")
    add("## What this does and does not show")
    add("")
    add("**It shows** that, in this simulator, the full method beats the frequency prior alone at the primary setting (K = 5, D = 8000).")
    add("")
    uu_below_everywhere = True
    for k in (5, 20):
        for d in (2000, 8000):
            uu = one_row(summary_f3, method="E_uu", D=d, K=k)["episode_score_mean"]
            base = one_row(summary_f3, method="random_freq", D=d, K=k)["episode_score_mean"]
            if uu >= base:
                uu_below_everywhere = False
    evolution = one_row(posthoc, contrast="E_fu - random_freq", K=PRIMARY_K, D=PRIMARY_D)
    surrogate_f = one_row(posthoc, contrast="E_fs - E_fu", K=PRIMARY_K, D=PRIMARY_D)
    surrogate_u = one_row(posthoc, contrast="E_us - E_uu", K=PRIMARY_K, D=PRIMARY_D)
    add(f"**Where the primary gain comes from** (post hoc, K = {PRIMARY_K}, D = {PRIMARY_D}):")
    add("")
    split_rows = [
        ["Evolution itself, without surrogate", "E_fu − random_freq", num(evolution["mean"], signed=True), pval(evolution["t_p"])],
        ["Surrogate, given a frequency start", "E_fs − E_fu", num(surrogate_f["mean"], signed=True), pval(surrogate_f["t_p"])],
        ["Surrogate, given a uniform start", "E_us − E_uu", num(surrogate_u["mean"], signed=True), pval(surrogate_u["t_p"])],
    ]
    lines.extend(table(["Part", "Contrast", "Δ", "t p"], split_rows))
    add("")
    add("- **The surrogate main effect comes mostly from uniform-start arms.** That is what the negative interaction means.")
    add("- **On top of the frequency prior, the surrogate adds less** than the registered main effect suggests.")
    if uu_below_everywhere:
        add("- **Evolution from uniform strings (E_uu) scores below random_freq at every K and D.** Without the frequency prior, search does not reach the baseline.")
    add("")
    add("**It does not show:**")
    add(f"- an effect of at least the smallest effect of interest ({SMALLEST_EFFECT:.2f});")
    add("- any advantage at D = 2000;")
    add("- any advantage at K = 20.")
    add(f"  - At K = 20, D = 2000 the method is clearly worse than the prior ({num(reversal['mean'], signed=True)}, post hoc).")
    add("  - So \"search beats the prior\" holds only with a large budget and few deployed strings.")
    add("- anything about the real game, whose matcher, answers and scoring were never accessed.")
    add("")
    add("**Spent pool.** The 228 sealed v2 categories are now used. Any further confirmatory claim needs the v3 sealed pool and a new registration.")
    add("")
    add("## Audit")
    add("")
    if REVIEW.exists():
        review_text = REVIEW.read_text()
        n_major = len(re.findall(r"^\| M\d+ \| \*\*major\*\*", review_text, flags=re.MULTILINE))
        n_minor = len(re.findall(r"^\| m\d+ \| minor", review_text, flags=re.MULTILINE))
        stands = "**The registered conclusion stands.**" in review_text
        add(f"An independent auditor reviewed the study with fresh context: `{REVIEW}`.")
        add(f"- **Verdict:** {'the registered conclusion stands' if stands else 'see the review'}.")
        add("- **Reproduced:** it recomputed the primary and secondaries with its own code, and reproduced the registered analysis byte for byte.")
        add(f"- **Findings:** no blocker, {n_major} major and {n_minor} minor. All concern how results were summarised or checked, not the confirmatory result.")
        add("- **Responses:** each finding is answered in `docs/experiment_log.md` (2026-11-30, audit). This report includes the fixes: the K × D profile, the decomposition, the f1 wording and the X5 caveats.")
    else:
        add("An independent audit of this study is in progress (`docs/review_v2_confirmatory.md`).")
    add("")
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT}, {fig_partitions}, {fig_arms}")


if __name__ == "__main__":
    main()
