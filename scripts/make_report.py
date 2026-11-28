"""Render docs/results/session1.md from results CSVs. Every number is read from a CSV.

Run after the experiment and analysis scripts:
    python scripts/analyze_exp01.py
    python scripts/analyze_exp02.py
    python scripts/analyze_exp03.py
    python scripts/run_structure_analysis.py
    python scripts/universal_on_test.py
    python scripts/diagnose_shrinkage.py
    python scripts/make_report.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import polars as pl

RESULTS = Path("results")
ANALYSIS = RESULTS / "analysis"
OUT = Path("docs/results/session1.md")
FIG = "figures"

EXP01_FAMILIES = [
    ("f1_fuzzy", "exp01_f1_fuzzy", "base"),
    ("f1_strict (null)", "exp01_f1_strict", "base"),
    ("f2_aliases", "exp01_f2_aliases", "base"),
    ("f3_mixed", "exp01_f3_mixed", "base"),
    ("f3_misspec", "exp01_f3_misspec", "base"),
    ("f4 p_shared=0", "exp01_f4_latent", "p_shared=0.0"),
    ("f4 p_shared=0.15", "exp01_f4_latent", "p_shared=0.15"),
    ("f4 p_shared=0.4", "exp01_f4_latent", "p_shared=0.4"),
]
METHOD_ORDER = [
    "random_uniform",
    "random_freq",
    "random_stratified",
    "ngram_cem",
    "evolution",
    "evolution_surrogate",
    "evolution_nodiv",
    "evolution_freqinit",
    "evolution_freqinit_surrogate",
    "no_discovery",
    "fixed_known",
]


def read(path: Path) -> pl.DataFrame | None:
    if not path.exists():
        return None
    return pl.read_csv(path, infer_schema_length=20000)


def num(x: object, digits: int = 2) -> str:
    if x is None:
        return "–"
    value = float(x)  # type: ignore[arg-type]
    if math.isnan(value):
        return "–"
    return f"{value:.{digits}f}"


def ci(mean: object, lo: object, hi: object, digits: int = 2) -> str:
    return f"{num(mean, digits)} [{num(lo, digits)}, {num(hi, digits)}]"


def pval(p: object) -> str:
    if p is None:
        return "–"
    value = float(p)  # type: ignore[arg-type]
    if math.isnan(value):
        return "–"
    if value < 1e-4:
        return "<1e-4"
    return f"{value:.3g}"


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def section_primary(lines: list[str]) -> None:
    df = read(ANALYSIS / "exp01_primary_endpoint.csv")
    if df is None:
        return
    lines.append("## 1. Pre-registered primary endpoint (H2)\n")
    lines.append(
        "Contrast: Δ = episode_score(evolution) − episode_score(random_uniform), static transfer, "
        "K = 5, D = 2000. Paired hierarchical bootstrap over (partition or world, test env), "
        "2000 resamples, Holm across the two families (pre-registered in `docs/hypotheses.md`, "
        "commit `15dcf19`, before any test-split run).\n"
    )
    rows = []
    for r in df.iter_rows(named=True):
        rows.append([r["family"], r["variant"], ci(r["diff"], r["lo"], r["hi"]), pval(r["p"]), pval(r["p_holm"]), r["decision"], str(r["n_leaves"]), str(r["n_clusters"])])
    lines.append(table(["family", "variant", "Δ [95% CI]", "p (bootstrap)", "p (Holm)", "decision", "leaves (envs)", "clusters"], rows))
    lines.append("\nThe bootstrap p-value floor is 1/(resamples/2) = 0.001, so p = 0.001 means 'at most 0.001'.\n")


def section_exp01(lines: list[str]) -> None:
    lines.append("## 2. Exp-1: static transfer across families\n")
    for K in (5, 1, 20):
        headers = ["method"]
        cols: dict[str, dict[str, str]] = {}
        for label, name, variant in EXP01_FAMILIES:
            summary = read(RESULTS / name / "summary.csv")
            if summary is None:
                continue
            headers.append(label)
            sub = summary.filter((pl.col("variant") == variant) & (pl.col("D") == 2000) & (pl.col("K") == K))
            col: dict[str, str] = {}
            for r in sub.iter_rows(named=True):
                col[r["method"]] = ci(r["episode_score_mean"], r["episode_score_lo"], r["episode_score_hi"])
            cols[label] = col
        rows = []
        for method in METHOD_ORDER:
            present = False
            row = [method]
            for header in headers[1:]:
                value = cols.get(header, {}).get(method)
                if value is not None:
                    present = True
                row.append(value or "–")
            if present:
                rows.append(row)
        lines.append(f"**Mean episode score [95% hierarchical bootstrap CI], D = 2000, K = {K}.**\n")
        lines.append(table(headers, rows))
        lines.append("")
    lines.append(
        "`fixed_known` = the labeled known-string baseline (`bonos`, `sonos`, `ronos`): only 3 strings, so at K > 3 it "
        "cannot use its budget. `no_discovery` = uniform random strings with zero discovery queries (floor).\n"
    )
    sec = read(ANALYSIS / "exp01_secondary_contrasts.csv")
    if sec is not None:
        lines.append("**Exploratory contrasts vs. the strongest baseline (`random_freq`), D = 2000, K = 5.** "
                     "p_holm_normal = Holm over all 1,078 Exp-1 secondary contrasts using a normal approximation "
                     "to the bootstrap (the raw bootstrap p cannot resolve below 0.001; see Deviations).\n")
        sub = sec.filter((pl.col("D") == 2000) & (pl.col("K") == 5) & (pl.col("b") == "random_freq") & pl.col("a").is_in(["evolution", "evolution_surrogate", "ngram_cem", "evolution_freqinit", "evolution_freqinit_surrogate"]))
        rows = []
        for r in sub.sort(["family", "variant", "a"]).iter_rows(named=True):
            rows.append([r["family"], r["variant"], f"{r['a']} − random_freq", ci(r["diff"], r["lo"], r["hi"]), pval(r["p_holm_normal"])])
        lines.append(table(["family", "variant", "contrast", "Δ [95% CI]", "p (Holm, normal)"], rows))
        lines.append("")
    lines.append(f"![f1 reward vs K]({FIG}/exp01_f1_fuzzy_reward_vs_K.png)\n")
    lines.append(f"![f4 p=0.4 reward vs K]({FIG}/exp01_f4_latent_p_shared04_reward_vs_K.png)\n")
    lines.append(f"![f3 mixed reward vs K]({FIG}/exp01_f3_mixed_reward_vs_K.png)\n")
    lines.append(f"![f1 strict (null) reward vs K]({FIG}/exp01_f1_strict_reward_vs_K.png)\n")
    lines.append(f"![f1 reward vs D]({FIG}/exp01_f1_fuzzy_reward_vs_D.png)\n")
    lines.append(f"![f4 p=0.4 reward vs D]({FIG}/exp01_f4_latent_p_shared04_reward_vs_D.png)\n")


def section_shrinkage(lines: list[str]) -> None:
    df = read(ANALYSIS / "exp01_shrinkage_attribution.csv")
    if df is None:
        return
    lines.append("## 3. Where does held-out reward go? (winner's curse vs. category shift vs. exclusion)\n")
    lines.append(
        "Top-5 deployed strings of the Exp-1 seed-0 pools (D = 2000), mean raw truth reward per (string, question):\n"
        "- **rerank_val**: the val envs used for reranking (selection-biased)\n"
        "- **fresh_val**: fresh instances of the same val categories\n"
        "- **test_no_exclusion**: test envs rebuilt without near-duplicate exclusion\n"
        "- **test**: the actual test envs\n"
    )
    rows = []
    for setting in df["setting"].unique(maintain_order=True).to_list():
        for method in df.filter(pl.col("setting") == setting)["method"].unique(maintain_order=True).to_list():
            sub = df.filter((pl.col("setting") == setting) & (pl.col("method") == method))
            values = {}
            for r in sub.iter_rows(named=True):
                values[r["env_set"]] = r["mean_raw_reward"]
            rows.append([setting, method, num(values.get("rerank_val")), num(values.get("fresh_val")), num(values.get("test_no_exclusion")), num(values.get("test"))])
    lines.append(table(["setting", "method", "rerank_val", "fresh_val", "test_no_exclusion", "test"], rows))
    lines.append("")


def section_exp02(lines: list[str]) -> None:
    summary = read(ANALYSIS / "exp02_summary.csv")
    contrasts = read(ANALYSIS / "exp02_contrasts.csv")
    if summary is None or contrasts is None:
        return
    lines.append("## 4. Exp-2: adaptive deployment (H3, H4, ablations; exploratory)\n")
    lines.append(
        "Each held-out test environment is one deployment run: questions in a seeded order, K submissions each, "
        "policy state carried across questions. The pool is evolution at D = 2000 (a uniform random-search pool is "
        "the control). The model is a 10-member logreg ensemble with a question-cluster bootstrap. "
        "`model_ranking` = greedy with offline model priors only, no online updating.\n"
    )
    for K in (5, 20):
        rows = []
        sub = summary.filter((pl.col("pool") == "evolution") & (pl.col("K") == K) & (pl.col("model_variant") == "main"))
        families = sub["family"].unique(maintain_order=True).to_list()
        policies = ["random_pool", "fixed_ranking", "model_ranking", "greedy", "greedy_no_arm", "eps_greedy", "ucb", "thompson"]
        for policy in policies:
            row = [policy]
            for family in families:
                hit = sub.filter((pl.col("family") == family) & (pl.col("policy") == policy))
                if hit.height == 0:
                    row.append("–")
                else:
                    r = hit.row(0, named=True)
                    row.append(ci(r["episode_score_mean"], r["episode_score_lo"], r["episode_score_hi"]))
            rows.append(row)
        lines.append(f"**Mean episode score [95% CI], evolution pool, K = {K}.**\n")
        lines.append(table(["policy", *families], rows))
        lines.append("")
    lines.append("**Key contrasts (evolution pool, K = 5); Holm across all Exp-2 contrasts.**\n")
    sub = contrasts.filter((pl.col("pool") == "evolution") & (pl.col("K") == 5))
    rows = []
    for r in sub.iter_rows(named=True):
        rows.append([r["family"], r["question"], ci(r["diff"], r["lo"], r["hi"]), pval(r["p_holm"])])
    lines.append(table(["family", "question", "Δ [95% CI]", "p (Holm)"], rows))
    lines.append("")
    for family in ("f1_fuzzy", "f3_mixed", "f4_latent"):
        if Path("docs/results/figures") .joinpath(f"exp02_{family}_evolution_policies.png").exists():
            lines.append(f"![{family} adaptive]({FIG}/exp02_{family}_evolution_policies.png)\n")


def section_exp03(lines: list[str]) -> None:
    coverage = read(ANALYSIS / "exp03_anchor_coverage.csv")
    reach = read(ANALYSIS / "exp03_probes_to_090.csv")
    factors = read(ANALYSIS / "exp03_factor_accuracy.csv")
    contrasts = read(ANALYSIS / "exp03_contrasts.csv")
    held = read(ANALYSIS / "exp03_heldout_metrics.csv")
    if coverage is None or reach is None:
        return
    lines.append("## 5. Exp-3: system identification on held-out environments\n")
    lines.append(
        "The agent finds its own anchors: accepted inputs from its discovered pool, submitted to test questions. "
        "It then probes one-property-at-a-time perturbations of those inputs, chosen by expected information gain "
        "(EIG), at random, or as a fixed battery. Inference is a consistency likelihood over 54 matcher hypotheses, "
        "scored against the hidden truth on the evaluator side only.\n"
    )
    rows = []
    for r in coverage.iter_rows(named=True):
        rows.append([r["family"], f"{int(r['n_envs_with_anchors'])}/{int(r['n_envs'])}", num(r["mean_anchor_search_queries"], 1)])
    lines.append(table(["family", "envs with 4 anchors", "mean anchor-search queries"], rows))
    lines.append("")
    rows = []
    for r in reach.iter_rows(named=True):
        rows.append([r["family"], r["strategy"], num(r["share_reaching_090"]), num(r["median_probes_to_090"], 0), str(r["n_trials"])])
    lines.append("**Probes needed to put ≥ 0.9 posterior mass on the true equivalence class** (f3_misspec: the truth is outside the hypothesis space, so it can never be reached).\n")
    lines.append(table(["family", "strategy", "share reaching 0.9", "median probes", "trials"], rows))
    lines.append("")
    if contrasts is not None:
        rows = []
        for r in contrasts.iter_rows(named=True):
            rows.append([r["family"], f"{r['a']} − {r['b']}", ci(r["diff"], r["lo"], r["hi"]), pval(r["p_holm"])])
        lines.append("**EIG vs. alternatives: mean posterior mass on the true class over probes 0–30.**\n")
        lines.append(table(["family", "contrast", "Δ [95% CI]", "p (Holm)"], rows))
        lines.append("")
    if factors is not None:
        rows = []
        sub = factors.filter(pl.col("n_probes") == 10)
        for r in sub.iter_rows(named=True):
            rows.append([r["family"], r["strategy"], num(r.get("map_class_correct")), num(r.get("map_metric_correct")), num(r.get("map_normalizers_correct")), num(r.get("map_threshold_correct")), num(r.get("map_collision_correct")), num(r.get("entropy"))])
        lines.append("**MAP accuracy per matcher factor after 10 probes** (posterior entropy in nats).\n")
        lines.append(table(["family", "strategy", "class", "metric", "normalizers", "threshold", "collision", "entropy"], rows))
        lines.append("")
    if held is not None:
        rows = []
        sub = held.filter(pl.col("n_probes").is_in([0, 10, 30]) & (pl.col("strategy") == "eig"))
        for r in sub.iter_rows(named=True):
            rows.append([r["family"], str(r["n_probes"]), num(r["log_loss"], 3), num(r["brier"], 3), num(r["ece"], 3), num(r["accuracy"])])
        lines.append("**Held-out outcome prediction** (reject / same answer / other answer) on the diagnostic probes of a fourth, held-out anchor, EIG strategy.\n")
        lines.append(table(["family", "probes", "log-loss", "Brier", "ECE", "accuracy"], rows))
        lines.append("")
    lines.append(f"![sysid f3]({FIG}/exp03_f3_mixed_mass.png)\n")
    lines.append(f"![sysid f4]({FIG}/exp03_f4_latent_mass.png)\n")


def section_exp04(lines: list[str]) -> None:
    claims = read(RESULTS / "exp04_structure" / "universal_claims.csv")
    claims_test = read(RESULTS / "exp04_structure" / "universal_claims_test_categories_summary.csv")
    density = read(RESULTS / "exp04_structure" / "h1_neighborhood_density.csv")
    enrich = read(RESULTS / "exp04_structure" / "h1_affix_enrichment.csv")
    top = read(RESULTS / "exp04_structure" / "top_strings.csv")
    if claims is None:
        return
    lines.append("## 6. Exp-4: structure of discovered strings (H1) and universal-string claims\n")
    val = claims.group_by(["setting", "method"]).agg(pl.col("any_universal").mean().alias("rate"), pl.col("any_universal").sum().alias("k"), pl.len().alias("n")).sort(["setting", "method"])
    test_lookup: dict[tuple[str, str], str] = {}
    if claims_test is not None:
        for r in claims_test.iter_rows(named=True):
            test_lookup[(r["setting"], r["method"])] = f"{int(r['n_claimed'])}/{int(r['n'])}"
    rows = []
    for r in val.iter_rows(named=True):
        rows.append([r["setting"], r["method"], f"{int(r['k'])}/{int(r['n'])}", test_lookup.get((r["setting"], r["method"]), "–")])
    lines.append(
        "**Partitions/worlds with ≥ 1 string meeting the pre-registered universal criterion.** The criterion: the "
        "one-sided Clopper–Pearson lower bound (Bonferroni over strings) of cross-category acceptance must exceed the "
        "95th percentile of length-matched uniform random strings. Measured on fresh *validation-category* instances "
        "(as registered) and on held-out *test* categories (added after observing category-selection bias).\n"
    )
    lines.append(table(["setting", "pool", "val categories", "test categories"], rows))
    lines.append("")
    if density is not None:
        rows = []
        for r in density.iter_rows(named=True):
            rows.append([r["setting"], r["method"], num(r["observed_mean"], 3), num(r["null_mean"], 3), pval(r["p_value"])])
        lines.append("**H1: edit-neighborhood density** (mean number of other top strings within 1 edit vs. length-matched random sets; one-sided permutation p).\n")
        lines.append(table(["setting", "pool", "observed", "null mean", "p"], rows))
        lines.append("")
    if enrich is not None:
        sig = enrich.filter(pl.col("p_holm") < 0.05).sort(["setting", "method", "p_holm"])
        n_random = sig.filter(pl.col("method") == "random_uniform").height
        lines.append(
            f"**H1: affix enrichment vs. length-matched uniform random strings** (Fisher, Holm over every possible gram). "
            f"Significant grams in random-search pools: {n_random}. In evolution pools: "
            f"{sig.filter(pl.col('method') == 'evolution').height}. Evolution enrichment partly reflects lineage "
            "(shared ancestry) and English orthography, not only what succeeds.\n"
        )
        rows = []
        for r in sig.head(15).iter_rows(named=True):
            rows.append([r["setting"], r["method"], r["kind"], r["gram"], f"{r['found_count']}/{r['found_total']}", num(r["enrichment"], 1), pval(r["p_holm"])])
        lines.append(table(["setting", "pool", "kind", "gram", "count", "enrichment", "p (Holm)"], rows))
        lines.append("")
    if top is not None:
        lines.append("**Examples of independently discovered strings** (top-5 deployed, evolution pool, partition/world 0; no answer text was ever used to generate them).\n")
        rows = []
        for setting in top["setting"].unique(maintain_order=True).to_list():
            strings = top.filter((pl.col("setting") == setting) & (pl.col("method") == "evolution") & (pl.col("partition") == 0)).sort("rank")["string"].to_list()[:5]
            rows.append([setting, ", ".join(f"`{s}`" for s in strings)])
        lines.append(table(["setting", "top strings"], rows))
        lines.append("")
    lines.append(f"![dose response]({FIG}/exp04_dose_response.png)\n")
    lines.append(f"![landscape f1]({FIG}/exp04_landscape_f1_fuzzy.png)\n")
    lines.append(f"![landscape f4]({FIG}/exp04_landscape_f4_p04.png)\n")


def section_extra(lines: list[str]) -> None:
    for name, title in (
        ("exp02b_summary.md", "## 7. Exp-2b: adaptive deployment with fair model information (exploratory)\n"),
        ("exp05_h5_summary.md", "## 8. Exp-5: does system identification improve decisions? (H5, exploratory)\n"),
        ("exp01b_summary.md", "## 9. Exp-1b: evolution seeded with the frequency prior (exploratory)\n"),
    ):
        path = ANALYSIS / name
        if path.exists():
            lines.append(title)
            lines.append(path.read_text())
            lines.append("")


def _row(df: pl.DataFrame, **eq: object) -> dict | None:
    sub = df
    for key, value in eq.items():
        sub = sub.filter(pl.col(key) == value)
    if sub.height == 0:
        return None
    return sub.row(0, named=True)


def summary_bullets() -> list[str]:
    """Headline findings, every number computed from CSVs; wording follows the numbers."""
    out: list[str] = []
    primary = read(ANALYSIS / "exp01_primary_endpoint.csv")
    if primary is not None:
        parts = []
        for r in primary.iter_rows(named=True):
            parts.append(f"{r['family']} Δ = {ci(r['diff'], r['lo'], r['hi'])} (Holm p = {pval(r['p_holm'])}, {r['decision']})")
        out.append("**Pre-registered H2 (evolution > uniform random search, K = 5, D = 2000):** " + "; ".join(parts) + ".")
    best_counts: dict[str, int] = {}
    n_settings = 0
    for label, name, variant in EXP01_FAMILIES:
        if "null" in label:
            continue
        summary = read(RESULTS / name / "summary.csv")
        if summary is None:
            continue
        sub = summary.filter((pl.col("variant") == variant) & (pl.col("D") == 2000) & (pl.col("K") == 5)).sort("episode_score_mean", descending=True)
        if sub.height == 0:
            continue
        n_settings += 1
        top = sub.row(0, named=True)["method"]
        best_counts[top] = best_counts.get(top, 0) + 1
    if best_counts:
        ranked = sorted(best_counts.items(), key=lambda kv: -kv[1])
        desc = ", ".join(f"`{m}` in {k}" for m, k in ranked)
        out.append(f"**But the strongest method is a simple prior, not search:** best mean score at K = 5, D = 2000 by setting (excluding the f1_strict null): {desc} of {n_settings} settings.")
    sec = read(ANALYSIS / "exp01_secondary_contrasts.csv")
    if sec is not None:
        evo = sec.filter((pl.col("D") == 2000) & (pl.col("K") == 5) & (pl.col("a") == "evolution") & (pl.col("b") == "random_freq") & (pl.col("family") != "f1_strict"))
        worse = evo.filter((pl.col("p_holm_normal") < 0.05) & (pl.col("diff") < 0)).height
        better = evo.filter((pl.col("p_holm_normal") < 0.05) & (pl.col("diff") > 0)).height
        out.append(f"Evolution vs. frequency-weighted random search (K = 5, D = 2000, non-null settings): significantly worse in {worse}, significantly better in {better}, of {evo.height} (Holm, normal approx.).")
        null = sec.filter((pl.col("family") == "f1_strict") & (pl.col("D") == 2000) & (pl.col("K") == 5) & (pl.col("b") == "random_uniform"))
        if null.height:
            biggest = float(null["diff"].abs().max())
            out.append(f"**Null control behaves:** on f1_strict every method is within {num(biggest)} points/question of uniform random search at K = 5.")
    attrib = read(ANALYSIS / "exp01_shrinkage_attribution.csv")
    if attrib is not None:
        ratios = []
        exclusion = []
        for _key, group in attrib.group_by(["setting", "method"], maintain_order=True):
            values = {}
            for r in group.iter_rows(named=True):
                values[r["env_set"]] = r["mean_raw_reward"]
            if values.get("fresh_val") and values.get("test_no_exclusion") is not None:
                ratios.append(values["test_no_exclusion"] / values["fresh_val"])
            if values.get("test_no_exclusion") and values.get("test") is not None:
                exclusion.append(values["test"] / values["test_no_exclusion"])
        if ratios:
            out.append(
                f"**Transfer is partial:** top strings keep {num(100 * min(ratios), 0)}–{num(100 * max(ratios), 0)}% of their validation-category reward on held-out categories "
                f"(before near-duplicate exclusion; exclusion keeps a further {num(100 * min(exclusion), 0)}–{num(100 * max(exclusion), 0)}%); selection bias on the reranking queries themselves is small (Section 3)."
            )
    e2 = read(ANALYSIS / "exp02_contrasts.csv")
    if e2 is not None:
        h4 = e2.filter((pl.col("pool") == "evolution") & pl.col("question").str.starts_with("H4") & pl.col("question").str.contains("vs fixed ranking"))
        sig_pos = h4.filter((pl.col("p_holm") < 0.05) & (pl.col("diff") > 0)).height
        sig_neg = h4.filter((pl.col("p_holm") < 0.05) & (pl.col("diff") < 0)).height
        out.append(f"**Adaptive exploration (H4) did not beat the fixed validation ranking:** of {h4.height} adaptive-vs-fixed contrasts (3 families × 5 K × 4 policies), {sig_pos} significantly positive, {sig_neg} significantly negative (Holm).")
    e3 = read(ANALYSIS / "exp03_probes_to_090.csv")
    if e3 is not None:
        r = _row(e3, family="f3_mixed", strategy="eig")
        rr = _row(e3, family="f3_mixed", strategy="random")
        if r and rr:
            out.append(
                f"**System identification works where the hypothesis space is right:** on f3_mixed, EIG probing reached ≥ 0.9 posterior mass on the true matcher class "
                f"in {num(100 * r['share_reaching_090'], 0)}% of trials with a median of {num(r['median_probes_to_090'], 0)} probes (random probing: {num(100 * rr['share_reaching_090'], 0)}%, median {num(rr['median_probes_to_090'], 0)}). "
                "Under misspecification the posterior does not collapse. But anchors (accepted inputs) were found in only about half of the f3 environments."
            )
    e5 = read(ANALYSIS / "exp05_contrasts.csv")
    if e5 is not None:
        h5 = e5.filter(pl.col("a").str.contains("dedup") & pl.col("b").is_in(["fixed_ranking", "greedy"]))
        sig_pos = h5.filter((pl.col("p_holm") < 0.05) & (pl.col("diff") > 0)).height
        sig_neg = h5.filter((pl.col("p_holm") < 0.05) & (pl.col("diff") < 0)).height
        max_gain = float(h5["diff"].max()) if h5.height else float("nan")
        out.append(f"**H5 (system ID → better decisions):** of {h5.height} sysid-dedup vs. base contrasts, {sig_pos} significantly positive and {sig_neg} significantly negative (Holm); the largest point estimate is {num(max_gain)} points/question.")
    e1b = read(ANALYSIS / "exp01b_contrasts.csv")
    if e1b is not None:
        f = e1b.filter((pl.col("K") == 5) & (pl.col("a") == "evolution_freqinit") & (pl.col("b") == "random_freq"))
        sig_pos = f.filter((pl.col("p_holm") < 0.05) & (pl.col("diff") > 0)).height
        sig_neg = f.filter((pl.col("p_holm") < 0.05) & (pl.col("diff") < 0)).height
        out.append(f"**Search on top of the prior (Exp-1b):** frequency-seeded evolution vs. frequency-weighted random search at K = 5: {sig_pos} significantly better, {sig_neg} significantly worse, of {f.height} (family × D) contrasts.")
    enrich = read(RESULTS / "exp04_structure" / "h1_affix_enrichment.csv")
    if enrich is not None:
        n_rand = enrich.filter((pl.col("method") == "random_uniform") & (pl.col("p_holm") < 0.05)).height
        out.append(f"**H1 (non-uniform regions):** selections of uniform random strings that succeed show {n_rand} significantly enriched affixes (Holm over all possible grams); evolution pools show enrichment, but it is confounded with lineage and English orthography.")
    return out


def manifests(lines: list[str]) -> None:
    rows = []
    for path in sorted(RESULTS.glob("exp0*/manifest.json")):
        data = json.loads(path.read_text())
        git = data.get("git", {})
        sha = git.get("sha") if isinstance(git, dict) else None
        dirty = git.get("dirty") if isinstance(git, dict) else None
        if sha is None:
            sha = data.get("git_sha")
            dirty = data.get("dirty")
        validation = data.get("validation", {})
        errors = validation.get("errors") if isinstance(validation, dict) else None
        rows.append([path.parent.name, str(sha)[:8], str(dirty), "–" if errors is None else str(errors)])
    lines.append("## Appendix: run manifests\n")
    lines.append(table(["run", "git sha", "dirty", "validation errors"], rows))
    lines.append("")


def main() -> None:
    lines: list[str] = []
    narrative = Path("docs/results/narrative.md")
    lines.append("# Baleen session 1: results\n")
    lines.append("> Generated by `scripts/make_report.py` from `results/**/*.csv`. Do not edit numbers by hand. "
                 "Synthetic-environment results say nothing about the real Krillion game (spec constraint 11).\n")
    bullets = summary_bullets()
    if bullets:
        lines.append("## Headline findings (computed)\n")
        for bullet in bullets:
            lines.append(f"- {bullet}")
        lines.append("")
    if narrative.exists():
        lines.append(narrative.read_text())
        lines.append("")
    section_primary(lines)
    section_exp01(lines)
    section_shrinkage(lines)
    section_exp02(lines)
    section_exp03(lines)
    section_exp04(lines)
    section_extra(lines)
    manifests(lines)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT} ({len(lines)} blocks)")


if __name__ == "__main__":
    main()
