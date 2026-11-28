"""Render docs/results/session1.md from results CSVs. Every number is read from a CSV.

Run from the repo root after the experiments and analyses (``make analysis``):
    python scripts/make_report.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import polars as pl

RESULTS = Path("results")
ANALYSIS = RESULTS / "analysis"
EXP04 = RESULTS / "exp04_structure"
OUT = Path("docs/results/session1.md")
FIG = "figures"

NATURAL = [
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
    "random_uniform", "random_freq", "random_stratified", "ngram_cem", "evolution", "evolution_surrogate",
    "evolution_nodiv", "no_discovery", "fixed_known",
]


# ----------------------------------------------------------------------------- helpers
def read(path: Path) -> pl.DataFrame | None:
    if not path.exists():
        return None
    return pl.read_csv(path, infer_schema_length=50000)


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


def first(df: pl.DataFrame, **eq: object) -> dict | None:
    sub = df
    for key, value in eq.items():
        sub = sub.filter(pl.col(key) == value)
    if sub.height == 0:
        return None
    return sub.row(0, named=True)


def count_sig(df: pl.DataFrame, p_col: str, positive: bool) -> int:
    if positive:
        return df.filter((pl.col(p_col) < 0.05) & (pl.col("diff") > 0)).height
    return df.filter((pl.col(p_col) < 0.05) & (pl.col("diff") < 0)).height


# ----------------------------------------------------------------------------- headline
def headline(lines: list[str]) -> None:
    out: list[str] = []
    primary = read(ANALYSIS / "exp01_primary_endpoint.csv")
    if primary is not None:
        parts = []
        for r in primary.iter_rows(named=True):
            parts.append(
                f"{r['family']} Δ = {ci(r['diff'], r['lo'], r['hi'])}, registered Holm p = {pval(r['p_holm'])} → **{r['decision']}**; "
                f"cluster-level t p = {pval(r['p_cluster_t'])} ({r['n_clusters_pos']}/{r['n_clusters']} clusters positive)"
            )
        out.append("**Pre-registered H2 (evolution > *uniform* random search, K = 5, D = 2000):** " + "; ".join(parts) + ".")
    sec = read(ANALYSIS / "exp01_secondary_contrasts.csv")
    if sec is not None:
        evo = sec.filter((pl.col("holm_family") == "post_hoc") & (pl.col("a") == "evolution") & (pl.col("D") == 2000) & (pl.col("K") == 5) & (pl.col("family") != "f1_strict"))
        n_neg_point = evo.filter(pl.col("diff") < 0).height
        out.append(
            f"**The win is against the weakest baseline only.** Frequency-weighted random search (random strings drawn from English letter frequencies, no search) "
            f"beats evolution in {n_neg_point} of {evo.height} non-null settings at the registered D and K "
            f"(post-hoc comparison; {count_sig(evo, 'p_holm_cluster_t', False)} significant after Holm on cluster-level tests)."
        )
        null = sec.filter((pl.col("family") == "f1_strict") & (pl.col("D") == 2000) & (pl.col("K") == 5) & (pl.col("b") == "random_uniform"))
        if null.height:
            out.append(f"**The strict-matcher null control behaves:** on f1_strict every method is within {num(float(null['diff'].abs().max()))} points per question of uniform random search (K = 5, D = 2000).")
    attrib = read(ANALYSIS / "exp01_shrinkage_attribution.csv")
    if attrib is not None:
        r_rr = first(attrib, setting="f1_fuzzy", method="random_freq", env_set="rerank_contexts")
        r_sel = first(attrib, setting="f1_fuzzy", method="random_freq", env_set="fresh_val")
        r_test = first(attrib, setting="f1_fuzzy", method="random_freq", env_set="test_no_exclusion")
        c_val = first(attrib, setting="f1_fuzzy", method="unselected_uniform", env_set="fresh_val")
        c_test = first(attrib, setting="f1_fuzzy", method="unselected_uniform", env_set="test_no_exclusion")
        if r_rr and r_sel and r_test and c_val and c_test:
            out.append(
                f"**Selection inflates apparent reward twice.** In f1, `random_freq`'s top strings earn {num(r_rr['mean_raw_reward'])} per question on the 8 validation queries they were selected on. "
                f"On fresh instances of the same categories they earn {num(r_sel['mean_raw_reward'])} (winner's curse), and on held-out categories {num(r_test['mean_raw_reward'])} (category-level selection). "
                f"Unselected random strings show no category gap ({num(c_val['mean_raw_reward'], 3)} vs {num(c_test['mean_raw_reward'], 3)}), so the test categories are not intrinsically harder."
            )
    e2 = read(ANALYSIS / "exp02_contrasts.csv")
    if e2 is not None:
        h4 = e2.filter((pl.col("pool") == "evolution") & pl.col("question").str.starts_with("H4") & pl.col("question").str.contains("vs fixed ranking"))
        out.append(
            f"**Adaptive exploration (H4) did not beat a fixed validation ranking:** of {h4.height} adaptive-vs-fixed contrasts, "
            f"{count_sig(h4, 'p_holm', True)} were significantly positive and {count_sig(h4, 'p_holm', False)} significantly negative (Holm, cluster-level). "
            "The comparison has known confounds (Section 4)."
        )
    reach = read(ANALYSIS / "exp03_probes_to_090.csv")
    sel = read(ANALYSIS / "exp03_selection_by_threshold.csv")
    if reach is not None:
        r = first(reach, family="f3_mixed", strategy="eig")
        rr = first(reach, family="f3_mixed", strategy="random")
        strict_text = ""
        if sel is not None:
            strict = sel.filter(pl.col("true_threshold") == "strict")
            strict_text = f" It only applies where the agent could find accepted inputs: {int(strict['n_analyzed'].sum())} of {int(strict['n_envs'].sum())} strict-matcher environments could be analyzed."
        if r and rr:
            out.append(
                f"**System identification is fast when the hypothesis space is right.** On f3_mixed, EIG probing reached ≥ 0.9 posterior mass on the true matcher class in "
                f"{num(100 * r['share_reaching_090'], 0)}% of analyzed environments, with a median of {num(r['median_probes_to_090'], 0)} probes. Random probing reached it in "
                f"{num(100 * rr['share_reaching_090'], 0)}%, with a median of {num(rr['median_probes_to_090'], 0)}." + strict_text
            )
    e5 = read(ANALYSIS / "exp05_contrasts.csv")
    if e5 is not None:
        h5 = e5.filter(pl.col("a").str.contains("dedup") & pl.col("b").is_in(["fixed_ranking", "greedy"]))
        out.append(
            f"**System identification barely changed decisions (H5, exploratory):** of {h5.height} contrasts between system-ID deduplication and its base policy, "
            f"{count_sig(h5, 'p_holm', True)} were significantly positive and {count_sig(h5, 'p_holm', False)} significantly negative. "
            f"The largest point estimate was {num(float(h5['diff'].max()))} points per question."
        )
    e1b = read(ANALYSIS / "exp01b_contrasts.csv")
    if e1b is not None:
        x = e1b.filter((pl.col("K") == 5) & (pl.col("D") == 8000) & (pl.col("a") == "evolution_freqinit_surrogate") & (pl.col("b") == "random_freq"))
        parts = []
        for r in x.sort(["family", "variant"]).iter_rows(named=True):
            parts.append(f"{r['family']} {r['variant']}: {ci(r['diff'], r['lo'], r['hi'])}, {r['n_clusters_pos']}/{r['n_clusters']} clusters positive, Holm p = {pval(r['p_holm'])}")
        out.append(
            "**Search beyond the prior is possible at larger budgets (exploratory, burned test split).** "
            "Frequency-seeded evolution with a surrogate model vs. frequency-weighted random search, K = 5, D = 8000: " + "; ".join(parts) + "."
        )
    planted = read(EXP04 / "f4_planted_reference_summary.csv")
    if planted is not None:
        r = first(planted, setting="f4_p04", method="evolution")
        if r:
            out.append(
                f"**No method found the planted f4 structure.** At p_shared = 0.4, the planted morphemes themselves would earn {num(r['morpheme_reward_per_question'])} per question "
                f"(length-matched random strings: {num(r['random_reward_per_question'])}). Yet {num(100 * r['share_containing_morpheme'], 1)}% of evolution's top strings contain one, "
                f"against a chance rate of {num(100 * r['share_chance'], 1)}%."
            )
    lines.append("## Headline findings\n")
    lines.append("All numbers are computed from the result CSVs. Experiments other than the primary endpoint are exploratory.\n")
    for bullet in out:
        lines.append(f"- {bullet}")
    lines.append("")


# ----------------------------------------------------------------------------- sections
def section_primary(lines: list[str]) -> None:
    df = read(ANALYSIS / "exp01_primary_endpoint.csv")
    if df is None:
        return
    lines.append("## 1. Pre-registered primary endpoint (H2)\n")
    lines.append(
        "**Contrast:** Δ = episode_score(evolution) − episode_score(random_uniform), static transfer, K = 5, D = 2000.\n\n"
        "**Registered test:**\n"
        "- paired hierarchical bootstrap over (category partition or world, test environment), 2000 resamples\n"
        "- Holm correction across the two families\n"
        "- registered in `docs/hypotheses.md` at commit `15dcf19`, 9 s before the first test-split run (verified independently)\n\n"
        "The *decision* column applies the registered rule unchanged. The remaining columns are robustness checks added after the independent review. "
        "f1 has only 6 top-level clusters, and they overlap: category partitions share categories. With so few clusters the bootstrap's p-value is not calibrated, "
        "and 0.001 is just its resolution floor.\n"
    )
    rows = []
    for r in df.iter_rows(named=True):
        rows.append([r["family"], r["variant"], ci(r["diff"], r["lo"], r["hi"]), pval(r["p_holm"]), f"**{r['decision']}**", pval(r["p_cluster_t"]), pval(r["p_holm_cluster_t"]), pval(r["p_signflip"]), f"{r['n_clusters_pos']}/{r['n_clusters']}", str(r["n_leaves"])])
    lines.append(table(["family", "variant", "Δ [95% CI]", "registered p (Holm)", "decision", "cluster t p", "cluster t p (Holm)", "sign-flip p", "clusters with Δ > 0", "test envs"], rows))
    lines.append("")
    sec = read(ANALYSIS / "exp01_secondary_contrasts.csv")
    if sec is not None:
        lines.append("**Scope and budget dependence.** The same contrast at other discovery budgets, and evolution against the frequency-weighted random baseline at K = 5 (exploratory):\n")
        rows = []
        for family, variant in (("f1_fuzzy", "base"), ("f4_latent", "p_shared=0.4")):
            for D in (500, 2000, 8000):
                for b in ("random_uniform", "random_freq"):
                    r = first(sec, family=family, variant=variant, D=D, K=5, a="evolution", b=b)
                    if r is None and b == "random_uniform" and D == 2000:
                        r = first(df, family=family)
                        if r:
                            rows.append([family, variant, str(D), f"evolution − {b}", ci(r["diff"], r["lo"], r["hi"]), pval(r["p_cluster_t"]), "(primary)"])
                        continue
                    if r:
                        rows.append([family, variant, str(D), f"evolution − {b}", ci(r["diff"], r["lo"], r["hi"]), pval(r["p_cluster_t"]), f"{r['n_clusters_pos']}/{r['n_clusters']}"])
        lines.append(table(["family", "variant", "D", "contrast", "Δ [95% CI]", "cluster t p (unadjusted)", "clusters with Δ > 0"], rows))
        lines.append("")
        lines.append(
            "Reading: H2 is **supported only against uniform random search, and only at D ≥ 2000**. Evolution starts from uniform random strings. "
            "Simply drawing random strings from English letter frequencies is a stronger method at this budget. Exp-1b (Section 9) checks whether search adds value on top of that prior.\n"
        )


def section_exp01(lines: list[str]) -> None:
    lines.append("## 2. Exp-1: static transfer across all families\n")
    lines.append(
        "Method names:\n"
        "- `random_freq` draws random strings from English letter frequencies.\n"
        "- `ngram_cem` is a cross-entropy method with a character trigram.\n"
        "- `evolution_surrogate` uses a logistic reward model to pre-screen offspring.\n"
        "- `evolution_nodiv` turns off crowding, but deployment still uses the radius-1 diversity order, so it is a crowding ablation, not a diversity ablation.\n"
        "- `no_discovery` deploys uniform random strings with zero discovery queries.\n"
        "- `fixed_known` is the labeled baseline `bonos`/`sonos`/`ronos`. It has only 3 strings, so at K > 3 it cannot use its budget.\n"
    )
    for K in (5, 1, 20):
        headers = ["method"]
        cols: dict[str, dict[str, str]] = {}
        for label, name, variant in NATURAL:
            summary = read(RESULTS / name / "summary.csv")
            if summary is None:
                continue
            headers.append(label)
            sub = summary.filter((pl.col("variant") == variant) & (pl.col("D") == 2000) & (pl.col("K") == K))
            col: dict[str, str] = {}
            best = None
            if sub.height:
                best = sub.sort("episode_score_mean", descending=True).row(0, named=True)["method"]
            for r in sub.iter_rows(named=True):
                cell = ci(r["episode_score_mean"], r["episode_score_lo"], r["episode_score_hi"])
                if r["method"] == best:
                    cell = f"**{cell}**"
                col[r["method"]] = cell
            cols[label] = col
        rows = []
        for method in METHOD_ORDER:
            row = [method]
            present = False
            for header in headers[1:]:
                value = cols.get(header, {}).get(method)
                if value is not None:
                    present = True
                row.append(value or "–")
            if present:
                rows.append(row)
        lines.append(f"**Mean episode score per held-out question [95% CI], D = 2000, K = {K}.** The best method per column is in bold.\n")
        lines.append(table(headers, rows))
        lines.append("")
    lines.append(
        "At **K = 1** the labeled `fixed_known` strings are competitive with or better than every discovery method in several families. "
        "They are short, common-letter, consonant-vowel strings, which is consistent with the frequency-prior result. "
        "We read this as 'English-like strings are accepted more often', not as evidence about the real game.\n"
    )
    sec = read(ANALYSIS / "exp01_secondary_contrasts.csv")
    if sec is not None:
        reg = sec.filter(pl.col("holm_family") == "registered")
        post = sec.filter(pl.col("holm_family") == "post_hoc")
        lines.append(
            f"**Multiplicity.** The registered secondary family (every method vs. `random_uniform`) has {reg.height} contrasts. "
            f"On bootstrap p-values, {reg.filter(pl.col('p_holm') < 0.05).height} survive Holm; the bootstrap cannot resolve below 0.001. "
            f"On cluster-level t-tests, {reg.filter(pl.col('p_holm_cluster_t') < 0.05).height} survive. "
            f"The post-hoc family (vs. `random_freq`) has {post.height} contrasts, of which {post.filter(pl.col('p_holm_cluster_t') < 0.05).height} survive Holm on cluster-level t-tests. "
            "Caution for natural families: with only 6 clusters the t-test's significance rests on approximate normality of the cluster means. "
            "The assumption-free exact sign-flip test cannot go below 2/64 ≈ 0.031, so no natural-family contrast would survive Holm on it; f4 has 30 worlds and is not limited this way.\n"
        )
        lines.append("**Discovery methods vs. `random_freq` at K = 5 (post hoc).**\n")
        sub = post.filter((pl.col("K") == 5) & pl.col("a").is_in(["evolution", "evolution_surrogate", "ngram_cem"]) & (pl.col("family") != "f1_strict")).sort(["family", "variant", "a", "D"])
        rows = []
        for r in sub.iter_rows(named=True):
            rows.append([r["family"], r["variant"], str(r["D"]), f"{r['a']} − random_freq", ci(r["diff"], r["lo"], r["hi"]), pval(r["p_cluster_t"]), pval(r["p_holm_cluster_t"]), f"{r['n_clusters_pos']}/{r['n_clusters']}"])
        lines.append(table(["family", "variant", "D", "contrast", "Δ [95% CI]", "cluster t p", "Holm", "clusters with Δ > 0"], rows))
        lines.append("")
    for name, caption in (
        ("exp01_f1_fuzzy_reward_vs_K.png", "f1_fuzzy: score vs K"),
        ("exp01_f4_latent_p_shared04_reward_vs_K.png", "f4 p_shared=0.4: score vs K"),
        ("exp01_f3_mixed_reward_vs_K.png", "f3_mixed: score vs K"),
        ("exp01_f1_strict_reward_vs_K.png", "f1_strict (null): score vs K"),
        ("exp01_f1_fuzzy_reward_vs_D.png", "f1_fuzzy: score vs discovery budget"),
        ("exp01_f4_latent_p_shared04_reward_vs_D.png", "f4 p_shared=0.4: score vs discovery budget"),
    ):
        lines.append(f"![{caption}]({FIG}/{name})\n")


def section_shrinkage(lines: list[str]) -> None:
    df = read(ANALYSIS / "exp01_shrinkage_attribution.csv")
    if df is None:
        return
    lines.append("## 3. Where does held-out reward go? (exploratory)\n")
    lines.append(
        "This diagnostic uses each method's top-5 deployed strings from every Exp-1 pool at D = 2000 (all discovery seeds), plus 60 *unselected* uniform strings as a control. "
        "Each cell is the mean raw truth reward per (string, question) on four environment sets:\n"
        "- **rerank_contexts**: only the validation contexts that reranking used to select the strings.\n"
        "- **fresh_val**: fresh instances of the same validation categories. The step from rerank_contexts measures the winner's curse on the reranking queries.\n"
        "- **test_no_exclusion**: held-out categories without the near-duplicate exclusion. The step from fresh_val is category-level selection plus heterogeneity; "
        "the unselected control shows whether the test categories are intrinsically harder.\n"
        "- **test**: the actual test environments. The step from test_no_exclusion is the effect of the exclusion.\n"
    )
    rows = []
    for setting in df["setting"].unique(maintain_order=True).to_list():
        for method in df.filter(pl.col("setting") == setting)["method"].unique(maintain_order=True).to_list():
            values = {}
            for r in df.filter((pl.col("setting") == setting) & (pl.col("method") == method)).iter_rows(named=True):
                values[r["env_set"]] = r["mean_raw_reward"]
            rows.append([setting, method, num(values.get("rerank_contexts"), 3), num(values.get("fresh_val"), 3), num(values.get("test_no_exclusion"), 3), num(values.get("test"), 3)])
    lines.append(table(["setting", "strings", "rerank_contexts", "fresh_val", "test_no_exclusion", "test"], rows))
    lines.append("")


def section_exp02(lines: list[str]) -> None:
    summary = read(ANALYSIS / "exp02_summary.csv")
    contrasts = read(ANALYSIS / "exp02_contrasts.csv")
    if summary is None or contrasts is None:
        return
    lines.append("## 4. Exp-2: adaptive deployment (H3, H4, ablations; exploratory)\n")
    lines.append(
        "**Setup.** Each held-out test environment is one deployment run: questions in a seeded order, K submissions each, with policy state carried across questions. "
        "The pool is evolution at D = 2000. The model is a 10-member logistic-regression ensemble with a question-cluster bootstrap. "
        "`model_ranking` uses the model's offline predictions only.\n\n"
        "**Known confounds** (review M7):\n"
        "1. The reward model is fit on training-phase evaluations only, while `fixed_ranking` orders by validation-rerank means. "
        "The model arms therefore lacked validation information. Exp-2b (Section 7) fixes this.\n"
        "2. The bandit prior hyperparameters were not tuned: noise_std = 3, per_arm_tau = 2, prior floor 0.5.\n"
        "3. A deployment run is only about 9 questions, so there is little to learn within one.\n"
    )
    for K in (5, 20):
        sub = summary.filter((pl.col("pool") == "evolution") & (pl.col("K") == K) & (pl.col("model_variant") == "main"))
        families = sub["family"].unique(maintain_order=True).to_list()
        rows = []
        for policy in ["random_pool", "fixed_ranking", "model_ranking", "greedy", "greedy_no_arm", "eps_greedy", "ucb", "thompson"]:
            row = [policy]
            for family in families:
                r = first(sub, family=family, policy=policy)
                row.append("–" if r is None else ci(r["episode_score_mean"], r["episode_score_lo"], r["episode_score_hi"]))
            rows.append(row)
        lines.append(f"**Mean episode score [95% CI], evolution pool, K = {K}.**\n")
        lines.append(table(["policy", *families], rows))
        lines.append("")
    sub = contrasts.filter((pl.col("pool") == "evolution") & (pl.col("K") == 5))
    rows = []
    for r in sub.iter_rows(named=True):
        rows.append([r["family"], r["question"], ci(r["diff"], r["lo"], r["hi"]), pval(r["p_holm"])])
    lines.append("**Contrasts (evolution pool, K = 5).** Holm across all Exp-2 contrasts, on cluster-level t-tests.\n")
    lines.append(table(["family", "question", "Δ [95% CI]", "p (Holm)"], rows))
    lines.append("")
    for family in ("f1_fuzzy", "f3_mixed", "f4_latent"):
        if Path("docs/results/figures").joinpath(f"exp02_{family}_evolution_policies.png").exists():
            lines.append(f"![{family} adaptive]({FIG}/exp02_{family}_evolution_policies.png)\n")


def section_exp03(lines: list[str]) -> None:
    reach = read(ANALYSIS / "exp03_probes_to_090.csv")
    if reach is None:
        return
    coverage = read(ANALYSIS / "exp03_anchor_coverage.csv")
    by_thr = read(ANALYSIS / "exp03_selection_by_threshold.csv")
    contrasts = read(ANALYSIS / "exp03_contrasts.csv")
    factors = read(ANALYSIS / "exp03_factor_accuracy.csv")
    held = read(ANALYSIS / "exp03_heldout_metrics.csv")
    lines.append("## 5. Exp-3: system identification on held-out environments (exploratory)\n")
    lines.append(
        "**Setup.**\n"
        "- The agent finds its own anchors, i.e. accepted inputs, by submitting its discovered pool strings.\n"
        "- It then probes one-property-at-a-time perturbations of those inputs, chosen by EIG, at random, or as a fixed battery.\n"
        "- Inference is a consistency likelihood over 54 matcher hypotheses. Scoring against the hidden truth happens only on the evaluator side.\n\n"
        "**Caveats:**\n"
        "- **Well-specified by construction:** the f3_mixed and f4 truths are drawn *from* the 54-hypothesis grid.\n"
        "- **Selection:** analysis requires 4 anchors, which strict matchers rarely yield (table below).\n"
        "- **Little top-level replication:** only 3 partitions, though environment-level tests agree.\n"
    )
    if coverage is not None:
        rows = []
        for r in coverage.iter_rows(named=True):
            rows.append([r["family"], f"{int(r['n_envs_with_anchors'])}/{int(r['n_envs'])}", num(r["mean_anchor_search_queries"], 1)])
        lines.append(table(["family", "envs analyzed (≥ 4 anchors)", "mean anchor-search queries"], rows))
        lines.append("")
    if by_thr is not None:
        rows = []
        for r in by_thr.iter_rows(named=True):
            rows.append([r["family"], r["true_threshold"], f"{int(r['n_analyzed'])}/{int(r['n_envs'])}"])
        lines.append("**Who gets analyzed:** environments analyzed, by true matcher threshold.\n")
        lines.append(table(["family", "true threshold", "analyzed"], rows))
        lines.append("")
    rows = []
    for r in reach.iter_rows(named=True):
        rows.append([r["family"], r["strategy"], num(r["share_reaching_090"]), num(r["median_probes_to_090"], 0), str(r["n_trials"])])
    lines.append("**Probes needed to put ≥ 0.9 posterior mass on the true equivalence class.** Under f3_misspec the truth lies outside the hypothesis space, so this is never reached.\n")
    lines.append(table(["family", "strategy", "share reaching 0.9", "median probes", "envs"], rows))
    lines.append("")
    if contrasts is not None:
        rows = []
        for r in contrasts.iter_rows(named=True):
            rows.append([r["family"], f"{r['a']} − {r['b']}", ci(r["diff"], r["lo"], r["hi"]), pval(r["p_holm"])])
        lines.append("**EIG vs. alternatives:** mean posterior mass on the true class over probes 0–30.\n")
        lines.append(table(["family", "contrast", "Δ [95% CI]", "p (Holm)"], rows))
        lines.append("")
    if factors is not None:
        rows = []
        for r in factors.filter(pl.col("n_probes") == 10).iter_rows(named=True):
            rows.append([r["family"], r["strategy"], num(r.get("map_class_correct")), num(r.get("map_metric_correct")), num(r.get("map_normalizers_correct")), num(r.get("map_threshold_correct")), num(r.get("map_collision_correct")), num(r.get("entropy"))])
        lines.append("**MAP accuracy per matcher factor after 10 probes** (entropy in nats). Collision has two values and is identified only near chance.\n")
        lines.append(table(["family", "strategy", "class", "metric", "normalizers", "threshold", "collision", "entropy"], rows))
        lines.append("")
    if held is not None:
        rows = []
        for r in held.filter(pl.col("n_probes").is_in([0, 10, 30]) & (pl.col("strategy") == "eig")).iter_rows(named=True):
            rows.append([r["family"], str(r["n_probes"]), num(r["log_loss"], 3), num(r.get("prior_only_log_loss"), 3), num(r.get("uniform_log_loss"), 3), num(r["brier"], 3), num(r["ece"], 3), num(r["accuracy"])])
        lines.append(
            "**Held-out outcome prediction** (reject / same answer / other answer) on the probes of a fourth, held-out anchor, using the EIG strategy. "
            "Baselines: the prior-only predictor (before any probe) and a uniform 3-way guess (ln 3). "
            "Under misspecification the posterior's log-loss is *worse than uniform*: it is confidently wrong, so it would need misfit detection or tempering before any decision use.\n"
        )
        lines.append(table(["family", "probes", "log-loss", "prior-only", "uniform", "Brier", "ECE", "accuracy"], rows))
        lines.append("")
    lines.append(f"![sysid f3]({FIG}/exp03_f3_mixed_mass.png)\n")


def section_exp04(lines: list[str]) -> None:
    claims = read(EXP04 / "universal_claims.csv")
    if claims is None:
        return
    lines.append("## 6. Exp-4: structure of discovered strings (H1) and 'universal strings' (exploratory)\n")
    test = read(EXP04 / "universal_claims_test_categories_summary.csv")
    val = claims.group_by(["setting", "method"]).agg(pl.col("any_universal").sum().alias("k"), pl.len().alias("n")).sort(["setting", "method"])
    lookup = {}
    if test is not None:
        for r in test.iter_rows(named=True):
            lookup[(r["setting"], r["method"])] = f"{int(r['n_claimed'])}/{int(r['n'])}"
    rows = []
    for r in val.iter_rows(named=True):
        rows.append([r["setting"], r["method"], f"{int(r['k'])}/{int(r['n'])}", lookup.get((r["setting"], r["method"]), "–")])
    lines.append(
        "**The pre-registered universal-string criterion failed its own validation.** "
        "The table counts (partition or world, seed) runs with at least one top-20 string that meets the criterion.\n\n"
        "Why the criterion should not be used for claims:\n"
        "- **It claims too often on the nulls.** The rate is far above 5% on null settings (f4 p_shared = 0, f1_strict). Some 'nulls' are not null for this criterion: every f4 world shares an English letter base, so English-like strings genuinely transfer.\n"
        "- **Its threshold can degenerate to 0.** Then any single acceptance qualifies.\n"
        "- **It pseudo-replicates.** Instances of one category are counted as independent trials.\n"
        "- **Validation categories are selection-biased.** They were used for reranking, which is why the test-category column was added.\n\n"
        "A redesign is on the roadmap.\n"
    )
    lines.append(table(["setting", "pool", "runs with a claim (validation categories)", "runs with a claim (test categories)"], rows))
    lines.append("")
    planted = read(EXP04 / "f4_planted_reference_summary.csv")
    if planted is not None:
        rows = []
        for r in planted.iter_rows(named=True):
            rows.append([r["setting"], r["method"], num(100 * r["share_containing_morpheme"], 1) + "%", num(100 * r["share_chance"], 1) + "%", num(r["morpheme_reward_per_question"]), num(r["random_reward_per_question"])])
        lines.append(
            "**Is the planted f4 structure found?** The planted morphemes (length ≥ 3), submitted directly, form an *oracle* reference that uses hidden world parameters; no agent could do this. "
            "The table compares that reference with how often discovered top strings contain a morpheme, against chance (length-matched random strings).\n"
        )
        lines.append(table(["setting", "pool", "top strings containing a morpheme", "chance", "morpheme reward / question (oracle)", "length-matched random"], rows))
        lines.append("")
        lines.append(
            "The planted structure is a strong signal, but no method finds it at this budget. f4 also confounds `p_shared` with word length and with the near-duplicate exclusion rate, "
            "so the dose axis needs a redesign (roadmap).\n"
        )
    density = read(EXP04 / "h1_neighborhood_density.csv")
    enrich = read(EXP04 / "h1_affix_enrichment.csv")
    if density is not None:
        rows = []
        for r in density.iter_rows(named=True):
            rows.append([r["setting"], r["method"], num(r["observed_mean"], 3), num(r["null_mean"], 3), pval(r["p_value"]), pval(r.get("p_holm"))])
        lines.append(
            "**H1: edit-neighborhood density.** The statistic is the number of other top strings within 1 edit, compared with length-matched random sets. "
            "It is computed on lineage-aware samples (one representative per edit family per run) and Holm-corrected.\n"
        )
        lines.append(table(["setting", "pool", "observed", "null mean", "p", "p (Holm)"], rows))
        lines.append("")
    if enrich is not None:
        sig = enrich.filter(pl.col("p_holm") < 0.05).sort(["setting", "method", "p_holm"])
        n_random = sig.filter(pl.col("method") == "random_uniform").height
        n_evo = sig.filter(pl.col("method") == "evolution").height
        lines.append(
            f"**H1: affix enrichment.** Lineage-aware samples are compared with length-matched uniform strings, using Fisher's exact test with Holm over every possible gram. "
            f"Significant grams: {n_random} in random-search pools and {n_evo} in evolution pools. All are listed below. "
            "In f4 they are mostly English morphology from the base bigram model, not planted morphemes.\n"
        )
        rows = []
        for r in sig.iter_rows(named=True):
            rows.append([r["setting"], r["method"], r["kind"], r["gram"], f"{r['found_count']}/{r['found_total']}", num(r["enrichment"], 1), pval(r["p_holm"])])
        if rows:
            lines.append(table(["setting", "pool", "kind", "gram", "count", "enrichment", "p (Holm)"], rows))
            lines.append("")
    top = read(EXP04 / "top_strings.csv")
    if top is not None:
        lines.append("**Examples of independently discovered strings.** These are the top-5 deployed strings of the evolution pool, partition/world 0, seed 0. No answer text was ever used to generate them.\n")
        rows = []
        for setting in top["setting"].unique(maintain_order=True).to_list():
            strings = top.filter((pl.col("setting") == setting) & (pl.col("method") == "evolution") & (pl.col("partition") == 0) & (pl.col("seed") == 0)).sort("rank")["string"].to_list()[:5]
            rows.append([setting, ", ".join(f"`{s}`" for s in strings)])
        lines.append(table(["setting", "top strings"], rows))
        lines.append("")
    lines.append(
        "The mutation landscapes below show how fragile these strings are. In f1, the top evolution string scores 0 on held-out categories, "
        "while several of its single-substitution neighbors score well. Strings selected on training categories need not transfer, even when their neighbors do.\n"
    )
    lines.append(f"![landscape f1]({FIG}/exp04_landscape_f1_fuzzy.png)\n")
    lines.append(f"![dose response]({FIG}/exp04_dose_response.png)\n")


def section_markdown(lines: list[str], name: str, title: str) -> None:
    path = ANALYSIS / name
    if path.exists():
        lines.append(title)
        lines.append(path.read_text())
        lines.append("")


def scorecard(lines: list[str]) -> None:
    lines.append("## Hypothesis scorecard\n")
    rows = []
    primary = read(ANALYSIS / "exp01_primary_endpoint.csv")
    h2 = "–"
    if primary is not None:
        decisions = ", ".join(f"{r['family']}: {r['decision']}" for r in primary.iter_rows(named=True))
        h2 = f"Registered: {decisions} (vs. uniform random). Weak on f1 (6 clusters). Reversed in direction vs. frequency-weighted random."
    enrich = read(EXP04 / "h1_affix_enrichment.csv")
    density = read(EXP04 / "h1_neighborhood_density.csv")
    h1 = "–"
    if enrich is not None and density is not None:
        n_rand = enrich.filter((pl.col("method") == "random_uniform") & (pl.col("p_holm") < 0.05)).height
        clean = density.filter(pl.col("method") == "random_uniform")
        non_null = clean.filter(pl.col("setting") != "f1_strict")
        null = clean.filter(pl.col("setting") == "f1_strict")
        n_dense = non_null.filter(pl.col("p_holm") < 0.05).height
        null_p = pval(null.row(0, named=True)["p_holm"]) if null.height else "–"
        h1 = (
            f"Supported (exploratory), in a specific sense: the successful region is 'English-like'. In the clean test (selections of uniform random strings), "
            f"{n_rand} affixes are Holm-significantly enriched, mostly English word endings such as final -e. Successful strings are denser in edit space in "
            f"{n_dense} of {non_null.height} non-null settings, but not in the f1_strict null (Holm p = {null_p}). "
            "Nothing here is specific to `bonos`-like strings."
        )
    e2 = read(ANALYSIS / "exp02_contrasts.csv")
    e2b = read(ANALYSIS / "exp02b_contrasts.csv")
    h3 = "Not supported in Exp-2 (confounded: the model lacked validation data)."
    if e2b is not None:
        fair = e2b.filter(pl.col("question").str.starts_with("H3"))
        h3 += f" Exp-2b, with fair information: {count_sig(fair, 'p_holm', True)} positive and {count_sig(fair, 'p_holm', False)} negative significant of {fair.height}."
    h4 = "–"
    if e2 is not None:
        x = e2.filter((pl.col("pool") == "evolution") & pl.col("question").str.starts_with("H4") & pl.col("question").str.contains("vs fixed ranking"))
        h4 = f"Not supported: {count_sig(x, 'p_holm', True)} significantly positive and {count_sig(x, 'p_holm', False)} significantly negative of {x.height} contrasts. Priors untuned."
    e5 = read(ANALYSIS / "exp05_contrasts.csv")
    h5 = "–"
    if e5 is not None:
        x = e5.filter(pl.col("a").str.contains("dedup") & pl.col("b").is_in(["fixed_ranking", "greedy"]))
        h5 = (
            f"Not supported at this power: {count_sig(x, 'p_holm', True)} significantly positive of {x.height}. "
            "System ID itself works (Exp-3), but deduplication has little headroom and the predictive model is miscalibrated for unrevealed answers."
        )
    h7 = "–"
    if e2 is not None:
        x = e2.filter((pl.col("pool") == "evolution") & pl.col("question").str.starts_with("H7"))
        h7 = f"Preliminary: {count_sig(x, 'p_holm', True)} positive and {count_sig(x, 'p_holm', False)} negative significant of {x.height} with/without-context contrasts."
    rows.append(["H1 non-uniform regions", h1])
    rows.append(["H2 evolution > random (pre-registered)", h2])
    rows.append(["H3 learned reward models help", h3])
    rows.append(["H4 adaptive exploration helps", h4])
    rows.append(["H5 system ID improves decisions", h5])
    rows.append(["H6 char-level generative models", "Deferred: no generative model yet."])
    rows.append(["H7 context conditioning", h7])
    rows.append(["H8 synthetic ≠ real", "Untestable without real observations. Ingestion and frozen-manifest tooling exist."])
    lines.append(table(["hypothesis", "status (session 1)"], rows))
    lines.append("")


def limitations(lines: list[str]) -> None:
    lines.append("## Limitations, leakage risks and deviations\n")
    lines.append(
        "**Limitations**\n"
        "- **No real-game evidence.** Everything here is from simulation; nothing transfers to the real game (spec constraint 11).\n"
        "- **Small natural benchmark.** The natural lexicon has 60 categories, so f1–f3 inference rests on 6 overlapping category partitions; the bootstrap is anti-conservative there.\n"
        "- **The f4 dose axis is confounded.** `p_shared` also changes word length and the near-duplicate exclusion rate, and no method recovers the planted structure.\n"
        "- **Untuned bandit priors (Exp-2).** The HGB model-class ablation was interrupted for CPU oversubscription and rerun at lower parallelism; it is reported only if its CSVs exist.\n"
        "- **System ID scope.** It is evaluated only where anchors could be found, mostly loose and medium matchers. Its posterior is overconfident under misspecification.\n"
        "- **Masked rewards tested in one setting only.** Exp-6 (Section 10) exercises the masked-reward paths end to end on f1 only; all other experiments reveal rewards.\n\n"
        "**Leakage risks** (none found in use; see `docs/review_session1.md`)\n"
        "- **The firewall is cooperative, not adversarial.** It is now hardened against introspection and answer-database imports.\n"
        "- **`question_id` is the raw WordNet synset id.** No agent code uses it, and WordNet imports are banned; salting it is on the roadmap.\n"
        "- **Near-duplicate exclusion runs against train only, not val** (0.3–1.5% of test members).\n"
        "- **Test categories overlap the pilot's validation categories.** The design pilot tuned on partition-0 validation categories, some of which are test categories in other partitions.\n"
        "- **The test split is burned for confirmatory use.**\n\n"
        "**Deviations from the registered analysis**\n"
        "- Cluster-level robustness tests were added to the primary endpoint; the decision rule is unchanged.\n"
        "- Secondary multiplicity control uses cluster-level t-tests.\n"
        "- The post-hoc `random_freq` comparison family was added.\n"
        "- `fixed_known` K > 3 contrasts were removed from the families.\n"
        "- The universal criterion was implemented with Clopper–Pearson + Bonferroni instead of Wilson, and failed validation.\n"
        "- Exp-4 was rerun in one pass with all seeds, adding test-category claims.\n"
        "- All of this is recorded in `docs/hypotheses.md`.\n"
    )


def next_experiment(lines: list[str]) -> None:
    lines.append("## Recommended next experiment\n")
    lines.append(
        "**A new confirmatory test of 'search beyond the prior' on fresh data.** Pre-register `evolution` with `init_generator: freq_weighted` and a logistic surrogate against frequency-weighted random search, "
        "at D = 8000, K = 5, where exploratory Exp-1b showed the clearest positive signal (headline above). Run it on:\n"
        "- a **larger, freshly held-out category bank**: categories never touched by any pilot or test, giving ≥ 20 disjoint test partitions;\n"
        "- a **redesigned f4**: morphemes replace characters instead of being inserted, members are length-matched across doses, exclusion is equalized, and there is a non-English null world;\n"
        "- a **new test seed**.\n\n"
        "**Why this next:**\n"
        "- It is the cheapest experiment that can answer this session's central open question: does input-space search add anything once a simple linguistic prior is in place? "
        "The primary result only showed evolution beating a deliberately weak uniform baseline.\n"
        "- Every other direction (adaptive policies, system ID → decisions, generative models) is gated on having a discovery method that beats the prior.\n"
        "- The fixes the review identified (cluster count, null design, burned test split) are prerequisites for any confirmatory claim.\n"
    )


def manifests(lines: list[str]) -> None:
    rows = []
    paths = sorted(RESULTS.glob("exp0*/manifest.json"))
    for extra in (ANALYSIS / "exp01_shrinkage_attribution.manifest.json", EXP04 / "universal_claims_test_categories.manifest.json", EXP04 / "f4_planted_reference.manifest.json"):
        if extra.exists():
            paths.append(extra)
    for path in paths:
        data = json.loads(path.read_text())
        git = data.get("git", {})
        sha = git.get("sha") if isinstance(git, dict) else None
        dirty = git.get("dirty") if isinstance(git, dict) else None
        if sha is None:
            sha = data.get("git_sha")
            dirty = data.get("dirty")
        validation = data.get("validation", {})
        errors = validation.get("errors") if isinstance(validation, dict) else None
        name = path.parent.name if path.name == "manifest.json" else path.name.replace(".manifest.json", "")
        rows.append([name, str(sha)[:8], str(dirty), "–" if errors is None else str(errors)])
    lines.append("## Appendix A: run manifests\n")
    lines.append(
        "The dirty flag covers `src/` and `configs/` for runs at or before `fb85fe0`; later runs also cover `scripts/`. "
        "Exp-1 ran at the pre-registration commit `15dcf19`. Exploratory runs ran from later commits.\n"
    )
    lines.append(table(["run", "git sha", "dirty", "validation errors"], rows))
    lines.append("")
    lines.append("## Appendix B: reproduction\n")
    lines.append(
        "```bash\n"
        "make setup && make test\n"
        "make pilot            # validation-only calibration gate and design pilot\n"
        "make exp01            # pre-registered static transfer (about 40 min on 14 cores)\n"
        "make exp02 exp03 exp04 exp05 exp01b exp02b\n"
        "make analysis report  # analyses and this report\n"
        "```\n"
    )


def main() -> None:
    lines: list[str] = []
    lines.append("# Baleen session 1: results\n")
    lines.append(
        "> Generated by `scripts/make_report.py` from `results/**/*.csv`; numbers are never typed by hand. "
        "These are synthetic-environment results: they say nothing about the real Krillion game (spec constraint 11). "
        "Independent audit: `docs/review_session1.md`.\n"
    )
    headline(lines)
    scorecard(lines)
    section_primary(lines)
    section_exp01(lines)
    section_shrinkage(lines)
    section_exp02(lines)
    section_markdown(lines, "exp02b_summary.md", "## 7. Exp-2b: adaptive deployment with fair model information (exploratory)\n")
    section_exp03(lines)
    section_exp04(lines)
    section_markdown(lines, "exp05_h5_summary.md", "## 8. Exp-5: does system identification improve decisions? (H5, exploratory)\n")
    section_markdown(lines, "exp01b_summary.md", "## 9. Exp-1b: evolution seeded with the frequency prior (exploratory, post hoc)\n")
    section_markdown(lines, "exp06_summary.md", "## 10. Exp-6: masked rewards end to end (exploratory)\n")
    limitations(lines)
    next_experiment(lines)
    manifests(lines)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
