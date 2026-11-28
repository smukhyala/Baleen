# Independent review of session 1 (Agent E)

- **Date:** 2026-11-27
- **Code reviewed:** HEAD `15dcf19`, plus the uncommitted working tree (`scripts/analyze_exp01.py` modified; six scripts untracked).
- **Results reviewed:** `results/exp01_*`, `results/exp02_*` (`exp02_f1_fuzzy_nocontext` was still running and was not reviewed), `results/exp03_sysid`, `results/exp04_structure`, `results/analysis/*.csv`, `results/pilot/*.csv`, and the draft `docs/results/session1.md`.
- **How:**
  - read every module under `src/baleen/`, the scripts, configs, tests and git history;
  - ran `pytest tests/test_firewall.py tests/test_taint.py tests/test_determinism.py` (20 passed);
  - recomputed key numbers with scratch scripts, which are listed in the appendix.
  - Nothing under `results/` was written.

Each finding below is marked **[verified]**, meaning I recomputed or demonstrated it, or **[suspected]**, meaning it is inferred from code or design and was not demonstrated.

---

## Summary verdict

The engineering protections work as designed, and I found no leakage of answer text or hidden state into candidate generation:
- the metered access layer;
- the static and dynamic firewall tests;
- train-only model fitting;
- category-disjoint splits;
- matched environments and equal query budgets.

The pre-registration is genuine:
- the endpoint was committed 9 s before the first test-split run, from a clean tree;
- the config hashes match;
- the baseline was not changed between the draft and the final registration.

The pre-registered decision procedure was executed as written, and I reproduce its numbers. I found **no critical defects.**

The problem is interpretation. The draft report is a set of tables with almost no caveats, and several of the numbers it presents would mislead a reader:

1. **H2 is "supported" only against uniform random search.**
   - Frequency-weighted random search is also a random search, and it beats evolution in all 8 settings at the registered D and K.
   - On f1, the 6 category partitions are overlapping and few. A cluster-level test gives p = 0.022 for H2, not ≤ 0.001, and a sign test is not significant.
2. **f4 does not show discovery of latent structure.**
   - The planted morphemes are a strong, transferable signal: about 9× the reward of random strings.
   - No discovered pool contains them.
   - `p_shared` is confounded with word length and with the near-duplicate exclusion rate.
3. **The universal-string criterion fails its own null controls.**
   - 40–50% of p_shared = 0 worlds produce a "universal" string.
   - On f1_strict the threshold is 0.
   - It treats instances of the same category as independent trials.
4. **The §3 "winner's curse vs. category shift" decomposition is mislabeled.**
   - The drop it calls category shift is mostly category-level selection bias.
5. **Post-hoc normal-approximation p-values over 1,078 contrasts with 6 clusters are anti-conservative.**
   - With the bootstrap p-values, nothing survives Holm.
6. **The Exp-2 comparisons for H3 and H4, not yet in the report, are unfair as designed.**
   - The model arms are denied the validation data that `fixed_ranking` uses.
   - The bandit priors were never tuned.
7. **Exp-4 and the report cannot be reproduced from git.**
   - The scripts that produced them are untracked.
   - The Makefile experiment targets point to config files that do not exist.

---

## Findings

Severity: **critical** = invalidates a headline result; **major** = a conclusion or claim must change, or reproducibility is broken; **minor** = should be fixed; **note** = verified OK or informational.

| ID | Sev. | Area | Finding | Evidence | Recommended fix |
|---|---|---|---|---|---|
| M1 | major | Statistics (H2, f1–f3) | **f1–f3 inference rests on 6 overlapping top-level clusters**, and the bootstrap is anti-conservative with so few. **[verified]**<br>• The 60-category WordNet lexicon gives 9 test categories per partition, 35 distinct across the 6 partitions, with 18.5% mean pairwise overlap. Every category is a train category in about 70% of partitions.<br>• All 5 natural families share the same splits (same label "base" and root seed).<br>• For the f1 primary endpoint, the reported bootstrap p is ≤ 0.001 (at its floor). A partition-level t-test gives p = 0.022, with CI [0.11, 0.90] against the bootstrap's [0.21, 0.79].<br>• Sign test: 5 of 6 partitions favor evolution, p = 0.22. Wilcoxon p = 0.0625. Partition 1 has Δ = −0.03.<br>• Holm on the t-test p-values still gives "supported" (0.022 < 0.05), but the evidence is much weaker than the report states. | `results/exp01_f1_fuzzy/splits.json`; scratch `primary.py`, `boot_check.py`. Per-partition Δ: 0.24, −0.03, 0.72, 1.04, 0.42, 0.64. | Report cluster-level t or sign-flip permutation p-values alongside the bootstrap. Say in §1 that f1 has only 6 dependent clusters. For future confirmatory work, use a larger category bank and disjoint categories per partition. |
| M2 | major | Statistics (secondary) | **The post-hoc `p_holm_normal` manufactures significance.**<br>• The SE is taken from the percentile CI and a normal approximation is applied with 6 clusters, which is anti-conservative.<br>• Example: f1 `evolution − random_freq` has `p_normal` = 8.8e-7 and Holm 0.00058. A partition-level t-test gives 0.0067, which is about 1 after Holm × 1,078.<br>• Bootstrap-based Holm leaves **0 of 1,078** contrasts significant (561 sit at the 0.001 floor).<br>• The `random_freq` baseline was added after seeing Exp-1, which doubled the family. This is stated only in a code comment.<br>• The report says "see Deviations", but no Deviations section exists. **[verified]** | `scripts/analyze_exp01.py:43,60-68` (uncommitted diff); `results/analysis/exp01_secondary_contrasts.csv`; `scripts/make_report.py:143`. | Use cluster-level t tests (df = clusters − 1) or a cluster sign-flip permutation, or 1e5 resamples with a cluster-level test. Add a Deviations section listing: `random_freq` added post hoc, `p_normal` added post hoc, and CP+Bonferroni used in place of Wilson (M5). |
| M3 | major | Fair comparison, claims (H2) | **H2 "supported" holds only against `random_uniform`.**<br>• At D = 2000 and K = 5, `random_freq` beats evolution in all 8 settings. In f4 the cluster t-test gives p < 1e-6 in every variant; in f1, 0 of 6 partitions favor evolution.<br>• Evolution starts and immigrates from the uniform generator, while `random_freq` and `ngram_cem` start from the English letter prior. So comparisons of evolution with those two confound the prior with the search method.<br>• The H2 effect depends on the budget: f1 Δ is −0.25 at D = 500, +0.51 at 2000 and +1.26 at 8000.<br>• At D = 8000, `evolution_surrogate` beats `random_freq` in f3_mixed and in f4 at p = 0 and p = 0.4. The report omits this and shows exploratory contrasts only at D = 2000. **[verified]** | `generators/evolutionary.py:131`; `generators/discovery.py:136`; `exp01_secondary_contrasts.csv` (D, K sweep). | In §1, next to the decision, state: "supported vs. uniform random only; contradicted in direction vs. frequency-weighted random". Show the D curve. Treat the planned `evolution_freqinit` as exploratory on burned test data (see M10). |
| M4 | major | Benchmark validity (f4) | **f4 does not show discovery of transferable latent structure, and its dose axis is confounded.** **[verified]**<br>(a) The planted structure is a strong signal. Planted morphemes of length ≥ 3, submitted as strings, earn **2.15** reward per test question at p = 0.4, against **0.24** for length-matched uniform strings (0.86 vs 0.36 at p = 0).<br>(b) Yet **0 of 200** evolution top-20 strings at p = 0.4 contain a planted morpheme of length ≥ 3. The rate for morphemes of any length is 11%, against 8.5% at p = 0, which is chance level.<br>(c) Scores do not rise with `p_shared`: `random_freq` 6.21 / 6.54 / 5.96; evolution 4.78 / 4.85 / 4.75.<br>(d) Inserting morphemes lengthens members (mean 7.45 → 8.50 characters) and lowers the near-duplicate exclusion rate (mean 168 → 104 dropped test members per world, about 25% → 16%). So `p_shared` changes difficulty for reasons other than shared structure.<br>(e) Evolution's advantage over uniform at D = 8000 is identical at p = 0 (+1.51) and p = 0.4 (+1.50).<br>(f) The f4 base bigram is English. Its letter distribution has KL 0.043 to the Lewand table that `freq_weighted` uses, against 0.053 for the natural lexicon. So f4 gives `freq_weighted` the same built-in advantage as the natural families, and p = 0 is not a null for "English-likeness". | `environments/synthetic.py:5-18,138-143`; scratch `morph.py`, `morph_signal.py`; `exp01_f4_latent/manifest.json` (dropped counts). | State in the report that no method recovers the planted structure. Add a row for an oracle "planted-morpheme string" reference. Redesign the dose: replace instead of insert, length-match members across `p_shared`, equalize exclusion. Consider a non-English base model for a true null. |
| M5 | major | Universal-string criterion (H1, Exp-4) | **The criterion is not valid as implemented and fails its pre-registered nulls.** **[verified]**<br>(a) False-claim rate on the nulls:<br>  - validation categories: f4 p = 0 gives **5 of 10** (evolution) and 4 of 10 (uniform); f1_strict gives 1 of 6;<br>  - test categories: f1_strict gives 1 of 6; f4 p = 0 gives 1 of 10.<br>(b) Detection *falls* as `p_shared` rises: evolution 0.5 / 0.3 / 0.3; uniform 0.4 / 0.3 / 0.1.<br>(c) The threshold degenerates. In f1_strict the 95th percentile of the reference rates is 0.0, so any string with k ≥ 1 qualifies (`roj` 9/45; `monc` 4/45). The same happens in f1_fuzzy (`rototip` 4/45 against threshold 0).<br>(d) n = 45 is 5 instances × 9 categories, so instances of one category are counted as independent trials. The effective n is about 9 (6 in f4). The docstring's claim of FWER control at α is therefore false.<br>(e) The reference is uniform random strings, so an upper tail of "universal" strings exists by construction in any English-like lexicon.<br>(f) Clopper–Pearson with Bonferroni was used instead of the registered Wilson bound. | `analysis/structure.py:443-503`; `results/exp04_structure/universal_claim_details*.csv`, `dose_response.csv`. | Report the criterion as having failed its null controls, and do not use it for claims. Redesign: count per category (k out of the number of categories), use an English-like or frequency-matched reference, require ≤ 5% false claims on the null worlds before use, and add a Deviations entry. |
| M6 | major | Winner's curse, interpretation (§3) | **The shrinkage decomposition is mislabeled.** **[verified]**<br>• `rerank_val` scores the top 5 on *all* validation contexts, but reranking used only **8 of 45** (f1) or 8 of 30 (f4). So "selection-biased" describes mostly unselected data, and rerank_val ≈ fresh_val does not show that the instance-level curse is absent.<br>• The fresh_val → test_no_exclusion drop is labeled "category shift", but it is mostly *category-level* selection bias. Unselected uniform strings show no val→test shift in f1 (0.061 val, 0.074 test_noexc), while selected strings fall 0.58 → 0.30 (evolution) and 0.99 → 0.66 (`random_freq`).<br>• The diagnostic uses only discovery seed 0, which is evolution's worst f1 seed (1.07 against a 5-seed mean of 1.87). | `generators/loop.py:328`; `scripts/diagnose_shrinkage.py:86`; scratch `baseline_difficulty.py`; `exp01_f1_fuzzy/episodes.csv` by seed. | Restrict rerank_val to the 8 rerank contexts. Rename the second step "category-level selection (+ heterogeneity)". Add an unselected-string control row and use all seeds. |
| M7 | major | Fair comparison (Exp-2: H3, H4) | **The H3 and H4 contrasts are confounded by an information asymmetry and by untuned priors.** **[verified code; numbers from `summary.csv`]**<br>• The reward model is fit on train discovery evaluations only.<br>• When a model exists, posterior policies *replace* the empirical prior, which is based on validation means, with model predictions.<br>• `fixed_ranking` follows the validation-reranked pool order.<br>• So "model vs. empirical" is confounded with "has validation data vs. does not". The model is also scoring strings that were selected on its own training data.<br>• Bandit hyperparameters (`noise_std = 3`, `per_arm_tau = 2`, prior floor 0.5) were never tuned. Thompson sampling performs at about random-pool level (f1, evolution pool, K = 5: Thompson 0.84, random_pool 0.71, fixed 1.85), which is consistent with over-dispersed priors. | `evaluation/runner.py:380-417`; `policies/posterior.py:258,289-307`; `results/exp02_*_main/summary.csv`. | Fit models on train plus rerank evaluations, or combine the model with the validation prior. Add an arm with a train-only fixed ranking. Tune the policy priors on validation pilots. Keep all of Exp-2 labeled exploratory. |
| M8 | major | Reproducibility | **The results cannot be regenerated from git with the documented commands.** **[verified]**<br>• Makefile `exp01`, `exp02`, `exp03` and `exp05` point to `configs/exp01_static.yaml`, `exp02_adaptive.yaml`, `exp03_sysid.yaml` and `exp05_h5.yaml`, none of which exist. Exp-3 is actually a script.<br>• These scripts are untracked: `run_structure_analysis.py` (Exp-4), `universal_on_test.py`, `diagnose_shrinkage.py`, `analyze_exp02.py`, `analyze_exp03.py`, `make_report.py`. `analyze_exp01.py` is modified.<br>• The dirty check covers only `src/` and `configs/`, so the "dirty: False" in the Exp-3 and Exp-4 manifests says nothing about the scripts.<br>• Exp-4 crashed in `finish()`. Its claims and top strings come from that first run; the H1 files come from a later `--h1-only` rerun of a modified script. | `Makefile`; `git status`; `evaluation/runner.py:1143`; `results/logs/exp04.log`. | Commit the scripts. Extend the dirty check to `scripts/`. Fix the Makefile. Rerun Exp-4 in one pass. Write manifests for `universal_on_test` and `diagnose_shrinkage`. |
| M9 | major | System identification (Exp-3) | **The analyzed environments are selected, and the posterior is confidently wrong under misspecification.** **[verified]**<br>• Only environments where 4 anchors were found are analyzed. Strict-threshold environments analyzed: **1 of 11** (f3_mixed), **1 of 9** (f4), **0 of 9** (f3_misspec). `prefix_weighted`: 0 of 4. Every loose environment was analyzed.<br>• Under misspecification, held-out log-loss is 1.75–1.82, worse than a uniform 3-class predictor (ln 3 = 1.10), with ECE 0.31–0.36.<br>• f3_mixed and f4 draw the true matcher from H54 itself, so recovery there is well specified by construction.<br>• Collision is identified near chance (0.64–0.73 against 0.5). | `scripts/run_sysid.py:125`; scratch `sysid_selection.py`; `results/analysis/exp03_heldout_metrics.csv`. | Report that Exp-3 conclusions apply to loose and medium matchers only. Add uniform and prior-only predictor baselines. Add misfit detection or tempering before any H5 use. |
| M10 | major | Pre-registration integrity (future) | **The test split is being reused for development.**<br>• The same test environments serve the confirmatory Exp-1, the exploratory Exp-2/3/4 and the diagnostics.<br>• `make_report.py` already has slots for Exp-1b (`evolution_freqinit`, designed after seeing `random_freq` win) and Exp-5 on the same seeds.<br>• Test *categories* are fixed by `root_seed`, which the pilots also used. In f1, 8 of the 45 test-category slots in partitions 1–5 are partition-0 validation categories that the design pilot tuned on. **[verified]** | `scripts/make_report.py:257-258`; scratch overlap check. | Declare `test_seed` 31415926 and its categories burned for confirmatory use. The next confirmatory test needs a new test seed **and** unseen categories, registered beforehand. |
| m1 | minor | Firewall | **The static AST rules can be bypassed by introspection.** **[verified by demonstration; no current code does this]**<br>• Not caught: `getattr(h, '_Episode' + 'Handle__env')`, `gc.get_referents(handle)` (returns the `Environment`), `dict(feedback)` / `model_dump()` / iteration (expose `answer_text`), `import wn` / `wordfreq`, and reading `data/lexicons`.<br>• `question_id` is the raw OEWN synset id (e.g. `oewn-13603216-n`). With the installed `wn` package, that id gives the full answer universe.<br>• The taint test keeps answer *length*. It uses only `FakeEnvironment` with small configs, and does not cover the HGB or no-context models or the posterior policies without a model. | `tests/test_firewall.py:60-93`; scratch `firewall_gaps.py`; `environments/families.py:227`; grep of agent code found no such uses. | Add AST rules banning `gc`, `inspect`, `__dict__`, non-literal `getattr`, and `model_dump` / `dict()` of `Feedback` in agent code. Forbid `wn`, `wordfreq` and lexicon access in generators, policies and models. Salt question ids. Randomize length in the taint test. |
| m2 | minor | Splits | Near-duplicate exclusion is applied only against train, not val. 0.3–1.5% of test members lie within 1 edit of a validation member and are kept (e.g. f1 partition 4: 24 of 1,772), which leaves a small val→test channel through reranking. **[verified]** | `data/splits.py:178`; scratch `valdup.py`. | Use `against=("train", "val")`. |
| m3 | minor | Tuning provenance | The design pilot tuned on partition-0 validation categories, which appear as test categories in other f1/f3 partitions (see M10). The dev smoke run on retired seeds touched test-split categories, and its observations motivated the diversity rule. This is disclosed. Impact is low. | `scripts/pilot.py:73-87`; `docs/experiment_log.md`. | Disclose the category overlap in the experiment log. |
| m4 | minor | Baselines | **`fixed_known` cannot get an equal budget.**<br>• It has 3 strings, all within 1 edit of each other. The `K_effective` column reports 5 or 20 although only 3 are submitted.<br>• Its K ≥ 5 contrasts sit inside the Holm family, where they are trivially significant.<br>• Not mentioned in the report: at **K = 1**, `fixed_known` is the *best* method in f1_fuzzy (0.72), f1_strict (0.07), f3_mixed (0.98) and f3_misspec (0.69), and ties the best in f4. **[verified]** | `evaluation/runner.py` (`K_effective`); `exp01_*/summary.csv`. | Report `K_effective = min(K, pool)`. Exclude `fixed_known` from equal-budget contrasts at K > 3. Discuss the K = 1 result. |
| m5 | minor | Report generation | **Several report tables are incomplete or mislabeled.**<br>• The affix table prints 15 of 23 significant grams; all 8 omitted rows are f4_p04 (`head(15)`), and the truncation is not stated.<br>• The 14 density tests are uncorrected; one p is at the 1/1001 floor.<br>• The dose-response CI is labeled "Wilson-ish" but is a Wald interval.<br>• Exp-4 uses discovery seed 0 only. | `make_report.py:319`; `run_structure_analysis.py:239`. | Print all rows or state the truncation. Apply Holm. Use Wilson intervals. Use all seeds. |
| m6 | minor | H1 enrichment | The Fisher tests on evolution pools ignore lineage, since siblings share affixes. In f4 the enriched grams (`en`, `ed`, `ied`, `ng`, `e`) are English morphology from the base bigram, and the null world f4_p0 has as many significant grams (6) as p = 0.4 (8). They are not planted structure. **[verified]** | `exp04_structure/h1_affix_enrichment.csv`. | Use a lineage-aware null, such as one string per edit family, and compare against the null world. |
| m7 | minor | Exp-3 scoring | Equivalence classes are built from each strategy's *own* final known answers, so the target differs by strategy (`n_classes` differs in 1 of 15 f3_mixed and 7 of 22 f4 environments). The effect is small. The bootstrap has only 3 top-level clusters, but environment-level tests agree (f3_mixed eig − random p = 0.0005; f4 p = 0.003), so the EIG conclusion is robust. | `identification/experiment.py:49`; `scripts/run_sysid.py:157`; `exp03_sysid/trials.csv`. | Define classes from the union of known answers across strategies. |
| m8 | minor | Ablation labeling | `evolution_nodiv` turns off crowding but still deploys with `pool_diversity_radius = 1`, so it does not remove diversity. | `configs/exp01_*.yaml`; `runner.py:871`. | Rename it `evolution_nocrowding`, or add a radius-0 arm. |
| m9 | minor | Masked rewards | All experiments reveal rewards always, so the masked-reward (`None` ≠ 0) code paths are exercised only by unit tests. | `FeedbackPolicy` default; family params `{}`. | Add one Exp-1 variant with `reward_reveal: random`. |
| m10 | minor | Bootstrap | The same bootstrap seed is used for every contrast, so Monte Carlo errors are correlated across contrasts. I checked the near-identical f4 p = 0 and p = 0.4 surrogate rows (−0.314 and −0.312): they are a real coincidence (leaf correlation 0.10), not a bug. | `analyze_exp01.py:59`; scratch `coinc.py`. | Key the seed by contrast. |
| n1 | note | Pre-registration | **Verified:**<br>• Commit `15dcf19` is at 22:44:26Z; `exp01_f1_fuzzy` started at 22:44:35Z with `dirty: false`.<br>• All 6 Exp-1 config hashes match `docs/hypotheses.md`.<br>• The draft (`6bfa24c`) already named `random_uniform`.<br>• The test seed appears in commits `2c37f03` and `3bca108`, 11 minutes earlier. No artifact shows a test run before registration, but that cannot be proven. | manifests; `git log -S31415926`. | — |
| n2 | note | Bootstrap correctness | **Verified:** my independent two-stage bootstrap reproduces the primary CIs (f1 [0.22, 0.79]; f4 [0.46, 1.12]). The implementation in `stats.py` is correct as a two-stage percentile bootstrap. | scratch `boot_check.py`. | — |
| n3 | note | Budgets and matching | **Verified:**<br>• Every querying method spends exactly D, with rerank budgets of 96, 400 and 1,024.<br>• Discovery RNGs are not keyed by method.<br>• Environment fingerprints match across methods and across the Exp-1 and Exp-2 configs (210 environments).<br>• The seed-0 evolution pool is identical in Exp-1 and Exp-2. | `discovery.csv`; `environments.csv`. | — |
| n4 | note | Determinism | **Verified:**<br>• `test_determinism.py` passes.<br>• `diagnose_shrinkage` re-derives the seed-0 pools and reproduces Exp-1's `test_mean_raw` exactly (0.214568).<br>• The determinism test itself covers only the smoke config (f1, static). | — | Extend the test to f4 and to the adaptive regime with an ensemble model. |

---

## Checklist verdicts

### 1. Constraint 1 and the answer firewall
**Verdict: holds for the current code. The guard is cooperative, not adversarial.**

Verified:
- No generator, policy, model, analysis or matching module reads `answer_text`, hidden accessors, truth modules or the known strings. The static scan passes, and the dynamic taint test passes for 8 discovery specs and 6 policies.
- `Evaluation` has no answer field by construction.
- `_resolve` is used only in `core/`, `environments/`, `evaluation/` and the evaluator scripts.
- The runner passes no truth to agent code. `discovery_answers` feeds only `novel_answer_score` (`runner.py:877,895`, `metrics.py`).
- `fixed_known` appears only in `generators/fixed_baseline.py`. It is blocked by name and by origin (`discovery.py:37`; `loop.py:375-379`), and seeds no discovery.
- The only other mention of `bonos` is a CV-pattern example in a docstring (`models/features.py:13`). That shows the reward model's CV features were inspired by the known string, but they do not seed it.

Suspected or latent channels: see m1. None is used today.
- introspection on `Feedback` or `EpisodeHandle`;
- the synset id carried in `question_id`;
- unguarded imports of `wn` / `wordfreq`;
- the taint test preserving answer length.

The answer-text-aware EIG probe selection in `identification/` is allowed for system identification, but it would become an indirect channel if H5 feeds it into candidate choice.

### 2. Hidden-state isolation
**Verdict: holds against non-adversarial code.**
- `EpisodeHandle` and `DiscoveryAccess` keep the environment in name-mangled slots. The static test bans the mangled prefixes.
- Policies never receive a handle (`runner.py` `_drive_question`).
- `gc.get_referents(handle)` does return the environment (demonstrated), so add the AST bans from m1.

### 3. Splits and leakage
**Verdict: sound within a partition, with caveats.**
- Category split: in the natural lexicon every category is its own connected component (the lexicon is built that way). Test members within 1 edit of a train member are excluded before subsampling, and rewards are recomputed after exclusion. **[verified]**
- Exclusion against validation is missing (m2).
- Test instances come from the `test_seed` branch (`runner.py:177`). **[verified]** But test *categories* and f4 *worlds* come from `root_seed`, which the pilots shared (m3, M10).
- Training data: the reward model fit is restricted to train discovery evaluations, with a `LeakageError` guard (`runner.py:380-390`). The surrogate fits on session (train) evaluations. Policies never refit the model. **[verified]**
- Discovery is restricted to train and rerank to val (`core/access.py:356-361`). **[verified]**
- The leakage validator reported 0 issues.

### 4. Pre-registration integrity
**Verdict: intact for Exp-1, with disclosure gaps.**
- Timing, hashes and the clean tree are verified (n1).
- No test results were used for tuning before registration. The pilots used validation categories or train environments only. The dev smoke run used retired seeds and is disclosed.
- After registration, the analysis changed in ways that are not disclosed in the report: the `random_freq` baseline, `p_normal`, and the Clopper–Pearson criterion (M2, M5).
- Test data reuse needs a reset (M10).

### 5. Fair comparisons
**Verdict: budgets and seeds are fair. Information parity has gaps.**
- Equal D and matched environments: verified (n3).
- Exp-1: evolution's uniform initialization, against the English prior of `random_freq` and `ngram_cem`, confounds prior with search (M3). `fixed_known` cannot use K > 3 (m4).
- Exp-2: the model arms lack validation data, the policy priors are untuned, and Thompson sampling is near random (M7).

### 6. Statistics
- The cluster bootstrap code is correct (n2). The unit of replication is correct in form: leaves are (partition, environment), averaged over questions and seeds. But it is weak for f1–f3: 6 dependent clusters, and 30 test environments per partition that all share the same 9 categories (and, in f1, the same matcher) (M1).
- For the floor of the bootstrap p-value, and for the post-hoc normal-approximation Holm, see M2.
- Recomputed values:
  - f1 primary: t-test p = 0.022, sign test p = 0.22;
  - f4 primary: t-test p = 1e-5, 24 of 30 worlds positive, which is robust;
  - Exp-3 EIG contrasts: robust at environment level.

### 7. Benchmark validity and circularity
- f4 plants morphemes and tilts them toward high reward, but no method finds them, and the dose is confounded (M4). So the results are not circular, but f4 currently does not test what it is meant to test.
- f4 at p_shared = 0 is a valid null for "planted morpheme" claims. It is **not** a null for the universal-string criterion, which detects English-likeness (M5).
- f1_strict behaves as a null for H2: evolution − uniform ≈ 0 at every (D, K) except D = 8000, K = 20. It is not a null for universal claims, because its threshold is 0.
- Frequency-weighted search does have a by-construction advantage in f4, with an English base bigram and morphemes sampled from the English unigram. The same advantage exists in the natural families, so it is not specific to f4 (M4f).

### 8. Winner's curse and selection bias
- Pools: validation reranking reduces the train→test optimism, but category-level selection on validation categories remains, and §3 mislabels it (M6).
- The universal-string test on validation categories is selection-biased. This was acknowledged, and the test-category rerun is the right fix.
- Exp-4 H1 compares selected strings against uniform strings, which is intended, but lineage inflates the evolution results (m6).

### 9. System identification (Exp-3)
- Ground truth is used only on the evaluator side, in `scripts/run_sysid.py` through `_resolve` and `_hidden_spec`. `identification/` never touches hidden accessors. Probes perturb the agent's own inputs. **[verified]**
- Equivalence merging is reasonable but strategy-dependent (m7).
- The misspecified case is reported, but its overconfidence is not interpreted (M9).
- The 4-anchor selection excludes almost all strict matchers (M9).

### 10. Claims check
See the next section.

### 11. Reproducibility
- Seeds and manifests are correct for runner-based experiments.
- The dirty flag misses `scripts/`, the Makefile targets are broken, and the scripts are untracked (M8).
- Determinism is verified in practice (n4).

### 12. Engineering defects
- No budget off-by-one: the train/rerank split, the final partial generation and the rerank count all check out.
- Deduplication by canonical id is correct: alias hits are credited 0.
- Masked rewards are never imputed, but those paths were never exercised in an experiment (m9).
- Prefix evaluation is valid in the static regime, because the submission list is fixed, and the adaptive regime runs each K separately.
- The diversity reorder is applied identically to every method (`runner.py:871`, and in the diagnose and Exp-4 scripts).
- `K_effective` is misreported for `fixed_known` (m4), and the `nodiv` label is misleading (m8).

---

## Claims in `docs/results/session1.md` that need changes

1. **§1 decision table.** Keep the pre-registered decision, and add next to it:
   - (a) the f1 cluster-level t-test p = 0.022, the sign test 5 of 6 (p = 0.22), and the note that there are only 6 overlapping clusters;
   - (b) "supported vs. uniform random only; `random_freq` beats evolution in all 8 settings at this D and K";
   - (c) the D dependence (negative at D = 500).
2. **§1, "p = 0.001 means 'at most 0.001'".** This is wrong. It means the bootstrap could not resolve the value, and with 6 clusters the bootstrap p is not calibrated. Reword the sentence.
3. **§2 exploratory table.**
   - Label `random_freq` as a baseline added after seeing the results.
   - Replace `p_holm_normal` with a cluster-level test, or state that no contrast survives Holm on the bootstrap p-values.
   - Add the missing Deviations section.
   - Add D = 8000, where `evolution_surrogate` exceeds `random_freq` in f3_mixed and in f4 at p = 0 and p = 0.4.
4. **§2, `fixed_known` note.** Add that it is the best method at K = 1 in 4 of 8 settings and ties in f4. Report `K_effective`.
5. **§3 title and labels.**
   - "rerank_val" is mostly unselected contexts (8 of 45 were used).
   - "category shift" should read "category-level selection bias". Unselected strings show no val/test gap in f1.
   - Seed 0 only, and it is evolution's worst f1 seed.
   - State that the exclusion lowers test reward by about 37% for unselected strings in f4 at p = 0.4.
6. **§4 (Exp-2) is missing,** although the appendix lists Exp-2 manifests and `nocontext` is still running. When it is added, include the caveats in M7.
7. **§5.**
   - Add the anchor selection effect: strict matchers analyzed 1/11, 1/9 and 0/9; `prefix_weighted` 0/4.
   - Add that the f3_mixed and f4 truths come from H54.
   - Add that the misspecified posterior's log-loss is worse than a uniform predictor.
   - Add that collision is identified near chance.
   - Add that there are 3 top-level clusters, with environment-level tests agreeing.
8. **§6 universal-claim table.**
   - State the false-claim rates on the nulls (f4 p = 0: 50% / 40% on val; f1_strict 1/6) and that detection does not increase with `p_shared`. Conclude that the criterion failed validation.
   - Disclose the Wilson → CP+Bonferroni deviation, the degenerate threshold of 0, and the 45 = 5 × 9 pseudo-replication.
9. **§6 H1 tables.**
   - Print all 23 significant grams or state the truncation; the missing rows are f4_p04.
   - Note that the f4 grams are English morphology, that the null world has just as many, and that no planted morpheme appears.
   - Correct the density tests for multiplicity.
10. **§6, "Examples of independently discovered strings".**
    - "No answer text was ever used" is supported.
    - Add that the f4 strings contain no planted morpheme, while planted-morpheme strings would score about 9× random.
11. **Appendix.**
    - The "dirty: False" for exp03 and exp04 does not cover `scripts/`. `run_structure_analysis.py` is untracked, and Exp-4 was completed in two runs.
    - Add rows for `universal_on_test` and `diagnose_shrinkage`, which have no manifest.

---

## Appendix: scratch scripts used

Directory: `/private/tmp/claude-501/-Users-sanjay-projects-ProjOTW-Baleen/13017fdc-b840-4d82-8b3c-d0e93593fce6/scratchpad/review/`

| Script | What it does |
|---|---|
| `primary.py` | Cluster-level tests of the primary and f4 contrasts |
| `boot_check.py` | Independent two-stage bootstrap |
| `coinc.py` | Checks the identical surrogate rows across f4 variants |
| `valdup.py` | Counts test members near validation members |
| `baseline_difficulty.py` | Train/val/test difficulty measured with unselected strings |
| `morph.py` | Planted morphemes in the top strings |
| `morph_signal.py` | Reward of planted-morpheme strings |
| `sysid_selection.py` | Exp-3 anchor selection by matcher |
| `firewall_gaps.py` | Demonstrates the static firewall's blind spots |

---

## Follow-up verification (round 2)

- **Date:** 2026-11-27
- **Code reviewed:** HEAD moved during the review, from `b0a69f5` to `b248239` (Exp-6 masked rewards and an adaptive determinism test were added). I verified code at `b248239`. The audited report, `docs/results/session1.md`, was last generated at `b0a69f5` and **has not been regenerated since** (see R2-N4).
- **How:**
  - read every diff from `15dcf19` to HEAD;
  - recomputed report numbers from the CSVs;
  - re-ran these tests, all passing:
    - `tests/test_firewall.py`, `tests/test_taint.py`, `tests/test_determinism.py` (both configs);
    - `tests/test_registered_primary.py`, `tests/evaluation/test_registered_hashes.py`, `tests/evaluation/test_stats.py`;
  - wrote new scratch checks: `h1_unigram_null.py` and `firewall_gaps2.py`, in the same scratchpad directory as round 1.
- Nothing under `results/` was written.

### Verdict

Most fixes are real and correct:
- The cluster-level tests are implemented correctly. They reproduce my round-1 values: f1 t p = 0.022 and sign-flip p = 0.0625; f4 t p = 1.3e-5.
- The primary endpoint still uses the registered seed and rule, and a test pins it.
- The registered config hashes still reproduce.
- Exp-3 now uses one union-based equivalence class per environment, the same for all strategies.
- The shrinkage diagnostic now restricts reranking to the actual rerank contexts and adds an unselected control.
- Exp-4 is a single pass over all seeds.
- Cross-config reproduction holds: Exp-1b vs Exp-1 has 0 mismatches. I added the same check for Exp-2b `fixed_ranking` vs Exp-2: 0 of 24,840 rows mismatch.

The rewritten report fixes the original overstatements about H2, f4 and the universal criterion. However, it introduces new overstatements in exactly the places you flagged:
- **H1:** its evidence does not survive a letter-frequency-matched null, and the "lineage-aware" control is a no-op.
- **Exp-1b:** the headline is a cherry-picked K = 5 result that reverses at K = 20, and the uniform-initialized surrogate shows the same effect.
- **Recommended next experiment:** it inherits these weaknesses.

### Status of the original findings

| ID | Verdict | Evidence |
|---|---|---|
| M1 | **Resolved**, with residual wording | `stats.cluster_level_test` gives the t-test (df = k − 1) and an exact sign-flip test. §1 shows the bootstrap decision next to cluster-t p 0.022, sign-flip 0.0625, and 5/6 clusters positive. *Residual:* the docstring and the report call the t-test "calibrated" for "6 overlapping partitions", but it also assumes independent clusters. Partitions that share categories make it optimistic too (R2-N12). |
| M2 | **Resolved** | Two Holm families. Registered: 526 contrasts, 0 survive on bootstrap p, 125 on cluster-t. Post hoc: 456 contrasts, 147 survive on cluster-t. These counts match `exp01_secondary_contrasts.csv`. A Deviations list exists and is mirrored in `docs/hypotheses.md`. The sign-flip floor of 2/64 is stated. |
| M3 | **Resolved** | §1 adds a scope table: Δ at each budget D and vs `random_freq`; I checked these against the CSV. A reading line states "only against uniform … only at D ≥ 2000". |
| M4 | **Partially resolved** (redesign deferred) | `f4_planted_reference.py` adds an oracle row: 2.04 vs 0.27 per question at p = 0.4, consistent with my 2.15 vs 0.24. Containment of morphemes in top strings is 0%. The confound is stated. The redesign is on the roadmap. The "chance" containment rate rests on one random draw per string (0 or 1 hit in 600), so it is very imprecise. |
| M5 | **Acknowledged, deferred** | The report says the criterion failed validation and gives reasons. The redesign is on the roadmap. The dose-response figure for the failed criterion is still shown without a caption. |
| M6 | **Resolved**, with minor residual | `rerank_contexts` = the unique (env, question) pairs of the rerank evaluations. The unselected control and all seeds are used, and the §3 table matches the CSV. *Residual:* `fresh_val` covers all 9 validation categories, not only those in the 8 rerank contexts, so step 1→2 also contains some category-level effect. In f4 the control *does* show an intrinsic val→test gap (0.355 → 0.248) that the text does not mention; the headline's "no category gap" claim is correctly limited to f1. |
| M7 | **Partially resolved** | Exp-2b fits the model on train + rerank data, and its `fixed_ranking` reproduces Exp-2 exactly (my check). Still missing: tuned bandit priors and a train-only ranking arm (roadmap). Thompson's significant negatives remain prior artifacts (R2-N10, R2-N11). |
| M8 | **Mostly resolved** | **Done:**<br>• Makefile targets exist.<br>• The scripts are committed.<br>• The dirty check covers `scripts/` since `65f1f19`.<br>• The Exp-4 manifest says `single_pass: true` at `789714a`.<br>• Script manifests were added.<br>• Code drift between the three Exp-5 runs (`b970acb`, `d32a47d`, `853c2f4`) is result-neutral; I checked the diffs.<br>**Residual:**<br>• the report is stale vs HEAD (R2-N4);<br>• analysis CSVs are not byte-stable (R2-N5);<br>• Appendix A has the wrong commit for the dirty-check change, Appendix B overstates reproducibility, and there is no `exp06` target (R2-N15). |
| M9 | **Resolved** | Selection-by-threshold table: strict matchers analyzed 0/9, 1/11, 1/9, which matches `trials.csv`. The misspecification overconfidence is stated against the ln 3 baseline. The "prior-only" baseline is tautological (R2-N13). |
| M10 | **Resolved** | `docs/hypotheses.md` declares the split burned. Every later experiment is labeled exploratory. |
| m1 | **Partially resolved** | **Now caught:** `gc`, `inspect`, `ctypes`, `wn`, `nltk`, `__dict__`, `vars()`, computed `getattr`, and literal lexicon paths.<br>**Still not caught** (`firewall_gaps2.py`):<br>• `dict(feedback)`, `feedback.model_dump()` and iteration over `Feedback`, which expose `answer_text` (this was my original example);<br>• `object.__getattribute__(h, '_EpisodeHandle' + '__env')`;<br>• `__import__('gc')`, `importlib.import_module`, `sys.modules['gc']`;<br>• computed lexicon paths;<br>• wordfreq reached indirectly through `baleen.matching.frequency` from generators.<br>No current code uses these (grep). The taint test now randomizes answer length. |
| m2 | Acknowledged, deferred | Listed under Leakage risks and in the roadmap. |
| m3 | Acknowledged | Listed under Leakage risks. |
| m4 | **Resolved** | `K_effective` now includes the pool size. `fixed_known` contrasts at K > 3 are excluded. The K = 1 result is discussed. The Exp-1 CSVs, run at `15dcf19`, still carry the old `K_effective`; the report does not use the column. |
| m5 | **Resolved** | All 81 significant grams are printed. Density tests are Holm-corrected. Wilson intervals are used. All seeds are used. |
| m6 | **Unresolved** | The lineage-aware step (`run_structure_analysis.py:222-229`) removes **nothing**: `found_total` is exactly 600 = 30 runs × 20 strings in all 14 cells. The deployed top 20 have already passed the radius-1 diversity reorder, so no edit-1 neighbors remain inside a run. Shared ancestry at edit distance ≥ 2 (e.g. the f3 `ata…` strings) is untouched, and duplicates across runs are still counted (e.g. f1 evolution has 595 unique strings of 600). |
| m7 | **Resolved** | Union-based classes: `n_classes` is identical across strategies in every environment. The contrasts did not change, because no true class split. |
| m8 | **Resolved** | The §2 text calls `evolution_nodiv` a crowding ablation. |
| m9 | **Resolved in code and results** | Exp-6 exists with 0 validation errors. It is not yet in the rendered report (R2-N4). |
| m10 | **Resolved** | Per-contrast seeds are used, and the primary endpoint keeps seed 20261127 (pinned by a test). |

### New problems in the rewritten report and code

| ID | Sev. | Problem | Evidence | Fix |
|---|---|---|---|---|
| R2-N1 | **major** | **The H1 scorecard overstates.** It says "16 affixes Holm-significantly enriched, mostly English word endings such as final -e" and "denser in edit space in 6 of 6 non-null settings".<br>• Against a null that matches the found strings' own *letter frequencies* (length-matched, i.i.d. letters), random-search pools show **0** significant grams in 5 of 6 non-null settings. The sixth (f4_p0) has 1 gram, `ny`, which is not an English ending.<br>• Edit-space density survives in only **4 of 6** (f2 and the three f4 settings), not in f1_fuzzy or f3_mixed.<br>• So the clean test supports *letter-frequency* non-uniformity, plus extra clustering in f2 and f4. It does not support "English word endings". The "lineage-aware" label is vacuous (m6). **[verified]** | scratch `h1_unigram_null.py`; `h1_affix_enrichment.csv` (`found_total` 600 everywhere) | Reword to: "non-uniform at the letter-frequency level (English-like unigrams). Beyond unigram frequencies, edit-space clustering only in f2/f4; no affix effect survives a frequency-matched null." Add the frequency-matched null to Exp-4, and a real lineage control (one string per evolution lineage, or per edit-distance-2 family). |
| R2-N2 | **major** | **The Exp-1b headline "Search beyond the prior is possible at larger budgets" is cherry-picked, and the sentence is hardcoded.**<br>• The shown arm, D and K were picked post hoc from 96 contrasts on the burned split.<br>• Only **1 of the 4** shown contrasts survives Holm: f4 p_shared = 0, the "null" world for planted structure. f1 is 0.69 [−0.28, 2.11]; f3 has Holm 0.396.<br>• **At K = 20 the same surrogate arms are significantly *worse* than `random_freq`.** f4 p = 0.4: `evolution_surrogate` −4.36 (D = 2000, Holm 1.5e-11) and −1.91 (D = 8000, Holm 0.008). f4 p = 0: `freqinit_surrogate` −1.71 (D = 2000, Holm 0.02).<br>• **The frequency prior is not what produces the D = 8000, K = 5 gain:** uniform-initialized `evolution_surrogate` does as well (f4 p = 0: +1.04, Holm 0.0005; f3: +0.76). **[verified]** | `results/analysis/exp01b_contrasts.csv`; `make_report.py:165-174` | State: "exploratory, K = 5 only; one of four settings significant; reverses at K = 20; prior and surrogate not separated." Show K = 1 and K = 20 in §9. |
| R2-N3 | **major** | **The "Recommended next experiment" is drawn from the burned exploratory data.**<br>Using it to generate a hypothesis for a fresh, pre-registered test is legitimate practice, and the fresh category bank and new test seed are right. But the design inherits R2-N2:<br>(a) the arm's own evidence is one significant setting out of four;<br>(b) "beyond the prior" cannot be attributed without a 2×2 factorial (initial population × surrogate), since uniform init + surrogate shows the same effect;<br>(c) the K = 20 reversal means K must be pre-specified and list breadth (K = 20) registered as a co-primary or a guard;<br>(d) the effect was the best of 96 contrasts, so the power analysis must assume a shrunken effect, not the observed +0.5 to +1.25;<br>(e) no primary family is named. The natural family f1 is the most relevant, and its CI includes 0;<br>(f) "≥ 20 disjoint test partitions" needs ≥ 180 fresh test categories, while the current builder caps at 60 disjoint categories. No feasible plan is stated;<br>(g) "a deliberately weak uniform baseline" misdescribes the pre-registration: uniform was the like-for-like baseline for evolution's uniform initialization;<br>(h) "every other direction is gated on…" is opinion; Exp-3 system ID is not gated on discovery. | `make_report.py:618-634`; `docs/roadmap.md` §2 | Rewrite the recommendation as a 2×2 factorial with pre-specified K (5 primary, 20 guard), a named primary family, a power analysis assuming a shrunken effect, and a category-bank feasibility step. |
| R2-N4 | minor | **The report is stale vs HEAD `b248239`.**<br>• It still says "Masked rewards untested in experiments", but Exp-6 exists (`make_report.py` now renders §10 and new limitations text).<br>• `exp01b`, `exp02b` and `exp05_contrasts.csv` were regenerated after the report (differences of about 1e-16). | `git diff b0a69f5 HEAD` | Regenerate the report at a clean HEAD and record that SHA in it. |
| R2-N5 | minor | **The analysis outputs are not byte-deterministic.**<br>• Re-running `analyze_exploratory.py` changed `p_cluster_t` in the last digits (e.g. 0.22454717365743854 → 0.2245471736574385), caused by Polars' parallel group-by summation.<br>• Rounding to 12 decimals fixes only `summary.csv`, and rounding can still flip at a boundary. | `git diff b0a69f5 HEAD -- results/analysis/exp01b_contrasts.csv` | Make the aggregation deterministic: sort, then reduce with numpy, or set `POLARS_MAX_THREADS=1` in the analysis scripts. Don't paper over it with rounding. |
| R2-N6 | minor | Headline 2 calls `random_freq` "random strings … **no search**". In fact it evaluates 400 strings on train and reranks the top 50 on validation; it is random search with selection. | `generators/discovery.py:42-76` | Say "no mutation or adaptive proposal". |
| R2-N7 | minor | **The "strict-matcher null control behaves" bullet is a floor effect.** Even `no_discovery` (zero queries) is within 0.03, so the control has almost no power. "Every method" silently leaves out `fixed_known` (+0.06). At D = 8000, K = 20 the gaps reach 0.24. | `exp01_secondary_contrasts.csv` (f1_strict) | Reword: "f1_strict has near-zero signal; no method separates from uniform, including no-discovery; low power." |
| R2-N8 | minor | **f4 p_shared = 0 is labeled inconsistently.** It counts as "non-null" in headline 2 and the H1 scorecard, but as a "null setting" in §6 and in the pre-registration. | report §6 vs headline / scorecard | Define both kinds of null once: a null for planted structure vs a null for English-likeness. |
| R2-N9 | minor | **The H5 wording under- and over-states in places.**<br>• "Barely changed decisions": dedup did what it was built to do. It removed almost all duplicate submissions, which were 0.5–3.8% of `fixed_ranking`'s submissions and 1.2–5.4% of greedy's. Gains are bounded by that small headroom.<br>• In the well-specified f3 and f4 at K ≥ 10, dedup − greedy is consistently positive (0.21–0.50, bootstrap CIs excluding 0) but does not survive Holm over 63 contrasts.<br>• "The predictive model is miscalibrated for unrevealed answers" is hardcoded prose with no supporting table.<br>• "System ID itself works" needs "well-specified, loose/medium matchers".<br>• Exp-5 has **no misspecified family** (f3_misspec), which is where an overconfident posterior (M9) would cause wrong skips. That is H5's main risk, and it is untested. | `exp05_*/episodes.csv` (my duplicate-rate computation); `make_report.py:573` | Add a duplicate-rate / headroom table, a duplicate-probability calibration table (or drop the claim), and an f3_misspec arm. |
| R2-N10 | minor | The H4 headline counts "2 significantly negative" without saying both are Thompson sampling in f4 (K = 3 and K = 5), whose negatives are a symptom of the untuned priors (`per_arm_tau = 2`). The scorecard's "Not supported" should read "Inconclusive (confounded)". | `exp02_contrasts.csv` | Reword. |
| R2-N11 | minor | §7 (Exp-2b) is titled "fair model information", but its H4 rows still use the untuned priors; Thompson is −1.93 at f4 K = 20, Holm 0.0008. | report §7 | Restate the remaining confound in §7. |
| R2-N12 | minor | "Calibrated" overstates. Of the cluster-t Holm survivors, 60 are in natural families (22 registered, 38 post hoc). They rest on both normality and *independence* of 6 partitions that share categories, and the sign-flip test cannot confirm any of them. | `stats.py` docstring; §2 multiplicity paragraph | Say "approximately calibrated only if clusters were independent; natural-family significance is optimistic". |
| R2-N13 | minor | The Exp-3 "prior-only" column equals the 0-probe row by construction, so it is not an independent baseline. | §5 held-out table | Add a base-rate (majority-class) predictor. |
| R2-N14 | minor | **Presentation problems.**<br>• Section order is 1, 2, 3, 4, 7, 5, 6, 8, 9.<br>• The Exp-2 contrast table lists the HGB rows as "– [–, –]", and they are inside the 390-test Holm family. All Holm values will change when HGB finishes.<br>• §2 and `exp02_*/summary.csv` give different CIs for the same means (different bootstrap seeds). | report | Renumber. Exclude the pending rows from Holm until they exist. Cite one CSV. |
| R2-N15 | minor | **The appendices are inaccurate.**<br>• Appendix A says the dirty flag covers `scripts/` only for runs after `fb85fe0`; it was extended in `65f1f19`.<br>• Appendix B implies `make exp01` reproduces Exp-1. At HEAD, `episodes.csv` differs (the `K_effective` column for `fixed_known` rows) and summaries are rounded, so byte reproduction needs `git checkout 15dcf19`.<br>• There is no `exp06` target. | `git log -S'"configs", "scripts"'`; `runner.py` | Fix the text and add the target. |
| R2-N16 | note | **New answer-informed channel (sanctioned, but not documented).**<br>• `policies/sysid.py` passes whole `Feedback` objects into `identification.HypothesisPosterior`, whose `duplicate_probability` uses the revealed answer text to choose which pool string to submit.<br>• This does not violate constraint 1: nothing is generated from answer text, and submissions are pool strings or diagnostic probes of the agent's own accepted input (unit-tested).<br>• It is excluded from the taint test by design. But `CLAUDE.md` and `docs/architecture.md` still describe answer text as reaching only identification, data and evaluation, with every non-sysid method taint-invariant. | `policies/sysid.py:53,224-246`; `tests/test_taint.py` | Document `sysid_dedup` as the one answer-informed policy. Add a property test that submissions ⊆ pool ∪ probes(anchor) for every K and family. |
| R2-N17 | minor | "Hardened against introspection" (report) and "agent code cannot use it, because WordNet imports are banned" (roadmap) overstate a cooperative guard with known bypasses (m1). The roadmap's claim that `random_freq` is the strongest method "in every non-null setting" holds only at D = 2000, K = 5. The roadmap still lists the masked-reward run as debt, though Exp-6 now exists. | `docs/roadmap.md`; report Leakage risks | Reword. |

### Specific scrutiny requested

1. **Headline bullets and scorecard.**
   - **Supported and adequately caveated:** H2 (bullet 1, scorecard), the `random_freq` reversal (bullet 2, apart from the "no search" wording), selection bias (bullet 4), system-ID speed with its scope limits (bullet 6), and the planted-f4 failure (bullet 9). I checked all of their numbers against the CSVs.
   - **Need changes:**
     - bullet 3, the null control (R2-N7);
     - bullet 5, H4 (R2-N10);
     - bullet 7, H5 (R2-N9);
     - bullet 8, Exp-1b (R2-N2, major);
     - scorecard H1 (R2-N1, major), H4 (R2-N10), and H5's hardcoded calibration claim (R2-N9).
2. **The "Recommended next experiment".** Choosing it from burned exploratory data is acceptable *as hypothesis generation for a fresh, pre-registered test*, and the report does route it that way. But the selected effect is weak: one setting of four, K-specific, and not attributable to the frequency prior. The design as written would probably test the wrong factor at the wrong K, with an inflated effect-size assumption (R2-N3).
3. **H1 "Supported (exploratory)".** Not justified as worded. `h1_affix_enrichment.csv` and `h1_neighborhood_density.csv` measure non-uniformity against *uniform* letters. Once letter frequencies are matched, the clean-test affix enrichment disappears and density survives in 4 of 6 settings. Supportable wording: "supported at the letter-frequency level; weak evidence beyond unigrams (f2/f4 clustering only)."
4. **Exp-2b and Exp-5.**
   - Both are correctly labeled exploratory, and both pair runs across configs correctly (verified exactly for Exp-2b `fixed_ranking`).
   - Exp-2b fixes the information asymmetry but not the priors (R2-N11). Its H3 conclusion ("0 of 9", point estimates −0.14 to +0.05) is fair as "no detectable gain".
   - Exp-5's design is fair: equal K, and probes cost budget. But it omits the misspecified family where H5 could fail. Its headroom claim is true but not shown, and its calibration claim is unsupported (R2-N9).
