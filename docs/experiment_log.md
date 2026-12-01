# Experiment log

Chronological, append-only. Each entry names the config, the git SHA and dirty flag from the
run's `manifest.json`, and where the outputs live. Numbers quoted here are copied from the
run's CSVs, never typed from memory.

## 2026-11-27: Session 1

- Scaffolded the package (native arm64 Python 3.12.13 venv) and froze the core contracts at commit `8d9df72`.
- Integrated Agents B, C and D (commits `f9d56f9`, `1344a18`, `d9697dd`). The dynamic taint check passed for all 8 discovery specs and 6 policies; it was run through a scratch harness because `identification.probes` was still pending.
- **Development smoke run (pipeline debugging only).**
  - Setup: `f1_fuzzy`, 6/3/6 envs, D = 2000, `root_seed = 1`, `test_seed = 1001`. Output went to the scratchpad and was not committed.
  - Purpose: checking that the runner, validation and outputs work end to end. It ran in about 2 s with 0 validation errors.
  - Because it touched test-split categories, **`test_seed = 1001` and `root_seed = 1` are retired**. Pre-registered runs use fresh seeds, and all tuning from here on uses train/val environments only.
  - Qualitative observation that motivated a design check: at K = 20 the evolution pool contained near-duplicate strings that map to the same answers, which score 0 as repeats.
- **Calibration gate (TRAIN envs only).**
  - Script: `scripts/pilot.py calibration`, with `root_seed = 20261127`, 2 partitions × 10 train envs, 2000 random queries per env.
  - Output: `results/pilot/calibration_summary.csv`.
  - Acceptance rate of uniform random a–z strings of length 3–8:

    | Family | Acceptance |
    |---|---|
    | f1_fuzzy | 2.1% |
    | f2_aliases | 9.7% |
    | f3_mixed | 4.6% |
    | f3_misspec | 4.3% |
    | f4, p_shared = 0 / 0.15 / 0.4 | 9.7% / 9.0% / 7.9% |
    | f1_strict (null) | 0.15% |

  - Every family is inside its target band (1–15%, f1_strict < 1%), so **no difficulty parameters were changed.**
- **Design pilot (fresh validation-category instances never used for reranking).**
  - Script: `scripts/pilot.py design`, with D = 2000, 8 discovery seeds, 16 pilot-eval envs, on f1_fuzzy, f2_aliases, f3_mixed and f4 (p = 0.4).
  - Output: `results/pilot/design_D2000_summary.csv`.
  - Decisions, made on validation only:
    1. **Evolution configuration.** The planned default (pop = 64, offspring = 64) was the weakest evolution variant in every setting. With m = 4 it re-queries all elites every generation, so D = 2000 allows only about 3 offspring generations. The pre-registered evolution is `pop = 16, offspring = 32, immigrants = 0.25`: the best or near-best evolution variant on average across the four settings at K = 5.
    2. **Pool deployment order.** Every method uses `pool_diversity_radius = 1`: keep the pool order, but defer strings within 1 edit of an earlier pick. It helped evolution at K = 5 and was neutral for random search and n-gram CEM. Radius 2 hurt at K = 20.
  - At K = 5 the pilot shows no clear winner between evolution and random search, and n-gram CEM was often best. The primary H2 test is therefore genuinely open.
- **Pre-registration** committed at `15dcf19` (14:44:26 PST). It fixes the primary endpoint, the configs and their hashes, and the fresh test seed 31415926.
- **Exp-1 (static transfer, confirmatory):** `make exp01`, 6 configs, 14:44–15:23 PST.
  - Every manifest shows `dirty=false` at `15dcf19`, with 0 validation errors and 0 duplicate observation ids.
  - Primary endpoint: H2 is **supported** in both families under the registered rule.
  - Frequency-weighted random search (`random_freq`) is the best method in every non-null setting. See `docs/results/session1.md` §1–2.
- **Exp-2 (adaptive, exploratory):** 9 of 12 configs ran 15:24–16:06.
  - The three HGB-ensemble configs were **stopped at 16:26**. With 12 workers × 4 OpenMP threads plus concurrent runs, load average reached about 80 on 14 cores.
  - The partial `exp02_f1_fuzzy_hgb` directory was overwritten, and the HGB configs were rerun with `--workers 4` from a later commit.
- **Exp-3 (system ID):** ran 15:31 at `15dcf19`.
  - **Rerun at 16:31** from `fb85fe0` after review fixes: equivalence classes now come from the union of revealed answers across strategies, and every environment records its true matcher.
  - The rerun supersedes the first run, which was overwritten in place. Conclusions are unchanged.
- **Exp-4 (structure):**
  - The first run crashed in its H1 stage and was completed with `--h1-only` (review M8).
  - **Rerun in a single pass with all discovery seeds** from `fb85fe0`, with Wilson intervals, Holm on the density tests, lineage-aware enrichment, test-category claims, and the f4 planted-structure reference.
- **Independent review (Agent E)** at 16:05: `docs/review_session1.md`. No critical defects and no leakage found; ten major findings on interpretation and reproducibility.
  - Fixes: commits `f0f504b`, `65f1f19`, `fb85fe0`, `789714a` and `7e19f28`.
  - Deferred, with reasons, to the roadmap: question-id salting, val-side near-duplicate exclusion, and a universal-criterion redesign.
- **Exploratory, post hoc:**
  - Exp-5 (H5, sysid dedup), Exp-1b (frequency-seeded evolution) and Exp-2b (model fit on train + val) ran from integration commits `b970acb`/`d32a47d` with 6 workers.
  - **All use the now-burned test split.**
- **HGB adaptive arm (Exp-2) abandoned at 16:58.** At 4 workers only 4 of 36 f1 units finished in 25 minutes (each unit makes about 18k HGB ensemble predictions). It is replaced by **Exp-2c**, an offline reward-model comparison (`scripts/model_comparison.py`, `results/exp02c_models/`, at commit `8baf477`). The partial `results/exp02_f1_fuzzy_hgb/` directory is incomplete and is not used or committed.
- **`exp05_f4_latent` rerun clean** at `853c2f4`. The original run's manifest showed `dirty=True` from an additive, uncommitted `stats.py` edit made in its worktree.
  - `episodes.csv` and `discovery.csv` were byte-identical between the two runs; `summary.csv` differed only in the last ulp.
  - The original is kept as `exp05_f4_latent_superseded_dirtyflag/`.
  - This led to rounding in the runner's summaries, and later to order-independent aggregation in `stats.py`. All 23 analysis CSVs are now byte-identical across reruns (`fa626a1`).
- **Exp-6 (masked rewards, review m9)** ran at `4d30028`: 0 validation errors, so masked rewards were never imputed.
- **Independent review round 2** is appended to `docs/review_session1.md`. Fixes:
  - H1 re-analyzed against a frequency-matched null with a real lineage control (`scripts/h1_frequency_null.py`).
  - Report wording corrected (Exp-1b, f1_strict, H4, H5, Exp-2b).
  - Firewall closed against `importlib`, `__import__`, `__getattribute__`, Feedback serialization and indirect `wordfreq` access.
  - `sysid_dedup` documented as the one answer-informed policy.
- **Final state:** 941 tests pass; ruff is clean.
- **Post-session (17:30–18:15).**
  - Benchmark v2 built (Agent A3).
  - Bandit priors tuned on validation (Agent C2).
  - Runner gained pooled splits and `seed_scope`.
  - Dev-only v2 pilot (`configs/pilot_v2_f3.yaml`, pilot seeds 777001/777002, clean at `c173927`): 84 units, 0 validation errors.
  - DRAFT v2 pre-registration written. It is **not registered**, and no confirmatory run was made.
- **Post-session (18:15–18:45): v2 design revision, dev pool only.**
  - **Six f3 pilot replicates** (`scripts/pilot_v2.py`; `configs/pilot_v2/{random,size_matched}_r{0,1,2}.yaml`; clean at `ec87925`; 0 validation errors).
    - They show the first pilot's +0.56 was an optimistic draw: the replicate means are +0.23 and +0.22.
    - `size_matched` pseudo-pools match the confirmatory pool's member counts (mean 22.1 vs 22.2), using counts only.
  - **Secondary pilots** (`configs/pilot_v2_secondary/`; clean at `be37a8c`/`b4dc203`):
    - f1_fuzzy v2: 3 replicates.
    - Redesigned f4: the dose lowers scores; not usable for confirmatory work.
  - **Variance decomposition** (`size_matched_r0_wide`; clean at `c08b5c5`):
    - It reproduces r0 exactly: 7,680 rows, 0 mismatches.
    - The variance is discovery-seed noise, and the draft was redesigned to 38 × 6 with 16 seeds.
  - **Pre-registered analysis code:** `baleen.evaluation.confirmatory` plus `scripts/analyze_confirm_v2.py`, tested, and committed before any confirmatory data exists. Unrunnable config templates are in `docs/preregistration_v2_configs/`.
  - **Ops incident:** killing a run with `pkill` on its parent left 6 orphaned spawn workers running, and load reached about 139. They were killed, and the rehearsal restarted with BLAS/OpenMP thread caps. Only 1 thread per worker was ever active, so the caps are a precaution. **Lesson: kill the whole process tree.**
  - **Agents:**
    - C3: H4 with a validation prior.
    - B4: universal-criterion v2 power.
    - Both are running on dev data only.
- **Post-session (18:45–19:10).**
  - **16-seed dress rehearsal** (dev only; clean at `1ea7097`) through the pre-registered analysis code. Between-cluster SD is 0.177, against a predicted 0.163–0.191.
  - **Thread-invariance check** (scratch): smoke_adaptive and a surrogate-evolution mini pilot are byte-identical, across episodes, summary and discovery logs, with and without BLAS/OpenMP thread caps.
  - **B4** universal-criterion power: the clean-commit rerun reproduces every CSV byte for byte (`8bd9c57`). The criterion needs a bigram reference; B4 is implementing it.
  - **f4 diagnostic:** planted morphemes are un-English (session-1 options −2.94 vs −2.63 nats per transition; −2.95 vs −2.64 after the dev-only refit of review E2 3.2). The session-1 report limitations were updated accordingly. A4 is building f4 v3 with bigram-sampled morphemes.
  - **Full suite at `8bd9c57`:** 1,019 tests pass, ruff is clean (clean worktree).
- **Post-session (19:10–19:40).**
  - **B4 bigram reference** (`5021f06`): nulls pass at C = 80, but detection collapses. The clean rerun is byte-identical, and so is the committed v2 power study rerun on the new code.
  - **C3 H4 with a validation prior** (`d741986`): inconclusive. The clean-commit rerun of the held-out runs and analysis is byte-identical, after a sort-before-aggregate fix to the held-out means (`a95f000`). A full tuning rerun is in progress.
  - **A4 f4 v3** (`74da441`): `morpheme_source: bigram` halves the English-likeness confound. The clean rerun of the check is byte-identical. In the clean worktree, 367 tests pass and 1 is skipped (the raw OEWN download is absent there).
  - **f4 v3 dose pilot** (`configs/pilot_v2_secondary/f4_v3_dose.yaml`) is running, with paired doses and a same-bank containment control.
- **Post-session (19:40–20:30).**
  - **C3 reproductions:** the full tuning rerun from a clean commit is byte-identical (`tuning_grid.csv`, `tuning_selected.csv`, held-out configs). Clean manifests are recorded for tuning and for all held-out runs.
  - **f4 v3 dose pilot** (clean at `84f17a3`): search finds the English-like planted structure (containment +0.24 vs random_freq, p = 8.5e-7) but gains no reward. That is consistent with answer collisions.
  - **Deployment diversity** (paired; discovery verified identical): radius 1 is supported. Radius 0 is much worse, and the wider and shared-n-gram rules (`d8121f5`) did not reliably help. A first identity check was wrong (`discovery.csv` stores post-diversification top-20 rows) and was fixed before any conclusion was drawn.
  - **Answer-aware static selection** (offline counterfactual, exact: 0 mismatches over 182,400 test questions): E_fs +4.7% and E_us +4.6% pooled over D (E_fs at D = 8000: +0.048, p = 0.085), E_uu +3.9%, E_fu +2.5% (n.s.), random_freq about 0.
  - **Full suite at `0a6977c`:** 1,047 tests pass, 1 is skipped (the raw OEWN download is absent in the worktree); ruff is clean.
  - **Independent review** of the post-session work (Agent E2) is in progress.
- **Post-session (20:30–21:00): independent review and fixes.**
  - **Agent E2 review** (`docs/review_postsession.md`): 3 blockers, 7 majors, 14 minors, 7 notes. The design was judged sound; the problems were procedural.
  - **Fixes:**
    - completeness checks, registration pins and a fixed Holm family in the analysis code (`f3e4bc0`);
    - verified pools loading (`6254e4e`);
    - the seed procedure and burned list (`173159d`);
    - the power model at 10 test environments (`be8c698`);
    - dev-only sealing fixes (`3d30e19`);
    - the draft rewritten, with protocol, estimand, disclosure and corrected numbers.
  - **Not changed:** the sign-flip RNG convention (`stats.py`), because changing it would alter committed session-1 Monte-Carlo p-values. It is noted as deferred.
- **Post-session (21:00–21:15).**
  - **Protocol dry run** (`scripts/dryrun_confirm_v2.py`) on the exact confirmatory code path, with dev-only sealed-format pools.
    - It found a protocol bug: regenerating the burned list burned the confirm_ configs' own seeds. This is fixed (`c428b75`).
    - After the fix it passes end to end: all split ids are dev ids, the run is labelled NOT CONFIRMATORY, and the Holm family has 5 members (`94cfdbc`).
  - **Answer-aware deployment** implemented as an opt-in rule (`29ff171`). The online run (clean at `29ff171`) reproduces the offline counterfactual exactly.
- **Post-session (21:00–21:25): round-2 review and fixes.**
  - **Agent E3 round-2 review** (`docs/review_postsession_round2.md`): 4 new majors (N1–N4) and 7 minors.
  - **All fixed** (`0c506e6`, `4398fcd`, plus the test commit):
    - output sha256 anchors;
    - exact test contexts;
    - beacon-mixed seeds read from the committed blob;
    - `--missing-family`;
    - the launch-time seed check;
    - role pins with a registration-commit diff check;
    - the pinned sealed digest.
  - **Dry run v2** (clean at `9922743`) passes end to end, including the relaunch refusal.
- **Post-session (21:25–22:00).**
  - **A5:** f4 `junction: conditioned` cuts the residual English-likeness confound by about 58%, but not to zero. Its clean rerun is byte-identical (`6fc94e4`).
  - **B5:** leave-one-out bigram references for criterion v2 leave C = 80 unusable, because the pooled-threshold leak persists. A clean rerun is in progress.

## 2026-11-29: v2 registration

- **Sign-off.** The user signed off on all six decisions, each as recommended: f3_mixed alone; 38 × 6 × 16; planning effect 0.15, smallest effect of interest 0.10, K = 20 guard; no universal-string claims; the session-1 deployment rule. They approved pushing to the public `origin`.
- **Registration commit** `057b084`, pushed at 2026-11-29T18:21:34Z. That time comes from the repository activity API; the events API listed nothing.
  - The beacon is drand quicknet round **34419844**, published 2026-11-30T18:21:36Z. It was pinned in `1a3cc8a`, before it existed.
- **Completion rehearsal.** It ran in a throwaway clone with a fake beacon, and nothing was pushed.
  - `docs/preregistration_v2_configs/complete_registration.py` wrote both configs and the pins. The full suite passed (1,109, plus 1 OEWN skip in the fresh clone), and the diff against `057b084` touched only the completion paths.
  - Synthetic runs with the registered grid shape were labelled CONFIRMATORY, with a Holm family of 5.
  - `--missing-family` entered f1 with p = 1.
  - These were refused: f3 alone, a non-registered f1 config, a run commit that changes `stats.py`, and relaunching after the manifests were burned.
  - **No sealed category was read, and no environment was built.**
- **Frozen until the run.** Nothing under `src/`, `configs/` or `scripts/` changes on `main` until the confirmatory run, except the completion commit itself. Exploratory work goes on a separate branch.

## 2026-11-29: Exploratory tracks while waiting for the beacon (branches only)

These are dev and synthetic only. Nothing touched the v2 sealed categories, and `main`'s `src/`, `configs/` and `scripts/` are unchanged. Each track was rerun from a clean commit and reproduced byte for byte. Merging waits until after the v2 confirmatory run.

- **Benchmark v3 sealed category set** (Agent A6, `explore/v3-benchmark` at `427e038`).
  - **Feasibility:** the v2 rule leaves 0 fresh OEWN categories (`data/lexicons/v3_feasibility.csv`). The pre-stated criterion chose "drop burned members, floor 10".
  - **Result:** 393 categories, 236 confirmatory and 157 dev, seed 314159. They share 0 surfaces, ids or question texts with v1/v2.
  - **Cost:** 21% of natural members were dropped. The size tail is heavier than v2 (p90 72 vs 37). 180 of 236 confirmatory categories sit within one edit of a v1 or v2-dev surface.
  - **Reproducibility:** the clean-clone rebuild `--check` passes for v2 and v3, and the feasibility CSVs are byte-identical.
  - **Open item:** two sealed-pool guards know only the v2 path (`runner.load_verified_pools` and `registration.SEALED_POOLS_PATH`). They need v3 before any v3 confirmatory study.
- **H4 powered with 16 discovery seeds** (Agent C4, `explore/h4-powered` at `6771c9a`).
  - **Design:** f3 v2 dev size-matched pools, 32 clusters × 16 seeds. The design was frozen before any run.
  - **K = 5 vs `fixed_ranking`** (`results/h4_powered/tests.csv`):

    | Rank-prior policy | Difference | 95% CI | Holm p |
    |---|---|---|---|
    | greedy | +0.009 | [−0.023, 0.040] | 1.0 |
    | ucb | +0.005 | [−0.032, 0.042] | 1.0 |
    | thompson | −0.005 | [−0.042, 0.032] | 1.0 |

  - **Verdict: DROP** (`decision.csv`). An effect ≥ 0.05 is ruled out for all three.
  - **Exploratory signal (not a test):** at K = 20 (the guard), greedy_rank is +0.057 [0.022, 0.092], t p = 0.002. Proposing it as a target is post-hoc.
  - **Dropped replicates:** the secondary random-pool replicates were cut by the pre-set compute rule before any score was seen.
  - **Reproducibility:** the clean rerun at `068305d` gives identical analysis CSVs and output anchors. `observations.parquet` differs only in wall-clock timestamps.
- **Universal criterion v2 with an independent-corpus reference** (Agent B6, `explore/universal-v5` at `490cb51`).
  - **Primary criterion FAILS** (`results/universal_v5_reference/criterion.csv`).
    - `corpus_bigram` gives 0/96 false claims in all 12 null cells (Wilson upper 0.038).
    - Its oracle detection at C = 80 is 0.635 (m = 5) and 0.667 (m = 20), against the pre-set 0.80.
    - The unigram comparator detects (0.958 / 0.990) but fails the nulls, up to 0.115 (f4v1 p0, C = 80, m = 5).
  - **Interpretation:** a reference built from optimised discovered strings is too strict.
  - **Reproducibility:** the clean rerun at `7aa0705` gives byte-identical CSVs.
  - **Seed gap:** this track also found 7 used seeds missing from `data/burned_seeds.txt`. They are disclosed in the pre-registration (`2793244`); the generator fix is on the branch.
- **Unexplained pytest process.** A pytest process in the C4 worktree stayed at 100% CPU for about 3 h after its session had ended (207 s). It was not reproducible. Watch for lingering processes after the confirmatory run.

## 2026-11-29 (evening): exploratory analysis code fixed before the beacon; v3 guards; cleanup

- **X1–X6 implemented** (`explore/v2-exploratory`).
  - **Code:** `scripts/v2_exploratory.py` and `tests/evaluation/test_v2_exploratory.py` (19 tests), committed at `640f08b` before the beacon round exists and before any confirmatory data. That fixes the code of `docs/v2_exploratory_plan.md` in advance.
  - **Guards:** it refuses to run before `<f3>/analysis/decision.md` exists. Every input is checked against its manifest sha256 anchor, and every output row is EXPLORATORY.
  - **Tested on:** synthetic fixtures and the DEV dry run (`results/dryrun_v2/confirm_dryrun2_{f3,f1}`, 211 v2-dev categories, 0 sealed). The clean-commit rerun reproduces all 15 dry-run CSVs byte-identically (`b1f2401`, `results/v2_exploratory_dryrun/`).
  - **Interpretations of the plan** (recorded in the script docstring):
    - X1 adds a seed-scaled power-model band and a chi-square CI.
    - X4 re-draws each test matcher from `instance_seed`. The draw was verified against all 160 built dry-run environments, and it reports pooled means per level.
    - X5 compares each arm's deployed top-20 against the other arm's.
    - X6 pairs by category id. Its category bootstrap ignores partition clustering, which the output notes.
  - **Seeds:** X4 2026112941 and X6 2026112946. They are not burned. Add them to `data/burned_seeds.txt` after the run.
  - **Run after the registered decision:**
    ```
    PYTHONPATH=<explore/v2-exploratory checkout>/src POLARS_MAX_THREADS=1 python scripts/v2_exploratory.py --f3 <abs>/results/confirm_v2_f3 --f1 <abs>/results/confirm_v2_f1 --out results/v2_exploratory
    ```
    The large inputs are gitignored and exist only in the checkout that ran the study. X2 needs about 10–15 GB of RAM at full size.
  - **Dev dry-run observation (not a result):**
    - The between-partition SD of the primary contrast was 0.514 at 4 seeds, against 0.370–0.383 predicted by the registered power model at 4 seeds. The 95% CI is [0.380, 0.796], 16 partitions.
    - If the confirmatory run shows the same excess, its power is below the design value. X1 reports exactly this.
- **Sealed-pool guards extended to v3** (`explore/v3-benchmark` at `83fdce7`). This closes the open item above.
  - The burned-seed launch guard and the hash-field check now cover v2 and v3, any spelling of their paths, and any pools file that lists a sealed confirmatory id, i.e. a copy.
  - `confirmatory.SEALED_POOLS_PATH` still pins v2 only, by design.
  - Tests: 1124 passed, 2 skipped (OEWN download). Ruff is clean.
- **Cleanup.** 7 old worktrees and 10 redundant branches were removed after checking that every commit is on `main` or an explore branch. Only regenerable ignored data was lost: H4 raw output and an OEWN download.

## 2026-11-30: v2 confirmatory study completed

- **Beacon.** The user fetched drand quicknet round 34419844 by hand after it was published (18:21:36Z).
  - Randomness `9256882afeadf44845ad9ab31be07e88a8b3e89f8d741486819741658fd35025`.
  - sha256(signature) equals the randomness (checked offline). The BLS signature itself was not verified.
- **Completion commit** `84d2885`, pushed 2026-11-30T18:30:39Z (repository activity API).
  - **Seeds:** `complete_registration.py` and `scripts/registration_seeds.py` give identical seeds (attempt 0 for both). None is one of the 7 unlisted used seeds.
  - **Burned list:** regenerated unchanged (55 seeds).
  - **Checks:** 1110 tests passed; ruff is clean. The diff against `057b084` touches only the 3 completion paths.
- **Single execution.** Each config ran once, with no crash, from its own clean detached worktree of `84d2885`, concurrently with thread caps.
  - `confirm_v2_f3`: 18:31:41Z–18:58:10Z, 6,080 units.
  - `confirm_v2_f1`: 18:31:44Z–18:44:15Z, 1,216 units.
  - Both manifests show dirty = false, 0 validation errors and all queries within budget. The config hashes equal the registered ones, and the pools digest equals the sealed v2 digest.
  - After copying into the main checkout, all 9 outputs per run match the manifest sha256 anchors.
  - Manifests and tables were committed and pushed before any analysis (`e27df5f`).
  - The four seeds were burned through the manifests, and relaunching is refused (`8dbb9c7`).
- **Registered analysis** (`a8b26e5`), run once with `scripts/analyze_confirm_v2.py results/confirm_v2_f3 --extra f1_fuzzy=results/confirm_v2_f1`. It is labelled **CONFIRMATORY**.
  - **Primary** (E_fs − random_freq, f3_mixed, K = 5, D = 8000):
    - Δ = **+0.132** per question, 95% bootstrap CI [+0.066, +0.199], t p = 9.96e-05, sign-flip p = 0.00011, 28/38 partitions positive.
    - **Decision: supported.** The point estimate exceeds the smallest effect of interest (0.10), but the CI does not exclude effects below it.
  - **Guard** (K = 20): −0.009, p = 0.90. Not triggered. It is low-powered by design, with bootstrap CI [−0.158, +0.142].
  - **Zero-answer test questions:** 0 of 2,280.
  - **Holm family of 5:**

    | Contrast | Δ | Holm p | Significant |
    |---|---|---|---|
    | init main effect | +0.197 | 1.4e-08 | yes |
    | surrogate main effect | +0.137 | 5.2e-08 | yes |
    | interaction | −0.153 | 0.0012 | yes |
    | D = 2000 primary contrast | −0.039 | 0.125 | no |
    | f1_fuzzy secondary (same test categories, so not independent) | +0.089 | 0.045 (borderline) | yes |

  - **Scope:** a synthetic benchmark (OEWN categories, simulated hidden matchers). It says nothing about the real game.
- **Exploratory X1–X6** (`fa2de61` on `explore/v2-exploratory`, now merged). They ran once, after `decision.md`, from code identical to `640f08b`. Every row is EXPLORATORY.
  - **X1:**
    - Between-partition SD is 0.186, inside the predicted 0.185–0.210 (chi-square CI [0.152, 0.241]). The dev dry run's excess (0.514 at 4 seeds) did not recur.
    - The mean matches `primary.csv`.
  - **X2** (answer-aware deployment, offline): 0 baseline mismatches over 364,800 checks.
    - E_fs: +0.038 (p = 0.020; dev +0.048).
    - random_freq: +0.016 (p = 0.29).
  - **X3** (score by arm, K = 5, D = 8000):
    - E_fs 1.008, E_fu 0.948, E_us 0.888, random_freq 0.877, E_uu 0.674.
    - At K = 20, D = 8000 the arms are close: E_fu 2.73, random_freq 2.70, E_fs 2.69. At K = 20, D = 2000 they are not: random_freq 2.39 vs E_fs 2.02 (see the audit, M1).
  - **X4** (by hidden matcher, descriptive): loose +0.23, medium +0.09, strict +0.07. By metric: osa +0.16, levenshtein +0.14, partial +0.10.
  - **X5:**
    - Deployed-order check: 0 mismatches.
    - E_fs deploys longer strings (mean 5.72 vs 5.35), enriched for English-like endings (-ine, -in, -er, -ne) and CVCVCV.
    - The string-level Fisher tests treat the 12,160 strings as independent, so their p-values are anti-conservative.
  - **X6:** f1 − f3 per category is −0.043, CI [−0.124, +0.043]. The CI is optimistic because it ignores partition clustering. 228/228 categories joined.
- **After the run:**
  - `explore/{v2-exploratory, v3-benchmark, h4-powered, universal-v5}` were merged into `main`. They merged without conflicts, except `data/burned_seeds.txt`, which was regenerated: its 87 seeds are exactly the union of all branches.
  - X4/X6 seeds were burned (89 seeds, `757367a`).
- **Independent audit** (Agent E4, fresh context, read-only; `docs/review_v2_confirmatory.md`).
  - **Verdict:** the registered conclusion stands. No blocker, 1 major, 5 minor, 13 notes.
  - **What it reproduced:**
    - the primary and all secondaries, with code that does not import `baleen` (within 5e-13);
    - the registered analysis, byte for byte, on copies of the run directories;
    - the seeds, by hand and with the frozen code;
    - all 18 output anchors.
  - **Responses** (all post-run, none changes the registered decision):
    - **M1 (major).** The write-ups omitted the K = 20, D = 2000 cell. *Accepted.*
      - Recomputed with the registered leaf and cluster code (`scripts/v2_posthoc.py`, `results/v2_posthoc/contrasts.csv`, labelled POST-HOC): E_fs − random_freq = −0.369, p = 1.6e-06, 5/38 partitions positive. This matches the audit.
      - The gain is confined to K = 5, D = 8000. The X3 bullet above now states D, and the roadmap and `docs/results/v2_confirmatory.md` carry the full K × D profile.
    - **m1.** f1_fuzzy is a non-independent secondary, not a replication. *Accepted;* reworded. Its Holm p of 0.045 is borderline.
    - **m2.** The interaction was not interpreted. *Accepted.* Post hoc:
      - E_fs − E_fu = +0.061 (p = 0.033) and E_us − E_uu = +0.213 (p = 2e-09). The surrogate adds about +0.06 on top of the frequency prior.
      - E_fu − random_freq = +0.071 (p = 0.023).
    - **m3.** The analysis script checks 3 of the 9 anchors. *Accepted.*
      - All 9 were verified after the copy (this entry) and by the audit.
      - Hardening is deferred to the v3 analysis code; the v2 script stays as registered.
    - **m4.** X5's lineage dedup removed nothing, and its p-values are pseudo-replicated. *Accepted.* The caveat is in the report; the committed X5 outputs are left as written.
    - **m5.** The CONFIRMATORY label trusts the manifest's self-reported config hash and pools digest. *Accepted for v3 hardening.* Here both were recomputed independently by the audit, and the manifests were pushed before analysis.
    - **n4/n5** (single execution; editable install).
      - Before launch, each worktree was checked to import `baleen` from its own `src/` (`PYTHONPATH=<worktree>/src`). Launch logs show one start per config.
      - The worktrees were removed after the outputs had been copied and hash-verified, so this rests on the session record and on determinism.
    - **n8.** The v3 builder read v2 sealed strings as an exclusion set after registration. *Disclosed* in `docs/preregistration_v2.md` (post-run note). It touched no v2 code or config.

## 2026-11-30: frozen real-game test v1 (lists frozen; no real data yet)

- **Protocol** `docs/realgame_frozen_v1.md`. The config, pools file, selection rule and code were committed and pushed before the list-building run (`0b42c1d`).
- **Simulator run** `results/realgame_frozen_v1`:
  - clean at `0b42c1d`, 32 units, 0 validation errors;
  - v2 dev categories only.
- **Frozen lists.** Each arm's list is the best seed by mean validation reward of its deployed top 5:
  - **A (E_fs, seed 7):** `aerota, aeritsa, aeritl, aerian, aearina`. All five come from one lineage (`aer…`), so they may hit the same answers.
  - **B (random_freq, seed 13):** `afise, nahi, icone, nerota, ikon`.
- **Freeze.** The manifest is `data/real/realgame_v1/predictions/predictions_20261130T214340Z_08a9dffdaebd3d20.json` and the play sheet is `data/real/realgame_v1/dive_TEMPLATE.csv`. Both were committed and pushed before any real question was played.
- **Next:**
  1. The user plays dives by hand and logs them to `data/real/realgame_v1/log/<date>.csv`.
  2. `scripts/realgame_frozen.py analyze` gives an anytime-valid result: reject "no difference" at e ≥ 20.

## 2026-11-30: Krillion archive environments (real prompts, hypothesized matcher)

- **Source.**
  - The third-party archive krilliongame.com stores krillion.io's public daily reveal data. The user pointed to it and asked for environments built from it.
  - robots.txt allows crawling (`Allow: /`) with content signals `search=yes, ai-train=no, use=reference`. The terms ask users to respect krillion.io's rules.
  - Use here: hidden simulator truth only. No model is trained on answer text (the firewall keeps it from every agent component). The data is gitignored and not redistributed.
  - `scripts/fetch_krillion_archive.py` made about 160 requests, at least 1.5 s apart, and never contacted krillion.io (spec §2.10).
- **Lexicon** (`scripts/build_krillion_lexicon.py`; manifest `data/lexicons/krillion_archive_v1.manifest.json` pins the sha256):
  - 138 dives (2026-07-16 .. 2026-11-30), 966 prompts. The 2,773,256 raw answers equal the archive index total.
  - After normalization, 2,730,816 members remain: 42,276 merges and 164 unnormalizable answers dropped. No score/tier mismatches.
  - Prompt size: min 8, median 222, max 170,188. 60 prompts have ≥ 10k answers, all from Oct–Nov.
  - Members by score:
    - 85 (Deep cut): 2,590,434
    - 60: 112,644
    - 30: 21,072
    - 10: 4,980
    - 100: 1,163
    - 15: 523
  - Rewards are score / 10.
- **Families.** `krillion_fuzzy` (F1 matcher) and `krillion_mixed` (H54 per environment), with `split_mode: temporal`.
  - Real: prompts, answer lists, tiers.
  - Hypothesis: the matcher, the answer normalization, and the collision prior.
  - Missing: the game's aliases.
- **Benchmark** (one process):
  - Load takes 3.3 s at about 1 GB.
  - A query on the 170k-answer prompt takes about 16 ms (levenshtein/osa), or about 43 ms with `partial`. Typical prompts take under 0.1 ms.
  - Under the F1 medium threshold, 98% of random 3–8 letter strings are accepted on the 170k prompt (mean reward 8.4). On a median prompt, 5% are.
  - If the real threshold were this loose, the giant prompts would dominate every score.
- **Smoke run** `results/krillion_smoke` (`configs/krillion_smoke.yaml`):
  - Clean at `0f4375d`; 8 units, 9,120 observations, 0 validation errors, 22 s.
  - Train: Jul–Sep. Val: Oct. Test: November, as two disjoint 70-prompt slices.
  - D = 1000 and 2 seeds, so **no claim** rests on it. It shows only that the pipeline runs at real size.
  - Test episode score at K = 5: random_freq 27.4 [23.8, 31.7] and E_f 26.6 [21.8, 29.5].
- **Caveat for real-game tests.** These dives are also where hand-played archive tests happen. Any list built from this lexicon must be tested on dives after its training period, never on dives it trained on.

## 2026-11-30: simulated backtest of the frozen real-game lists on the Krillion archive (EXPLORATORY)

- **Setup.**
  - `scripts/realgame_backtest_v1.py`, committed before running (`38456b6`).
  - Frozen lists A (E_fs) and B (random_freq), read from the immutable prediction manifest.
  - 966 archive prompts and 138 dives, all out of sample (the lists were built on OEWN v2 dev).
  - Each of the 54 matcher hypotheses (H54). Scoring follows the frozen protocol: distinct answers per list, real tier points.
  - **Simulation**: the answers are real, the matcher is hypothesized. It changes nothing in the hand-played frozen test.
  - Outputs: `results/realgame_backtest_v1/`. The per-prompt raw file is gitignored, and nothing written holds answer text.
- **Uniform over H54:** A 129.0 vs B 141.3 points per prompt. A − B per dive is −86.4 [−108.5, −64.3]. A is ahead under 24 of 54 hypotheses.
- **Two real rejections rule out 30 hypotheses.** The user's 2026-11-30 daily screen shows "aerian" (bone or joint) and "aeritl" (cosmetic surgery) rejected. The question texts match the archive exactly.
  - **Ruled out:** every `loose` and every `partial` hypothesis accepts at least one of the two (e.g. "aerian" → "Calvaria" under partial; "aeritl" → "Laser lipo" under loose levenshtein).
  - **Robust to missing aliases:** the game has the archived answers plus aliases, so archive-only acceptances also happen in the game.
  - **Robust to normalization:** the matches are plain answers.
  - **Survivors:** the 24 levenshtein/osa hypotheses at strict or medium thresholds.
- **POST-HOC** (restriction chosen after seeing results; `scripts/realgame_backtest_v1_consistent.py`):
  - **On the 24 survivors:** A 91.8 vs B 84.2 points per prompt. A − B per dive is +53.1 [+32.4, +73.7], and A is ahead in 88 of 138 dives.
  - **By threshold:** strict +67.3 [+44.6, +90.0]; medium +38.8 [+2.5, +75.1].
  - **By prompt size:** under medium, A trails on 1k–10k prompts (−11.9 per prompt) and leads on small ones (+10.3).
  - **Rejected hypotheses only:** −198.0 per dive, so the overall negative comes entirely from hypotheses the real game contradicts.
- **Per string, under the survivors:** A's best is `aerian` (accepted on 63% of prompts under medium, 17% under strict), which is the string the game rejected on "bone or joint". B's best is `nerota`.
- **Power for the hand-played test** (frozen e-process; 200 random dive orders per hypothesis; seed 2026113052, burned):
  - Strict hypotheses: median 41–49 dives to reach e ≥ 20 (p90 66–79).
  - Medium hypotheses: usually not within all 138 dives (50–96% of orders never cross).
  - So the real test is informative only if the game is strict-like, and even then it needs about 45 hand-played dives.

## 2026-11-30: official aliases added; backtest rerun on the aliased prompts (EXPLORATORY)

- **Alias overlay** (`scripts/build_krillion_aliases.py`; manifest `data/lexicons/krillion_aliases_v1.manifest.json`; opt-in family param `aliases: true`):
  - Source: the public repo xushuping42-pixel/getkrillion @ `92b9beee`, which saves official reveal records with aliases. There are 8 dives (2026-11-18..23, 27, 29) and 56 prompts.
  - The repo has no license, so the data is gitignored and not redistributed. We never contacted krillion.io.
  - 408,575 reveal answers, 99.97% matched to archive members (138 not). After normalization and dedup there are 811,891 aliases.
  - Question texts all match the archive. Some prompts have about 30× more aliases than answers.
- **Backtest on the same 56 prompts** (`--aliased-prompts` without aliases, `--aliases` with them; both committed before running, `c7be1a3`). The rule-outs come from the 2026-11-30 screen check (valid with or without aliases, since aliases only add acceptances).

  | A − B per dive [95% CI], 8 dives | no aliases | with aliases |
  |---|---|---|
  | all 54 hypotheses | −177.6 [−233.6, −121.6] | −229.2 [−326.2, −132.1] |
  | 24 consistent with the rejections | +122.2 [+9.0, +235.4] | −69.6 [−189.5, +50.3] |
  | consistent, strict | +185.1 [−8.1, +378.3] | +68.7 [−107.1, +244.4] |
  | consistent, medium | +59.2 [−55.8, +174.2] | −207.8 [−300.3, −115.3] |

- **Why medium flips.** With aliases at medium, both lists are accepted about 4.8 of 5 times per prompt. Scoring counts distinct answers, and A's single-lineage strings (`aer…`) collapse onto fewer of them (3.95 vs 4.38 for B). Under strict, A keeps a smaller, uncertain lead (1.94 vs 1.79 distinct answers).
- **Acceptance with aliases at medium** is 96–97% for every string. On the 56 aliased prompts, nearly any 4–7 letter string autocorrects to something. The real game rejected 2 of the user's typed strings on 2026-11-30. That is more plausible under strict (about 40% acceptance here) than under medium. This is suggestive only: those two prompts have no alias records.
- **Takeaways.** Aliases matter a lot, and the earlier archive-only result (A ahead under every consistent hypothesis) does not survive them under medium. The frozen test's outcome hinges on strict vs medium. A's lack of diversity is its main weakness once acceptance saturates.

## 2026-12-01: third-party real observations rule out all of H54; backtest under the length-tiered rule (EXPLORATORY)

- **Data** (`data/real/third_party/observations_v1.csv`; see its README). These are 38 real observations reported by other people, never test data:
  - parv bhadra's blog post of about 60 hand-typed probes (2026-11-27);
  - krillion-bench's API notes (2026-10-08);
  - a news summary of a Ludwig stream;
  - the official FAQ.

  21 of the observations have a usable target.
- **Consistency** (`scripts/third_party_consistency.py`, `baccaf0` → `results/third_party_consistency/`):
  - **All 54 H54 specs are contradicted.** Every one accepts "marl" for "Mark", and the game rejected it on the same prompt where it showed "Mark" for "marls".
  - **Why.** H54's thresholds are fractions of length: strict allows ⌊n/3⌋ edits, so 1 edit already at 4 letters.
  - **The length-tiered rule** (`baleen.matching.tiered`) has zero contradictions and reproduces every acceptance:
    - 0 / 1 / 2 edits allowed for typed length ≤4 / 5–7 / ≥8;
    - Levenshtein, where a swap costs 2;
    - lowercase, with a leading "the" and spaces removed;
    - one trailing "s" dropped, either from both sides or from the input only.
  - **OSA** is contradicted by "abjua" (an assumed target).
- **Backtest of the frozen lists under the tiered rule** (`scripts/realgame_backtest_tiered.py`, committed before running in `baccaf0`; 4 variants: drop_s {both, input} × tie-break {frequent, infrequent}):

  | mode | A accept | B accept | A − B per dive [95% CI] | dives A / B ahead |
  |---|---|---|---|---|
  | archive, 966 prompts, 138 dives | 0.6–0.9% | 1.3–1.4% | −19.1 to −20.2 (CIs within [−32.8, −7.6]) | 7–11 / 29–32 |
  | 56 prompts, no aliases | 1.1–1.8% | 2.9–3.2% | −63.8 to −66.9 | 0 / 5–6 of 8 |
  | 56 prompts, official aliases | 2.5–3.2% | 5.7–6.4% | −110.6 to −124.4 (CIs within [−177.6, −51.6]) | 0 / 7–8 of 8 |

  - **Strings.** B's lead comes from `icone` (4.6% archive, 16% with aliases) and `afise` (11% with aliases). The 4-letter `nahi` and `ikon` must match exactly. A's best is `aerian` (2.7%; 9% with aliases). `aeritsa` and `aearina` never land.
  - **Screen check.** The tiered rule rejects both strings the game rejected on the user's 2026-11-30 screen, so it is consistent with our own observations too.
  - **Power.** If the game behaves like this, the frozen e-process reaches e ≥ 20 **in B's favor** after a median of 72–116 dives (p90 108–137).
- **Takeaways:**
  - The simulator's hypothesis space was misspecified for the real game: too generous at short lengths. The v2 method's `aer…` strings exploit generosity the real game doesn't have.
  - Under the only rule consistent with all real observations, the frozen list A is predicted to lose to random list B.
  - The real-game test is still valid and two-sided, but its expected result is now negative for the method.
  - A v3 would add the tiered family to the hypothesis space, use aliases, and rerun discovery on the temporal archive split. New lists would be tested only on dives after their training period.
- **Caveats:**
  - Most observations come from one third-party source, and the targets of some rejections are assumed.
  - The creator says they patch weird matches. Per news summaries (around 2026-11-28), they have considered dropping autocorrect for Deep Cuts. So the real rule may change.

## 2026-12-01: realgame v2 lists built under the length-tiered rule; frozen; exploratory prediction

- **Pre-registered** in `81df174` (`docs/realgame_frozen_v2.md`, `configs/realgame_frozen_v2.yaml`).
- **Run:**
  - `results/realgame_frozen_v2/`, clean at `81df174`; 32 units, 267,200 observations, 0 validation errors; 74 s.
  - Family `krillion_tiered` with aliases.
  - Split: train < 2026-11-01, val 11-01..11-17, simulated test 11-18..11-30.
- **Simulated test, all 16 seeds** (`summary.csv`; reward = points / 10):
  - E_fs: episode score 9.06 [7.91, 10.17], string acceptance 24.8%.
  - random_freq: 7.01 [5.73, 8.15], acceptance 18.1%.
- **Frozen** in `1308dfa`, with each arm's seed picked by v1's validation rule:
  - A (E_fs, seed 3): `malas, gamas, lilas, simas, smams`.
  - B (random_freq, seed 7): `manis, taces, teate, taios, banut`.
  - The method converged on 5-letter strings ending in "s". These get one typo, then the "s" is dropped, so each acts as a 4-letter core with one edit allowed.
  - `malas` also appears in the hand-built list of the third-party blog post that the rule came from. The method never saw that list.
- **Exploratory prediction** (`scripts/realgame_frozen_v2.py predict` → `results/realgame_frozen_v2/prediction/`):
  - **Data:** the 13 simulated-test dives; aliases on 8 of them (56 prompts).
  - **Power method:** dives resampled into 200 sequences of 150, run through the frozen e-process.

  | design | prompts | A vs B points per question | dives to e ≥ 20 (median) | never within 150 |
  |---|---|---|---|---|
  | paired, archive | 91 | 131.2 vs 95.7 | 25 | 0% |
  | paired, aliases | 56 | 186.5 vs 135.9 | 17 | 0% |
  | randomized (first confirmed answer), archive | 91 | 49.7 vs 43.0 | >150 | 82% |
  | randomized, aliases | 56 | 62.4 vs 55.9 | >150 | 86.5% |

  - **The randomized design is badly underpowered.** Both lists land on most questions, so the first confirmed answer barely separates them.
  - **The paired design is viable,** provided a question lets the player type all 10 strings.
  - **The absolute numbers are probably optimistic.** In the blog author's live test, alias landings tended to be low tiers (Schooler or Plankton), whereas the archive's tiers skew high.

## 2026-12-01: real-game tests paused

- **Status.** Both frozen real-game tests (v1 and v2) are paused before any logged data. The user will not play by hand, and there is no operator permission.
- **Draft request.** A request to the operator, asking either for operator-run scoring of the 10 v2 strings or for permission for slow scripted play, is drafted in `docs/authorizations/request_draft.md`. It is unsent; the user will decide later.
- **What remains.** Until then, the only real-game evidence is the third-party consistency check. The length-tiered rule fits every testable observation, but whether the lists win is untested.
