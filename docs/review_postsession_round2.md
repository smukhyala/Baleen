# Independent review, round 2: were the E2 findings resolved?

Reviewer: Agent E3 (read-only; this file is the only write). Scope: commits `778be7a..52e238a`.
I re-derived each claim from the code and data instead of taking the triage table on trust.
Probe scripts and outputs live in
`/private/tmp/claude-501/-Users-sanjay-projects-ProjOTW-Baleen/13017fdc-b840-4d82-8b3c-d0e93593fce6/scratchpad/e3/`:
`probe_complete.py`, `probe_replace.py` (output in `probe_complete.out`), `probe_holm.py`, `probe_grind.py`,
and `analyze_*.txt`. Every analysis ran on copies under `runs/`; nothing under `results/` was written.

**Tests.** `tests/test_firewall.py`, `tests/test_taint.py` and `tests/evaluation`: 127 passed.

## Per-finding table

| E2 id | Status | Evidence |
|---|---|---|
| **4.1** incomplete runs pass (blocker) | **Partially resolved** | E2's cases (a)-(f) are refused. A wrong K, a dropped partition, appended f1 rows and appended rows from another run are refused too. Real runs pass: `rehearsal_16seeds` reproduces the committed `decision.md` (t p 1.857e-05, Holm p values identical), and `confirm_dryrun_f3 --extra f1_fuzzy=confirm_dryrun_f1` passes with a Holm family of 5. **But these still pass:** deleting whole questions, including selectively deleting the 320/960 questions where E_fs did worst; replacing partition 0 with partition 0 of a different run (the rehearsal); renaming p0's env ids; swapping the E_fs and random_freq labels; and replacing the K = 20 rows with copies of the K = 5 rows. See N1 and N2. |
| **2.1** seed procedure (blocker) | **Partially resolved** | The burned list is complete. My scan of every `root_seed`/`test_seed` in `configs/`, `results/` (json/yaml) and `docs/`, plus every 6+-digit literal in `scripts/` and `src/`, found no missing seed. The validator rejects burned seeds in `confirm_*` configs. The derivation is deterministic and anyone can re-check it. **It is not non-choosable, though:** 10,000 whitespace-only variants of the draft give 10,000 distinct seed pairs in 0.15 s (N3). The validator is keyed on the name prefix, while CONFIRMATORY status is keyed on the hash (N5). The self-invalidation fix for configs is sound, but the problem now appears through manifests: `configs/dryrun_v2/confirm_dryrun_{f3,f1}.yaml` **fail validation at HEAD** (N6). |
| **2.2** run protocol (blocker) | **Partially resolved** | The section covers all six points E2 asked for. Step 7, which gives a failed f1 run p = 1, **cannot be executed**: the script refuses a confirmatory analysis without `--extra f1_fuzzy` (probe_holm, N4). The template headers contradict the protocol (N9). Step 6's count is not produced by any code. No command is given for computing the hashes (N10). |
| **4.2** Holm family size (major) | **Resolved** (script level) | probe_holm, with the status forced to confirmatory: no `--extra` → refused; `--extra f2_other=` → refused; same `test_seed` → refused. `decision.md` prints "one family of 5". The rule is enforced only in the script, not in `analyze()`, which is acceptable because the protocol names the script. |
| **4.3** registration tie (major) | **Mostly resolved** | `REGISTERED_CONFIG_HASHES` is empty, so no run can be CONFIRMATORY today. The dry run is labelled NOT CONFIRMATORY, and dev runs (h4, universal) get "unregistered". Remaining gaps: roles are not pinned; the git sha is not checked; and the run directory's `config.yaml`, which the grid is read from, is not checked against the manifest hash (N7). |
| **5.1** pools verification (major) | **Resolved** | `_pooled_split` calls `load_verified_pools` (`runner.py:189`) on every pooled run, including `category_pool: all`. Sealed-format files go through `load_category_pools`, which checks the id hashes, the lexicon sha, sortedness and that every id is in the lexicon. Disjointness is checked for every file. The manifest's `category_pools_sha256` is populated: dry run `81bc071d…` = `shasum` of `pools_sealed_format.json`. Remaining gap: the check is self-consistency only, with no pinned digest (N8). |
| **1.1** power at 30 envs (major) | **Resolved** | √(0.548/16) = 0.185 and √(0.185² + 0.1²) = 0.210. Every row of the draft's power table matches `design_power.csv` to 2 dp (0.27/0.15, 0.89/0.57, 0.99/0.81, 0.998/0.90, 0.94/0.65). Co-primary at α = 0.025: 0.977 → 0.98 and 0.722 → 0.72. From the rehearsal episodes, the between-partition SD is **0.1775** at K = 5 and 0.277 at K = 20; the draft says 0.177 and 0.28. |
| **1.2** universal option (major) | **Resolved**, wording nit | 0.05–0.25 with Wilson upper bounds 0.24–0.47 is exactly f4r_p04 at C = 40 in `found_summary.csv`. That file also has f1_fuzzy, at 0/20 everywhere, which contradicts "Scope: synthetic f4 only" (line 327). "8/60 at C = 80" comes from `universal_v2_power/oracle_summary.csv` (f4r_p0, m = 5). The v3 study cited one line earlier peaks at 6/60. Cite the sources (N10). The recommendation holds, and if anything is stronger. |
| **2.3** estimand (major) | **Resolved** | The "Estimand" section is present. The 211/228 counts are pinned by `tests/evaluation/test_runner.py:445`. |
| **3.2** sealing claims (major) | **Resolved**, note | A grep for `["confirmatory"]` and confirmatory-pool loads in `src/`, `scripts/` and `tests/` finds four uses. `universal_v2_power.py:269` and `universal_v3_reference.py:221` read DEV-only pseudo-pools (`size_matched_r0.json`). `pilot_v2.py:168` reads counts, which is disclosed. `build_lexicon.py` is the builder. One test still parses the confirmatory member strings without using them (N13). |

## New findings

**N1 [major] `check_complete` does not pin questions, env ids or the run identity.**
- `confirmatory.py:85-97, 134-147`; `analyze_confirm_v2.py:41-53`.
- *Evidence* (`probe_complete.out`): the balance check counts cells per question that exists. A question deleted from every cell is therefore invisible. Selectively deleting the third of questions with the worst E_fs gap passes.
- `experiment` is not in `SINGLE_VALUED`. So the dry run with p0 replaced by the *rehearsal's* p0 (a different run, pools and seeds) passes, with two `experiment` values in the frame.
- Env ids are counted but never matched, so renaming p0's test envs to `val` passes. `unit_id` and `method_index` are not cross-checked against `method`, so a label swap passes.
- *Fix:*
  - Add `questions_per_env` (= `test_categories_per_partition` in pooled mode) to `GridSpec`, and require every (partition, env) to have exactly that many question ids. Better still, require the set of (partition, env_id, question_id) to equal the test contexts listed in the run's `environments.csv`/`splits.json`.
  - Add `experiment` to `SINGLE_VALUED` and require it to equal the config name.
  - Require `unit_id == f"{variant}|p{partition}|{method}|D{D}|s{seed}"` and `method_index` to match the config's order.
- Zero-answer questions are **not** a false-trip risk. `families.py:235-250` keeps a question whose eligible members are all excluded, and the static test scores it in every cell. The real runs have 0 such questions and a constant number of cells per question (80, 320 and 16).

**N2 [major] `episodes.csv` has no integrity anchor.**
- `.gitignore:14` ignores `results/**/episodes.csv`. The manifest's `outputs` (`runner.py:1458`) lists file names only.
- *Evidence:* the analysed file is uncommitted and has no hash anywhere. Fabricated K = 20 rows, copied from the K = 5 rows to neuter the guard, pass every check. No completeness check can catch value edits.
- *Fix:*
  - Record the sha256 of every output in the (committed) manifest.
  - In `load_run`, verify the episodes and config files against those hashes. Also recompute `config_hash` from `config.yaml` (with `model_construct` or a non-validating path, because of N6) and require it to equal the manifest's.
- This fix also closes the tampering cases in N1.

**N3 [major] The seed rule can be chosen before the commit.**
- `registration.py:8-12` ("cannot be tuned … without leaving a trace"); draft lines 118-127 ("non-choosable").
- *Evidence:* `probe_grind.py` produced 10,000 distinct (root, test) pairs from invisible trailing-whitespace edits in 0.15 s. Edits made before the commit leave no trace, local history can be rewritten, and the dev preview E2 described is still possible. Only the honor rule on line 125 prevents it.
- `scripts/registration_seeds.py:27` also hashes the working-tree file, not the committed blob.
- *Fix:*
  - Mix in a public randomness value that does not exist at commit time. For example: `sha256(text ‖ drand round R)`, where R is the first round ≥ 24 h after the registration commit is pushed to GitHub, as stated in the text.
  - Or, at minimum, reword the claim to "verifiable; previewing prohibited" and require the push before derivation.
  - Read the committed blob: `git show <sha>:docs/preregistration_v2.md`.

**N4 [major] Protocol step 7 has no code path.**
- `analyze_confirm_v2.py:118-119` refuses any confirmatory analysis whose extra families are not exactly `('f1_fuzzy',)`.
- There is no way to produce the registered "f1 → p = 1" family of 5. The analyst would have to edit frozen code after the failure.
- *Fix:* add `--missing-family f1_fuzzy`, accepted only for a confirmatory run whose f1 directory has no complete manifest. It appends a result with `t_p = 1` to the Holm family and prints the deviation in `decision.md`. Test it.

**N5 [minor] The burned-seed check and CONFIRMATORY status use different keys.**
- `config.py:169-174` checks only `confirm_*` names. `run_status` (`confirmatory.py:49-55`) ignores the name.
- A registered config with another name would skip the validator.
- *Fix:* require `name.startswith("confirm_")` in `run_status` for the confirmatory label.

**N6 [minor] The self-invalidation moved to manifests.**
- Once a `confirm_*` run's manifest exists and `burned_seeds.py` is rerun, that config can no longer be loaded.
- *Evidence:* `ExperimentConfig.from_yaml` on both committed dry-run configs raises "may not use a burned seed" at HEAD. A rerun from the completion commit still works, because that commit's list predates the run. But any later re-execution or audit from HEAD fails.
- *Fix:* exempt seeds whose only burn source is `results/<cfg.name>/`; keep the sources machine-readable. Or move the check to a registration-time test.

**N7 [minor] Registration pins are a set, not roles; no code tie.**
- `REGISTERED_CONFIG_HASHES` is a `frozenset`, so the primary run is never checked to be the f3 config.
- Passing the f1 run as primary with f3 as the extra fails only by accident, because f1 lacks the 2×2 arms (`ValueError: arm E_fu is missing`).
- `manifest.git.sha` is printed but never checked.
- *Fix:*
  - Use `{"primary": h_f3, "f1_fuzzy": h_f1}` and check each role.
  - Refuse if `git diff --name-only <registration sha> <manifest sha> -- src configs scripts` touches anything beyond the three completion-commit paths.
  - Note that two executions of a registered config would both be labelled CONFIRMATORY. State in the protocol that every directory carrying a registered hash is reported.

**N8 [minor] The sealed-pool digest is not pinned.**
- `load_category_pools` (`lexicon.py:400-421`) checks only the file's own stored hashes. An edit that recomputes them passes, as does a sealed file stripped of its hash fields: `load_verified_pools` (`runner.py:180`) detects the format by which keys are present.
- *Fix:* pin `SEALED_POOLS_SHA256 = "d12927578398…"` in `confirmatory.py`, require the manifest's `category_pools_sha256` to equal it for CONFIRMATORY, and test it.

**N9 [minor] The template headers contradict the protocol.**
- `confirm_v2_{f3,f1}.yaml.template:3-4` say "choose fresh root_seed/test_seed" and "commit together with the final pre-registration".
- The protocol says the seeds are derived and committed in a separate completion commit.
- *Fix:* replace the header with the protocol steps.

**N10 [minor] Stale or unsourced draft text.**
- Line 128: "47 seeds". The list now has 51, including the 4 dry-run seeds.
- Lines 325-327: the "8/60" source and the "f4 only" scope (see 1.2).
- Step 6 says the zero-answer count "is reported", but `decision.md` does not contain it. Add the count of `oracle_upper == 0` questions.
- Step 2 should give the hash command: `ExperimentConfig.from_yaml(p).config_hash()`.

**N11 [minor] `answer_aware_online_check.py` refuses only an empty join.**
- `answer_aware_online_check.py:40-46, 58` use inner joins and refuse only when `joined.height == 0`, so a partial match would pass.
- The committed result is in fact complete: 320 units and 19,200 K = 20 questions, with 0 mismatches.
- *Fix:* assert that `joined.height` equals both unit counts, and that `k20.height` equals both K = 20 row counts.

**N12 [note] Spec §2 review of the new code.**
- `answer_aware_order` passes the spec §2 review:
  - It only reorders and never generates a string (constraint 1/6).
  - It reads the same `Feedback` object the agent receives (`access.py:209-240`), from rerank-phase (validation) queries only, with salted, opaque `answer_id`s. Masked rewards are skipped.
  - It is off by default and hash-neutral, and it is documented in CLAUDE.md.
- `best_gain = -1.0` (`selection.py:92`) assumes rewards ≥ 0, which holds for `obscurity_reward`.
- `pool_diversity_ngram` is input-only, deterministic and hash-neutral. Strings shorter than n are never deferred by it.
- Neither rule appears in the confirmatory templates. The default `order` matches draft decision 5.

**N13 [note] The disclosure's wording on one test.**
- `tests/environments/test_benchmark_v2.py:231, 241` still build a `category_pool="confirmatory"` family, and `make_environment` on it loads the confirmatory member strings before raising `KeyError`.
- No environment is built and no string is scored. The disclosure should say "parsed, never used" rather than imply that no test reads confirmatory members.

**N14 [note] `scripts/analyze_confirm_v2.py` has no test.**
- The refusal paths and `grid_from_config` have no test. This E2 4.4 item is absent from the triage.
- My probe exercised the refusal paths, and they work. Add a test before the freeze.

## Verdict

The scientific content of the draft is accurate and ready for the user to read and decide on. Every power number, SD, the estimand and the pools-verification claim check out against the data, and no code path touches sealed confirmatory members beyond what is disclosed. The registration machinery is **not yet ready to freeze**, which is the last step before the user signs off. Blocker 4.1 is only partly closed:
- whole questions can be deleted silently;
- a partition can be swapped in from another run;
- the analysed `episodes.csv` has no hash anywhere (N1, N2).

Two more majors remain:
- the "non-choosable" seed rule can be ground freely before the commit (N3);
- protocol step 7 cannot be executed with the frozen code (N4).

Each fix is small and needs no new data and no access to the sealed pool. I recommend fixing N1–N4 and N5–N9 in one commit and re-running the dry run. The user can then sign off on the five decisions and the registration can proceed.

---

## Supervisor triage (added after the review; the reviewer's text above is unchanged)

| Finding | Resolution |
|---|---|
| N1 question/env/run identity | **Fixed** (`0c506e6`). `GridSpec.contexts` holds the exact (partition, env, question) set from the hashed `environments.csv`. `experiment` is single-valued and must equal the config name, and `unit_id` must agree with (variant, partition, method, D, seed). Tests cover deleted questions, foreign contexts, relabelled arms and mixed experiments. |
| N2 no integrity anchor | **Fixed** (`0c506e6`). Manifests record `output_sha256` for 9 outputs. `load_run` refuses mismatches, and a confirmatory run must carry the anchors. The protocol now requires committing the manifest before any analysis. Tested in `test_analyze_confirm_script.py`. |
| N3 grindable seeds | **Fixed** (`0c506e6`). `registration_seeds` requires a public beacon value (the drand round ≥ 24 h after the push). The CLI reads the committed blob with `git show`. The wording is corrected. |
| N4 step 7 not executable | **Fixed** (`0c506e6`). `--missing-family f1_fuzzy=<dir>`, for a confirmatory run only, requires the registered config and no manifest, and enters Holm with p = 1. Tested. |
| N5 name vs hash keys | **Fixed**. CONFIRMATORY requires the `confirm_` prefix. The launch-time seed check covers `confirm_*` **or** sealed-pool configs. |
| N6 self-invalidation via manifests | **Fixed**. The burned-seed check moved from config validation to launch (`run_experiment`), so every committed config loads (tested), and relaunching a completed run is refused (shown in dry run v2). |
| N7 roles / commit tie | **Fixed**. `REGISTERED_ROLES` (role → hash), `REGISTRATION_COMMIT` and a `COMPLETION_PATHS` `git diff` check. The protocol reports every directory that carries a registered hash. |
| N8 unpinned sealed digest | **Fixed**. `SEALED_POOLS_SHA256` is pinned and required for CONFIRMATORY. A stripped sealed file is refused on the run path (tested). |
| N9 template headers | **Fixed**; the headers follow the protocol. |
| N10 stale/unsourced text | **Fixed** (`4398fcd`): 51 → current seed count, the 8/60 source, f1 0/20 scope, zero-answer count in `decision.md`, and the hash command in protocol step 2. |
| N11 online-check joins | **Fixed**; the check requires complete joins. |
| N13 disclosure wording | **Fixed**: "parses, never uses". |
| N14 script untested | **Fixed**: `tests/evaluation/test_analyze_confirm_script.py`. |
| Re-verification | **Dry run v2** (`confirm_dryrun2_*`, clean at `9922743`) exercises every fix end to end and passes, including the relaunch refusal. |
