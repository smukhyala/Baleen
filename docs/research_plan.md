# Research plan

## Question

Can an agent discover **short, transferable, high-reward strings** for an unknown
language-matching system, using only limited black-box feedback and no access to the answer
space or the matcher implementation?

**Motivation.** In the daily word game Krillion, obscure valid answers score more, and typed
input is autocorrected to valid answers. Nearly meaningless strings (`bonos`, `sonos`,
`ronos`) sometimes autocorrect to unrelated, obscure, high-scoring answers across many
categories. We want to understand that phenomenon and model it. We also want algorithms
that rediscover such behavior independently, in simulation, without circularity.

## Approach

1. **A synthetic benchmark as a first-class contribution.** Environment families differ in
   hidden matching rules, not only in seeds.
   - Natural lexicon: WordNet categories with wordfreq-based obscurity rewards.
   - Labeled synthetic worlds with tunable latent shared structure.
   - Null controls in which universal strings should *not* exist.
2. **Separate budgets.**
   - A *discovery budget* D is spent on training environments (plus validation reranking).
   - A *test budget* K per held-out question is spent separately.
3. **Two evaluation regimes.**
   - *Static transfer*: commit a fixed string list.
   - *Adaptive deployment*: a policy picks from the discovered pool with feedback, carrying
     state across the questions of one held-out environment.
4. **System identification.** Bayesian inference over a discrete grid of 54 matcher
   hypotheses, with diagnostic one-property-at-a-time probes and expected-information-gain
   probe selection. It uses only revealed matches of the agent's own inputs.
5. **An honest statistical protocol.**
   - The held-out environment is the unit of replication, with hierarchical cluster bootstrap CIs.
   - Methods are compared on matched seeds and environments, with equal query budgets.
   - The primary endpoint is pre-registered and secondary comparisons are Holm-corrected.

## Leakage defenses

- Constraint 1 is enforced architecturally:
  - Agent code never holds an environment.
  - `answer_text` is firewalled (static AST test).
  - The taint test checks that byte-identical submissions result when answer text is replaced.
- Categories are split by connected components of shared members, and test members near train
  members are dropped.
- Test environments come from a separate master seed. Tuning (the calibration gate) uses
  train/val only, before the pre-registration commit.
- Selection on train plus fresh reranking on val counters the winner's curse. Train → val → test
  shrinkage is reported.
- Oracles live only in `evaluation/` and are labeled as approximate.

## Session-1 deliverables

Architecture, ≥ 3 environment families, logging and splits, random and evolutionary
generation, a system-identification module, a reward predictor, greedy and uncertainty-aware
policies, a runner, matched-seed comparisons, plots, a results report, an independent audit,
and a roadmap revised from actual results. See `docs/superpowers/plans/2026-11-27-session1.md`.

## Out of scope for session 1

- Character-level neural generators (GRU/transformer) and RL.
- Context-conditioned evolution.
- The prospective real-game tracks. Only ingestion tooling is built.
- **Any automated interaction with the live game, ever.**
