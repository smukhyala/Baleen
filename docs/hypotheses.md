# Hypotheses and pre-registration

Every hypothesis is tested, not assumed. Negative results are reported as results. The
operationalizations below fix *what would count as evidence* before any test-split run.

## Operationalizations (session 1)

| ID | Hypothesis (spec §14) | Session-1 operationalization | Status |
|---|---|---|---|
| H1 | Successful strings occupy nonuniform regions of character space | Compare top-pool strings with length-matched uniform random strings: suffix/prefix n-gram enrichment (binomial test, Holm), CV-pattern distribution, edit-neighborhood density. Run the universal-claim test (below) with its false-claim rate on null worlds. | Exploratory |
| H2 | Evolution finds more transferable high-reward strings than random under equal budgets | **Primary endpoint**, below. Secondary: the same contrast at other K/D, families and generators. | **Pre-registered** |
| H3 | Learned reward models improve candidate selection in unseen contexts | Adaptive regime, same pool: model-prior policies vs. the empirical-prior ranking on held-out categories. | Exploratory (preliminary) |
| H4 | Adaptive exploration beats fixed rankings on query efficiency | Adaptive regime: greedy / ε-greedy / UCB / Thompson vs. `fixed_ranking`, at equal K per question. | Exploratory |
| H5 | System-ID information improves downstream decisions | Stretch (Exp-5): EIG-probe arm vs. no-probe and random-probe arms at equal total K, with the f1 falsification control. | Stretch / next |
| H6 | Char-level generators generalize better than subword-based | Not tested in session 1 (no generative model yet). | Deferred |
| H7 | Context conditioning helps in some families and hurts in others | Preliminary only: reward model `use_context=True` vs. `False`, per family. | Exploratory (preliminary) |
| H8 | Synthetic performance need not transfer to real systems | Untestable without real observations. Only the ingestion and frozen-manifest tooling is built. | Untestable now |

## Universal-string criterion (pre-registered)

A string is **universal** if both hold on validation environments:
- The lower bound of its 95% Wilson CI for cross-category acceptance rate exceeds the 95th
  percentile of the acceptance rate of length-matched uniform random strings.
- That percentile is computed on the same validation environments.

"No universal strings found" is a valid outcome. We report:
- the false-claim rate on null worlds: `f4_latent` with `p_shared = 0`, and `f1_strict`
- the detection rate as a function of `p_shared`

## Primary endpoint (DRAFT; finalized and committed before any test-split run in Task 12)

- **Contrast:** Δ = mean `episode_score(evolution) − episode_score(random_search[uniform])`.
- **Setting:** static-transfer regime, K = 5 submissions per question, discovery budget D = 2000.
- **Families:** `f1_fuzzy` and `f4_latent` (`p_shared = 0.4`), each tested separately.
- **Pairing:** methods are paired on identical test environments; the unit is the held-out
  environment (natural families) or the world (f4).
- **CI:** 95% hierarchical cluster bootstrap (partition → environment, 2000 resamples).
- **Multiplicity:** Holm correction across the two families.
- **Decision rule:** H2 is supported in a family if its Holm-adjusted two-sided CI excludes 0
  with Δ > 0. It is contradicted if the CI excludes 0 with Δ < 0. Otherwise it is inconclusive.
- **Everything else is exploratory.**
