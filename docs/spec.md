# Project: Black-Box Adversarial Language Optimization

> Verbatim copy of the project brief supplied by the user on 2026-11-27, with §2.10 rewritten at the
> user's request on 2026-12-01 (the original text is kept below it). This is the authoritative spec;
> `docs/research_plan.md` and `docs/architecture.md` describe how session 1 implements it.

## 1. Mission

Build a machine learning research framework that discovers transferable, high-reward character strings for unknown language-matching systems through limited black-box feedback.

Our initial motivating environment is Krillion, a daily word game in which users receive questions and are rewarded for supplying obscure valid answers.

An interesting empirical observation is that nearly meaningless strings such as `bonos`, `sonos`, and `ronos` can sometimes be autocorrected into unrelated, obscure, high-scoring answers across multiple question categories.

We want to understand this phenomenon, model it, and develop algorithms that independently discover similar behavior.

This is not intended to be an answer lookup engine, a trivia-solving LLM wrapper, or a database of known winning answers.

The project should primarily explore:

- Black-box system identification
- Character-level language modeling
- Adversarial discrete optimization
- Evolutionary search
- Active learning
- Contextual bandits
- Reinforcement learning
- Out-of-distribution generalization
- Query-efficient inference
- Uncertainty estimation

The long-term research question is:

Can an agent discover short, transferable, high-reward strings for an unknown language-matching system without access to its internal answer space or matching implementation?

## 2. Research constraints

These constraints are fundamental.

1. Do not generate candidates by starting with known correct answers and modifying their spelling.
2. Do not reverse engineer tomorrow's answers from historical answer databases.
3. Do not assume access to the true autocorrect implementation.
4. Do not assume that Krillion's autocorrect is implemented using an LLM.
5. Treat all proposed matching rules as hypotheses until experimentally supported.
6. Candidate generation should operate on the input-string space.
7. Known successful strings may be used as explicitly labeled baselines, but the primary discovery experiments must not initialize from them.
8. Training, validation, and test environments must be rigorously separated.
9. All experiments should be reproducible with deterministic seeds.
10. Automated requests to the live game are allowed only with written permission from the game's operator, and only within what that permission covers. The permission is saved verbatim under `docs/authorizations/` before the first automated request. Unless the permission says otherwise, authorized automation:
    - plays archived dives only, never the daily puzzle or anything that counts toward rankings or player statistics;
    - uses the user's own account;
    - sends at most one request every 3 seconds, with a User-Agent that identifies the project;
    - never retries a submission, and stops at the first rate-limit or error response;
    - saves every raw response.

    Without that permission, or outside its scope: do not automate requests to the live game, bypass restrictions, interfere with its infrastructure, or submit automated competitive entries. Use local simulations and manually collected observations.

    *Original text (2026-11-27):* "Do not automate requests to the live game, bypass restrictions, interfere with its infrastructure, or submit automated competitive entries. Use local simulations and authorized or manually collected observations."
11. Do not claim that synthetic-environment results establish performance on the real game.
12. Do not use the character count of a string as a proxy for its tokenizer length without measuring both separately.

## 3. Multi-agent development workflow

Use a supervisor-driven multi-agent development architecture.

Create the following roles as actual development subagents where supported.

### Supervisor agent

Responsibilities:

- Own the project architecture and research objectives.
- Establish interfaces between components.
- Assign tasks and manage dependencies.
- Review implementation decisions.
- Prevent unnecessary complexity.
- Maintain research and engineering milestones.
- Review all experimental claims.
- Resolve disagreements between agents.

### Agent A: System identification

Responsibilities:

- Design configurable black-box environments.
- Implement candidate matching hypotheses.
- Design controlled diagnostic probes.
- Estimate latent matching parameters.
- Evaluate competing explanations of observed behavior.

### Agent B: String discovery

Responsibilities:

- Implement candidate-generation algorithms.
- Develop character-level representations.
- Implement evolutionary optimization.
- Investigate generative language modeling.
- Analyze transferability and adversarial string families.

### Agent C: Adaptive learning

Responsibilities:

- Develop reward predictors.
- Implement uncertainty estimation.
- Build contextual-bandit strategies.
- Implement query-budget-aware decisions.
- Investigate reinforcement-learning formulations.

### Agent D: Experimental infrastructure

Responsibilities:

- Dataset schemas and persistence.
- Train/validation/test separation.
- Experiment runners.
- Metrics and statistical evaluation.
- Visualization and reproducibility.
- Experiment tracking.

### Agent E: Independent research reviewer

Responsibilities:

- Identify data leakage.
- Review assumptions.
- Detect unfair baseline comparisons.
- Challenge experimental conclusions.
- Identify overfitting to simulated environments.
- Verify that results support the claims being made.

The supervisor should coordinate parallel implementation where possible. Use isolated worktrees or branches if needed to prevent conflicting modifications.

Do not let agents introduce incompatible interfaces or independently redesign the entire project.

## 4. Repository structure

Start by inspecting the existing repository. Preserve any relevant existing files.

Use a structure similar to:

```text
project/
├── README.md
├── pyproject.toml
├── CLAUDE.md
├── configs/
├── src/
│   ├── environments/
│   │   ├── base.py
│   │   ├── synthetic.py
│   │   ├── fuzzy_matcher.py
│   │   └── replay.py
│   ├── identification/
│   │   ├── hypotheses.py
│   │   ├── probes.py
│   │   └── inference.py
│   ├── generators/
│   │   ├── random.py
│   │   ├── mutations.py
│   │   ├── evolutionary.py
│   │   ├── ngram.py
│   │   └── character_model.py
│   ├── models/
│   │   ├── features.py
│   │   ├── reward.py
│   │   └── uncertainty.py
│   ├── policies/
│   │   ├── random_policy.py
│   │   ├── greedy.py
│   │   ├── ucb.py
│   │   └── thompson.py
│   ├── data/
│   │   ├── schemas.py
│   │   ├── collection.py
│   │   └── splits.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── baselines.py
│   │   └── runner.py
│   └── training/
├── experiments/
├── tests/
├── scripts/
├── data/
├── results/
└── docs/
    ├── research_plan.md
    ├── architecture.md
    ├── hypotheses.md
    ├── experiment_log.md
    └── roadmap.md
```

Modify this structure if there is a clear engineering reason. Do not create dozens of empty placeholder implementations merely to satisfy the directory structure.

## 5. Formalize the environment

Represent the unknown matching system as:

F(q, x) -> (y, r, f)

Where:

- q is a question or context.
- x is an input character string.
- y is the matched answer, if any.
- r is the resulting reward.
- f represents observable feedback.

Feedback may include:

- Accepted input.
- Rejected input.
- Suggested correction.
- Multiple suggestions.
- Unknown reward.
- Revealed reward.
- Terminal state.

Define a consistent environment interface supporting:

- Resetting an episode.
- Receiving the current context.
- Submitting a candidate string.
- Observing permitted feedback.
- Tracking remaining query budget.
- Ending an episode.
- Recording observations.

Separate exploratory probes from final submissions. Environments should explicitly define whether probes consume budget, reveal suggestions, reveal rewards, or terminate an episode.

The agent must never receive hidden answer pools, alias dictionaries, matcher parameters, or latent rewards as observations.

## 6. Phase A: Black-box system identification

Build the foundation for learning the mechanics of unknown autocorrect systems.

### 6.1 Implement matching hypotheses

Create configurable synthetic environments representing different possible autocorrect mechanisms:

- Levenshtein distance.
- Damerau-Levenshtein distance.
- Weighted character substitutions.
- Keyboard-proximity substitutions.
- Prefix and suffix weighting.
- Length-dependent edit thresholds.
- Plural normalization.
- Whitespace normalization.
- Article removal.
- Case normalization.
- Phonetic similarity.
- Alias-based matching.
- Frequency-prior-based ranking.
- Different collision-resolution mechanisms.

Introduce independently configurable answer names, aliases, and reward assignments.

Different environments should have different hidden matching rules.

Do not make all environments identical except for their random seeds.

### 6.2 Build a diagnostic probe system

Design controlled experiments that vary one property of an input at a time.

For example:

- Substitution versus deletion.
- Transposition versus substitution.
- Beginning versus ending character edits.
- String length.
- Whitespace.
- Plural suffixes.
- Case.
- Repeated characters.
- Character frequency.

The objective is to infer which hypotheses are consistent with the observed feedback.

### 6.3 Maintain uncertainty over matching mechanisms

Start with interpretable approaches:

- Likelihood-based hypothesis ranking.
- Bayesian inference over small discrete hypothesis spaces.
- Parameter estimation.
- Empirical model comparison.

Represent uncertainty rather than prematurely selecting a single correct matcher.

Investigate whether probe selection can maximize expected information gain about the hidden environment.

Measure:

- Matching-rule recovery accuracy.
- Acceptance prediction accuracy.
- Correction prediction accuracy where observable.
- Calibration.
- Number of queries needed to identify relevant rules.

System identification must improve downstream decision-making, not merely produce descriptive plots.

## 7. Phase B: Adversarial string discovery

This is the central generative component.

The model should discover strings through input-space exploration, not through access to possible answers.

### 7.1 Random and statistical baselines

Implement:

- Uniform random character strings.
- Character-frequency-weighted random strings.
- Random strings stratified by length.
- Character n-gram sampling.
- A fixed known-string baseline containing `bonos`, `sonos`, and `ronos`.

Keep the known-string baseline completely separate from independent discovery experiments.

Explore a configurable range of short string lengths rather than assuming five characters are optimal.

### 7.2 Evolutionary optimization

Maintain a population of candidate strings.

Implement mutation operators:

- Character substitution.
- Character insertion.
- Character deletion.
- Character transposition.
- Prefix replacement.
- Suffix replacement.
- Crossover between strings.

Fitness should incorporate observed reward across sampled training contexts.

Investigate:

- Population size.
- Mutation rates.
- Exploration versus exploitation.
- Diversity preservation.
- Transferability across contexts.
- Convergence behavior.

Do not evaluate a candidate exclusively on questions where it has already succeeded.

Preserve families of promising strings instead of allowing the population to collapse prematurely onto one candidate.

### 7.3 Character-level generative modeling

After establishing sufficient training data and simple baselines, implement a small trainable character-level language model.

Consider:

- Character-level autoregressive transformers.
- GRU or LSTM sequence models as simpler baselines.
- Conditional generation using question embeddings.
- Reward-weighted maximum likelihood.
- Policy-gradient fine-tuning when justified.

The generator should produce character sequences directly.

Do not use a large external language model to generate all candidates. We want to understand and train the candidate-generation mechanism ourselves.

Compare:

- Character representations.
- Byte representations.
- Subword tokenization.
- Learned character embeddings.

Investigate whether standard subword tokenizers impose undesirable biases when generating meaningless strings.

### 7.4 Analyze discovered structures

Investigate whether successful strings exhibit:

- Reusable suffixes.
- Reusable prefixes.
- Particular consonant-vowel patterns.
- Dense edit-distance neighborhoods.
- Cross-category transferability.
- Clustering in learned representation spaces.
- Sensitivity to single-character perturbations.

Construct mutation landscapes showing how changing one character affects expected reward.

Do not conclude that a string family is meaningful merely because its members look similar.

## 8. Phase C: Adaptive decision-making

Build a policy that decides which candidate to query given:

- Current question.
- Remaining query budget.
- Previous observations.
- Learned reward predictions.
- Prediction uncertainty.
- System-identification results.

### 8.1 Reward model

Train a model to estimate:

- Probability of acceptance.
- Expected reward conditional on acceptance.
- Expected total reward.
- Probability of a high-scoring result.
- Predictive uncertainty.

Separate acceptance probability from reward conditional on acceptance.

For example:

Expected reward = P(acceptance) × E(reward | acceptance)

Use masked objectives for unavailable reward labels. Do not silently interpret unknown rewards as zero.

Start with interpretable features:

- String length.
- Character counts.
- Character n-grams.
- Vowel/consonant patterns.
- Repeated characters.
- Learned character embeddings.
- Question embeddings.
- String-context interaction features.
- Historical mutation performance.

Evaluate logistic regression, gradient-boosted trees, and small neural networks before introducing larger architectures.

### 8.2 Contextual bandits

Implement and compare:

- Random action selection.
- Greedy expected reward.
- Epsilon-greedy.
- Upper confidence bound.
- Thompson sampling.

The action space consists of generated candidate strings.

The context consists of the current question and observable episode history.

The policy should learn when to exploit promising strings and when to explore uncertain strings.

### 8.3 Active learning

Develop acquisition functions that trade off immediate expected reward against information gain.

Investigate the general objective:

Acquisition score = expected reward + uncertainty bonus + expected information gain

Make each component independently configurable.

Evaluate whether system-identification probes improve future performance enough to justify their query cost.

### 8.4 Reinforcement learning

Only implement more complex RL once simpler adaptive policies have been established.

Consider a partially observable sequential decision process where:

- State includes the question and available interaction history.
- Actions are candidate strings or decisions to terminate.
- Observations are permitted black-box responses.
- Rewards reflect achieved scores and query costs.
- Hidden state includes matching rules and accepted answers.

Potential approaches include:

- REINFORCE.
- Actor-critic methods.
- Reward-weighted policy updates.
- Recurrent policies when observation history matters.

Do not introduce PPO or another heavyweight RL framework merely to claim that the project uses RL.

Demonstrate why the sequential formulation provides value beyond a contextual bandit.

## 9. Synthetic benchmark construction

The synthetic benchmark must be a first-class research contribution.

Build multiple environment families:

### Environment 1: Simple fuzzy matching

Known public vocabulary, hidden answer subsets, simple distance-based matching.

### Environment 2: Hidden aliases

Multiple aliases map to canonical answers. The policy cannot access the alias mapping.

### Environment 3: Heterogeneous matching rules

Matching rules differ across environments or contexts.

### Environment 4: Transferable hidden structure

Certain input-string patterns perform well across multiple unrelated contexts because of shared latent lexical structures.

Do not make the successful patterns directly observable to the policy.

### Environment 5: Distribution shift

Test environments differ from training environments in vocabulary, context, alias distributions, scoring mechanisms, or matching rules.

Use both naturally sourced lexical data with appropriate licensing and clearly labeled synthetic data.

Avoid constructing the entire benchmark around deliberately planted `bonos`-like patterns. That would make the desired conclusion circular.

The system should sometimes fail to find universal strings when universal strings do not exist.

## 10. Data infrastructure

Implement an immutable observation schema.

Record:

- Observation ID.
- Environment ID.
- Episode ID.
- Question ID.
- Question text.
- Timestamp.
- Input string.
- Matched answer, if observable.
- Acceptance status.
- Feedback type.
- Revealed reward, if available.
- Query index.
- Remaining budget.
- Candidate-generation method.
- Policy version.
- Model checkpoint.
- Train/validation/test assignment.
- Whether the observation was synthetic or real.

Support JSONL or Parquet for persistent observations.

Implement validation checks for:

- Duplicate observations.
- Missing labels.
- Invalid rewards.
- Data leakage.
- Impossible query budgets.
- Incorrect episode boundaries.

Build a manual observation ingestion workflow for real-game experiments.

Do not fabricate real observations or infer unknown corrections and present them as ground truth.

## 11. Prospective daily evaluation

Krillion releases new questions through daily dives.

Use this as an opportunity for chronological, out-of-sample evaluation through permitted observation collection.

For each evaluation day:

1. Freeze the current model checkpoint.
2. Record a timestamped prediction manifest.
3. Generate candidates without consulting the day's answer lists.
4. Record authorized or manual observations.
5. Evaluate against the observations actually collected.
6. Reveal or ingest additional historical information only after the evaluation is finalized.
7. Update the model for subsequent days when appropriate.

Maintain two tracks:

- Frozen-model evaluation: the same checkpoint across multiple days.
- Prequential evaluation: update using previous days, then evaluate on the next day.

Do not retroactively alter predictions.

Do not claim statistical independence between questions from the same day or repeated categories without investigating those dependencies.

The real-game evaluation is a secondary external-validity check. The project must remain scientifically useful even if live-game experimentation is too restricted to support substantial data collection.

## 12. Evaluation metrics

Track:

- Acceptance rate.
- Average reward per episode.
- Average reward per query.
- High-reward success rate.
- Best observed reward within a fixed budget.
- Query efficiency.
- Cumulative regret when an oracle is available in simulation.
- Reward-prediction calibration.
- Transferability across unseen questions.
- Transferability across unseen categories.
- Transferability across unseen matching mechanisms.
- Candidate diversity.
- Sensitivity to input mutations.
- System-identification accuracy.

Use matched random seeds and equal query budgets for algorithm comparisons.

Include confidence intervals and variation across environments.

Where possible, report held-out results across independently generated environments, rather than treating every query as an independent experimental replicate.

## 13. Required baseline comparisons

Compare the following systems:

1. Uniform random search.
2. Frequency-weighted random search.
3. Character n-gram search.
4. Fixed known-string baseline.
5. Unconditional evolutionary search.
6. Context-conditioned evolutionary search.
7. Evolutionary search plus learned reward prediction.
8. Reward prediction plus adaptive exploration.
9. Adaptive exploration plus system identification.
10. Character-level generative policy, once sufficient training data exists.

The main comparison should isolate the contribution of each component.

Perform ablations removing:

- Question conditioning.
- Learned reward prediction.
- Uncertainty estimation.
- System identification.
- Adaptive exploration.
- Mutation diversity.
- Generative modeling.

All methods must receive comparable information and query budgets.

## 14. Research hypotheses

Test the following hypotheses without assuming they are true.

H1: Successful adversarial strings occupy nonuniform regions of character space.

H2: Evolutionary optimization discovers more transferable high-reward strings than random search under equal query budgets.

H3: Learned reward models improve candidate selection in unseen contexts.

H4: Adaptive exploration improves query efficiency relative to fixed candidate rankings.

H5: System-identification information improves downstream policy performance under matching-rule uncertainty.

H6: Character-level generative models generalize better to adversarial string discovery than conventional subword-based generation.

H7: Context conditioning is useful in some environment families but may harm generalization in others.

H8: Strong synthetic benchmark performance does not necessarily transfer to real-world matching systems.

Document negative results. Do not optimize experiments around proving every hypothesis correct.

## 15. Engineering requirements

Use Python with a clean, typed, modular architecture.

Prefer:

- NumPy
- SciPy
- scikit-learn
- PyTorch
- RapidFuzz
- Pydantic
- Polars or pandas
- Matplotlib
- pytest

Use local CPU execution for the initial experiments. Make neural training compatible with GPU or Apple MPS acceleration when appropriate.

Use lightweight experiment tracking through structured configuration files and local artifacts.

Do not require cloud infrastructure or paid API calls for the MVP.

Add tests for:

- Deterministic environments.
- Matching-rule implementations.
- Query-budget enforcement.
- Mutation validity.
- Reward calculation.
- Data separation.
- Missing feedback.
- Reproducible experiments.
- Hidden-state isolation.

Use Git commits at coherent milestones.

## 16. Initial implementation scope

For this first development session, do not attempt to finish every research direction.

Complete the following:

1. Inspect the repository.
2. Write the research plan and architectural specification.
3. Establish the Python package and dependency configuration.
4. Define environment, generator, reward-model, and policy interfaces.
5. Implement at least three distinct synthetic environment families.
6. Implement observation logging and reproducible dataset splits.
7. Implement random string generation.
8. Implement evolutionary string generation.
9. Implement a basic matching-hypothesis identification module.
10. Implement an initial reward predictor.
11. Implement greedy and uncertainty-aware candidate-selection policies.
12. Build an experiment runner with configurable query budgets.
13. Run initial matched-seed baseline comparisons.
14. Produce plots and an experimental results report.
15. Run all tests.
16. Have the independent reviewer audit the implementation and experimental design.
17. Update the roadmap based on actual results.

Do not implement the full transformer or complex RL system until the initial experimental infrastructure has been validated.

## 17. Required end-of-session deliverables

At the end of the session, provide:

- Repository structure.
- Explanation of the implemented architecture.
- Components completed and tested.
- Commands to reproduce the experiments.
- Initial numerical results.
- Plots of reward versus query budget.
- Examples of independently discovered strings.
- Evidence of generalization or lack thereof.
- System-identification results.
- Known limitations.
- Any detected data leakage risks.
- Recommended next experiment.
- Clear explanation of why that experiment should be next.

Do not invent numerical results.

If a component fails, document the failure and preserve the reproducible evidence.

The objective is to establish a credible experimental foundation, not to maximize the amount of code written.

Begin by inspecting the repository, establishing the supervisor and agent responsibilities, and implementing the initial research infrastructure. Then execute the first experiments rather than stopping after producing a plan.
