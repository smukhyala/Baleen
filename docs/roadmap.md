# Roadmap

> Provisional. This file is rewritten at the end of session 1 based on actual results (Task 19).

## Session 1 (in progress)
- Infrastructure, benchmark families, discovery baselines, reward models, policies, system ID, runner.
- Exp-1 static transfer (H2 primary), Exp-2 adaptive (H3/H4), Exp-3 system-ID recovery, Exp-4 structure analysis (H1).

## Deferred candidates
- Context-conditioned evolutionary search (baseline 6).
- Character-level generative policy: GRU baseline, then a small transformer (baseline 10, H6), compared across char, byte and subword representations, with tokenizer length measured separately from character count.
- RL formulation (REINFORCE / actor-critic), only once bandit baselines are validated and a sequential advantage is plausible.
- A composite acquisition `E[r] + β·σ + γ·EIG` (§8.3).
- A standalone E5 distribution-shift family.
- Budget-aware policies.
- Prospective real-game evaluation: frozen and prequential tracks over manually collected observations.
