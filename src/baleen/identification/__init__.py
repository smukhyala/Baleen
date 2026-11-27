"""System identification: hypothesis grid, diagnostic probes, Bayesian posterior, EIG, trials.

Agent-side code: it sees only ``Feedback`` from episode handles (answer text is allowed here,
for hypothesis inference) and simulates hypotheses with ``baleen.matching``. It never imports
hidden truth or environments.
"""
