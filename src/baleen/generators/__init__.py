"""Candidate generation in input-string space (Agent B).

Nothing in this package sees answers: generators and discovery methods consume only
answer-free ``Evaluation``s and query through ``DiscoveryAccess``. The fixed known-string
baseline lives in ``fixed_baseline.py`` and is imported only by ``plugins.py`` and
``evaluation/``.
"""
