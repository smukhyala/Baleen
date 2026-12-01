"""Import every component module so its registry registrations run.

Each builder agent's modules register themselves on import (``@FAMILIES.register(...)``
and so on). The runner calls ``load_all()`` before building anything from a config.
"""

from __future__ import annotations

import importlib

COMPONENT_MODULES: tuple[str, ...] = (
    # Agent A: environments and system identification
    "baleen.environments.families",
    "baleen.environments.krillion_archive",
    "baleen.identification.probes",
    # Agent B: generators and discovery
    "baleen.generators.random",
    "baleen.generators.ngram",
    "baleen.generators.evolutionary",
    "baleen.generators.discovery",
    "baleen.generators.fixed_baseline",
    # Agent C: reward models and policies
    "baleen.models.reward",
    "baleen.models.uncertainty",
    "baleen.policies.random_policy",
    "baleen.policies.ranking",
    "baleen.policies.greedy",
    "baleen.policies.bandits",
    "baleen.policies.sysid",
)

_LOADED = False


def load_all() -> None:
    """Import all component modules exactly once."""
    global _LOADED
    if _LOADED:
        return
    for name in COMPONENT_MODULES:
        importlib.import_module(name)
    _LOADED = True
