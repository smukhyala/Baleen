"""Experiment configuration (YAML -> pydantic).

Example (``configs/smoke.yaml``)::

    name: smoke
    root_seed: 1
    test_seed: 1001
    family: {name: f1_fuzzy, params: {}}
    family_grid: [{}]                 # param overrides; one variant each
    partitions: 1
    n_envs: {train: 4, val: 2, test: 4}
    questions_per_env: null           # null = every category of the split
    discovery:
      methods:
        - {name: random_search, params: {generator: uniform}, label: random_uniform}
        - {name: evolution}
      budgets: [500]
      seeds: 2
    reward_model: {name: ensemble, params: {}}
    regime: static                    # or adaptive (then policies are required)
    policies: []
    K: [1, 5, 20]
    n_workers: 4
    taint: false
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from baleen.core.types import ComponentSpec


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LabeledSpec(_Strict):
    """A registry ``ComponentSpec`` plus an optional display label (unique within a list)."""

    name: str
    params: dict[str, Any] = Field(default_factory=dict)
    label: str | None = None

    @property
    def display(self) -> str:
        return self.label if self.label is not None else self.name

    def component(self) -> ComponentSpec:
        return ComponentSpec(name=self.name, params=dict(self.params))

    def version(self) -> str:
        """A stable hash of (name, params), recorded as the policy/method version."""
        payload = json.dumps({"name": self.name, "params": self.params}, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class EnvCounts(_Strict):
    train: int = Field(ge=1)
    val: int = Field(default=0, ge=0)
    test: int = Field(ge=1)


class TemporalSplit(_Strict):
    """``split_mode: temporal`` boundaries (ISO dates): train < val_from <= val < test_from <= test."""

    val_from: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    test_from: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")

    @model_validator(mode="after")
    def _check(self) -> TemporalSplit:
        if not self.val_from < self.test_from:
            raise ValueError("temporal_split.val_from must be before test_from")
        return self


class DiscoveryConfig(_Strict):
    methods: list[LabeledSpec] = Field(min_length=1)
    budgets: list[int] = Field(min_length=1)
    seeds: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _check(self) -> DiscoveryConfig:
        labels = []
        for method in self.methods:
            labels.append(method.display)
        _require_unique(labels, "discovery method label")
        budgets = []
        for budget in self.budgets:
            if budget < 0:
                raise ValueError("discovery budgets must be non-negative")
            budgets.append(str(budget))
        _require_unique(budgets, "discovery budget")
        return self


def _require_unique(values: list[str], what: str) -> None:
    seen: set[str] = set()
    for value in values:
        if value in seen:
            raise ValueError(f"duplicate {what} {value!r}")
        seen.add(value)


def _format_value(value: Any) -> str:
    if type(value) is str:
        return value
    return json.dumps(value, sort_keys=True)


# Fields added after pre-registration (commit 15dcf19) whose DEFAULT value is result-neutral.
_HASH_NEUTRAL_DEFAULTS: dict[str, Any] = {
    "reward_model_phases": ["discovery"],
    "near_duplicate_against": ["train"],
    "split_mode": "components",
    "category_pools": None,
    "test_categories_per_partition": None,
    "seed_scope": "variant",
    "pool_diversity_ngram": None,
    "deployment_rule": "order",
    "temporal_split": None,
}


class ExperimentConfig(_Strict):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    root_seed: int
    test_seed: int
    family: ComponentSpec
    family_grid: list[dict[str, Any]] = Field(default_factory=lambda: [{}], min_length=1)
    partitions: int = Field(default=1, ge=1)
    n_envs: EnvCounts
    questions_per_env: int | None = Field(default=None, ge=1)
    split_fractions: tuple[float, float, float] = (0.7, 0.15, 0.15)
    discovery: DiscoveryConfig
    reward_model: ComponentSpec | None = None
    reward_model_phases: list[Literal["discovery", "rerank"]] = Field(default_factory=lambda: ["discovery"], min_length=1)
    near_duplicate_against: list[Literal["train", "val"]] = Field(default_factory=lambda: ["train"], min_length=1)
    # "pooled": train/val from the dev pool, test = disjoint per-partition slices of a sealed pool
    # "temporal": dated families only; train/val/test by date (temporal_split), test optionally sliced
    split_mode: Literal["components", "pooled", "temporal"] = "components"
    temporal_split: TemporalSplit | None = None
    seed_scope: Literal["variant", "partition"] = "variant"
    category_pools: str | None = None  # JSON with "dev" and "confirmatory" category-id lists
    test_categories_per_partition: int | None = Field(default=None, ge=1)
    regime: Literal["static", "adaptive"]
    policies: list[LabeledSpec] = Field(default_factory=list)
    K: list[int] = Field(min_length=1)
    n_workers: int = Field(default=1, ge=1)
    taint: bool = False
    load_plugins: bool = True
    plugin_modules: list[str] = Field(default_factory=list)
    pool_diversity_radius: int = Field(default=0, ge=0)
    pool_diversity_ngram: int | None = Field(default=None, ge=2)
    deployment_rule: Literal["order", "answer_aware"] = "order"
    oracles: bool = True
    bootstrap_n: int = Field(default=2000, ge=1)
    report_top_n: int = Field(default=20, ge=0)

    @model_validator(mode="after")
    def _check(self) -> ExperimentConfig:
        if self.test_seed == self.root_seed:
            raise ValueError("test_seed must differ from root_seed (separate master branch)")
        k_labels = []
        for k in self.K:
            if k < 0:
                raise ValueError("K values must be non-negative")
            k_labels.append(str(k))
        _require_unique(k_labels, "K")
        policy_labels = []
        for policy in self.policies:
            policy_labels.append(policy.display)
        _require_unique(policy_labels, "policy label")
        if self.split_mode == "pooled" and (self.category_pools is None or self.test_categories_per_partition is None):
            raise ValueError("split_mode 'pooled' needs category_pools and test_categories_per_partition")
        if (self.split_mode == "temporal") != (self.temporal_split is not None):
            raise ValueError("split_mode 'temporal' and temporal_split go together")
        if self.split_mode == "temporal" and self.partitions > 1 and self.test_categories_per_partition is None:
            raise ValueError("split_mode 'temporal' with several partitions needs test_categories_per_partition")
        if self.split_mode == "temporal" and self.category_pools is not None:
            raise ValueError("split_mode 'temporal' does not use category_pools")
        if self.regime == "adaptive" and not self.policies:
            raise ValueError("the adaptive regime needs at least one policy")
        _require_unique(self.variant_labels(), "family_grid variant")
        return self

    def variant_labels(self) -> list[str]:
        labels = []
        for overrides in self.family_grid:
            if not overrides:
                labels.append("base")
                continue
            parts = []
            for key in sorted(overrides):
                parts.append(f"{key}={_format_value(overrides[key])}")
            labels.append(",".join(parts))
        return labels

    def variant_family(self, variant_index: int) -> ComponentSpec:
        params = dict(self.family.params)
        for key, value in self.family_grid[variant_index].items():
            params[key] = value
        return ComponentSpec(name=self.family.name, params=params)

    def config_hash(self) -> str:
        """sha256 of every result-relevant field (``n_workers`` excluded).

        Fields added after the pre-registration commit are left out of the payload while they
        hold their default value, so configs registered earlier keep their registered hashes.
        A non-default value is always hashed.
        """
        data = self.model_dump(mode="json", exclude={"n_workers"})
        for field, default in _HASH_NEUTRAL_DEFAULTS.items():
            if field in data and data[field] == default:
                del data[field]
        payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_yaml(cls, path: Path) -> ExperimentConfig:
        data = yaml.safe_load(Path(path).read_text())
        return cls.model_validate(data)

    def to_yaml(self, path: Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False))
