"""Name -> factory registries so every component is pluggable from YAML configs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

from baleen.core.types import ComponentSpec

T = TypeVar("T")


class RegistryError(KeyError):
    pass


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._factories: dict[str, Callable[..., T]] = {}

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        """Decorator registering a class or factory function under ``name``."""

        def decorator(factory: Callable[..., T]) -> Callable[..., T]:
            if name in self._factories:
                raise RegistryError(f"{self.kind} '{name}' is already registered")
            self._factories[name] = factory
            return factory

        return decorator

    def get(self, name: str) -> Callable[..., T]:
        if name not in self._factories:
            known = ", ".join(sorted(self._factories))
            raise RegistryError(f"unknown {self.kind} '{name}'. Known: [{known}]")
        return self._factories[name]

    def build(self, spec: ComponentSpec, **extra: Any) -> T:
        """Instantiate ``spec.name`` with ``spec.params`` plus any runtime-only ``extra`` kwargs."""
        factory = self.get(spec.name)
        kwargs: dict[str, Any] = dict(spec.params)
        for key, value in extra.items():
            kwargs[key] = value
        return factory(**kwargs)

    def names(self) -> list[str]:
        return sorted(self._factories)

    def __contains__(self, name: object) -> bool:
        return name in self._factories


FAMILIES: Registry[Any] = Registry("environment family")
GENERATORS: Registry[Any] = Registry("generator")
DISCOVERY: Registry[Any] = Registry("discovery method")
REWARD_MODELS: Registry[Any] = Registry("reward model")
POLICIES: Registry[Any] = Registry("policy")
PROBE_STRATEGIES: Registry[Any] = Registry("probe strategy")
