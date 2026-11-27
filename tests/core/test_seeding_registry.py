import os
import subprocess
import sys

import pytest

from baleen.core.registry import Registry, RegistryError
from baleen.core.seeding import derive_seed, make_rng, stable_hash, stable_hex
from baleen.core.types import ComponentSpec


def test_derive_seed_is_deterministic_and_key_sensitive():
    assert derive_seed(1, "a", 2) == derive_seed(1, "a", 2)
    assert derive_seed(1, "a", 2) != derive_seed(1, "a", 3)
    assert derive_seed(1, "a") != derive_seed(2, "a")
    assert derive_seed(1, "ab") != derive_seed(1, "a", "b")


def test_make_rng_streams_reproduce():
    a = make_rng(7, "x").random(5)
    b = make_rng(7, "x").random(5)
    assert (a == b).all()


def test_derive_seed_stable_across_processes():
    code = (
        "from baleen.core.seeding import derive_seed, stable_hash, stable_hex;"
        "print(derive_seed(3, 'k', 1), stable_hash('abc', 2), stable_hex('z'))"
    )
    outputs = []
    for hashseed in ("0", "1"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hashseed
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
        outputs.append(result.stdout.strip())
    assert outputs[0] == outputs[1]
    expected = f"{derive_seed(3, 'k', 1)} {stable_hash('abc', 2)} {stable_hex('z')}"
    assert outputs[0] == expected


def test_registry_build_passes_params_and_extras():
    registry: Registry[dict] = Registry("thing")

    @registry.register("pair")
    def make_pair(a: int, b: int = 0) -> dict:
        return {"a": a, "b": b}

    built = registry.build(ComponentSpec(name="pair", params={"a": 1}), b=2)
    assert built == {"a": 1, "b": 2}
    assert "pair" in registry
    assert registry.names() == ["pair"]


def test_registry_build_unknown_name_raises():
    registry: Registry[object] = Registry("thing")
    with pytest.raises(RegistryError):
        registry.build(ComponentSpec(name="missing"))


def test_registry_duplicate_registration_raises():
    registry: Registry[object] = Registry("thing")
    registry.register("x")(object)
    with pytest.raises(RegistryError):
        registry.register("x")(object)
