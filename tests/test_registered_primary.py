"""The primary endpoint must be computed with the exact registered bootstrap settings."""

import ast
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_exp01.py"


def test_primary_uses_registered_seed_and_resamples():
    source = SCRIPT.read_text()
    tree = ast.parse(source)
    constants = {}
    for node in tree.body:
        if type(node) is ast.Assign and len(node.targets) == 1 and type(node.targets[0]) is ast.Name:
            if type(node.value) is ast.Constant:
                constants[node.targets[0].id] = node.value.value
    assert constants["SEED"] == 20261127
    assert constants["N_BOOT"] == 2000
    assert 'contrast(episodes, variant, 2000, 5, "evolution", BASELINE, registered_seed=True)' in source
