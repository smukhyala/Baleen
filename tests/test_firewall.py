"""Static firewall: agent code must not reach answer text, hidden truth, or the known strings.

This enforces spec constraint 1 (never generate candidates from known answers) and the
hidden-state isolation requirement architecturally, by scanning the AST of every module
under ``src/baleen``. A dynamic counterpart lives in ``tests/test_taint.py``.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "baleen"

# Top-level components (first path part under src/baleen) allowed to do each thing.
ANSWER_TEXT_ALLOWED = {"core", "identification", "data", "evaluation"}
TRUTH_IMPORT_ALLOWED = {"core", "environments", "evaluation", "data", "plugins.py"}
FIXED_BASELINE_IMPORT_ALLOWED = {"evaluation", "plugins.py"}
HIDDEN_ACCESSOR_ALLOWED = {"core", "environments", "evaluation"}
AGENT_COMPONENTS = {"generators", "models", "policies", "identification", "analysis", "matching"}
AGENT_FORBIDDEN_IMPORTS = ("baleen.evaluation", "baleen.data")

# Introspection / answer-database channels banned in agent code (review m1). The guard is
# cooperative, not adversarial: it blocks the obvious routes around the name-mangled slots.
INTROSPECTION_MODULES = ("gc", "inspect", "ctypes", "importlib")
ANSWER_DATABASE_MODULES = ("wn", "nltk")  # WordNet would expose the full answer universe
# wordfreq is a public English prior; it may inform system identification (collision-rule
# priors in matching/ and identification/) but never candidate choice.
WORDFREQ_ALLOWED = {"matching", "identification", "environments", "evaluation", "data", "core"}
BANNED_ATTRIBUTES = {"__dict__", "__getstate__", "__getattribute__"}
BANNED_CALLS = {"vars", "__import__"}
# Code that receives Feedback (generators drive discovery, policies observe test feedback) may
# not serialize it wholesale: model_dump()/dict(fb) would expose answer_text indirectly.
SERIALIZATION_BANNED_COMPONENTS = {"generators", "policies"}
SERIALIZATION_ATTRIBUTES = {"model_dump", "model_dump_json", "dict", "json"}
# wordfreq reaches agent code only through matching/ and identification/ (system-ID priors).
WORDFREQ_WRAPPER = "baleen.matching.frequency"
LEXICON_MARKERS = ("data/lexicons", "oewn_categories")

TRUTH_MODULES = ("baleen.core.truth", "baleen.environments")
FIXED_BASELINE_MODULE = "baleen.generators.fixed_baseline"
HIDDEN_ACCESSORS = {"_resolve", "_answer_pool", "_hidden_spec"}
HIDDEN_PREFIXES = ("_EpisodeHandle__", "_DiscoveryAccess__")


def _component(rel_path: str) -> str:
    return rel_path.split("/")[0]


def _module_of(rel_path: str) -> list[str]:
    parts = rel_path[: -len(".py")].split("/")
    return ["baleen", *parts]


def _imported_modules(node: ast.AST, rel_path: str) -> list[str]:
    out: list[str] = []
    if type(node) is ast.Import:
        for alias in node.names:
            out.append(alias.name)
    elif type(node) is ast.ImportFrom:
        base = node.module or ""
        if node.level > 0:
            package = _module_of(rel_path)[:-1]
            keep = len(package) - (node.level - 1)
            prefix = ".".join(package[:keep])
            base = prefix + ("." + base if base else "")
        out.append(base)
        for alias in node.names:
            out.append(base + "." + alias.name)
    return out


def _matches(module: str, target: str) -> bool:
    return module == target or module.startswith(target + ".")


def scan_source(rel_path: str, source: str) -> list[str]:
    """Return a list of human-readable firewall violations for one module."""
    violations: list[str] = []
    component = _component(rel_path)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        for module in _imported_modules(node, rel_path):
            for target in TRUTH_MODULES:
                if _matches(module, target) and component not in TRUTH_IMPORT_ALLOWED:
                    violations.append(f"{rel_path}: imports hidden-truth module {module}")
            if _matches(module, FIXED_BASELINE_MODULE) and component not in FIXED_BASELINE_IMPORT_ALLOWED:
                violations.append(f"{rel_path}: imports the fixed known-string baseline")
            if component in AGENT_COMPONENTS:
                for target in AGENT_FORBIDDEN_IMPORTS:
                    if _matches(module, target):
                        violations.append(f"{rel_path}: agent code imports {module}")
                for target in INTROSPECTION_MODULES + ANSWER_DATABASE_MODULES:
                    if _matches(module, target):
                        violations.append(f"{rel_path}: agent code imports banned module {module}")
                if _matches(module, "wordfreq") and component not in WORDFREQ_ALLOWED:
                    violations.append(f"{rel_path}: candidate-affecting code imports wordfreq")
                if _matches(module, WORDFREQ_WRAPPER) and component not in WORDFREQ_ALLOWED:
                    violations.append(f"{rel_path}: candidate-affecting code imports wordfreq indirectly")

        if component in AGENT_COMPONENTS:
            if type(node) is ast.Attribute and node.attr in BANNED_ATTRIBUTES:
                violations.append(f"{rel_path}:{node.lineno}: agent code uses introspection attribute {node.attr}")
            if component in SERIALIZATION_BANNED_COMPONENTS and type(node) is ast.Attribute and node.attr in SERIALIZATION_ATTRIBUTES:
                violations.append(f"{rel_path}:{node.lineno}: feedback-handling code serializes an object via .{node.attr}")
            if component in SERIALIZATION_BANNED_COMPONENTS and type(node) is ast.Call and type(node.func) is ast.Name and node.func.id == "dict":
                for arg in node.args:
                    if type(arg) is ast.Name and ("feedback" in arg.id.lower() or arg.id.lower() in ("fb", "obs")):
                        violations.append(f"{rel_path}:{node.lineno}: feedback-handling code converts feedback with dict()")
            if type(node) is ast.Call and type(node.func) is ast.Name:
                if node.func.id in BANNED_CALLS:
                    violations.append(f"{rel_path}:{node.lineno}: agent code calls {node.func.id}()")
                if node.func.id == "getattr" and len(node.args) >= 2 and type(node.args[1]) is not ast.Constant:
                    violations.append(f"{rel_path}:{node.lineno}: agent code uses getattr with a computed name")
            if type(node) is ast.Constant and type(node.value) is str:
                for marker in LEXICON_MARKERS:
                    if marker in node.value:
                        violations.append(f"{rel_path}:{node.lineno}: agent code references the hidden lexicon")
        names: list[str] = []
        if type(node) is ast.Attribute:
            names.append(node.attr)
        elif type(node) is ast.Name:
            names.append(node.id)
        elif type(node) is ast.Constant and type(node.value) is str:
            names.append(node.value)
        for name in names:
            if name == "answer_text" and component not in ANSWER_TEXT_ALLOWED:
                violations.append(f"{rel_path}:{getattr(node, 'lineno', '?')}: touches answer_text")
            hidden = name in HIDDEN_ACCESSORS
            for prefix in HIDDEN_PREFIXES:
                if name.startswith(prefix):
                    hidden = True
            if hidden and component not in HIDDEN_ACCESSOR_ALLOWED:
                violations.append(f"{rel_path}:{getattr(node, 'lineno', '?')}: touches hidden accessor {name}")
    return violations


def test_source_tree_respects_firewall():
    violations: list[str] = []
    files = sorted(SRC.rglob("*.py"))
    assert files, "no source files found"
    for path in files:
        rel = path.relative_to(SRC).as_posix()
        violations.extend(scan_source(rel, path.read_text()))
    assert violations == [], "\n".join(violations)


def test_scanner_catches_violations():
    bad = (
        "from baleen.core.truth import MatchTruth\n"
        "import baleen.environments.families\n"
        "from baleen.generators import fixed_baseline\n"
        "from baleen.evaluation import oracle\n"
        "def f(fb, env):\n"
        "    env._resolve('q', 'x')\n"
        "    return fb.answer_text, getattr(fb, 'answer_text')\n"
    )
    violations = scan_source("generators/evil.py", bad)
    joined = "\n".join(violations)
    assert "hidden-truth module baleen.core.truth" in joined
    assert "hidden-truth module baleen.environments" in joined
    assert "fixed known-string baseline" in joined
    assert "agent code imports baleen.evaluation" in joined
    assert "hidden accessor _resolve" in joined
    assert joined.count("touches answer_text") == 2


def test_scanner_catches_introspection_and_answer_databases():
    bad = (
        "import gc\n"
        "import wn\n"
        "from wordfreq import zipf_frequency\n"
        "def f(handle, name):\n"
        "    gc.get_referents(handle)\n"
        "    x = handle.__dict__\n"
        "    y = vars(handle)\n"
        "    z = getattr(handle, name)\n"
        "    return open('data/lexicons/oewn_categories.jsonl')\n"
    )
    joined = "\n".join(scan_source("policies/evil.py", bad))
    assert "banned module gc" in joined
    assert "banned module wn" in joined
    assert "imports wordfreq" in joined
    assert "introspection attribute __dict__" in joined
    assert "calls vars()" in joined
    assert "getattr with a computed name" in joined
    assert "hidden lexicon" in joined
    more = (
        "import importlib\n"
        "from baleen.matching.frequency import zipf\n"
        "def g(feedback, fb):\n"
        "    a = feedback.model_dump()\n"
        "    b = dict(fb)\n"
        "    c = object.__getattribute__(fb, 'x')\n"
        "    return __import__('wn')\n"
    )
    joined2 = "\n".join(scan_source("policies/evil2.py", more))
    assert "banned module importlib" in joined2
    assert "imports wordfreq indirectly" in joined2
    assert "serializes an object via .model_dump" in joined2
    assert "converts feedback with dict()" in joined2
    assert "introspection attribute __getattribute__" in joined2
    assert "calls __import__()" in joined2
    # wordfreq stays allowed as a public prior for system identification
    assert scan_source("matching/frequency.py", "from wordfreq import zipf_frequency\n") == []


def test_scanner_resolves_relative_imports():
    violations = scan_source("policies/x.py", "from ..core.truth import MatchTruth\n")
    assert violations and "baleen.core.truth" in violations[0]


def test_scanner_allows_permitted_components():
    ok = "from baleen.core.truth import MatchTruth\nx = fb.answer_text\n"
    assert scan_source("evaluation/runner.py", ok) == []
    assert scan_source("identification/inference.py", "y = fb.answer_text\n") == []
