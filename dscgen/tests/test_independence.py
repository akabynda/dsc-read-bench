"""Mutators share core helpers; their tests share non-test helper modules."""
import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def imported_modules(source, package):
    """Static imports and literal dynamic imports, including aliases and relative names."""
    tree = ast.parse(source)
    aliases = {"__import__": "builtins.__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                aliases[name.asname or name.name.split(".")[0]] = name.name if name.asname else name.name.split(".")[0]
                yield node.lineno, name.name
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            yield node.lineno, module
            for name in node.names:
                target = f"{module}.{name.name}"
                aliases[name.asname or name.name] = target
                yield node.lineno, target

    def dotted(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f"{dotted(node.value)}.{node.attr}"
        return ""

    def string(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name) and node.id == "__package__":
            return package
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = string(node.left), string(node.right)
            if left is not None and right is not None:
                return left + right
        return None

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = dotted(node.func)
        if function not in ("importlib.import_module", "builtins.__import__"):
            continue
        keywords = {kw.arg: kw.value for kw in node.keywords}
        name = string(node.args[0] if node.args else keywords.get("name"))
        if name is None:
            continue  # computed module names cannot be resolved without executing the test or mutator
        if function == "importlib.import_module":
            context = string(node.args[1] if len(node.args) > 1 else keywords.get("package")) or package
            yield node.lineno, resolve_name(name, context)
        else:
            level = node.args[4] if len(node.args) > 4 else keywords.get("level")
            level = level.value if isinstance(level, ast.Constant) and isinstance(level.value, int) else 0
            module = resolve_name("." * level + name, package)
            yield node.lineno, module
            fromlist = node.args[3] if len(node.args) > 3 else keywords.get("fromlist")
            if isinstance(fromlist, (ast.List, ast.Tuple)):
                for item in fromlist.elts:
                    member = string(item)
                    if member is not None:
                        yield node.lineno, f"{module}.{member}"


def sibling_imports(paths, package, siblings, allow_self=False):
    violations = set()
    for path in paths:
        for line, target in imported_modules(path.read_text(encoding="utf-8"), package):
            for sibling in siblings:
                module = f"{package}.{sibling}"
                matches = target == module or target.startswith(module + ".") or target.split(".")[0] == sibling
                if matches and not (allow_self and sibling == path.stem):
                    violations.add(f"{path.name}:{line}: {module}")
    return sorted(violations)


def test_runtime_mutators_do_not_import_siblings():
    paths = sorted((ROOT / "mutators").glob("*.py"))
    siblings = {path.stem for path in paths if path.stem != "__init__"}
    violations = sibling_imports(paths, "dscgen.mutators", siblings, allow_self=True)
    assert not violations, "Move shared code to core modules:\n" + "\n".join(violations)


def test_mutator_tests_do_not_import_other_mutator_tests():
    paths = sorted((ROOT / "tests").glob("test_mut*.py"))
    violations = sibling_imports(paths, "dscgen.tests", {path.stem for path in paths})
    assert not violations, "Move shared probes and predicates to test helpers:\n" + "\n".join(violations)


@pytest.mark.parametrize("source", [
    "from .sibling import helper",
    "from . import sibling",
    "from dscgen.mutators import sibling",
    "import dscgen.mutators.sibling as other",
    "def apply():\n    from .sibling import helper",
    "import importlib\nimportlib.import_module('dscgen.mutators.sibling')",
    "import importlib as il\nil.import_module('.sibling', __package__)",
    "from importlib import import_module as load\nload(name='.sibling', package=__package__)",
    "__import__('dscgen.mutators.' + 'sibling')",
    "import builtins as b\nb.__import__('dscgen.mutators', fromlist=['sibling'])",
    "from builtins import __import__ as load\nload('', fromlist=('sibling',), level=1)",
])
def test_import_audit_recognizes_sibling_import_forms(source):
    assert "dscgen.mutators.sibling" in {name for _, name in imported_modules(source, "dscgen.mutators")}


def test_import_audit_resolves_core_imports_without_loading_them():
    source = "from ..shapes import helper\nimport importlib\nimportlib.import_module('..fitting', __package__)"
    modules = {name for _, name in imported_modules(source, "dscgen.mutators")}
    assert "dscgen.shapes" in modules and "dscgen.fitting" in modules
    assert not any(name.startswith("dscgen.mutators.") for name in modules)


@pytest.mark.parametrize("source", [
    "from .test_mut_other import probe",
    "from dscgen.tests import test_mut_other",
    "import test_mut_other as other",
    "from importlib import import_module as load\nload('.test_mut_other', __package__)",
])
def test_import_audit_rejects_sibling_test_imports(tmp_path, source):
    path = tmp_path / "test_mut_mine.py"
    path.write_text(source, encoding="utf-8", newline="\n")
    violations = sibling_imports([path], "dscgen.tests", {"test_mut_mine", "test_mut_other"})
    assert len(violations) == 1 and violations[0].endswith(": dscgen.tests.test_mut_other")
