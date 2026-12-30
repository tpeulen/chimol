"""``chimol.core`` never imports from ``chimol.hosts``.

The hosts (the desktop window, the browser page, the notebook) build on the
core; the core must not reach back into them. This reads the
import statements -- including the lazy ones inside functions -- rather than
grepping, so a docstring that mentions a host does not count. ``TYPE_CHECKING``
imports are allowed: they never execute.
"""

from __future__ import annotations

import ast
import pathlib

import chimol

PACKAGE = pathlib.Path(chimol.__file__).resolve().parent
CORE = PACKAGE / "core"


def _type_checking_nodes(tree: ast.AST) -> set[int]:
    """ids of every node under an ``if TYPE_CHECKING:`` block."""
    skipped: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test = node.test
            name = test.id if isinstance(test, ast.Name) else getattr(test, "attr", None)
            if name == "TYPE_CHECKING":
                for child in node.body:
                    skipped.update(id(sub) for sub in ast.walk(child))
    return skipped


def _host_imports(path: pathlib.Path) -> list[str]:
    """The ``chimol.hosts`` modules *path* imports, resolved to absolute names."""
    package = ".".join(("chimol",) + path.relative_to(PACKAGE).parent.parts)
    return _host_imports_in(path.read_text(encoding="utf-8"), package)


def _host_imports_in(source: str, package: str) -> list[str]:
    """The ``chimol.hosts`` modules *source*, a module of *package*, imports."""
    tree = ast.parse(source)
    skipped = _type_checking_nodes(tree)
    found = []
    for node in ast.walk(tree):
        if id(node) in skipped:
            continue
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            names = [module] + [f"{module}.{alias.name}" for alias in node.names]
        else:
            continue
        found += [n for n in names if n == "chimol.hosts" or n.startswith("chimol.hosts.")]
    return found


def test_core_does_not_import_hosts():
    offenders = {
        str(path.relative_to(PACKAGE)): imports
        for path in sorted(CORE.rglob("*.py"))
        if (imports := _host_imports(path))
    }
    assert not offenders, f"chimol.core reaches into chimol.hosts: {offenders}"


def test_the_stand_ins_live_in_core():
    from chimol.core import toolkit
    from chimol.core.viewer import Viewer

    assert issubclass(Viewer, toolkit.HeadlessWidget)
    assert not (PACKAGE / "hosts" / "toolkit.py").exists()


def test_the_guard_sees_a_lazy_relative_import_and_skips_type_checking():
    """The resolver itself: a relative import from core into hosts is caught."""
    source = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n    from ...hosts.base import HostServices\n"
        "def f():\n    from ...hosts.base import ViewerHost\n"
    )
    assert _host_imports_in(source, "chimol.core.viewer") == [
        "chimol.hosts.base",
        "chimol.hosts.base.ViewerHost",
    ]
