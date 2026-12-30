"""Isolation retains engine globals without starting another interpreter."""
from __future__ import annotations

import importlib
import sys

import pytest

from chimol.hosts.notebook.runtime import ModuleNamespace, NamespaceProxy


@pytest.fixture
def contexts(tmp_path):
    package = "notebook_namespace_sample"
    contexts = []
    for label in ("first", "second"):
        root = tmp_path / label
        module = root / package
        module.mkdir(parents=True)
        (module / "__init__.py").write_text('''
items = []
class Model:
    def append(self, item):
        from .label import NAME
        items.append(NAME + item)
        return items
    def values(self):
        return items
''', encoding="utf-8")
        (module / "label.py").write_text(f"NAME = {label!r}\n", encoding="utf-8")
        contexts.append(ModuleNamespace(str(root), packages=(package,), shared=()))
    return package, contexts


def model(package, context):
    with context.active():
        return NamespaceProxy(context, importlib.import_module(package).Model())


def test_globals_and_late_imports_remain_separate(contexts):
    package, (first, second) = contexts
    a, b = model(package, first), model(package, second)
    a.append("-a")
    b.append("-b")
    assert list(a.values()) == ["first-a"]
    assert list(b.values()) == ["second-b"]
    assert package not in sys.modules
    first.close()
    b.append("-c")
    assert list(b.values()) == ["second-b", "second-c"]
    with pytest.raises(RuntimeError, match="disposed"):
        a.values()


def test_exceptions_and_nested_calls_restore_the_previous_imports(contexts):
    package, (first, second) = contexts
    before = sys.path[:]
    with first.active():
        own_module = importlib.import_module(package)
        with first.active():
            assert sys.modules[package] is own_module
        with pytest.raises(RuntimeError, match="busy"), second.active():
            pass
        assert sys.modules[package] is own_module
    with pytest.raises(ValueError), second.active():
        importlib.import_module(package)
        raise ValueError("test")
    assert package not in sys.modules
    assert sys.path == before


def test_iterating_a_result_does_not_hold_the_other_viewer(contexts):
    package, (first, second) = contexts
    a, b = model(package, first), model(package, second)
    a.append("-a")
    a.append("-b")
    iterator = iter(a.values())
    assert next(iterator) == "first-a"
    b.append("-c")
    assert next(iterator) == "first-b"
    assert list(b.values()) == ["second-c"]
