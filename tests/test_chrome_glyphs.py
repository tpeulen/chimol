"""Every non-ASCII symbol the panel draws is baked into emtk's atlas.

The panel's symbols are literals scattered through its paint methods -- ``▾``
for an open group, ``▸`` for a submenu, ``▴`` for a scroll mark, the transport's
``◀ ■ ▶ ▼``. Where there is no font engine an unbaked one is the atlas
placeholder, so the source is the authority and this is the check.

Literals, not the raw file. An earlier version read every character of the
source and so counted **comments and docstrings** as things the chrome draws:
the window close button was moved from ``×`` to ``x`` precisely *because* the
atlas has no multiplication sign, and the comment recording why then failed
the check on its own. Docstrings are excluded for the same reason; a docstring
is not passed to ``Painter.text``.
"""
from __future__ import annotations

import ast
import json
import pathlib

import chimol
from emtk import font

_GUI = pathlib.Path(chimol.__file__).resolve().parent / "ui" / "gui"


def _drawn_literals(tree: ast.AST) -> set[str]:
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    }
    return {
        char
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
        for char in node.value
        if ord(char) > 127
    }


def test_the_charset_covers_what_the_chrome_draws():
    charset = set(json.loads((font.ATLAS_DIR / "chrome.json").read_text(encoding="utf-8"))["charset"])
    sources = sorted(_GUI.glob("*.py"))
    assert sources, f"no panel sources under {_GUI}"
    used: set[str] = set()
    for path in sources:
        used |= _drawn_literals(ast.parse(path.read_text(encoding="utf-8")))
    assert used <= charset, f"these characters are drawn but not baked: {sorted(used - charset)}"
