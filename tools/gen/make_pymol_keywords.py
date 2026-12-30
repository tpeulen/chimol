"""Regenerate ``chimol/commands/pymol_keywords.py`` from PyMOL's own command table.

PyMOL's command language is defined by two things in ``modules/pymol``: the
keyword table in ``keywords.py`` (command name -> function + parse mode) and the
Python signature of each function, whose parameter names and order *are* the
argument syntax -- ``show sticks, resn LYS`` and
``show representation=sticks, selection=resn LYS`` are the same call because
``viewing.show(representation, selection)`` says so.

So the table is generated, not re-typed: this script reads ``keywords.py``,
resolves each function through ``api.py``'s import map to the module that
defines it, and records the parse mode and the parameter list. Run it against a
PyMOL source checkout::

    python tools/gen/make_pymol_keywords.py pymol-open-source \
        > chimol/commands/pymol_keywords.py

Nothing is imported from PyMOL (it needs its C extension); everything is read
with ``ast``. The output is checked in so chimol needs no PyMOL at runtime.
``tests/test_pymol_command_syntax.py`` holds chimol's commands to it.
"""

from __future__ import annotations

import ast
import pathlib
import pprint
import re
import sys

#: Parameters that are plumbing, not syntax.
_PLUMBING = {"self", "_self", "self_cmd"}


def _functions(path: pathlib.Path) -> dict[str, ast.FunctionDef]:
    """Every function defined at module level or inside PyMOL's ``if True:`` block."""
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    found: dict[str, ast.FunctionDef] = {}

    def visit(body):
        for node in body:
            if isinstance(node, ast.FunctionDef):
                found[node.name] = node
            elif isinstance(node, (ast.If, ast.Try)):
                visit(node.body)
                visit(getattr(node, "orelse", []))

    visit(tree.body)
    return found


def _params(fn: ast.FunctionDef) -> list[tuple[str, str | None]]:
    """``[(name, default-source or None)]`` for the positional and keyword parameters."""
    a = fn.args
    positional = a.posonlyargs + a.args
    defaults = [None] * (len(positional) - len(a.defaults)) + [ast.unparse(d) for d in a.defaults]
    out = [(p.arg, d) for p, d in zip(positional, defaults)]
    for p, d in zip(a.kwonlyargs, a.kw_defaults):
        out.append((p.arg, None if d is None else ast.unparse(d)))
    return [(n, d) for n, d in out if n not in _PLUMBING]


def _api_map(pm: pathlib.Path) -> dict[str, str]:
    """name -> module, from ``api.py``'s ``from .module import a, b`` lines (last wins)."""
    tree = ast.parse((pm / "api.py").read_text())
    names: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            for alias in node.names:
                names[alias.asname or alias.name] = node.module
    return names


def main(root: str) -> str:
    pm = pathlib.Path(root) / "modules" / "pymol"
    version = re.search(
        r'_PyMOL_VERSION "([^"]+)"', (pathlib.Path(root) / "layer0" / "Version.h").read_text()
    ).group(1)
    src = (pm / "keywords.py").read_text()
    table = re.findall(
        r"'([^']+)'\s*:\s*\[\s*self_cmd\.([\w.]+)\s*,[^,]*,[^,]*,[^,]*,\s*parsing\.(\w+)", src
    )
    api = _api_map(pm)
    cache: dict[str, dict[str, ast.FunctionDef]] = {}

    def lookup(dotted: str):
        parts = dotted.split(".")
        if len(parts) == 2:
            module, name = parts
        else:
            name = parts[0]
            module = api.get(name, "cmd")
        def defined_in(mod):
            path = pm / f"{mod}.py"
            if not path.is_file():
                return None
            if mod not in cache:
                cache[mod] = _functions(path)
            return cache[mod].get(name)

        fn = defined_in(module)
        if fn is None and len(parts) == 1:
            # cmd.py pulls a few names in directly (``from .commanding import
            # alias``, ``from .feedingback import *``) rather than through api.py.
            for path in sorted(pm.glob("*.py")) + sorted(pm.glob("*/__init__.py")):
                mod = path.stem if path.stem != "__init__" else path.parent.name
                if mod in ("cmd", "keywords") or path.stem == "__init__":
                    continue
                fn = defined_in(mod)
                if fn is not None:
                    module = mod
                    break
        return module, fn

    keywords: dict[str, dict] = {}
    for key, func, mode in table:
        module, fn = lookup(func)
        entry = {"mode": mode, "function": f"{module}.{func.split('.')[-1]}"}
        if fn is not None and mode != "PYTHON":
            entry["params"] = _params(fn)
            entry["varargs"] = bool(fn.args.vararg or fn.args.kwarg)
        keywords[key] = entry

    # keywords.fix_dict: the British spellings and the legacy names.
    aliases = dict(re.findall(r"keyword\['(\w+)'\]\s*=\s*keyword\['(\w+)'\]", src))

    body = pprint.pformat(keywords, width=100, sort_dicts=True)
    counts = (
        f"{len(keywords)} keywords "
        f"({sum(1 for k in keywords if not k.startswith('_'))} public), "
        f"{len(aliases)} aliases, PyMOL {version}."
    )
    return (
        '"""PyMOL\'s command keyword table. **Generated -- do not edit by hand.**\n\n'
        "Transcribed from ``modules/pymol/keywords.py`` and the signatures of the\n"
        "functions it names, by ``tools/gen/make_pymol_keywords.py``. The parameter\n"
        "names and order are PyMOL's argument syntax; the mode is its parse mode\n"
        "(``LEGACY`` accepts ``set a=b`` for ``set a, b``; ``LITERAL1``/``LITERAL2``\n"
        "take the rest of the line verbatim; ``PYTHON`` hands the line to Python).\n\n"
        f"{counts}\n"
        '"""\n\n'
        f"PYMOL_VERSION = {version!r}\n\n"
        f"KEYWORDS: dict[str, dict] = {body}\n\n"
        f"ALIASES: dict[str, str] = {pprint.pformat(aliases, sort_dicts=True)}\n"
    )


if __name__ == "__main__":
    sys.stdout.write(main(sys.argv[1] if len(sys.argv) > 1 else "pymol-open-source"))
