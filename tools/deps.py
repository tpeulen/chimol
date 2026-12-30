#!/usr/bin/env python
"""The import graph of ``chimol``, and the layering it must respect.

``python tools/deps.py`` prints the subpackage graph; ``--check`` exits
non-zero on an edge outside ``LAYERS`` that is not in the frozen baseline,
or on an import cycle that is not in the baseline; ``--write-baseline``
freezes today's extra edges and cycles into ``tools/import_graph_baseline.json``
(the baseline may only shrink -- ``test_layering.py`` in the chisurf test dir
asserts both directions).

Only **module-scope** imports count (an import inside a function is a
deliberate late binding and cannot form an import-time cycle). ``TYPE_CHECKING``
blocks are ignored.

The layer table names first-level subpackages (``chimol.core`` -> ``core``);
root modules (``chimol.cli``) are the layer ``root``. A package may import
itself and anything listed for it. ``hosts`` may import everything.
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "chimol"
BASELINE = ROOT / "tools" / "import_graph_baseline.json"

#: The target layering. Keys are first-level subpackages; values are what
#: they may import (besides themselves and the standard library / third
#: parties). ``root`` = modules directly under ``chimol/`` (``__init__``,
#: ``__main__``, ``cli``, ``repl``).
LAYERS: dict[str, set[str]] = {
    "emtk": set(),
    # chimol/i18n.py: the tr() partial every layer shows text through. A leaf on emtk.i18n.
    "i18n": {"emtk"},
    "analysis": set(),
    "geometry": {"analysis", "i18n"},
    "core": {"analysis", "geometry", "render", "emtk", "io", "i18n"},   # render.scene/pack are leaves; io for hierarchy/atoms while it settles
    "render": {"core", "geometry", "emtk", "i18n"},
    "io": {"core", "analysis", "geometry", "i18n"},
    "ui": {"emtk", "core", "io", "render", "analysis", "geometry", "i18n"},   # analysis/geometry: the wizards' machines
    "viewport": {"core", "render", "ui", "emtk", "hosts", "i18n"},
    "commands": {"core", "ui", "io", "render", "geometry", "analysis", "emtk", "plugins", "viewport", "hosts", "i18n"},
    "plugins": {"core", "ui", "commands", "io", "render", "geometry", "analysis", "emtk", "hosts", "viewport", "i18n"},
    "hosts": {"*"},
    # chimol.agent: the session API, MCP server and window bridge. A host for
    # programs, so it sits where the hosts do.
    "agent": {"*"},
    "testing": {"*"},
    "data": set(),
    "root": {"*"},
}


def module_name(path: pathlib.Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _runtime_body(tree: ast.Module):
    """Top-level statements outside ``if TYPE_CHECKING:``, descending into try/if."""
    def walk(stmts):
        for node in stmts:
            if isinstance(node, ast.If):
                test = node.test
                is_tc = (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                    isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
                )
                if is_tc:
                    yield from walk(node.orelse)
                    continue
                yield from walk(node.body)
                yield from walk(node.orelse)
            elif isinstance(node, ast.Try):
                yield from walk(node.body)
                for handler in node.handlers:
                    yield from walk(handler.body)
                yield from walk(node.orelse)
                yield from walk(node.finalbody)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                yield node
    yield from walk(tree.body)


def graph() -> dict[str, set[str]]:
    """Module -> set of chimol modules it imports at module scope."""
    edges: dict[str, set[str]] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        name = module_name(path)
        pkg = name if path.name == "__init__.py" else name.rpartition(".")[0]
        tree = ast.parse(path.read_text())
        targets: set[str] = set()
        for node in _runtime_body(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith("chimol"):
                        targets.add(a.name)
            else:
                if node.level:
                    parts = pkg.split(".")
                    base = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
                    base = ".".join(base + ([node.module] if node.module else []))
                else:
                    base = node.module or ""
                if not base.startswith("chimol"):
                    continue
                for a in node.names:
                    targets.add(f"{base}.{a.name}")
                targets.add(base)
        edges[name] = targets
    return edges


def layer_of(module: str) -> str:
    if module == "chimol.i18n":
        return "i18n"
    parts = module.split(".")
    return parts[1] if len(parts) > 2 or (len(parts) == 2 and (PACKAGE / parts[1]).is_dir()) else "root"


def subpackage_edges(g: dict[str, set[str]]) -> set[tuple[str, str]]:
    known = set(g)
    out = set()
    for src, targets in g.items():
        a = layer_of(src)
        for t in targets:
            # resolve `pkg.name` where name is an attribute, not a module
            while t and t not in known and "." in t:
                t = t.rpartition(".")[0]
            if not t or t == "chimol":
                continue
            b = layer_of(t)
            if a != b:
                out.add((a, b))
    return out


def cycles(g: dict[str, set[str]]) -> list[frozenset[str]]:
    """Strongly connected components of size > 1 (Tarjan), module level."""
    known = set(g)

    def resolve(t: str) -> str | None:
        while t and t not in known and "." in t:
            t = t.rpartition(".")[0]
        return t if t in known else None

    adj = {m: {r for r in (resolve(t) for t in ts) if r and r != m} for m, ts in g.items()}
    index = {}
    low = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    out: list[frozenset[str]] = []
    counter = [0]

    def strong(v: str) -> None:
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj.get(v, ()):
            if w not in index:
                strong(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = set()
            while True:
                w = stack.pop()
                on_stack.discard(w)
                comp.add(w)
                if w == v:
                    break
            if len(comp) > 1:
                out.append(frozenset(comp))

    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
    for v in sorted(g):
        if v not in index:
            strong(v)
    return out


def violations(edges: set[tuple[str, str]]) -> set[tuple[str, str]]:
    bad = set()
    for a, b in edges:
        allowed = LAYERS.get(a, set())
        if "*" in allowed or b in allowed:
            continue
        bad.add((a, b))
    return bad


def load_baseline() -> dict:
    if BASELINE.exists():
        return json.loads(BASELINE.read_text())
    return {"extra_edges": [], "cycles": []}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--edges", action="store_true", help="print the subpackage edges")
    args = ap.parse_args(argv)
    g = graph()
    edges = subpackage_edges(g)
    bad = violations(edges)
    cyc = cycles(g)
    if args.edges or not (args.check or args.write_baseline):
        for a, b in sorted(edges):
            flag = "  !!" if (a, b) in bad else ""
            print(f"{a:10s} -> {b}{flag}")
        print(f"\n{len(g)} modules, {len(edges)} subpackage edges, {len(bad)} outside LAYERS, {len(cyc)} import cycles")
        for c in cyc:
            print("  cycle:", ", ".join(sorted(c)))
    if args.write_baseline:
        BASELINE.write_text(json.dumps({
            "extra_edges": sorted([list(e) for e in bad]),
            "cycles": sorted([sorted(c) for c in cyc]),
        }, indent=1) + "\n")
        print(f"baseline written: {len(bad)} extra edges, {len(cyc)} cycles")
        return 0
    if args.check:
        base = load_baseline()
        allowed_extra = {tuple(e) for e in base["extra_edges"]}
        base_cycles = {frozenset(c) for c in base["cycles"]}
        new_bad = bad - allowed_extra
        stale = allowed_extra - bad
        new_cycles = [c for c in cyc if c not in base_cycles]
        stale_cycles = [c for c in base_cycles if c not in set(cyc)]
        ok = True
        for a, b in sorted(new_bad):
            print(f"NEW layering violation: {a} -> {b}")
            ok = False
        for a, b in sorted(stale):
            print(f"stale baseline entry (delete it): {a} -> {b}")
            ok = False
        for c in new_cycles:
            print("NEW import cycle:", ", ".join(sorted(c)))
            ok = False
        for c in stale_cycles:
            print("stale baseline cycle (delete it):", ", ".join(sorted(c)))
            ok = False
        print("layering OK" if ok else "layering FAILED")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
