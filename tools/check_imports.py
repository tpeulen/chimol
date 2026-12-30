#!/usr/bin/env python
"""Import every ``chimol`` module -- twice: as it is, and with Qt unimportable.

The first pass proves the tree is whole after a move (every module imports).
The second proves that chimol stays without a GUI toolkit: with a meta-path
finder that refuses ``qtpy``/``PyQt*``/``PySide*``, no module may fail.

    python tools/check_imports.py

Runs each pass in a subprocess so a poisoned ``sys.modules`` cannot leak
between them. Exit status is non-zero on any failure.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "chimol"

_CHILD = r'''
import importlib, json, os, sys, traceback
block = sys.argv[1] == "block"
names = json.loads(sys.stdin.read())
if block:
    class _NoQt:
        def find_spec(self, fullname, path=None, target=None):
            root = fullname.split(".")[0]
            if root in ("qtpy", "PyQt5", "PyQt6", "PySide2", "PySide6"):
                raise ImportError(f"{root} is blocked")
            return None
    sys.meta_path.insert(0, _NoQt())
os.environ.setdefault("CHIMOL_CANVAS", "offscreen")
failed = {}
for name in names:
    try:
        importlib.import_module(name)
    except BaseException as exc:  # noqa: BLE001
        failed[name] = f"{type(exc).__name__}: {exc}"
print(json.dumps(failed))
'''


def modules() -> list[str]:
    out = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(ROOT).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if parts[-1] == "__main__":
            continue
        out.append(".".join(parts))
    return out


def run(names: list[str], block: bool) -> dict[str, str]:
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, "block" if block else "plain"],
        input=json.dumps(names), capture_output=True, text=True, cwd=str(ROOT),
    )
    if proc.returncode != 0:
        print(proc.stdout[-2000:], proc.stderr[-4000:])
        raise SystemExit("the import child died")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def report(failed: dict[str, str], bad: str, good: str) -> bool:
    if not failed:
        print(good)
        return True
    print(f"{len(failed)} modules {bad}:")
    for name, err in sorted(failed.items()):
        print(f"  {name}: {err[:200]}")
    return False


def main() -> int:
    names = modules()
    whole = report(run(names, block=False), "fail to import", f"all {len(names)} modules import")
    free = report(run(names, block=True), "need Qt", "Qt blocked: every module imports")
    return 0 if whole and free else 1


if __name__ == "__main__":
    sys.exit(main())
