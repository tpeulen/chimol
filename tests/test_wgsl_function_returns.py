"""No WGSL function with a return type may end in a bare ``discard``.

naga (the desktop's compiler) accepts it; Tint (Chrome's) rejects the module
with "missing return at end of function", so the silhouette/halo module was
invalid in the page and every frame with an outline was dropped. This scans
every shipped shader: a function declared ``-> T`` whose last statement is
``discard;`` fails.
"""
from __future__ import annotations

import pathlib
import re

WGSL = pathlib.Path(__file__).resolve().parents[1] / "chimol" / "render" / "wgsl"


def _functions(source: str):
    """``(name, has_return_type, body)`` for every top-level ``fn``."""
    for match in re.finditer(r"\bfn\s+(\w+)\s*\(", source):
        i = source.index("(", match.end() - 1)
        depth = 0
        while True:                      # the parameter list
            depth += {"(": 1, ")": -1}.get(source[i], 0)
            i += 1
            if depth == 0:
                break
        brace = source.index("{", i)
        header = source[i:brace]
        depth, j = 0, brace
        while True:
            depth += {"{": 1, "}": -1}.get(source[j], 0)
            j += 1
            if depth == 0:
                break
        yield match.group(1), "->" in header, source[brace + 1:j - 1]


def _strip_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", "", text)


def test_no_returning_function_ends_in_discard():
    offenders = []
    for path in sorted(WGSL.glob("*.wgsl")):
        source = _strip_comments(path.read_text())
        for name, returns, body in _functions(source):
            statements = [s.strip() for s in body.strip().split(";") if s.strip()]
            if returns and statements and statements[-1].endswith("discard"):
                offenders.append(f"{path.name}::{name}")
    assert not offenders, offenders


def test_the_scan_sees_the_pattern():
    src = "fn f() -> vec4<f32> {\n  if (x) { return y; }\n  discard;\n}\n"
    (name, returns, body), = _functions(src)
    statements = [s.strip() for s in body.strip().split(";") if s.strip()]
    assert returns and statements[-1].endswith("discard")
