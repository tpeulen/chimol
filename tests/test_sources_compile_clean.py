"""Every chimol source parses without a SyntaxWarning.

An invalid escape in a docstring (``\\m`` in ``:math:`\\mathbf{v}```) is a
warning today and a SyntaxError in a future Python, and the valid ones it sits
beside are worse: ``\\t`` in ``\\text`` is silently a tab. Math in a docstring
belongs in a raw string.
"""

from __future__ import annotations

import ast
import pathlib
import warnings

import chimol

ROOT = pathlib.Path(chimol.__file__).resolve().parent


def test_no_source_raises_a_syntax_warning():
    offenders = []
    for path in sorted(ROOT.rglob("*.py")):
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            try:
                ast.parse(path.read_text(encoding="utf-8"), str(path))
            except (SyntaxWarning, SyntaxError) as exc:
                offenders.append(f"{path.relative_to(ROOT)}: {exc}")
    assert not offenders, "\n".join(offenders)
