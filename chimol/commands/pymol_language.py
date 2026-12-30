"""The parts of PyMOL's command language that are not a command.

PyMOL's parser (``modules/pymol/parser.py``) does more with a line than look up
a keyword, and a ``.pml`` script from the wild uses all of it:

* a line whose first word is not a command is **Python** -- ``/print(x)``
  explicitly, ``x = 5`` and ``x += 1`` by their operator, ``import``/``for``/
  ``if``/... by their keyword, and anything else as a last resort;
* ``python`` ... ``python end`` is a Python **block**, ``skip`` ... ``skip end``
  a skipped one;
* a trailing ``\\`` **continues** the line;
* ``alias`` and ``extend`` make **new commands**, from a command line and from a
  Python function;
* an abbreviation never resolves a name PyMOL defines to a *different* command
  -- chimol lacking ``fit`` must not turn ``fit a, b`` into ``fitmap``.

The Python runs with ``cmd`` bound to a :class:`PymolApi` over the viewer's
command object, so ``cmd.show("sticks", "resn LYS")`` binds its arguments
exactly as the typed ``show sticks, resn LYS`` does -- one binding path for
both. What a Python line prints comes back as command feedback.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import io
import traceback
from collections.abc import Callable

from chimol.i18n import tr

from .argparse2 import CommandError, bind_and_call, pymol_pairs
from .pymol_keywords import ALIASES, KEYWORDS
from .registry import CommandSpec

#: ``parser.py::py_delims`` -- a second token like these makes the line Python.
PY_DELIMS = frozenset(
    ("=", "+=", "-=", "*=", "/=", "//=", "%=", "&=", "|=", "^=", ">>=", "<<=", "**=")
)

#: Words PyMOL hands straight to Python (``parsing.PYTHON`` in the keyword
#: table), plus ``print``, which PyMOL registers through ``cmd.extend``.
PYTHON_WORDS = frozenset(
    name for name, entry in KEYWORDS.items() if entry.get("mode") == "PYTHON"
) | {"print"}


def pymol_keyword(spec: CommandSpec) -> dict | None:
    """PyMOL's keyword entry for *spec*, when its arguments bind through it.

    ``None`` for a command PyMOL does not have and one marked ``pymol=False``
    (same name, different command).
    """
    if not getattr(spec, "pymol", True):
        return None
    entry = KEYWORDS.get(spec.name) or KEYWORDS.get(ALIASES.get(spec.name, ""))
    if entry is None or "params" not in entry:
        return None
    return entry


def is_pymol_name(name: str) -> bool:
    """Whether *name* is a command (or alias) in PyMOL's keyword table."""
    return name in KEYWORDS or name in ALIASES


def looks_like_python(statement: str, first_word: str) -> bool:
    """Whether PyMOL would hand *statement* to Python before looking it up."""
    if statement.startswith("/"):
        return True
    if first_word in PYTHON_WORDS:
        return True
    words = statement.split(None, 2)
    return len(words) > 1 and words[1] in PY_DELIMS


def usage(spec: CommandSpec) -> str:
    """``Usage: name arg [, arg ...]`` -- PyMOL's answer to ``name ?``."""
    entry = pymol_keyword(spec)
    if entry is not None:
        params = [(n, d) for n, d in entry["params"] if n != "quiet"]
    else:
        params = [
            (p.name, None if p.default is inspect.Parameter.empty else repr(p.default))
            for p in inspect.signature(spec.func).parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
    text = tr("Usage:") + f" {spec.name}"
    closing = 0
    for index, (name, default) in enumerate(params):
        if default is not None:
            text += " ["
            closing += 1
        text += (", " if index else " ") + name
    return text + " " + "]" * closing


class PymolApi:
    """``cmd`` as a PyMOL script sees it: every command, bound PyMOL's way.

    ``cmd.color("red", "chain A")`` goes through the same
    :func:`~chimol.commands.argparse2.pymol_pairs` as ``color red, chain A``, so
    positional arguments land where PyMOL puts them regardless of how chimol's
    method orders them. Anything that is not a command falls through to the
    command object (``cmd.do``, ``cmd.get_names``...), and ``cmd.extend`` /
    ``cmd.alias`` register new commands.
    """

    def __init__(self, cmd, prefix: str = "") -> None:
        self._cmd = cmd
        self._prefix = prefix

    def __getattr__(self, name: str):
        full = f"{self._prefix}{name}"
        if not self._prefix and name == "util":
            return PymolApi(self._cmd, "util.")
        spec = self._cmd._registry.specs.get(full.lower())
        if spec is not None:
            return self._bound(spec)
        if self._prefix:
            raise AttributeError(f"cmd.{full} is not a chimol command")
        return getattr(self._cmd, name)

    def _bound(self, spec: CommandSpec) -> Callable[..., object]:
        def call(*args, **kwargs):
            pairs = [(None, value) for value in args] + list(kwargs.items())
            keyword = pymol_keyword(spec)
            if keyword is not None:
                pairs = pymol_pairs(pairs, keyword, spec.func, spec.name)
            return bind_and_call(spec.func, pairs)

        call.__name__ = spec.name
        call.__doc__ = spec.doc
        return call

    def extend(self, name, function=None):
        """Register *function* as the command *name* (PyMOL ``cmd.extend``).

        Usable as ``cmd.extend("name", fn)`` and as the decorator
        ``@cmd.extend``, which is how PyMOL scripts spell it.
        """
        if function is None and callable(name):
            function, name = name, name.__name__
        if function is None:
            return lambda fn: self.extend(name, fn)
        self._cmd._registry.replace_spec(
            CommandSpec(name=str(name).lower(), func=function, mode="normal",
                        doc=(function.__doc__ or "").strip(), pymol=False),
            owner="user",
        )
        return function

    def alias(self, name: str, command: str) -> None:
        """Make *name* run the command line *command* (PyMOL ``alias``)."""
        self._cmd.alias(name, command)


class PythonSession:
    """The Python half of one command object's language state.

    Owns the namespace a script's Python lines share, the open block
    (``python``/``skip``) and the pending ``\\``-continuation, because all three
    persist from one line to the next exactly as they do in PyMOL.
    """

    def __init__(self, cmd) -> None:
        self.cmd = cmd
        self.namespace: dict[str, object] = {"cmd": PymolApi(cmd), "__name__": "pymol"}
        self.namespace["util"] = self.namespace["cmd"].util
        self.block: list[str] | None = None
        self.block_sentinel = ""
        self.block_kind = ""
        self.continued = ""

    # -- blocks ------------------------------------------------------------
    def open_block(self, kind: str, sentinel: str) -> None:
        """Start collecting a ``python`` or ``skip`` block up to *sentinel*."""
        self.block, self.block_kind, self.block_sentinel = [], kind, sentinel

    def feed_block(self, raw: str) -> None:
        """Take one raw line into the open block; run it at the sentinel."""
        if raw.strip() == self.block_sentinel:
            lines, kind = self.block or [], self.block_kind
            self.block = None
            if kind == "python":
                self.run("\n".join(lines) + "\n")
            return
        assert self.block is not None
        self.block.append(raw)

    # -- running -----------------------------------------------------------
    def run(self, source: str, *, fallback_for: str = "") -> bool:
        """Execute *source*; report output and errors as command feedback.

        With ``fallback_for`` the source was not a command and Python was the
        last resort: a syntax error or an unknown first name then means "not a
        command" and returns False, so the caller can say *that* rather than
        print a Python traceback about a typo.
        """
        out = io.StringIO()
        value = None
        try:
            tree = _parse(source)
            code = compile(tree, "<pymol>", "eval" if isinstance(tree, ast.Expression) else "exec")
        except SyntaxError as exc:
            if fallback_for:
                return False
            self.cmd._emit_error(tr("Python: {msg} (line {lineno})").format(msg=exc.msg, lineno=exc.lineno))
            return True
        try:
            with self.cmd.capture() as said, contextlib.redirect_stdout(out):
                if isinstance(tree, ast.Expression):
                    value = eval(code, self.namespace)  # noqa: S307 -- as below
                else:
                    exec(code, self.namespace)  # noqa: S102 -- PyMOL scripts are Python
        except NameError as exc:
            if fallback_for and getattr(exc, "name", None) == fallback_for:
                return False
            self.cmd._emit_error(tr("Python: {exc}").format(exc=exc))
        except CommandError as exc:
            self.cmd._emit_error(str(exc))
        except Exception as exc:  # noqa: BLE001 -- reported, never raised into the viewer
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            self.cmd._emit_error(tr("Python: {error_type}: {exc} ({function})").format(error_type=type(exc).__name__, exc=exc, function=frame.name))
        finally:
            for line in out.getvalue().splitlines():
                self.cmd._emit_message(line)
        if value is not None:
            self.cmd._captured("value", ("python", value))
            if not said.events:  # a command has said its answer itself
                from .base import _summarise_result

                self.cmd._emit_message(_summarise_result(value))
        return True


def _parse(source: str) -> "ast.Expression | ast.Module":
    """*source* as an expression, whose value the prompt shows, or else as statements."""
    try:
        return ast.parse(source.strip(), "<pymol>", "eval")
    except SyntaxError:
        return ast.parse(source, "<pymol>", "exec")


__all__ = [
    "PY_DELIMS",
    "PYTHON_WORDS",
    "PymolApi",
    "PythonSession",
    "is_pymol_name",
    "looks_like_python",
    "pymol_keyword",
    "usage",
]
