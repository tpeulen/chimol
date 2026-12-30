"""Generic argument tokenizer and signature binder for the command language.

Ports PyMOL's ``parse_arg`` (tokenize a command line into positional / keyword
argument pairs, bracket- and quote-aware) and ``prepare_call`` (bind those pairs
to a function's *real* signature, coercing strings per parameter annotation).
One central implementation replaces the per-command comma-splitting that the
old ``_cmd_x(args: List[str])`` handlers each did by hand.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable

from chimol.i18n import tr

from ..core.selection.types import Selection


class CommandError(ValueError):
    """Raised for an error worth *telling the user about*; ``do()`` surfaces it.

    ``do()`` renders this as ``name: <message>`` -- a sentence for whoever typed
    the line -- and anything else as ``Error in command 'name': ...``, which is
    a Python exception leaking into the prompt.

    A ``ValueError`` and not a bare ``Exception`` because the helpers that
    decide "there is nothing to do this to" have raised ``ValueError`` since
    before this class existed, and sixty-odd callers wrap those with ``except
    ValueError``. Widening the base lets such a helper raise *this* instead --
    so the message reaches the prompt properly framed -- without any of those
    callers changing.
    """


_OPEN = {"(": ")", "[": "]", "{": "}"}
_CLOSE = set(")]}")


def _split_top_level(arg_str: str, max_parts: int | None = None, sep: str = ",") -> list[str]:
    """Split on top-level *sep*, ignoring separators inside brackets/quotes.

    When ``max_parts`` is given, splitting stops after that many parts and the
    remainder (verbatim) becomes the final element — used for the raw modes.
    """
    parts: list[str] = []
    depth = 0
    quote: str | None = None
    buf: list[str] = []
    for ch in arg_str:
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            continue
        if ch in _OPEN:
            depth += 1
            buf.append(ch)
            continue
        if ch in _CLOSE:
            depth = max(0, depth - 1)
            buf.append(ch)
            continue
        if ch == sep and depth == 0:
            if max_parts is not None and len(parts) + 1 >= max_parts:
                buf.append(ch)  # keep remaining separators verbatim in the last part
                continue
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return parts


def split_statements(line: str) -> list[str]:
    """Split a command line into its ``;``-separated statements.

    PyMOL's compound line — ``hide everything, obj; show cartoon, obj`` is two
    commands. A ``;`` inside quotes or brackets belongs to an argument and is
    kept. Empty statements are dropped, so a trailing ``;`` is harmless.

    This is the one place the separator is defined; every panel that turns a
    menu entry into commands routes through it (see ``BaseCmd.do``).
    """
    parts = _split_top_level(line or "", sep=";")
    return [stripped for stripped in (part.strip() for part in parts) if stripped]


def tokenize(arg_str: str, mode: str = "normal") -> list[tuple[str | None, str]]:
    """Tokenize the argument string into ``(name|None, value)`` pairs.

    ``name`` is set for ``key=value`` arguments, else ``None`` (positional).
    ``mode`` ``"raw1"``/``"raw2"`` keeps everything after the 1st/2nd comma as a
    single verbatim value (for ``alter``/``iterate``/``set``/``label``).
    """
    arg_str = (arg_str or "").strip()
    if arg_str == "":
        return []

    max_parts = None
    if mode == "raw1":
        max_parts = 2
    elif mode == "raw2":
        max_parts = 3

    raw_parts = _split_top_level(arg_str, max_parts=max_parts)
    result: list[tuple[str | None, str]] = []
    for idx, part in enumerate(raw_parts):
        # In a raw mode, the final captured element is never treated as key=value.
        is_raw_tail = max_parts is not None and idx == len(raw_parts) - 1 and idx >= (max_parts - 1)
        value = part.strip()
        if not is_raw_tail:
            eq = _leading_keyword(part)
            if eq is not None:
                name, val = eq
                result.append((name, val))
                continue
        result.append((None, value))
    return result


def _leading_keyword(part: str) -> tuple[str, str] | None:
    """Return ``(name, value)`` if ``part`` is ``name=value`` (name a bare word)."""
    stripped = part.strip()
    eq = stripped.find("=")
    if eq <= 0:
        return None
    name = stripped[:eq].strip()
    if not name.replace("_", "").isalnum() or name[0].isdigit():
        return None
    # Avoid mistaking ==, <=, >= comparisons for a keyword arg.
    if stripped[eq + 1: eq + 2] == "=":
        return None
    return name, stripped[eq + 1:].strip()


_ANN_BY_NAME = {"int": int, "float": float, "bool": bool, "str": str, "Selection": Selection}


def coerce_value(value, annotation):
    """Coerce a string ``value`` to ``annotation`` (int/float/bool/str/Selection).

    ``annotation`` may be a real type or, under ``from __future__ import
    annotations`` (PEP 563), the annotation *string* — both are handled. Complex
    annotations that don't name a simple scalar fall through as the raw string.
    """
    if not isinstance(value, str):
        return value  # already a real value (Python-API call)
    ann = annotation
    if isinstance(ann, str):
        ann = _ANN_BY_NAME.get(ann.strip())
    if ann in (Selection, str, inspect.Parameter.empty, None):
        return value
    if ann is int:
        return int(float(value)) if ("." in value or "e" in value.lower()) else int(value)
    if ann is float:
        return float(value)
    if ann is bool:
        low = value.strip().lower()
        if low in ("1", "true", "on", "yes", "y"):
            return True
        if low in ("0", "false", "off", "no", "n", ""):
            return False
        raise CommandError(tr("expected a boolean, got {value!r}").format(value=value))
    return value


#: Keyword spellings PyMOL's own parser rewrites before binding (``async`` is a
#: reserved word in Python, so the parameter is ``async_``).
_KEYWORD_SPELLINGS = {"async": "async_"}

#: Arguments every PyMOL command takes and that change nothing chimol draws.
_ALWAYS_ACCEPTED = {"quiet"}


def _is_pymol_default(value: str, default: str | None) -> bool:
    """Whether *value*, as typed, is PyMOL's default for the argument.

    A PyMOL script spells out defaults all the time (``zoom sele, state=0``); an
    argument chimol does not implement is harmless when it asks for exactly
    what not implementing it gives. ``default`` is the default's source text
    from ``pymol_keywords`` (``"'(all)'"``, ``"0"``, ``"None"``, ``"ALL_STATES"``).
    """
    if default is None:
        return False
    typed = str(value).strip().strip("'\"").strip()
    wanted = default.strip().strip("'\"").strip()
    if wanted in ("None", "") and typed.lower() in ("", "none"):
        return True
    if typed.strip("()").lower() == wanted.strip("()").lower():
        return True
    try:
        return float(typed) == float(wanted)
    except ValueError:
        return False


def pymol_pairs(
    pairs: list[tuple[str | None, str]],
    keyword: dict,
    func: Callable[..., object],
    command: str,
) -> list[tuple[str | None, str]]:
    """Name every argument the way PyMOL's signature for *command* names it.

    PyMOL's argument syntax *is* the signature of the function behind the
    keyword: ``show sticks, resn LYS`` binds ``representation`` and
    ``selection`` by position, and ``show selection=resn LYS`` by name. So a
    positional value takes PyMOL's parameter name at that position, which makes
    chimol's own parameter order irrelevant for the PyMOL range -- only its
    names have to agree, and ``test_pymol_command_syntax`` holds them to it.

    What PyMOL's parser does on top is done here too: ``LEGACY`` commands read
    ``set name=value`` as ``set name, value`` when *name* is not a parameter,
    ``async`` is spelled ``async_``, and ``quiet`` is always accepted.

    An argument PyMOL has and chimol's command does not is dropped when its
    value is PyMOL's default and refused otherwise, *naming* it -- so a script
    that relies on it fails loudly instead of drawing something else.
    """
    params = keyword.get("params") or []
    names = [name for name, _default in params]
    defaults = dict(params)
    sig = inspect.signature(func)
    accepted = {
        p.name for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    takes_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    takes_args = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if takes_args:
        return _pymol_pairs_for_varargs(pairs, names, accepted, takes_kwargs)

    if keyword.get("mode") == "LEGACY":
        legacy: list[tuple[str | None, str]] = []
        for name, value in pairs:
            if name is not None and name not in names and name not in accepted:
                legacy.extend([(None, name), (None, value)])
            else:
                legacy.append((name, value))
        pairs = legacy

    named: list[tuple[str | None, str]] = []
    extra: list[tuple[str | None, str]] = []
    for index, (name, value) in enumerate(pairs):
        if name is None:
            if index < len(names):
                name = names[index]
            else:
                extra.append((None, value))
                continue
        name = _KEYWORD_SPELLINGS.get(name, name)
        if name in accepted or takes_kwargs:
            named.append((name, value))
        elif name in _ALWAYS_ACCEPTED:
            continue
        elif name in defaults:
            if not _is_pymol_default(value, defaults[name]):
                raise CommandError(
                    tr("PyMOL's argument '{name}' is not supported by chimol yet (got {name}={value})").format(name=name, value=value)
                )
        else:
            raise CommandError(tr("unexpected keyword argument '{name}'").format(name=name))
    return named + extra


def _pymol_pairs_for_varargs(
    pairs: list[tuple[str | None, str]],
    names: list[str],
    accepted: set[str],
    takes_kwargs: bool,
) -> list[tuple[str | None, str]]:
    """PyMOL naming for a command that reads its leading arguments from ``*args``.

    Such a command (``distance``, ``angle``, ``delete``...) parses positions
    itself, so a PyMOL keyword for one of those positions -- ``distance
    name=d1, selection1=a, selection2=b`` -- is turned back into the position
    it names. That only works while the named positions continue the typed
    ones without a gap; a gap is refused rather than guessed.
    """
    positional = [value for name, value in pairs if name is None]
    kept: list[tuple[str | None, str]] = []
    by_index: dict[int, str] = {}
    for name, value in pairs:
        if name is None:
            continue
        name = _KEYWORD_SPELLINGS.get(name, name)
        if name in accepted:
            kept.append((name, value))
        elif name in _ALWAYS_ACCEPTED:
            continue
        elif name in names:
            by_index[names.index(name)] = value
        elif takes_kwargs:
            kept.append((name, value))
        else:
            raise CommandError(tr("unexpected keyword argument '{name}'").format(name=name))
    for index in sorted(by_index):
        if index != len(positional):
            raise CommandError(
                tr("'{names}' is argument {value}; give the arguments before it too ({join})").format(names=names[index], value=index + 1, join=', '.join(names[:index]))
            )
        positional.append(by_index[index])
    return [(None, value) for value in positional] + kept


def bind_and_call(
    func: Callable[..., object],
    pairs: list[tuple[str | None, str]],
) -> object:
    """Bind ``(name|None, value)`` pairs to ``func``'s signature and call it.

    Positional pairs map to parameters by order; named pairs by name; strings are
    coerced per each parameter's annotation. A named pair that matches no
    parameter goes to ``**kwargs`` if the command declares one (coerced by that
    parameter's annotation), and is an error otherwise. Missing required
    parameters raise :class:`CommandError`. A command that PyMOL also has runs
    its pairs through :func:`pymol_pairs` first.
    """
    sig = inspect.signature(func)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    ]
    has_var_positional = any(
        p.kind is inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
    )
    var_keyword = next(
        (
            p
            for p in sig.parameters.values()
            if p.kind is inspect.Parameter.VAR_KEYWORD
        ),
        None,
    )
    by_name = {p.name: p for p in params}

    bound: dict = {}
    pos_index = 0
    positional_params = [
        p for p in params if p.kind is not inspect.Parameter.KEYWORD_ONLY
    ]
    extra_positional: list[str] = []
    for name, value in pairs:
        if name is not None:
            param = by_name.get(name)
            if param is None:
                param = var_keyword
            if param is None:
                raise CommandError(tr("unexpected keyword argument '{name}'").format(name=name))
            bound[name] = coerce_value(value, param.annotation)
        else:
            # A parameter already bound by name is not a slot for a positional
            # value: PyMOL-named pairs arrive first, and a chimol-only argument
            # after PyMOL's range fills the next parameter still free.
            while pos_index < len(positional_params) and positional_params[pos_index].name in bound:
                pos_index += 1
            if pos_index < len(positional_params):
                param = positional_params[pos_index]
                bound[param.name] = coerce_value(value, param.annotation)
                pos_index += 1
            elif has_var_positional:
                extra_positional.append(value)
            else:
                raise CommandError(tr("too many positional arguments"))

    for param in params:
        if param.name not in bound and param.default is inspect.Parameter.empty:
            raise CommandError(tr("missing required argument '{name}'").format(name=param.name))

    call_args = list(extra_positional)
    return func(*[], **bound) if not call_args else func(*call_args, **bound)


__all__ = ["CommandError", "coerce_value", "tokenize", "bind_and_call", "pymol_pairs"]
