"""The command language, described as data.

``help`` answers a person: one command's docstring, in the info panel. A
program needs the same answer as structure -- every name, what it takes, what
the defaults are, who registered it -- so it can choose a command without
reading three hundred docstrings, and check a call before making it. The source
is the live registry, so a plugin's commands are in it the moment it loads.
"""
from __future__ import annotations

import inspect
from typing import Any

from ..commands.registry import doc_summary
from .jsonable import jsonable


def _owners(registry) -> dict[str, str]:
    owner_of: dict[str, str] = {}
    for owner, keys in registry.owners.items():
        for key in keys:
            owner_of.setdefault(key, owner)
    return owner_of


def _parameters(func) -> list[dict[str, Any]]:
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return []
    out = []
    for param in signature.parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            out.append({"name": param.name, "variadic": True})
            continue
        entry: dict[str, Any] = {"name": param.name}
        annotation = param.annotation
        if annotation is not param.empty:
            entry["type"] = annotation if isinstance(annotation, str) else \
                getattr(annotation, "__name__", str(annotation))
        if param.default is not param.empty:
            entry["default"] = jsonable(param.default)
        else:
            entry["required"] = True
        if param.kind is param.KEYWORD_ONLY:
            entry["keyword_only"] = True
        out.append(entry)
    return out


def _usage(name: str, params: list[dict[str, Any]]) -> str:
    positional = [p for p in params if not p.get("keyword_only") and not p.get("variadic")]
    keyword = [p for p in params if p.get("keyword_only")]
    parts = [p["name"] if p.get("required") else f"[{p['name']}]" for p in positional]
    parts += [f"{p['name']}={p.get('default')!r}" for p in keyword]
    return name + (" " + ", ".join(parts) if parts else "")


def catalog(cmd, filter: str = "") -> list[dict[str, Any]]:
    """Every registered command as ``{name, aliases, summary, usage, owner}``.

    Parameters
    ----------
    cmd : chimol.commands.Cmd
    filter : str, optional
        Keep commands whose name, alias or summary contains this text
        (case-insensitive).

    Returns
    -------
    list of dict
        Sorted by name; aliases are folded into their command.
    """
    registry = cmd._registry
    owner_of = _owners(registry)
    needle = filter.strip().lower()
    rows = []
    for key, spec in sorted(registry.specs.items()):
        if key != spec.name:
            continue  # an alias; listed under its command
        summary = doc_summary(spec.doc)
        if needle and needle not in key and needle not in summary.lower() and \
                not any(needle in a for a in spec.aliases):
            continue
        rows.append({
            "name": spec.name,
            "aliases": list(spec.aliases),
            "summary": summary,
            "usage": _usage(spec.name, _parameters(spec.func)),
            "owner": owner_of.get(key, "core"),
        })
    return rows


def describe(cmd, name: str) -> dict[str, Any] | None:
    """One command in full: parameters, defaults, parse mode and docstring.

    Parameters
    ----------
    cmd : chimol.commands.Cmd
    name : str
        A command name, alias or unambiguous prefix.

    Returns
    -------
    dict or None
        ``None`` when nothing answers to *name*.
    """
    registry = cmd._registry
    spec = registry.specs.get(name.lower()) or registry.resolve(name.lower())
    if spec is None:
        return None
    params = _parameters(spec.func)
    return {
        "name": spec.name,
        "aliases": list(spec.aliases),
        "summary": doc_summary(spec.doc),
        "usage": _usage(spec.name, params),
        "parameters": params,
        "mode": spec.mode,
        "owner": _owners(registry).get(spec.name, "core"),
        "doc": inspect.cleandoc(spec.doc or ""),
    }
