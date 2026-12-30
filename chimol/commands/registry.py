"""Declarative command registry for the ChiMOL command language.

A command is any method decorated with :func:`command`; the decorator tags the
function with a :class:`CommandInfo`. At ``Cmd`` construction,
:func:`collect_commands` walks the instance's class hierarchy, binds every tagged
method, and returns a ``{name -> CommandSpec}`` registry plus an abbreviation
index. This mirrors PyMOL's ``keyword`` table (name -> callable + parse mode) but
uses ordinary Python method signatures instead of per-command metadata.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from chimol.i18n import tr


@dataclass(frozen=True)
class CommandInfo:
    """Static registration info attached to a decorated command function."""

    name: str
    aliases: tuple[str, ...] = ()
    mode: str = "normal"  # "normal" | "raw1" | "raw2"
    pymol: bool = True
    #: False when the command has said its result itself; the prompt then does not repeat it.
    echo: bool = True


@dataclass
class CommandSpec:
    """A bound, dispatchable command."""

    name: str
    func: Callable[..., object]  # bound method
    mode: str
    aliases: tuple[str, ...] = ()
    doc: str = ""
    #: False when a command shares a name with a PyMOL keyword but is not that
    #: command (its arguments mean something else). PyMOL's signature is then
    #: not used to bind its arguments; see ``argparse2.bind_and_call``.
    pymol: bool = True
    #: False when the command has said its result itself; the prompt then does not repeat it.
    echo: bool = True


def doc_summary(doc: str | None) -> str:
    """A command docstring's first line -- its help summary, as the catalogue holds it.

    The extraction collects exactly ``(fn.__doc__ or "").strip().splitlines()[0]``
    of every ``@command`` function, so this must cut the same way for the
    lookup to find it.
    """
    lines = (doc or "").strip().splitlines()
    return lines[0] if lines else ""


def translated_summary(doc: str | None) -> str:
    """The help summary in the active language (the source when untranslated)."""
    summary = doc_summary(doc)
    return tr(summary) if summary else ""


def translated_doc(doc: str | None) -> str:
    """A command's help: the translated summary, then the rest of the docstring.

    Only the summary is translated. The body is the developer documentation of
    the command -- design notes, PyMOL comparisons -- and stays as written.
    Command names and their arguments are never translated: they are a language.
    """
    text = (doc or "").strip()
    summary = doc_summary(text)
    if not summary:
        return text
    return tr(summary) + text[len(summary):]


def command(
    name: str,
    *,
    aliases: Sequence[str] = (),
    mode: str = "normal",
    pymol: bool = True,
    echo: bool = True,
) -> Callable[[Callable[..., object]], Callable[..., object]]:
    """Register the decorated method as the command ``name``.

    Parameters
    ----------
    name:
        The primary command name (e.g. ``"zoom"``).
    aliases:
        Alternative names dispatching to the same function (e.g. ``bg_colour``).
    mode:
        Argument-parsing mode: ``"normal"`` (comma/keyword split) or
        ``"raw1"``/``"raw2"`` (after 1 or 2 normal args, the rest of the line is a
        single verbatim string — for ``alter``/``iterate``/``set``/``label``).
    pymol:
        Whether a command named like a PyMOL keyword *is* that keyword. When
        true (the default) its arguments bind through PyMOL's own signature
        (``pymol_keywords.KEYWORDS``), so positions and names are PyMOL's. Set
        it false for a command that only shares the name; the parity test lists
        those, and the list is meant to shrink.
    echo:
        Whether the prompt prints the returned value. False for a command whose own message
        is the readable form of it.
    """
    info = CommandInfo(name=name, aliases=tuple(aliases), mode=mode, pymol=pymol, echo=echo)

    def _decorate(fn: Callable[..., object]) -> Callable[..., object]:
        fn._command_info = info  # type: ignore[attr-defined]
        return fn

    return _decorate


class Shortcut:
    """Minimal-unique-prefix name index (PyMOL ``Shortcut`` equivalent).

    ``interpret("zo")`` returns ``"zoom"`` when unambiguous, the exact name when
    it is a full match, a list of candidates when ambiguous, or ``None``.
    """

    def __init__(self, names: Sequence[str] = ()) -> None:
        self._names: set[str] = set()
        for n in names:
            self.add(n)

    def add(self, name: str) -> None:
        """Register ``name`` as a resolvable command name."""
        self._names.add(name)

    def interpret(self, key: str):
        """Resolve ``key`` to a full name, a candidate list, or ``None``."""
        if key in self._names:
            return key
        candidates = [n for n in self._names if n.startswith(key)]
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            return None
        return sorted(candidates)


@dataclass
class Registry:
    """Holds the command specs and the abbreviation index.

    Commands arrive in **groups**: the core mixins on ``Cmd`` (one owner,
    ``"core"``) and, at run time, a :class:`CommandGroup` per plugin. Every
    registration is tagged with its owner so :meth:`remove_owner` can take a
    plugin's commands out again -- what a test that builds a fresh viewer per
    fixture, and a page that reloads a plugin, both need. Names are first-
    come: a group registered earlier keeps a name a later one also claims,
    which is the ``setdefault`` rule the mixin MRO always had, made explicit
    (core registers first, then plugins in load order).
    """

    specs: dict[str, CommandSpec] = field(default_factory=dict)
    shortcut: Shortcut = field(default_factory=Shortcut)
    owners: dict[str, list[str]] = field(default_factory=dict)   # owner -> registered keys

    def names(self) -> list[str]:
        """Return every registered command name and alias, sorted."""
        return sorted(self.specs.keys())

    def resolve(self, name: str):
        """Return the CommandSpec for ``name`` (exact, alias or unique prefix)."""
        key = name.lower()
        spec = self.specs.get(key)
        if spec is not None:
            return spec
        hit = self.shortcut.interpret(key)
        if isinstance(hit, str):
            return self.specs.get(hit)
        return None

    def add_spec(self, spec: CommandSpec, *, owner: str = "core") -> None:
        """Register *spec* under its name and aliases (first owner keeps a name)."""
        for key in (spec.name, *spec.aliases):
            lk = key.lower()
            if lk in self.specs:
                continue
            self.specs[lk] = spec
            self.shortcut.add(lk)
            self.owners.setdefault(owner, []).append(lk)

    def replace_spec(self, spec: CommandSpec, *, owner: str = "user") -> None:
        """Register *spec*, replacing whatever held its name (``alias``, ``extend``)."""
        for key in (spec.name, *spec.aliases):
            lk = key.lower()
            for keys in self.owners.values():
                if lk in keys:
                    keys.remove(lk)
            self.specs.pop(lk, None)
        self.add_spec(spec, owner=owner)

    def add_function(self, fn: Callable[..., object], *, owner: str = "core") -> None:
        """Register a plain ``@command``-decorated callable (already bound or free)."""
        info = getattr(fn, "_command_info", None)
        if info is None:
            raise TypeError(f"{fn!r} is not decorated with @command")
        self.add_spec(
            CommandSpec(name=info.name, func=fn, mode=info.mode, aliases=info.aliases,
                        doc=(fn.__doc__ or "").strip(), pymol=info.pymol, echo=info.echo),
            owner=owner,
        )

    def add_group(self, instance: object, *, owner: str = "core") -> None:
        """Register every ``@command`` method found on *instance*'s class hierarchy.

        Walks the MRO; a name defined by a more-derived class wins (``seen``),
        and aliases register additional keys pointing at the same spec.
        """
        seen: set[str] = set()
        for klass in type(instance).__mro__:
            for attr_name, attr in list(vars(klass).items()):
                info = getattr(attr, "_command_info", None)
                if info is None or attr_name in seen:
                    continue
                seen.add(attr_name)
                bound = getattr(instance, attr_name)
                self.add_spec(
                    CommandSpec(name=info.name, func=bound, mode=info.mode,
                                aliases=info.aliases, doc=(attr.__doc__ or "").strip(),
                                pymol=info.pymol, echo=info.echo),
                    owner=owner,
                )

    def remove_owner(self, owner: str) -> None:
        """Take every command *owner* registered back out."""
        for key in self.owners.pop(owner, []):
            self.specs.pop(key, None)
            self.shortcut._names.discard(key)


class CommandGroup:
    """A namespace of ``@command`` methods that a plugin hands to the registry.

    Not a mixin: an instance is created *with* the ``Cmd`` it extends, and what
    a method body asks of ``self`` and does not define itself is looked up on
    that ``Cmd`` -- but **only if :class:`~chimol.commands.base.BaseCmd`
    declares it**. That surface is the contract: reporting
    (``_emit_message``/``_emit_error``), the window and viewer, the shared
    vocabulary (a selection to rows, a name to an object id, an object to one
    atom table), and :meth:`~chimol.commands.base.BaseCmd.invoke` for calling
    another command.

    It used to forward *anything*. That is what a group needs to be a mixin
    without its body changing, and it is also why a group could depend on a
    sibling group's private method and nobody could see it: the call kept
    working until that sibling became a plugin, and then failed at a call site
    in a third feature. The mutagenesis wizard's Apply broke exactly that way
    and reported nothing.

    So a name the contract does not carry is an error *here*, naming the group
    and what it reached for, at the moment it reaches.
    """

    def __init__(self, cmd) -> None:
        self.cmd = cmd

    def __getattr__(self, name: str):
        if name == "cmd":
            raise AttributeError(name)
        from .base import BaseCmd  # noqa: PLC0415 - base imports the registry

        if not hasattr(BaseCmd, name):
            raise AttributeError(
                f"{type(self).__name__} asked the command layer for {name!r}, "
                f"which is not part of it. A group may use what `BaseCmd` "
                f"declares, and reach another command through "
                f"`self.invoke({name!r}, ...)` -- not another group's methods, "
                f"which vanish when that group becomes a plugin."
            )
        return getattr(self.cmd, name)


def collect_commands(instance: object) -> Registry:
    """Build a :class:`Registry` from all ``@command``-decorated methods on *instance*."""
    registry = Registry()
    registry.add_group(instance, owner="core")
    return registry


__all__ = [
    "CommandGroup",
    "CommandInfo",
    "CommandSpec",
    "Registry",
    "Shortcut",
    "command",
    "collect_commands",
]
