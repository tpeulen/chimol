"""``PluginAPI``: what a plugin is handed, and all it may touch.

A plugin is an object with a ``name`` and a ``register(api)`` method (the
:class:`Plugin` protocol). ``register`` is called once per command object
-- once per viewer -- with a :class:`PluginAPI` bound to that ``Cmd``; every
``add_*`` call is recorded under the plugin's name so :meth:`unload` can
reverse it. The API is deliberately narrow: commands, menus, panels, and the
viewer's public face. Nothing here reaches a private of the viewer or the
chrome, so a plugin written against it keeps working while those change.

The in-tree plugins (``chimol.plugins.labelling`` and friends) use exactly
this surface -- they are the proof it is enough.
"""
from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING, Any, Callable, Protocol, Sequence, runtime_checkable

from ..ui.menus import bar as _menus
from ..ui.menus.objects import MenuEntry
from ..ui.panels import PanelFactory
from ..commands.registry import CommandGroup
from ..core.services.representations import REPRESENTATIONS, RepresentationSpec
from ..io.registry import FETCH, FORMATS, FetchSource, FormatSpec
from ..render.pipelines import PIPELINES, PipelineSpec
from ..core.settings import registry as _settings
from ..ui.input import keybindings as _keys
from ..ui.wizards.base import WIZARDS

if TYPE_CHECKING:  # pragma: no cover
    from ..commands.base import BaseCmd
    from ..core.api import ViewerAPI


@runtime_checkable
class Plugin(Protocol):
    """What ``load_plugins`` needs from a plugin object."""

    name: str

    def register(self, api: "PluginAPI") -> None: ...


#: How many live loads hold each owner's *process-wide* registrations.
#:
#: Panels are not among them any more: a panel registry belongs to the ``Cmd``
#: that loaded the plugins (``cmd.panels``), so it is created and collected
#: with its viewer and no counting is needed or possible. That is the shape the
#: rest should have -- and the reason this counter still exists is that the
#: others have not moved yet: menus, representations, formats, fetch sources,
#: pipelines, keybindings, wizards and settings are still one table per
#: *process*, written by a load that happens per *viewer*.
#:
#: While that is true, the count is what stops the first window closing from
#: taking the second window's menu rows and formats with it -- constructing a
#: :class:`PluginAPI` claims the owner, :meth:`PluginAPI.unload` releases it,
#: and the shared registries are cleared only by the release that reaches zero.
#: When the remaining registries follow panels onto the session, this goes.
_HOLDS: dict[str, int] = {}


def holds(owner: str) -> int:
    """How many live loads hold *owner*'s process-wide registrations."""
    return _HOLDS.get(owner, 0)


class PluginAPI:
    """The registration surface handed to :meth:`Plugin.register`."""

    def __init__(self, cmd: "BaseCmd", owner: str) -> None:
        self.cmd = cmd
        self.owner = owner
        # This load's claim on the shared registries; see `_HOLDS`.
        _HOLDS[owner] = _HOLDS.get(owner, 0) + 1
        self._released = False
        self.groups: list[CommandGroup] = []
        self.panels: list[str] = []
        self.menus: list[str] = []
        self.representations: list[str] = []
        self.formats: list[str] = []
        self.fetch_sources: list[str] = []
        self.pipelines: list[str] = []
        self.keybindings: list[str] = []
        self.wizards: list[str] = []
        self.generators: list[str] = []
        self.settings: list[str] = []
        self.subscriptions: list = []

    # -- introspection ----------------------------------------------------- #
    @property
    def viewer(self) -> "ViewerAPI | None":
        """The viewer behind the command object (``None`` in a headless test).

        Typed as :class:`~chimol.core.api.ViewerAPI`: the names it lists are
        the ones a plugin may rely on.
        """
        return getattr(self.cmd.window, "viewer", None) if self.cmd.window is not None else None

    @property
    def host(self) -> Any:
        """The host (``hosts.base.HostServices``): file loading, the object list, fullscreen, demos."""
        return self.cmd.window

    @staticmethod
    def available(import_name: str) -> bool:
        """``True`` if *import_name* can be imported -- for optional dependencies."""
        try:
            return importlib.util.find_spec(import_name) is not None
        except (ImportError, ValueError):
            return False

    # -- commands ------------------------------------------------------------ #
    def add_command(self, fn: Callable[..., object]) -> None:
        """Register one ``@command``-decorated callable."""
        self.cmd.register(fn, owner=self.owner)

    def add_group(self, group_cls: type[CommandGroup]) -> CommandGroup:
        """Instantiate ``group_cls(cmd)`` and register its ``@command`` methods."""
        group = group_cls(self.cmd)
        self.cmd.register_group(group, owner=self.owner)
        self.groups.append(group)
        return group

    # -- chrome ---------------------------------------------------------------- #
    def add_menu(self, menu: str, entries: Sequence[MenuEntry | tuple]) -> None:
        """Append rows to the menu titled *menu* (a new menu goes to the end of the bar).

        Rows are :class:`MenuEntry` objects or ``(label, command[, note])``
        tuples.
        """
        rows = []
        for entry in entries:
            # Asked by *shape*, not by `isinstance`. The same class reached
            # through two package roots is two classes -- run the viewer as
            # `python -m modules.chimol.chimol` (the ChiSurf checkout symlinks
            # the package) and a plugin's `MenuEntry` is not this module's, so
            # an isinstance test rejects it and the row is unpacked as a tuple:
            # `TypeError: cannot unpack non-iterable MenuEntry object`, and the
            # whole plugin fails to register over a menu row.
            if isinstance(entry, (tuple, list)):
                label, command, *rest = entry
                rows.append(MenuEntry(label=label, command=command, note=rest[0] if rest else ""))
            else:
                rows.append(entry)
        _menus.contribute(menu, rows, owner=self.owner)
        self.menus.append(menu)

    def add_menu_generator(self, name: str, fn: Callable[[], Sequence[MenuEntry]]) -> bool:
        """Register a generated menu section; splice it with ``add_menu(menu, [{"generate": name}])``."""
        ok = _menus.register_generator(name, fn, owner=self.owner)
        if ok:
            self.generators.append(name)
        return ok

    def add_panel(self, key: str, factory: PanelFactory, *, title: str = "") -> None:
        """Register an in-viewport panel; ``open_panel(key)`` shows it."""
        self.cmd.panels.register(key, factory, owner=self.owner, title=title)
        self.panels.append(key)

    def open_panel(self, key: str, action: str = "toggle") -> bool:
        """Show, hide or toggle a registered panel; ``True`` if visible afterwards."""
        return self.cmd.panels.toggle(self.cmd, key, action)

    def add_wizard(self, name: str, factory, *, aliases: tuple[str, ...] = ()) -> bool:
        """Register a wizard (a ``chrome.wizards.Wizard`` subclass); ``wizard <name>`` starts it."""
        ok = WIZARDS.register(name, factory, aliases=aliases, owner=self.owner)
        if ok:
            self.wizards.append(name)
        return ok

    def add_keybinding(self, action: str, key: str, command: str, *, label: str = "") -> bool:
        """Bind a key (one character) to a command line; shown by the ``keys`` overlay."""
        ok = _keys.register_action(action, key, command, label=label, owner=self.owner)
        if ok:
            self.keybindings.append(action)
        return ok

    # -- settings ---------------------------------------------------------------- #
    def add_setting(self, name: str, *, path: str, kind: str, default, doc: str = "") -> bool:
        """Register a PyMOL-style setting (``set name, value``) stored at ``path`` in the display config."""
        spec = _settings.SettingSpec(name, tuple(path.split(".")), kind, default, doc)
        ok = _settings.register_setting(spec, owner=self.owner)
        if ok:
            self.settings.append(name)
        return ok

    def get_setting(self, name: str):
        return _settings.get_setting(name)

    # -- io ------------------------------------------------------------------------ #
    def add_format(self, spec: FormatSpec) -> None:
        """Register a file format: ``load`` routes it by kind; a ``read`` opens it (see io/registry.py)."""
        FORMATS.register(spec, owner=self.owner)
        self.formats.append(spec.name)

    def add_fetch_source(self, source: FetchSource) -> None:
        """Register a database for ``fetch``; consulted before the built-ins."""
        FETCH.register(source, owner=self.owner, first=True)
        self.fetch_sources.append(source.name)

    # -- rendering ------------------------------------------------------------- #
    def add_representation(self, spec: RepresentationSpec) -> bool:
        """Register a representation: ``show <name>`` builds it (see core/services/representations.py)."""
        ok = REPRESENTATIONS.register(spec, owner=self.owner)
        if ok:
            self.representations.append(spec.name)
        return ok

    def add_pipeline(self, spec: PipelineSpec) -> bool:
        """Register a render pipeline (a shader + vertex layout + draw rule) for a geometry kind.

        A representation whose builder emits ``Geometry(kind=spec.geometry_kind)``
        is then drawn by it; see render/pipelines.py. The shader is a file in the
        shared wgsl directory or an absolute path.
        """
        ok = PIPELINES.register(spec, owner=self.owner)
        if ok:
            self.pipelines.append(spec.kind)
        return ok

    # -- events ------------------------------------------------------------------ #
    @property
    def bus(self):
        """The viewer's event bus (``None`` when the command object has no viewer)."""
        viewer = self.viewer
        return getattr(viewer, "bus", None)

    def on(self, topic: str, handler: Callable[[Any], None]):
        """Subscribe to a viewer topic (``objects.changed``, ``selection.changed``,
        ``frame.changed``, ``command.executed``); see core/services/events.py. Returns the
        subscription, or ``None`` when there is no viewer to listen to."""
        bus = self.bus
        if bus is None:
            return None
        sub = bus.subscribe(topic, handler, owner=self.owner)
        self.subscriptions.append(sub)
        return sub

    # -- teardown ---------------------------------------------------------------- #
    def unload(self) -> None:
        """Reverse every registration this API recorded.

        The per-viewer half always goes: this ``Cmd``'s commands and this
        viewer's subscriptions belong to the viewer being closed. The shared
        half goes only when this was the **last** load holding the owner --
        see :data:`_HOLDS`, and the window that lost its panels to another
        window closing.
        """
        self.cmd.unregister(self.owner)
        # This viewer's panels go with this viewer's commands: both belong to
        # the `Cmd` being torn down, and neither is shared with anyone.
        self.cmd.panels.unregister_owner(self.owner)
        for sub in self.subscriptions:
            sub.cancel()
        if not self._released:
            self._released = True
            _HOLDS[self.owner] = max(_HOLDS.get(self.owner, 1) - 1, 0)
        if _HOLDS.get(self.owner, 0) == 0:
            _HOLDS.pop(self.owner, None)
            self.release_shared()
        self.groups.clear()
        self.panels.clear()
        self.menus.clear()
        self.representations.clear()
        self.formats.clear()
        self.fetch_sources.clear()
        self.pipelines.clear()
        self.keybindings.clear()
        self.wizards.clear()
        self.generators.clear()
        self.settings.clear()
        self.subscriptions.clear()

    def release_shared(self) -> None:
        """Drop this owner's process-wide registrations, hold or no hold.

        What :meth:`unload` does at zero, and what ``plugins reload`` does
        before re-registering: an edited panel factory or reader has to take
        effect now, not once every other window has closed.
        """
        _menus.retract(self.owner)
        _menus.unregister_generators(self.owner)
        REPRESENTATIONS.unregister_owner(self.owner)
        FORMATS.unregister_owner(self.owner)
        FETCH.unregister_owner(self.owner)
        PIPELINES.unregister_owner(self.owner)
        _keys.unregister_owner(self.owner)
        WIZARDS.unregister_owner(self.owner)
        _settings.unregister_owner(self.owner)


__all__ = ["Plugin", "PluginAPI", "holds"]
