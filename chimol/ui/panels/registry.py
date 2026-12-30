"""``PanelRegistry``: the in-viewport panels of **one viewer**, opened one way.

Four panels (density, hierarchy, history, dbg) each carried a hand-copied
open/close/toggle routine -- find the window in the chrome, hide it, or build
the panel, park a keepalive on the viewer, add the window, raise it, re-layout,
redraw. Six steps, four copies, and every copy had drifted a little. This is
that routine **once**; a panel is a *factory* registered under a key, and
:meth:`PanelRegistry.toggle` is the command body every panel command becomes.

A plugin registers a panel through ``PluginAPI.add_panel(key, factory)`` and
opens it with ``api.open_panel(key)``; the panel object the factory returns
needs only ``window()`` (a ``GuiWindow`` for the chrome) and may offer
``attach(gui)`` (the hierarchy panel wires itself to the chrome that way).

Keepalive: the chrome holds a bound method of the panel and nothing else
holds the panel, so the registry parks the live object on the ``InternalGui``
that shows it (``gui.panels[key]``) -- per viewer, and gone with the gui.
:func:`live_panel` is how a test or a command gets it back.

Whose registry
--------------
One per ``Cmd``, which is one per viewer -- ``cmd.panels`` -- and **not** a
module global. That is the fix for a whole class of report, of which
"``density``: no such panel" and "``dbg``: no such panel; plugins loaded: dbg,
density, ..." were two: plugins are loaded *per viewer* and were registering
into a table owned by *the process*, so registration and lookup had no shared
owner. Anything that ended a plugin's registrations -- a second window closing,
a module reloaded under the running viewer, a teardown that ran once too often
-- emptied the table for every viewer, and the viewer that lost its panels was
never the one that did anything.

Owned by the ``Cmd``, the question does not arise: a registry is created with
the viewer, filled by the core (:func:`register_core`) and by that viewer's
plugins, and collected with it. No owner counting, no teardown ordering, and
no way for one viewer to reach another's.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from chimol.i18n import tr

OFF_WORDS = frozenset(("off", "hide", "0", "false", "close"))


@dataclass
class PanelContext:
    """What a panel factory is handed: the viewer, its host window, the chrome, the command object."""

    viewer: Any
    window: Any
    gui: Any
    cmd: Any


PanelFactory = Callable[[PanelContext], Any]


@dataclass
class PanelSpec:
    key: str
    factory: PanelFactory
    owner: str
    title: str = ""


def _gui_of(viewer) -> Any | None:
    return viewer.gui


def live_panel(viewer, key: str) -> Any | None:
    """The panel object open under *key* on *viewer*'s chrome, if any."""
    gui = _gui_of(viewer)
    if gui is None:
        return None
    return getattr(gui, "panels", {}).get(key)


@dataclass
class PanelRegistry:
    """Panel factories by key; :meth:`toggle` opens/closes them the one way."""

    specs: dict[str, PanelSpec] = field(default_factory=dict)

    def register(self, key: str, factory: PanelFactory, *, owner: str = "core", title: str = "") -> None:
        # first owner keeps a key -- the same rule the command registry has
        self.specs.setdefault(key, PanelSpec(key, factory, owner, title))

    def unregister_owner(self, owner: str) -> None:
        for key in [k for k, s in self.specs.items() if s.owner == owner]:
            del self.specs[key]

    def keys(self) -> list[str]:
        return sorted(self.specs)

    def why_not(self, key: str, cmd=None) -> str:
        """Why *key* is not here, in a sentence the user can act on or paste.

        "``dbg: no such panel``" is a dead end: it says a name is unknown and
        nothing about *why*, and the answer is almost always one of three
        things -- the plugin that owns the panel failed to register, it was
        filtered out by ``CHIMOL_PLUGINS``, or the whole registry is empty
        because plugins never loaded at all. Each of those is visible from
        here, so the message says which. A report that carries its own
        diagnosis is worth more than a report that has to be reproduced.
        """
        registered = ", ".join(self.keys()) or tr("none")
        parts = [tr("Registered: {registered}.").format(registered=registered)]
        plugins = getattr(cmd, "plugins", None) if cmd is not None else None
        if plugins is None:
            parts.append(tr("This command object carries no plugins (Cmd(plugins=False))."))
            return " ".join(parts)
        loaded = ", ".join(sorted(plugins.loaded)) or tr("none")
        parts.append(tr("Plugins loaded: {loaded}.").format(loaded=loaded))
        if plugins.failed:
            broken = "; ".join(f"{name}: {why}" for name, why in plugins.failed.items())
            parts.append(tr("Failed: {broken}.").format(broken=broken))
        if key in plugins.failed:
            parts.append(tr("That is why {key!r} is missing.").format(key=key))
            return " ".join(parts)

        # The case that looks impossible from the outside: every plugin loaded,
        # and the panel it says it registered is not here. A plugin records its
        # own registrations, so the two can be compared -- and when they
        # disagree the registry was replaced or emptied *after* the load, which
        # is a different fault from "the plugin failed" and needs a different
        # answer (`plugins reload`, which registers into the registry that is
        # live now).
        try:
            missing = plugins.missing()
        except Exception:  # noqa: BLE001 - a diagnosis must not raise
            missing = {}
        owner = next((name for name, gone in missing.items()
                      if f"panel:{key}" in gone), "")
        if owner:
            parts.append(tr(
                "{owner!r} registered {key!r} and the registry no longer holds it: "
                "something replaced or cleared the panel registry after the plugins "
                "loaded (a module reloaded under the running viewer, or a teardown "
                "that should not have run). `plugins reload` puts it back."
            ).format(owner=owner, key=key))
        elif not self.specs:
            parts.append(tr("Nothing is registered at all -- run `doctor`."))
        else:
            parts.append(tr("Run `doctor` for the full picture."))
        return " ".join(parts)

    def toggle(self, cmd, key: str, action: str = "toggle") -> bool:
        """Show, hide or toggle panel *key* for *cmd*'s viewer.

        Returns ``True`` if the panel is visible afterwards. Emits the
        command-layer error (and returns ``False``) when there is no viewer,
        no chrome, or no such panel.
        """
        spec = self.specs.get(key)
        if spec is None:
            cmd._emit_error(tr("{key}: no such panel. ").format(key=key) + self.why_not(key, cmd))
            return False
        window, viewer = cmd._require_window_and_viewer()
        if viewer is None:
            return False
        gui = _gui_of(viewer)
        if gui is None:
            cmd._emit_error(tr("{key}: this renderer draws no chrome").format(key=key))
            return False
        wanted = str(action).strip().lower() or "toggle"
        existing = gui.window(key)
        if wanted in OFF_WORDS:
            if existing is not None:
                existing.visible = False
            viewer.update_view()
            return False
        if existing is None:
            panel = spec.factory(PanelContext(viewer=viewer, window=window, gui=gui, cmd=cmd))
            attach = getattr(panel, "attach", None)
            if callable(attach):
                attach(gui)
            gui.panels[key] = panel
            existing = gui.add_window(panel.window())
        elif wanted == "toggle" and existing.visible:
            existing.visible = False
            viewer.update_view()
            return False
        else:
            # Values move under a panel -- a command, a preset, a script -- so
            # one that offers ``refresh`` rebuilds its rows when shown again.
            refresh = getattr(gui.panels.get(key), "refresh", None)
            if callable(refresh):
                refresh()
        existing.visible = True
        # Un-collapsed as well as visible. A window's collapsed state is
        # *persisted*, so a panel folded to its title bar in an earlier session
        # opened as a twenty-pixel strip in this one -- which reads exactly like
        # "the panel does not display". Asking for a panel means asking to see
        # it; folding it up again is one click away.
        existing.collapsed = False
        gui.raise_window(key)
        gui.layout(gui._width, gui._height)
        viewer.update_view()
        return True


def _make_settings_panel(ctx: PanelContext):
    from .settings import SettingsWindow  # noqa: PLC0415

    return SettingsWindow(ctx.viewer)   # attach(gui) is called by the registry


def _make_section_panel(ctx: PanelContext):
    from .section import SectionWindow  # noqa: PLC0415

    return SectionWindow(ctx.viewer)


def register_core(registry: PanelRegistry) -> PanelRegistry:
    """Put the panels every viewer has into *registry*.

    Called once per ``Cmd``, from its constructor. The settings editor is the
    only one that is not a plugin's: everything else arrives when the plugins
    load, into this same registry.
    """
    registry.register("settings", _make_settings_panel, owner="core", title="Settings")
    registry.register("section", _make_section_panel, owner="core", title="Section")
    return registry


__all__ = ["OFF_WORDS", "PanelContext", "PanelRegistry", "PanelSpec", "live_panel",
           "register_core"]
