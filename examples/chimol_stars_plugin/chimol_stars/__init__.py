"""chimol-stars: the smallest complete chimol plugin, as an example to copy.

**Drop it in**: copy the ``chimol_stars`` folder into ``~/.chimol/plugins/``
(``plugins dir`` at the prompt prints the path) or into ``chimol/plugins/``
and start chimol -- no install. ``pip install -e examples/chimol_stars_plugin``
works too (the ``chimol.plugins`` entry point); a test hands it over with
``load_plugins(cmd, [plugin])``. It adds:

* a **representation** ``stars`` -- a point at every atom in scope
  (``show stars``, ``hide stars, resi 1-50``, ``as stars``);
* a **command** ``star_count`` that reports how many stars are showing;
* a **menu row** under Tools and a **panel** (``stars_panel``) with one row;
* a **file format** ``.xyzs`` (``x y z`` per line) that ``load`` opens;
* a **setting** ``star_size`` (``set star_size, 0.5``);
* a **key** ``j`` that toggles the stars;
* and it **listens**: it counts commands on the viewer's bus.

Everything goes through :class:`chimol.plugins.api.PluginAPI`; nothing here
touches a private of the viewer.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from chimol.ui.gui import GuiRow, GuiWindow
from chimol.commands.registry import CommandGroup, command
from chimol.core.services.representations import BuildContext, RepresentationSpec
from chimol.io.registry import FormatSpec
from chimol.render.scene import Geometry, Material, SceneObject

__all__ = ["StarsPlugin", "plugin"]


def build_stars(ctx: BuildContext):
    """A point per atom in scope, sized by the ``star_size`` setting."""
    xyz = ctx.all_atom_coords
    if xyz is None:
        return []
    keep = ctx.masked()
    if not keep.any():
        return []
    from chimol.core.settings.registry import get_setting

    size = float(get_setting("star_size"))
    colors = ctx.atom_colors()
    pos = np.asarray(xyz[keep], dtype=np.float32)
    rgba = np.asarray(colors[keep] if colors is not None else np.ones((pos.shape[0], 4)), dtype=np.float32)
    geom = Geometry(kind="points", positions=pos, colors=rgba,
                    radii=np.full(pos.shape[0], size, dtype=np.float32), meta={"world_radius": True})
    return [SceneObject(id="stars", geometry=geom, material=Material())]


class StarsCommands(CommandGroup):
    """The plugin's commands: bound on the Cmd, helpers reached through ``self``."""

    @command("star_count")
    def star_count(self) -> None:
        """Say how many objects show the stars representation."""
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        n = sum(1 for oid in viewer.objects if viewer.rep_visible("stars", oid))
        self._emit_message(f"stars on {n} object(s)")

    @command("stars_panel")
    def stars_panel(self, action: str = "toggle") -> None:
        """Show, hide or toggle the stars panel."""
        from chimol.ui.panels import PANELS

        PANELS.toggle(self, "stars", action)


class StarsPanel:
    """One row saying what the stars are; ``window()`` is what the chrome draws."""

    def __init__(self, ctx):
        self.viewer = ctx.viewer
        self._window = GuiWindow(key="stars", title="Stars", w=200.0, h=60.0)

    def window(self) -> GuiWindow:
        return self._window


def read_xyzs(path: Path):
    """``x y z`` per line -> a bare-coordinate payload the viewer applies."""
    from chimol.io.structure import StructurePayload

    coords = np.loadtxt(path, ndmin=2)
    return StructurePayload(coords=coords, trace_coords=None)


class StarsPlugin:
    name = "stars"

    def __init__(self) -> None:
        self.commands_seen = 0

    def register(self, api) -> None:
        api.add_representation(RepresentationSpec(name="stars", build=build_stars, aliases=("star",),
                                                  doc="a point per atom"))
        api.add_group(StarsCommands)
        api.add_menu("Tools", [("Stars: count", "star_count", "How many objects show stars"),
                               ("Stars: panel", "stars_panel")])
        api.add_panel("stars", StarsPanel, title="Stars")
        api.add_format(FormatSpec(name="xyzs", suffixes=(".xyzs",), kind="structure", read=read_xyzs,
                                  doc="x y z per line"))
        api.add_setting("star_size", path="stars.size", kind="float", default=0.3, doc="star radius (A)")
        api.add_keybinding("stars_toggle", "j", "toggle_rep stars", label="Toggle the stars")
        api.on("command.executed", self._heard)

    def _heard(self, _line: str) -> None:
        self.commands_seen += 1


plugin = StarsPlugin()
