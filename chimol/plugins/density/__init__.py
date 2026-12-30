"""The density panel: contour levels, styles and quality of maps and accessible-volume grids.

A plugin: it registers its panel factory and its commands through the same
:class:`~chimol.plugins.api.PluginAPI` a third-party plugin gets.
"""
from __future__ import annotations

from chimol.i18n import mark


class DensityPlugin:
    name = "density"

    def register(self, api) -> None:
        from .commands import DensityCommands, make_density_panel  # noqa: PLC0415
        from .triview import make_triview_panel  # noqa: PLC0415

        api.add_panel("density", make_density_panel, title="density")
        api.add_panel("volume_views", make_triview_panel,
                      title="Volume Views")
        api.add_group(DensityCommands)

        from ...ui.menus.objects import MenuEntry  # noqa: PLC0415

        api.add_menu(mark("Density"), [
            MenuEntry(mark("Volume Views…"), "volume_views",
                      note=mark("Vaa3D's triview: three linked orthoslices")),
            MenuEntry(mark("slices"), "set volume_mode, slices",
                      note=mark("Three orthoplanes through the volume")),
            MenuEntry(mark("MIP"), "set volume_mode, mip",
                      note=mark("Maximum intensity projection")),
            MenuEntry(mark("composite"), "set volume_mode, composite",
                      note=mark("Front-to-back alpha blend")),
            MenuEntry(mark("Slice Z 25%"), "set slice_z, 0.25",
                      note=mark("Scrub the z-slice to 25% of the volume")),
            MenuEntry(mark("Slice Z 50%"), "set slice_z, 0.50",
                      note=mark("Scrub the z-slice to 50%")),
            MenuEntry(mark("Slice Z 75%"), "set slice_z, 0.75",
                      note=mark("Scrub the z-slice to 75%")),
            MenuEntry(mark("opacity 25%"), "set slice_alpha, 0.25",
                      note=mark("Volume rendering at 25% opacity")),
            MenuEntry(mark("opacity 100%"), "set slice_alpha, 1.0",
                      note=mark("Volume rendering at full opacity")),
        ])


plugin = DensityPlugin()

__all__ = ["DensityPlugin", "plugin"]
